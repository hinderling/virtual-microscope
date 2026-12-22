"""CardioSim — Mechanically coupled beating human iPSC-derived cardiomyocyte syncytium.

Models an elongated, swirling, anastomosing monolayer of human iPSC-derived
cardiomyocytes with genuine coupled cardiac electrophysiology, excitation-
contraction coupling, and 2D continuum viscoelastic mechanics:

  - Electrophysiology: Anisotropic Aliev-Panfilov reaction-diffusion PDE
    conducting along the swirling myofibrillar fiber axis, spontaneous
    pacemaker initiation, optional ectopic arrhythmic focus (when
    arrhythmia_fraction > 0), and ChR2 optogenetic SLM optical pacing that
    captures and overrides arrhythmia.
  - Continuum Mechanics & Dynamic Sarcomeres: Intracellular Ca2+ drives
    active anisotropic contractile stress along each cell's myofibrillar
    axis, displacing the coupled 2D Kelvin-Voigt viscoelastic tissue mesh
    (ux, uy) and pulling neighboring cells during systole with smooth
    viscoelastic relaxation in diastole. Transverse Z-disc sarcomeric
    striations visibly shorten their spacing during systole (~14% contraction)
    while perinuclear organelles exhibit subtle live cytoplasmic jitter.
  - Native OpticalPathField & Multi-Channel Rendering:
      * Mode 0 (phase-contrast): Rendered natively through OpticalPathField
        (opd, absorb, scatter) and TransmittedOpticsEngine ("phase"), so
        Phase-Contrast, DIC, Brightfield, and Darkfield are all crisp and
        consistent across default cardio.cfg and MicroscopeRig.
      * Mode 1 (GCaMP6f): Striated myofibrillar Ca2+ transient waves with
        soft oval/binucleate nuclear exclusions over a visible dim resting
        syncytium (smooth wavefront, zero stained-glass clipping).
      * Mode 2 (cell-junctions — Cx43): Discrete pinpoint stepped
        intercalated disc plaques at longitudinal cell-cell poles plus
        sparse lateral puncta moving in exact mechanical lockstep.

Supports SLM optogenetic pacing, Temperature Q10 ≈ 2.0 kinetics, Perfusion
pharmacology (isoproterenol, blebbistatin EC-uncoupling, verapamil, lidocaine,
caffeine, Wash/Off recovery, Fix), ZStage fine focus sectioning, objective
switching (10x/20x/40x/100x), exact XY pan, and wellplate mirror tiling.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import (
    OpticalPathField,
    TransmittedOpticsEngine,
)

from .mechanics import step_cardiac_pde_and_mechanics
from .render import (
    compose_cx43_field,
    compose_gcamp_field,
    compose_transmitted_fields,
)
from .tissue import (
    _blur,
    build_director_field,
    build_tissue_atlas,
    generate_cells,
)


# ---------------------------------------------------------------------------
# Fast OpticalPipeline subclass (cached remap + fast float32 sCMOS noise)
# ---------------------------------------------------------------------------

class _FastOpticalPipeline(OpticalPipeline):
    """OpticalPipeline with cached cv2.remap chromatic shift and fast sCMOS noise."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._remap_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _apply_chromatic_lateral(self, img: np.ndarray, wavelength_nm: float) -> np.ndarray:
        if not self.chromatic_cfg or wavelength_nm <= 0:
            return img

        ref_wl = self.chromatic_cfg.get("reference_wavelength", 550)
        obj_type = self.chromatic_cfg.get("objective_type", "fluorite")
        lateral_coeff = self._LATERAL_COEFF.get(obj_type, 0.008)
        wl_diff = (wavelength_nm - ref_wl) / 100.0

        h, w = img.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        corner_r = math.hypot(cx, cy)
        if corner_r * lateral_coeff * abs(wl_diff) < 0.2:
            return img

        key = (h, w, obj_type, round(wl_diff, 5))
        maps = self._remap_cache.get(key)
        if maps is None:
            y_grid, x_grid = np.mgrid[:h, :w].astype(np.float32)
            dx = x_grid - cx
            dy = y_grid - cy
            factor = float(lateral_coeff * wl_diff)
            map_x = (x_grid - factor * dx).astype(np.float32)
            map_y = (y_grid - factor * dy).astype(np.float32)
            maps = (map_x, map_y)
            self._remap_cache[key] = maps

        map_x, map_y = maps
        return cv2.remap(
            img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    def _apply_noise(self, img: np.ndarray, exposure_ms: float = 50.0) -> np.ndarray:
        photon_scale = self.noise_cfg.get("photon_scale", 0)
        read_std = self.noise_cfg.get("read_std", 0)
        dark_current = self.noise_cfg.get("dark_current", 0)
        banding_std = self.noise_cfg.get("banding_std", 0)

        if photon_scale <= 0 and read_std <= 0 and dark_current <= 0 and banding_std <= 0:
            return img

        f = img.astype(np.float32)
        if dark_current > 0:
            f += float(dark_current * (exposure_ms / 100.0))

        if photon_scale > 0 or read_std > 0:
            if photon_scale > 0:
                eff_scale = float(photon_scale * max(exposure_ms / 50.0, 0.1))
                var = np.maximum(f, 0.0) * (1.0 / eff_scale) + float(read_std * read_std)
                std = np.sqrt(var)
            else:
                std = float(read_std)
            if f.ndim == 3:
                z = self.rng.standard_normal(f.shape[:2], dtype=np.float32)
                f += z[:, :, None] * std
            else:
                z = self.rng.standard_normal(f.shape, dtype=np.float32)
                f += z * std

        if banding_std > 0:
            row_offsets = self.rng.normal(0, banding_std, f.shape[0]).astype(np.float32)
            if f.ndim == 3:
                f += row_offsets[:, None, None]
            else:
                f += row_offsets[:, None]

        return np.clip(f, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# CardioSim
# ---------------------------------------------------------------------------

class CardioSim(SimBase):
    """Mechanically coupled beating iPSC-derived cardiomyocyte syncytium."""

    continuous = True
    wellplate_tiling: str | None = "mirror"
    wellplate_step_dt: float = 0.05

    # Exposed PDE grid size (for ground-truth / SLM / compatibility)
    SIM_SIZE = 128
    # Internal smooth Aliev-Panfilov + viscoelastic mechanics grid
    _PDE_N = 64
    # High-resolution geometric tissue atlas (1024x1024 for 512 um dish -> 2 px/um)
    _ATLAS_SIZE = 1024

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear exposure & illumination scaling: (exposure / 50) * intensity."""
        scale = (float(exposure) / 50.0) * float(intensity)
        if scale <= 0.0:
            return np.zeros_like(viewport)
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Fast pyramid Gaussian defocus blur based on distance from focal plane."""
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof / 2.0
        if dz <= half_dof:
            return img
        sigma = min(
            (dz - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5),
            30.0,
        )
        if sigma < 0.3:
            return img
        if img.ndim == 2:
            return np.clip(_blur(img.astype(np.float32), sigma), 0, 255).astype(np.uint8)
        ch0 = np.clip(_blur(img[:, :, 0].astype(np.float32), sigma), 0, 255).astype(np.uint8)
        return np.stack([ch0, ch0, ch0], axis=2)

    def __init__(
        self,
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 300,
        seed: int = 42,
        fixed_dt: float = 0.0,
        normal_freq: float = 1.0,
        arrhythmia_freq: float = 1.8,
        arrhythmia_fraction: float = 0.12,
        coupling_strength: float = 2.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,      # GCaMP6f
                ("mScarlet3(569/592)", "GREEN"): 2,   # cell-junctions (Cx43)
            },
        )

        self._seed = int(seed)
        self._noise_rng = np.random.default_rng(seed + 7777)
        self.normal_freq = float(normal_freq)
        self.arrhythmia_freq = float(arrhythmia_freq)
        self.arrhythmia_fraction = float(arrhythmia_fraction)
        self.coupling_strength = float(coupling_strength)
        self._last_was_direct_vp = False
        self._state_version = 0

        # ── 1. Organic swirling myofibrillar syncytium & geometric atlas ──
        self._q1_atlas, self._q2_atlas, self._theta_atlas = build_director_field(
            self._ATLAS_SIZE, self._seed
        )
        cells = generate_cells(n_cells, grid_size, self._theta_atlas, self.rng, self._seed)
        self.n_cells = int(cells["n_cells"])
        self.centers = cells["centers"]
        self.cell_radius = cells["cell_radius"]
        self._r_perp_base = cells["r_perp_base"]
        self._cell_orientation = cells["orientation"]
        self._cell_cos = cells["cos"]
        self._cell_sin = cells["sin"]
        self._cell_expr_gcamp = cells["expr_gcamp"]
        self._cell_sarc_period = cells["sarc_period"]

        self._atlas = build_tissue_atlas(self._ATLAS_SIZE, float(grid_size), cells, self._seed)
        self._labels_atlas = self._atlas["labels"]

        # ── 2. Continuous anisotropic Aliev-Panfilov PDE + 2D continuum mechanics ──
        N = self.SIM_SIZE
        M = self._PDE_N
        self._pde_scale = grid_size / N  # world um per SIM_SIZE pixel (4.0)

        # Compatibility parameters
        self.steps_per_snap = 8
        self.Du = 1.0
        self.pde_dt = 0.005

        # Aliev-Panfilov parameters tuned for crisp physiological cardiac beats
        # (fast systolic wave traversal + complete diastolic relaxation between beats)
        self._ap_k = 8.0
        self._ap_a = 0.12
        self._ap_eps0 = 0.015
        self._ap_mu1 = 0.18
        self._ap_mu2 = 0.30
        # 1 beat at 1.0 Hz = 6.0 dt units = 48.0 tau units (8.0 tau per dt=1.0)
        self._tau_per_dt = 8.0
        self._beat_dt_unit = 6.0

        # Anisotropic fiber diffusion tensor & fiber director on M x M PDE mesh
        q1_pde = cv2.resize(self._q1_atlas, (M, M), interpolation=cv2.INTER_AREA)
        q2_pde = cv2.resize(self._q2_atlas, (M, M), interpolation=cv2.INTER_AREA)
        th_pde = 0.5 * np.arctan2(q2_pde, q1_pde)
        self._c_th_pde = np.cos(th_pde).astype(np.float32)
        self._s_th_pde = np.sin(th_pde).astype(np.float32)

        ex_rng = np.random.default_rng(seed + 1313)
        ex_raw = ex_rng.normal(0.0, 1.0, (M, M)).astype(np.float32)
        ex_smooth = cv2.GaussianBlur(ex_raw, (0, 0), 1.6)
        het_pde = (0.92 + 0.20 * np.tanh(ex_smooth * 0.85)).astype(np.float32)

        # Longitudinal conduction ~2.1x faster than transverse conduction
        d_par, d_perp = 2.08, 0.78
        c_th = self._c_th_pde
        s_th = self._s_th_pde
        self._Dxx = ((d_par * c_th * c_th + d_perp * s_th * s_th) * het_pde).astype(np.float32)
        self._Dyy = ((d_par * s_th * s_th + d_perp * c_th * c_th) * het_pde).astype(np.float32)
        self._Dxy = (((d_par - d_perp) * c_th * s_th) * het_pde).astype(np.float32)
        self._excitability = cv2.resize(het_pde, (N, N), interpolation=cv2.INTER_LINEAR)

        # Electrophysiology & coupled 2D continuum mechanics state fields (M x M)
        self._u = np.zeros((M, M), dtype=np.float32)
        self._v = np.zeros((M, M), dtype=np.float32)
        self._ca_pde = np.zeros((M, M), dtype=np.float32)
        self._tension_pde = np.zeros((M, M), dtype=np.float32)
        self._strain_pde = self._tension_pde  # backwards-compatible alias
        self._ux_pde = np.zeros((M, M), dtype=np.float32)
        self._uy_pde = np.zeros((M, M), dtype=np.float32)
        self._eps_par_pde = np.zeros((M, M), dtype=np.float32)

        # Exposed SIM_SIZE fields for compatibility
        self._ca_state = np.zeros((N, N), dtype=np.int32)
        self._gcamp = np.zeros((N, N), dtype=np.float64)
        self._t_since_ex = np.full((N, N), 1e6, dtype=np.float32)

        # Primary pacemaker & optional ectopic arrhythmic site
        self._pacemaker_main = (N // 4, N // 4)
        self._pacemaker_radius = 6
        self._ectopic_center = (3 * N // 4, 3 * N // 4)
        self._ectopic_radius = 4
        self._ectopic_active = bool(self.arrhythmia_fraction > 0.0)

        Ym, Xm = np.ogrid[:M, :M]
        pm_x = self._pacemaker_main[0] * (M / N)
        pm_y = self._pacemaker_main[1] * (M / N)
        ec_x = self._ectopic_center[0] * (M / N)
        ec_y = self._ectopic_center[1] * (M / N)
        self._pm_mask_pde = (((Xm - pm_x) ** 2 + (Ym - pm_y) ** 2) < (3.2 ** 2)).astype(np.bool_)
        self._ec_mask_pde = (((Xm - ec_x) ** 2 + (Ym - ec_y) ** 2) < (2.7 ** 2)).astype(np.bool_)

        Yn, Xn = np.ogrid[:N, :N]
        self._pm_mask = (
            (Xn - self._pacemaker_main[0]) ** 2
            + (Yn - self._pacemaker_main[1]) ** 2
            < self._pacemaker_radius ** 2
        )
        self._ec_mask = (
            (Xn - self._ectopic_center[0]) ** 2
            + (Yn - self._ectopic_center[1]) ** 2
            < self._ectopic_radius ** 2
        )

        # Periods (in biological seconds)
        self._pacemaker_period = 1.0 / max(0.05, self.normal_freq)
        self._ectopic_period = 1.0 / max(0.05, self.arrhythmia_freq)
        self._pm_phase = 0.96
        self._ec_phase = 0.32

        # Mark arrhythmic cells near ectopic focus (0 if arrhythmia_fraction == 0)
        self._is_arrhythmic = np.zeros(self.n_cells, dtype=bool)
        if self._ectopic_active:
            n_arrhythmic = max(1, int(round(self.n_cells * self.arrhythmia_fraction)))
            ectopic_world = (
                self._ectopic_center[0] * self._pde_scale,
                self._ectopic_center[1] * self._pde_scale,
            )
            dist_to_ectopic = np.hypot(
                self.centers[:, 0] - ectopic_world[0],
                self.centers[:, 1] - ectopic_world[1],
            )
            sorted_idx = np.argsort(dist_to_ectopic)
            self._is_arrhythmic[sorted_idx[:n_arrhythmic]] = True

        # SLM optogenetic pacing state
        self._stim_mask: np.ndarray | None = None
        self._stim_mask_pde: np.ndarray | None = None
        self._empty_stim_pde = np.zeros((M, M), dtype=np.bool_)
        self._stim_strength = 2.4
        self._pm_fire_count = 0
        self._ec_fire_count = 0
        self._slm_fire_count = 0

        # Per-cell calcium intensity & dye loading
        self._cell_intensities = np.zeros(self.n_cells, dtype=np.float64)
        self._dye_loading = np.clip(self._cell_expr_gcamp * 0.78, 0.45, 1.15)

        # Cardiac pharmacology (chronotropic, dromotropic & EC-coupling profiles)
        self._drug_active = False
        self._drug_name: str | None = None
        self._drug_effect = 0.0
        self._drug_onset_rate = 0.06
        self._drug_washout_rate = 0.05
        self._drug_washing_out = False
        self._base_Du = self.Du
        self._base_pacemaker_period = self._pacemaker_period
        self._base_ectopic_period = self._ectopic_period
        self._drug_profiles = {
            "isoproterenol": {
                "freq_mult": 1.50, "Du_mult": 1.10, "amplitude_mult": 1.12, "ec_coupling": 1.22,
            },
            "blebbistatin": {
                "freq_mult": 1.00, "Du_mult": 1.00, "amplitude_mult": 1.00, "ec_coupling": 0.04,
            },
            "verapamil": {
                "freq_mult": 0.68, "Du_mult": 0.60, "amplitude_mult": 0.75, "ec_coupling": 0.68,
            },
            "lidocaine": {
                "freq_mult": 1.00, "Du_mult": 0.40, "amplitude_mult": 1.00, "ec_coupling": 0.95,
            },
            "caffeine": {
                "freq_mult": 1.35, "Du_mult": 0.85, "amplitude_mult": 1.15, "ec_coupling": 1.10,
            },
        }
        self._drug_amplitude_mult = 1.0
        self._ec_coupling = 1.0
        self._perfusion_fixed = False
        self._last_perfusion_label: str | None = None

        # Precompute cell-to-PDE coordinates
        self._cell_pde_y = np.clip(
            (self.centers[:, 1] / self._pde_scale).astype(int), 0, N - 1
        )
        self._cell_pde_x = np.clip(
            (self.centers[:, 0] / self._pde_scale).astype(int), 0, N - 1
        )
        self._cell_m_y = np.clip(
            (self.centers[:, 1] * (M / grid_size)).astype(int), 0, M - 1
        )
        self._cell_m_x = np.clip(
            (self.centers[:, 0] * (M / grid_size)).astype(int), 0, M - 1
        )

        self._sync_exposed_fields()

        # Render caches (invalidated automatically via _state_version)
        self._mech_vp_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._tx_field_cache: dict[tuple, OpticalPathField] = {}

        # Native transmitted condenser optics engine (shared optical physics for Mode 0)
        self._tx_engine = TransmittedOpticsEngine(seed=seed + 900)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 146.0
        self._sample_fluorophores = [
            SampleFluorophore("gcamp", 1, "GCaMP6f"),
            SampleFluorophore("cx43", 2, "mScarlet3"),
        ]

        # Optical pipelines (Mode 0 uses native TransmittedOpticsEngine PSF + sCMOS pipeline noise)
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._pipeline = {
            0: _FastOpticalPipeline(
                psf_sigma=0.0, noise={"photon_scale": 16.0, "read_std": 1.4},
                vignette=0.09, rng_seed=seed + 300),
            1: _FastOpticalPipeline(
                psf_sigma=0.62, noise={"photon_scale": 7.0, "read_std": 1.7},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 301),
            2: _FastOpticalPipeline(
                psf_sigma=0.52, noise={"photon_scale": 8.0, "read_std": 1.5},
                vignette=0.08, chromatic=chromatic_fl, rng_seed=seed + 302),
        }

    # ------------------------------------------------------------------
    # Backwards-compatible properties
    # ------------------------------------------------------------------

    @property
    def theta(self):
        return self._cell_intensities * 2.0 * math.pi

    @theta.setter
    def theta(self, val):
        self._u[:] = 0.0
        self._v[:] = 0.0
        self._ca_pde[:] = 0.0
        self._tension_pde[:] = 0.0
        self._ux_pde[:] = 0.0
        self._uy_pde[:] = 0.0
        self._eps_par_pde[:] = 0.0
        self._pm_phase = 0.0
        self._ec_phase = 0.32
        self._state_version += 1
        self._sync_exposed_fields()

    @property
    def omega(self):
        freqs = np.full(self.n_cells, 2.0 * math.pi * self.get_pacemaker_freq())
        freqs[self._is_arrhythmic] = 2.0 * math.pi * self.get_ectopic_freq()
        return freqs

    @omega.setter
    def omega(self, val):
        mean_omega = float(np.mean(val))
        if mean_omega > 0:
            self._pacemaker_period = 2.0 * math.pi / mean_omega

    @property
    def _base_omega(self):
        return self.omega

    @_base_omega.setter
    def _base_omega(self, val):
        pass

    @property
    def _base_coupling(self):
        return self.coupling_strength

    @_base_coupling.setter
    def _base_coupling(self, val):
        self.coupling_strength = float(val)

    # ------------------------------------------------------------------
    # Continuous electrophysiology + coupled 2D continuum mechanics
    # ------------------------------------------------------------------

    def _evolve_continuous(self, dt_eff: float):
        """Advance Aliev-Panfilov electrophysiology + Ca2+ + viscoelastic mechanics."""
        if dt_eff <= 0.0 or self._perfusion_fixed:
            return

        tau_total = float(dt_eff) * self._tau_per_dt
        du_mult = max(0.15, float(self.Du))
        # Safe CFL stability bound for both anisotropic EP PDE and 2D elastic PDE
        dt_max = min(0.068 / max(du_mult, 0.5), 0.065)
        n_sub = max(1, int(math.ceil(tau_total / dt_max)))
        dt_tau = tau_total / n_sub
        dt_sub_clock = float(dt_eff) / n_sub

        pm_rate = 1.0 / max(0.25, self._beat_dt_unit * self._pacemaker_period)
        ec_rate = 1.0 / max(0.25, self._beat_dt_unit * self._ectopic_period)

        has_stim = self._stim_mask_pde is not None
        stim_arr = self._stim_mask_pde if has_stim else self._empty_stim_pde

        pm_ph, ec_ph, pm_f, ec_f, slm_f = step_cardiac_pde_and_mechanics(
            self._u,
            self._v,
            self._ca_pde,
            self._tension_pde,
            self._ux_pde,
            self._uy_pde,
            self._eps_par_pde,
            self._Dxx,
            self._Dyy,
            self._Dxy,
            self._c_th_pde,
            self._s_th_pde,
            self._pm_mask_pde,
            self._ec_mask_pde,
            stim_arr,
            has_stim,
            bool(self._ectopic_active),
            n_sub,
            float(dt_tau),
            float(dt_sub_clock),
            float(pm_rate),
            float(ec_rate),
            float(self._pm_phase),
            float(self._ec_phase),
            float(du_mult),
            float(self._stim_strength),
            float(self._ec_coupling),
            float(self._ap_k),
            float(self._ap_a),
            float(self._ap_eps0),
            float(self._ap_mu1),
            float(self._ap_mu2),
        )
        self._pm_phase = float(pm_ph)
        self._ec_phase = float(ec_ph)
        self._pm_fire_count += int(pm_f)
        self._ec_fire_count += int(ec_f)
        self._slm_fire_count += int(slm_f)

        self._time += float(dt_eff)
        self._state_version += 1
        self._sync_exposed_fields()

    def _sync_exposed_fields(self):
        N = self.SIM_SIZE
        ca_128 = cv2.resize(self._ca_pde, (N, N), interpolation=cv2.INTER_LINEAR)
        u_128 = cv2.resize(self._u, (N, N), interpolation=cv2.INTER_LINEAR)
        v_128 = cv2.resize(self._v, (N, N), interpolation=cv2.INTER_LINEAR)
        self._gcamp = ca_128.astype(np.float64)
        self._ca_state = np.where(u_128 > 0.35, 1, np.where(v_128 > 0.35, 5, 0)).astype(np.int32)
        self._update_intensities()

    def _update_intensities(self):
        gc_vals = self._ca_pde[self._cell_m_y, self._cell_m_x]
        self._cell_intensities = (
            np.clip(gc_vals, 0.0, 1.0) * self._dye_loading * self._drug_amplitude_mult
        )

    def _get_stimulated_cells(self) -> np.ndarray:
        if self._stim_mask is None:
            return np.zeros(self.n_cells, dtype=bool)
        return self._stim_mask[self._cell_pde_y, self._cell_pde_x].copy()

    # ------------------------------------------------------------------
    # Temperature (Q10 ≈ 2.0) & Perfusion pharmacology
    # ------------------------------------------------------------------

    def _temp_rate_factor(self) -> float:
        """Beating-rate multiplier (Q10 = 2.0 around 37°C)."""
        return self._temp_q10_factor(
            q10=2.0, t_ref=37.0, cold_cutoff=15.0, cold_floor=0.05,
            heat_cutoff=42.0, heat_slope=0.3, heat_floor=0.1,
        )

    def _sync_perfusion_device(self):
        """Couple Perfusion state device to cardiac pharmacology & fixation."""
        perf = self.state_devices.get("Perfusion")
        if not perf:
            return
        label = perf.get("label", perf.get("Label", ""))
        if label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label
        if label == "Drug":
            self._perfusion_fixed = False
            if self._drug_name != "isoproterenol" or self._drug_washing_out:
                self.apply_drug("isoproterenol", onset_rate=0.08)
        elif label == "Drug_B":
            self._perfusion_fixed = False
            if self._drug_name != "blebbistatin" or self._drug_washing_out:
                self.apply_drug("blebbistatin", onset_rate=0.10)
        elif label == "Wash":
            self._perfusion_fixed = False
            if self._drug_active:
                self.remove_drug(washout_rate=0.08)
        elif label == "Off":
            self._perfusion_fixed = False
            if self._drug_active:
                self.remove_drug(washout_rate=0.06)
        elif label == "Fix":
            self._perfusion_fixed = True
        else:
            self._perfusion_fixed = False

    def step(self, dt: float = 1.0):
        """Advance simulation smoothly by dt (supports dt=0.05..1.0+)."""
        self._sync_perfusion_device()
        temp_factor = self._temp_rate_factor()
        self._accumulate_z_drift(dt)
        self._update_drug_effect(dt)
        self._evolve_continuous(dt * temp_factor)

    def step_autonomous(self, dt: float = 1.0):
        """Advance continuous PDE + mechanics + SLM pacing + drug kinetics."""
        self.step(dt)

    # ------------------------------------------------------------------
    # Viewport geometry & upsampled mechanics field cache
    # ------------------------------------------------------------------

    def _viewport_params(self) -> tuple[float, float, float, int, int]:
        vb = self._viewport_bounds()
        return vb.x0, vb.y0, vb.scale, vb.out_h, vb.out_w

    def _crop_world_array(
        self,
        arr: np.ndarray,
        x0: float,
        y0: float,
        fov_world: float,
        out_w: int,
        out_h: int,
        interp: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        ah, aw = arr.shape[:2]
        sx = aw / float(self.width)
        sy = ah / float(self.height)
        fx0 = x0 * sx
        fy0 = y0 * sy
        fw = fov_world * sx
        fh = fov_world * sy
        if getattr(self, "_mirror_tile", False) and (
            fx0 < 0.0 or fy0 < 0.0 or fx0 + fw > aw or fy0 + fh > ah
        ):
            px = max(1.0, 2.0 * (aw - 1))
            py = max(1.0, 2.0 * (ah - 1))
            xs = (np.arange(out_w, dtype=np.float32) * np.float32(fw / out_w) + np.float32(fx0)) % np.float32(px)
            ys = (np.arange(out_h, dtype=np.float32) * np.float32(fh / out_h) + np.float32(fy0)) % np.float32(py)
            xs = np.where(xs < aw, xs, np.float32(px) - xs).astype(np.float32)
            ys = np.where(ys < ah, ys, np.float32(py) - ys).astype(np.float32)
            map_x = np.broadcast_to(xs[None, :], (out_h, out_w))
            map_y = np.broadcast_to(ys[:, None], (out_h, out_w))
            return cv2.remap(arr, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_REFLECT_101)
        M = np.array([
            [out_w / fw, 0.0, -fx0 * (out_w / fw)],
            [0.0, out_h / fh, -fy0 * (out_h / fh)],
        ], dtype=np.float32)
        return cv2.warpAffine(
            arr, M, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE
        )

    def _get_mech_viewport(
        self,
        x0: float,
        y0: float,
        fov_world: float,
        out_w: int,
        out_h: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cached viewport-upsampled (ux, uy, tension, eps_par) for current step."""
        key = (self._state_version, round(x0, 2), round(y0, 2), round(fov_world, 2), out_w, out_h)
        cached = self._mech_vp_cache.get(key)
        if cached is not None:
            return cached
        if len(self._mech_vp_cache) >= 4:
            self._mech_vp_cache.clear()
        ux_vp = self._crop_world_array(self._ux_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC)
        uy_vp = self._crop_world_array(self._uy_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC)
        ten_vp = self._crop_world_array(self._tension_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC)
        np.clip(ten_vp, 0.0, 1.35, out=ten_vp)
        ep_vp = self._crop_world_array(self._eps_par_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR)
        res = (
            np.ascontiguousarray(ux_vp, dtype=np.float32),
            np.ascontiguousarray(uy_vp, dtype=np.float32),
            np.ascontiguousarray(ten_vp, dtype=np.float32),
            np.ascontiguousarray(ep_vp, dtype=np.float32),
        )
        self._mech_vp_cache[key] = res
        return res

    # ------------------------------------------------------------------
    # Native OpticalPathField & Multi-Channel Rendering
    # ------------------------------------------------------------------

    def _fine_focus_dz(self) -> float:
        """Signed fine Z-focus offset relative to tissue plane (um)."""
        return float(self.focal_plane - self.tissue_z)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space OpticalPathField with live deformation & sarcomere shortening."""
        x0, y0, scale, out_h, out_w = self._viewport_params()
        fov_world = out_w / scale
        dz = self._fine_focus_dz()
        mirror = bool(getattr(self, "_mirror_tile", False))
        key = (
            self._state_version, round(x0, 2), round(y0, 2),
            round(fov_world, 2), out_w, out_h, round(dz, 2), mirror,
        )
        cached = self._tx_field_cache.get(key)
        if cached is not None:
            return cached

        ux_vp, uy_vp, ten_vp, ep_vp = self._get_mech_viewport(x0, y0, fov_world, out_w, out_h)
        opd, absorb, scatter = compose_transmitted_fields(
            out_h, out_w, x0, y0, scale, float(self.width), self._ATLAS_SIZE,
            mirror, float(self._time), dz,
            ux_vp, uy_vp, ten_vp, ep_vp, self._atlas,
        )
        field = OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=scale)
        if len(self._tx_field_cache) >= 6:
            self._tx_field_cache.clear()
        self._tx_field_cache[key] = field
        return field

    def _render_bf(self) -> np.ndarray:
        """Mode 0: Native Zernike positive phase-contrast via OpticalPathField."""
        field = self._render_transmitted_fields()
        dz = self._fine_focus_dz()
        # Subtle continuous axial PSF shift inside DOF; larger defocus also handled by _apply_defocus
        fine_defocus = float(np.clip(dz, -4.0, 4.0)) * 0.35
        img_f = self._tx_engine._render_core(
            field.opd,
            field.absorb,
            field.scatter,
            None,
            modality="phase",
            scale=field.scale,
            defocus_um=fine_defocus,
            dic_angle_deg=45.0,
            bg_level=self._transmitted_bg_level,
        )
        return np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    def _render_gcamp_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Mode 1: Striated GCaMP6f Ca2+ wave with oval nuclear exclusion & smooth wavefront."""
        ux_vp, uy_vp, ten_vp, ep_vp = self._get_mech_viewport(x0, y0, fov_world, out_w, out_h)
        ca_soft = cv2.GaussianBlur(self._ca_pde, (0, 0), 0.90)
        ca_vp = self._crop_world_array(ca_soft, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC)
        np.clip(ca_vp, 0.0, 1.0, out=ca_vp)
        cell_ca_arr = np.ascontiguousarray(
            self._ca_pde[self._cell_m_y, self._cell_m_x], dtype=np.float32
        )

        mirror = bool(getattr(self, "_mirror_tile", False))
        sig = compose_gcamp_field(
            out_h, out_w, x0, y0, scale, float(self.width), self._ATLAS_SIZE,
            mirror, float(self._drug_amplitude_mult),
            ux_vp, uy_vp, ten_vp, ep_vp,
            np.ascontiguousarray(ca_vp, dtype=np.float32),
            cell_ca_arr,
            self._atlas,
        )

        # Gentle fine-focus axial attenuation / softening within DOF
        dz = abs(self._fine_focus_dz())
        if dz > 0.15:
            fine_sig = min(dz * 0.25 * math.sqrt(max(scale, 0.5)), 2.5)
            sig = _blur(sig, fine_sig)

        # Realistic widefield epifluorescence bloom (soft glow without washing out nuclei/striations)
        bloom_med = _blur(sig, 4.4 * scale)
        bloom_wide = _blur(sig, 12.5 * scale)
        sig = sig + 0.14 * bloom_med + 0.06 * bloom_wide

        # Filmic Reinhard highlight rolloff keeps sarcomeres & nuclear exclusions crisp at peak systole
        sig_tone = sig / (1.0 + 0.42 * sig)
        img_f = 4.2 + sig_tone * 238.0
        return np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    def _render_mem_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Mode 2: Discrete pinpoint stepped Cx43 intercalated disc plaques."""
        ux_vp, uy_vp, ten_vp, _ = self._get_mech_viewport(x0, y0, fov_world, out_w, out_h)
        mirror = bool(getattr(self, "_mirror_tile", False))
        mem = compose_cx43_field(
            out_h, out_w, x0, y0, scale, float(self.width), self._ATLAS_SIZE,
            mirror, ux_vp, uy_vp, ten_vp, self._atlas,
        )
        dz = abs(self._fine_focus_dz())
        if dz > 0.15:
            fine_sig = min(dz * 0.28 * math.sqrt(max(scale, 0.5)), 2.5)
            mem = _blur(mem, fine_sig)
        return np.clip(mem, 0.0, 255.0).astype(np.uint8)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (int(self._state_version),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Clean float32 viewport photon field without dark pedestal or noise (for MicroscopeRig)."""
        if mode_id in (1, 2):
            x0, y0, scale, out_h, out_w = self._viewport_params()
            fov_world = out_w / scale
            if mode_id == 1:
                raw = self._render_gcamp_viewport(x0, y0, fov_world, scale, out_w, out_h).astype(np.float32)
            else:
                raw = self._render_mem_viewport(x0, y0, fov_world, scale, out_w, out_h).astype(np.float32)
            return np.maximum(raw - np.float32(4.2), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ------------------------------------------------------------------
    # Template-method hooks
    # ------------------------------------------------------------------

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render the active channel directly into 2D viewport sensor pixels."""
        if mode in self._extra_channels:
            self._last_was_direct_vp = False
            return self._extra_channels[mode]["image"]

        self._last_was_direct_vp = True
        if mode == 0:
            return self._render_bf()

        x0, y0, scale, out_h, out_w = self._viewport_params()
        fov_world = out_w / scale
        if mode == 1:
            return self._render_gcamp_viewport(x0, y0, fov_world, scale, out_w, out_h)
        elif mode == 2:
            return self._render_mem_viewport(x0, y0, fov_world, scale, out_w, out_h)
        return self._render_bf()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        if self._last_was_direct_vp:
            return full
        return super()._crop_fov(full)

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Map SLM optogenetic pacing mask to world, SIM_SIZE, and PDE grids."""
        if mask is not None and np.any(mask):
            world_mask = self._map_slm_to_world(mask).astype(np.float32)
            self._stim_mask = (
                cv2.resize(world_mask, (self.SIM_SIZE, self.SIM_SIZE), interpolation=cv2.INTER_AREA)
                > 0.05
            )
            self._stim_mask_pde = (
                cv2.resize(world_mask, (self._PDE_N, self._PDE_N), interpolation=cv2.INTER_AREA)
                > 0.05
            )
            # Ensure tiny valid viewport spots always map to at least 1 PDE pixel
            if not np.any(self._stim_mask_pde):
                ys, xs = np.nonzero(world_mask > 0.0)
                if len(ys) > 0:
                    my = int(np.clip(round(float(ys.mean()) * self._PDE_N / self.height), 0, self._PDE_N - 1))
                    mx = int(np.clip(round(float(xs.mean()) * self._PDE_N / self.width), 0, self._PDE_N - 1))
                    self._stim_mask_pde[my, mx] = True
                    sy = int(np.clip(round(float(ys.mean()) * self.SIM_SIZE / self.height), 0, self.SIM_SIZE - 1))
                    sx = int(np.clip(round(float(xs.mean()) * self.SIM_SIZE / self.width), 0, self.SIM_SIZE - 1))
                    self._stim_mask[sy, sx] = True
        else:
            self._stim_mask = None
            self._stim_mask_pde = None

    def reset(self, seed: int = None):
        super().reset(seed)
        self._u[:] = 0.0
        self._v[:] = 0.0
        self._ca_pde[:] = 0.0
        self._tension_pde[:] = 0.0
        self._ux_pde[:] = 0.0
        self._uy_pde[:] = 0.0
        self._eps_par_pde[:] = 0.0
        self._pm_phase = 0.96
        self._ec_phase = 0.32
        self._pm_fire_count = 0
        self._ec_fire_count = 0
        self._slm_fire_count = 0
        self._snap_count = 0
        self._time = 0.0
        self._stim_mask = None
        self._stim_mask_pde = None
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_amplitude_mult = 1.0
        self._ec_coupling = 1.0
        self._perfusion_fixed = False
        self._last_perfusion_label = None
        self.Du = self._base_Du
        self._pacemaker_period = self._base_pacemaker_period
        self._ectopic_period = self._base_ectopic_period
        self._state_version += 1
        self._mech_vp_cache.clear()
        self._tx_field_cache.clear()
        self._sync_exposed_fields()

    # ------------------------------------------------------------------
    # Pharmacology (chronotropic, dromotropic & EC-coupling kinetics)
    # ------------------------------------------------------------------

    def apply_drug(self, drug_name: str, onset_rate: float = 0.06):
        """Apply a cardiac drug with gradual physiological onset."""
        key = drug_name.lower().replace("-", "_").replace(" ", "_")
        if key not in self._drug_profiles:
            raise ValueError(
                f"Unknown drug: {drug_name}. "
                f"Available: {list(self._drug_profiles.keys())}"
            )
        self._drug_active = True
        self._drug_name = key
        self._drug_effect = 0.0
        self._drug_onset_rate = float(onset_rate)
        self._drug_washing_out = False

    def remove_drug(self, washout_rate: float = 0.05):
        """Begin reversible drug washout back to physiological baseline."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        self._drug_washout_rate = float(washout_rate)

    def _update_drug_effect(self, dt: float = 1.0):
        if not self._drug_active:
            return

        if self._drug_washing_out:
            self._drug_effect = max(0.0, self._drug_effect - self._drug_washout_rate * dt)
            if self._drug_effect <= 0.001:
                self._drug_active = False
                self._drug_name = None
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self.Du = self._base_Du
                self._pacemaker_period = self._base_pacemaker_period
                self._ectopic_period = self._base_ectopic_period
                self._drug_amplitude_mult = 1.0
                self._ec_coupling = 1.0
                return
        else:
            self._drug_effect = min(1.0, self._drug_effect + self._drug_onset_rate * dt)

        profile = self._drug_profiles[self._drug_name]
        e = self._drug_effect

        freq_mult = 1.0 + e * (profile["freq_mult"] - 1.0)
        self._pacemaker_period = self._base_pacemaker_period / max(0.1, freq_mult)
        self._ectopic_period = self._base_ectopic_period / max(0.1, freq_mult)

        Du_mult = 1.0 + e * (profile["Du_mult"] - 1.0)
        self.Du = self._base_Du * Du_mult

        self._drug_amplitude_mult = 1.0 + e * (profile["amplitude_mult"] - 1.0)
        self._ec_coupling = 1.0 + e * (profile["ec_coupling"] - 1.0)

    # ------------------------------------------------------------------
    # Ground truth & mechanical telemetry
    # ------------------------------------------------------------------

    def get_mean_calcium(self, group: str = "all") -> float:
        if group == "normal":
            idx = ~self._is_arrhythmic
        elif group == "arrhythmic":
            idx = self._is_arrhythmic
        else:
            idx = np.ones(self.n_cells, dtype=bool)
        if not np.any(idx):
            return 0.0
        return round(float(self._cell_intensities[idx].mean()), 4)

    def get_active_fraction(self, threshold: float = 0.3) -> float:
        return round(float((self._cell_intensities > threshold).mean()), 4)

    def get_pacemaker_freq(self) -> float:
        return round(1.0 / max(0.01, self._pacemaker_period), 3)

    def get_ectopic_freq(self) -> float:
        return round(1.0 / max(0.01, self._ectopic_period), 3)

    def get_order_parameter(self) -> float:
        phases = self._cell_intensities * 2.0 * math.pi
        z = np.exp(1j * phases)
        return round(float(abs(z.mean())), 4)

    def get_group_order(self, group: str = "all") -> float:
        if group == "normal":
            idx = ~self._is_arrhythmic
        elif group == "arrhythmic":
            idx = self._is_arrhythmic
        else:
            idx = np.ones(self.n_cells, dtype=bool)
        if not np.any(idx):
            return 1.0
        phases = self._cell_intensities[idx] * 2.0 * math.pi
        z = np.exp(1j * phases)
        return round(float(abs(z.mean())), 4)

    def get_mean_frequency(self, group: str = "all") -> float:
        if group == "arrhythmic":
            return self.get_ectopic_freq()
        return self.get_pacemaker_freq()

    def get_displacement_stats(self) -> tuple[float, float]:
        """Return (mean_displacement_um, max_displacement_um) across the tissue mesh."""
        mag = np.hypot(self._ux_pde, self._uy_pde)
        return float(mag.mean()), float(mag.max())

    def get_mean_sarcomere_length(self) -> float:
        """Return instantaneous tissue-mean sarcomere length (um), reflecting systolic shortening."""
        base_len = float(np.mean(self._cell_sarc_period))
        sarc_mult = np.clip(1.0 - 0.14 * self._tension_pde + 0.16 * self._eps_par_pde, 0.78, 1.12)
        return round(base_len * float(sarc_mult.mean()), 4)

    def get_ground_truth(self) -> dict:
        mean_disp, max_disp = self.get_displacement_stats()
        total_fires = self._pm_fire_count + self._ec_fire_count + self._slm_fire_count
        slm_cap = (self._slm_fire_count / total_fires) if total_fires > 0 else 0.0
        gt = {
            "n_cells": self.n_cells,
            "order_parameter": self.get_order_parameter(),
            "normal_R": self.get_group_order("normal"),
            "arrhythmic_R": self.get_group_order("arrhythmic"),
            "normal_freq": self.get_pacemaker_freq(),
            "arrhythmic_freq": self.get_ectopic_freq(),
            "pacemaker_freq": self.get_pacemaker_freq(),
            "ectopic_freq": self.get_ectopic_freq(),
            "ectopic_active": self._ectopic_active,
            "n_arrhythmic": int(self._is_arrhythmic.sum()),
            "mean_calcium": self.get_mean_calcium(),
            "active_fraction": self.get_active_fraction(),
            "mean_active_tension": round(float(self._tension_pde.mean()), 4),
            "mean_displacement_um": round(mean_disp, 4),
            "max_displacement_um": round(max_disp, 4),
            "mean_sarcomere_length_um": self.get_mean_sarcomere_length(),
            "ec_coupling": round(float(self._ec_coupling), 3),
            "slm_active": bool(self._stim_mask_pde is not None),
            "slm_capture_fraction": round(float(slm_cap), 3),
            "pacemaker_position_pde": self._pacemaker_main,
            "ectopic_position_pde": self._ectopic_center,
            "time": round(self._time, 2),
            "conduction_Du": round(self.Du, 2),
        }
        if self._drug_active:
            gt["drug"] = {
                "name": self._drug_name,
                "effect_level": round(self._drug_effect, 3),
                "washing_out": self._drug_washing_out,
                "effective_pacemaker_freq": self.get_pacemaker_freq(),
                "effective_Du": round(self.Du, 2),
                "effective_ec_coupling": round(float(self._ec_coupling), 3),
            }
        return gt
