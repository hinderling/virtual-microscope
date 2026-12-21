"""
CardioSim — Photorealistic beating iPSC-derived cardiomyocyte monolayer syncytium.

Models a confluent monolayer of elongated, swirling human iPSC-derived
cardiomyocytes with continuous anisotropic cardiac electrophysiology
(Aliev-Panfilov reaction-diffusion PDE + excitation-contraction coupling):

  - Mode 0 (Phase-contrast): Swirling sheets of elongated/branching
    cardiomyocytes with thin asymmetric phase-contrast halos (blur(T) - T),
    longitudinal myofibril bundles and transverse sarcomeric Z-disc
    striations, translucent oval/binucleate nuclei with crisp dark nucleoli,
    perinuclear organelle granularity, and smooth elastic mechanical
    contraction ripples during each beat.
  - Mode 1 (GCaMP6f epifluorescence): Luminous cytoplasmic calcium transient
    waves sweeping smoothly across the elongated syncytium with soft oval
    nuclear exclusion, myofibrillar cytoplasmic mottling, lognormal
    cell-to-cell expression variation, synchronous pacemaker waves vs
    arrhythmic ectopic focus, widefield optical bloom, and sCMOS noise.
  - Mode 2 (Cell junctions — Cx43 / N-cadherin): Organic curved glowing
    cell-cell junctions with bright scalloped intercalated-disc plaques
    concentrated at end-to-end junctions, delicate punctate lateral borders,
    and sparse cytoplasmic trafficking vesicles.

Supports SLM optogenetic pacing, Temperature Q10 kinetics, Perfusion drug
delivery (isoproterenol, verapamil, lidocaine, caffeine), objective switching
(10x/20x/40x/100x), Z-focus defocus, exact XY pan, and linear exposure /
intensity scaling.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ---------------------------------------------------------------------------
# Fast pyramid Gaussian blur & fast OpticalPipeline
# ---------------------------------------------------------------------------

def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 2D images at any sigma."""
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(math.log2(sigma / 1.8))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _smoothstep(edge0, edge1, x: np.ndarray) -> np.ndarray:
    denom = edge1 - edge0
    if np.isscalar(denom):
        denom = denom if abs(denom) > 1e-6 else 1e-6
    else:
        denom = np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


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
    """Beating iPSC-derived cardiomyocyte monolayer with anisotropic PDE wave propagation.

    Channels:
      - mode 0: Phase-contrast — swirling elongated cardiomyocytes, myofibrils,
                nuclei with nucleoli, phase halos, smooth contraction motion
      - mode 1: GCaMP6f — cytoplasmic calcium transient waves with soft oval
                nuclear exclusion and widefield optical bloom
      - mode 2: Cell junctions — Cx43 / N-cadherin intercalated discs
    """

    continuous = True
    wellplate_tiling: str | None = "mirror"
    wellplate_step_dt: float = 0.05

    # Exposed PDE grid size (for ground-truth / SLM / legacy compatibility)
    SIM_SIZE = 128
    # Internal smooth Aliev-Panfilov PDE grid (fast & smooth; upsampled to SIM_SIZE)
    _PDE_N = 64
    # High-resolution static tissue atlas (1024x1024 for 512 um dish -> 2 px/um)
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
                ("mScarlet3(569/592)", "GREEN"): 2,   # cell-junctions (Cx43/N-cad)
            },
        )

        self.n_cells = n_cells
        self._noise_rng = np.random.default_rng(seed + 7777)
        self._seed = seed
        self.normal_freq = float(normal_freq)
        self.arrhythmia_freq = float(arrhythmia_freq)
        self.coupling_strength = float(coupling_strength)
        self._last_was_direct_vp = False

        # ── Build organic swirling cardiomyocyte syncytium atlas ──
        self._build_director_field()
        self._generate_cells(n_cells, grid_size)
        self._build_tissue_atlas()

        # ── Continuous anisotropic Aliev-Panfilov cardiac PDE ──
        N = self.SIM_SIZE
        M = self._PDE_N
        self._pde_scale = grid_size / N  # world px per SIM_SIZE pixel (4.0)

        # Backwards-compat parameters
        self.steps_per_snap = 8
        self.Du = 1.0
        self.pde_dt = 0.005

        # Aliev-Panfilov parameters tuned for rhythmic cardiac excitation
        self._ap_k = 8.0
        self._ap_a = 0.12
        self._ap_eps0 = 0.012
        self._ap_mu1 = 0.16
        self._ap_mu2 = 0.30
        # 1 beat at 1.0 Hz = 6.0 dt units = 48.0 tau units (8.0 tau per dt=1.0)
        self._tau_per_dt = 8.0
        self._beat_dt_unit = 6.0

        # Anisotropic diffusion tensor on PDE grid aligned with swirling fibers
        q1_pde = cv2.resize(self._q1_atlas, (M, M), interpolation=cv2.INTER_AREA)
        q2_pde = cv2.resize(self._q2_atlas, (M, M), interpolation=cv2.INTER_AREA)
        th_pde = 0.5 * np.arctan2(q2_pde, q1_pde)
        c_th = np.cos(th_pde).astype(np.float32)
        s_th = np.sin(th_pde).astype(np.float32)

        ex_rng = np.random.default_rng(seed + 1313)
        ex_raw = ex_rng.normal(0.0, 1.0, (M, M)).astype(np.float32)
        ex_smooth = cv2.GaussianBlur(ex_raw, (0, 0), 1.6)
        het_pde = (0.90 + 0.24 * np.tanh(ex_smooth * 0.85)).astype(np.float32)

        d_par, d_perp = 1.38, 0.66
        self._Dxx = ((d_par * c_th * c_th + d_perp * s_th * s_th) * het_pde).astype(np.float32)
        self._Dyy = ((d_par * s_th * s_th + d_perp * c_th * c_th) * het_pde).astype(np.float32)
        self._Dxy = (((d_par - d_perp) * c_th * s_th) * het_pde).astype(np.float32)

        self._excitability = cv2.resize(het_pde, (N, N), interpolation=cv2.INTER_LINEAR)

        # PDE state fields on M x M
        self._u = np.zeros((M, M), dtype=np.float32)
        self._v = np.zeros((M, M), dtype=np.float32)
        self._ca_pde = np.zeros((M, M), dtype=np.float32)
        self._strain_pde = np.zeros((M, M), dtype=np.float32)

        # Exposed SIM_SIZE fields for compatibility
        self._ca_state = np.zeros((N, N), dtype=np.int32)
        self._gcamp = np.zeros((N, N), dtype=np.float64)
        self._t_since_ex = np.full((N, N), 1e6, dtype=np.float32)

        # Pacemaker & ectopic sites (coordinates in SIM_SIZE space for GT compat)
        self._pacemaker_main = (N // 4, N // 4)
        self._pacemaker_radius = 6
        self._ectopic_center = (3 * N // 4, 3 * N // 4)
        self._ectopic_radius = 4
        self._ectopic_active = True

        # Masks on internal M x M PDE grid
        Ym, Xm = np.ogrid[:M, :M]
        pm_x = self._pacemaker_main[0] * (M / N)
        pm_y = self._pacemaker_main[1] * (M / N)
        ec_x = self._ectopic_center[0] * (M / N)
        ec_y = self._ectopic_center[1] * (M / N)
        self._pm_mask_pde = ((Xm - pm_x) ** 2 + (Ym - pm_y) ** 2) < (3.2 ** 2)
        self._ec_mask_pde = ((Xm - ec_x) ** 2 + (Ym - ec_y) ** 2) < (2.6 ** 2)

        # Exposed masks on SIM_SIZE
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

        # Periods (in biological seconds for GT)
        self._pacemaker_period = 1.0 / max(0.05, self.normal_freq)
        self._ectopic_period = 1.0 / max(0.05, self.arrhythmia_freq)
        self._pm_phase = 0.0
        self._ec_phase = 0.32

        # Mark arrhythmic cells near ectopic focus
        n_arrhythmic = max(1, int(self.n_cells * arrhythmia_fraction))
        ectopic_world = (
            self._ectopic_center[0] * self._pde_scale,
            self._ectopic_center[1] * self._pde_scale,
        )
        dist_to_ectopic = np.hypot(
            self.centers[:, 0] - ectopic_world[0],
            self.centers[:, 1] - ectopic_world[1],
        )
        sorted_idx = np.argsort(dist_to_ectopic)
        self._is_arrhythmic = np.zeros(self.n_cells, dtype=bool)
        self._is_arrhythmic[sorted_idx[:n_arrhythmic]] = True

        # SLM stimulation masks
        self._stim_mask = None
        self._stim_mask_pde = None
        self._stim_strength = 2.0

        # Per-cell calcium intensity & dye loading
        self._cell_intensities = np.zeros(self.n_cells, dtype=np.float64)
        self._dye_loading = np.clip(self._cell_expr_gcamp * 0.78, 0.45, 1.15)

        # Drug response state
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_onset_rate = 0.05
        self._drug_washout_rate = 0.03
        self._drug_washing_out = False
        self._base_Du = self.Du
        self._base_pacemaker_period = self._pacemaker_period
        self._base_ectopic_period = self._ectopic_period
        self._drug_profiles = {
            "isoproterenol": {"freq_mult": 1.5, "Du_mult": 1.0, "amplitude_mult": 1.0},
            "verapamil": {"freq_mult": 0.7, "Du_mult": 0.6, "amplitude_mult": 0.8},
            "lidocaine": {"freq_mult": 1.0, "Du_mult": 0.4, "amplitude_mult": 1.0},
            "caffeine": {"freq_mult": 1.3, "Du_mult": 0.85, "amplitude_mult": 1.1},
        }
        self._drug_amplitude_mult = 1.0
        self._perfusion_fixed = False
        self._last_perfusion_label = None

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

        # Start quiescent just before primary pacemaker fires so the first step()
        # deterministically nucleates a focal wave at the pacemaker site
        self._pm_phase = 0.96
        self._ec_phase = 0.32
        self._sync_exposed_fields()

        # Viewport coordinate & crop caches
        self._vp_grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._vp_crop_cache: dict[tuple, dict] = {}

        # Optical pipelines
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._pipeline = {
            0: _FastOpticalPipeline(
                psf_sigma=0.48, noise={"photon_scale": 15.0, "read_std": 1.5},
                vignette=0.11, rng_seed=seed + 300),
            1: _FastOpticalPipeline(
                psf_sigma=0.70, noise={"photon_scale": 6.5, "read_std": 1.8},
                vignette=0.11, chromatic=chromatic_fl, rng_seed=seed + 301),
            2: _FastOpticalPipeline(
                psf_sigma=0.58, noise={"photon_scale": 7.5, "read_std": 1.6},
                vignette=0.09, chromatic=chromatic_fl, rng_seed=seed + 302),
        }

        # Modular rig optics declarations (TransmittedOpticsEngine + FPbase spectral mixing)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("gcamp", 1, "GCaMP6f"),
            SampleFluorophore("cx43", 2, "mScarlet3"),
        ]

    # ------------------------------------------------------------------
    # Swirling director field & cell generation
    # ------------------------------------------------------------------

    def _build_director_field(self):
        """Generate a smooth swirling nematic orientation field for myofibrillar sheets."""
        A = self._ATLAS_SIZE
        rng = np.random.default_rng(self._seed + 101)
        g = 12
        q1_lo = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
        q2_lo = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
        bias_angle = rng.uniform(0.0, math.pi)
        q1_lo += 0.16 * math.cos(2.0 * bias_angle)
        q2_lo += 0.16 * math.sin(2.0 * bias_angle)
        q1_lo = cv2.GaussianBlur(q1_lo, (5, 5), 1.30)
        q2_lo = cv2.GaussianBlur(q2_lo, (5, 5), 1.30)

        q1 = cv2.resize(q1_lo, (A, A), interpolation=cv2.INTER_CUBIC)
        q2 = cv2.resize(q2_lo, (A, A), interpolation=cv2.INTER_CUBIC)
        mag = np.hypot(q1, q2) + 1e-6
        self._q1_atlas = (q1 / mag).astype(np.float32)
        self._q2_atlas = (q2 / mag).astype(np.float32)
        self._theta_atlas = (0.5 * np.arctan2(self._q2_atlas, self._q1_atlas)).astype(np.float32)

    def _generate_cells(self, n_cells: int, grid_size: int):
        """Generate organic blue-noise-like packed cardiomyocyte centroids & traits."""
        area_per_cell = (grid_size * grid_size) / max(1, n_cells)
        spacing_y = math.sqrt(area_per_cell * math.sqrt(3.0) / 2.0)
        spacing_x = area_per_cell / spacing_y
        self.cell_radius = math.sqrt(area_per_cell / math.pi) * 0.92

        n_rows = max(2, int(math.ceil(grid_size / spacing_y)))
        n_cols = max(2, int(math.ceil(grid_size / spacing_x)))
        dy = grid_size / n_rows
        dx = grid_size / n_cols

        candidates = []
        for r in range(n_rows):
            x_off = 0.5 * dx if (r % 2 == 1) else 0.0
            for c in range(n_cols):
                x = (c + 0.5) * dx + x_off + self.rng.uniform(-0.36 * dx, 0.36 * dx)
                y = (r + 0.5) * dy + self.rng.uniform(-0.36 * dy, 0.36 * dy)
                x = float(np.clip(x % grid_size, 3.0, grid_size - 3.0))
                y = float(np.clip(y, 3.0, grid_size - 3.0))
                candidates.append([x, y])

        candidates = np.asarray(candidates, dtype=np.float64)
        if len(candidates) > n_cells:
            idx = self.rng.choice(len(candidates), n_cells, replace=False)
            self.centers = candidates[idx]
        else:
            self.centers = candidates
            self.n_cells = len(self.centers)

        A = self._ATLAS_SIZE
        scale_a = A / float(grid_size)
        ix = np.clip((self.centers[:, 0] * scale_a).astype(int), 0, A - 1)
        iy = np.clip((self.centers[:, 1] * scale_a).astype(int), 0, A - 1)
        base_orient = self._theta_atlas[iy, ix]

        trait_rng = np.random.default_rng(self._seed + 202)
        self._cell_orientation = (
            base_orient + trait_rng.normal(0.0, 0.13, self.n_cells)
        ).astype(np.float32)
        self._cell_cos = np.cos(self._cell_orientation).astype(np.float32)
        self._cell_sin = np.sin(self._cell_orientation).astype(np.float32)

        # Strongly elongated spindle cardiomyocytes (aspect ratio 3.2 to 6.0)
        self._cell_aspect = trait_rng.uniform(3.2, 6.0, self.n_cells).astype(np.float32)
        r_perp_base = math.sqrt(area_per_cell / (math.pi * 4.35)) * 1.08
        self._r_perp_base = float(r_perp_base)
        self._cell_width = (
            r_perp_base * trait_rng.uniform(0.76, 1.28, self.n_cells)
        ).astype(np.float32)
        # Gentle organic spindle curvature
        self._cell_curv = trait_rng.normal(0.0, 0.0048, self.n_cells).astype(np.float32)

        # Biological cell-to-cell heterogeneity
        expr = trait_rng.lognormal(mean=0.0, sigma=0.30, size=self.n_cells)
        self._cell_expr_gcamp = np.clip(expr, 0.42, 1.55).astype(np.float32)
        # Phase-contrast optical thickness & refractive contrast per cell
        self._cell_phase_den = trait_rng.normal(0.0, 1.0, self.n_cells).astype(np.float32)
        # Per-cell myofibril & sarcomere maturity
        self._cell_sarc_vis = trait_rng.beta(2.4, 1.3, self.n_cells).astype(np.float32)
        self._cell_sarc_period = (
            2.15 * (1.0 + 0.11 * trait_rng.normal(0.0, 1.0, self.n_cells))
        ).astype(np.float32)
        self._cell_sarc_phase = trait_rng.uniform(0.0, 2.0 * math.pi, self.n_cells).astype(np.float32)
        self._cell_myo_period = trait_rng.uniform(1.65, 2.45, self.n_cells).astype(np.float32)
        self._cell_myo_phase = trait_rng.uniform(0.0, 2.0 * math.pi, self.n_cells).astype(np.float32)

        # Nuclei parameters in exact cell-local (u_par, u_perp) coordinates!
        # ~22% binucleate cardiomyocytes (tandem nuclei along long axis)
        self._cell_binucleate = trait_rng.random(self.n_cells) < 0.22
        self._nuc_off_par = trait_rng.normal(0.0, 2.2, self.n_cells).astype(np.float32)
        self._nuc_off_perp = trait_rng.normal(0.0, 0.50, self.n_cells).astype(np.float32)
        self._nuc_rx = (
            self._cell_width * trait_rng.uniform(0.82, 1.08, self.n_cells)
        ).astype(np.float32)
        self._nuc_ry = (
            self._cell_width * trait_rng.uniform(0.43, 0.58, self.n_cells)
        ).astype(np.float32)
        # 2 nucleoli per nucleus in normalized nuclear coords (n_u, n_v)
        self._nucl1_u = trait_rng.uniform(-0.42, 0.42, self.n_cells).astype(np.float32)
        self._nucl1_v = trait_rng.uniform(-0.36, 0.36, self.n_cells).astype(np.float32)
        self._nucl2_u = trait_rng.uniform(-0.42, 0.42, self.n_cells).astype(np.float32)
        self._nucl2_v = trait_rng.uniform(-0.36, 0.36, self.n_cells).astype(np.float32)
        self._nucl2_has = (trait_rng.random(self.n_cells) < 0.42).astype(np.float32)

        # Cx43 expression heterogeneity
        self._cell_cx43_expr = np.clip(
            trait_rng.lognormal(0.0, 0.28, self.n_cells), 0.48, 1.65
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # High-resolution static tissue atlas (baked once at __init__)
    # ------------------------------------------------------------------

    def _build_tissue_atlas(self):
        """Precompute curved elongated cardiomyocyte syncytium maps at 1024x1024."""
        A = self._ATLAS_SIZE
        W = float(self.width)
        px_per_um = A / W  # 2.0 for 512 um dish

        # ── 1. Multi-scale curvilinear warp field (world um) ──
        warp_rng = np.random.default_rng(self._seed + 222)

        def _octave(ng: int, sig: float) -> np.ndarray:
            n = warp_rng.normal(0.0, 1.0, (ng, ng)).astype(np.float32)
            n = cv2.GaussianBlur(n, (5, 5), sig)
            return cv2.resize(n, (A, A), interpolation=cv2.INTER_CUBIC)

        wx = _octave(8, 1.1) * 1.0 + _octave(18, 1.1) * 0.50 + _octave(40, 1.0) * 0.22
        wy = _octave(8, 1.1) * 1.0 + _octave(18, 1.1) * 0.50 + _octave(40, 1.0) * 0.22
        warp_amp_um = 3.8
        wx *= warp_amp_um / (float(np.std(wx)) + 1e-6)
        wy *= warp_amp_um / (float(np.std(wy)) + 1e-6)

        coords_1d = (np.arange(A, dtype=np.float32) + 0.5) / px_per_um
        yy_um, xx_um = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        xw_um = xx_um + wx
        yw_um = yy_um + wy

        # ── 2. Fast spatial-tiled curved anisotropic Voronoi tessellation ──
        cx = self.centers[:, 0].astype(np.float32)
        cy = self.centers[:, 1].astype(np.float32)
        cos_c = self._cell_cos
        sin_c = self._cell_sin
        inv_l = 1.0 / (self._cell_aspect * self._cell_width)
        inv_w = 1.0 / self._cell_width
        curv = self._cell_curv

        labels = np.zeros((A, A), dtype=np.int16)
        d1_map = np.empty((A, A), dtype=np.float32)
        d2_map = np.empty((A, A), dtype=np.float32)
        u_par_map = np.empty((A, A), dtype=np.float32)
        u_perp_map = np.empty((A, A), dtype=np.float32)

        # Fine 16x16 tiles (64x64 px = 32x32 um each) with tight candidate radius -> ~3x faster init!
        tile_px = 64
        tile_um = tile_px / px_per_um
        search_r = min(115.0, float(np.percentile(self._cell_aspect * self._cell_width, 95)) * 1.85 + tile_um * 0.85)
        search_r2 = search_r * search_r

        rr_base = np.arange(tile_px)[:, None]
        cc_base = np.arange(tile_px)[None, :]

        for y0 in range(0, A, tile_px):
            y1 = min(y0 + tile_px, A)
            cy_tile = (y0 + y1) * 0.5 / px_per_um
            rr = rr_base[: y1 - y0]
            for x0 in range(0, A, tile_px):
                x1 = min(x0 + tile_px, A)
                cx_tile = (x0 + x1) * 0.5 / px_per_um
                cc_i = cc_base[:, : x1 - x0]

                dist2_tile = (cx - cx_tile) ** 2 + (cy - cy_tile) ** 2
                cand = np.flatnonzero(dist2_tile <= search_r2)
                if len(cand) < 4:
                    cand = np.argsort(dist2_tile)[: min(24, self.n_cells)]

                tx = xw_um[y0:y1, x0:x1, None] - cx[cand][None, None, :]
                ty = yw_um[y0:y1, x0:x1, None] - cy[cand][None, None, :]

                cc = cos_c[cand][None, None, :]
                ss = sin_c[cand][None, None, :]
                up = tx * cc + ty * ss
                un = -tx * ss + ty * cc + curv[cand][None, None, :] * (up * up)

                dsq = (up * inv_l[cand][None, None, :]) ** 2 + (un * inv_w[cand][None, None, :]) ** 2

                idx1 = np.argmin(dsq, axis=2)
                min1_sq = dsq[rr, cc_i, idx1]
                u_par_map[y0:y1, x0:x1] = up[rr, cc_i, idx1]
                u_perp_map[y0:y1, x0:x1] = un[rr, cc_i, idx1]
                labels[y0:y1, x0:x1] = cand[idx1].astype(np.int16)

                dsq[rr, cc_i, idx1] = 1e12
                min2_sq = np.min(dsq, axis=2)

                d1_map[y0:y1, x0:x1] = np.sqrt(np.maximum(min1_sq, 0.0))
                d2_map[y0:y1, x0:x1] = np.sqrt(np.maximum(min2_sq, 0.0))

        self._labels_atlas = labels
        gap = np.maximum(d2_map - d1_map, 0.0)

        # ── 3. Multi-scale noise textures (shared across channels) ──
        tex_rng = np.random.default_rng(self._seed + 333)
        fine_noise = cv2.GaussianBlur(
            cv2.resize(tex_rng.normal(0.0, 1.0, (320, 320)).astype(np.float32),
                       (A, A), interpolation=cv2.INTER_CUBIC),
            (0, 0), 0.9,
        )
        med_noise = cv2.GaussianBlur(
            cv2.resize(tex_rng.normal(0.0, 1.0, (96, 96)).astype(np.float32),
                       (A, A), interpolation=cv2.INTER_CUBIC),
            (0, 0), 1.6,
        )
        coarse_noise = _octave(24, 1.2)
        fine_noise /= float(np.std(fine_noise)) + 1e-6
        med_noise /= float(np.std(med_noise)) + 1e-6
        coarse_noise /= float(np.std(coarse_noise)) + 1e-6

        # ── 4. Tight confluent intercellular seams & rare tiny vacuole-like gaps ──
        # Real confluent iPSC-CM sheets are tightly packed, interdigitated fibrous
        # syncytia without wide chalky borders or empty black trenches between cells.
        seam_w_bf = np.clip(0.085 + 0.035 * med_noise, 0.045, 0.14)
        cleft_bf = _smoothstep(0.0, seam_w_bf, gap)
        seam_w_gc = np.clip(0.075 + 0.030 * med_noise, 0.040, 0.13)
        cleft_gc = _smoothstep(0.0, seam_w_gc, gap)

        # Very rare tiny substrate slits only where diverging fiber tips pull apart
        pocket_thresh = 2.45 + 0.24 * np.tanh(coarse_noise * 0.85)
        reach = _smoothstep(pocket_thresh, pocket_thresh - 0.28, d1_map)

        cell_mask_bf = (cleft_bf * reach).astype(np.float32)
        # In widefield GCaMP, tightly apposed cell borders stay continuous (~28% floor)
        cell_mask_gc = ((0.28 + 0.72 * cleft_gc) * reach).astype(np.float32)

        # Asymmetric optical thickness T per cell: adjacent overlapping myocytes
        # differ strongly in refractive thickness -> realistic asymmetric phase ridges!
        soma_dome = np.exp(-0.52 * (d1_map ** 1.55)).astype(np.float32)
        per_cell_den = self._cell_phase_den[labels]
        cell_opl = np.clip(0.92 + 0.36 * per_cell_den, 0.36, 1.65)
        T_body = (0.72 + 0.28 * cleft_bf) * reach * (0.44 + 0.56 * soma_dome) * cell_opl

        # ── 5. End-to-end vs lateral boundary orientation (Cx43 intercalated discs) ──
        gx = cv2.Sobel(gap, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gap, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy) + 1e-6
        nx = gx / gmag
        ny = gy / gmag
        cell_dir_x = self._cell_cos[labels]
        cell_dir_y = self._cell_sin[labels]
        end_align = np.abs(nx * cell_dir_x + ny * cell_dir_y).astype(np.float32)

        # ── 6. Exact cell-centered oval / binucleate nuclei, nucleoli & granules ──
        # Computed analytically in exact cell-local (u_par, u_perp) coordinates so
        # every single nucleus sits naturally inside its warped elongated spindle belly!
        is_bi = self._cell_binucleate[labels]
        rx_map = np.where(is_bi, self._nuc_rx[labels] * 0.82, self._nuc_rx[labels])
        ry_map = np.where(is_bi, self._nuc_ry[labels] * 0.85, self._nuc_ry[labels])
        off_p = self._nuc_off_par[labels]
        off_n = self._nuc_off_perp[labels]
        bi_shift = self._nuc_rx[labels] * 1.15

        # Distance^2 to nucleus center (for binucleate: min of tandem pair)
        du_single = (u_par_map - off_p) / np.maximum(rx_map, 1.5)
        dv_single = (u_perp_map - off_n) / np.maximum(ry_map, 1.0)
        r2_single = du_single * du_single + dv_single * dv_single

        du_bi1 = (u_par_map - (off_p - bi_shift)) / np.maximum(rx_map, 1.5)
        du_bi2 = (u_par_map - (off_p + bi_shift)) / np.maximum(rx_map, 1.5)
        r2_bi1 = du_bi1 * du_bi1 + dv_single * dv_single
        r2_bi2 = du_bi2 * du_bi2 + dv_single * dv_single
        # Use whichever tandem lobe is closer
        use_lobe2 = r2_bi2 < r2_bi1
        r2_bi = np.minimum(r2_bi1, r2_bi2)
        du_bi = np.where(use_lobe2, du_bi2, du_bi1)

        nuc_r2 = np.where(is_bi, r2_bi, r2_single)
        nuc_du = np.where(is_bi, du_bi, du_single)
        nuc_dv = dv_single
        # Slight organic nuclear contour irregularity
        nuc_r = np.sqrt(np.maximum(nuc_r2, 0.0)) + 0.05 * fine_noise

        # Clip softly inside cell so nuclei never cross cell-cell seams
        inner_safe = _smoothstep(0.03, 0.16, gap) * reach
        nuc_bf = _smoothstep(1.06, 0.72, nuc_r) * inner_safe
        # Soft, feathered oval nuclear shadow for GCaMP6f (diffuse edges, clearly visible!)
        nuc_gcamp = cv2.GaussianBlur(
            _smoothstep(1.18, 0.50, nuc_r) * inner_safe, (0, 0), 1.65
        )
        # Subtle nuclear envelope rim in phase-contrast
        nuc_rim = (np.exp(-((nuc_r - 0.98) / 0.11) ** 2) * inner_safe).astype(np.float32)

        # 1-2 crisp small phase-dark nucleoli centered inside each oval nucleus
        n1_u = self._nucl1_u[labels]
        n1_v = self._nucl1_v[labels]
        n2_u = self._nucl2_u[labels]
        n2_v = self._nucl2_v[labels]
        has2 = self._nucl2_has[labels]
        # Normalized radius ~0.22 of nuclear minor axis (~1.0-1.3 um diameter)
        d_nucl1 = ((nuc_du - n1_u) * 1.45) ** 2 + ((nuc_dv - n1_v) * 0.95) ** 2
        d_nucl2 = ((nuc_du - n2_u) * 1.45) ** 2 + ((nuc_dv - n2_v) * 0.95) ** 2
        nucl1 = np.exp(-d_nucl1 / 0.065)
        nucl2 = np.exp(-d_nucl2 / 0.055) * has2
        nucleolus = (np.maximum(nucl1, nucl2) * nuc_bf).astype(np.float32)

        # Dense perinuclear & inter-myofibrillar mitochondrial/organelle granules!
        # Real iPSC-CM phase micrographs show abundant fine phase-dark mitochondria
        # and glistening phase-bright micro-vesicles aligned along the spindle belly.
        perinuc_zone = (
            _smoothstep(0.84, 1.08, nuc_r)
            * _smoothstep(3.10, 1.50, nuc_r)
            * _smoothstep(1.55, 0.72, np.abs(nuc_dv))
            * cell_mask_bf
        )
        gran_rng = np.random.default_rng(self._seed + 5151)
        gran_hi = gran_rng.normal(0.0, 1.0, (A, A)).astype(np.float32)
        gran_hi = cv2.GaussianBlur(gran_hi, (3, 3), 0.72)
        gran_hi /= float(np.std(gran_hi)) + 1e-6
        gran_med = cv2.resize(
            gran_rng.normal(0.0, 1.0, (A // 2, A // 2)).astype(np.float32),
            (A, A), interpolation=cv2.INTER_LINEAR,
        )
        gran_med = cv2.GaussianBlur(gran_med, (3, 3), 0.75)
        gran_med /= float(np.std(gran_med)) + 1e-6

        gran_dark_peri = _smoothstep(0.65, 1.95, gran_hi) * perinuc_zone
        gran_dark_cyto = _smoothstep(1.05, 2.25, gran_hi) * cell_mask_bf * (1.0 - nuc_bf) * 0.62
        gran_dark_coarse = _smoothstep(1.15, 2.35, gran_med) * perinuc_zone * 0.55
        granules = (gran_dark_peri + gran_dark_cyto + gran_dark_coarse).astype(np.float32)

        # Tiny bright refractile phase-positive micro-vesicles / lipid puncta
        bright_specks = (
            _smoothstep(1.55, 2.65, -gran_hi) * perinuc_zone
            + _smoothstep(1.95, 2.95, -gran_hi) * cell_mask_bf * (1.0 - nuc_bf) * 0.45
        ).astype(np.float32)

        # Occasional smooth phase-flat ovoid vacuoles / culture droplets (authentic iPSC-CM feature)
        vacuoles = np.zeros((A, A), dtype=np.float32)
        for _ in range(10):
            vx = int(gran_rng.integers(28, A - 28))
            vy = int(gran_rng.integers(28, A - 28))
            vrx = int(gran_rng.integers(7, 15))
            vry = int(gran_rng.integers(5, 11))
            vang = float(gran_rng.uniform(0.0, 180.0))
            cv2.ellipse(vacuoles, (vx, vy), (vrx, vry), vang, 0.0, 360.0, 1.0, -1, cv2.LINE_AA)
        vacuoles = cv2.GaussianBlur(vacuoles, (0, 0), 1.4)
        vac_rim = np.clip(_blur(vacuoles, 2.2) - vacuoles, 0.0, None)

        # Sparse tiny bright phase-refractile rounding blebs / culture debris
        blebs = np.zeros((A, A), dtype=np.float32)
        for _ in range(18):
            bx = int(gran_rng.integers(14, A - 14))
            by = int(gran_rng.integers(14, A - 14))
            br = int(gran_rng.integers(2, 4))
            cv2.circle(blebs, (bx, by), br, float(gran_rng.uniform(0.55, 1.0)), -1, cv2.LINE_AA)
        blebs = cv2.GaussianBlur(blebs, (0, 0), 0.95)

        # ── 7. Longitudinal myofibril bundles & crisp transverse sarcomeric striations ──
        myo_per = self._cell_myo_period[labels]
        myo_ph = self._cell_myo_phase[labels]
        # Gently wavy longitudinal myofibrils flowing around the nucleus
        myo_coord = u_perp_map + 0.85 * med_noise
        myo_strands = (
            0.60 * np.sin((2.0 * math.pi / myo_per) * myo_coord + myo_ph)
            + 0.40 * np.sin((2.0 * math.pi / (myo_per * 1.63)) * myo_coord + 1.8 * myo_ph)
        ).astype(np.float32)

        bundle_env = np.clip(0.76 + 0.48 * np.tanh(med_noise * 0.85), 0.25, 1.28).astype(np.float32)
        cyto_no_nuc = cell_mask_bf * (1.0 - 0.90 * nuc_bf)

        # Crisp ladder-like transverse sarcomeric Z-disc cross-striations (~1.9-2.2 um)
        sarc_per = self._cell_sarc_period[labels]
        sarc_ph = self._cell_sarc_phase[labels]
        sarc_vis = self._cell_sarc_vis[labels]
        sarc_arg = (2.0 * math.pi / sarc_per) * (u_par_map + 0.22 * fine_noise) + sarc_ph
        # Sharpened Z-disc profile (fundamental + 2nd harmonic) for crisp dark Z-lines
        sarc_wave = (0.74 * np.sin(sarc_arg) + 0.26 * np.sin(2.0 * sarc_arg)).astype(np.float32)
        myo_ridge = np.clip(0.56 + 0.44 * myo_strands, 0.0, 1.0)
        sarcomeres = (sarc_wave * sarc_vis * bundle_env * myo_ridge * cyto_no_nuc).astype(np.float32)
        myofibrils = (myo_strands * bundle_env * cyto_no_nuc).astype(np.float32)

        # ── 8. Bake Mode 0: Phase-Contrast Base Atlas (float32, 0..255) ──
        # Optical path length T: asymmetric overlapping fiber thickness + myofibril ridges
        # + elongated bright/dark phase streaks along curved myofiber edges
        T_total = (
            T_body
            + 0.22 * myofibrils
            + 0.09 * sarcomeres
            + 0.10 * nuc_bf
            - 0.11 * granules
            + 0.18 * vacuoles
        ).astype(np.float32)

        # Multi-scale physical phase-contrast halo: blur(T) - T
        halo_fine = _blur(T_total, 1.15 * px_per_um) - T_total
        halo_broad = _blur(T_total, 3.10 * px_per_um) - T_total

        # Asymmetric directional phase-ring optical relief along fiber margins
        dT_x = cv2.Sobel(T_total, cv2.CV_32F, 1, 0, ksize=3)
        dT_y = cv2.Sobel(T_total, cv2.CV_32F, 0, 1, ksize=3)
        relief = _blur(0.72 * dT_x + 0.69 * dT_y, 0.70 * px_per_um)

        # Intermittent slender silvery phase-bright ridges along elevated fiber margins
        # (matching real confluent iPSC-CM phase contrast where only steeper overlapping
        # fiber edges glint bright silver rather than every Voronoi edge!)
        ridge_mask = np.exp(-((gap / 0.075) ** 2)) * reach
        edge_glint = (
            ridge_mask
            * _smoothstep(0.15, 0.95, np.abs(relief) * 2.2 + 0.45 * med_noise + 0.35 * per_cell_den)
            * _smoothstep(-0.20, 0.75, coarse_noise + 0.4 * med_noise)
        ).astype(np.float32)

        # Build authentic inverted phase-contrast gray field (~122 midtone)
        bf = np.full((A, A), 122.0, dtype=np.float32)
        bf += (1.0 - reach) * 10.0
        # Cell body phase darkness + rich per-cell refractive heterogeneity
        bf -= T_body * 17.5
        bf += cell_mask_bf * per_cell_den * 12.5
        # Physical phase halos + directional relief + intermittent silvery fiber edge glints
        bf += halo_fine * 74.0 + halo_broad * 38.0 + relief * 24.0
        bf += _blur(edge_glint, 0.75 * px_per_um) * 72.0
        # Delicate dark intercellular contact shadow (organic, non-uniform)
        soft_seam = np.exp(-((gap / 0.055) ** 2)) * reach * (0.55 + 0.45 * np.tanh(med_noise))
        bf -= soft_seam * 22.0
        # Crisp longitudinal myofibril relief + prominent transverse sarcomeric Z-discs
        bf += myofibrils * 14.0
        bf += sarcomeres * 16.5
        # Smooth phase-flat oval nuclei with granular chromatin, subtle rim & crisp dark nucleoli
        bf += nuc_bf * 14.0
        bf += nuc_bf * fine_noise * 4.2
        bf -= nuc_rim * 18.0
        bf -= nucleolus * 42.0
        # Abundant crisp perinuclear & cytoplasmic phase-dark mitochondria + bright micro-vesicles
        bf -= granules * 38.0
        bf += bright_specks * 42.0
        # Fine photographic cytoplasmic micro-texture
        bf += cyto_no_nuc * fine_noise * 5.2
        bf += cyto_no_nuc * med_noise * 4.5
        # Smooth phase-flat vacuoles with delicate dark rim
        bf = bf * (1.0 - 0.65 * vacuoles) + (114.0 + 3.0 * fine_noise) * (0.65 * vacuoles)
        bf -= vac_rim * 34.0
        # Sparse bright refractile rounding blebs (haloed)
        bleb_halo = _blur(blebs, 2.0 * px_per_um)
        bf += blebs * 62.0 + bleb_halo * 22.0

        self._bf_base_atlas = np.clip(bf, 12.0, 248.0).astype(np.float32)
        # Physiological OPL & sarcomeric shortening modulation during systolic contraction
        self._bf_strain_mod_atlas = (
            halo_fine * 20.0 + myofibrils * 4.5 + sarcomeres * 5.8 + edge_glint * 14.0
        ).astype(np.float32)

        # ── 8b. Bake physical transmitted optical fields (OPD, absorb, scatter) ──
        opd_atlas = (
            0.56 * T_body
            - 0.14 * soft_seam
            + 0.085 * myofibrils
            + 0.072 * sarcomeres
            + 0.15 * nuc_bf
            + 0.12 * nuc_rim
            + 0.34 * nucleolus
            + 0.14 * granules
            - 0.10 * bright_specks
            + 0.16 * edge_glint
            + 0.44 * blebs
            + cyto_no_nuc * (0.026 * med_noise + 0.015 * fine_noise)
            + (1.0 - reach) * (0.008 * fine_noise)
        ).astype(np.float32)
        np.clip(opd_atlas, 0.0, None, out=opd_atlas)

        abs_atlas = (
            0.052 * T_body
            + 0.088 * soft_seam
            + 0.045 * np.abs(sarcomeres)
            + 0.095 * nuc_rim
            + 0.25 * nucleolus
            + 0.15 * granules
            + 0.08 * blebs
        ).astype(np.float32)
        np.clip(abs_atlas, 0.0, None, out=abs_atlas)

        scat_atlas = (
            0.14 * soft_seam
            + 0.16 * nuc_rim
            + 0.34 * nucleolus
            + 0.28 * granules
            + 0.36 * bright_specks
            + 0.24 * edge_glint
            + 0.52 * blebs
        ).astype(np.float32)
        np.clip(scat_atlas, 0.0, None, out=scat_atlas)

        self._opd_atlas = opd_atlas
        self._absorb_atlas = abs_atlas
        self._scatter_atlas = scat_atlas
        self._opd_strain_mod_atlas = (
            0.105 * T_body + 0.058 * myofibrils + 0.055 * sarcomeres
        ).astype(np.float32)

        # ── 9. Bake Mode 1: GCaMP6f Static Cytoplasmic Map (float32) ──
        expr_map = self._cell_expr_gcamp[labels]
        # Confluent elongated myocyte bodies with subtle perinuclear thickness peak
        cyto_profile = (0.54 + 0.46 * soma_dome) * cell_mask_gc
        # Rich longitudinal myofibril tracks + visible transverse sarcomeric striations
        cyto_tex = (
            1.0
            + 0.28 * myo_strands * (1.0 - 0.82 * nuc_gcamp)
            + 0.24 * sarcomeres
            + 0.14 * med_noise
            + 0.06 * fine_noise
            - 0.10 * granules
        )
        cyto_tex = np.clip(cyto_tex, 0.36, 1.72)
        # Feathered widefield oval nuclear exclusion (~60% dimmer oval, never a hard pinhole)
        nuc_excl = 1.0 - (0.60 + 0.06 * np.tanh(fine_noise * 0.7)) * nuc_gcamp
        self._gcamp_cyto_atlas = (
            cyto_profile * expr_map * cyto_tex * nuc_excl
        ).astype(np.float32)

        # ── 10. Bake Mode 2: Cx43 / N-Cadherin Intercalated Discs (float32, 0..255) ──
        mem_rng = np.random.default_rng(self._seed + 444)
        cx_expr = self._cell_cx43_expr[labels]

        # Crisp organic stepped boundary ribbons along tight gap ~ 0
        bnd_thin = np.exp(-((gap / 0.072) ** 2)) * reach
        bnd_disc = np.exp(-((gap / 0.145) ** 2)) * reach

        # High-frequency discrete Cx43 gap-junctional plaque puncta (NOT blurry paint blobs!)
        plaque_hi = cv2.resize(
            mem_rng.normal(0.0, 1.0, (360, 360)).astype(np.float32),
            (A, A), interpolation=cv2.INTER_CUBIC,
        )
        plaque_hi = cv2.GaussianBlur(plaque_hi, (3, 3), 0.75)
        plaque_hi /= float(np.std(plaque_hi)) + 1e-6
        plaques_bright = _smoothstep(0.35, 1.65, plaque_hi)
        plaques_fine = _smoothstep(0.15, 1.35, fine_noise)

        # End-to-end intercalated discs: bright punctate stepped gap-junction plaques
        endcap_weight = _smoothstep(0.46, 0.86, end_align)
        intercalated_discs = bnd_disc * endcap_weight * (0.24 + 1.25 * plaques_bright)
        # Lateral borders: delicate N-cadherin ribbon + sparse punctate lateral Cx43 plaques
        lateral_junctions = bnd_thin * (1.0 - 0.45 * endcap_weight) * (0.24 + 0.85 * plaques_fine)

        # Sparse trafficking Cx43 vesicles in perinuclear cytoplasm
        vesicles = np.zeros((A, A), dtype=np.float32)
        n_ves = max(140, int(self.n_cells * 7))
        vys = mem_rng.integers(4, A - 4, n_ves)
        vxs = mem_rng.integers(4, A - 4, n_ves)
        for vy, vx in zip(vys, vxs):
            if cell_mask_bf[vy, vx] > 0.5 and nuc_bf[vy, vx] < 0.25:
                vr = int(mem_rng.integers(1, 3))
                cv2.circle(vesicles, (int(vx), int(vy)), vr, float(mem_rng.uniform(0.45, 1.0)), -1, cv2.LINE_AA)
        vesicles = cv2.GaussianBlur(vesicles, (0, 0), 0.75) * cyto_no_nuc

        mem = np.full((A, A), 3.8, dtype=np.float32)
        mem += cell_mask_bf * cx_expr * (6.5 + 2.5 * med_noise) * (1.0 - 0.52 * nuc_gcamp)
        mem += vesicles * cx_expr * 40.0
        mem += lateral_junctions * cx_expr * 92.0
        mem += intercalated_discs * cx_expr * 188.0
        mem += 0.14 * _blur(mem, 2.0 * px_per_um) + 0.05 * _blur(mem, 6.0 * px_per_um)
        self._mem_base_atlas = np.clip(mem, 0.0, 248.0).astype(np.float32)

        # Smooth elastic contraction pull vectors along cell long axes
        pull_mag = np.clip(
            u_par_map / (self._cell_aspect[labels] * self._cell_width[labels] + 1e-4),
            -1.0, 1.0,
        )
        pull_x = _blur(pull_mag * cell_dir_x * cell_mask_bf, 3.2 * px_per_um)
        pull_y = _blur(pull_mag * cell_dir_y * cell_mask_bf, 3.2 * px_per_um)
        self._pull_x_atlas = pull_x.astype(np.float32)
        self._pull_y_atlas = pull_y.astype(np.float32)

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
        self._strain_pde[:] = 0.0
        self._pm_phase = 0.0
        self._ec_phase = 0.32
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
    # Continuous anisotropic cardiac PDE dynamics
    # ------------------------------------------------------------------

    def _evolve_continuous(self, dt_eff: float):
        """Advance Aliev-Panfilov electrophysiology + Ca2+ + mechanical strain smoothly."""
        if dt_eff <= 0.0 or self._perfusion_fixed:
            return

        tau_total = float(dt_eff) * self._tau_per_dt
        du_mult = max(0.15, float(self.Du))
        dt_max = 0.092 / max(du_mult, 0.5)
        n_sub = max(1, int(math.ceil(tau_total / dt_max)))
        dt_tau = tau_total / n_sub
        dt_sub_clock = float(dt_eff) / n_sub

        pm_rate = 1.0 / max(0.25, self._beat_dt_unit * self._pacemaker_period)
        ec_rate = 1.0 / max(0.25, self._beat_dt_unit * self._ectopic_period)

        u = self._u
        v = self._v
        ca = self._ca_pde
        strain = self._strain_pde
        Dxx, Dyy, Dxy = self._Dxx, self._Dyy, self._Dxy
        k, a, eps0, mu1, mu2 = (
            self._ap_k, self._ap_a, self._ap_eps0, self._ap_mu1, self._ap_mu2
        )
        pm_mask = self._pm_mask_pde
        ec_mask = self._ec_mask_pde
        stim = self._stim_mask_pde

        for _ in range(n_sub):
            self._pm_phase += dt_sub_clock * pm_rate
            if self._pm_phase >= 1.0:
                self._pm_phase -= math.floor(self._pm_phase)
                if float(v[pm_mask].mean()) < 0.45:
                    u[pm_mask] = np.maximum(u[pm_mask], 0.96)

            if self._ectopic_active:
                self._ec_phase += dt_sub_clock * ec_rate
                if self._ec_phase >= 1.0:
                    self._ec_phase -= math.floor(self._ec_phase)
                    if float(v[ec_mask].mean()) < 0.45:
                        u[ec_mask] = np.maximum(u[ec_mask], 0.96)

            if stim is not None:
                excitable = stim & (v < 0.32) & (u < 0.75)
                if np.any(excitable):
                    u[excitable] = np.minimum(1.0, u[excitable] + 0.55 * dt_tau * self._stim_strength)

            up = np.pad(u, 1, mode="edge")
            uxx = up[1:-1, 2:] + up[1:-1, :-2] - 2.0 * u
            uyy = up[2:, 1:-1] + up[:-2, 1:-1] - 2.0 * u
            uxy = 0.25 * (up[2:, 2:] - up[2:, :-2] - up[:-2, 2:] + up[:-2, :-2])
            diff = du_mult * (Dxx * uxx + Dyy * uyy + 2.0 * Dxy * uxy)

            du = diff - k * u * (u - a) * (u - 1.0) - u * v
            eps = eps0 + mu1 * v / (u + mu2)
            dv = eps * (-v - k * u * (u - a - 1.0))

            u = np.clip(u + dt_tau * du, 0.0, 1.15)
            v = np.clip(v + dt_tau * dv, 0.0, 4.0)

            drive = np.maximum(u - 0.22, 0.0)
            dca = 0.78 * drive * (1.0 - ca) - 0.095 * ca
            ca = np.clip(ca + dt_tau * dca, 0.0, 1.0)

            # Physiological asymmetric electromechanical coupling:
            # brisk systolic shortening following Ca2+ upstroke, smoother lusitropic relaxation
            diff_cs = ca - strain
            strain += dt_tau * np.where(diff_cs > 0.0, 0.46 * diff_cs, 0.20 * diff_cs)

        self._u = u
        self._v = v
        self._ca_pde = ca
        self._strain_pde = np.clip(strain, 0.0, 1.0)
        self._time += float(dt_eff)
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
    # Temperature & Perfusion coupling
    # ------------------------------------------------------------------

    def _temp_rate_factor(self) -> float:
        """Beating-rate multiplier (Q10 ≈ 2.5 around 37°C)."""
        return self._temp_q10_factor(
            q10=2.5, t_ref=37.0, cold_cutoff=15.0, cold_floor=0.05,
            heat_cutoff=42.0, heat_slope=0.3, heat_floor=0.1,
        )

    def _sync_perfusion_device(self):
        """Couple Perfusion state device (if changed) to cardiac pharmacology."""
        perf = self.state_devices.get("Perfusion")
        if not perf:
            return
        label = perf.get("label", perf.get("Label", ""))
        if label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label
        if label == "Drug":
            self._perfusion_fixed = False
            if not self._drug_active or self._drug_washing_out:
                self.apply_drug("isoproterenol")
        elif label == "Drug_B":
            self._perfusion_fixed = False
            if self._drug_name != "verapamil" or self._drug_washing_out:
                self.apply_drug("verapamil")
        elif label == "Wash":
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
        """Advance continuous PDE + SLM pacing + drug kinetics for RealtimeEngine."""
        self.step(dt)

    # ------------------------------------------------------------------
    # Viewport geometry & cached static crop helper
    # ------------------------------------------------------------------

    def _viewport_params(self) -> tuple[float, float, float, int, int]:
        vb = self._viewport_bounds()
        return vb.x0, vb.y0, vb.scale, vb.out_h, vb.out_w

    def _crop_world_array(self, arr: np.ndarray, x0: float, y0: float,
                          fov_world: float, out_w: int, out_h: int,
                          interp: int = cv2.INTER_LINEAR) -> np.ndarray:
        ah, aw = arr.shape[:2]
        sx = aw / float(self.width)
        sy = ah / float(self.height)
        fx0 = x0 * sx
        fy0 = y0 * sy
        fw = fov_world * sx
        fh = fov_world * sy
        ix0, iy0 = int(round(fx0)), int(round(fy0))
        iw, ih = max(1, int(round(fw))), max(1, int(round(fh)))
        if (abs(fx0 - ix0) < 0.05 and abs(fy0 - iy0) < 0.05
                and abs(fw - iw) < 0.05 and abs(fh - ih) < 0.05
                and ix0 >= 0 and iy0 >= 0 and ix0 + iw <= aw and iy0 + ih <= ah):
            sub = arr[iy0:iy0 + ih, ix0:ix0 + iw]
            if sub.shape[0] == out_h and sub.shape[1] == out_w:
                return sub
            use_interp = cv2.INTER_AREA if (interp != cv2.INTER_NEAREST and iw > out_w) else interp
            return cv2.resize(sub, (out_w, out_h), interpolation=use_interp)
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

    def _get_vp_static(self, x0: float, y0: float, fov_world: float,
                       out_w: int, out_h: int) -> dict:
        key = (round(x0, 2), round(y0, 2), round(fov_world, 2), out_w, out_h)
        entry = self._vp_crop_cache.get(key)
        if entry is not None:
            return entry
        if len(self._vp_crop_cache) >= 6:
            self._vp_crop_cache.clear()
        entry = {
            "bf": self._crop_world_array(self._bf_base_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "bf_mod": self._crop_world_array(self._bf_strain_mod_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "opd": self._crop_world_array(self._opd_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "absorb": self._crop_world_array(self._absorb_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "scatter": self._crop_world_array(self._scatter_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "opd_mod": self._crop_world_array(self._opd_strain_mod_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "gcamp_cyto": self._crop_world_array(self._gcamp_cyto_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "mem": self._crop_world_array(self._mem_base_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "labels": self._crop_world_array(self._labels_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_NEAREST),
            "pull_x": self._crop_world_array(self._pull_x_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
            "pull_y": self._crop_world_array(self._pull_y_atlas, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR),
        }
        self._vp_crop_cache[key] = entry
        return entry

    def _get_base_grid(self, out_h: int, out_w: int) -> tuple[np.ndarray, np.ndarray]:
        key = (out_h, out_w)
        grid = self._vp_grid_cache.get(key)
        if grid is None:
            gy, gx = np.mgrid[:out_h, :out_w].astype(np.float32)
            grid = (gx, gy)
            self._vp_grid_cache[key] = grid
        return grid

    def _apply_contraction_warp(self, img_f: np.ndarray, strain_vp: np.ndarray,
                                pull_x: np.ndarray, pull_y: np.ndarray,
                                scale: float) -> np.ndarray:
        """Apply smooth mechanical contraction displacement along myofibril axes."""
        if float(strain_vp.max()) < 0.015:
            return img_f
        out_h, out_w = img_f.shape[:2]
        gx, gy = self._get_base_grid(out_h, out_w)
        amp_px = 3.2 * scale
        map_x = gx + (strain_vp * pull_x * amp_px)
        map_y = gy + (strain_vp * pull_y * amp_px)
        return cv2.remap(
            img_f, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    # ------------------------------------------------------------------
    # Direct-to-viewport 2D sensor renderers (3x faster than 3-channel)
    # ------------------------------------------------------------------

    def _render_bf_viewport(self, vp: dict, x0: float, y0: float,
                            fov_world: float, scale: float,
                            out_w: int, out_h: int) -> np.ndarray:
        """Mode 0: Phase-contrast cardiomyocyte monolayer with mechanical contraction."""
        strain_vp = self._crop_world_array(
            self._strain_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC
        )
        np.clip(strain_vp, 0.0, 1.0, out=strain_vp)

        body = self._apply_contraction_warp(
            vp["bf"], strain_vp, vp["pull_x"], vp["pull_y"], scale
        )
        if float(strain_vp.max()) > 0.015:
            body = body + strain_vp * vp["bf_mod"]

        return np.clip(body, 0.0, 255.0).astype(np.uint8)

    def _render_gcamp_viewport(self, vp: dict, x0: float, y0: float,
                               fov_world: float, scale: float,
                               out_w: int, out_h: int) -> np.ndarray:
        """Mode 1: GCaMP6f cytoplasmic calcium transient fluorescence."""
        # Slight PDE pre-blur softens wavefront edge for realistic widefield glow
        ca_soft = cv2.GaussianBlur(self._ca_pde, (0, 0), 1.1)
        ca_vp = self._crop_world_array(
            ca_soft, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC
        )
        np.clip(ca_vp, 0.0, 1.0, out=ca_vp)

        # Blend smooth propagating wavefront with per-cell coherent Ca2+ level
        cell_ca_raw = self._ca_pde[self._cell_m_y, self._cell_m_x]
        cell_ca_vp = cell_ca_raw[vp["labels"]]
        wave = (0.76 * ca_vp + 0.24 * cell_ca_vp).astype(np.float32)

        # Resting diastolic baseline F0 (~14% of peak) + systolic transient
        amp = float(self._drug_amplitude_mult)
        sig = vp["gcamp_cyto"] * (0.14 + 1.06 * wave * amp)

        # Match contraction warp so multi-channel overlays stay registered
        strain_vp = self._crop_world_array(
            self._strain_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR
        )
        np.clip(strain_vp, 0.0, 1.0, out=strain_vp)
        sig = self._apply_contraction_warp(
            sig, strain_vp, vp["pull_x"], vp["pull_y"], scale
        )

        # Soft widefield epifluorescence bloom / out-of-focus scatter
        bloom_med = _blur(sig, 6.0 * scale)
        bloom_wide = _blur(sig, 16.0 * scale)
        sig = sig + 0.24 * bloom_med + 0.10 * bloom_wide

        # Filmic Reinhard highlight rolloff preserves nuclear shadows & myofibril
        # detail even inside the brightest systolic cells (never flat neon polygons!)
        sig_tone = sig / (1.0 + 0.34 * sig)
        img_f = 4.2 + sig_tone * 226.0
        return np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    def _render_mem_viewport(self, vp: dict, x0: float, y0: float,
                             fov_world: float, scale: float,
                             out_w: int, out_h: int) -> np.ndarray:
        """Mode 2: Cx43 / N-cadherin intercalated disc junction fluorescence."""
        strain_vp = self._crop_world_array(
            self._strain_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_LINEAR
        )
        np.clip(strain_vp, 0.0, 1.0, out=strain_vp)
        mem = self._apply_contraction_warp(
            vp["mem"], strain_vp, vp["pull_x"], vp["pull_y"], scale
        )
        return np.clip(mem, 0.0, 255.0).astype(np.uint8)

    # ------------------------------------------------------------------
    # Modular rig optics hooks
    # ------------------------------------------------------------------

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField with live contractile strain."""
        x0, y0, scale, out_h, out_w = self._viewport_params()
        fov_world = out_w / scale
        vp = self._get_vp_static(x0, y0, fov_world, out_w, out_h)

        strain_vp = self._crop_world_array(
            self._strain_pde, x0, y0, fov_world, out_w, out_h, cv2.INTER_CUBIC
        )
        np.clip(strain_vp, 0.0, 1.0, out=strain_vp)

        if float(strain_vp.max()) >= 0.015:
            gx, gy = self._get_base_grid(out_h, out_w)
            amp_px = np.float32(3.2 * scale)
            map_x = gx + (strain_vp * vp["pull_x"] * amp_px)
            map_y = gy + (strain_vp * vp["pull_y"] * amp_px)
            opd = cv2.remap(vp["opd"], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            absorb = cv2.remap(vp["absorb"], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            scatter = cv2.remap(vp["scatter"], map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            opd = np.clip(opd + strain_vp * vp["opd_mod"], 0.0, None)
        else:
            opd = vp["opd"].copy()
            absorb = vp["absorb"].copy()
            scatter = vp["scatter"].copy()

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=scale,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark pedestal or noise."""
        if mode_id in (1, 2):
            x0, y0, scale, out_h, out_w = self._viewport_params()
            fov_world = out_w / scale
            vp = self._get_vp_static(x0, y0, fov_world, out_w, out_h)
            if mode_id == 1:
                raw = self._render_gcamp_viewport(vp, x0, y0, fov_world, scale, out_w, out_h).astype(np.float32)
            else:
                raw = self._render_mem_viewport(vp, x0, y0, fov_world, scale, out_w, out_h).astype(np.float32)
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

        x0, y0, scale, out_h, out_w = self._viewport_params()
        fov_world = out_w / scale
        vp = self._get_vp_static(x0, y0, fov_world, out_w, out_h)
        self._last_was_direct_vp = True

        if mode == 0:
            return self._render_bf_viewport(vp, x0, y0, fov_world, scale, out_w, out_h)
        elif mode == 1:
            return self._render_gcamp_viewport(vp, x0, y0, fov_world, scale, out_w, out_h)
        elif mode == 2:
            return self._render_mem_viewport(vp, x0, y0, fov_world, scale, out_w, out_h)
        return self._render_bf_viewport(vp, x0, y0, fov_world, scale, out_w, out_h)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        if self._last_was_direct_vp:
            return full
        return super()._crop_fov(full)

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Handle SLM optogenetic pacing mask — map viewport mask to world & PDE grids."""
        if mask is not None and np.any(mask):
            world_mask = self._map_slm_to_world(mask)
            self._stim_mask = cv2.resize(
                world_mask.astype(np.uint8), (self.SIM_SIZE, self.SIM_SIZE),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            self._stim_mask_pde = cv2.resize(
                world_mask.astype(np.uint8), (self._PDE_N, self._PDE_N),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            self._stim_mask = None
            self._stim_mask_pde = None

    def reset(self, seed: int = None):
        super().reset(seed)
        self._u[:] = 0.0
        self._v[:] = 0.0
        self._ca_pde[:] = 0.0
        self._strain_pde[:] = 0.0
        self._pm_phase = 0.96
        self._ec_phase = 0.32
        self._snap_count = 0
        self._time = 0.0
        self._stim_mask = None
        self._stim_mask_pde = None
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_amplitude_mult = 1.0
        self._perfusion_fixed = False
        self._last_perfusion_label = None
        self.Du = self._base_Du
        self._pacemaker_period = self._base_pacemaker_period
        self._ectopic_period = self._base_ectopic_period
        self._sync_exposed_fields()

    # ------------------------------------------------------------------
    # Drug response
    # ------------------------------------------------------------------

    def apply_drug(self, drug_name: str, onset_rate: float = 0.05):
        """Apply a cardiac drug with gradual onset."""
        if drug_name not in self._drug_profiles:
            raise ValueError(
                f"Unknown drug: {drug_name}. "
                f"Available: {list(self._drug_profiles.keys())}"
            )
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_effect = 0.0
        self._drug_onset_rate = float(onset_rate)
        self._drug_washing_out = False

    def remove_drug(self, washout_rate: float = 0.03):
        """Remove drug — effect washes out gradually."""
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

    # ------------------------------------------------------------------
    # Ground truth / analysis
    # ------------------------------------------------------------------

    def get_mean_calcium(self, group: str = "all") -> float:
        if group == "normal":
            idx = ~self._is_arrhythmic
        elif group == "arrhythmic":
            idx = self._is_arrhythmic
        else:
            idx = np.ones(self.n_cells, dtype=bool)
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
        phases = self._cell_intensities[idx] * 2.0 * math.pi
        z = np.exp(1j * phases)
        return round(float(abs(z.mean())), 4)

    def get_mean_frequency(self, group: str = "all") -> float:
        if group == "arrhythmic":
            return self.get_ectopic_freq()
        return self.get_pacemaker_freq()

    def get_ground_truth(self) -> dict:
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
            }
        return gt
