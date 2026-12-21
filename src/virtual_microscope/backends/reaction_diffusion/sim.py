"""
ReactionDiffusionSim — Gray-Scott reaction-diffusion pattern backend.

Simulates self-organizing traveling waves, spirals, labyrinth stripes, and
self-replicating Turing spots from a Gray-Scott activator-inhibitor PDE
system, rendered through authentic supported-lipid-bilayer (SLB)
epifluorescence / TIRF and phase-contrast brightfield microscopy optics
(e.g., MinDE protein wave imaging, Loose et al. Science 2008).

Supports optogenetic SLM perturbation (local feed/kill modulation), exact
periodic XY stage panning, Z-focus defocus, multi-objective magnification,
linear exposure/intensity scaling, and high-FPS smooth PDE evolution.

Usage via SimulationBridge:
    sim = ReactionDiffusionSim(grid_size=512, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, hot_pixels, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


if _HAS_NUMBA:
    @njit(fastmath=True, cache=True)
    def _gs_steps_uniform(u, v, u_out, v_out, n_steps, du_dt, dv_dt, f_dt, fk_dt):
        """Fused single-thread SIMD 9-point isotropic Gray-Scott PDE integrator (thread-safe)."""
        h, w = u.shape
        c_card = np.float32(0.80)
        c_diag = np.float32(0.20)
        c_four = np.float32(4.0)
        one = np.float32(1.0)
        zero = np.float32(0.0)
        du_f = np.float32(du_dt)
        dv_f = np.float32(dv_dt)
        f_f = np.float32(f_dt)
        fk_f = np.float32(fk_dt)

        for _ in range(n_steps):
            for y in range(h):
                ym = h - 1 if y == 0 else y - 1
                yp = 0 if y == h - 1 else y + 1
                # Left border x = 0
                xm = w - 1
                xp = 1
                uc = u[y, 0]
                vc = v[y, 0]
                lu = (c_card * (u[ym, 0] + u[yp, 0] + u[y, xm] + u[y, xp])
                      + c_diag * (u[ym, xm] + u[ym, xp] + u[yp, xm] + u[yp, xp])
                      - c_four * uc)
                lv = (c_card * (v[ym, 0] + v[yp, 0] + v[y, xm] + v[y, xp])
                      + c_diag * (v[ym, xm] + v[ym, xp] + v[yp, xm] + v[yp, xp])
                      - c_four * vc)
                uvv = uc * vc * vc
                un = uc + du_f * lu - uvv + f_f * (one - uc)
                vn = vc + dv_f * lv + uvv - fk_f * vc
                if un < zero:
                    un = zero
                elif un > one:
                    un = one
                if vn < zero:
                    vn = zero
                elif vn > one:
                    vn = one
                u_out[y, 0] = un
                v_out[y, 0] = vn

                # Vectorizable interior x = 1 .. w - 2
                for x in range(1, w - 1):
                    uc = u[y, x]
                    vc = v[y, x]
                    lu = (c_card * (u[ym, x] + u[yp, x] + u[y, x - 1] + u[y, x + 1])
                          + c_diag * (u[ym, x - 1] + u[ym, x + 1] + u[yp, x - 1] + u[yp, x + 1])
                          - c_four * uc)
                    lv = (c_card * (v[ym, x] + v[yp, x] + v[y, x - 1] + v[y, x + 1])
                          + c_diag * (v[ym, x - 1] + v[ym, x + 1] + v[yp, x - 1] + v[yp, x + 1])
                          - c_four * vc)
                    uvv = uc * vc * vc
                    un = uc + du_f * lu - uvv + f_f * (one - uc)
                    vn = vc + dv_f * lv + uvv - fk_f * vc
                    if un < zero:
                        un = zero
                    elif un > one:
                        un = one
                    if vn < zero:
                        vn = zero
                    elif vn > one:
                        vn = one
                    u_out[y, x] = un
                    v_out[y, x] = vn

                # Right border x = w - 1
                x = w - 1
                xm = w - 2
                xp = 0
                uc = u[y, x]
                vc = v[y, x]
                lu = (c_card * (u[ym, x] + u[yp, x] + u[y, xm] + u[y, xp])
                      + c_diag * (u[ym, xm] + u[ym, xp] + u[yp, xm] + u[yp, xp])
                      - c_four * uc)
                lv = (c_card * (v[ym, x] + v[yp, x] + v[y, xm] + v[y, xp])
                      + c_diag * (v[ym, xm] + v[ym, xp] + v[yp, xm] + v[yp, xp])
                      - c_four * vc)
                uvv = uc * vc * vc
                un = uc + du_f * lu - uvv + f_f * (one - uc)
                vn = vc + dv_f * lv + uvv - fk_f * vc
                if un < zero:
                    un = zero
                elif un > one:
                    un = one
                if vn < zero:
                    vn = zero
                elif vn > one:
                    vn = one
                u_out[y, x] = un
                v_out[y, x] = vn

            # Swap references for next substep
            tmp_u = u
            u = u_out
            u_out = tmp_u
            tmp_v = v
            v = v_out
            v_out = tmp_v
        return u, v

    @njit(fastmath=True, cache=True)
    def _gs_steps_spatial(u, v, u_out, v_out, n_steps, du_dt, dv_dt, f_dt_map, fk_dt_map):
        """Fused single-thread SIMD 9-point isotropic Gray-Scott integrator with spatial F/K maps."""
        h, w = u.shape
        c_card = np.float32(0.80)
        c_diag = np.float32(0.20)
        c_four = np.float32(4.0)
        one = np.float32(1.0)
        zero = np.float32(0.0)
        du_f = np.float32(du_dt)
        dv_f = np.float32(dv_dt)

        for _ in range(n_steps):
            for y in range(h):
                ym = h - 1 if y == 0 else y - 1
                yp = 0 if y == h - 1 else y + 1
                for x in range(w):
                    xm = w - 1 if x == 0 else x - 1
                    xp = 0 if x == w - 1 else x + 1
                    uc = u[y, x]
                    vc = v[y, x]
                    lu = (c_card * (u[ym, x] + u[yp, x] + u[y, xm] + u[y, xp])
                          + c_diag * (u[ym, xm] + u[ym, xp] + u[yp, xm] + u[yp, xp])
                          - c_four * uc)
                    lv = (c_card * (v[ym, x] + v[yp, x] + v[y, xm] + v[y, xp])
                          + c_diag * (v[ym, xm] + v[ym, xp] + v[yp, xm] + v[yp, xp])
                          - c_four * vc)
                    uvv = uc * vc * vc
                    un = uc + du_f * lu - uvv + f_dt_map[y, x] * (one - uc)
                    vn = vc + dv_f * lv + uvv - fk_dt_map[y, x] * vc
                    if un < zero:
                        un = zero
                    elif un > one:
                        un = one
                    if vn < zero:
                        vn = zero
                    elif vn > one:
                        vn = one
                    u_out[y, x] = un
                    v_out[y, x] = vn
            tmp_u = u
            u = u_out
            u_out = tmp_u
            tmp_v = v
            v = v_out
            v_out = tmp_v
        return u, v


class ReactionDiffusionSim(SimBase):
    """Gray-Scott reaction-diffusion simulation compatible with SimulationBridge.

    The system evolves two chemicals (U and V) on a periodic 2D grid:
      dU/dt = Du * laplacian(U) - U*V^2 + F*(1-U)
      dV/dt = Dv * laplacian(V) + U*V^2 - (F+K)*V

    Different (F, K) parameters produce different patterns:
      - Spirals:   F=0.022, K=0.051
      - Spots:     F=0.018, K=0.051
      - Stripes:   F=0.040, K=0.060
      - Waves:     F=0.018, K=0.050
      - Mitosis:   F=0.034, K=0.059
      - Coral:     F=0.058, K=0.063
      - Labyrinth: F=0.026, K=0.051

    Channels (matched to the .cfg ConfigGroup labels):
      - mode 0 ``both-species`` (WHITE+Open): transmitted-light / phase-like
        dual-species optical view of the supported lipid bilayer (V-rich fronts
        absorb/attenuate, dark; U-rich matrix, light) with subtle phase halo
        and membrane micro-texture.
      - mode 1 ``activator-U`` (BLUE+TagGFP2): epifluorescence / TIRF view of
        activator U concentration with continuous widefield glow and realistic
        membrane baseline.
      - mode 2 ``inhibitor-V`` (GREEN+mScarlet3): epifluorescence / TIRF view
        of inhibitor V concentration with continuous glowing wave crests and
        soft widefield optical bloom.

    Optogenetics: SLM mask in snap_frame locally increases feed rate F (excite)
    or kill rate K (inhibit) in stimulated regions.
    """

    continuous = True
    _default_temperature = 25.0
    instrument_class: str = "compound_microscope"
    supports_transmitted: bool = False
    wellplate_tiling: str | None = "toroidal"

    # Preset parameter sets (standard Du=0.21, Dv=0.105).
    # Anchored to Pearson 1993 (Science 261) parameter atlas + xmorphia map.
    PRESETS = {
        "spirals":   {"F": 0.022, "K": 0.051, "Du": 0.21, "Dv": 0.105},
        "spots":     {"F": 0.018, "K": 0.051, "Du": 0.21, "Dv": 0.105},
        "stripes":   {"F": 0.040, "K": 0.060, "Du": 0.21, "Dv": 0.105},
        "waves":     {"F": 0.018, "K": 0.050, "Du": 0.21, "Dv": 0.105},
        "mitosis":   {"F": 0.034, "K": 0.059, "Du": 0.21, "Dv": 0.105},
        "coral":     {"F": 0.058, "K": 0.063, "Du": 0.21, "Dv": 0.105},
        "labyrinth": {"F": 0.026, "K": 0.051, "Du": 0.21, "Dv": 0.105},
    }

    _PRE_STEPS = {
        "spirals": 8000,
        "spots": 12000,
        "stripes": 8000,
        "coral": 18000,
        "mitosis": 15000,
        "waves": 4000,
        "labyrinth": 4000,
    }

    _LAP_KERNEL = np.array(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    # Per-channel sensor & illumination optical parameters (authentic TIRF/SLB sCMOS)
    _CHANNEL_OPTICS = {
        0: {  # both-species: transmitted / phase-contrast Köhler optics
            "psf_sigma": 0.72,
            "bloom_near": 0.05,
            "bloom_near_sigma": 5.5,
            "bloom_far": 0.0,
            "bloom_far_sigma": 15.0,
            "vignette": 0.16,
            "vignette_center": (-0.06, 0.05),
            "read_std": 1.85,
            "photon_k": 0.34,
            "offset": 2.0,
        },
        1: {  # activator-U: TagGFP2 widefield / TIRF fluorescence
            "psf_sigma": 0.92,
            "bloom_near": 0.16,
            "bloom_near_sigma": 4.8,
            "bloom_far": 0.10,
            "bloom_far_sigma": 16.0,
            "vignette": 0.32,
            "vignette_center": (0.08, -0.07),
            "read_std": 2.1,
            "photon_k": 0.56,
            "offset": 2.4,
        },
        2: {  # inhibitor-V: mScarlet3 widefield / TIRF fluorescence
            "psf_sigma": 0.92,
            "bloom_near": 0.18,
            "bloom_near_sigma": 4.8,
            "bloom_far": 0.11,
            "bloom_far_sigma": 16.0,
            "vignette": 0.34,
            "vignette_center": (0.10, -0.08),
            "read_std": 2.1,
            "photon_k": 0.58,
            "offset": 2.4,
        },
    }

    def __init__(
        self,
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        preset: str = "waves",
        F: float = None,
        K: float = None,
        Du: float = None,
        Dv: float = None,
        dt: float = 1.0,
        steps_per_snap: int = 200,
        seed: int = 42,
        fixed_dt: float = 0.0,
        noise_amplitude: float = 0.001,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )

        # Override: no 100x objective for this sim
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40}
        self._dof_table = {10: 6.0, 20: 4.0, 40: 1.5}
        self._blur_scale_table = {10: 0.3, 20: 0.5, 40: 1.0}

        # Load preset parameters (can be overridden)
        self._preset = preset
        params = self.PRESETS.get(preset, self.PRESETS["waves"]).copy()
        self.F = float(F if F is not None else params["F"])
        self.K = float(K if K is not None else params["K"])
        self.Du = float(Du if Du is not None else params["Du"])
        self.Dv = float(Dv if Dv is not None else params["Dv"])
        self.dt = float(dt)
        self.steps_per_snap = int(steps_per_snap)
        self.noise_amplitude = float(noise_amplitude)
        self._seed = int(seed)
        self.supports_transmitted = False
        self.sample_capabilities = {
            "instrument_class": "compound_microscope",
            "supports_transmitted": False,
        }
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 162.0
        self._sample_fluorophores = [
            SampleFluorophore("activator_u", 1, "TagGFP2"),
            SampleFluorophore("inhibitor_v", 2, "mScarlet3"),
        ]

        self._noise_rng = np.random.default_rng(self._seed + 7777)
        self._cam_rng = np.random.default_rng(self._seed + 31337)
        self._substep_rem = 0.0

        # Pre-allocate reusable float32 scratch buffers for fast PDE evolution
        h, w = self.height, self.width
        self._u_buf = np.empty((h, w), dtype=np.float32)
        self._v_buf = np.empty((h, w), dtype=np.float32)
        self._up = np.empty((h + 2, w + 2), dtype=np.float32)
        self._vp = np.empty((h + 2, w + 2), dtype=np.float32)
        self._ul = np.empty((h + 2, w + 2), dtype=np.float32)
        self._vl = np.empty((h + 2, w + 2), dtype=np.float32)
        self._v2 = np.empty((h, w), dtype=np.float32)
        self._uvv = np.empty((h, w), dtype=np.float32)

        # Optical pipelines per channel (kept for SimBase hooks: photobleaching,
        # objective chromatic metadata, _all_pipelines(), etc.)
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.8, noise={"photon_scale": 6.0, "read_std": 1.6},
                vignette=0.12, rng_seed=self._seed + 200),
            1: OpticalPipeline(
                psf_sigma=1.15, noise={"photon_scale": 3.5, "read_std": 1.8},
                vignette=0.22, chromatic=chromatic_fl, rng_seed=self._seed + 201),
            2: OpticalPipeline(
                psf_sigma=1.15, noise={"photon_scale": 3.5, "read_std": 1.8},
                vignette=0.24, chromatic=chromatic_fl, rng_seed=self._seed + 202),
        }

        # Precompute world-space supported-lipid-bilayer (SLB) heterogeneity:
        # subtle membrane micro-grain + sparse stationary aggregates & pinholes
        # anchored in world space so they pan seamlessly with the XY stage.
        self._init_bilayer_substrate(self._seed)

        # Initialize PDE grid in float32 (2x cache bandwidth, fast SIMD cv2)
        self.U = np.ones((h, w), dtype=np.float32)
        self.V = np.zeros((h, w), dtype=np.float32)

        # Seed initial perturbation (asymmetric half-discs for spirals)
        self._seed_perturbation(self._seed, asymmetric=(preset == "spirals"))

        # Pre-evolve to fully populated pattern
        pre_steps = self._PRE_STEPS.get(preset, 4000)
        self._evolve(pre_steps)

        # Optogenetic stimulation state
        self._stim_mask = None  # set by SLM
        self._stim_strength = 0.05  # local F increase when stimulated (excite)
        self._inhibit_strength = 0.02  # local K increase when inhibited
        self._slm_mode = 0  # 0 = excite (increase F), 1 = inhibit (increase K)

    # ── World-space supported lipid bilayer (SLB) substrate ──

    def _init_bilayer_substrate(self, seed: int) -> None:
        """Build stationary world-space supported-lipid-bilayer heterogeneity:
        - smooth multi-scale bilayer binding/thickness mottle
        - fine membrane micro-grain
        - sparse tiny stationary lipid/protein aggregates & bilayer pinholes
        """
        h, w = self.height, self.width
        rng = np.random.default_rng(seed + 4242)

        # Multi-scale smooth periodic-friendly mottle (low, medium, fine)
        c_lo = rng.standard_normal((max(4, h // 32), max(4, w // 32)), dtype=np.float32)
        m_lo = cv2.resize(c_lo, (w, h), interpolation=cv2.INTER_CUBIC)
        m_lo = fast_blur(m_lo, 22.0)
        m_lo /= max(float(m_lo.std()), 1e-6)

        c_mid = rng.standard_normal((max(8, h // 8), max(8, w // 8)), dtype=np.float32)
        m_mid = cv2.resize(c_mid, (w, h), interpolation=cv2.INTER_LINEAR)
        m_mid = fast_blur(m_mid, 5.5)
        m_mid /= max(float(m_mid.std()), 1e-6)

        m_fine = rng.standard_normal((h, w), dtype=np.float32)
        m_fine = cv2.GaussianBlur(m_fine, (0, 0), 1.15)
        m_fine /= max(float(m_fine.std()), 1e-6)

        m_speck = rng.standard_normal((h, w), dtype=np.float32)
        m_speck = cv2.GaussianBlur(m_speck, (0, 0), 0.55)
        m_speck /= max(float(m_speck.std()), 1e-6)

        # Fluorescence membrane binding/efficiency gain (~1.0 ± 14% organic TIRF grain)
        self._bilayer_gain_fl = np.clip(
            1.0 + 0.065 * m_lo + 0.045 * m_mid + 0.052 * m_fine + 0.042 * m_speck,
            0.72, 1.32,
        ).astype(np.float32)

        # Brightfield / IRM substrate micro-texture (authentic lipid/glass micro-grain)
        self._bilayer_tex_bf = (
            4.5 * m_lo + 3.2 * m_mid + 3.0 * m_fine + 2.2 * m_speck
        ).astype(np.float32)

        # Sparse stationary bilayer defects: unfused liposomes / protein aggregates
        # and tiny membrane pinholes anchored in world coordinates.
        agg_u = np.zeros((h, w), dtype=np.float32)
        agg_v = np.zeros((h, w), dtype=np.float32)
        pinholes = np.ones((h, w), dtype=np.float32)
        defects_bf = np.zeros((h, w), dtype=np.float32)

        def _stamp_gauss(arr: np.ndarray, cx: float, cy: float,
                         sigma: float, amp: float) -> None:
            rad = max(3, int(np.ceil(sigma * 3.5)))
            ix, iy = int(round(cx)), int(round(cy))
            ys = np.arange(iy - rad, iy + rad + 1)
            xs = np.arange(ix - rad, ix + rad + 1)
            dy = (ys - cy)[:, None]
            dx = (xs - cx)[None, :]
            g = (amp * np.exp(-0.5 * (dx * dx + dy * dy) / (sigma * sigma))).astype(np.float32)
            # Wrap periodically so defects near borders stay seamless on XY pan
            arr[np.ix_(ys % h, xs % w)] += g

        # ~55-75 crisp diffraction-limited immobilized fluorescent protein/vesicle specks
        n_agg = int(rng.integers(54, 76))
        for _ in range(n_agg):
            cx = float(rng.uniform(0, w))
            cy = float(rng.uniform(0, h))
            sigma = float(rng.uniform(0.62, 1.45))
            # Most are subtle dim specks; ~25% are bright pinpoint unfused vesicles
            amp = float(rng.uniform(22.0, 52.0))
            if rng.random() < 0.28:
                amp = float(rng.uniform(75.0, 145.0))
            wu = float(rng.uniform(0.35, 1.0))
            wv = float(rng.uniform(0.35, 1.0))
            _stamp_gauss(agg_u, cx, cy, sigma, amp * wu)
            _stamp_gauss(agg_v, cx, cy, sigma, amp * wv)
            # In transmitted/phase mode: tiny dark refractive core + faint bright halo
            _stamp_gauss(defects_bf, cx, cy, sigma * 0.85, -min(amp * 0.42, 34.0))
            _stamp_gauss(defects_bf, cx, cy, sigma * 2.0, min(amp * 0.16, 12.0))

        # ~22-32 tiny dark bilayer pinholes / lipid-free defects
        n_pin = int(rng.integers(22, 32))
        for _ in range(n_pin):
            cx = float(rng.uniform(0, w))
            cy = float(rng.uniform(0, h))
            sigma = float(rng.uniform(0.9, 2.6))
            depth = float(rng.uniform(0.28, 0.62))
            _stamp_gauss(pinholes, cx, cy, sigma, -depth)
            _stamp_gauss(defects_bf, cx, cy, sigma * 1.0, 14.0 * depth)
            _stamp_gauss(defects_bf, cx, cy, sigma * 2.0, -5.0 * depth)

        self._bilayer_agg_u = agg_u
        self._bilayer_agg_v = agg_v
        self._bilayer_pinholes = np.clip(pinholes, 0.35, 1.0).astype(np.float32)
        self._bilayer_defects_bf = defects_bf

    # ── Seeding & Fast Vectorized PDE Solver ──

    def _seed_perturbation(self, seed: int, asymmetric: bool = False):
        """Add initial seed regions to break symmetry.

        When ``asymmetric=True``, each seed is a half-disc (hemispherical
        perturbation) — nucleates spiral cores with defined chirality.
        """
        rng = np.random.default_rng(seed)
        n_seeds = int(rng.integers(8, 16))
        Y, X = np.ogrid[:self.height, :self.width]
        margin = min(60, self.width // 6)
        for _ in range(n_seeds):
            cx = int(rng.integers(margin, self.width - margin))
            cy = int(rng.integers(margin, self.height - margin))
            r = int(rng.integers(12, 30))
            disc = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
            if asymmetric:
                theta = float(rng.uniform(0, 2 * np.pi))
                nx, ny = float(np.cos(theta)), float(np.sin(theta))
                half = ((X - cx) * nx + (Y - cy) * ny) > 0
                mask = disc & half
            else:
                mask = disc
            cnt = int(mask.sum())
            self.U[mask] = (0.50 + rng.uniform(-0.02, 0.02, cnt)).astype(np.float32)
            self.V[mask] = (0.25 + rng.uniform(-0.02, 0.02, cnt)).astype(np.float32)

    def _laplacian(self, Z: np.ndarray) -> np.ndarray:
        """Compute discrete Laplacian with periodic boundary conditions."""
        zf = np.ascontiguousarray(Z, dtype=np.float32)
        zp = cv2.copyMakeBorder(zf, 1, 1, 1, 1, cv2.BORDER_WRAP)
        out = cv2.filter2D(zp, cv2.CV_32F, self._LAP_KERNEL,
                           borderType=cv2.BORDER_CONSTANT)
        return out[1:-1, 1:-1]

    def _evolve(self, n_steps: int, step_dt: float | None = None):
        """Fast Gray-Scott evolution using fused parallel 9-point isotropic
        Numba PDE kernels (with OpenCV fallback) and Langevin thermal noise.
        """
        if n_steps <= 0:
            return
        u = np.ascontiguousarray(self.U, dtype=np.float32)
        v = np.ascontiguousarray(self.V, dtype=np.float32)
        F = float(self.F)
        K = float(self.K)
        Du = float(self.Du)
        Dv = float(self.Dv)
        dt = float(self.dt if step_dt is None else step_dt)
        noise_amp = float(self.noise_amplitude)

        du_dt = Du * dt
        dv_dt = Dv * dt
        f_dt = F * dt
        fk_dt = (F + K) * dt

        if _HAS_NUMBA:
            u_buf = self._u_buf
            v_buf = self._v_buf
            if u_buf.shape != u.shape:
                u_buf = np.empty_like(u)
                v_buf = np.empty_like(v)
            noise_stride = 20
            rem = n_steps
            while rem > 0:
                chunk = noise_stride if (noise_amp > 0.0 and rem > noise_stride) else rem
                u, v = _gs_steps_uniform(u, v, u_buf, v_buf, chunk, du_dt, dv_dt, f_dt, fk_dt)
                # Ensure u_buf / v_buf point to the non-active ping-pong buffers
                if u is u_buf:
                    u_buf = self.U if self.U is not u else np.empty_like(u)
                    v_buf = self.V if self.V is not v else np.empty_like(v)
                if noise_amp > 0.0:
                    sigma_n = np.float32(noise_amp * np.sqrt(chunk) * dt)
                    v += sigma_n * self._noise_rng.standard_normal(v.shape, dtype=np.float32)
                    np.clip(v, 0.0, 1.0, out=v)
                rem -= chunk
            self.U = u
            self.V = v
            self._u_buf = u_buf
            self._v_buf = v_buf
            return

        # OpenCV fallback if numba unavailable
        ku = np.array(
            [[0.0, du_dt, 0.0],
             [du_dt, 1.0 - 4.0 * du_dt - f_dt, du_dt],
             [0.0, du_dt, 0.0]],
            dtype=np.float32,
        )
        kv = np.array(
            [[0.0, dv_dt, 0.0],
             [dv_dt, 1.0 - 4.0 * dv_dt - fk_dt, dv_dt],
             [0.0, dv_dt, 0.0]],
            dtype=np.float32,
        )
        need_per_step_clip = (
            (1.0 - 4.0 * du_dt - f_dt) < 0.02
            or (1.0 - 4.0 * dv_dt - fk_dt) < 0.02
        )
        up, vp = self._up, self._vp
        ul, vl = self._ul, self._vl
        v2, uvv = self._v2, self._uvv
        u_mid = ul[1:-1, 1:-1]
        v_mid = vl[1:-1, 1:-1]
        noise_stride = 20
        since_noise = 0
        for _ in range(n_steps):
            up[1:-1, 1:-1] = u
            up[0, 1:-1] = u[-1, :]
            up[-1, 1:-1] = u[0, :]
            up[1:-1, 0] = u[:, -1]
            up[1:-1, -1] = u[:, 0]
            vp[1:-1, 1:-1] = v
            vp[0, 1:-1] = v[-1, :]
            vp[-1, 1:-1] = v[0, :]
            vp[1:-1, 0] = v[:, -1]
            vp[1:-1, -1] = v[:, 0]
            cv2.filter2D(up, cv2.CV_32F, ku, dst=ul, borderType=cv2.BORDER_CONSTANT)
            cv2.filter2D(vp, cv2.CV_32F, kv, dst=vl, borderType=cv2.BORDER_CONSTANT)
            cv2.multiply(v, v, dst=v2)
            cv2.multiply(u, v2, dst=uvv)
            cv2.subtract(u_mid, uvv, dst=u)
            cv2.add(u, f_dt, dst=u)
            cv2.add(v_mid, uvv, dst=v)
            since_noise += 1
            if noise_amp > 0.0 and since_noise >= noise_stride:
                sigma_n = np.float32(noise_amp * np.sqrt(since_noise) * dt)
                v += sigma_n * self._noise_rng.standard_normal(v.shape, dtype=np.float32)
                np.clip(u, 0.0, 1.0, out=u)
                np.clip(v, 0.0, 1.0, out=v)
                since_noise = 0
            elif need_per_step_clip:
                np.clip(u, 0.0, 1.0, out=u)
                np.clip(v, 0.0, 1.0, out=v)
        if noise_amp > 0.0 and since_noise > 0:
            sigma_n = np.float32(noise_amp * np.sqrt(since_noise) * dt)
            v += sigma_n * self._noise_rng.standard_normal(v.shape, dtype=np.float32)
        np.clip(u, 0.0, 1.0, out=u)
        np.clip(v, 0.0, 1.0, out=v)
        self.U = u
        self.V = v

    def _evolve_with_stim(self, n_steps: int, F_map, K_map,
                          step_dt: float | None = None):
        """Evolve with spatially varying F and/or K (optogenetic stimulation)."""
        if n_steps <= 0:
            return
        u = np.ascontiguousarray(self.U, dtype=np.float32)
        v = np.ascontiguousarray(self.V, dtype=np.float32)
        dt = float(self.dt if step_dt is None else step_dt)
        du_dt = float(self.Du * dt)
        dv_dt = float(self.Dv * dt)
        noise_amp = float(self.noise_amplitude)

        f_arr = np.broadcast_to(np.asarray(F_map, dtype=np.float32), u.shape)
        k_arr = np.broadcast_to(np.asarray(K_map, dtype=np.float32), u.shape)
        f_dt = np.ascontiguousarray(f_arr * np.float32(dt), dtype=np.float32)
        fk_dt = np.ascontiguousarray((f_arr + k_arr) * np.float32(dt), dtype=np.float32)

        if _HAS_NUMBA:
            u_buf = self._u_buf
            v_buf = self._v_buf
            if u_buf.shape != u.shape:
                u_buf = np.empty_like(u)
                v_buf = np.empty_like(v)
            noise_stride = 20
            rem = n_steps
            while rem > 0:
                chunk = noise_stride if (noise_amp > 0.0 and rem > noise_stride) else rem
                u, v = _gs_steps_spatial(u, v, u_buf, v_buf, chunk, du_dt, dv_dt, f_dt, fk_dt)
                if u is u_buf:
                    u_buf = self.U if self.U is not u else np.empty_like(u)
                    v_buf = self.V if self.V is not v else np.empty_like(v)
                if noise_amp > 0.0:
                    sigma_n = np.float32(noise_amp * np.sqrt(chunk) * dt)
                    v += sigma_n * self._noise_rng.standard_normal(v.shape, dtype=np.float32)
                    np.clip(v, 0.0, 1.0, out=v)
                rem -= chunk
            self.U = u
            self.V = v
            self._u_buf = u_buf
            self._v_buf = v_buf
            return

        ku = self._LAP_KERNEL * np.float32(du_dt)
        kv = self._LAP_KERNEL * np.float32(dv_dt)
        up, vp = self._up, self._vp
        ul, vl = self._ul, self._vl
        v2, uvv = self._v2, self._uvv
        lu = ul[1:-1, 1:-1]
        lv = vl[1:-1, 1:-1]
        noise_stride = 20
        since_noise = 0
        for _ in range(n_steps):
            up[1:-1, 1:-1] = u
            up[0, 1:-1] = u[-1, :]
            up[-1, 1:-1] = u[0, :]
            up[1:-1, 0] = u[:, -1]
            up[1:-1, -1] = u[:, 0]
            vp[1:-1, 1:-1] = v
            vp[0, 1:-1] = v[-1, :]
            vp[-1, 1:-1] = v[0, :]
            vp[1:-1, 0] = v[:, -1]
            vp[1:-1, -1] = v[:, 0]
            cv2.filter2D(up, cv2.CV_32F, ku, dst=ul, borderType=cv2.BORDER_CONSTANT)
            cv2.filter2D(vp, cv2.CV_32F, kv, dst=vl, borderType=cv2.BORDER_CONSTANT)
            cv2.multiply(v, v, dst=v2)
            cv2.multiply(u, v2, dst=uvv)
            u += lu - uvv + f_dt * (1.0 - u)
            v += lv + uvv - fk_dt * v
            since_noise += 1
            if noise_amp > 0.0 and since_noise >= noise_stride:
                sigma_n = np.float32(noise_amp * np.sqrt(since_noise) * dt)
                v += sigma_n * self._noise_rng.standard_normal(v.shape, dtype=np.float32)
                since_noise = 0
            np.clip(u, 0.0, 1.0, out=u)
            np.clip(v, 0.0, 1.0, out=v)
        if noise_amp > 0.0 and since_noise > 0:
            sigma_n = np.float32(noise_amp * np.sqrt(since_noise) * dt)
            v += sigma_n * self._noise_rng.standard_normal(v.shape, dtype=np.float32)
            np.clip(v, 0.0, 1.0, out=v)
        self.U = u
        self.V = v

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate factor for Gray-Scott reaction-diffusion.

        Arrhenius-like scaling. Reference at 25°C, Q10 ~ 2.0.
        """
        return self._temp_q10_factor(
            q10=2.0, t_ref=25.0, cold_cutoff=5.0, cold_floor=0.1, heat_cutoff=None
        )

    def _advance_pde(self, dt: float) -> None:
        """Advance PDE cleanly proportional to ``dt`` without quantization jumps.

        For ``dt >= 1 / steps_per_snap`` (including high-FPS ``dt=0.2`` -> 40
        substeps and ``dt=1.0`` -> 200 substeps), uses a fractional substep
        accumulator so repeated small steps match one large step exactly.
        For ultra-tiny ``dt`` (< 1 substep), executes a single scaled substep
        ``eff_dt = self.dt * desired`` so motion never stalls or jumps.
        """
        if dt <= 0.0:
            return
        temp_factor = self._temp_rate_factor()
        desired = float(dt) * self.steps_per_snap * temp_factor

        if desired < 1.0:
            n_steps = 1
            eff_dt = self.dt * desired
            elapsed = eff_dt
        else:
            total = self._substep_rem + desired
            n_steps = int(total)
            self._substep_rem = total - n_steps
            eff_dt = self.dt
            elapsed = n_steps * eff_dt

        if self._stim_mask is not None:
            stim = self._stim_mask.astype(np.float32)
            if self._slm_mode == 0:
                F_map = self.F + stim * self._stim_strength
                K_val = self.K
            else:
                F_map = self.F
                K_val = self.K + stim * self._inhibit_strength
            self._evolve_with_stim(n_steps, F_map, K_val, step_dt=eff_dt)
        else:
            self._evolve(n_steps, step_dt=eff_dt)

        self._time += elapsed

    def fast_forward(self, dt: float) -> None:
        """Bounded-cost catch-up for Gray-Scott reaction-diffusion patterns.

        Caps PDE integration to at most 400 substeps (<250 ms) while advancing
        simulation time by the full requested ``dt``.
        """
        dt = float(dt)
        if dt <= 0.0:
            return
        temp_factor = self._temp_rate_factor()
        desired = float(dt) * self.steps_per_snap * temp_factor
        max_substeps = 400
        if desired < 1.0:
            n_steps = 1
            eff_dt = self.dt * desired
        else:
            n_steps = min(int(desired), max_substeps)
            eff_dt = self.dt

        if self._stim_mask is not None:
            stim = self._stim_mask.astype(np.float32)
            if self._slm_mode == 0:
                F_map = self.F + stim * self._stim_strength
                K_val = self.K
            else:
                F_map = self.F
                K_val = self.K + stim * self._inhibit_strength
            self._evolve_with_stim(n_steps, F_map, K_val, step_dt=eff_dt)
        else:
            self._evolve(n_steps, step_dt=eff_dt)

        self._time += desired * self.dt

    def step(self, dt: float = 1.0):
        """Advance simulation, scaling PDE substeps cleanly proportional to dt."""
        self._advance_pde(dt)

    def step_autonomous(self, dt: float = 1.0):
        """Advance simulation WITH SLM optogenetic effects."""
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("label", mode_dev.get("Label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0
        self._advance_pde(dt)

    # ── Biophysical Rendering (float32 continuous fields) ──

    @staticmethod
    def _robust_normalize(field: np.ndarray,
                          p_lo: float = 1.5,
                          p_hi: float = 98.5) -> np.ndarray:
        """Fast strided percentile normalization to [0, 1] without harsh clipping."""
        sample = field[::4, ::4]
        lo, hi = np.percentile(sample, (p_lo, p_hi))
        span = float(hi - lo)
        if span < 1e-3:
            return np.zeros_like(field, dtype=np.float32)
        return np.clip((field - np.float32(lo)) / np.float32(span),
                       0.0, 1.0).astype(np.float32)

    def _render_bf_float(self) -> np.ndarray:
        """Mode 0 ``both-species``: transmitted-light / phase-contrast view of
        the supported lipid bilayer & both U/V chemical species.

        Combines continuous dual-species optical density with subtle active
        reaction-front edge relief, Zernike phase halo, bilayer micro-grain,
        and stationary vesicles/pinholes for authentic IRM/phase microscopy.
        """
        v_s = cv2.GaussianBlur(self.V, (0, 0), 1.05)
        u_s = cv2.GaussianBlur(self.U, (0, 0), 1.05)
        front_s = cv2.GaussianBlur(self.U * (self.V * self.V), (0, 0), 0.90)

        v_norm = self._robust_normalize(v_s, 1.5, 98.5)
        u_norm = self._robust_normalize(u_s, 1.5, 98.5)
        front_norm = self._robust_normalize(front_s, 2.0, 99.0)

        # Dual-species optical density with organic edge contrast at active fronts
        density = 0.68 * v_norm + 0.32 * (1.0 - u_norm)
        smooth_d = 0.78 * density + 0.22 * (density * density * (3.0 - 2.0 * density))

        # Transmitted intensity modulated by local bilayer heterogeneity
        base = (178.0 - smooth_d * 102.0) * (0.94 + 0.06 * self._bilayer_gain_fl)

        # Crisp Zernike phase-contrast halo + active-interface phase edge
        halo = fast_blur(smooth_d, 1.5) - fast_blur(smooth_d, 5.8)
        base += np.clip(halo * 28.0, -16.0, 16.0)
        base += 14.0 * np.power(front_norm, 1.25, dtype=np.float32)

        # World-space supported lipid bilayer micro-grain & stationary vesicles
        base += self._bilayer_tex_bf
        base += self._bilayer_defects_bf
        return np.clip(base, 0.0, 255.0).astype(np.float32)

    def _render_u_float(self) -> np.ndarray:
        """Mode 1 ``activator-U`` (TagGFP2): continuous widefield / TIRF
        fluorescence micrograph of activator U on a supported lipid bilayer.

        Bright MinD-like U domains with a crisp luminous accumulation rim
        right along the depleting wave edge and deep velvety dark troughs
        where V has cleared U from the membrane, modulated by microscopic
        SLB binding granularity and immobilized fluorescent vesicle specks.
        """
        u_s = cv2.GaussianBlur(self.U, (0, 0), 0.75)
        u_norm = self._robust_normalize(u_s, 1.5, 98.5)

        # Asymmetric TIRF wave profile: deep dark depleted troughs + luminous
        # leading edge rim right along the U-rich domain boundary
        u_body = np.power(u_norm, 1.48, dtype=np.float32)
        u_rim = np.clip(u_norm - fast_blur(u_norm, 5.2), 0.0, None)
        u_rim = np.clip(u_rim * 2.4, 0.0, 1.0) * np.sqrt(u_norm)
        u_emit = np.clip(0.72 * u_body + 0.44 * u_rim, 0.0, 1.18)
        u_emit = np.where(u_emit > 0.86, 0.86 + 0.24 * np.tanh((u_emit - 0.86) / 0.24), u_emit)

        sig = (13.0 + u_emit * 184.0) * self._bilayer_gain_fl * self._bilayer_pinholes
        sig += self._bilayer_agg_u
        return np.clip(sig, 0.0, 255.0).astype(np.float32)

    def _render_v_float(self) -> np.ndarray:
        """Mode 2 ``inhibitor-V`` (mScarlet3): continuous widefield / TIRF
        fluorescence micrograph of inhibitor V on a supported lipid bilayer.

        Models authentic MinE / BZ spiral wave fronts: razor-luminous leading
        autocatalytic crests (U * V^2) tapering into softly decaying grainy
        trailing wakes and velvety dark refractory troughs, with SLB mottle
        and crisp diffraction-limited fluorescent lipid/protein specks.
        """
        v_s = cv2.GaussianBlur(self.V, (0, 0), 0.75)
        front_s = cv2.GaussianBlur(self.U * (self.V * self.V), (0, 0), 0.80)
        v_norm = self._robust_normalize(v_s, 1.5, 98.5)
        front_norm = self._robust_normalize(front_s, 2.0, 99.0)

        # Asymmetric MinE/BZ wave-front profile: sharp bright crest + soft trailing wake
        v_wake = np.power(v_norm, 1.52, dtype=np.float32)
        v_crest = np.power(front_norm, 0.94, dtype=np.float32)
        v_emit = np.clip(0.48 * v_wake + 0.62 * v_crest, 0.0, 1.18)
        v_emit = np.where(v_emit > 0.86, 0.86 + 0.24 * np.tanh((v_emit - 0.86) / 0.24), v_emit)

        sig = (11.0 + v_emit * 190.0) * self._bilayer_gain_fl * self._bilayer_pinholes
        sig += self._bilayer_agg_v
        return np.clip(sig, 0.0, 255.0).astype(np.float32)

    def _render_bf_full(self) -> np.ndarray:
        """Backward-compatible uint8 render for mode 0."""
        return np.clip(self._render_bf_float(), 0, 255).astype(np.uint8)

    def _render_nuc_full(self) -> np.ndarray:
        """Backward-compatible uint8 render for mode 1 (activator-U)."""
        return np.clip(self._render_u_float(), 0, 255).astype(np.uint8)

    def _render_mem_full(self) -> np.ndarray:
        """Backward-compatible uint8 render for mode 2 (inhibitor-V)."""
        return np.clip(self._render_v_float(), 0, 255).astype(np.uint8)

    def _render_field_float(self, mode: int) -> np.ndarray:
        """Return clean 2D float32 world-space signal field in [0, 255]."""
        if mode == 0:
            return self._render_bf_float()
        elif mode == 1:
            return self._render_u_float()
        elif mode == 2:
            return self._render_v_float()
        elif mode in self._extra_channels:
            img = self._extra_channels[mode]["image"]
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return img.astype(np.float32)
        return self._render_bf_float()

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render clean uint8 full-resolution world image for the given mode."""
        return np.clip(self._render_field_float(mode), 0, 255).astype(np.uint8)

    # ── Exact Periodic XY Stage Pan & Objective FOV Cropping ──

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Crop FOV from periodic world domain with exact XY stage panning.

        Because the Gray-Scott PDE lives on a periodic 2D supported lipid
        bilayer, wrapping stage coordinates periodically gives exact 1:1 XY
        panning at ALL magnifications (including 10x where FOV == grid_size)
        with zero clamped dead-zones and zero border padding artifacts.
        """
        ih, iw = full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv

        fov_world = self._FOV_MAP.get(obj, min(512, self.width))
        fov_int = min(int(round(fov_world * self.internal_scale)), iw, ih)

        # Stage center in world coordinates -> top-left of viewport crop
        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w / 2.0
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h / 2.0
        x0 = int(round(cx_world * self.internal_scale - fov_int / 2.0))
        y0 = int(round(cy_world * self.internal_scale - fov_int / 2.0))

        sx = x0 % iw
        sy = y0 % ih

        if sx == 0 and sy == 0:
            crop = full[:fov_int, :fov_int].copy()
        else:
            # Fast periodic wrap-crop without full-array copies when small FOV
            rolled = np.roll(full, (-sy, -sx), axis=(0, 1))
            crop = rolled[:fov_int, :fov_int].copy()

        if crop.shape[0] > out_h or crop.shape[1] > out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        elif crop.shape[0] < out_h or crop.shape[1] < out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return crop

    # ── Authentic Fast Microscope Optics & sCMOS Sensor Stage ──

    def _apply_optics_and_sensor(
        self,
        viewport: np.ndarray,
        exposure: float,
        intensity: float,
    ) -> np.ndarray:
        """Apply realistic widefield/TIRF microscope optics + sCMOS camera model:
        1. Photobleaching (if enabled on the channel pipeline)
        2. Diffraction-limited PSF + Z-stage defocus blur (fast pyramid blur)
        3. Soft widefield out-of-focus optical bloom (pyramid blur)
        4. Linear (exposure / 50.0) * intensity scaling (intensity=0 -> dark)
        5. Off-center illumination vignetting
        6. Exposure-scaled dark-current hot pixels + camera baseline offset
        7. sCMOS Poisson shot noise + Gaussian read noise
        """
        mode = self.mode
        cfg = self._CHANNEL_OPTICS.get(mode, self._CHANNEL_OPTICS[0])
        f = viewport.astype(np.float32, copy=False)

        # Optional modality / channel lockout & photobleaching support
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel")
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros(f.shape[:2], dtype=np.uint8)

        exposure_eff = min(
            float(exposure),
            float(modality.get("exposure_ceiling_ms", float("inf"))),
        )

        # Cumulative photobleaching if explicitly enabled via enable_photobleaching()
        pipe = self._pipeline.get(mode)
        if pipe is not None and pipe.photobleach_rate > 0 and mode > 0:
            fluor = self._active_fluorophore()
            bleach_kx = float(fluor.bleach_kx) if fluor is not None else 1.0
            rate = (pipe.photobleach_rate
                    * modality.get("bleach_rate_mult", 1.0)
                    * bleach_kx)
            if rate > 0:
                if pipe._bleach_map is None or pipe._bleach_map.shape != f.shape:
                    pipe._bleach_map = np.zeros(f.shape, dtype=np.float64)
                pipe._bleach_map += (f.astype(np.float64) / 255.0) * exposure_eff * rate
                pipe._total_exposure += exposure_eff
                f = f * np.exp(-pipe._bleach_map).astype(np.float32)

        # PSF + Z-focus defocus (in output viewport pixels)
        mag_scale = max(1.0, float(self.current_objectiv) / 10.0)
        psf_mult = float(modality.get("psf_sigma_mult", 1.0))
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
            psf_mult *= sted_psf_sigma_mult(sted_sat)

        dz = abs(float(self.focal_plane) - float(self.tissue_z))
        half_dof = float(self._dof) * 0.5
        defocus_sigma = 0.0
        if dz > half_dof:
            defocus_sigma = min(
                (dz - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5),
                30.0,
            )

        sigma = cfg["psf_sigma"] * (mag_scale ** 0.5) * psf_mult + defocus_sigma
        if sigma > 0.05:
            f = fast_blur(f, sigma)

        # Widefield out-of-focus optical bloom (fast pyramid blur)
        b_near = cfg["bloom_near"]
        b_far = cfg["bloom_far"]
        if b_near > 0.0 or b_far > 0.0:
            scale_root = mag_scale ** 0.5
            glow = np.zeros_like(f)
            if b_near > 0.0:
                glow += np.float32(b_near) * fast_blur(
                    f, cfg["bloom_near_sigma"] * scale_root
                )
            if b_far > 0.0:
                glow += np.float32(b_far) * fast_blur(
                    f, cfg["bloom_far_sigma"] * scale_root
                )
            # Keep peak energy luminous while giving glowing wave fronts soft bloom
            core_weight = np.float32(1.0 - 0.30 * (b_near + b_far))
            f = core_weight * f + glow

        # Linear exposure & illumination scaling (intensity=0 -> dark!)
        gain = max(0.0, (exposure_eff / 50.0) * float(intensity))
        f *= np.float32(gain)

        # Off-center widefield / TIRF illumination vignetting
        h, w = f.shape[:2]
        f *= vignette_map(
            (h, w),
            strength=cfg["vignette"],
            center=cfg["vignette_center"],
            clip=(0.35, 1.05),
        )

        # sCMOS camera dark-current hot pixels (scale with exposure) & baseline offset
        idx, amp = hot_pixels(
            (h, w),
            seed=20260924 + h * 31 + w,
            intensity=(10.0, 34.0),
            fraction=1.5e-4,
        )
        f.reshape(-1)[idx] += amp * np.float32(max(0.0, exposure_eff) / 50.0)
        f += np.float32(cfg["offset"])

        # sCMOS sensor noise: Gaussian read noise + Poisson shot noise
        noise = self._cam_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (
            np.float32(cfg["read_std"])
            + np.float32(cfg["photon_k"]) * np.sqrt(np.maximum(f, 0.0))
        )

        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear exposure/intensity scaling (retained for direct hook callers)."""
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Clean empty supported-lipid-bilayer coverslip (transparent chemical waves)."""
        h, w = self.viewport_height, self.viewport_width
        zeros = np.zeros((h, w), dtype=np.float32)
        return OpticalPathField(
            opd=zeros,
            absorb=zeros,
            scatter=zeros,
            scale=float(self.current_objectiv) / 10.0,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field for activator U / inhibitor V."""
        full = self._render_field_float(mode_id)
        return self._crop_fov(full).astype(np.float32, copy=False)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0,
                   **kwargs) -> np.ndarray:
        """Capture a photorealistic 2D uint8 sensor frame.

        The SLM stim mask is ephemeral: active only for the snap in which it is
        supplied. Pure sensor output (no text/overlays), float32 optical path
        with diffraction PSF, widefield bloom, Z-focus defocus, exact periodic
        XY pan, linear exposure/intensity scaling, vignetting, hot pixels, and
        sCMOS shot/read noise.
        """
        self._update_mode()
        self._update_objectif()
        if mask is None:
            self._stim_mask = None
        else:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        # 1. Clean world-space continuous optical field (float32, 2D)
        full = self._render_field_float(self.mode)

        # 2. Exact periodic XY stage pan & objective FOV zoom
        viewport = self._crop_fov(full)

        # 3. Optional geometric & structured-illumination hooks
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)

        # LightSheet / SIMPattern clip float inputs to [0, 1] in SimBase, so
        # only invoke them when active and rescale cleanly around [0, 1].
        if self.mode != 0:
            ls_offsets = self._active_lightsheet_offsets()
            if any(abs(v) >= 1e-6 for v in ls_offsets):
                viewport = self._apply_lightsheet_envelope(viewport / 255.0) * 255.0
            sim_state = self.state_devices.get("SIMPattern")
            if sim_state and abs(float(sim_state.get("k_lp_per_px", 0.0))) >= 1e-9:
                viewport = self._apply_sim_pattern(viewport / 255.0) * 255.0

        # 4. Microscope PSF + Z-defocus + widefield bloom + exposure + sCMOS noise
        return self._apply_optics_and_sensor(viewport, exposure, intensity)

    def _handle_mask(self, mask):
        """Apply SLM optogenetic mask: map viewport mask to periodic world grid."""
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("label", mode_dev.get("Label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        obj = self.current_objectiv
        fov_world = min(
            self._FOV_MAP.get(obj, min(512, self.width)),
            self.width, self.height,
        )
        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width / 2.0
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height / 2.0
        x0 = int(round(cx_world - fov_world / 2.0)) % self.width
        y0 = int(round(cy_world - fov_world / 2.0)) % self.height

        if mask.shape != (fov_world, fov_world):
            mask_fov = cv2.resize(
                mask.astype(np.float32), (fov_world, fov_world),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            mask_fov = mask.astype(np.float32)

        # Optically feather SLM beam boundary (diffraction-limited projection)
        mask_fov = cv2.GaussianBlur(mask_fov, (0, 0), 3.0)
        mask_fov = np.clip(mask_fov, 0.0, 1.0)

        if fov_world == self.width and fov_world == self.height and x0 == 0 and y0 == 0:
            self._stim_mask = mask_fov
        else:
            world_mask = np.zeros((self.height, self.width), dtype=np.float32)
            ys = (np.arange(fov_world) + y0) % self.height
            xs = (np.arange(fov_world) + x0) % self.width
            world_mask[np.ix_(ys, xs)] = mask_fov
            self._stim_mask = world_mask

    def _get_pad_bg(self) -> int:
        """Background for out-of-bounds padding: 140 for BF, 0 for fluoro."""
        return 140 if self.mode == 0 else 0

    def reset(self, seed: int = None):
        """Reset PDE, bilayer substrate (if new seed), and RNGs to initial state."""
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(self._seed)
            self._init_bilayer_substrate(self._seed)

        self._noise_rng = np.random.default_rng(self._seed + 7777)
        self._cam_rng = np.random.default_rng(self._seed + 31337)
        self._substep_rem = 0.0

        self.U = np.ones((self.height, self.width), dtype=np.float32)
        self.V = np.zeros((self.height, self.width), dtype=np.float32)

        is_spiral = self.F < 0.024 and self.K <= 0.052
        self._seed_perturbation(self._seed, asymmetric=is_spiral)

        if self.F > 0.05 and self.K > 0.06:
            n_pre = 18000
        elif self.F > 0.03 and self.K > 0.058:
            n_pre = 15000
        elif self.F < 0.025 and self.K < 0.055:
            n_pre = 12000
        else:
            n_pre = 4000
        self._evolve(n_pre)
        if self._spectral_mixer is not None:
            self._spectral_mixer.invalidate()
        self._snap_count = 0
        self._time = 0.0

    # ── Ground truth for grading ──

    def get_wave_speed(self, n_steps: int = 500) -> float:
        """Estimate wave propagation speed by tracking front movement."""
        U_save = self.U.copy()
        V_save = self.V.copy()

        thresh = 0.15
        front_before = (self.V > thresh).astype(np.float64)
        centroid_before = np.array(np.where(front_before > 0)).mean(axis=1)

        self._evolve(n_steps)
        front_after = (self.V > thresh).astype(np.float64)
        centroid_after = np.array(np.where(front_after > 0)).mean(axis=1)

        self.U = U_save
        self.V = V_save

        dist = np.linalg.norm(centroid_after - centroid_before)
        return float(dist / n_steps)

    def get_pattern_stats(self) -> dict:
        """Return statistics about the current pattern."""
        v = self.V
        thresh = 0.10
        active = v > thresh
        n_active = int(active.sum())
        total = self.width * self.height
        coverage = round(n_active / total, 3)

        mean_v = round(float(v.mean()), 4)
        max_v = round(float(v.max()), 4)
        mean_u = round(float(self.U.mean()), 4)

        return {
            "coverage_v": coverage,
            "mean_v": mean_v,
            "max_v": max_v,
            "mean_u": mean_u,
            "n_active_pixels": n_active,
            "grid_size": self.width,
            "F": self.F,
            "K": self.K,
            "time": self._time,
        }

    def get_ground_truth(self) -> dict:
        """Return full ground truth for grading."""
        stats = self.get_pattern_stats()
        stats["slm_mode"] = "inhibit" if self._slm_mode == 1 else "excite"
        return stats
