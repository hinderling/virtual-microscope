"""
MicrofluidicsSim — cells flowing through microfluidic channels.

Fundamentally different from other backends: confined geometry with
pressure-driven flow. Cells move through channels, can be trapped,
sorted, or exposed to chemical gradients.

Device geometry:
  - Main channel: horizontal, ~100px wide, cells flow left→right
  - Side channels (optional): branch off for sorting/collection
  - Traps (optional): small constrictions that catch cells
  - Gradient zone: chemical gradient across channel width (top→bottom)

Physics:
  - Laminar flow: parabolic velocity profile (faster in center)
  - Cells are carried by flow, with some Brownian diffusion
  - Larger cells move slower (Stokes drag)
  - Cells can be "trapped" at constrictions if larger than trap width
  - Chemical gradient: linear across channel width, affects cell behavior

Perfusion (optional):
  - Drug flows in from left when activated via enable_perfusion()
  - Reagent advects with flow + diffuses laterally
  - Cells accumulate drug exposure over time
  - Above lethal threshold: cells die (stop moving, change fluorescence)
  - Membrane channel shows live reagent concentration field

Channels:
  - mode 0 (brightfield): Channel walls + flowing cells (phase contrast)
  - mode 1 (nucleus): DAPI — nuclear staining of flowing cells
  - mode 2 (membrane): Fluorescent dye gradient OR reagent concentration

Usage:
    sim = MicrofluidicsSim(n_cells=30, seed=42)
    sim.enable_perfusion(lethal_conc=5.0)  # optional
    bridge = SimulationBridge(sim)
"""

import math
import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


_N_POLY = 48
_POLY_ANG = np.linspace(0.0, 2.0 * np.pi, _N_POLY, endpoint=False, dtype=np.float32)
_POLY_COS = np.cos(_POLY_ANG)
_POLY_SIN = np.sin(_POLY_ANG)


class MicrofluidicsSim(SimBase):
    """Microfluidic channel simulation with flowing cells."""

    continuous = True
    _default_temperature = 20.0
    wellplate_supported: bool = False

    def __init__(self, n_cells=30, channel_width=100, flow_speed=3.0,
                 world_size=512, seed=42, viewport_width=512, viewport_height=512,
                 n_traps=0, gradient=False, internal_scale: int = 1):
        """
        Parameters:
            n_cells: number of cells in the channel
            channel_width: width of the main channel in pixels
            flow_speed: base flow speed (px/step) at channel center
            world_size: full image size
            seed: random seed
            n_traps: number of trapping constrictions (0 = none)
            gradient: whether to add a chemical gradient across channel width
        """
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,
                ("TagGFP2(483/506)", "BLUE"): 2,
            },
        )

        self.n_cells = n_cells
        self.channel_width = channel_width
        self.flow_speed = flow_speed
        # Remember the constructor's flow speed so the Perfusion="Off" default
        # doesn't silently zero it on the first step (pre-v4 latent bug: a
        # caller passing flow_speed=8 saw flow=0 after one step because the
        # perfusion device defaults to "Off" → speed_map["Off"]=0 clobbered
        # the constructor value).  When Perfusion is unset / Off, use the
        # constructor speed as baseline; only honour the device speed map
        # when the device has been explicitly set to a flow label.
        self._baseline_flow_speed = float(flow_speed)
        self._seed = seed
        self.n_traps = n_traps
        self.has_gradient = gradient

        # Optical pipeline per channel (fast sensor shot+read noise is applied
        # in _apply_exposure; OpticalPipeline handles PSF, photobleaching,
        # chromatic aberration, and AO/STED hooks).
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.55, noise={}, vignette=0.0, rng_seed=seed + 100),
            1: OpticalPipeline(psf_sigma=0.75, noise={}, vignette=0.0, rng_seed=seed + 101),
            2: OpticalPipeline(psf_sigma=0.70, noise={}, vignette=0.0, rng_seed=seed + 102),
        }

        # Render caches (static PDMS substrate, walls, traps, textures, vignette)
        self._bf_static_cache = None
        self._tx_static_cache = None
        self._nuc_static_cache = None
        self._grad_static_cache = None

        # Modular rig optics declarations (TransmittedOpticsEngine + FPbase spectral mixing)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("fluorescein", 2, "FITC"),
        ]
        self._cell_tile_cache: dict = {}
        self._rendered_viewport_ready = False
        self._defocus_applied_in_render = False
        self._current_exposure = 50.0

        # Z-focus optical defocus parameters (cells distributed in ±3 µm around channel z=0)
        self._cell_z_span_um = 3.0
        self._defocus_blur_table = {10: 1.1, 20: 1.5, 40: 2.2, 100: 3.5}

        # Perfusion (off by default)
        self._perfusion_enabled = False
        self._perfusion_active = False
        self._perfusion_start_time = None
        self._drug_name = "cytotoxic"
        self._lethal_conc = 5.0
        self._drug_diffusion = 2.0
        self._reagent_field = None
        self._cell_drug_exposure = None
        self._drug_flow_speed = None

        # Time (separate from SimBase._time; used for perfusion tracking)
        self.time = 0.0

        # Initialize
        self._rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(seed + 999)
        self._init_geometry()
        self._init_cells()
        self._init_cell_morphology()

    def _init_geometry(self):
        """Set up channel geometry (exact single source of truth for walls & trap pillars)."""
        w, h = self.width, self.height
        # Main channel: horizontal, centered vertically
        self._channel_y0 = h // 2 - self.channel_width // 2
        self._channel_y1 = h // 2 + self.channel_width // 2

        # Channel walls (list of wall segments for rendering)
        self._walls = [
            (0, self._channel_y0, w, self._channel_y0),  # top wall
            (0, self._channel_y1, w, self._channel_y1),  # bottom wall
        ]

        # Traps: narrow constrictions in the channel with exact rounded-capsule geometry
        self._traps = []
        self._trap_render_params = []
        if self.n_traps > 0:
            rng = self._rng
            trap_rng = np.random.default_rng(self._seed + 1234)
            trap_spacing = w // (self.n_traps + 1)
            for i in range(self.n_traps):
                tx = (i + 1) * trap_spacing + int(rng.normal(0, 10))
                trap_width = int(rng.integers(12, 18))  # narrow central opening
                # Subtle organic vertical offset while preserving exact opening == trap_width
                max_shift = max(1, min(4, (self.channel_width - trap_width) // 6))
                v_shift = int(rng.integers(-max_shift, max_shift + 1))
                protrusion_top = int(max(6, (self.channel_width - trap_width) // 2 + v_shift))
                protrusion_bot = int(max(6, self.channel_width - trap_width - protrusion_top))
                actual_gap = int((self._channel_y1 - protrusion_bot) - (self._channel_y0 + protrusion_top))

                pw_top = max(2.2, 4.0 + float(trap_rng.normal(0.0, 0.35)))
                pw_bot = max(2.2, 4.0 + float(trap_rng.normal(0.0, 0.35)))
                p_top_end = float(self._channel_y0 + protrusion_top)
                p_bot_start = float(self._channel_y1 - protrusion_bot)
                stem_end_top = max(float(self._channel_y0), p_top_end - pw_top)
                stem_start_bot = min(float(self._channel_y1), p_bot_start + pw_bot)

                self._traps.append({
                    "x": int(tx),
                    "width": actual_gap,
                    "y_top": self._channel_y0,
                    "y_bot": self._channel_y1,
                    "protrusion_top": protrusion_top,
                    "protrusion_bot": protrusion_bot,
                    "pw_top": pw_top,
                    "pw_bot": pw_bot,
                    "p_top_end": p_top_end,
                    "p_bot_start": p_bot_start,
                    "stem_end_top": stem_end_top,
                    "stem_start_bot": stem_start_bot,
                    "gap_y_mid": 0.5 * (p_top_end + p_bot_start),
                })
                self._trap_render_params.append((pw_top, pw_bot))

        # Gradient: linear across channel width (top = low, bottom = high)
        if self.has_gradient:
            self._gradient_strength = self._rng.uniform(0.5, 1.0)
        else:
            self._gradient_strength = 0.0

    # ── Exact analytic solid-boundary SDF & incompressible streamline field ──

    def solid_sdf_and_normal(self, x: float, y: float) -> tuple[float, float, float]:
        """Exact signed distance (positive in fluid, <=0 in PDMS) and outward normal."""
        # Main horizontal channel walls
        d_top = y - float(self._channel_y0)
        d_bot = float(self._channel_y1) - y
        if d_top <= d_bot:
            min_d, nx, ny = d_top, 0.0, 1.0
        else:
            min_d, nx, ny = d_bot, 0.0, -1.0

        # Rounded-capsule PDMS trap pillars (exact match to _build_pdms_mask)
        for trap in self._traps:
            tx = float(trap["x"])
            dx = x - tx
            # Quick horizontal reject
            max_pw = max(trap["pw_top"], trap["pw_bot"])
            if abs(dx) - max_pw >= min_d:
                continue

            # Top pillar capsule: spine (tx, -inf)..(tx, stem_end_top), radius pw_top
            qy_t = min(y, trap["stem_end_top"])
            dy_t = y - qy_t
            dc_t = math.hypot(dx, dy_t)
            d_pt = dc_t - trap["pw_top"]
            if d_pt < min_d:
                min_d = d_pt
                if dc_t > 1e-6:
                    nx, ny = dx / dc_t, dy_t / dc_t
                else:
                    nx, ny = -1.0, 0.0

            # Bottom pillar capsule: spine (tx, stem_start_bot)..(tx, +inf), radius pw_bot
            qy_b = max(y, trap["stem_start_bot"])
            dy_b = y - qy_b
            dc_b = math.hypot(dx, dy_b)
            d_pb = dc_b - trap["pw_bot"]
            if d_pb < min_d:
                min_d = d_pb
                if dc_b > 1e-6:
                    nx, ny = dx / dc_b, dy_b / dc_b
                else:
                    nx, ny = -1.0, 0.0

        return min_d, nx, ny

    def min_solid_distance(self, x: float, y: float) -> float:
        """Return exact signed distance from (x, y) to nearest channel wall or PDMS pillar."""
        d, _, _ = self.solid_sdf_and_normal(x, y)
        return d

    def _project_outside_solids(self, x: float, y: float, min_dist: float,
                                n_iters: int = 4) -> tuple[float, float]:
        """Hard Gauss-Seidel geometric projection enforcing sdf(x, y) >= min_dist."""
        y0_lim = float(self._channel_y0) + min_dist
        y1_lim = float(self._channel_y1) - min_dist
        if y0_lim > y1_lim:
            y_mid = 0.5 * (self._channel_y0 + self._channel_y1)
            y0_lim = y1_lim = y_mid

        for _ in range(n_iters):
            changed = False
            # Channel top & bottom walls
            if y < y0_lim:
                y = y0_lim
                changed = True
            elif y > y1_lim:
                y = y1_lim
                changed = True

            # Every trap's top & bottom rounded pillar
            for trap in self._traps:
                tx = float(trap["x"])
                dx = x - tx
                pw_t = trap["pw_top"]
                pw_b = trap["pw_bot"]
                if abs(dx) > max(pw_t, pw_b) + min_dist + 1.0:
                    continue

                # Top pillar capsule
                qy_t = min(y, trap["stem_end_top"])
                dy_t = y - qy_t
                dc_t = math.hypot(dx, dy_t)
                req_t = pw_t + min_dist
                if dc_t < req_t:
                    if dc_t > 1e-6:
                        nx_t, ny_t = dx / dc_t, dy_t / dc_t
                    else:
                        nx_t, ny_t = (-1.0 if dx <= 0.0 else 1.0), 0.0
                    push = req_t - dc_t
                    x += nx_t * push
                    y += ny_t * push
                    dx = x - tx
                    changed = True

                # Bottom pillar capsule
                qy_b = max(y, trap["stem_start_bot"])
                dy_b = y - qy_b
                dc_b = math.hypot(dx, dy_b)
                req_b = pw_b + min_dist
                if dc_b < req_b:
                    if dc_b > 1e-6:
                        nx_b, ny_b = dx / dc_b, dy_b / dc_b
                    else:
                        nx_b, ny_b = (-1.0 if dx <= 0.0 else 1.0), 0.0
                    push = req_b - dc_b
                    x += nx_b * push
                    y += ny_b * push
                    changed = True

            if not changed:
                break

        # Final clamp to channel bounds
        if y < y0_lim:
            y = y0_lim
        elif y > y1_lim:
            y = y1_lim
        return x, y

    def _flow_velocity(self, x: float, y: float) -> tuple[float, float]:
        """Incompressible laminar Poiseuille flow with smooth streamline funneling around traps."""
        v_max = float(self.flow_speed)
        if v_max <= 0.0:
            return 0.0, 0.0

        y_top = float(self._channel_y0)
        y_bot = float(self._channel_y1)
        half_w0 = 0.5 * (y_bot - y_top)

        # Accumulate smooth constriction envelope from nearby traps
        y_lo = y_top
        y_hi = y_bot
        dy_lo_dx = 0.0
        dy_hi_dx = 0.0
        sigma_x = 20.0
        inv_s2 = 1.0 / (sigma_x * sigma_x)
        near_trap = None
        near_b = 0.0

        for trap in self._traps:
            dx = x - float(trap["x"])
            if abs(dx) > 72.0:
                continue
            b = math.exp(-0.5 * dx * dx * inv_s2)
            db_dx = -b * dx * inv_s2
            pt = float(trap["protrusion_top"])
            pb = float(trap["protrusion_bot"])
            y_lo += b * pt
            y_hi -= b * pb
            dy_lo_dx += db_dx * pt
            dy_hi_dx -= db_dx * pb
            if b > near_b:
                near_b = b
                near_trap = trap

        y_mid = 0.5 * (y_lo + y_hi)
        h_eff = max(2.5, 0.5 * (y_hi - y_lo))
        dy_mid_dx = 0.5 * (dy_lo_dx + dy_hi_dx)
        dh_eff_dx = 0.5 * (dy_hi_dx - dy_lo_dx)

        eta = (y - y_mid) / h_eff
        if abs(eta) < 1.0:
            # Continuity boost through narrow throat (capped for clean numerical stability)
            flux_boost = min(2.35, half_w0 / h_eff)
            vx = v_max * flux_boost * (1.0 - eta * eta)
            vy = vx * (dy_mid_dx + eta * dh_eff_dx)
            # Gentle transverse slip along upstream pillar shoulder into the throat
            if near_trap is not None and x < float(near_trap["x"]) and near_b > 0.15:
                gap_mid = float(near_trap["gap_y_mid"])
                vy += (gap_mid - y) * 0.045 * v_max * near_b
            return vx, vy

        # Upstream/downstream baffle corner outside main jet: smoothly sweep toward gap opening
        if near_trap is not None:
            gap_mid = float(near_trap["gap_y_mid"])
            sgn = 1.0 if gap_mid > y else -1.0
            if x <= float(near_trap["x"]):
                # Upstream of pillar: sweep along face into central constriction opening
                vx = 0.20 * v_max * (1.0 - 0.5 * near_b)
                vy = sgn * v_max * (0.58 * near_b + 0.15)
            else:
                # Downstream recirculation wake: gently drift rightward and rejoin lumen
                vx = 0.25 * v_max
                vy = sgn * 0.15 * v_max * near_b
            return vx, vy

        # Standard channel wall no-slip fallback
        return 0.0, 0.0

    def _init_cells(self):
        """Place cells strictly inside the fluid lumen with zero wall or pillar overlap."""
        rng = self._rng

        # Cell properties
        self._cell_x = np.zeros(self.n_cells)
        self._cell_y = np.zeros(self.n_cells)
        self._cell_radius = np.zeros(self.n_cells)
        self._cell_type = []  # 'small', 'medium', 'large'
        self._cell_trapped = np.zeros(self.n_cells, dtype=bool)
        self._cell_trap_idx = np.full(self.n_cells, -1, dtype=np.int32)
        self._cell_intensity = np.zeros(self.n_cells)  # nuclear staining
        self._cell_alive = np.ones(self.n_cells, dtype=bool)

        # Continuous viscoelastic deformation & velocity states (C1-smooth across
        # approach, pillar contact, trapping, hydrodynamic bulge, and release)
        self._cell_vx = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_vy = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_aspect = np.ones(self.n_cells, dtype=np.float64)
        self._cell_trap_strain = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_bulge = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_rear_flat = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_squeeze_y = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_teardrop_state = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_nuc_shift = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_deform_angle = np.zeros(self.n_cells, dtype=np.float64)
        self._cell_softness = np.ones(self.n_cells, dtype=np.float64)

        for i in range(self.n_cells):
            # Cell types with different sizes
            ctype = rng.choice(["small", "medium", "large"], p=[0.4, 0.4, 0.2])
            self._cell_type.append(ctype)

            if ctype == "small":
                r = float(rng.uniform(3, 5))
                self._cell_intensity[i] = rng.uniform(160, 200)
            elif ctype == "medium":
                r = float(rng.uniform(5, 8))
                self._cell_intensity[i] = rng.uniform(175, 215)
            else:  # large
                r = float(rng.uniform(8, 12))
                self._cell_intensity[i] = rng.uniform(190, 230)
            self._cell_radius[i] = r

            # Sample strictly inside open fluid lumen (clear of walls, pillars, and other cells)
            margin_y = r + 1.5
            y_lo = min(self._channel_y0 + margin_y, 0.5 * (self._channel_y0 + self._channel_y1))
            y_hi = max(self._channel_y1 - margin_y, 0.5 * (self._channel_y0 + self._channel_y1))
            best_x, best_y = 20.0, 0.5 * (self._channel_y0 + self._channel_y1)
            placed = False
            for _try in range(120):
                cx = float(rng.uniform(20.0, self.width - 20.0))
                cy = float(rng.uniform(y_lo, y_hi))
                if self.min_solid_distance(cx, cy) < r + 1.5:
                    continue
                if _try < 95 and i > 0:
                    dx = self._cell_x[:i] - cx
                    dy = self._cell_y[:i] - cy
                    min_sep = self._cell_radius[:i] + r + 1.6
                    if np.any(dx * dx + dy * dy < min_sep * min_sep):
                        continue
                best_x, best_y = cx, cy
                placed = True
                break
            if not placed:
                best_x, best_y = self._project_outside_solids(best_x, best_y, r + 1.0)
            self._cell_x[i] = best_x
            self._cell_y[i] = best_y

        # Enforce zero initial cell-cell or cell-wall overlaps via iterative elastic packing
        self._relax_cell_overlaps(n_iters=14, respect_trapped=False)

        # Track cells that have exited (for counting throughput)
        self._cells_exited = 0
        self._cells_entered = 0

        # SLM release tracking
        self._release_events = []  # list of {"cell_idx", "cell_type", "time", "x", "y"}
        self._slm_release_threshold = 100  # minimum SLM pixel value to trigger release

    def _init_cell_morphology(self):
        """Pre-compute per-cell rendering details (nucleolus, Z height, texture, shape)."""
        rng = self._rng
        n = self.n_cells
        # Each cell gets a nucleolus offset and size (visible at 40x+)
        self._nuc_offset_x = rng.uniform(-0.18, 0.18, n)
        self._nuc_offset_y = rng.uniform(-0.18, 0.18, n)
        self._nucleolus_r_frac = rng.uniform(0.15, 0.25, n)
        # Per-cell texture seed for chromatin / cytoplasmic granule pattern
        self._cell_texture_seed = rng.integers(0, 100000, n)

        # Separate deterministic RNG for rich optical appearance so core
        # physics / cell positions remain identical to earlier versions.
        morph_rng = np.random.default_rng(self._seed + 31415)
        # Cell Z-height relative to focal plane in [-1, 1]:
        # |z| small -> sharp translucent granular interior;
        # |z| larger -> bright refractile phase-contrast center + broader halo.
        self._cell_z_offset = morph_rng.uniform(-1.0, 1.0, n).astype(np.float32)
        # Rigid tile-offset per cell so internal granules & chromatin move with cell
        self._cell_tex_off = morph_rng.uniform(0.0, 1.0, (n, 2)).astype(np.float32)
        # Organic subtle contour wobble harmonics (2nd & 3rd modes)
        self._cell_wobble_a2 = morph_rng.uniform(0.015, 0.045, n).astype(np.float32)
        self._cell_wobble_p2 = morph_rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32)
        self._cell_wobble_a3 = morph_rng.uniform(0.01, 0.035, n).astype(np.float32)
        self._cell_wobble_p3 = morph_rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32)
        # Subtle hydrodynamic teardrop asymmetry when elongated in shear flow
        self._cell_teardrop = morph_rng.uniform(0.04, 0.14, n).astype(np.float32)
        # Slight flow tilt jitter (radians)
        self._cell_tilt = morph_rng.uniform(-0.07, 0.07, n).astype(np.float32)
        # Realistic DAPI nuclear brightness heterogeneity (lognormal spread)
        self._cell_dapi_gain = np.clip(
            np.exp(morph_rng.normal(0.0, 0.22, n)), 0.62, 1.32
        ).astype(np.float32)
        # Precomputed per-cell nucleoli & heterochromatin foci (avoids per-frame RNG)
        self._cell_nucleoli = []
        self._cell_foci = []
        for i in range(n):
            k_nl = int(morph_rng.choice([1, 1, 2]))
            nls = [
                (float(morph_rng.uniform(0, 2 * np.pi)),
                 float(morph_rng.uniform(0.10, 0.42)),
                 float(self._nucleolus_r_frac[i] * morph_rng.uniform(0.75, 1.05)))
                for _ in range(k_nl)
            ]
            self._cell_nucleoli.append(nls)
            k_f = int(morph_rng.integers(2, 5))
            foci = [
                (float(morph_rng.uniform(0, 2 * np.pi)),
                 float(morph_rng.uniform(0.15, 0.72)),
                 float(morph_rng.uniform(0.14, 0.24)),
                 float(morph_rng.uniform(0.10, 0.24)))
                for _ in range(k_f)
            ]
            self._cell_foci.append(foci)

        # Precompute periodic Fourier-filtered cellular texture tile (128 world px @ 2px/world)
        tile_rng = np.random.default_rng(self._seed + 4242)
        self._tex_world = 128.0
        self._tex_base_ppw = 2.0
        tn = int(self._tex_world * self._tex_base_ppw)
        kf = np.fft.fftfreq(tn)
        sig = 0.85 * self._tex_base_ppw
        filt = np.exp(-2.0 * (np.pi * sig) ** 2 * (kf[:, None] ** 2 + kf[None, :] ** 2))
        tile = np.real(np.fft.ifft2(np.fft.fft2(tile_rng.standard_normal((tn, tn))) * filt))
        self._base_cell_tile = ((tile - tile.mean()) / (tile.std() + 1e-6)).astype(np.float32)

        # Precompute world-resolution PDMS cast-elastomer texture & dust specks
        self._init_pdms_textures()

        # Precompute lightweight fluid-borne micro-debris particles (separate RNG,
        # zero impact on cell positions / ground truth) for laminar flow streaking
        self._init_flow_debris()

        # Per-cell cortical softness heterogeneity & steady-state initial deformation
        self._cell_softness = morph_rng.uniform(0.84, 1.20, n).astype(np.float64)
        self._init_viscoelastic_states()
        # Re-relax with steady-state shear aspect ratios so elongated cells never overlap at t=0
        self._relax_cell_overlaps(n_iters=10, respect_trapped=False)

    def _relax_cell_overlaps(self, n_iters: int = 6, respect_trapped: bool = True) -> None:
        """Iterative anisotropic soft-sphere steric relaxation + hard PDMS projection.

        Accounts for horizontal shear elongation so packed flowing & queued cells
        elastically kiss without ever overlapping like Venn diagrams.
        """
        n = self.n_cells
        if n <= 1 or n > 250:
            return
        xs = self._cell_x
        ys = self._cell_y
        rs = self._cell_radius
        trapped = self._cell_trapped if respect_trapped else np.zeros(n, dtype=bool)
        aspects = np.maximum(1.0, self._cell_aspect)
        # Effective contact semi-axes (horizontal shear elongation + vertical width)
        rx = rs * (aspects ** 0.56)
        ry = np.maximum(1.5, rs * (aspects ** -0.22))

        for _ in range(n_iters):
            dx_m = xs[:, None] - xs[None, :]
            dy_m = ys[:, None] - ys[None, :]
            sep_x = rx[:, None] + rx[None, :] + 0.9
            sep_y = ry[:, None] + ry[None, :] + 0.9
            # Normalized anisotropic distance (< 1 means overlapping ellipses)
            nx_m = dx_m / sep_x
            ny_m = dy_m / sep_y
            ndist = np.hypot(nx_m, ny_m)
            np.fill_diagonal(ndist, 1e6)
            mask = ndist < 1.0
            if not np.any(mask):
                break

            safe_nd = np.maximum(ndist, 0.08)
            overlap_frac = np.where(mask, (1.0 - ndist) / safe_nd, 0.0)
            # Push weight: free cells share half; free cell pushed strongly away from trapped cell
            push_w = np.where(trapped[None, :], 0.85, 0.48)
            push_w = np.where(trapped[:, None], 0.0, push_w)
            pf = overlap_frac * push_w

            # Displace along separation vector (with tiny lateral nudge if strictly head-on behind trap)
            disp_x = np.sum(dx_m * pf, axis=1)
            disp_y = np.sum(dy_m * pf, axis=1)
            # Cap per-iteration displacement for C1 smoothness
            mag = np.hypot(disp_x, disp_y)
            cap = np.where(mag > 2.2, 2.2 / np.maximum(mag, 1e-6), 1.0)
            xs += disp_x * cap
            ys += disp_y * cap

            # Keep inside fluid lumen & outside PDMS trap pillars
            for i in range(n):
                if trapped[i]:
                    continue
                r_i = float(rs[i])
                r_req = (r_i * 1.12 + 0.30) if not self._cell_alive[i] else (r_i + 0.25)
                px_i, py_i = self._project_outside_solids(float(xs[i]), float(ys[i]), r_req, n_iters=4)
                xs[i] = px_i
                ys[i] = py_i

    def _init_flow_debris(self):
        """Initialize sub-cellular fluid micro-debris particles advected by Poiseuille flow."""
        drng = np.random.default_rng(self._seed + 8888)
        n_deb = max(24, int(self.width * self.channel_width // 1300))
        self._debris_x = np.zeros(n_deb, dtype=np.float64)
        self._debris_y = np.zeros(n_deb, dtype=np.float64)
        self._debris_r = drng.uniform(0.50, 1.15, n_deb).astype(np.float32)
        self._debris_amp = drng.uniform(18.0, 38.0, n_deb).astype(np.float32)
        y_lo = float(self._channel_y0) + 3.0
        y_hi = float(self._channel_y1) - 3.0
        for k in range(n_deb):
            for _ in range(20):
                dx = float(drng.uniform(2.0, self.width - 2.0))
                dy = float(drng.uniform(y_lo, y_hi))
                if self.min_solid_distance(dx, dy) > 1.8:
                    self._debris_x[k] = dx
                    self._debris_y[k] = dy
                    break
            else:
                self._debris_x[k] = float(drng.uniform(2.0, self.width - 2.0))
                self._debris_y[k] = 0.5 * (y_lo + y_hi)

    def _free_shear_aspect(self, i: int) -> float:
        """Steady-state free-flow laminar shear & constriction bullet aspect ratio for cell i."""
        if not self._cell_alive[i]:
            return 1.0
        cx_i = float(self._cell_x[i])
        cy_i = float(self._cell_y[i])
        cy_mid = 0.5 * (self._channel_y0 + self._channel_y1)
        half_w = max(1.0, 0.5 * float(self.channel_width))
        y_rel = min(1.0, abs(cy_i - cy_mid) / half_w)
        speed_frac = max(0.0, 1.0 - y_rel * y_rel)
        flow_factor = min(2.5, max(0.0, float(self.flow_speed)) / 3.0)
        size_frac = 0.4 + 0.6 * min(1.0, float(self._cell_radius[i]) / 10.0)
        # Additional bullet/parachute shear elongation when squeezing through a narrow constriction
        constriction_boost = 0.0
        if self._traps and self.flow_speed > 0.2:
            for trap in self._traps:
                dx_t = abs(cx_i - float(trap["x"]))
                if dx_t < 24.0:
                    prox = math.exp(-0.5 * (dx_t / 9.0) ** 2)
                    tw = max(8.0, float(trap["width"]))
                    conf_ratio = min(1.4, (2.0 * float(self._cell_radius[i])) / tw)
                    constriction_boost = max(constriction_boost, 0.55 * prox * conf_ratio * min(1.5, flow_factor))
        return 1.0 + 0.85 * speed_frac * size_frac * flow_factor + constriction_boost

    def _init_viscoelastic_states(self):
        """Initialize each cell's viscoelastic state at steady free-flow equilibrium."""
        for i in range(self.n_cells):
            vx_fl, vy_fl = self._flow_velocity(float(self._cell_x[i]), float(self._cell_y[i]))
            drag = 1.0 / (1.0 + 0.05 * float(self._cell_radius[i]))
            self._cell_vx[i] = vx_fl * drag
            self._cell_vy[i] = vy_fl * drag
            asp = self._free_shear_aspect(i)
            self._cell_aspect[i] = asp
            self._cell_trap_strain[i] = 0.0
            self._cell_bulge[i] = 0.0
            self._cell_rear_flat[i] = 0.0
            self._cell_squeeze_y[i] = 0.0
            self._cell_nuc_shift[i] = 0.0
            self._cell_teardrop_state[i] = float(self._cell_teardrop[i]) * min(
                1.0, max(0.0, (asp - 1.15) * 1.15)
            )
            self._cell_deform_angle[i] = float(self._cell_tilt[i])

    def _update_viscoelastic_state(self, dt_sub: float):
        """Advance Kelvin-Voigt viscoelastic deformation states smoothly over dt_sub."""
        if dt_sub <= 0.0:
            return
        a_aspect = 1.0 - math.exp(-dt_sub / 3.2)
        a_strain = 1.0 - math.exp(-dt_sub / 4.2)
        a_nuc = 1.0 - math.exp(-dt_sub / 5.0)
        a_td = 1.0 - math.exp(-dt_sub / 2.6)
        a_ang = 1.0 - math.exp(-dt_sub / 2.2)

        v_flow = max(0.0, float(self.flow_speed))
        # Michaelis-Menten hydrodynamic pressure drive (0 at no flow, saturates at fast flow)
        flow_drive = v_flow / (v_flow + 1.05) if v_flow > 0.0 else 0.0
        n_traps = len(self._traps)

        for i in range(self.n_cells):
            if not self._cell_alive[i]:
                asp_t = 1.0
                strain_t = 0.0
                bulge_t = 0.0
                rear_t = 0.0
                squeeze_t = 0.0
                nuc_t = 0.0
                td_t = 0.0
                ang_t = float(self._cell_tilt[i])
            elif self._cell_trapped[i]:
                t_idx = int(self._cell_trap_idx[i])
                if t_idx < 0 or t_idx >= n_traps:
                    if n_traps > 0:
                        cx_i = float(self._cell_x[i])
                        t_idx = min(range(n_traps), key=lambda k: abs(float(self._traps[k]["x"]) - cx_i))
                        self._cell_trap_idx[i] = t_idx
                if 0 <= t_idx < n_traps:
                    trap = self._traps[t_idx]
                    tx = float(trap["x"])
                    tw = float(trap["width"])
                    gap_mid = float(trap["gap_y_mid"])
                    dy_gap = gap_mid - float(self._cell_y[i])
                    mouth_align = math.exp(-0.5 * (dy_gap / max(3.5, 0.48 * tw)) ** 2)
                    dx_aim = max(2.5, (tx + 5.0) - float(self._cell_x[i]))
                    ang_gap = max(-0.32, min(0.32, math.atan2(dy_gap, dx_aim)))
                    ang_t = ang_gap + 0.5 * float(self._cell_tilt[i])
                else:
                    tw = 14.0
                    mouth_align = 1.0
                    ang_t = float(self._cell_tilt[i])

                r = float(self._cell_radius[i])
                soft = float(self._cell_softness[i])
                size_comp = 0.78 + 0.22 * min(1.0, r / 10.0)
                conf = max(0.30, min(1.0, (2.0 * r - tw + 2.5) / max(tw, 6.0)))

                strain_t = min(1.0, flow_drive * soft * size_comp)
                bulge_t = min(0.88, 0.85 * strain_t * mouth_align)
                rear_t = min(0.36, 0.32 * strain_t)
                squeeze_t = min(0.72, 0.65 * strain_t * (0.50 + 0.50 * conf) * mouth_align)
                asp_t = 1.0 + 0.72 * strain_t
                nuc_t = min(0.38, 0.46 * bulge_t)
                td_t = 0.0
            else:
                asp_t = self._free_shear_aspect(i)
                strain_t = 0.0
                bulge_t = 0.0
                rear_t = 0.0
                squeeze_t = 0.0
                nuc_t = 0.0
                td_t = float(self._cell_teardrop[i]) * min(1.0, max(0.0, (asp_t - 1.15) * 1.15))
                vx_i = float(self._cell_vx[i])
                vy_i = float(self._cell_vy[i])
                if vx_i > 0.25:
                    flow_ang = max(-0.28, min(0.28, math.atan2(vy_i, max(vx_i, 0.8))))
                else:
                    flow_ang = 0.0
                ang_t = flow_ang + float(self._cell_tilt[i])

            self._cell_aspect[i] += (asp_t - self._cell_aspect[i]) * a_aspect
            self._cell_trap_strain[i] += (strain_t - self._cell_trap_strain[i]) * a_strain
            self._cell_bulge[i] += (bulge_t - self._cell_bulge[i]) * a_strain
            self._cell_rear_flat[i] += (rear_t - self._cell_rear_flat[i]) * a_strain
            self._cell_squeeze_y[i] += (squeeze_t - self._cell_squeeze_y[i]) * a_strain
            self._cell_nuc_shift[i] += (nuc_t - self._cell_nuc_shift[i]) * a_nuc
            self._cell_teardrop_state[i] += (td_t - self._cell_teardrop_state[i]) * a_td
            self._cell_deform_angle[i] += (ang_t - self._cell_deform_angle[i]) * a_ang

    def _init_pdms_textures(self):
        """Precompute static world-space PDMS elastomer texture and channel debris."""
        w, h = self.width, self.height
        rng = np.random.default_rng(self._seed + 777)

        # Smooth multi-scale PDMS cast waviness & micro-roughness (matte molded silicone)
        low = rng.standard_normal((max(4, h // 28), max(4, w // 28))).astype(np.float32)
        low = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        mid = rng.standard_normal((max(8, h // 9), max(8, w // 9))).astype(np.float32)
        mid = cv2.resize(mid, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = rng.standard_normal((h, w)).astype(np.float32)
        fine = cv2.GaussianBlur(fine, (0, 0), 0.65)
        # Subtle horizontal soft-lithography mold striations in PDMS
        row_var = rng.standard_normal((h, 1)).astype(np.float32)
        row_var = cv2.GaussianBlur(row_var, (1, 15), 2.5)
        self._pdms_tex_world = (1.75 * low + 1.05 * mid + 0.72 * fine + 0.68 * row_var).astype(np.float32)

        # Ultra-subtle SU-8 mold wall micro-roughness (straight at channel scale)
        wx_rough = rng.standard_normal((1, max(16, w // 16))).astype(np.float32)
        self._wall_rough_top = (
            cv2.resize(wx_rough, (w, 1), interpolation=cv2.INTER_CUBIC).flatten() * 0.14
        )
        wx_rough2 = rng.standard_normal((1, max(16, w // 16))).astype(np.float32)
        self._wall_rough_bot = (
            cv2.resize(wx_rough2, (w, 1), interpolation=cv2.INTER_CUBIC).flatten() * 0.14
        )

        # Static PDMS & channel out-of-focus dust specks: (x, y, radius, darkness, blur_r)
        self._pdms_specks = []
        n_pdms_specks = max(10, (w * h) // 18000)
        for _ in range(n_pdms_specks):
            sx = float(rng.uniform(10, w - 10))
            if rng.random() < 0.5:
                sy = float(rng.uniform(8, max(10, self._channel_y0 - 10)))
            else:
                sy = float(rng.uniform(min(h - 10, self._channel_y1 + 10), h - 8))
            # Mix of crisp tiny in-focus specks and soft out-of-focus dark dust blobs
            if rng.random() < 0.35:
                sr = float(rng.uniform(1.8, 3.4))
                sd = float(rng.uniform(14.0, 28.0))
                sb = float(rng.uniform(1.8, 3.2))
            else:
                sr = float(rng.uniform(0.65, 1.55))
                sd = float(rng.uniform(14.0, 32.0))
                sb = float(rng.uniform(0.6, 1.2))
            self._pdms_specks.append((sx, sy, sr, sd, sb))

        # Sparse tiny floating/stuck flecks inside the aqueous channel
        self._ch_specks = []
        n_ch_specks = max(2, w // 180)
        for _ in range(n_ch_specks):
            fx = float(rng.uniform(15, w - 15))
            fy = float(rng.uniform(self._channel_y0 + 8, self._channel_y1 - 8))
            fr = float(rng.uniform(0.7, 1.4))
            fd = float(rng.uniform(12.0, 22.0))
            self._ch_specks.append((fx, fy, fr, fd))

        # Trap render params are precomputed in _init_geometry so physics SDF and
        # PDMS rendering share the exact same pillar dimensions.

        # Patchy PDMS edge scatter modulation along x (for realistic fluorescence wall scatter)
        sc = rng.standard_normal((1, max(16, w // 12))).astype(np.float32)
        sc = cv2.resize(sc, (w, 1), interpolation=cv2.INTER_CUBIC).flatten()
        self._wall_scatter_mod = np.clip(0.85 + 0.35 * sc, 0.25, 1.65).astype(np.float32)

    # ── Perfusion ──

    def enable_perfusion(self, drug_name: str = "cytotoxic",
                         lethal_conc: float = 5.0,
                         diffusion_rate: float = 2.0,
                         drug_flow_speed: float | None = None):
        """Enable the perfusion system (drug initially off).

        Call start_perfusion() to begin flowing drug through the channel.

        Parameters:
            drug_name: label for the drug (for ground truth)
            lethal_conc: cumulative exposure that kills a cell
            diffusion_rate: lateral diffusion coefficient (px²/step)
            drug_flow_speed: override flow speed when Drug mode is active
                             (default None → uses speed_map value of 3.0)
        """
        self._perfusion_enabled = True
        self._drug_name = drug_name
        self._lethal_conc = lethal_conc
        self._drug_diffusion = diffusion_rate
        self._drug_flow_speed = drug_flow_speed
        # 1D reagent profile along channel length (x-axis)
        self._reagent_field = np.zeros(self.width, dtype=np.float32)
        self._cell_drug_exposure = np.zeros(self.n_cells, dtype=np.float64)

    def start_perfusion(self):
        """Begin flowing drug into the channel from the left inlet.

        Also routes the Perfusion device state to "Drug" so that the
        per-step _read_perfusion_state() doesn't immediately re-disable
        perfusion to its default "Off" label.
        """
        if not self._perfusion_enabled:
            return
        self._perfusion_active = True
        if self._perfusion_start_time is None:
            self._perfusion_start_time = self.time
        # Sync device state so step() doesn't undo us next tick.
        if "Perfusion" in self.state_devices:
            dev = self.state_devices["Perfusion"]
            labels = dev.get("labels") or {}
            for state, label in (labels.items() if isinstance(labels, dict)
                                 else enumerate(labels)):
                if label == "Drug":
                    dev["state"] = state
                    dev["label"] = "Drug"
                    break

    def stop_perfusion(self):
        """Stop drug flow (washout — existing reagent still advects out)."""
        self._perfusion_active = False

    def _update_reagent(self, dt: float):
        """Advect and diffuse the reagent field, update cell exposure."""
        if not self._perfusion_enabled or self._reagent_field is None:
            return

        rf = self._reagent_field

        # Inlet: constant concentration while perfusion is active
        if self._perfusion_active:
            rf[0] = 1.0

        # Advection: shift reagent rightward at mean flow speed
        # Use first-order upwind: new[x] = old[x] - v * dt * (old[x] - old[x-1]) / dx
        v_adv = self.flow_speed * 0.7  # mean flow speed (parabolic avg ≈ 0.67 * v_max)
        shift_px = v_adv * dt
        if shift_px >= 1.0:
            # Discrete shift
            n_shift = int(shift_px)
            rf[n_shift:] = rf[:-n_shift].copy()
            if self._perfusion_active:
                rf[:n_shift] = 1.0
            else:
                rf[:n_shift] = 0.0
        else:
            # Sub-pixel advection via interpolation
            new_rf = np.zeros_like(rf)
            alpha = shift_px
            new_rf[1:] = (1 - alpha) * rf[1:] + alpha * rf[:-1]
            if self._perfusion_active:
                new_rf[0] = 1.0
            rf[:] = new_rf

        # Diffusion: smooth along x (1D Gaussian blur)
        if self._drug_diffusion > 0:
            sigma = np.sqrt(2 * self._drug_diffusion * dt)
            if sigma > 0.3:
                ksize = int(sigma * 6) | 1  # ensure odd
                ksize = max(3, min(ksize, 31))
                rf[:] = cv2.GaussianBlur(
                    rf.reshape(1, -1), (ksize, 1), sigma
                ).flatten()

        # Outlet: reagent exits at right edge
        rf[-1] = rf[-2] * 0.95

        # Update cell drug exposure
        for i in range(self.n_cells):
            if not self._cell_alive[i]:
                continue
            xi = int(np.clip(self._cell_x[i], 0, self.width - 1))
            local_conc = float(rf[xi])
            self._cell_drug_exposure[i] += local_conc * dt

            # Cell death at lethal concentration
            if self._cell_drug_exposure[i] >= self._lethal_conc:
                self._cell_alive[i] = False

    def _temp_speed_factor(self) -> float:
        """Temperature-dependent factor for cell motility in the channel.

        Diffusion and active cell movement scale with temperature.
        Q10 ~ 1.5. Reference at 20°C (room temp for microfluidics).
        """
        return self._temp_q10_factor(
            q10=1.5, t_ref=20.0, cold_cutoff=8.0, cold_floor=0.1, heat_cutoff=None,
        )

    def _read_perfusion_state(self):
        """Read the Perfusion device and apply flow/drug settings.

        v4: when Perfusion is "Off" (default state for callers that never
        touch the device), preserve the constructor's flow_speed instead of
        zeroing it.  The device labels Slow/Medium/Fast/Drug do override
        the baseline flow as before (those represent explicit pump control).
        """
        if "Perfusion" not in self.state_devices:
            return
        label = self.state_devices["Perfusion"].get("label", "Off")
        speed_map = {"Slow": 1.0, "Medium": 3.0, "Fast": 10.0, "Drug": 3.0}
        if label == "Drug" and getattr(self, "_drug_flow_speed", None) is not None:
            self.flow_speed = self._drug_flow_speed
        elif label in speed_map:
            self.flow_speed = speed_map[label]
        else:  # "Off" or unknown — keep the constructor baseline
            self.flow_speed = self._baseline_flow_speed
        # Auto-start/stop perfusion drug delivery
        if label == "Drug" and self._perfusion_enabled and not self._perfusion_active:
            self.start_perfusion()
        elif label != "Drug" and self._perfusion_active:
            self._perfusion_active = False

    def step(self, dt: float = 1.0):
        """Advance simulation by one timestep with substepped wall/pillar collision resolution."""
        dt = float(dt)
        self.time += dt
        rng = self._rng

        # Read perfusion pump state (controls flow speed + drug)
        self._read_perfusion_state()

        # Temperature factor — scales Brownian diffusion & chemotaxis
        # (flow speed is pump-driven, not temperature-dependent)
        temp_factor = self._temp_speed_factor()

        # Z-drift
        self._accumulate_z_drift(dt)

        # Substep whenever flow speed * dt could otherwise tunnel across a pillar
        max_disp = max(1.0, float(self.flow_speed) * 2.4) * max(dt, 0.0)
        n_sub = max(1, int(math.ceil(max_disp / 1.25)))
        dt_sub = dt / n_sub
        sqrt_dt_sub = math.sqrt(max(dt_sub, 1e-6))
        a_vel = 1.0 - math.exp(-dt_sub / 0.8) if dt_sub > 0.0 else 0.0

        trap_occupied = [False] * len(self._traps)
        for i in range(self.n_cells):
            if self._cell_trapped[i]:
                ti = int(self._cell_trap_idx[i])
                if 0 <= ti < len(self._traps):
                    trap_occupied[ti] = True

        for _sub in range(n_sub):
            for i in range(self.n_cells):
                x = float(self._cell_x[i])
                y = float(self._cell_y[i])
                r = float(self._cell_radius[i])

                if self._cell_trapped[i]:
                    # Overdamped hydrodynamic seating creep into exact dual-pillar
                    # equilibrium (zero jump, zero penetration).
                    t_idx = int(self._cell_trap_idx[i])
                    if 0 <= t_idx < len(self._traps) and self.flow_speed > 0.0 and self._cell_alive[i]:
                        trap = self._traps[t_idx]
                        v_flow = float(self.flow_speed)
                        dx_t = min(0.35, 0.14 * v_flow) * dt_sub
                        dy_t = max(-0.45, min(0.45, 0.22 * (float(trap["gap_y_mid"]) - y))) * dt_sub
                        nx_pos, ny_pos = self._project_outside_solids(
                            x + dx_t, y + dy_t, r + 0.20, n_iters=6
                        )
                        if dt_sub > 1e-6:
                            self._cell_vx[i] += ((nx_pos - x) / dt_sub - self._cell_vx[i]) * a_vel
                            self._cell_vy[i] += ((ny_pos - y) / dt_sub - self._cell_vy[i]) * a_vel
                        self._cell_x[i] = nx_pos
                        self._cell_y[i] = ny_pos
                    else:
                        self._cell_vx[i] *= (1.0 - a_vel)
                        self._cell_vy[i] *= (1.0 - a_vel)
                    continue

                vx_fl, vy_fl = self._flow_velocity(x, y)

                if not self._cell_alive[i]:
                    # Dead cells drift passively along streamlines (no Brownian/chemotaxis)
                    dx = vx_fl * 0.5 * dt_sub
                    dy = vy_fl * 0.5 * dt_sub
                    r_req = r * 1.12 + 0.30
                else:
                    # Larger cells experience more Stokes drag
                    drag_factor = 1.0 / (1.0 + 0.05 * r)
                    vx = vx_fl * drag_factor
                    vy = vy_fl * drag_factor

                    # Brownian diffusion (smaller cells diffuse more)
                    diff_scale = 0.5 / (r ** 0.5) * temp_factor * sqrt_dt_sub
                    dx = vx * dt_sub + float(rng.normal(0.0, diff_scale))
                    dy = vy * dt_sub + float(rng.normal(0.0, diff_scale * 0.5))

                    # Gradient chemotaxis: cells drift toward high concentration (bottom)
                    if self.has_gradient:
                        dy += self._gradient_strength * 0.3 * dt_sub * temp_factor
                    r_req = r + 0.20

                # No-penetration velocity slip + gentle lubrication slowdown near solid surfaces
                d_now, nx, ny = self.solid_sdf_and_normal(x, y)
                if d_now < r_req + 1.8:
                    vn = dx * nx + dy * ny
                    if vn < 0.0:
                        dx -= vn * nx
                        dy -= vn * ny
                    # Gentle wall lubrication drag
                    lub = 0.86 + 0.14 * max(0.0, (d_now - r_req) / 1.8)
                    dx *= lub
                    dy *= lub

                nx_pos = x + dx
                ny_pos = y + dy

                # Hard geometric projection against all walls and rounded PDMS trap pillars
                nx_pos, ny_pos = self._project_outside_solids(nx_pos, ny_pos, r_req, n_iters=6)

                if dt_sub > 1e-6:
                    self._cell_vx[i] += ((nx_pos - x) / dt_sub - self._cell_vx[i]) * a_vel
                    self._cell_vy[i] += ((ny_pos - y) / dt_sub - self._cell_vy[i]) * a_vel

                # Smooth zero-jump trap capture: engage ONLY once a cell too large for
                # the constriction physically wedges into dual-pillar contact at the mouth.
                # Position is NOT snapped or teleported.
                if self._cell_alive[i]:
                    for t_idx, trap in enumerate(self._traps):
                        if trap_occupied[t_idx]:
                            continue
                        tw = float(trap["width"])
                        if 2.0 * r <= tw - 0.4:
                            continue
                        tx = float(trap["x"])
                        dx_t = nx_pos - tx
                        max_pw = max(trap["pw_top"], trap["pw_bot"])
                        if dx_t < -(max_pw + r + 2.5) or dx_t > 0.6:
                            continue
                        dy_top = ny_pos - min(ny_pos, float(trap["stem_end_top"]))
                        d_top_p = math.hypot(dx_t, dy_top) - float(trap["pw_top"])
                        dy_bot = ny_pos - max(ny_pos, float(trap["stem_start_bot"]))
                        d_bot_p = math.hypot(dx_t, dy_bot) - float(trap["pw_bot"])
                        if d_top_p <= r + 1.05 and d_bot_p <= r + 1.05:
                            self._cell_trapped[i] = True
                            self._cell_trap_idx[i] = t_idx
                            trap_occupied[t_idx] = True
                            break

                self._cell_x[i] = nx_pos
                self._cell_y[i] = ny_pos

            # Strong iterative anisotropic cell-cell steric repulsion (zero Venn-diagram stacking!)
            self._relax_cell_overlaps(n_iters=5, respect_trapped=True)

            # Final hard SDF projection after steric repulsion so ZERO cells ever penetrate walls/pillars
            for i in range(self.n_cells):
                r = float(self._cell_radius[i])
                r_req = (r * 1.12 + 0.30) if not self._cell_alive[i] else (r + 0.20)
                px_i, py_i = self._project_outside_solids(
                    float(self._cell_x[i]), float(self._cell_y[i]), r_req, n_iters=6
                )
                self._cell_x[i] = px_i
                self._cell_y[i] = py_i

                # Wrap around smoothly only once completely past right edge
                if not self._cell_trapped[i] and self._cell_x[i] > self.width + r + 14.0:
                    self._cell_x[i] = -r - 12.0
                    self._cells_exited += 1
                    self._cells_entered += 1
                    y_lo = min(self._channel_y0 + r + 2.0, 0.5 * (self._channel_y0 + self._channel_y1))
                    y_hi = max(self._channel_y1 - r - 2.0, 0.5 * (self._channel_y0 + self._channel_y1))
                    # Pick an incoming y clear of any recently wrapped cell near inlet
                    best_y = float(rng.uniform(y_lo, y_hi))
                    for _ in range(12):
                        cand_y = float(rng.uniform(y_lo, y_hi))
                        near_in = (self._cell_x < 20.0) & (np.arange(self.n_cells) != i)
                        if not np.any(near_in):
                            best_y = cand_y
                            break
                        d2_in = (self._cell_x[near_in] - self._cell_x[i]) ** 2 + (self._cell_y[near_in] - cand_y) ** 2
                        min_s = self._cell_radius[near_in] + r + 1.5
                        if not np.any(d2_in < min_s * min_s):
                            best_y = cand_y
                            break
                    self._cell_y[i] = best_y
                    # Reset viscoelastic state for newly entering cell off-screen
                    asp_new = self._free_shear_aspect(i)
                    self._cell_aspect[i] = asp_new
                    self._cell_trap_strain[i] = 0.0
                    self._cell_bulge[i] = 0.0
                    self._cell_rear_flat[i] = 0.0
                    self._cell_squeeze_y[i] = 0.0
                    self._cell_nuc_shift[i] = 0.0
                    self._cell_teardrop_state[i] = float(self._cell_teardrop[i]) * min(
                        1.0, max(0.0, (asp_new - 1.15) * 1.15)
                    )
                    self._cell_deform_angle[i] = float(self._cell_tilt[i])

            # Advance continuous Kelvin-Voigt viscoelastic deformation states
            self._update_viscoelastic_state(dt_sub)

        # Advect fluid-borne micro-debris particles along laminar Poiseuille streamlines
        if hasattr(self, "_debris_x") and self.flow_speed > 0.0 and dt > 0.0:
            y_lo = float(self._channel_y0) + 2.5
            y_hi = float(self._channel_y1) - 2.5
            for k in range(len(self._debris_x)):
                dx_k = float(self._debris_x[k])
                dy_k = float(self._debris_y[k])
                vx_d, vy_d = self._flow_velocity(dx_k, dy_k)
                nx_d = dx_k + vx_d * dt
                ny_d = dy_k + vy_d * dt
                if self.min_solid_distance(nx_d, ny_d) < 1.2:
                    nx_d, ny_d = self._project_outside_solids(nx_d, ny_d, 1.5, n_iters=3)
                if nx_d > self.width + 6.0:
                    nx_d = -4.0 + (nx_d - (self.width + 6.0))
                    ny_d = float(y_lo + ((k * 0.61803398875 + self.time * 0.07) % 1.0) * (y_hi - y_lo))
                self._debris_x[k] = nx_d
                self._debris_y[k] = float(np.clip(ny_d, y_lo, y_hi))

        # Update reagent field
        self._update_reagent(dt)

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step (no SLM effects)."""
        self.step(dt)

    # ── Rendering ──

    def _cell_elongation(self, i: int) -> float:
        """Return continuous viscoelastic aspect ratio >= 1.0 for cell i.

        Evolved smoothly every substep by _update_viscoelastic_state() so there
        is zero discontinuous shape jump on trap entry, flow change, or release.
        """
        return float(max(1.0, self._cell_aspect[i]))

    # ── Viewport & texture helpers ──

    def _current_fov(self):
        """Return (x0, y0, fov_world, out_h, out_w, scale) matching SimBase._crop_fov."""
        out_w, out_h = int(self.viewport_width), int(self.viewport_height)
        fov_world = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        half = fov_world / 2.0
        x0 = max(0.0, min(cx_world - half, float(self.width) - fov_world))
        y0 = max(0.0, min(cy_world - half, float(self.height) - fov_world))
        scale = out_w / fov_world
        return x0, y0, fov_world, out_h, out_w, scale

    def _get_cell_tile(self, scale: float) -> np.ndarray:
        """Return periodic cellular granule/chromatin noise tile resampled to `scale`."""
        key = round(scale, 3)
        tile = self._cell_tile_cache.get(key)
        if tile is None:
            n = max(16, int(round(self._tex_world * scale)))
            interp = cv2.INTER_AREA if scale < self._tex_base_ppw else cv2.INTER_LINEAR
            tile = cv2.resize(self._base_cell_tile, (n, n), interpolation=interp)
            self._cell_tile_cache[key] = tile
        return tile

    def _get_vignette(self, h: int, w: int, strength: float,
                      center: tuple[float, float]) -> np.ndarray:
        """Return cached off-center widefield illumination vignette map."""
        return vignette_map((h, w), strength, center=center, clip=(0.55, 1.05))

    def _sample_world_map(self, world_arr: np.ndarray, x0: float, y0: float,
                          fov_world: float, out_h: int, out_w: int) -> np.ndarray:
        """Crop and resample a world-space (H, W) float32 array to the active FOV."""
        wh, ww = world_arr.shape[:2]
        ix0 = max(0, int(np.floor(x0)))
        iy0 = max(0, int(np.floor(y0)))
        ix1 = min(ww, int(np.ceil(x0 + fov_world)))
        iy1 = min(wh, int(np.ceil(y0 + fov_world)))
        crop = world_arr[iy0:iy1, ix0:ix1]
        if crop.shape == (out_h, out_w):
            return crop
        interp = cv2.INTER_LINEAR if crop.shape[0] <= out_h else cv2.INTER_AREA
        return cv2.resize(crop, (out_w, out_h), interpolation=interp)

    def _build_pdms_mask(self, x0: float, y0: float, fov_world: float,
                         out_h: int, out_w: int, scale: float):
        """Build smooth float32 PDMS mask (1=PDMS/trap, 0=fluid) in viewport coords."""
        # Sample world x coordinates for each output column
        wx = x0 + (np.arange(out_w, dtype=np.float32) + 0.5) / scale
        wx_idx = np.clip(wx, 0.0, self.width - 1.001)
        i0 = wx_idx.astype(np.int32)
        fr = wx_idx - i0
        r_top = self._wall_rough_top[i0] * (1.0 - fr) + self._wall_rough_top[np.minimum(i0 + 1, self.width - 1)] * fr
        r_bot = self._wall_rough_bot[i0] * (1.0 - fr) + self._wall_rough_bot[np.minimum(i0 + 1, self.width - 1)] * fr

        # Wall y positions in viewport pixels
        wall_top_px = (self._channel_y0 + r_top - y0) * scale  # (out_w,)
        wall_bot_px = (self._channel_y1 + r_bot - y0) * scale  # (out_w,)

        py = np.arange(out_h, dtype=np.float32)[:, None]
        # Smooth sub-pixel anti-aliased edge (width ~1 px)
        top_pdms = np.clip(wall_top_px[None, :] - py + 0.5, 0.0, 1.0)
        bot_pdms = np.clip(py - wall_bot_px[None, :] + 0.5, 0.0, 1.0)
        pdms_mask = np.maximum(top_pdms, bot_pdms).astype(np.float32)

        # Render SU-8-molded rounded PDMS trap pillars directly into pdms_mask
        # using the exact analytic capsule SDF matching solid_sdf_and_normal()
        # (sub-pixel anti-aliased, zero integer-rounding mismatch with physics).
        if self._traps:
            # Use the exact same pixel-index -> world mapping (x0 + idx / scale) as
            # top_pdms/bot_pdms and OpenCV cell rasterization so physics SDF and
            # rendered PDMS pillars agree to 0.00 px.
            px_w = x0 + np.arange(out_w, dtype=np.float32) / scale
            py_w = y0 + np.arange(out_h, dtype=np.float32) / scale
            pad_w = 2.0 / max(scale, 1e-3)
            for trap in self._traps:
                tx_w = float(trap["x"])
                pw_t = float(trap["pw_top"])
                pw_b = float(trap["pw_bot"])
                max_pw = max(pw_t, pw_b)
                col_mask = np.abs(px_w - tx_w) <= (max_pw + pad_w)
                if not np.any(col_mask):
                    continue
                cols = np.where(col_mask)[0]
                dx_c = (px_w[cols] - tx_w).astype(np.float32)[None, :]  # (1, nc)

                # Top pillar capsule: spine (tx, -inf)..(tx, stem_end_top), radius pw_t
                dy_t = np.maximum(0.0, py_w - float(trap["stem_end_top"]))[:, None]
                d_t = np.hypot(dx_c, dy_t) - pw_t
                m_t = np.clip(0.5 - d_t * scale, 0.0, 1.0)

                # Bottom pillar capsule: spine (tx, stem_start_bot)..(tx, +inf), radius pw_b
                dy_b = np.minimum(0.0, py_w - float(trap["stem_start_bot"]))[:, None]
                d_b = np.hypot(dx_c, dy_b) - pw_b
                m_b = np.clip(0.5 - d_b * scale, 0.0, 1.0)

                pdms_mask[:, cols] = np.maximum(pdms_mask[:, cols], np.maximum(m_t, m_b))

        return pdms_mask, wall_top_px, wall_bot_px

    def _cell_polygon(self, i: int, px: float, py: float, r_px: float,
                      aspect: float, x0: float | None = None,
                      y0_band: float | None = None,
                      scale: float = 1.0) -> tuple[np.ndarray, float, float]:
        """Organic 36-vertex cell outline in viewport px, with continuous viscoelastic
        hydrodynamic deformation and elastic PDMS wall conformance."""
        strain = float(self._cell_trap_strain[i])
        bulge = float(self._cell_bulge[i])
        rear_flat = float(self._cell_rear_flat[i])
        squeeze_y = float(self._cell_squeeze_y[i])
        taper = float(self._cell_teardrop_state[i])
        ang = float(self._cell_deform_angle[i])

        # Smooth area-preserving axes (zero discrete branching on trapped state!)
        if aspect > 1.001:
            ax_long = r_px * (aspect ** (0.62 - 0.08 * strain))
            ax_short = max(1.6, r_px * (aspect ** (-0.22 - 0.20 * strain)))
        else:
            ax_long = ax_short = r_px

        ax_short = max(1.6, ax_short * (1.0 - 0.16 * squeeze_y))

        # Subtle organic membrane waviness (gently tautens as cortical strain builds)
        wobble_amp = 1.0 - 0.35 * strain
        wobble = (
            1.0
            + wobble_amp * self._cell_wobble_a2[i] * np.cos(2.0 * _POLY_ANG + self._cell_wobble_p2[i])
            + wobble_amp * self._cell_wobble_a3[i] * np.cos(3.0 * _POLY_ANG + self._cell_wobble_p3[i])
        )
        lx = ax_long * _POLY_COS * wobble
        ly = ax_short * _POLY_SIN * wobble

        # Continuous free-flow hydrodynamic teardrop taper
        if taper > 1e-4:
            ly = ly * (1.0 + taper * _POLY_COS)

        # Continuous hydrodynamic constriction deformation:
        #   - Upstream rear face (-x) gently flattens & broadens under fluid drag
        #   - Downstream leading front (+x) smoothly necks and herniates forward
        #     into the narrow open constriction gap
        if bulge > 1e-4 or rear_flat > 1e-4 or squeeze_y > 1e-4:
            front_w = np.maximum(0.0, _POLY_COS)
            rear_w = np.maximum(0.0, -_POLY_COS)
            if bulge > 1e-4:
                lx = lx + (bulge * r_px) * (front_w ** 1.75)
            if rear_flat > 1e-4:
                lx = lx + (rear_flat * r_px) * (rear_w ** 1.60)
                ly = ly * (1.0 + 0.16 * rear_flat * (rear_w ** 1.40))
            if squeeze_y > 1e-4:
                ly = ly * (1.0 - 0.52 * squeeze_y * (front_w ** 1.25))

        ct, st = math.cos(ang), math.sin(ang)
        pts = np.empty((_N_POLY, 2), dtype=np.float32)
        pts[:, 0] = px + lx * ct - ly * st
        pts[:, 1] = py + lx * st + ly * ct

        # Strict elastic membrane conformance against nearby PDMS walls & pillars so
        # zero rendered cell pixels ever overlap solid PDMS boundaries:
        #   1) Radial sphere-tracing from (cx_w, cy_w) prevents any vertex from ever
        #      crossing to the far side of a solid PDMS pillar stem.
        #   2) Adaptive midpoint wrapping along any edge grazing a convex pillar tip
        #      prevents chords from cutting across rounded pillar corners.
        if x0 is not None and y0_band is not None and scale > 0.0:
            cx_w = float(self._cell_x[i])
            cy_w = float(self._cell_y[i])
            bulge_px = bulge * r_px
            reach_w = (max(ax_long + bulge_px, ax_short) * 1.18) / scale + 2.5
            if self.min_solid_distance(cx_w, cy_w) < reach_w:
                inv_s = 1.0 / scale
                clearance = max(0.50, 0.35 + 0.65 * inv_s)
                world_pts: list[tuple[float, float]] = []
                for k in range(_N_POLY):
                    wx = x0 + float(pts[k, 0]) * inv_s
                    wy = y0_band + float(pts[k, 1]) * inv_s
                    dx = wx - cx_w
                    dy = wy - cy_w
                    dist = math.hypot(dx, dy)
                    if dist > 1e-5:
                        ux = dx / dist
                        uy = dy / dist
                        t = 0.0
                        for _st in range(8):
                            d_cur = self.min_solid_distance(cx_w + t * ux, cy_w + t * uy) - clearance
                            if d_cur <= 0.02:
                                break
                            t_next = t + d_cur
                            if t_next >= dist:
                                t = dist
                                break
                            t = t_next
                        wx = cx_w + t * ux
                        wy = cy_w + t * uy
                        if self.min_solid_distance(wx, wy) < clearance:
                            wx, wy = self._project_outside_solids(wx, wy, clearance, n_iters=6)
                    world_pts.append((wx, wy))

                # 3-pass adaptive chord wrapping around convex rounded pillar tips
                for _sub_pass in range(3):
                    n_wp = len(world_pts)
                    new_pts: list[tuple[float, float]] = []
                    inserted = False
                    for k in range(n_wp):
                        p0 = world_pts[k]
                        p1 = world_pts[(k + 1) % n_wp]
                        new_pts.append(p0)
                        mx = 0.5 * (p0[0] + p1[0])
                        my = 0.5 * (p0[1] + p1[1])
                        if self.min_solid_distance(mx, my) < clearance:
                            mx, my = self._project_outside_solids(mx, my, clearance, n_iters=6)
                            new_pts.append((mx, my))
                            inserted = True
                    world_pts = new_pts
                    if not inserted:
                        break

                pts = np.empty((len(world_pts), 2), dtype=np.float32)
                for k, (wx, wy) in enumerate(world_pts):
                    pts[k, 0] = (wx - x0) * scale
                    pts[k, 1] = (wy - y0_band) * scale
        return pts, ax_long, ax_short

    def _flow_streak_sigma(self, scale: float, exposure: float) -> float:
        """Horizontal motion-blur sigma (output px) for flowing cells."""
        if exposure <= 0.0 or self.flow_speed <= 0.0:
            return 0.0
        # Subtle directional softness even at default flow=3, exp=50ms (~0.35 world px),
        # growing into dramatic streaks at flow=10, exp=200ms (~9+ world px).
        raw = self.flow_speed * (exposure / 50.0) * 0.14 * scale
        if raw < 0.25:
            return 0.0
        return float(min(raw, 18.0 * scale))

    def _horizontal_blur(self, arr: np.ndarray, sigma_x: float) -> np.ndarray:
        """1D horizontal Gaussian blur along the flow axis."""
        if sigma_x < 0.25:
            return arr
        kx = int(np.ceil(sigma_x * 6.0)) | 1
        kx = max(3, min(kx, 101))
        return cv2.GaussianBlur(arr, (kx, 1), sigmaX=sigma_x, sigmaY=0.0)

    def _channel_y_slice(self, y0: float, out_h: int, scale: float,
                         pad_world: float = 20.0) -> tuple[int, int]:
        """Return tight vertical pixel slice [sy0, sy1) covering the channel + halo pad."""
        sy0 = max(0, int(np.floor((self._channel_y0 - pad_world - y0) * scale)))
        sy1 = min(out_h, int(np.ceil((self._channel_y1 + pad_world - y0) * scale)))
        return sy0, sy1

    def _defocus_sigma(self, dz_um: float) -> float:
        """Optical defocus Gaussian sigma (viewport px) for |z - focal_plane| in µm."""
        half_dof = self._dof * 0.5
        excess = abs(float(dz_um)) - half_dof
        if excess <= 0.0:
            return 0.0
        blur_scale = self._defocus_blur_table.get(self.current_objectiv, 1.1)
        sigma = min(excess * blur_scale, 30.0)
        return float(sigma) if sigma >= 0.3 else 0.0

    def _cell_dz_um(self, i: int) -> float:
        """Signed defocus distance (µm) from focal plane to cell i's Z plane."""
        cell_z_um = float(self.tissue_z) + float(self._cell_z_offset[i]) * self._cell_z_span_um
        return float(self.focal_plane) - cell_z_um

    @staticmethod
    def _defocus_bin_key(sigma: float) -> int:
        """Bucket similar defocus sigmas (~1.6x step) for fast depth-aware rendering."""
        if sigma < 0.3:
            return -1
        return int(np.floor(np.log2(sigma) * 1.5))

    def _build_bf_static(self, x0: float, y0: float, fov_world: float,
                         out_h: int, out_w: int, scale: float):
        """Build & cache static PDMS substrate, refractive walls, traps, and specks."""
        key = (round(x0, 2), round(y0, 2), round(fov_world, 2), out_h, out_w)
        if self._bf_static_cache is not None and self._bf_static_cache[0] == key:
            return self._bf_static_cache[1]

        pdms_mask, wall_top_px, wall_bot_px = self._build_pdms_mask(
            x0, y0, fov_world, out_h, out_w, scale
        )

        # Clean bright-neutral phase-contrast PDMS & aqueous lumen luminance
        # (PDMS n=1.41 slightly dimmer than aqueous buffer n=1.33, ample bright halo headroom)
        bg_pdms = 150.0
        bg_channel = 166.0

        # Exact signed distance (in viewport px) to PDMS-fluid boundary (walls + trap pillars!)
        # Positive inside fluid lumen, negative inside solid PDMS.
        fluid_u8 = (pdms_mask < 0.5).astype(np.uint8)
        solid_u8 = (1 - fluid_u8).astype(np.uint8)
        dist_fluid = cv2.distanceTransform(fluid_u8, cv2.DIST_L2, 5)
        dist_solid = cv2.distanceTransform(solid_u8, cv2.DIST_L2, 5)
        # Sub-pixel smooth signed distance in world units (dividing by scale)
        sdf_w = (dist_fluid - dist_solid + (0.5 - pdms_mask)) / max(scale, 1e-3)

        m_soft = fast_blur(pdms_mask, 0.80 * scale)
        base = bg_channel * (1.0 - m_soft) + bg_pdms * m_soft

        # Authentic micromachined beveled PDMS sidewall optics (crisp double-refraction rim):
        wall_dark_core = np.exp(-0.5 * (sdf_w / 0.84) ** 2)
        inner_bright_halo = np.exp(-0.5 * ((sdf_w - 1.85) / 1.00) ** 2) * (1.0 - m_soft)
        inner_dark_bevel = np.exp(-0.5 * ((sdf_w - 3.60) / 1.15) ** 2) * (1.0 - m_soft)
        outer_bright_bevel = np.exp(-0.5 * ((sdf_w + 1.55) / 0.85) ** 2) * m_soft
        outer_dark_shoulder = np.exp(-0.5 * ((sdf_w + 3.10) / 1.10) ** 2) * m_soft

        base = (
            base
            - 96.0 * wall_dark_core
            + 48.0 * inner_bright_halo
            - 10.0 * inner_dark_bevel
            + 30.0 * outer_bright_bevel
            - 15.0 * outer_dark_shoulder
        )

        # Subtle secondary out-of-focus PDMS molding shelf line (~14 world px outside wall)
        py = np.arange(out_h, dtype=np.float32)[:, None]
        d_top_outer = (wall_top_px[None, :] - py) / max(scale, 1e-3)
        d_bot_outer = (py - wall_bot_px[None, :]) / max(scale, 1e-3)
        shelf_top = np.exp(-0.5 * ((d_top_outer - 14.5) / 3.2) ** 2)
        shelf_bot = np.exp(-0.5 * ((d_bot_outer - 14.5) / 3.2) ** 2)
        base += (shelf_top + shelf_bot) * 3.8 - (
            np.exp(-0.5 * ((d_top_outer - 10.5) / 2.2) ** 2)
            + np.exp(-0.5 * ((d_bot_outer - 10.5) / 2.2) ** 2)
        ) * 3.2

        # Apply subtle smooth PDMS elastomer texture (outside channel) + cleaner aqueous interior
        pdms_tex = self._sample_world_map(
            self._pdms_tex_world, x0, y0, fov_world, out_h, out_w
        )
        base += pdms_tex * (0.18 + 1.15 * pdms_mask)

        # Out-of-focus embedded dust specks in PDMS (crisp small + soft blurred) and sparse channel flecks
        speck_sharp = np.zeros((out_h, out_w), dtype=np.float32)
        speck_blur = np.zeros((out_h, out_w), dtype=np.float32)
        for sx, sy, sr, sd, sb in self._pdms_specks:
            px, py_s = (sx - x0) * scale, (sy - y0) * scale
            rp = sr * scale
            if -rp - 6 < px < out_w + rp + 6 and -rp - 6 < py_s < out_h + rp + 6:
                dst = speck_blur if sb > 1.5 else speck_sharp
                cv2.circle(
                    dst,
                    (int(round(px * 4)), int(round(py_s * 4))),
                    max(1, int(round(rp * 4))),
                    float(sd), -1, cv2.LINE_AA, shift=2,
                )
        for fx, fy, fr, fd in self._ch_specks:
            px, py_s = (fx - x0) * scale, (fy - y0) * scale
            rp = fr * scale
            if -rp - 4 < px < out_w + rp + 4 and -rp - 4 < py_s < out_h + rp + 4:
                cv2.circle(
                    speck_sharp,
                    (int(round(px * 4)), int(round(py_s * 4))),
                    max(1, int(round(rp * 4))),
                    float(fd), -1, cv2.LINE_AA, shift=2,
                )
        if np.any(speck_sharp > 0.0):
            sp_s = fast_blur(speck_sharp, 0.75 * scale)
            sp_h = np.clip(fast_blur(sp_s, 1.8 * scale) - sp_s, 0.0, None)
            base = base - sp_s + 0.95 * sp_h
        if np.any(speck_blur > 0.0):
            sp_b = fast_blur(speck_blur, 2.4 * scale)
            sp_bh = np.clip(fast_blur(sp_b, 3.8 * scale) - sp_b, 0.0, None)
            base = base - 0.65 * sp_b + 0.45 * sp_bh

        # Suppress cell painting over solid PDMS walls
        ch_allow = (1.0 - 0.88 * pdms_mask).astype(np.float32)
        result = (base.astype(np.float32), pdms_mask, ch_allow)
        self._bf_static_cache = (key, result)
        return result

    def _render_bf_view(self, x0: float, y0: float, fov_world: float,
                        out_h: int, out_w: int, scale: float) -> np.ndarray:
        """Render realistic phase-contrast PDMS channel + suspended flowing cells."""
        static_base, _pdms_mask, ch_allow = self._build_bf_static(
            x0, y0, fov_world, out_h, out_w, scale
        )
        dz_ch = float(self.focal_plane) - float(self.tissue_z)
        sigma_ch = self._defocus_sigma(dz_ch)
        img = fast_blur(static_base, sigma_ch) if sigma_ch >= 0.3 else static_base.copy()

        # Restrict per-frame cell rasterization & Gaussian blurs to the channel band
        # (expanded when defocused so wide out-of-focus halos don't clip at band edges)
        max_cell_sigma = self._defocus_sigma(abs(dz_ch) + self._cell_z_span_um)
        pad_world = 18.0 + min(48.0, 2.5 * max_cell_sigma / max(scale, 1e-3))
        sy0, sy1 = self._channel_y_slice(y0, out_h, scale, pad_world=pad_world)
        band_h = sy1 - sy0
        if band_h > 0:
            mov_bins: dict[int, list] = {}
            stat_bins: dict[int, list] = {}
            margin_px = (24.0 + min(48.0, 2.5 * max_cell_sigma / max(scale, 1e-3))) * scale
            for i in range(self.n_cells):
                px = (self._cell_x[i] - x0) * scale
                py = (self._cell_y[i] - y0) * scale - sy0
                if -margin_px <= px <= out_w + margin_px and -margin_px <= py <= band_h + margin_px:
                    dz_cell = self._cell_dz_um(i)
                    z_rel = abs(dz_cell) / self._cell_z_span_um
                    sig_i = self._defocus_sigma(dz_cell)
                    bkey = self._defocus_bin_key(sig_i)
                    entry = (i, px, py, z_rel, sig_i)
                    speed_i = math.hypot(float(self._cell_vx[i]), float(self._cell_vy[i]))
                    is_slow = self._cell_trapped[i] or speed_i < 0.35 * max(float(self.flow_speed), 0.1)
                    target = stat_bins if is_slow else mov_bins
                    target.setdefault(bkey, []).append(entry)

            tile = self._get_cell_tile(scale)
            tile_n = tile.shape[0]

            def render_cell_group(group) -> np.ndarray | None:
                if not group:
                    return None
                dome_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                mask_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                rim_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                refract_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                nuc_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                nl_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                dead_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                dead_rim_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                tex_field = np.zeros((band_h, out_w), dtype=np.float32)
                gran_weight = np.zeros((band_h, out_w), dtype=np.float32)

                rim_thick = max(1, int(round(1.15 * scale)))
                dome_levels = ((1.0, 90), (0.80, 165), (0.58, 224), (0.36, 255))
                any_refract = False
                any_nl = False
                any_dead = False

                for i, px, py, z_rel, _sig_i in group:
                    r_px = max(2.2, float(self._cell_radius[i]) * scale)
                    aspect = self._cell_elongation(i)
                    alive = bool(self._cell_alive[i])

                    if not alive:
                        any_dead = True
                        # Dead cell: swollen, pale ghost-like phase contrast
                        y0_b = y0 + sy0 / scale
                        pts_d, _, _ = self._cell_polygon(i, px, py, r_px * 1.15, aspect, x0, y0_b, scale)
                        pts_ds = np.rint(pts_d * 4.0).astype(np.int32)
                        cv2.fillPoly(dead_u8, [pts_ds], 180, lineType=cv2.LINE_AA, shift=2)
                        cv2.polylines(dead_rim_u8, [pts_ds], True, 200,
                                      max(1, int(round(0.9 * scale))), lineType=cv2.LINE_AA, shift=2)
                        continue

                    y0_b = y0 + sy0 / scale
                    pts, ax_l, ax_s = self._cell_polygon(i, px, py, r_px, aspect, x0, y0_b, scale)
                    anchor = pts.mean(axis=0).astype(np.float32)
                    pts_s = np.rint(pts * 4.0).astype(np.int32)

                    # Focus variation relative to active focal plane
                    z_rel_c = min(z_rel, 1.5)
                    rim_val = int(round(255 * (1.0 - 0.22 * z_rel_c)))
                    cv2.fillPoly(mask_u8, [pts_s], 255, lineType=cv2.LINE_AA, shift=2)
                    cv2.polylines(rim_u8, [pts_s], True, rim_val, rim_thick, lineType=cv2.LINE_AA, shift=2)

                    # 3D optical thickness dome (nested polygons scaled toward deformed centroid)
                    for sc, lv in dome_levels:
                        sp = pts_s if sc == 1.0 else np.rint((anchor + sc * (pts - anchor)) * 4.0).astype(np.int32)
                        cv2.fillPoly(dome_u8, [sp], lv, lineType=cv2.LINE_AA, shift=2)

                    # Suspended cells slightly away from focal plane act as phase microlenses
                    # with a bright refractile center
                    if z_rel_c > 0.35:
                        any_refract = True
                        refr_amp = int(round(min(255.0, 255.0 * (z_rel_c - 0.30) / 0.70)))
                        inner_pts = np.rint((anchor + 0.56 * (pts - anchor)) * 4.0).astype(np.int32)
                        cv2.fillPoly(refract_u8, [inner_pts], refr_amp, lineType=cv2.LINE_AA, shift=2)

                    # Internal nucleus + dark nucleolus (shifts slightly downstream &
                    # elongates smoothly with viscoelastic trap strain)
                    focus_vis = max(0.10, 1.0 - 0.68 * min(z_rel, 1.32))
                    strain_i = float(self._cell_trap_strain[i])
                    ang_i = float(self._cell_deform_angle[i])
                    shift_px = float(self._cell_nuc_shift[i]) * r_px
                    nox = px + float(self._nuc_offset_x[i]) * ax_l * 0.6 + shift_px * math.cos(ang_i)
                    noy = py + float(self._nuc_offset_y[i]) * ax_s * 0.6 + shift_px * math.sin(ang_i)
                    nr_lf = max(1.0, ax_l * 0.46 * (1.0 + 0.24 * strain_i))
                    nr_sf = max(1.0, ax_s * 0.46 * (1.0 - 0.16 * strain_i))
                    cv2.ellipse(
                        nuc_u8,
                        (int(round(nox * 4.0)), int(round(noy * 4.0))),
                        (max(2, int(round(nr_lf * 4.0))), max(2, int(round(nr_sf * 4.0)))),
                        float(np.degrees(ang_i)),
                        0, 360, int(round(255 * focus_vis)), -1, cv2.LINE_AA, shift=2,
                    )
                    for ang_nl, dist_nl, rfrac_nl in self._cell_nucleoli[i]:
                        nl_r = rfrac_nl * min(ax_l, ax_s) * 0.55
                        if nl_r >= 0.7:
                            any_nl = True
                            nlx = nox + np.cos(ang_nl) * dist_nl * nr_lf
                            nly = noy + np.sin(ang_nl) * dist_nl * nr_sf
                            cv2.circle(
                                nl_u8,
                                (int(round(nlx * 4)), int(round(nly * 4))),
                                max(1, int(round(nl_r * 4))),
                                int(round(255 * focus_vis)), -1, cv2.LINE_AA, shift=2,
                            )

                    # Rigid per-cell cytoplasmic granule texture
                    bx0 = max(0, int(np.floor(pts[:, 0].min())) - 1)
                    by0 = max(0, int(np.floor(pts[:, 1].min())) - 1)
                    bx1 = min(out_w, int(np.ceil(pts[:, 0].max())) + 2)
                    by1 = min(band_h, int(np.ceil(pts[:, 1].max())) + 2)
                    if bx1 > bx0 and by1 > by0:
                        ox = int(self._cell_tex_off[i, 0] * tile_n)
                        oy = int(self._cell_tex_off[i, 1] * tile_n)
                        ix = (np.arange(bx0, bx1) - int(round(px)) + ox) % tile_n
                        iy = (np.arange(by0, by1) - int(round(py)) + oy) % tile_n
                        tex_field[by0:by1, bx0:bx1] = tile[iy[:, None], ix[None, :]]
                        gran_weight[by0:by1, bx0:bx1] = focus_vis

                inv255 = np.float32(1.0 / 255.0)
                mask_f = fast_blur(mask_u8.astype(np.float32) * inv255, 0.34 * scale)
                dome_f = fast_blur(dome_u8.astype(np.float32) * inv255, 0.72 * scale) * mask_f
                rim_f = fast_blur(rim_u8.astype(np.float32) * inv255, 0.32 * scale)
                nuc_f = fast_blur(nuc_u8.astype(np.float32) * inv255, 0.50 * scale) * mask_f

                nuc_rim = np.clip(fast_blur(nuc_f, 0.72 * scale) - nuc_f, 0.0, None)
                # Refined translucent cytoplasmic organelle granularity (crisp, never muddy)
                cyto_gran = tex_field * dome_f * gran_weight * 13.5
                gran_hp = (tex_field - fast_blur(tex_field, 1.3 * scale)) * dome_f * gran_weight * 8.5
                # Subtle bright inner refractive Becke rim right inside plasma membrane
                inner_becke = np.clip(fast_blur(rim_f, 0.75 * scale) - rim_f, 0.0, None) * mask_f

                delta = (
                    -16.5 * dome_f
                    - 58.0 * rim_f
                    + 26.0 * inner_becke
                    + 11.0 * nuc_f
                    - 26.0 * nuc_rim
                    + cyto_gran
                    + gran_hp
                )
                if any_refract:
                    refract_f = fast_blur(refract_u8.astype(np.float32) * inv255, 0.80 * scale) * mask_f
                    delta += 54.0 * refract_f
                if any_nl:
                    nl_f = fast_blur(nl_u8.astype(np.float32) * inv255, 0.32 * scale) * mask_f
                    delta -= 18.0 * nl_f

                # Crisp, localized outer Zernike phase halo around plasma membrane
                extra = 0.60 * mask_f + 0.50 * dome_f
                if any_dead:
                    dead_f = fast_blur(dead_u8.astype(np.float32) * inv255, 0.75 * scale)
                    dead_rim_f = fast_blur(dead_rim_u8.astype(np.float32) * inv255, 0.55 * scale)
                    delta += -9.0 * dead_f - 18.0 * dead_rim_f + tex_field * dead_f * 5.0
                    extra += 0.22 * dead_f

                halo = np.clip(fast_blur(extra, 1.35 * scale) - extra, 0.0, None)
                delta += 290.0 * halo
                return delta

            streak_sigma = self._flow_streak_sigma(scale, getattr(self, "_current_exposure", 50.0))
            ch_band = ch_allow[sy0:sy1, :]

            # Subtle fluid-borne micro-debris streaking in Poiseuille laminar flow
            if hasattr(self, "_debris_x"):
                deb_layer = np.zeros((band_h, out_w), dtype=np.float32)
                exp_fac = max(0.0, float(getattr(self, "_current_exposure", 50.0)) / 50.0)
                any_deb = False
                for k in range(len(self._debris_x)):
                    dx_w = float(self._debris_x[k])
                    dy_w = float(self._debris_y[k])
                    px_d = (dx_w - x0) * scale
                    py_d = (dy_w - y0) * scale - sy0
                    if -14.0 <= px_d <= out_w + 14.0 and -6.0 <= py_d <= band_h + 6.0:
                        vx_d, vy_d = self._flow_velocity(dx_w, dy_w)
                        # Velocity-proportional Poiseuille motion streak length
                        sl_x = vx_d * exp_fac * 0.52 * scale
                        sl_y = vy_d * exp_fac * 0.52 * scale
                        amp_d = float(self._debris_amp[k]) / (1.0 + 0.16 * math.hypot(sl_x, sl_y))
                        p0 = (int(round((px_d - 0.5 * sl_x) * 4)), int(round((py_d - 0.5 * sl_y) * 4)))
                        p1 = (int(round((px_d + 0.5 * sl_x) * 4)), int(round((py_d + 0.5 * sl_y) * 4)))
                        rad_d = max(1, int(round(float(self._debris_r[k]) * scale)))
                        cv2.line(deb_layer, p0, p1, amp_d, rad_d, cv2.LINE_AA, shift=2)
                        any_deb = True
                if any_deb:
                    deb_soft = fast_blur(deb_layer, 0.55 * scale)
                    deb_halo = np.clip(fast_blur(deb_soft, 1.45 * scale) - deb_soft, 0.0, None)
                    deb_delta = (-deb_soft + 0.85 * deb_halo) * ch_band
                    if sigma_ch >= 0.3:
                        deb_delta = fast_blur(deb_delta, sigma_ch)
                    img[sy0:sy1, :] += deb_delta

            for bkey, items in mov_bins.items():
                delta_mov = render_cell_group(items)
                if delta_mov is None:
                    continue
                if streak_sigma >= 0.25:
                    delta_mov = self._horizontal_blur(delta_mov, streak_sigma)
                delta_mov *= ch_band
                if bkey >= 0:
                    bin_sigma = float(np.mean([it[4] for it in items]))
                    delta_mov = fast_blur(delta_mov, bin_sigma)
                img[sy0:sy1, :] += delta_mov

            for bkey, items in stat_bins.items():
                delta_stat = render_cell_group(items)
                if delta_stat is None:
                    continue
                delta_stat *= ch_band
                if bkey >= 0:
                    bin_sigma = float(np.mean([it[4] for it in items]))
                    delta_stat = fast_blur(delta_stat, bin_sigma)
                img[sy0:sy1, :] += delta_stat

        # Gentle off-center widefield Köhler illumination vignetting
        vig = self._get_vignette(out_h, out_w, strength=0.11, center=(-0.08, -0.05))
        img *= vig

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_bf(self) -> np.ndarray:
        """Render brightfield/phase-contrast at full internal resolution."""
        return self._render_bf_view(
            0.0, 0.0, float(self.width), self._ih, self._iw, float(self.internal_scale)
        )

    def _build_nuc_static(self, x0: float, y0: float, fov_world: float,
                          out_h: int, out_w: int, scale: float):
        """Build & cache static DAPI autofluorescence floor (PDMS + aqueous channel + traps)."""
        key = (round(x0, 2), round(y0, 2), round(fov_world, 2), out_h, out_w)
        if self._nuc_static_cache is not None and self._nuc_static_cache[0] == key:
            return self._nuc_static_cache[1]

        pdms_mask, _, _ = self._build_pdms_mask(x0, y0, fov_world, out_h, out_w, scale)
        ch_soft = fast_blur(1.0 - pdms_mask, 1.0 * scale)
        m_narrow = fast_blur(pdms_mask, 1.1 * scale)
        wall_edge = 4.0 * m_narrow * (1.0 - m_narrow)

        pdms_tex = self._sample_world_map(
            self._pdms_tex_world, x0, y0, fov_world, out_h, out_w
        )
        # Subtle PDMS UV autofluorescence (~4.5 ADU) and aqueous media floor (~8.5 ADU)
        base = 4.2 + 4.4 * ch_soft + 0.30 * pdms_tex * pdms_mask
        # Subtle PDMS wall absorption band at the interface
        base *= (1.0 - 0.35 * wall_edge)
        base = np.clip(base, 0.0, 255.0).astype(np.float32)

        ch_allow = (1.0 - 0.90 * pdms_mask).astype(np.float32)
        result = (base, ch_allow)
        self._nuc_static_cache = (key, result)
        return result

    def _render_nuc_view(self, x0: float, y0: float, fov_world: float,
                         out_h: int, out_w: int, scale: float) -> np.ndarray:
        """Render realistic DAPI nuclear epifluorescence with 3D dome, chromatin, and PSF."""
        static_base, ch_allow = self._build_nuc_static(
            x0, y0, fov_world, out_h, out_w, scale
        )
        dz_ch = float(self.focal_plane) - float(self.tissue_z)
        sigma_ch = self._defocus_sigma(dz_ch)
        img = fast_blur(static_base, sigma_ch) if sigma_ch >= 0.3 else static_base.copy()

        max_cell_sigma = self._defocus_sigma(abs(dz_ch) + self._cell_z_span_um)
        pad_world = 22.0 + min(48.0, 2.5 * max_cell_sigma / max(scale, 1e-3))
        sy0, sy1 = self._channel_y_slice(y0, out_h, scale, pad_world=pad_world)
        band_h = sy1 - sy0
        if band_h > 0:
            tile = self._get_cell_tile(scale)
            tile_n = tile.shape[0]
            margin_px = (20.0 + min(48.0, 2.5 * max_cell_sigma / max(scale, 1e-3))) * scale

            nuc_bins: dict[int, list] = {}
            for i in range(self.n_cells):
                px = (self._cell_x[i] - x0) * scale
                py = (self._cell_y[i] - y0) * scale - sy0
                if not (-margin_px <= px <= out_w + margin_px and -margin_px <= py <= band_h + margin_px):
                    continue
                dz_cell = self._cell_dz_um(i)
                z_rel = abs(dz_cell) / self._cell_z_span_um
                sig_i = self._defocus_sigma(dz_cell)
                bkey = self._defocus_bin_key(sig_i)
                nuc_bins.setdefault(bkey, []).append((i, px, py, z_rel, sig_i))

            streak_sigma = self._flow_streak_sigma(scale, getattr(self, "_current_exposure", 50.0))
            ch_band = ch_allow[sy0:sy1, :]

            for bkey, items in nuc_bins.items():
                sharp_f = np.zeros((band_h, out_w), dtype=np.float32)
                soft_f = np.zeros((band_h, out_w), dtype=np.float32)
                nl_f = np.zeros((band_h, out_w), dtype=np.float32)
                foci_f = np.zeros((band_h, out_w), dtype=np.float32)
                tex_f = np.zeros((band_h, out_w), dtype=np.float32)
                any_sharp = False
                any_soft = False
                any_nl = False
                any_foci = False

                for i, px, py, z_rel, _sig_i in items:
                    r_px = max(2.0, float(self._cell_radius[i]) * scale)
                    aspect = self._cell_elongation(i)
                    strain_i = float(self._cell_trap_strain[i])
                    ang_i = float(self._cell_deform_angle[i])
                    tilt_deg = float(np.degrees(ang_i))
                    z_rel_c = min(z_rel, 1.5)
                    dst = sharp_f if z_rel_c < 0.52 else soft_f
                    if z_rel_c < 0.52:
                        any_sharp = True
                    else:
                        any_soft = True

                    if not self._cell_alive[i]:
                        pr = max(1.5, r_px * 0.40)
                        cv2.circle(
                            dst,
                            (int(round(px * 4)), int(round(py * 4))),
                            max(1, int(round(pr * 4))),
                            232.0, -1, cv2.LINE_AA, shift=2,
                        )
                        continue

                    nuc_aspect = 1.0 + 0.55 * (aspect - 1.0) + 0.35 * strain_i
                    nr = max(2.0, r_px * 0.54)
                    ax_l = max(2.0, nr * (nuc_aspect ** 0.58))
                    ax_s = max(1.6, nr * (nuc_aspect ** -0.26))

                    shift_px = float(self._cell_nuc_shift[i]) * r_px
                    cx = px + float(self._nuc_offset_x[i]) * ax_l * 0.35 + shift_px * math.cos(ang_i)
                    cy = py + float(self._nuc_offset_y[i]) * ax_s * 0.35 + shift_px * math.sin(ang_i)

                    peak = float(np.clip(self._cell_intensity[i] * self._cell_dapi_gain[i], 95.0, 235.0))
                    if z_rel_c >= 0.52:
                        peak *= (1.0 - 0.16 * (z_rel_c - 0.50))

                    # Smooth 3D lens-shaped optical dome (nested subpixel ellipses)
                    for frac, mult in ((1.0, 0.48), (0.74, 0.78), (0.45, 1.00)):
                        cv2.ellipse(
                            dst,
                            (int(round(cx * 4.0)), int(round(cy * 4.0))),
                            (max(2, int(round(ax_l * frac * 4.0))), max(2, int(round(ax_s * frac * 4.0)))),
                            tilt_deg, 0, 360, float(peak * mult), -1, cv2.LINE_AA, shift=2,
                        )

                    for ang_nl, dist_nl, rfrac_nl in self._cell_nucleoli[i]:
                        nl_r = rfrac_nl * min(ax_l, ax_s) * 0.65
                        if nl_r >= 0.7:
                            any_nl = True
                            nx = cx + np.cos(ang_nl) * dist_nl * ax_l * 0.7
                            ny = cy + np.sin(ang_nl) * dist_nl * ax_s * 0.7
                            cv2.circle(
                                nl_f,
                                (int(round(nx * 4)), int(round(ny * 4))),
                                max(1, int(round(nl_r * 4))),
                                0.38, -1, cv2.LINE_AA, shift=2,
                            )

                    for ang_fc, dist_fc, rfrac_fc, amp_fc in self._cell_foci[i]:
                        fc_r = rfrac_fc * min(ax_l, ax_s)
                        if fc_r >= 0.7:
                            any_foci = True
                            fx = cx + np.cos(ang_fc) * dist_fc * ax_l * 0.75
                            fy = cy + np.sin(ang_fc) * dist_fc * ax_s * 0.75
                            cv2.circle(
                                foci_f,
                                (int(round(fx * 4)), int(round(fy * 4))),
                                max(1, int(round(fc_r * 4))),
                                float(amp_fc * 1.25), -1, cv2.LINE_AA, shift=2,
                            )

                    bx0 = max(0, int(np.floor(cx - ax_l)) - 2)
                    by0 = max(0, int(np.floor(cy - ax_s)) - 2)
                    bx1 = min(out_w, int(np.ceil(cx + ax_l)) + 3)
                    by1 = min(band_h, int(np.ceil(cy + ax_s)) + 3)
                    if bx1 > bx0 and by1 > by0:
                        ox = int(self._cell_tex_off[i, 0] * tile_n)
                        oy = int(self._cell_tex_off[i, 1] * tile_n)
                        ix = (np.arange(bx0, bx1) - int(round(cx)) + ox) % tile_n
                        iy = (np.arange(by0, by1) - int(round(cy)) + oy) % tile_n
                        tex_f[by0:by1, bx0:bx1] = tile[iy[:, None], ix[None, :]]

                sig = np.zeros((band_h, out_w), dtype=np.float32)
                if any_sharp:
                    sig += fast_blur(sharp_f, 0.80 * scale)
                if any_soft:
                    sig += fast_blur(soft_f, 1.50 * scale)

                if any_sharp or any_soft:
                    mod = 1.0 + 0.19 * tex_f
                    if any_nl:
                        mod -= fast_blur(nl_f, 0.50 * scale)
                    if any_foci:
                        mod += fast_blur(foci_f, 0.60 * scale)
                    sig *= np.clip(mod, 0.45, 1.50)

                    if streak_sigma >= 0.4:
                        sig = self._horizontal_blur(sig, streak_sigma * 0.85)

                    # Widefield epifluorescence out-of-focus nuclear haze
                    sig += 0.09 * fast_blur(sig, 5.0 * scale)
                    sig *= ch_band
                    if bkey >= 0:
                        bin_sigma = float(np.mean([it[4] for it in items]))
                        sig = fast_blur(sig, bin_sigma)
                    img[sy0:sy1, :] += sig

        # Off-center widefield epifluorescence vignetting
        vig = self._get_vignette(out_h, out_w, strength=0.16, center=(-0.10, -0.05))
        img *= vig

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_nuc(self) -> np.ndarray:
        """Render nuclear staining (DAPI) at full internal resolution."""
        return self._render_nuc_view(
            0.0, 0.0, float(self.width), self._ih, self._iw, float(self.internal_scale)
        )

    def _paint_pdms_silhouettes(self, img: np.ndarray, fluor_mode: bool = True):
        """Legacy helper retained for API compatibility (traps are now baked into pdms_mask)."""
        return img

    def _build_grad_static(self, x0: float, y0: float, fov_world: float,
                           out_h: int, out_w: int, scale: float):
        """Build & cache static fluorescein PDMS base, laminar gradient, and wall optics."""
        key = (
            round(x0, 2), round(y0, 2), round(fov_world, 2),
            out_h, out_w, bool(self.has_gradient),
            round(float(self._gradient_strength), 4),
        )
        if self._grad_static_cache is not None and self._grad_static_cache[0] == key:
            return self._grad_static_cache[1]

        pdms_mask, wall_top_px, wall_bot_px = self._build_pdms_mask(
            x0, y0, fov_world, out_h, out_w, scale
        )
        ch_mask = 1.0 - pdms_mask
        # Soft vertical sidewall roll-off (out-of-focus channel depth)
        ch_soft = fast_blur(ch_mask, 1.15 * scale)
        # Thin dark refraction/meniscus line right at the PDMS-water wall interface
        m_narrow = fast_blur(pdms_mask, 1.0 * scale)
        wall_line = 4.0 * m_narrow * (1.0 - m_narrow)

        # Smooth, low PDMS autofluorescence floor (~3.8 ADU)
        pdms_tex = self._sample_world_map(
            self._pdms_tex_world, x0, y0, fov_world, out_h, out_w
        )
        pdms_floor = np.clip(3.8 + 0.28 * pdms_tex, 1.0, 9.0) * pdms_mask

        # Patchy wall-scatter factor along x (models slight PDMS wall roughness / TIRF scatter)
        wx = x0 + (np.arange(out_w, dtype=np.float32) + 0.5) / scale
        wx_idx = np.clip(wx, 0.0, self.width - 1.001)
        i0 = wx_idx.astype(np.int32)
        fr = wx_idx - i0
        sc_x = (
            self._wall_scatter_mod[i0] * (1.0 - fr)
            + self._wall_scatter_mod[np.minimum(i0 + 1, self.width - 1)] * fr
        )

        # Distance into PDMS outside top & bottom walls (for optical scatter decay)
        py = np.arange(out_h, dtype=np.float32)[:, None]
        d_out_top = np.maximum(0.0, (wall_top_px[None, :] - py) / max(scale, 1e-3))
        d_out_bot = np.maximum(0.0, (py - wall_bot_px[None, :]) / max(scale, 1e-3))
        d_out = np.minimum(d_out_top, d_out_bot)
        # Exponential optical scatter decay in PDMS (~7 world px characteristic length)
        scatter_decay = np.exp(-d_out / 7.5) * pdms_mask * sc_x[None, :]

        # Precompute steady laminar gradient or empty-channel dye field (when not perfusing)
        wy = y0 + (np.arange(out_h, dtype=np.float32) + 0.5) / scale
        u_y = np.clip((wy - self._channel_y0) / max(1.0, float(self.channel_width)), 0.0, 1.0)
        x_frac = np.clip(wx / max(1.0, float(self.width)), 0.0, 1.0)

        if self.has_gradient:
            # Authentic Y-junction laminar co-flow diffusion profile:
            # top (u=0) = low dye, bottom (u=1) = high dye; diffusion zone subtly
            # broadens along the flow axis x from inlet (left) to outlet (right).
            w_diff = 0.24 + 0.16 * x_frac[None, :]
            sig_prof = 0.5 * (1.0 + np.tanh((u_y[:, None] - 0.48) / w_diff))
            # Blend 60% diffusive sigmoid + 40% linear so top->bottom stays
            # smoothly monotonic across the full channel width
            conc = 0.60 * sig_prof + 0.40 * u_y[:, None]
            # Very subtle laminar streamlines (parallel to flow)
            sl_rng = np.random.default_rng(self._seed + 555)
            sl_raw = sl_rng.standard_normal((self.channel_width, 1)).astype(np.float32)
            sl_raw = cv2.GaussianBlur(sl_raw, (1, 9), 2.0).flatten()
            sl_y = np.interp(u_y * (self.channel_width - 1), np.arange(self.channel_width), sl_raw)
            streamlines = 1.0 + 0.025 * sl_y[:, None] * (0.8 + 0.2 * np.cos(x_frac[None, :] * np.pi))
            base_int = 212.0 * float(self._gradient_strength)
            dye_ch = (base_int * conc * streamlines + 9.0) * ch_soft
        else:
            # Empty channel: subtle media autofluorescence (~20 ADU) vs dark PDMS
            dye_ch = (19.5 + 1.5 * np.sin(x_frac[None, :] * 2.0 * np.pi)) * ch_soft

        result = (
            pdms_mask, ch_soft, wall_line, pdms_floor.astype(np.float32),
            scatter_decay.astype(np.float32), dye_ch.astype(np.float32),
            u_y.astype(np.float32), wx.astype(np.float32),
        )
        self._grad_static_cache = (key, result)
        return result

    def _render_grad_view(self, x0: float, y0: float, fov_world: float,
                          out_h: int, out_w: int, scale: float) -> np.ndarray:
        """Render realistic fluorescein epifluorescence (gradient, perfusion, or empty)."""
        (
            pdms_mask, ch_soft, wall_line, pdms_floor,
            scatter_decay, static_dye_ch, u_y, wx,
        ) = self._build_grad_static(x0, y0, fov_world, out_h, out_w, scale)

        if self._perfusion_enabled and self._reagent_field is not None:
            # Dynamic advection-diffusion wavefront with parabolic Taylor-Aris
            # dispersion curvature (center leads slightly, walls lag)
            rf_row = self._reagent_field.astype(np.float32)
            if rf_row.max() > 0.02:
                rf_row = cv2.GaussianBlur(rf_row.reshape(1, -1), (9, 1), 2.5).flatten()
            y_rel = (u_y - 0.5) * 2.0  # [-1, 1]
            # Effective x lags near walls by up to ~6 world px
            lag_x = 6.0 * (y_rel ** 2)
            x_sample = np.clip(wx[None, :] + lag_x[:, None], 0.0, self.width - 1.001)
            xi = x_sample.astype(np.int32)
            xf = x_sample - xi
            conc = rf_row[xi] * (1.0 - xf) + rf_row[np.minimum(xi + 1, self.width - 1)] * xf
            # Subtle parabolic optical thickness modulation across channel depth
            y_mod = (1.0 - 0.14 * (y_rel ** 2))[:, None]
            dye_ch = (conc * 205.0 * y_mod + 12.0) * ch_soft
        else:
            dye_ch = static_dye_ch.copy()

        # Cell negative-contrast dye exclusion shadows (channel-band ROI, depth-aware):
        dz_ch = float(self.focal_plane) - float(self.tissue_z)
        sigma_ch = self._defocus_sigma(dz_ch)
        max_cell_sigma = self._defocus_sigma(abs(dz_ch) + self._cell_z_span_um)
        pad_world = 16.0 + min(48.0, 2.5 * max_cell_sigma / max(scale, 1e-3))
        sy0, sy1 = self._channel_y_slice(y0, out_h, scale, pad_world=pad_world)
        band_h = sy1 - sy0
        excl_total = None
        if band_h > 0:
            margin_px = (18.0 + min(48.0, 2.5 * max_cell_sigma / max(scale, 1e-3))) * scale
            excl_bins: dict[int, list] = {}
            for i in range(self.n_cells):
                px = (self._cell_x[i] - x0) * scale
                py = (self._cell_y[i] - y0) * scale - sy0
                if not (-margin_px <= px <= out_w + margin_px and -margin_px <= py <= band_h + margin_px):
                    continue
                sig_i = self._defocus_sigma(self._cell_dz_um(i))
                bkey = self._defocus_bin_key(sig_i)
                excl_bins.setdefault(bkey, []).append((i, px, py, sig_i))

            if excl_bins:
                streak_sigma = self._flow_streak_sigma(scale, getattr(self, "_current_exposure", 50.0))
                excl_total = np.zeros((band_h, out_w), dtype=np.float32)
                for bkey, items in excl_bins.items():
                    excl_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                    for i, px, py, _sig_i in items:
                        r_w = float(self._cell_radius[i])
                        r_px = max(2.0, r_w * scale)
                        aspect = self._cell_elongation(i)
                        y0_b = y0 + sy0 / scale
                        pts, _, _ = self._cell_polygon(i, px, py, r_px, aspect, x0, y0_b, scale)
                        depth_frac = min(1.0, 0.30 + 0.70 * (r_w / 10.5))
                        if not self._cell_alive[i]:
                            depth_frac *= 0.50
                        cv2.fillPoly(
                            excl_u8, [np.rint(pts * 4.0).astype(np.int32)],
                            int(round(255 * depth_frac)), lineType=cv2.LINE_AA, shift=2,
                        )
                    bin_sigma = 0.0 if bkey < 0 else float(np.mean([it[3] for it in items]))
                    eff_sigma = float(np.hypot(1.65 * scale, bin_sigma)) if bin_sigma >= 0.3 else 1.65 * scale
                    excl_f = fast_blur(excl_u8.astype(np.float32) * (1.0 / 255.0), eff_sigma)
                    if streak_sigma >= 0.4:
                        excl_f = self._horizontal_blur(excl_f, streak_sigma * 0.85)
                    excl_total += excl_f
                np.clip(excl_total, 0.0, 1.2, out=excl_total)

        if sigma_ch < 0.3 and excl_total is not None:
            dye_ch[sy0:sy1, :] *= (1.0 - 0.23 * excl_total)

        # Optical wall scatter / reflection glow bleeding gently into adjacent PDMS
        # Compute only in the vertical band around the channel + scatter decay
        gy0, gy1 = self._channel_y_slice(y0, out_h, scale, pad_world=28.0)
        img = pdms_floor.copy()
        if gy1 > gy0:
            dye_band = dye_ch[gy0:gy1, :]
            wall_glow = fast_blur(dye_band, 5.5 * scale) * 0.25 * scatter_decay[gy0:gy1, :]
            haze = 0.06 * fast_blur(dye_band, 7.0 * scale) * ch_soft[gy0:gy1, :]
            img[gy0:gy1, :] += dye_band + haze + wall_glow
        # Subtle dark refraction line right at the PDMS-water wall interface
        img *= (1.0 - 0.34 * wall_line)

        if sigma_ch >= 0.3:
            img = fast_blur(img, sigma_ch)
            if excl_total is not None:
                img[sy0:sy1, :] *= (1.0 - 0.23 * excl_total)

        # Off-center widefield epifluorescence illumination vignetting
        vig = self._get_vignette(out_h, out_w, strength=0.22, center=(-0.14, -0.06))
        img *= vig

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_gradient(self) -> np.ndarray:
        """Render chemical gradient / reagent concentration at full internal resolution."""
        return self._render_grad_view(
            0.0, 0.0, float(self.width), self._ih, self._iw, float(self.internal_scale)
        )

    def _apply_slm_release(self, mask: np.ndarray):
        """Release trapped cells that are illuminated by SLM mask.

        Released cells are pushed 20px downstream past the trap to
        prevent immediate re-trapping in the next step.
        """
        if mask is None:
            return
        h, w = mask.shape[:2]
        for i in range(self.n_cells):
            if not self._cell_trapped[i]:
                continue
            # Map cell world coords to mask coords
            mx = int(self._cell_x[i] / self.width * w)
            my = int(self._cell_y[i] / self.height * h)
            mx = max(0, min(mx, w - 1))
            my = max(0, min(my, h - 1))
            val = int(mask[my, mx]) if mask.ndim == 2 else int(mask[my, mx, 0])
            if val >= self._slm_release_threshold:
                self._cell_trapped[i] = False
                self._cell_trap_idx[i] = -1
                r_i = float(self._cell_radius[i])
                # Push cell cleanly downstream past the nearest trap (zero pillar overlap)
                nearest_trap = min(
                    self._traps,
                    key=lambda t: abs(float(t["x"]) - float(self._cell_x[i])),
                ) if self._traps else None
                if nearest_trap is not None:
                    max_pw = max(nearest_trap["pw_top"], nearest_trap["pw_bot"])
                    nx_rel = float(nearest_trap["x"]) + max_pw + r_i + 10.0
                    ny_rel = float(nearest_trap["gap_y_mid"])
                else:
                    nx_rel = float(self._cell_x[i]) + 20.0 + r_i
                    ny_rel = float(self._cell_y[i])
                nx_rel, ny_rel = self._project_outside_solids(nx_rel, ny_rel, r_i + 0.5)
                self._cell_x[i] = nx_rel
                self._cell_y[i] = ny_rel
                self._release_events.append({
                    "cell_idx": int(i),
                    "cell_type": self._cell_type[i],
                    "time": float(self.time),
                    "x": float(self._cell_x[i]),
                    "y": float(self._cell_y[i]),
                })

    # ── Modular Rig Optics Hooks ──

    def _build_tx_static(self, x0: float, y0: float, fov_world: float,
                         out_h: int, out_w: int, scale: float):
        """Build & cache static physical PDMS refractive-index step, beveled walls,
        rounded trapping pillars, molding micro-roughness, and embedded dust specks."""
        key = (round(x0, 2), round(y0, 2), round(fov_world, 2), out_h, out_w)
        if self._tx_static_cache is not None and self._tx_static_cache[0] == key:
            return self._tx_static_cache[1]

        pdms_mask, wall_top_px, wall_bot_px = self._build_pdms_mask(
            x0, y0, fov_world, out_h, out_w, scale
        )
        # Smooth beveled PDMS refractive-index step (n_PDMS=1.41 vs n_water=1.33 -> opd ~ 1.35)
        m_bevel = fast_blur(pdms_mask, 0.85 * scale)
        wall_edge = np.float32(4.0) * m_bevel * (np.float32(1.0) - m_bevel)

        opd = np.float32(1.35) * m_bevel
        absorb = np.float32(0.03) * m_bevel + np.float32(0.24) * wall_edge
        scatter = np.float32(0.46) * wall_edge

        # Subtle secondary out-of-focus PDMS molding shelf line (~14 world px outside wall)
        py = np.arange(out_h, dtype=np.float32)[:, None]
        d_top_outer = (wall_top_px[None, :] - py) / max(scale, 1e-3)
        d_bot_outer = (py - wall_bot_px[None, :]) / max(scale, 1e-3)
        shelf = (
            np.exp(-0.5 * ((d_top_outer - 14.5) / 3.2) ** 2)
            + np.exp(-0.5 * ((d_bot_outer - 14.5) / 3.2) ** 2)
        ).astype(np.float32)
        opd += np.float32(0.055) * shelf

        # Fine PDMS elastomer molding micro-roughness + clean aqueous lumen
        pdms_tex = self._sample_world_map(
            self._pdms_tex_world, x0, y0, fov_world, out_h, out_w
        )
        opd += pdms_tex * (np.float32(0.004) + np.float32(0.011) * pdms_mask)

        # Embedded PDMS dust specks & channel flecks
        speck_sharp = np.zeros((out_h, out_w), dtype=np.float32)
        speck_blur = np.zeros((out_h, out_w), dtype=np.float32)
        for sx, sy, sr, sd, sb in self._pdms_specks:
            px, py_s = (sx - x0) * scale, (sy - y0) * scale
            rp = sr * scale
            if -rp - 6 < px < out_w + rp + 6 and -rp - 6 < py_s < out_h + rp + 6:
                dst = speck_blur if sb > 1.5 else speck_sharp
                cv2.circle(
                    dst,
                    (int(round(px * 4)), int(round(py_s * 4))),
                    max(1, int(round(rp * 4))),
                    float(sd) / 45.0, -1, cv2.LINE_AA, shift=2,
                )
        for fx, fy, fr, fd in self._ch_specks:
            px, py_s = (fx - x0) * scale, (fy - y0) * scale
            rp = fr * scale
            if -rp - 4 < px < out_w + rp + 4 and -rp - 4 < py_s < out_h + rp + 4:
                cv2.circle(
                    speck_sharp,
                    (int(round(px * 4)), int(round(py_s * 4))),
                    max(1, int(round(rp * 4))),
                    float(fd) / 45.0, -1, cv2.LINE_AA, shift=2,
                )
        if np.any(speck_sharp > 0.0):
            sp_s = fast_blur(speck_sharp, 0.70 * scale)
            opd += np.float32(0.32) * sp_s
            absorb += np.float32(0.22) * sp_s
            scatter += np.float32(0.42) * sp_s
        if np.any(speck_blur > 0.0):
            sp_b = fast_blur(speck_blur, 2.2 * scale)
            opd += np.float32(0.22) * sp_b
            absorb += np.float32(0.14) * sp_b
            scatter += np.float32(0.24) * sp_b

        np.clip(opd, 0.0, None, out=opd)
        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        ch_allow = (1.0 - 0.88 * pdms_mask).astype(np.float32)

        result = (opd, absorb, scatter, ch_allow)
        self._tx_static_cache = (key, result)
        return result

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField for PDMS channel + flowing cells."""
        x0, y0, fov_world, out_h, out_w, scale = self._current_fov()
        opd_s, abs_s, scat_s, ch_allow = self._build_tx_static(
            x0, y0, fov_world, out_h, out_w, scale
        )
        opd = opd_s.copy()
        absorb = abs_s.copy()
        scatter = scat_s.copy()

        sy0, sy1 = self._channel_y_slice(y0, out_h, scale, pad_world=18.0)
        band_h = sy1 - sy0
        if band_h > 0:
            ch_band = ch_allow[sy0:sy1, :]
            margin_px = 24.0 * scale
            mov_items = []
            stat_items = []
            for i in range(self.n_cells):
                px = (self._cell_x[i] - x0) * scale
                py = (self._cell_y[i] - y0) * scale - sy0
                if -margin_px <= px <= out_w + margin_px and -margin_px <= py <= band_h + margin_px:
                    speed_i = math.hypot(float(self._cell_vx[i]), float(self._cell_vy[i]))
                    is_slow = self._cell_trapped[i] or speed_i < 0.35 * max(float(self.flow_speed), 0.1)
                    (stat_items if is_slow else mov_items).append((i, px, py))

            tile = self._get_cell_tile(scale)
            tile_n = tile.shape[0]
            streak_sigma = self._flow_streak_sigma(scale, getattr(self, "_current_exposure", 50.0))

            def _rasterize_cells(group):
                if not group:
                    return None
                dome_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                mask_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                rim_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                nuc_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                nl_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                dead_u8 = np.zeros((band_h, out_w), dtype=np.uint8)
                tex_field = np.zeros((band_h, out_w), dtype=np.float32)

                rim_thick = max(1, int(round(1.05 * scale)))
                dome_levels = ((1.0, 96), (0.80, 172), (0.58, 226), (0.36, 255))
                any_nl = False
                any_dead = False
                y0_b = y0 + sy0 / scale

                for i, px, py in group:
                    r_px = max(2.2, float(self._cell_radius[i]) * scale)
                    aspect = self._cell_elongation(i)
                    if not self._cell_alive[i]:
                        any_dead = True
                        pts_d, _, _ = self._cell_polygon(i, px, py, r_px * 1.15, aspect, x0, y0_b, scale)
                        cv2.fillPoly(dead_u8, [np.rint(pts_d * 4.0).astype(np.int32)], 200,
                                     lineType=cv2.LINE_AA, shift=2)
                        continue

                    pts, ax_l, ax_s = self._cell_polygon(i, px, py, r_px, aspect, x0, y0_b, scale)
                    anchor = pts.mean(axis=0).astype(np.float32)
                    pts_s = np.rint(pts * 4.0).astype(np.int32)
                    cv2.fillPoly(mask_u8, [pts_s], 255, lineType=cv2.LINE_AA, shift=2)
                    cv2.polylines(rim_u8, [pts_s], True, 255, rim_thick, lineType=cv2.LINE_AA, shift=2)
                    for sc, lv in dome_levels:
                        sp = pts_s if sc == 1.0 else np.rint((anchor + sc * (pts - anchor)) * 4.0).astype(np.int32)
                        cv2.fillPoly(dome_u8, [sp], lv, lineType=cv2.LINE_AA, shift=2)

                    strain_i = float(self._cell_trap_strain[i])
                    ang_i = float(self._cell_deform_angle[i])
                    shift_px = float(self._cell_nuc_shift[i]) * r_px
                    nox = px + float(self._nuc_offset_x[i]) * ax_l * 0.6 + shift_px * math.cos(ang_i)
                    noy = py + float(self._nuc_offset_y[i]) * ax_s * 0.6 + shift_px * math.sin(ang_i)
                    nr_lf = max(1.0, ax_l * 0.46 * (1.0 + 0.24 * strain_i))
                    nr_sf = max(1.0, ax_s * 0.46 * (1.0 - 0.16 * strain_i))
                    cv2.ellipse(
                        nuc_u8,
                        (int(round(nox * 4.0)), int(round(noy * 4.0))),
                        (max(2, int(round(nr_lf * 4.0))), max(2, int(round(nr_sf * 4.0)))),
                        float(np.degrees(ang_i)), 0, 360, 255, -1, cv2.LINE_AA, shift=2,
                    )
                    for ang_nl, dist_nl, rfrac_nl in self._cell_nucleoli[i]:
                        nl_r = rfrac_nl * min(ax_l, ax_s) * 0.55
                        if nl_r >= 0.7:
                            any_nl = True
                            nlx = nox + np.cos(ang_nl) * dist_nl * nr_lf
                            nly = noy + np.sin(ang_nl) * dist_nl * nr_sf
                            cv2.circle(
                                nl_u8,
                                (int(round(nlx * 4)), int(round(nly * 4))),
                                max(1, int(round(nl_r * 4))), 255, -1, cv2.LINE_AA, shift=2,
                            )

                    bx0 = max(0, int(np.floor(pts[:, 0].min())) - 1)
                    by0 = max(0, int(np.floor(pts[:, 1].min())) - 1)
                    bx1 = min(out_w, int(np.ceil(pts[:, 0].max())) + 2)
                    by1 = min(band_h, int(np.ceil(pts[:, 1].max())) + 2)
                    if bx1 > bx0 and by1 > by0:
                        ox = int(self._cell_tex_off[i, 0] * tile_n)
                        oy = int(self._cell_tex_off[i, 1] * tile_n)
                        ix = (np.arange(bx0, bx1) - int(round(px)) + ox) % tile_n
                        iy = (np.arange(by0, by1) - int(round(py)) + oy) % tile_n
                        tex_field[by0:by1, bx0:bx1] = tile[iy[:, None], ix[None, :]]

                inv255 = np.float32(1.0 / 255.0)
                mask_f = fast_blur(mask_u8.astype(np.float32) * inv255, 0.34 * scale)
                dome_f = fast_blur(dome_u8.astype(np.float32) * inv255, 0.70 * scale) * mask_f
                rim_f = fast_blur(rim_u8.astype(np.float32) * inv255, 0.30 * scale)
                nuc_f = fast_blur(nuc_u8.astype(np.float32) * inv255, 0.48 * scale) * mask_f
                nuc_rim = np.clip(fast_blur(nuc_f, 0.70 * scale) - nuc_f, 0.0, None)
                gran = tex_field * dome_f

                c_opd = (
                    np.float32(0.24) * mask_f
                    + np.float32(0.50) * dome_f
                    + np.float32(0.14) * rim_f
                    + np.float32(0.16) * nuc_f
                    + np.float32(0.12) * nuc_rim
                    + np.float32(0.10) * gran
                )
                c_abs = (
                    np.float32(0.06) * dome_f
                    + np.float32(0.16) * rim_f
                    + np.float32(0.09) * nuc_rim
                    + np.float32(0.09) * np.clip(gran, 0.0, None)
                )
                c_scat = (
                    np.float32(0.32) * rim_f
                    + np.float32(0.16) * nuc_rim
                    + np.float32(0.28) * np.abs(gran)
                )
                if any_nl:
                    nl_f = fast_blur(nl_u8.astype(np.float32) * inv255, 0.32 * scale) * mask_f
                    c_opd += np.float32(0.26) * nl_f
                    c_abs += np.float32(0.18) * nl_f
                    c_scat += np.float32(0.32) * nl_f
                if any_dead:
                    dead_f = fast_blur(dead_u8.astype(np.float32) * inv255, 0.70 * scale)
                    c_opd += np.float32(0.22) * dead_f
                    c_abs += np.float32(0.06) * dead_f
                    c_scat += np.float32(0.14) * dead_f
                return c_opd, c_abs, c_scat

            # Fluid-borne laminar micro-debris streaking in Poiseuille flow
            if hasattr(self, "_debris_x"):
                deb_layer = np.zeros((band_h, out_w), dtype=np.float32)
                exp_fac = max(0.0, float(getattr(self, "_current_exposure", 50.0)) / 50.0)
                any_deb = False
                for k in range(len(self._debris_x)):
                    dx_w = float(self._debris_x[k])
                    dy_w = float(self._debris_y[k])
                    px_d = (dx_w - x0) * scale
                    py_d = (dy_w - y0) * scale - sy0
                    if -14.0 <= px_d <= out_w + 14.0 and -6.0 <= py_d <= band_h + 6.0:
                        vx_d, vy_d = self._flow_velocity(dx_w, dy_w)
                        sl_x = vx_d * exp_fac * 0.52 * scale
                        sl_y = vy_d * exp_fac * 0.52 * scale
                        amp_d = (float(self._debris_amp[k]) / 45.0) / (1.0 + 0.16 * math.hypot(sl_x, sl_y))
                        p0 = (int(round((px_d - 0.5 * sl_x) * 4)), int(round((py_d - 0.5 * sl_y) * 4)))
                        p1 = (int(round((px_d + 0.5 * sl_x) * 4)), int(round((py_d + 0.5 * sl_y) * 4)))
                        rad_d = max(1, int(round(float(self._debris_r[k]) * scale)))
                        cv2.line(deb_layer, p0, p1, amp_d, rad_d, cv2.LINE_AA, shift=2)
                        any_deb = True
                if any_deb:
                    deb_soft = fast_blur(deb_layer, 0.55 * scale) * ch_band
                    opd[sy0:sy1, :] += np.float32(0.32) * deb_soft
                    absorb[sy0:sy1, :] += np.float32(0.18) * deb_soft
                    scatter[sy0:sy1, :] += np.float32(0.45) * deb_soft

            for items, apply_streak in ((mov_items, True), (stat_items, False)):
                res = _rasterize_cells(items)
                if res is None:
                    continue
                c_opd, c_abs, c_scat = res
                if apply_streak and streak_sigma >= 0.25:
                    c_opd = self._horizontal_blur(c_opd, streak_sigma)
                    c_abs = self._horizontal_blur(c_abs, streak_sigma)
                    c_scat = self._horizontal_blur(c_scat, streak_sigma)
                opd[sy0:sy1, :] += c_opd * ch_band
                absorb[sy0:sy1, :] += c_abs * ch_band
                scatter[sy0:sy1, :] += c_scat * ch_band

        np.clip(opd, 0.0, None, out=opd)
        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=scale)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (
            round(float(self.time), 6),
            bool(self.has_gradient),
            bool(self._perfusion_active),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark floor or double defocus."""
        if mode_id in (1, 2):
            x0, y0, fov_world, out_h, out_w, scale = self._current_fov()
            saved_fp = self.focal_plane
            try:
                # Let SimBase._apply_spectral_optics apply global defocus once
                self.focal_plane = self.tissue_z
                if mode_id == 1:
                    raw = self._render_nuc_view(x0, y0, fov_world, out_h, out_w, scale).astype(np.float32)
                    floor = np.float32(4.2)
                else:
                    raw = self._render_grad_view(x0, y0, fov_world, out_h, out_w, scale).astype(np.float32)
                    floor = np.float32(3.8)
            finally:
                self.focal_plane = saved_fp
            return np.maximum(raw - floor, np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _render_for_mode(self, mode):
        """Render directly into viewport resolution for the active FOV & objective."""
        x0, y0, fov_world, out_h, out_w, scale = self._current_fov()
        self._rendered_viewport_ready = True
        self._defocus_applied_in_render = True
        if mode == 1:
            return self._render_nuc_view(x0, y0, fov_world, out_h, out_w, scale)
        elif mode == 2:
            return self._render_grad_view(x0, y0, fov_world, out_h, out_w, scale)
        return self._render_bf_view(x0, y0, fov_world, out_h, out_w, scale)

    def _crop_fov(self, full):
        """Return pre-cropped viewport frame directly, or fall back to SimBase._crop_fov."""
        if self._rendered_viewport_ready:
            self._rendered_viewport_ready = False
            return full
        return super()._crop_fov(full)

    def _handle_mask(self, mask):
        """Release trapped cells illuminated by SLM mask."""
        self._apply_slm_release(mask)

    def _apply_exposure(self, viewport, exposure, intensity):
        """Scale optical signal by exposure & intensity, then add camera shot + read noise.

        Directional motion streaks for flowing cells are already physically
        integrated in the cell optical delta before compositing onto the static
        PDMS walls and trapped cells.
        """
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        f = viewport.astype(np.float32) * scale

        if self.mode == 0:
            # Transmitted-light brightfield/phase-contrast: higher photon flux -> cleaner SNR
            read_std = 1.6
            photon_gain = 8.0
        elif self.mode == 1:
            # DAPI epifluorescence: moderate shot + read noise
            read_std = 1.8
            photon_gain = 3.5
        else:
            # Fluorescein epifluorescence: realistic widefield shot + read noise
            read_std = 1.8
            photon_gain = 3.8

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        std = np.sqrt(read_std * read_std + np.maximum(f, 0.0) / photon_gain)
        f += noise * std
        return np.clip(f, 0, 255).astype(viewport.dtype)

    def _apply_defocus(self, img):
        """Apply optical defocus blur (already applied depth-aware in _render_*_view)."""
        if self._defocus_applied_in_render:
            self._defocus_applied_in_render = False
            return img
        sigma = self._defocus_sigma(float(self.focal_plane) - float(self.tissue_z))
        if sigma < 0.3:
            return img
        return np.clip(fast_blur(img.astype(np.float32), sigma), 0, 255).astype(img.dtype)

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        # Count cells by type
        type_counts = {"small": 0, "medium": 0, "large": 0}
        for ct in self._cell_type:
            type_counts[ct] += 1

        n_trapped = int(self._cell_trapped.sum())
        n_alive = int(self._cell_alive.sum())
        n_dead = self.n_cells - n_alive
        n_free = self.n_cells - n_trapped

        # Mean flow speed (measured from free, alive cells)
        cy_mid = (self._channel_y0 + self._channel_y1) / 2
        half_w = self.channel_width / 2
        speeds = []
        for i in range(self.n_cells):
            if not self._cell_trapped[i] and self._cell_alive[i]:
                y_rel = (self._cell_y[i] - cy_mid) / half_w
                y_rel = np.clip(y_rel, -0.95, 0.95)
                v = self.flow_speed * (1.0 - y_rel ** 2)
                drag = 1.0 / (1.0 + 0.05 * self._cell_radius[i])
                speeds.append(v * drag)

        # Cell positions
        positions = []
        for i in range(self.n_cells):
            pos = {
                "x": float(self._cell_x[i]),
                "y": float(self._cell_y[i]),
                "radius": float(self._cell_radius[i]),
                "type": self._cell_type[i],
                "trapped": bool(self._cell_trapped[i]),
                "alive": bool(self._cell_alive[i]),
            }
            if self._cell_drug_exposure is not None:
                pos["drug_exposure"] = round(float(self._cell_drug_exposure[i]), 3)
            positions.append(pos)

        gt = {
            "n_cells": self.n_cells,
            "type_counts": type_counts,
            "n_trapped": n_trapped,
            "n_free": n_free,
            "n_alive": n_alive,
            "n_dead": n_dead,
            "mean_flow_speed": round(float(np.mean(speeds)) if speeds else 0, 2),
            "channel_width": self.channel_width,
            "n_traps": self.n_traps,
            "has_gradient": self.has_gradient,
            "cells_exited": self._cells_exited,
            "cell_positions": positions,
            "n_released": len(self._release_events),
            "release_events": self._release_events,
        }

        # Perfusion-specific ground truth
        if self._perfusion_enabled:
            # Reagent wavefront position (first x where conc > 0.5)
            if self._reagent_field is not None:
                above = np.where(self._reagent_field > 0.5)[0]
                wavefront_x = float(above[-1]) if len(above) > 0 else 0.0
            else:
                wavefront_x = 0.0

            gt["perfusion"] = {
                "drug_name": self._drug_name,
                "lethal_conc": self._lethal_conc,
                "perfusion_active": self._perfusion_active,
                "perfusion_start_time": self._perfusion_start_time,
                "wavefront_x": round(wavefront_x, 1),
                "n_alive": n_alive,
                "n_dead": n_dead,
                "viability": round(n_alive / max(1, self.n_cells), 3),
            }

        return gt

    def enable_photobleaching(self, rate: float = 0.001):
        """Enable photobleaching on fluorescence channels.

        Args:
            rate: Fractional signal loss per exposure-ms.
        """
        self._pipeline[1].photobleach_rate = rate
        self._pipeline[2].photobleach_rate = rate

    def reset_photobleaching(self):
        """Reset accumulated photobleaching."""
        self._pipeline[1].reset_bleach()
        self._pipeline[2].reset_bleach()
