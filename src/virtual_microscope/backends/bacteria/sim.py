"""
BacteriaSim — E. coli motility, growth, and agarose-pad microcolony simulator.

Simulates rod-shaped bacteria with:
  - Run-and-tumble motility (straight runs + random reorientations)
  - Smooth continuous exponential growth and seamless in-place division
  - Agarose-pad colony / biofilm mode with 2D hard-rod steric packing
  - Chemotaxis (biased random walk toward attractant) and SLM phototaxis
  - Temperature-dependent growth & cold-induced curved filamentation
  - Antibiotic disk diffusion and IPTG-inducible GFP expression
  - Fast photorealistic viewport-space phase-contrast, GFP, and DAPI rendering

Usage via SimulationBridge:
    sim = BacteriaSim(world_size=512, n_cells=30, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.bacteria.renderer import BacteriaRenderer, fast_blur


class BacteriaSim(SimBase):
    """E. coli bacteria simulation with motility and agarose-pad microcolonies.

    Channels:
      - mode 0: Phase contrast — dark rods with luminous halo on agarose pad
      - mode 1: GFP fluorescence — bright cytoplasmic rods on dark sCMOS floor
      - mode 2: DAPI (DNA stain) — bi-lobed pole-excluding nucleoids (or attractant)
    """

    continuous = True
    _default_temperature = 20.0
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.5

    # Base rod geometry in world pixels (~1 world px ≈ 1 µm)
    _BASE_BIRTH_LENGTH = 2.75
    _BASE_WIDTH = 1.16

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 30,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        boundary_mode: str = "reflect",
        chemostat_mode: bool = True,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,  # GFP
                ("SCFP2(434/474)", "UV"): 2,       # DAPI
            },
        )

        self._seed = int(seed)
        self._noise_rng = np.random.default_rng(seed + 7777)
        self.boundary_mode = boundary_mode  # "reflect" or "periodic"

        # ── Motion & growth parameters ──
        self.run_speed = 15.0        # px/s (~15 µm/s)
        self.mean_run_duration = 1.0  # seconds
        self.mean_tumble_duration = 0.1
        self.division_time = 20.0     # mean seconds between divisions
        self.max_cells = 2000         # hard safety ceiling
        self.chemostat_mode = bool(chemostat_mode)
        self._chemostat_target = max(240, int(round(360 * (world_size / 512.0) ** 2)))
        self._washout_margin = 10.0
        self._total_divisions = 0
        self._total_washed_out = 0

        # ── Bacteria state arrays ──
        # Place ~35% of initial cells in a natural starter microcluster near the
        # world center so 40x/100x immediately views live bacilli, and scatter the
        # rest across the field for chemotaxis / phototaxis / disk assays.
        margin = min(60, max(12, world_size // 8))
        n_center = min(n_cells, max(0, int(round(n_cells * 0.38))))
        n_global = n_cells - n_center

        xs = []
        ys = []
        thetas = []
        if n_center > 0:
            cx0 = world_size * 0.5
            cy0 = world_size * 0.5
            # 2 small starter clusters within ±36 px of world center
            k_cl = 2 if n_center >= 6 else 1
            centers_x = cx0 + self.rng.uniform(-22.0, 22.0, k_cl)
            centers_y = cy0 + self.rng.uniform(-22.0, 22.0, k_cl)
            base_angs = self.rng.uniform(0.0, 2.0 * np.pi, k_cl)
            for idx in range(n_center):
                c_id = idx % k_cl
                xs.append(np.clip(centers_x[c_id] + self.rng.normal(0.0, 6.5), margin, world_size - margin))
                ys.append(np.clip(centers_y[c_id] + self.rng.normal(0.0, 6.5), margin, world_size - margin))
                thetas.append(base_angs[c_id] + self.rng.normal(0.0, 0.35))
        if n_global > 0:
            xs.extend(self.rng.uniform(margin, world_size - margin, n_global).tolist())
            ys.extend(self.rng.uniform(margin, world_size - margin, n_global).tolist())
            thetas.extend(self.rng.uniform(0.0, 2.0 * np.pi, n_global).tolist())

        self.x = np.array(xs, dtype=np.float64)
        self.y = np.array(ys, dtype=np.float64)
        self.theta = np.array(thetas, dtype=np.float64)
        self.is_running = np.ones(n_cells, dtype=bool)
        self.run_timer = self.rng.exponential(1.0, n_cells)
        self.tumble_timer = np.zeros(n_cells, dtype=np.float64)

        # Realistic staggered cell-cycle durations & remaining timers
        self._cycle_duration = np.clip(
            self.rng.normal(self.division_time, 0.16 * self.division_time, n_cells),
            0.55 * self.division_time,
            1.65 * self.division_time,
        ).astype(np.float64)
        self.division_timer = self.rng.uniform(0.05, 1.0, n_cells) * self._cycle_duration

        self.alive = np.ones(n_cells, dtype=bool)
        self._prev_conc = np.zeros(n_cells, dtype=np.float64)

        # ── Per-cell morphology & fluorescence heterogeneity ──
        self.size_factor = np.clip(
            self.rng.normal(1.0, 0.12, n_cells), 0.72, 1.35
        ).astype(np.float64)
        self.width_factor = np.clip(
            self.rng.normal(1.0, 0.08, n_cells), 0.80, 1.22
        ).astype(np.float64)
        # Subtle natural curvature of normal bacilli (±0.17 rad)
        self._cell_curvature = np.clip(
            self.rng.normal(0.0, 0.072, n_cells), -0.18, 0.18
        ).astype(np.float64)
        # Per-cell phase optical density heterogeneity (authentic dark-to-medium rod variation)
        self._phase_density = np.clip(
            self.rng.normal(1.0, 0.095, n_cells), 0.74, 1.22
        ).astype(np.float64)
        # Clonal lognormal GFP expression factor (inherited with small drift)
        self._gfp_cell_factor = np.clip(
            np.exp(self.rng.normal(0.0, 0.29, n_cells)), 0.46, 1.62
        ).astype(np.float64)
        # Per-cell DAPI intensity & organic nucleoid lobe jitter
        self._dapi_cell_factor = np.clip(
            np.exp(self.rng.normal(0.0, 0.14, n_cells)), 0.74, 1.32
        ).astype(np.float64)
        self._dapi_lobe_jitter = self.rng.uniform(-1.0, 1.0, n_cells).astype(np.float64)

        # ── Colony / biofilm / agarose-pad mode ──
        self.colony_mode = False
        self.adhesion_radius = 6.0
        self.colony_speed_factor = 0.05
        self.colony_id = np.full(n_cells, -1, dtype=int)
        self._next_colony_id = 0

        # ── Chemotaxis ──
        self._attractant = np.zeros((world_size, world_size), dtype=np.float32)
        self._stim_mask = None
        self.chemotaxis_strength = 0.0
        self.chemotaxis_mode = "drift"
        self._attractant_sources = []
        self._attractant_decay = 0.02
        self.slm_injection_rate = 0.2

        # ── Phototaxis (SLM-controlled) ──
        self._phototaxis_enabled = False
        self._phototaxis_speed_factor = 0.2
        self._slm_mask = None

        # ── Cold-induced filamentation ──
        self._cold_elongation = np.zeros(n_cells, dtype=np.float64)
        self._filament_curvature = self.rng.uniform(
            -0.35, 0.35, n_cells
        ).astype(np.float64)

        # ── Antibiotic disk diffusion ──
        self._antibiotic_disks = []
        self._kill_zone = np.zeros((world_size, world_size), dtype=np.float32)

        # ── GFP expression dynamics ──
        self.gfp_expression = np.zeros(n_cells, dtype=np.float64)
        self._gfp_induced = False
        self._gfp_induction_rate = 0.05
        self._gfp_max_expression = 1.0
        self._gfp_decay_rate = 0.0
        self._gfp_basal_expression = 0.0

        # ── Optical pipelines per channel (clean sCMOS sensor parameters) ──
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.35,
                noise={"photon_scale": 55.0, "read_std": 1.0},
                vignette=0.11,
                rng_seed=seed + 300,
            ),
            1: OpticalPipeline(
                psf_sigma=0.45,
                noise={"photon_scale": 40.0, "read_std": 1.55},
                vignette=0.09,
                rng_seed=seed + 301,
            ),
            2: OpticalPipeline(
                psf_sigma=0.45,
                noise={"photon_scale": 40.0, "read_std": 1.55},
                vignette=0.09,
                rng_seed=seed + 302,
            ),
        }

        # Off-center Köhler illumination hotspot (slight realistic asymmetry)
        self._vignette_centers = {
            0: (0.06, -0.05),
            1: (-0.04, 0.05),
            2: (0.04, 0.04),
        }

        # Fast viewport-space optical renderer
        self._renderer = BacteriaRenderer(seed=seed, world_size=world_size)

        # Modular rig optics declarations (Phase default + FPbase eGFP/DAPI)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = float(self._renderer.PHASE_BG)
        self._sample_fluorophores = [
            SampleFluorophore("gfp", 1, "eGFP", relative_brightness=1.10),
            SampleFluorophore("dapi", 2, "DAPI", relative_brightness=2.20),
        ]

        # Gently relax any overlaps among initial starter cells
        if n_center >= 2:
            self._relax_colony_sterics(dt=0.5, iterations=4, subset=np.arange(n_center))

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine initial rods."""
        self._well_boundary = boundary
        if boundary is None or len(self.x) == 0:
            return
        sdf, _, _ = boundary.sdf_and_normal(self.x, self.y)
        outside = sdf > -6.0
        if np.any(outside):
            rx, ry = boundary.sample_inside(
                self.rng, int(np.count_nonzero(outside)),
                margin=6.0, width=self.width, height=self.height,
            )
            self.x[outside] = rx
            self.y[outside] = ry

    # ── Agarose-pad microcolony seeding ──

    def seed_microcolonies(
        self,
        centers: list[tuple[float, float]] | None = None,
        growth_steps: int = 95,
        dt: float = 1.0,
        temperature: float = 37.0,
    ) -> None:
        """Initialize authentic growing E. coli microcolonies on an agarose pad.

        Enables ``colony_mode = True``, seeds founder rods at ``centers`` (by
        default a realistic arrangement of 3–4 microcolonies spanning the central
        40x/100x FOV plus a few lone rods), and grows them with steric rod-rod
        packing into locally aligned palisade / snapping clusters.
        """
        self.colony_mode = True
        cx0 = self.width * 0.5
        cy0 = self.height * 0.5
        if centers is None:
            # 1 primary microcolony near center + 2-3 surrounding clusters + lone rods
            # visible at both 100x (64 um FOV) and 40x (128 um FOV)
            centers = [
                (cx0 - 6.0, cy0 - 3.0),
                (cx0 + 18.0, cy0 + 12.0),
                (cx0 - 20.0, cy0 + 18.0),
                (cx0 + 16.0, cy0 - 18.0),
                (cx0 - 38.0, cy0 - 30.0),
                (cx0 + 38.0, cy0 - 28.0),
                (cx0 - 36.0, cy0 + 36.0),
                (cx0 + 36.0, cy0 + 34.0),
            ]

        n0 = len(centers)
        self.x = np.array([c[0] for c in centers], dtype=np.float64)
        self.y = np.array([c[1] for c in centers], dtype=np.float64)
        self.theta = self.rng.uniform(0.0, 2.0 * np.pi, n0)
        self.is_running = np.zeros(n0, dtype=bool)
        self.run_timer = self.rng.exponential(1.0, n0)
        self.tumble_timer = np.zeros(n0, dtype=np.float64)
        self._cycle_duration = np.clip(
            self.rng.normal(self.division_time, 0.16 * self.division_time, n0),
            0.6 * self.division_time,
            1.5 * self.division_time,
        ).astype(np.float64)
        # Stagger initial division timers so colonies grow asynchronously
        self.division_timer = self.rng.uniform(0.15, 0.95, n0) * self._cycle_duration
        self.alive = np.ones(n0, dtype=bool)
        self._prev_conc = np.zeros(n0, dtype=np.float64)
        self.size_factor = np.clip(self.rng.normal(1.0, 0.11, n0), 0.76, 1.30)
        self.width_factor = np.clip(self.rng.normal(1.0, 0.065, n0), 0.84, 1.18)
        self._cell_curvature = np.clip(self.rng.normal(0.0, 0.068, n0), -0.17, 0.17)
        self._phase_density = np.clip(self.rng.normal(1.0, 0.095, n0), 0.74, 1.22)
        self._gfp_cell_factor = np.clip(np.exp(self.rng.normal(0.0, 0.29, n0)), 0.46, 1.62)
        self._dapi_cell_factor = np.clip(np.exp(self.rng.normal(0.0, 0.14, n0)), 0.75, 1.30)
        self._dapi_lobe_jitter = self.rng.uniform(-1.0, 1.0, n0)
        self._cold_elongation = np.zeros(n0, dtype=np.float64)
        self._filament_curvature = self.rng.uniform(-0.35, 0.35, n0)
        self.gfp_expression = np.zeros(n0, dtype=np.float64)
        self.colony_id = np.arange(n0, dtype=int)
        self._next_colony_id = n0

        # Grow colonies at requested temperature without modifying external state_devices
        saved_temp_dev = self.state_devices.get("Temperature")
        self.state_devices["Temperature"] = {"label": str(temperature)}
        try:
            for _ in range(growth_steps):
                self.step(dt=dt)
        finally:
            if saved_temp_dev is None:
                self.state_devices.pop("Temperature", None)
            else:
                self.state_devices["Temperature"] = saved_temp_dev
        # Reset simulation clock to 0 so downstream time-lapse starts cleanly
        self._time = 0.0

    # ── Antibiotic disk diffusion ──

    def place_antibiotic_disk(self, cx, cy, radius, strength=1.0):
        """Place an antibiotic disk at (cx, cy) with given radius."""
        self._antibiotic_disks.append((cx, cy, radius, strength))
        self._update_kill_zone()

    def _update_kill_zone(self):
        """Recompute the antibiotic concentration field from all disks."""
        self._kill_zone[:] = 0
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        for cx, cy, radius, strength in self._antibiotic_disks:
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            conc = np.where(
                dist <= radius,
                strength,
                strength * np.exp(-2.0 * (dist - radius) / radius),
            )
            self._kill_zone = np.maximum(self._kill_zone, conc)

    # ── Attractant sources ──

    def add_attractant_source(self, cx, cy, radius=30, emission_rate=0.5):
        """Place a continuous attractant source at (cx, cy)."""
        self._attractant_sources.append((cx, cy, radius, emission_rate))

    def add_attractant_gradient(self, direction="right", strength=1.0):
        """Set up a linear attractant gradient across the field."""
        if direction == "right":
            grad = np.linspace(0, strength, self.width, dtype=np.float32)
            self._attractant = np.tile(grad, (self.height, 1))
        elif direction == "left":
            grad = np.linspace(strength, 0, self.width, dtype=np.float32)
            self._attractant = np.tile(grad, (self.height, 1))
        elif direction == "down":
            grad = np.linspace(0, strength, self.height, dtype=np.float32)
            self._attractant = np.tile(grad[:, None], (1, self.width))
        elif direction == "up":
            grad = np.linspace(strength, 0, self.height, dtype=np.float32)
            self._attractant = np.tile(grad[:, None], (1, self.width))

    def enable_phototaxis(self, speed_factor: float = 0.2):
        """Enable SLM-controlled phototaxis (speed reduction in light)."""
        self._phototaxis_enabled = True
        self._phototaxis_speed_factor = max(0.05, min(1.0, speed_factor))

    def _emit_attractant(self, dt):
        """Emit attractant from all sources, diffuse, and decay."""
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        for cx, cy, radius, rate in self._attractant_sources:
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            emission = rate * dt * np.exp(-dist2 / (2 * radius ** 2))
            self._attractant += emission.astype(np.float32)

        if self._attractant.max() > 0.001:
            self._attractant = cv2.GaussianBlur(self._attractant, (0, 0), 3.0)
            self._attractant *= (1.0 - self._attractant_decay * dt)
            self._attractant = np.clip(self._attractant, 0, 5.0)

    def induce_gfp(self, rate=0.05, max_expression=1.0, decay_rate=0.0, basal=0.0):
        """Enable GFP induction (like adding IPTG to a pLac-GFP culture)."""
        self._gfp_induced = True
        self._gfp_induction_rate = rate
        self._gfp_max_expression = max_expression
        self._gfp_decay_rate = decay_rate
        self._gfp_basal_expression = basal

    def get_gfp_state(self):
        """Return current GFP expression state for ground truth."""
        alive_mask = self.alive
        alive_expr = self.gfp_expression[alive_mask]
        return {
            "induced": self._gfp_induced,
            "n_expressing": int((alive_expr > 0.1).sum()),
            "n_bright": int((alive_expr > 0.5).sum()),
            "mean_expression": round(float(alive_expr.mean()), 3) if len(alive_expr) > 0 else 0.0,
            "max_expression": round(float(alive_expr.max()), 3) if len(alive_expr) > 0 else 0.0,
        }

    def enable_attractant_channel(self):
        """Replace the DAPI channel (mode 2) with attractant heatmap."""
        self._attractant_channel_enabled = True

    @property
    def _attractant_channel_active(self):
        return getattr(self, "_attractant_channel_enabled", False)

    # ── Temperature response ──

    def _temp_speed_factor(self) -> float:
        """Motility multiplier. E. coli swims fastest at ~37°C."""
        return self._temp_q10_factor(
            q10=1.5, t_ref=37.0, cold_cutoff=8.0, cold_floor=0.05,
            heat_cutoff=40.0, heat_slope=0.3, heat_floor=0.1,
        )

    def _temp_growth_factor(self) -> float:
        """Division-rate multiplier. E. coli divides fastest at ~37°C."""
        return self._temp_q10_factor(
            q10=2.0, t_ref=37.0, cold_cutoff=8.0, cold_floor=0.0,
            heat_cutoff=40.0, heat_slope=0.4, heat_floor=0.05,
        )

    # ── Cell cycle & physical size helpers ──

    def _cell_phase(self, cell_idx: int) -> float:
        """Continuous cell-cycle progress in [0.0 (newborn), 1.0 (dividing)]."""
        if cell_idx >= len(self.division_timer) or not self.alive[cell_idx]:
            return 0.0
        dur = (
            float(self._cycle_duration[cell_idx])
            if cell_idx < len(self._cycle_duration)
            else max(1.0, float(self.division_time))
        )
        rem = float(self.division_timer[cell_idx])
        return float(np.clip(1.0 - rem / max(dur, 1e-6), 0.0, 1.0))

    def _division_progress(self, cell_idx: int) -> float:
        """Return 0.0 (early/mid cycle) to 1.0 (about to divide, last 35% of cycle)."""
        phi = self._cell_phase(cell_idx)
        if phi <= 0.65:
            return 0.0
        return float((phi - 0.65) / 0.35)

    def _birth_length(self, cell_idx: int) -> float:
        """Newborn rod length in world pixels."""
        sf = float(self.size_factor[cell_idx]) if cell_idx < len(self.size_factor) else 1.0
        return self._BASE_BIRTH_LENGTH * sf

    def _cell_size_world(self, cell_idx: int | None = None) -> tuple[float, float]:
        """Smooth continuous rod (length, width) in world pixels (~µm)."""
        if cell_idx is None or cell_idx >= len(self.size_factor):
            return self._BASE_BIRTH_LENGTH * 1.4, self._BASE_WIDTH
        phi = self._cell_phase(cell_idx)
        # Smooth exponential elongation from L_birth -> 2.0 * L_birth over cycle
        length = self._birth_length(cell_idx) * (2.0 ** phi)
        if cell_idx < len(self._cold_elongation):
            length *= 1.0 + float(self._cold_elongation[cell_idx])
        width = self._BASE_WIDTH * float(self.width_factor[cell_idx])
        return float(length), float(width)

    def _cell_size_px(self, cell_idx=None):
        """Legacy helper: rod dimensions in internal pixels."""
        L_w, W_w = self._cell_size_world(cell_idx)
        s = self.internal_scale
        return max(2, int(round(L_w * s))), max(1, int(round(W_w * s)))

    def _is_filament(self, cell_idx: int) -> bool:
        """True if cell has cold-elongated into a curved filament."""
        if cell_idx >= len(self._cold_elongation):
            return False
        return bool(self._cold_elongation[cell_idx] > 1.5)

    # ── Vectorized 2D Hard-Rod Steric Packing (Agarose-Pad Microcolonies) ──

    def _relax_colony_sterics(
        self,
        dt: float = 1.0,
        iterations: int = 2,
        subset: np.ndarray | None = None,
    ) -> None:
        """Overdamped 2D spherocylinder (capsule) steric repulsion + alignment.

        Resolves overlaps between neighboring rods smoothly without jitter,
        producing authentic side-by-side palisade & snapping microcolonies.
        """
        if subset is None:
            idx = np.flatnonzero(self.alive & (self.colony_id >= 0))
        else:
            idx = np.asarray(subset, dtype=np.int32)
        n = len(idx)
        if n < 2:
            return

        # Precompute rod lengths, radii, and spine half-lengths
        phi = np.clip(
            1.0 - self.division_timer[idx] / np.maximum(self._cycle_duration[idx], 1e-6),
            0.0, 1.0,
        )
        cold = self._cold_elongation[idx]
        lengths = self._BASE_BIRTH_LENGTH * self.size_factor[idx] * (2.0 ** phi) * (1.0 + cold)
        radii = 0.5 * self._BASE_WIDTH * self.width_factor[idx]
        half_spine = np.maximum(0.0, 0.5 * lengths - radii)

        # Tiny aqueous gap (~0.14 um) preserves the bright phase-contrast cleft
        gap = 0.14
        max_reach = float(lengths.max()) + 2.0 * float(radii.max()) + 1.4
        cutoff2 = max_reach * max_reach

        # Smooth step gain scaled with dt (capped for stability at any dt)
        stiffness = min(0.48, 0.36 * min(1.0, max(0.2, dt)))
        rot_gain = min(0.28, 0.22 * min(1.0, max(0.2, dt)))
        cohesion = 0.018 * min(1.0, max(0.2, dt))

        px = self.x[idx].copy()
        py = self.y[idx].copy()
        th = self.theta[idx].copy()

        for _ in range(iterations):
            # Pairwise center distance cull (KD-tree for n > 120 -> O(n log n)!)
            if n > 120:
                tree = cKDTree(np.column_stack([px, py]))
                pairs = tree.query_pairs(max_reach, output_type="ndarray")
                if len(pairs) == 0:
                    break
                iu = pairs[:, 0]
                ju = pairs[:, 1]
            else:
                dx_c = px[None, :] - px[:, None]
                dy_c = py[None, :] - py[:, None]
                d2_c = dx_c * dx_c + dy_c * dy_c
                iu, ju = np.where((d2_c < cutoff2) & (np.triu(np.ones((n, n), dtype=bool), k=1)))
                if len(iu) == 0:
                    break

            # Segment endpoints for pairs (iu, ju):
            # P_i(s) = p_i + s * u_i, s in [-h_i, +h_i]
            # P_j(t) = p_j + t * u_j, t in [-h_j, +h_j]
            uxi, uyi = np.cos(th[iu]), np.sin(th[iu])
            uxj, uyj = np.cos(th[ju]), np.sin(th[ju])
            hi = half_spine[iu]
            hj = half_spine[ju]

            rx = px[iu] - px[ju]
            ry = py[iu] - py[ju]

            # Exact closest-point parameters (s, t) on two 2D line segments
            b = uxi * uxj + uyi * uyj           # u_i . u_j
            d = uxi * rx + uyi * ry             # u_i . r
            e = uxj * rx + uyj * ry             # u_j . r
            denom = 1.0 - b * b

            # Unclamped solution where segments aren't nearly parallel
            non_par = denom > 1e-4
            s = np.where(non_par, (b * e - d) / np.where(non_par, denom, 1.0), 0.0)
            t = np.where(non_par, (e - b * d) / np.where(non_par, denom, 1.0), 0.0)

            # Clamp s to [-hi, hi], recompute optimal t, clamp t, recompute optimal s
            s = np.clip(s, -hi, hi)
            t = np.clip(e + b * s, -hj, hj)
            s = np.clip(b * t - d, -hi, hi)

            # Closest-point vector from j to i
            cix = px[iu] + s * uxi
            ciy = py[iu] + s * uyi
            cjx = px[ju] + t * uxj
            cjy = py[ju] + t * uyj

            ddx = cix - cjx
            ddy = ciy - cjy
            dist = np.hypot(ddx, ddy)
            min_d = radii[iu] + radii[ju] + gap
            ov = min_d - dist
            hit = ov > 0.0
            if not np.any(hit):
                break

            iu_h = iu[hit]
            ju_h = ju[hit]
            ov_h = ov[hit]
            dist_h = dist[hit]
            # Unit push vector from j -> i (handle exact coincidence smoothly)
            safe = dist_h > 1e-5
            nx = np.where(safe, ddx[hit] / np.where(safe, dist_h, 1.0), np.cos(th[iu_h] + 1.5708))
            ny = np.where(safe, ddy[hit] / np.where(safe, dist_h, 1.0), np.sin(th[iu_h] + 1.5708))

            # Translational displacement (capped to prevent big jumps)
            push = np.minimum(stiffness * ov_h, 0.45)
            fx = push * nx
            fy = push * ny

            acc_x = np.zeros(n, dtype=np.float64)
            acc_y = np.zeros(n, dtype=np.float64)
            np.add.at(acc_x, iu_h, fx)
            np.add.at(acc_y, iu_h, fy)
            np.add.at(acc_x, ju_h, -fx)
            np.add.at(acc_y, ju_h, -fy)

            # Gentle short-range capillary cohesion keeps microcolonies compact & rounded
            near = (ov <= 0.0) & (dist < min_d + 1.1) & (dist > 1e-4)
            if np.any(near):
                iu_n = iu[near]
                ju_n = ju[near]
                d_n = dist[near]
                pull = cohesion * (1.0 - (d_n - min_d[near]) / 1.1)
                px_n = pull * (ddx[near] / d_n)
                py_n = pull * (ddy[near] / d_n)
                np.add.at(acc_x, iu_n, -px_n)
                np.add.at(acc_y, iu_n, -py_n)
                np.add.at(acc_x, ju_n, px_n)
                np.add.at(acc_y, ju_n, py_n)

            # Rotational torque from off-center contact (creates nematic alignment & buckling!)
            s_h = s[hit]
            t_h = t[hit]
            uxi_h, uyi_h = uxi[hit], uyi[hit]
            uxj_h, uyj_h = uxj[hit], uyj[hit]
            tau_i = s_h * (uxi_h * ny - uyi_h * nx) * ov_h
            tau_j = t_h * (uxj_h * (-ny) - uyj_h * (-nx)) * ov_h
            # End-to-end compression buckling: when two nearly collinear rods push tip-to-tip,
            # give a subtle consistent buckling torque so chains fold into rounded multi-domain rafts
            collinear = np.abs(uxi_h * uxj_h + uyi_h * uyj_h) > 0.88
            tip_push = (np.abs(s_h) > 0.6 * hi[hit]) & (np.abs(t_h) > 0.6 * hj[hit])
            buckle_mask = collinear & tip_push
            if np.any(buckle_mask):
                sign_b = np.where((iu_h + ju_h) % 2 == 0, 1.0, -1.0)
                tau_i = np.where(buckle_mask, tau_i + 0.35 * sign_b * ov_h, tau_i)
                tau_j = np.where(buckle_mask, tau_j - 0.35 * sign_b * ov_h, tau_j)

            inv_I_i = 1.0 / np.maximum(0.8, 0.11 * lengths[iu_h] ** 2)
            inv_I_j = 1.0 / np.maximum(0.8, 0.11 * lengths[ju_h] ** 2)
            acc_th = np.zeros(n, dtype=np.float64)
            np.add.at(acc_th, iu_h, np.clip(rot_gain * tau_i * inv_I_i, -0.10, 0.10))
            np.add.at(acc_th, ju_h, np.clip(rot_gain * tau_j * inv_I_j, -0.10, 0.10))

            px += np.clip(acc_x, -0.8, 0.8)
            py += np.clip(acc_y, -0.8, 0.8)
            th += np.clip(acc_th, -0.15, 0.15)

        if self.chemostat_mode and getattr(self, "_well_boundary", None) is None:
            pad = self._washout_margin + 6.0
            self.x[idx] = np.clip(px, -pad, self.width + pad)
            self.y[idx] = np.clip(py, -pad, self.height + pad)
        else:
            self.x[idx] = np.clip(px, 2.0, self.width - 2.0)
            self.y[idx] = np.clip(py, 2.0, self.height - 2.0)
        self.theta[idx] = th

    # ── Dynamics ──

    def step(self, dt: float = 1.0):
        """Advance bacteria motility, smooth growth, steric packing & division."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt

        speed_factor = self._temp_speed_factor()
        growth_factor = self._temp_growth_factor()

        # Cold-induced filamentation below 10°C
        temp = self._get_temperature()
        if temp < 10.0:
            rate = 0.05 * dt * (10.0 - temp) / 6.0
            if self.alive.any() and len(self._cold_elongation) == len(self.alive):
                self._cold_elongation[self.alive] = np.minimum(
                    self._cold_elongation[self.alive] + rate, 5.0
                )

        # Z-drift accumulation
        self._accumulate_z_drift(dt)

        alive = self.alive
        n = len(self.x)
        if n == 0:
            self._time += dt
            return

        # ── Run-and-tumble motility ──
        running = alive & self.is_running
        tumbling = alive & ~self.is_running

        if self.colony_mode:
            stuck = alive & (self.colony_id >= 0)
            if stuck.any():
                # Gentle sub-pixel thermal micro-jiggle scaled by sqrt(dt)
                n_stuck = int(stuck.sum())
                jitter = 0.04 * np.sqrt(max(dt, 0.01))
                self.x[stuck] += self.rng.normal(0.0, jitter, n_stuck)
                self.y[stuck] += self.rng.normal(0.0, jitter, n_stuck)
                self.theta[stuck] += self.rng.normal(0.0, 0.008 * np.sqrt(max(dt, 0.01)), n_stuck)
            running = running & (self.colony_id < 0)
            tumbling = tumbling & (self.colony_id < 0)

        if running.any():
            effective_speed = self.run_speed * speed_factor
            if (self._phototaxis_enabled and self._slm_mask is not None
                    and np.any(self._slm_mask)):
                run_idx = np.where(running)[0]
                per_cell_speed = np.full(len(self.x), effective_speed)
                for i in run_idx:
                    xi = int(np.clip(self.x[i], 0, self.width - 1))
                    yi = int(np.clip(self.y[i], 0, self.height - 1))
                    if self._slm_mask[yi, xi]:
                        per_cell_speed[i] *= self._phototaxis_speed_factor
                self.x[running] += per_cell_speed[running] * np.cos(self.theta[running]) * dt
                self.y[running] += per_cell_speed[running] * np.sin(self.theta[running]) * dt
            else:
                self.x[running] += effective_speed * np.cos(self.theta[running]) * dt
                self.y[running] += effective_speed * np.sin(self.theta[running]) * dt
            self.run_timer[running] -= dt

        # Chemotaxis
        if self.chemotaxis_strength > 0 and self._attractant.max() > 0.01:
            if self.chemotaxis_mode == "brw":
                alive_idx = np.where(alive)[0]
                for i in alive_idx:
                    ix = int(np.clip(self.x[i], 0, self.width - 1))
                    iy = int(np.clip(self.y[i], 0, self.height - 1))
                    curr_conc = self._attractant[iy, ix]
                    dconc = curr_conc - self._prev_conc[i]
                    self._prev_conc[i] = curr_conc
                    if self.is_running[i] and dconc > 0:
                        bonus = min(self.chemotaxis_strength * dconc, 2.0)
                        self.run_timer[i] += bonus * dt
                    elif self.is_running[i] and dconc < 0:
                        penalty = min(self.chemotaxis_strength * abs(dconc), 1.0)
                        self.run_timer[i] -= penalty * dt
            else:
                grad_y, grad_x = np.gradient(self._attractant)
                alive_idx = np.where(alive)[0]
                for i in alive_idx:
                    ix = int(np.clip(self.x[i], 0, self.width - 1))
                    iy = int(np.clip(self.y[i], 0, self.height - 1))
                    self.x[i] += self.chemotaxis_strength * grad_x[iy, ix] * dt
                    self.y[i] += self.chemotaxis_strength * grad_y[iy, ix] * dt

        # Tumble onset
        tumble_start = running & (self.run_timer <= 0)
        if tumble_start.any():
            count = int(tumble_start.sum())
            self.is_running[tumble_start] = False
            self.tumble_timer[tumble_start] = self.rng.exponential(
                self.mean_tumble_duration, count
            )

        # Run onset after tumble
        if tumbling.any():
            self.tumble_timer[tumbling] -= dt
        run_start = tumbling & (self.tumble_timer <= 0)
        if run_start.any():
            count = int(run_start.sum())
            self.is_running[run_start] = True
            self.theta[run_start] = self.rng.uniform(0, 2 * np.pi, count)
            self.run_timer[run_start] = self.rng.exponential(
                self.mean_run_duration, count
            )

        # ── Boundary handling (open-boundary microfluidic outflow when chemostat active) ──
        wb = getattr(self, "_well_boundary", None)
        washed_mask = np.zeros(len(self.x), dtype=bool)
        if wb is not None:
            nx_a, ny_a, th_a, _ = wb.reflect_headings(
                self.x[alive], self.y[alive], self.theta[alive], margin=6.0
            )
            self.x[alive] = np.clip(nx_a, 1.0, self.width - 1.0)
            self.y[alive] = np.clip(ny_a, 1.0, self.height - 1.0)
            self.theta[alive] = th_a
        elif self.boundary_mode == "periodic":
            self.x[alive] = self.x[alive] % self.width
            self.y[alive] = self.y[alive] % self.height
        else:
            mask_lo_x = alive & (self.x < 0)
            mask_hi_x = alive & (self.x >= self.width)
            mask_lo_y = alive & (self.y < 0)
            mask_hi_y = alive & (self.y >= self.height)
            at_edge = mask_lo_x | mask_hi_x | mask_lo_y | mask_hi_y

            n_alive_now = int(alive.sum())
            if self.chemostat_mode and (not self.colony_mode) and at_edge.any():
                target = float(self._chemostat_target)
                outflow_p = float(np.clip((n_alive_now - 0.72 * target) / (0.35 * target), 0.0, 1.0))
                if outflow_p > 0.0:
                    edge_idx = np.flatnonzero(at_edge)
                    wash_hits = self.rng.random(len(edge_idx)) < outflow_p
                    if np.any(wash_hits):
                        washed_mask[edge_idx[wash_hits]] = True

            reflect_lo_x = mask_lo_x & ~washed_mask
            reflect_hi_x = mask_hi_x & ~washed_mask
            reflect_lo_y = mask_lo_y & ~washed_mask
            reflect_hi_y = mask_hi_y & ~washed_mask
            if self.colony_mode and self.chemostat_mode:
                # In colony mode, let steric expansion carry outer cells past edge to washout
                pass
            else:
                self.x[reflect_lo_x] = -self.x[reflect_lo_x]
                self.x[reflect_hi_x] = 2 * self.width - self.x[reflect_hi_x] - 1
                self.y[reflect_lo_y] = -self.y[reflect_lo_y]
                self.y[reflect_hi_y] = 2 * self.height - self.y[reflect_hi_y] - 1
                keep_alive = alive & ~washed_mask
                self.x[keep_alive] = np.clip(self.x[keep_alive], 0.0, self.width - 1.0)
                self.y[keep_alive] = np.clip(self.y[keep_alive], 0.0, self.height - 1.0)
                self.theta[reflect_lo_x | reflect_hi_x] = np.pi - self.theta[reflect_lo_x | reflect_hi_x]
                self.theta[reflect_lo_y | reflect_hi_y] = -self.theta[reflect_lo_y | reflect_hi_y]

        if np.any(washed_mask):
            self._remove_cells(~washed_mask)
            alive = self.alive

        # ── Colony adhesion ──
        if self.colony_mode:
            self._detect_colonies()

        # ── Smooth cell division (rate scaled by temperature & local crowding) ──
        n_alive = int(alive.sum())
        if n_alive < self.max_cells and growth_factor > 0:
            # In open-boundary chemostat mode, interior cells keep dividing vigorously
            # while peripheral outflow balances population size.
            if self.chemostat_mode:
                cap_factor = max(0.55, 1.0 - 0.45 * (n_alive / float(self.max_cells)) ** 2)
            else:
                cap_factor = max(0.08, 1.0 - (n_alive / float(self.max_cells)) ** 2)
            if self.colony_mode and n_alive > 24:
                a_idx = np.flatnonzero(alive)
                if n_alive > 120:
                    tree_g = cKDTree(np.column_stack([self.x[a_idx], self.y[a_idx]]))
                    nbrs = tree_g.query_ball_point(
                        np.column_stack([self.x[a_idx], self.y[a_idx]]),
                        r=6.0, return_length=True,
                    ) - 1
                else:
                    dx_g = self.x[a_idx][:, None] - self.x[a_idx][None, :]
                    dy_g = self.y[a_idx][:, None] - self.y[a_idx][None, :]
                    nbrs = np.sum((dx_g * dx_g + dy_g * dy_g) < 36.0, axis=1) - 1
                crowd_scale = np.clip(1.0 / (1.0 + 0.08 * np.maximum(nbrs - 3, 0)), 0.40, 1.0)
                self.division_timer[a_idx] -= dt * growth_factor * cap_factor * crowd_scale
            else:
                self.division_timer[alive] -= dt * growth_factor * cap_factor
            dividing_idx = np.where(alive & (self.division_timer <= 0))[0]
            for i in dividing_idx:
                if len(self._antibiotic_disks) > 0:
                    ix = int(np.clip(self.x[i], 0, self.width - 1))
                    iy = int(np.clip(self.y[i], 0, self.height - 1))
                    if self._kill_zone[iy, ix] > 0.3:
                        new_dur = float(np.clip(
                            self.rng.normal(self.division_time, 0.15 * self.division_time),
                            0.55 * self.division_time, 1.65 * self.division_time,
                        ))
                        self._cycle_duration[i] = new_dur
                        self.division_timer[i] = new_dur
                        continue
                self._divide(i)

        # ── Steric rod-rod packing in colony mode ──
        if self.colony_mode:
            self._relax_colony_sterics(dt=dt, iterations=3)

        # ── Open-boundary microfluidic chemostat outflow & steady-state washout ──
        if self.chemostat_mode and growth_factor > 0:
            self._apply_chemostat_outflow(dt)

        # ── Antibiotic killing ──
        if len(self._antibiotic_disks) > 0:
            alive_idx = np.where(self.alive)[0]
            for i in alive_idx:
                ix = int(np.clip(self.x[i], 0, self.width - 1))
                iy = int(np.clip(self.y[i], 0, self.height - 1))
                kill_prob = self._kill_zone[iy, ix] * dt * 0.5
                if kill_prob > 0 and self.rng.random() < kill_prob:
                    self.alive[i] = False

        # ── SLM attractant injection ──
        if self._stim_mask is not None and np.any(self._stim_mask):
            self._attractant[self._stim_mask > 0] += self.slm_injection_rate * dt
            self._attractant = cv2.GaussianBlur(self._attractant, (0, 0), 5.0)
            self._attractant *= (1.0 - 0.02 * dt)

        # ── Continuous attractant sources ──
        if self._attractant_sources:
            self._emit_attractant(dt)

        # ── GFP expression dynamics ──
        if self._gfp_induced:
            alive_mask = self.alive
            self.gfp_expression[alive_mask] += self._gfp_induction_rate * dt
            if self._gfp_decay_rate > 0:
                self.gfp_expression[alive_mask] -= (
                    self._gfp_decay_rate * self.gfp_expression[alive_mask] * dt
                )
            if self._gfp_basal_expression > 0:
                below = self.gfp_expression[alive_mask] < self._gfp_basal_expression
                self.gfp_expression[alive_mask] = np.where(
                    below,
                    np.minimum(
                        self.gfp_expression[alive_mask] + 0.002 * dt,
                        self._gfp_basal_expression,
                    ),
                    self.gfp_expression[alive_mask],
                )
            np.clip(self.gfp_expression, 0, self._gfp_max_expression, out=self.gfp_expression)
        elif self._gfp_basal_expression > 0:
            alive_mask = self.alive
            self.gfp_expression[alive_mask] = np.minimum(
                self.gfp_expression[alive_mask] + 0.002 * dt,
                self._gfp_basal_expression,
            )

        self._time += dt

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step."""
        self.step(dt)

    def _detect_colonies(self):
        """Assign planktonic cells within adhesion_radius to colonies."""
        alive_idx = np.where(self.alive)[0]
        if len(alive_idx) < 2:
            return
        plank = alive_idx[self.colony_id[alive_idx] < 0]
        if len(plank) == 0:
            return
        ax = self.x[alive_idx]
        ay = self.y[alive_idx]
        r2 = self.adhesion_radius * self.adhesion_radius
        for i in plank:
            if self.colony_id[i] >= 0:
                continue
            d2 = (ax - self.x[i]) ** 2 + (ay - self.y[i]) ** 2
            hits = alive_idx[(d2 < r2) & (alive_idx != i)]
            if len(hits) > 0:
                j = int(hits[0])
                if self.colony_id[j] >= 0:
                    self.colony_id[i] = self.colony_id[j]
                else:
                    cid = self._next_colony_id
                    self._next_colony_id += 1
                    self.colony_id[i] = cid
                    self.colony_id[j] = cid

    def get_colony_stats(self) -> dict:
        """Get colony statistics for ground truth."""
        alive_mask = self.alive
        alive_colony = self.colony_id[alive_mask]
        planktonic = int((alive_colony < 0).sum())
        colony_cells = alive_colony[alive_colony >= 0]
        if len(colony_cells) == 0:
            return {
                "n_colonies": 0, "n_planktonic": planktonic,
                "n_colony_cells": 0, "colony_sizes": [],
            }
        unique_ids, counts = np.unique(colony_cells, return_counts=True)
        return {
            "n_colonies": len(unique_ids),
            "n_planktonic": planktonic,
            "n_colony_cells": int(colony_cells.shape[0]),
            "colony_sizes": sorted(counts.tolist(), reverse=True),
        }

    def _remove_cells(self, keep_mask: np.ndarray) -> None:
        """Compact all per-cell arrays to drop washed-out cells cleanly."""
        n_drop = int(np.count_nonzero(~keep_mask))
        if n_drop <= 0:
            return
        self.x = self.x[keep_mask]
        self.y = self.y[keep_mask]
        self.theta = self.theta[keep_mask]
        self.is_running = self.is_running[keep_mask]
        self.run_timer = self.run_timer[keep_mask]
        self.tumble_timer = self.tumble_timer[keep_mask]
        self._cycle_duration = self._cycle_duration[keep_mask]
        self.division_timer = self.division_timer[keep_mask]
        self.alive = self.alive[keep_mask]
        self._prev_conc = self._prev_conc[keep_mask]
        self.size_factor = self.size_factor[keep_mask]
        self.width_factor = self.width_factor[keep_mask]
        self._cell_curvature = self._cell_curvature[keep_mask]
        self._phase_density = self._phase_density[keep_mask]
        self._gfp_cell_factor = self._gfp_cell_factor[keep_mask]
        self._dapi_cell_factor = self._dapi_cell_factor[keep_mask]
        self._dapi_lobe_jitter = self._dapi_lobe_jitter[keep_mask]
        self._cold_elongation = self._cold_elongation[keep_mask]
        self._filament_curvature = self._filament_curvature[keep_mask]
        self.gfp_expression = self.gfp_expression[keep_mask]
        self.colony_id = self.colony_id[keep_mask]
        self._total_washed_out += n_drop

    def _apply_chemostat_outflow(self, dt: float) -> None:
        """Smooth open-boundary microfluidic outflow keeping steady-state density."""
        n_total = len(self.x)
        if n_total == 0:
            return
        alive_idx = np.flatnonzero(self.alive)
        n_alive = len(alive_idx)
        if n_alive == 0:
            return

        wb = getattr(self, "_well_boundary", None)
        target = float(self._chemostat_target)
        wash = np.zeros(n_total, dtype=bool)

        if wb is None:
            # 1. Any cell pushed beyond the outer world washout margin exits immediately
            m = self._washout_margin
            outside_world = (
                (self.x[alive_idx] < -m)
                | (self.x[alive_idx] > self.width + m)
                | (self.y[alive_idx] < -m)
                | (self.y[alive_idx] > self.height + m)
            )
            if np.any(outside_world):
                wash[alive_idx[outside_world]] = True

            # 2. When population exceeds chemostat target, gentle peripheral laminar flow
            # carries outermost rim cells away while interior colonies keep dividing!
            if n_alive > target:
                excess = (n_alive - target) / max(target, 1.0)
                cx_w = self.width * 0.5
                cy_w = self.height * 0.5
                dx = self.x[alive_idx] - cx_w
                dy = self.y[alive_idx] - cy_w
                dist = np.hypot(dx, dy)

                if self.colony_mode:
                    # Microfluidic growth-trap perimeter: outermost ~15% rim cells
                    # smoothly drift outward under laminar shear and wash out
                    q_cut = max(70.0, 100.0 * (target / float(n_alive)))
                    r_rim = float(np.percentile(dist, min(96.0, q_cut)))
                    rim = (dist >= r_rim) & (~outside_world)
                    if np.any(rim):
                        rim_idx = alive_idx[rim]
                        inv_d = 1.0 / np.maximum(dist[rim], 1e-4)
                        drift = min(2.8, (0.45 + 2.2 * excess) * dt)
                        self.x[rim_idx] += dx[rim] * inv_d * drift
                        self.y[rim_idx] += dy[rim] * inv_d * drift
                        # Cells swept past trap outflow boundary wash into flow channel
                        r_exit = max(r_rim + 4.5, 36.0)
                        new_dist = np.hypot(self.x[rim_idx] - cx_w, self.y[rim_idx] - cy_w)
                        p_wash = np.clip((new_dist - r_rim) / max(r_exit - r_rim, 2.0), 0.0, 1.0) * min(0.85, (0.28 + 0.90 * excess) * min(dt, 1.5))
                        wash[rim_idx[self.rng.random(len(rim_idx)) < p_wash]] = True
                else:
                    # Planktonic chemostat: smooth radial laminar outflow in outer periphery
                    # keeps steady-state density near target even at 37C rapid doubling!
                    d_edge = np.minimum(
                        np.minimum(self.x[alive_idx], self.width - self.x[alive_idx]),
                        np.minimum(self.y[alive_idx], self.height - self.y[alive_idx]),
                    )
                    periph_band = 0.34 * min(self.width, self.height)
                    in_band = (d_edge < periph_band) & (~outside_world)
                    if np.any(in_band):
                        b_idx = alive_idx[in_band]
                        inv_d = 1.0 / np.maximum(dist[in_band], 1e-4)
                        band_w = 1.0 - d_edge[in_band] / periph_band
                        drift = np.minimum(9.0, (1.5 + 5.5 * excess) * band_w * dt)
                        self.x[b_idx] += dx[in_band] * inv_d * drift
                        self.y[b_idx] += dy[in_band] * inv_d * drift
                        exited = (
                            (self.x[b_idx] < 4.0)
                            | (self.x[b_idx] > self.width - 4.0)
                            | (self.y[b_idx] < 4.0)
                            | (self.y[b_idx] > self.height - 4.0)
                        )
                        if np.any(exited):
                            wash[b_idx[exited]] = True
                    # Smooth dilution washout of peripheral cells near outer border if still above target
                    rem_alive = int(np.count_nonzero(self.alive & ~wash))
                    if rem_alive > target * 1.05:
                        rem_idx = np.flatnonzero(self.alive & ~wash)
                        d_edge_rem = np.minimum(
                            np.minimum(self.x[rem_idx], self.width - self.x[rem_idx]),
                            np.minimum(self.y[rem_idx], self.height - self.y[rem_idx]),
                        )
                        order = rem_idx[np.argsort(d_edge_rem)]
                        n_drop = min(len(order) // 3, max(1, int(np.ceil((rem_alive - target) * 0.45))))
                        wash[order[:n_drop]] = True
        else:
            # Inside a confined physical well: keep all cells strictly inside well SDF,
            # and gently dilute oldest peripheral cells near the wall only near cap
            well_target = min(float(self.max_cells) * 0.85, target * 2.2)
            if n_alive > well_target:
                excess = (n_alive - well_target) / max(well_target, 1.0)
                sdf, _, _ = wb.sdf_and_normal(self.x[alive_idx], self.y[alive_idx])
                order = np.argsort(-sdf)  # closest to well wall first
                n_drop = min(len(order) // 4, max(1, int(np.ceil(excess * n_alive * 0.35))))
                wash[alive_idx[order[:n_drop]]] = True

        if np.any(wash):
            self._remove_cells(~wash)

    def _divide(self, i: int):
        """Seamlessly split parent rod i into two aligned daughter rods in place.

        Before division: single rod of length 2*L_birth centered at (x, y).
        After division: two newborn rods of length L_birth centered at
        (x - 0.5*L_birth*u, y - 0.5*L_birth*u) and (x + 0.5*L_birth*u, ...).
        Zero geometric jump or popping!
        """
        if int(self.alive.sum()) >= self.max_cells:
            # Reset timer even if at hard safety ceiling
            new_dur = float(np.clip(
                self.rng.normal(self.division_time, 0.15 * self.division_time),
                0.55 * self.division_time, 1.65 * self.division_time,
            ))
            self._cycle_duration[i] = new_dur
            self.division_timer[i] = new_dur
            return
        self._total_divisions += 1

        angle = float(self.theta[i])
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        l_birth = self._birth_length(i)
        half_sep = 0.5 * l_birth

        cx_old = float(self.x[i])
        cy_old = float(self.y[i])

        # Parent becomes left daughter; new cell becomes right daughter
        px_d = float(np.clip(cx_old - half_sep * cos_a, 1.0, self.width - 1.0))
        py_d = float(np.clip(cy_old - half_sep * sin_a, 1.0, self.height - 1.0))
        nx = float(np.clip(cx_old + half_sep * cos_a, 1.0, self.width - 1.0))
        ny = float(np.clip(cy_old + half_sep * sin_a, 1.0, self.height - 1.0))
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            px_d, py_d, _, _, _ = wb.confine_points(px_d, py_d, margin=6.0)
            nx, ny, _, _, _ = wb.confine_points(nx, ny, margin=6.0)
            px_d, py_d, nx, ny = float(px_d), float(py_d), float(nx), float(ny)
        self.x[i] = px_d
        self.y[i] = py_d

        # Realistic post-division snapping angle (buckling seed for rounded multi-domain colonies)
        if self.colony_mode:
            snap = float(self.rng.normal(0.0, 0.12))
            self.theta[i] = angle + snap
            d_theta = angle - snap + float(self.rng.normal(0.0, 0.08))
        else:
            d_theta = angle + float(self.rng.normal(0.0, 0.25))

        # New cycle durations (reset parent + assign daughter cleanly to phi=0)
        p_dur = float(np.clip(
            self.rng.normal(self.division_time, 0.15 * self.division_time),
            0.55 * self.division_time, 1.65 * self.division_time,
        ))
        d_dur = float(np.clip(
            self.rng.normal(self.division_time, 0.15 * self.division_time),
            0.55 * self.division_time, 1.65 * self.division_time,
        ))
        self._cycle_duration[i] = p_dur
        self.division_timer[i] = p_dur

        # Append daughter state
        self.x = np.append(self.x, nx)
        self.y = np.append(self.y, ny)
        self.theta = np.append(self.theta, d_theta)
        self.is_running = np.append(self.is_running, not self.colony_mode)
        self.run_timer = np.append(self.run_timer, self.rng.exponential(self.mean_run_duration))
        self.tumble_timer = np.append(self.tumble_timer, 0.0)
        self._cycle_duration = np.append(self._cycle_duration, d_dur)
        self.division_timer = np.append(self.division_timer, d_dur)
        self.alive = np.append(self.alive, True)
        self._prev_conc = np.append(self._prev_conc, 0.0)

        # Inherit morphology with gentle biological drift
        self.size_factor = np.append(
            self.size_factor,
            np.clip(self.size_factor[i] + self.rng.normal(0, 0.04), 0.72, 1.35),
        )
        self.width_factor = np.append(
            self.width_factor,
            np.clip(self.width_factor[i] + self.rng.normal(0, 0.025), 0.80, 1.22),
        )
        self._cell_curvature = np.append(
            self._cell_curvature,
            np.clip(self._cell_curvature[i] * 0.55 + self.rng.normal(0, 0.055), -0.18, 0.18),
        )
        p_den = float(self._phase_density[i]) if i < len(self._phase_density) else 1.0
        self._phase_density = np.append(
            self._phase_density,
            float(np.clip(0.65 * p_den + 0.35 * 1.0 + self.rng.normal(0.0, 0.065), 0.74, 1.22)),
        )

        # Clonal GFP heterogeneity inheritance
        d_gfp_f = float(np.clip(
            self._gfp_cell_factor[i] * np.exp(self.rng.normal(0.0, 0.12)),
            0.46, 1.62,
        ))
        self._gfp_cell_factor = np.append(self._gfp_cell_factor, d_gfp_f)

        # DAPI variation & lobe jitter
        d_dapi_f = float(np.clip(
            self._dapi_cell_factor[i] * np.exp(self.rng.normal(0.0, 0.08)),
            0.74, 1.32,
        ))
        self._dapi_cell_factor = np.append(self._dapi_cell_factor, d_dapi_f)
        self._dapi_lobe_jitter = np.append(self._dapi_lobe_jitter, self.rng.uniform(-1.0, 1.0))

        # Inherit induced GFP expression
        parent_expr = self.gfp_expression[i]
        daughter_expr = parent_expr * self.rng.uniform(0.45, 0.55)
        self.gfp_expression[i] = min(parent_expr - daughter_expr + parent_expr * 0.5,
                                     self._gfp_max_expression)
        self.gfp_expression = np.append(self.gfp_expression, daughter_expr)

        # Reset cold elongation on division
        self._cold_elongation[i] = 0.0
        self._cold_elongation = np.append(self._cold_elongation, 0.0)

        # Inherit filament curvature
        parent_curv = self._filament_curvature[i]
        if self.rng.random() < 0.3:
            new_curv = -parent_curv + self.rng.normal(0, 0.05)
        else:
            new_curv = parent_curv + self.rng.normal(0, 0.05)
        self._filament_curvature = np.append(
            self._filament_curvature, float(np.clip(new_curv, -0.35, 0.35))
        )

        # Colony membership
        if self.colony_mode:
            if self.colony_id[i] >= 0:
                self.colony_id = np.append(self.colony_id, self.colony_id[i])
            else:
                cid = self._next_colony_id
                self._next_colony_id += 1
                self.colony_id[i] = cid
                self.colony_id = np.append(self.colony_id, cid)
        else:
            self.colony_id = np.append(self.colony_id, -1)

    # ── Viewport Geometry & Fast Rendering ──

    def _viewport_transform(self) -> tuple[float, float, float, int, int]:
        """Return (ox, oy, scale, out_h, out_w) mapping world coords to viewport px."""
        out_w = int(self.viewport_width)
        out_h = int(self.viewport_height)
        fov_world = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        scale = out_w / fov_world
        fov_h = out_h / scale

        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w / 2.0
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h / 2.0
        ox = cx_world - fov_world / 2.0
        oy = cy_world - fov_h / 2.0
        return ox, oy, scale, out_h, out_w

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        ox, oy, scale, h, w = self._viewport_transform()
        return self._renderer.render_transmitted_fields(self, ox, oy, scale, (h, w))

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS read noise."""
        raw = self._render_viewport(mode_id).astype(np.float32, copy=False)
        if mode_id == 1:
            return np.maximum(raw - np.float32(self._renderer.GFP_BG), np.float32(0.0))
        if mode_id == 2 and not self._attractant_channel_active:
            return np.maximum(raw - np.float32(self._renderer.DAPI_BG), np.float32(0.0))
        return raw

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Render the active channel directly into viewport float32 (H, W)."""
        ox, oy, scale, h, w = self._viewport_transform()
        if mode == 0:
            return self._renderer.render_phase(self, ox, oy, scale, (h, w))
        elif mode == 1:
            return self._renderer.render_gfp(self, ox, oy, scale, (h, w))
        elif mode == 2:
            if self._attractant_channel_active:
                return self._renderer.render_attractant(self, ox, oy, scale, (h, w))
            return self._renderer.render_dapi(self, ox, oy, scale, (h, w))
        return self._renderer.render_phase(self, ox, oy, scale, (h, w))

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """SimBase contract: render full-world BGR uint8 (used for extra channels / fallback)."""
        if mode in self._extra_channels:
            ch = self._extra_channels[mode]
            if "render" in ch and callable(ch["render"]):
                return ch["render"]()
            return ch["image"]
        h, w = self._ih, self._iw
        scale = float(self.internal_scale)
        if mode == 0:
            gray = self._renderer.render_phase(self, 0.0, 0.0, scale, (h, w))
        elif mode == 1:
            gray = self._renderer.render_gfp(self, 0.0, 0.0, scale, (h, w))
        elif mode == 2:
            if self._attractant_channel_active:
                gray = self._renderer.render_attractant(self, 0.0, 0.0, scale, (h, w))
            else:
                gray = self._renderer.render_dapi(self, 0.0, 0.0, scale, (h, w))
        else:
            gray = self._renderer.render_phase(self, 0.0, 0.0, scale, (h, w))
        u8 = np.clip(gray, 0, 255).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    # ── Optical Defocus, Exposure, Vignette & sCMOS Sensor Pipeline ──

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Smooth physically continuous Z-focus defocus blur using pyramid blur."""
        dz = abs(float(self.focal_plane - self.tissue_z))
        if dz < 1e-4:
            return img
        half_dof = max(0.2, float(self._dof) * 0.5)
        blur_scale = float(self._blur_scale_table.get(self.current_objectiv, 0.5))
        # Smooth hyperbolic depth-of-field transition (no abrupt deadzone kink)
        sigma = blur_scale * (np.sqrt(dz * dz + (0.45 * half_dof) ** 2) - 0.45 * half_dof)
        sigma = float(min(sigma, 28.0))
        if sigma < 0.25:
            return img
        if img.dtype != np.float32:
            return fast_blur(img.astype(np.float32), sigma).astype(img.dtype)
        return fast_blur(img, sigma)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear exposure & intensity scaling: (exposure / 50.0) * intensity.

        No artificial 2.0 cap; intensity=0 yields a clean dark frame.
        """
        scale = (float(exposure) / 50.0) * float(intensity)
        if self.mode > 0:
            scale *= self._brightness_scale_for_active_fluorophore()
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _apply_channel_optics(
        self,
        viewport: np.ndarray,
        exposure: float,
        intensity: float,
    ) -> np.ndarray:
        """Apply PSF/AO/modality/bleach, off-center vignetting, linear exposure,
        and clean sCMOS shot + read noise directly on 2D float32 viewport."""
        f = viewport.astype(np.float32, copy=False)
        h, w = f.shape[:2]

        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") if hasattr(self, "state_devices") else None
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros((h, w), dtype=np.uint8)

        pipe = self._pipeline.get(self.mode)
        exposure_capped = min(float(exposure), modality.get("exposure_ceiling_ms", float("inf")))

        if pipe is not None:
            wl = self._active_wavelength_nm() if self.mode > 0 else 0.0
            zernike = self._active_zernike_coeffs()
            modality_mult = float(modality.get("psf_sigma_mult", 1.0))
            sted_sat = self._active_sted_saturation()
            if sted_sat > 0.0:
                from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
                modality_mult *= sted_psf_sigma_mult(sted_sat)

            base_sigma = float(pipe.psf_sigma) * modality_mult
            if any(abs(c) > 1e-9 for c in zernike):
                from virtual_microscope.pipeline.optical_pipeline import zernike_to_psf_params
                psf_params = zernike_to_psf_params(zernike, base_sigma)
                f = pipe._apply_psf(
                    np.clip(f, 0, 255).astype(np.uint8),
                    psf_params=psf_params,
                ).astype(np.float32)
            elif base_sigma > 0.20:
                f = fast_blur(f, base_sigma)

            if pipe.chromatic_cfg and wl > 0:
                f = pipe._apply_chromatic_lateral(
                    np.clip(f, 0, 255).astype(np.uint8), wl
                ).astype(np.float32)

            # Photobleaching (stateful when enabled)
            fluor = self._active_fluorophore()
            bleach_kx = float(fluor.bleach_kx) if fluor is not None else 1.0
            eff_bleach = float(pipe.photobleach_rate) * float(modality.get("bleach_rate_mult", 1.0)) * bleach_kx
            if eff_bleach > 0.0 and self.mode > 0:
                pipe._total_exposure += exposure_capped
                retention = float(np.exp(-eff_bleach * pipe._total_exposure))
                f = f * retention

            # Off-center vignetting
            vig_str = float(pipe.vignette_strength)
            if vig_str > 0.0:
                center = self._vignette_centers.get(self.mode, (0.0, 0.0))
                f = f * vignette_map((h, w), vig_str, center, clip=(0.45, 1.0))

        # Linear exposure & illumination intensity scaling
        scale_exp = (exposure_capped / 50.0) * max(0.0, float(intensity))
        if self.mode > 0:
            scale_exp *= self._brightness_scale_for_active_fluorophore()

        if scale_exp <= 0.0:
            # Dark frame when intensity=0 or exposure=0 (pure dark sCMOS read floor)
            rng = pipe.rng if pipe is not None else self._noise_rng
            dark = rng.normal(0.0, 0.35, (h, w)).astype(np.float32)
            return np.clip(dark, 0.0, 255.0).astype(np.uint8)

        f = f * scale_exp

        # Subtle sCMOS dark pedestal on fluorescence (never flat 0)
        if self.mode > 0:
            f = f + np.float32(2.8)

        # Clean sCMOS sensor noise (photon shot noise + subtle read noise)
        if pipe is not None and pipe.noise_cfg:
            photon_scale = float(pipe.noise_cfg.get("photon_scale", 0.0))
            read_std = float(pipe.noise_cfg.get("read_std", 0.0))
            if photon_scale > 0.0 or read_std > 0.0:
                # Longer exposures improve photon SNR (more photons collected)
                exp_factor = max(exposure_capped / 50.0, 0.15)
                var = np.full((h, w), read_std * read_std, dtype=np.float32)
                if photon_scale > 0.0:
                    var += np.maximum(f, 0.0) / (photon_scale * exp_factor)
                noise = pipe.rng.standard_normal((h, w), dtype=np.float32)
                f = f + noise * np.sqrt(var)

        # Photographic highlight shoulder on fluorescence prevents clipped 255 blowouts
        if self.mode > 0:
            over = np.maximum(f - np.float32(232.0), np.float32(0.0))
            f = np.minimum(f, np.float32(232.0)) + np.float32(19.0) * (
                np.float32(1.0) - np.exp(-over / np.float32(26.0))
            )

        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0,
                   **kwargs) -> np.ndarray:
        """Fast viewport-space capture preserving all SimBase device hooks."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        if self.mode in (0, 1, 2):
            viewport = self._render_viewport(self.mode)
        else:
            full = self._render_for_mode(self.mode)
            crop = self._crop_fov(full)
            if crop.ndim == 3:
                viewport = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            else:
                viewport = crop.astype(np.float32)

        viewport = self._apply_defocus(viewport)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)

        # LightSheet / SIM hooks expect integer [0, 255] or float [0, 1]; pass normalized if active
        if self.mode > 0 and hasattr(self, "state_devices"):
            if any(k in self.state_devices for k in ("LightSheetY", "LightSheetTiltX", "LightSheetTiltY")):
                viewport = self._apply_lightsheet_envelope(viewport / 255.0) * 255.0
            if "SIMPattern" in self.state_devices:
                viewport = self._apply_sim_pattern(viewport / 255.0) * 255.0

        return self._apply_channel_optics(viewport, exposure=exposure, intensity=intensity)

    def _handle_mask(self, mask) -> None:
        """Handle SLM mask for chemotaxis + phototaxis."""
        if np.any(mask):
            m = mask.astype(np.uint8)
            if m.shape[0] != self.height or m.shape[1] != self.width:
                m = cv2.resize(m, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            self._stim_mask = m
            if self._phototaxis_enabled:
                self._slm_mask = self._map_slm_to_world(mask)
        else:
            self._stim_mask = None
            self._slm_mask = None

    # ── Ground truth ──

    def get_ground_truth(self) -> dict:
        alive_mask = self.alive
        positions = np.column_stack([self.x[alive_mask], self.y[alive_mask]])
        gt = {
            "n_cells": int(alive_mask.sum()),
            "n_dead": int((~alive_mask).sum()),
            "positions": positions.tolist() if len(positions) > 0 else [],
            "mean_speed": round(float(self.run_speed), 1),
            "time": round(self._time, 2),
            "n_total_ever": int(len(self.x) + self._total_washed_out),
            "total_divisions": int(self._total_divisions),
            "total_washed_out": int(self._total_washed_out),
            "chemostat_mode": bool(self.chemostat_mode),
            "mean_size_factor": round(float(self.size_factor[alive_mask].mean()), 3) if alive_mask.any() else 1.0,
            "size_std": round(float(self.size_factor[alive_mask].std()), 3) if alive_mask.any() else 0.0,
        }
        if self._antibiotic_disks:
            gt["antibiotic_disks"] = [
                {"cx": cx, "cy": cy, "radius": r, "strength": s}
                for cx, cy, r, s in self._antibiotic_disks
            ]
            for disk_info in gt["antibiotic_disks"]:
                cx, cy = disk_info["cx"], disk_info["cy"]
                if alive_mask.sum() > 0:
                    dists = np.sqrt(
                        (self.x[alive_mask] - cx) ** 2 + (self.y[alive_mask] - cy) ** 2
                    )
                    disk_info["zoi_radius"] = round(float(np.min(dists)), 1)
                    disk_info["zoi_diameter"] = round(float(np.min(dists)) * 2, 1)
                else:
                    disk_info["zoi_radius"] = round(float(self.width / 2), 1)
                    disk_info["zoi_diameter"] = round(float(self.width), 1)
        if self.chemotaxis_strength > 0:
            gt["chemotaxis_strength"] = self.chemotaxis_strength
        if self._attractant_sources:
            gt["attractant_sources"] = [
                {"cx": cx, "cy": cy, "radius": r, "emission_rate": e}
                for cx, cy, r, e in self._attractant_sources
            ]
            gt["attractant_max"] = round(float(self._attractant.max()), 3)
        if self._gfp_induced or self._gfp_basal_expression > 0:
            gt["gfp"] = self.get_gfp_state()
        if self._phototaxis_enabled:
            gt["phototaxis_speed_factor"] = self._phototaxis_speed_factor
            gt["slm_active"] = self._slm_mask is not None and np.any(self._slm_mask)
            if gt["slm_active"] and alive_mask.any():
                n_in_light = 0
                for i in range(len(self.x)):
                    if not self.alive[i]:
                        continue
                    xi = int(np.clip(self.x[i], 0, self.width - 1))
                    yi = int(np.clip(self.y[i], 0, self.height - 1))
                    if self._slm_mask[yi, xi]:
                        n_in_light += 1
                gt["n_in_light"] = n_in_light

        return gt

    def get_cell_count(self) -> int:
        return int(self.alive.sum())
