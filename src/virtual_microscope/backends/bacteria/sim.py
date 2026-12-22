"""
BacteriaSim — E. coli motility, growth, and agarose-pad microcolony simulator.

Simulates rod-shaped bacteria with:
  - Run-and-tumble motility: gently curving runs, and tumbles during which the
    body turns through its new angle (see ``dynamics.py``)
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
from virtual_microscope.backends.bacteria import dynamics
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

    # Cells leave the sample by moving out of the world, never by vanishing in view.
    # The margin is longer than a cell, so removal and entry happen out of sight.
    _EXIT_MARGIN = 9.0
    _FLOW_SPEED = 45.0          # µm/s, medium flow that carries detached cells away
    _LIFT_TIME = 1.6            # s for a detached cell to rise into the flow
    _HINGE_TIME = 1.4           # s over which daughters fold at their new poles
    _GHOST_TIME = 4.0           # s for a killed cell to lose its contrast

    # Every array with one entry per cell. Removal and division go through this
    # list, so a trait cannot be forgotten.
    _CELL_ARRAYS = (
        "x", "y", "theta", "alive", "colony_id",
        "is_running", "run_timer", "tumble_timer",
        "_swim", "_turn", "_tumble_rate", "_speed_factor", "_curl",
        "_drift_x", "_drift_y", "_drift_t", "_hinge", "_lift", "_leaving", "_ghost",
        "_cycle_duration", "division_timer", "_elongation", "_cold_elongation",
        "size_factor", "width_factor", "_cell_curvature", "_filament_curvature",
        "_phase_density", "_gfp_cell_factor", "_dapi_cell_factor", "_dapi_lobe_jitter",
        "_width_goal", "_curvature_goal", "_density_goal", "_gfp_goal", "_dapi_goal",
        "_texture_shift", "_texture_phase", "gfp_expression", "_prev_conc",
    )
    # Traits that differ between sisters. Both start with the mother's value and
    # drift to their own during the next cycle: (trait, goal).
    _DRIFTING_TRAITS = (
        ("width_factor", "_width_goal"),
        ("_cell_curvature", "_curvature_goal"),
        ("_phase_density", "_density_goal"),
        ("_gfp_cell_factor", "_gfp_goal"),
        ("_dapi_cell_factor", "_dapi_goal"),
    )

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
        self._total_divisions = 0
        self._total_washed_out = 0
        # Medium flows along one direction across the chamber
        self._perfusion = 0.0       # µm/s, current speed felt by swimmers
        self._flow_angle = float(np.random.default_rng(seed + 505).uniform(-0.35, 0.35))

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

        self._init_motion_state(n_cells)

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
            self._pack_rods(dt=2.0, idx=np.arange(n_center))

    def _init_motion_state(self, n: int) -> None:
        """Per-cell state that makes motion and traits continuous in time."""
        # A separate stream, so that these additions leave the other draws alone
        rng = np.random.default_rng(self._seed + 4242)
        self._motion_rng = rng
        self._swim = np.ones(n)                     # fraction of run speed reached
        self._turn = np.zeros(n)                    # fluctuating turning rate, rad/s
        self._tumble_rate = np.zeros(n)
        self._speed_factor = np.clip(rng.normal(1.0, 0.2, n), 0.5, 1.5)
        # Counter-rotation of body and flagella near glass bends runs to one side
        self._curl = rng.normal(0.22, 0.16, n)
        self._drift_x = np.zeros(n)
        self._drift_y = np.zeros(n)
        self._drift_t = np.zeros(n)
        self._hinge = np.zeros(n)                   # fold still to come after division
        self._lift = np.zeros(n)                    # 0 attached ... 1 carried by the flow
        self._leaving = np.zeros(n, dtype=bool)
        self._ghost = np.zeros(n)                   # 0 intact ... 1 lysed remnant
        self._elongation = self._draw_elongation(self.size_factor, rng)
        self._width_goal = self.width_factor.copy()
        self._curvature_goal = self._cell_curvature.copy()
        self._density_goal = self._phase_density.copy()
        self._gfp_goal = self._gfp_cell_factor.copy()
        self._dapi_goal = self._dapi_cell_factor.copy()
        self._texture_shift = rng.uniform(0.0, 128.0, n)  # µm along the body axis
        self._texture_phase = rng.uniform(0.0, 2.0 * np.pi, n)

    @staticmethod
    def _draw_elongation(size_factor, rng):
        """Length at division over length at birth.

        E. coli adds a roughly constant length per cycle ("adder"), so small
        newborns more than double and long ones less, which keeps sizes stable
        although every daughter inherits exactly half of its mother.
        """
        sf = np.asarray(size_factor, dtype=np.float64)
        noise = rng.normal(0.0, 0.07, sf.shape)
        return np.clip(1.0 + 1.0 / np.maximum(sf, 0.3) + noise, 1.5, 2.6)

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
        self._init_motion_state(n0)
        self._swim[:] = 0.0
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
        return float(self._BASE_BIRTH_LENGTH * self.size_factor[cell_idx])

    def _cell_phases(self, idx) -> np.ndarray:
        """Cell-cycle progress of many cells, 0 (newborn) to 1 (dividing)."""
        rem = self.division_timer[idx] / np.maximum(self._cycle_duration[idx], 1e-6)
        return np.clip(1.0 - rem, 0.0, 1.0)

    def _cell_lengths(self, idx) -> np.ndarray:
        """Smooth exponential elongation within the cycle, in world pixels (~µm)."""
        return (
            self._BASE_BIRTH_LENGTH * self.size_factor[idx]
            * self._elongation[idx] ** self._cell_phases(idx)
            * (1.0 + self._cold_elongation[idx])
        )

    def _cell_widths(self, idx) -> np.ndarray:
        return self._BASE_WIDTH * self.width_factor[idx]

    def _cell_bends(self, idx, lengths) -> np.ndarray:
        """Angle between the two ends of each rod.

        Proportional to length, so the halves of a bent mother keep its curve.
        Filaments grown in the cold pick up their stronger curvature gradually.
        """
        cold = np.clip(self._cold_elongation[idx] / 2.0, 0.0, 1.0)
        cold = cold * cold * (3.0 - 2.0 * cold)
        per_um = 0.25 * self._cell_curvature[idx] + 0.085 * cold * self._filament_curvature[idx]
        return 1.2 * np.tanh(per_um * lengths / 1.2)

    def _cell_size_world(self, cell_idx: int | None = None) -> tuple[float, float]:
        """Smooth continuous rod (length, width) in world pixels (~µm)."""
        if cell_idx is None or cell_idx >= len(self.size_factor):
            return self._BASE_BIRTH_LENGTH * 1.4, self._BASE_WIDTH
        i = np.array([cell_idx])
        return float(self._cell_lengths(i)[0]), float(self._cell_widths(i)[0])

    # ── Rod-rod packing (agarose-pad microcolonies) ──

    def _pack_rods(self, dt: float, idx: np.ndarray, growth_ratio: float = 1.0) -> None:
        """Let touching rods push each other apart; see ``dynamics.pack``."""
        n = len(idx)
        if n < 1 or dt <= 0.0:
            return
        # Slow wander of attached cells: a drift *velocity* with 2.5 s memory
        keep = np.exp(-dt / 2.5)
        kick = np.sqrt(1.0 - keep * keep)
        g = self._motion_rng.normal(0.0, 1.0, (3, n)) * kick
        self._drift_x[idx] = self._drift_x[idx] * keep + 0.022 * g[0]
        self._drift_y[idx] = self._drift_y[idx] * keep + 0.022 * g[1]
        self._drift_t[idx] = self._drift_t[idx] * keep + 0.010 * g[2]

        length = self._cell_lengths(idx)
        radius = 0.5 * self._cell_widths(idx)
        # Sisters are born touching; the gap between their new poles opens gradually
        skin = 0.5 * dynamics.CONTACT_GAP * np.clip(self._cell_phases(idx) / 0.1, 0.0, 1.0)
        px, py, th = self.x[idx], self.y[idx], self.theta[idx]
        # Neighbour list with room for the motion within one step
        reach = float(length.max()) + 2.0
        pairs = np.empty((0, 2), dtype=np.int64)
        if n > 1:
            tree = cKDTree(np.column_stack([px, py]))
            pairs = tree.query_pairs(reach, output_type="ndarray").astype(np.int64)
        n_sub = max(1, int(np.ceil(dt / dynamics.PACK_SUBSTEP - 1e-9)))
        dynamics.pack(
            px, py, th, length, radius, skin,
            self._drift_x[idx], self._drift_y[idx], self._drift_t[idx],
            pairs[:, 0].copy(), pairs[:, 1].copy(), float(dt), n_sub, float(growth_ratio),
        )
        self.x[idx], self.y[idx], self.theta[idx] = px, py, th

    def _wall_fields(self):
        """(signed distance, normal, margin) of a well wall; an open field has none."""
        n = len(self.x)
        wb = getattr(self, "_well_boundary", None)
        if wb is None:
            zero = np.zeros(n)
            return np.full(n, -1e9), zero, zero, 0.0
        sdf, nx, ny = wb.sdf_and_normal(self.x, self.y)
        return np.asarray(sdf, float), np.asarray(nx, float), np.asarray(ny, float), 6.0

    def _swim_cells(self, dt: float, speed_factor: float) -> None:
        """Run-and-tumble motion of all cells that are not stuck, dead or adrift."""
        n = len(self.x)
        active = self.alive & (self._lift <= 0.0)
        if self.colony_mode:
            active &= self.colony_id < 0
        if not (np.any(active) or np.any(self._swim > 0.0)):
            return
        v_run = self.run_speed * speed_factor * self._speed_factor
        if self._phototaxis_enabled and self._slm_mask is not None and np.any(self._slm_mask):
            xi = np.clip(self.x, 0, self.width - 1).astype(int)
            yi = np.clip(self.y, 0, self.height - 1).astype(int)
            v_run = np.where(self._slm_mask[yi, xi], v_run * self._phototaxis_speed_factor, v_run)

        # Wall normals are refreshed often enough for a swimmer to follow a round well
        walled = getattr(self, "_well_boundary", None) is not None
        n_chunk = max(1, int(np.ceil(dt / 0.25 - 1e-9))) if walled else 1
        n_sub = max(1, int(np.ceil(dt / n_chunk / dynamics.SWIM_SUBSTEP - 1e-9)))
        h = dt / n_chunk / n_sub
        # Turning noise follows the medium's temperature through the swimming speed
        turn_sd = 0.55 * min(1.0, 0.3 + speed_factor)
        for _ in range(n_chunk):
            sdf, wnx, wny, margin = self._wall_fields()
            dynamics.swim(
                self.x, self.y, self.theta, self._swim, self._turn,
                self.is_running, self.run_timer, self.tumble_timer, self._tumble_rate,
                active, v_run, self._curl * min(1.0, speed_factor), sdf, wnx, wny, margin,
                self._motion_rng.standard_normal((n_sub, n)),
                self._motion_rng.random((n_sub, n, 6)),
                h, float(self.mean_run_duration), float(self.mean_tumble_duration), turn_sd,
            )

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

        self._swim_cells(dt, speed_factor)

        # Chemotaxis
        if self.chemotaxis_strength > 0 and self._attractant.max() > 0.01:
            ix = np.clip(self.x, 0, self.width - 1).astype(int)
            iy = np.clip(self.y, 0, self.height - 1).astype(int)
            free = alive & (self._lift <= 0.0)
            if self.chemotaxis_mode == "brw":
                conc = self._attractant[iy, ix].astype(np.float64)
                # Rate of change, so the bias does not depend on the step length
                rate = self.chemotaxis_strength * (conc - self._prev_conc) / max(dt, 1e-6)
                run = free & self.is_running
                self.run_timer[run] += np.clip(rate[run], -1.0, 2.0) * dt
                self._prev_conc[alive] = conc[alive]
            else:
                grad_y, grad_x = np.gradient(self._attractant)
                k = self.chemotaxis_strength * dt
                self.x[free] += k * grad_x[iy[free], ix[free]]
                self.y[free] += k * grad_y[iy[free], ix[free]]

        self._apply_boundary()
        alive = self.alive
        if len(alive) == 0:
            self._time += dt
            return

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
            if self.chemostat_mode and getattr(self, "_well_boundary", None) is not None:
                # A closed well has no outflow: the culture runs into stationary phase
                room = min(float(self.max_cells) * 0.85, self._chemostat_target * 2.2)
                cap_factor *= max(0.0, 1.0 - (n_alive / room) ** 4)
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
                        # Division blocked: the cell stays at its present length
                        self.division_timer[i] = 0.0
                        continue
                self._divide(i)

        # ── Steric rod-rod packing in colony mode ──
        rel = 1.0 - np.exp(-dt / self._HINGE_TIME)
        fold = self._hinge * rel
        self.theta += fold
        self._hinge -= fold
        if self.colony_mode:
            idx = np.flatnonzero((self.colony_id >= 0) & (self._lift < 0.15))
            ratio = 2.0 ** (growth_factor * dt / max(self.division_time, 1e-6))
            self._pack_rods(dt, idx, growth_ratio=min(ratio, 1.5))
        self._drift_traits(dt, growth_factor)

        # ── Open-boundary microfluidic chemostat outflow & steady-state washout ──
        if self.chemostat_mode and growth_factor > 0:
            self._apply_chemostat_outflow(dt)

        # ── Antibiotic killing ──
        if len(self._antibiotic_disks) > 0:
            alive_idx = np.flatnonzero(self.alive)
            ix = np.clip(self.x[alive_idx], 0, self.width - 1).astype(int)
            iy = np.clip(self.y[alive_idx], 0, self.height - 1).astype(int)
            p_kill = 1.0 - np.exp(-0.5 * dt * self._kill_zone[iy, ix])
            self.alive[alive_idx[self.rng.random(len(alive_idx)) < p_kill]] = False
        dead = ~self.alive
        if np.any(dead):
            self._ghost[dead] += (1.0 - self._ghost[dead]) * (1.0 - np.exp(-dt / self._GHOST_TIME))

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
        for name in self._CELL_ARRAYS:
            setattr(self, name, getattr(self, name)[keep_mask])
        self._total_washed_out += n_drop

    def _drift_traits(self, dt: float, growth_factor: float) -> None:
        """Sisters acquire their own traits gradually during the cycle."""
        rate = 1.0 - np.exp(-dt * growth_factor / (0.4 * max(self.division_time, 1e-6)))
        for trait, goal in self._DRIFTING_TRAITS:
            value = getattr(self, trait)
            value += (getattr(self, goal) - value) * rate

    def _apply_boundary(self) -> None:
        """Edges of the world: swimmers leave the field of view and others come in.

        The sample continues beyond the simulated square. A swimmer that has left
        it completely is either washed out (chemostat above ~70 % of its target
        density) or stands in for one that enters from the opposite side.
        """
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            self.x, self.y, _, _, _ = wb.confine_points(self.x, self.y, margin=6.0)
            return
        m = self._EXIT_MARGIN + 0.5 * self._cell_lengths(slice(None))
        out = (self.x < -m) | (self.x > self.width + m) | (self.y < -m) | (self.y > self.height + m)
        if not np.any(out):
            return
        gone = out & ((self._lift > 0.0) | (self.colony_id >= 0))
        if self.chemostat_mode and self.boundary_mode != "periodic":
            target = float(self._chemostat_target)
            n_alive = int(self.alive.sum())
            p_out = float(np.clip((n_alive - 0.72 * target) / (0.35 * target), 0.0, 1.0))
            gone |= out & (self.rng.random(len(out)) < p_out)
        back = out & ~gone
        for pos, size in ((self.x, float(self.width)), (self.y, float(self.height))):
            lo = back & (pos < -m)
            hi = back & (pos > size + m)
            pos[lo] = size + m[lo]
            pos[hi] = -m[hi]
        if np.any(gone):
            self._remove_cells(~gone)

    def _apply_chemostat_outflow(self, dt: float) -> None:
        """Hold the density: surplus cells are carried out of the field by the medium."""
        if getattr(self, "_well_boundary", None) is not None:
            return
        lifted = self._lift > 0.0
        if np.any(lifted):
            # Detached cells rise into the flow, gather speed and turn along it
            self._lift[lifted] = np.minimum(self._lift[lifted] + dt / self._LIFT_TIME, 1.0)
            pull = self._lift[lifted] ** 2
            v = self._FLOW_SPEED * self._speed_factor[lifted] * pull
            self.x[lifted] += v * np.cos(self._flow_angle) * dt
            self.y[lifted] += v * np.sin(self._flow_angle) * dt
            turn = np.sin(2.0 * (self._flow_angle - self.theta[lifted]))
            self.theta[lifted] += (0.8 * turn + 2.0 * self._turn[lifted]) * pull * dt

        held = np.flatnonzero(self.alive & ~lifted)
        target = float(self._chemostat_target)
        excess = (len(held) - target) / max(target, 1.0)
        if not self.colony_mode:
            # Perfusion rises with the density and carries swimmers across the field.
            # It changes slowly, so nobody is ever jerked along.
            goal = float(np.clip(70.0 * excess, 0.0, 40.0))
            self._perfusion += (goal - self._perfusion) * (1.0 - np.exp(-dt / 4.0))
            self.x[held] += self._perfusion * np.cos(self._flow_angle) * dt
            self.y[held] += self._perfusion * np.sin(self._flow_angle) * dt
        elif excess > 0.0:
            # Shear peels cells off the rim, where they have neighbours on one side only
            dist = np.hypot(self.x[held] - 0.5 * self.width, self.y[held] - 0.5 * self.height)
            rim = dist >= np.percentile(dist, max(70.0, 88.0 - 40.0 * excess))
            p = 1.0 - np.exp(-(0.18 + 2.0 * excess) * dt)
            pick = held[rim & (self.rng.random(len(held)) < p)]
            self._lift[pick] = 1e-6

    def _divide(self, i: int):
        """Split rod ``i`` into two daughters that together cover it exactly.

        Everything the camera can see is the same just before and just after:
        the daughters share the mother's outline, bend, texture and brightness.
        Differences between them (fold at the new poles, width, expression)
        develop afterwards, see ``_hinge`` and ``_drift_traits``.
        """
        if int(self.alive.sum()) >= self.max_cells:
            self.division_timer[i] = 0.0
            return
        self._total_divisions += 1

        one = np.array([i])
        length = float(self._cell_lengths(one)[0])
        bend = float(self._cell_bends(one, np.array([length]))[0])
        angle = float(self.theta[i])
        # Centres of the two halves lie a quarter length away, along the arc
        a = 0.25 * bend
        s = 0.25 * length
        along = s * (np.sin(a) / a if abs(a) > 1e-6 else 1.0)
        across = s * ((1.0 - np.cos(a)) / a if abs(a) > 1e-6 else 0.0)
        c, sn = np.cos(angle), np.sin(angle)
        x_m, y_m = float(self.x[i]), float(self.y[i])

        for name in self._CELL_ARRAYS:
            arr = getattr(self, name)
            setattr(self, name, np.append(arr, arr[i]))
        j = len(self.x) - 1
        overshoot = float(self.division_timer[i])      # <= 0: division fell inside the step
        for k, side in ((i, -1.0), (j, 1.0)):
            self.x[k] = x_m + side * along * c - across * sn
            self.y[k] = y_m + side * along * sn + across * c
            self.theta[k] = angle + side * a
            self._texture_shift[k] = (self._texture_shift[k] + side * s) % 128.0

            # Length is inherited exactly. A filament is divided further, with little
            # growth in between, until its fragments are back to normal size.
            half = 0.5 * length / self._BASE_BIRTH_LENGTH
            sf = float(np.clip(self.size_factor[k], 0.72, 1.35))
            surplus = max(0.0, half / sf - 1.0)
            filament = surplus > 0.35
            self._cold_elongation[k] = surplus if filament else 0.0
            self.size_factor[k] = half / (1.0 + self._cold_elongation[k])
            dur = float(np.clip(
                self.rng.normal(self.division_time, 0.15 * self.division_time),
                0.55 * self.division_time, 1.65 * self.division_time,
            ))
            if filament:
                dur *= 0.35
                self._elongation[k] = 1.1
            else:
                self._elongation[k] = float(
                    self._draw_elongation(self.size_factor[k:k + 1], self.rng)[0]
                )
            self._cycle_duration[k] = dur
            self.division_timer[k] = max(dur + overshoot, 0.5 * dur)

            self._width_goal[k] = np.clip(self.width_factor[k] + self.rng.normal(0, 0.025), 0.80, 1.22)
            self._curvature_goal[k] = np.clip(
                0.55 * self._cell_curvature[k] + self.rng.normal(0, 0.055), -0.18, 0.18)
            self._density_goal[k] = np.clip(
                0.65 * self._phase_density[k] + 0.35 + self.rng.normal(0.0, 0.065), 0.74, 1.22)
            self._gfp_goal[k] = np.clip(
                self._gfp_cell_factor[k] * np.exp(self.rng.normal(0.0, 0.12)), 0.46, 1.62)
            self._dapi_goal[k] = np.clip(
                self._dapi_cell_factor[k] * np.exp(self.rng.normal(0.0, 0.08)), 0.74, 1.32)
            if self.colony_mode:
                self._hinge[k] += float(self.rng.normal(0.0, 0.16))

        # Sisters share a heading at first and part at their next tumble
        self.run_timer[j] = self.rng.exponential(0.6 * self.mean_run_duration)
        self._speed_factor[j] = np.clip(
            self._speed_factor[i] + self._motion_rng.normal(0.0, 0.08), 0.5, 1.5)
        if self.colony_mode and self.colony_id[i] < 0:
            self.colony_id[i] = self.colony_id[j] = self._next_colony_id
            self._next_colony_id += 1

    # ── Viewport Geometry    # ── Viewport Geometry & Fast Rendering ──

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
