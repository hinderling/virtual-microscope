"""
BacteriaSim: E. coli in a glass-bottomed flow chamber.

The sample contains what one finds there in reality: microcolonies growing on the glass,
swimmers at all heights above it, dead cells, and dirt. Swimmers run and tumble, settle by
one pole, lie down and found colonies; in a crowded colony cells bend, slide along each
other and are squeezed into a second layer; at its rim cells let go and swim off. The
medium carries the surplus out of the field, so the culture never stops growing.

``dynamics.py`` holds the mechanics, ``raster.py``, ``optics.py`` and ``renderer.py`` make the
picture. This file holds the biology (cell cycle, inheritance, death), the devices
(temperature, light, drugs) and the ground truth.

    sim = BacteriaSim(world_size=512, n_cells=150, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.bacteria import dynamics, raster
from virtual_microscope.backends.bacteria.renderer import BacteriaRenderer, fast_blur
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _relax(dt, tau):
    """Share of the way covered in ``dt`` by something that relaxes with time ``tau``."""
    return 1.0 - np.exp(-dt / tau)


class BacteriaSim(SimBase):
    """E. coli: microcolonies on glass, swimmers in the medium above.

    Channels:
      - mode 0: phase contrast
      - mode 1: cytoplasmic GFP
      - mode 2: DAPI (nucleoids), or the attractant map
    """

    continuous = True
    _default_temperature = 20.0
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.5

    # 1 world pixel is about 1 µm
    _BASE_BIRTH_LENGTH = 2.7
    _BASE_WIDTH = 1.02

    # Cells leave the sample by moving out of the world, never by vanishing in view.
    # The margin is longer than a cell, so removal and entry happen out of sight.
    _EXIT_MARGIN = 9.0
    _LYSIS_TIME = 2.6           # s in which a bursting cell loses its contents
    _SETTLE_TIME = 3.0          # s from first contact with the glass to lying flat
    _RELEASE_TIME = 1.8         # s to let go of the glass

    # Every array with one entry per cell. Removal and division go through this
    # list, so a trait cannot be forgotten.
    _CELL_ARRAYS = (
        "x", "y", "z", "theta", "pitch", "_nodes", "_seen", "alive", "colony_id",
        "is_running", "_motion", "_speed_factor", "_curl", "_light",
        "_drift", "_hinge", "_spin", "_grip", "_leaving", "_crowd", "_press",
        "_ghost", "_death_age", "_bulge", "_damage", "_limit",
        "_cycle_duration", "division_timer", "_elongation", "_cold_elongation",
        "size_factor", "width_factor", "_cell_curvature", "_filament_curvature",
        "_phase_density", "_gfp_cell_factor", "_dapi_cell_factor",
        "_width_goal", "_curvature_goal", "_density_goal", "_gfp_goal", "_dapi_goal",
        "_texture_shift", "_texture_phase", "_wobble", "_lobes", "_lobe_jitter", "_lobe_len",
        "_inclusion", "_inclusion_goal", "_inclusion_pole", "gfp_expression",
    )
    # Traits that differ between sisters. Both start with the mother's value and
    # drift to their own during the next cycle: (trait, goal).
    _DRIFTING_TRAITS = (
        ("width_factor", "_width_goal"),
        ("_cell_curvature", "_curvature_goal"),
        ("_phase_density", "_density_goal"),
        ("_gfp_cell_factor", "_gfp_goal"),
        ("_dapi_cell_factor", "_dapi_goal"),
        ("_inclusion", "_inclusion_goal"),
    )

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 150,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        boundary_mode: str = "reflect",
        chemostat_mode: bool = True,
        attached_fraction: float = 0.65,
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
        self._motion_rng = np.random.default_rng(seed + 4242)
        self._kernel_rng = np.array([seed * 7919 + 12345], dtype=np.uint64)
        self.boundary_mode = boundary_mode  # "reflect" or "periodic"

        # ── Motion & growth ──
        self.run_speed = 15.0         # µm/s at 37 °C
        self.mean_run_duration = 1.0  # s
        self.mean_tumble_duration = 0.1
        self.division_time = 20.0     # mean seconds between divisions at 37 °C
        self.max_cells = 2000         # hard safety ceiling
        self.chemostat_mode = bool(chemostat_mode)
        self._chemostat_target = max(240, int(round(360 * (world_size / 512.0) ** 1.4)))
        self._total_divisions = 0
        self._total_washed_out = 0
        self._speed_now = None        # follows the temperature within about a second
        self._perfusion = 2.0         # µm/s in the middle of the chamber
        self._flow_angle = float(np.random.default_rng(seed + 505).uniform(-0.35, 0.35))

        # ── Colonies ──
        self.colony_mode = False      # True: swimmers that come close to others settle
        self.adhesion_radius = 6.0
        self._next_colony_id = 0

        # ── Chemotaxis ──
        self._attractant = np.zeros((world_size, world_size), dtype=np.float32)
        self._attractant_clock = 0.0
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

        # ── Antibiotic disk diffusion ──
        self._antibiotic_disks = []
        self._kill_zone = np.zeros((world_size, world_size), dtype=np.float32)

        # ── GFP expression ──
        self._gfp_induced = False
        self._gfp_induction_rate = 0.05
        self._gfp_max_expression = 1.0
        self._gfp_decay_rate = 0.0
        self._gfp_basal_expression = 0.0

        # ── Camera: residual blur and noise per channel (the lens is in optics.py) ──
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.45, noise={"photon_scale": 48.0, "read_std": 0.9},
                               vignette=0.10, rng_seed=seed + 300),
            1: OpticalPipeline(psf_sigma=0.40, noise={"photon_scale": 14.0, "read_std": 1.45},
                               vignette=0.12, rng_seed=seed + 301),
            2: OpticalPipeline(psf_sigma=0.40, noise={"photon_scale": 12.0, "read_std": 1.45},
                               vignette=0.12, rng_seed=seed + 302),
        }
        # The lamp is never perfectly centred
        self._vignette_centers = {0: (0.06, -0.05), 1: (-0.04, 0.05), 2: (0.04, 0.04)}
        self._renderer = BacteriaRenderer(seed=seed, world_size=world_size)

        # ── Modular rig optics ──
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 144.0
        self._sample_fluorophores = [
            SampleFluorophore("gfp", 1, "eGFP", relative_brightness=1.10),
            SampleFluorophore("dapi", 2, "DAPI", relative_brightness=2.20),
        ]

        self._make_particles()
        self._populate(int(n_cells), float(attached_fraction))

    # ── Setting up the sample ──

    def _new_cells(self, n: int) -> None:
        """Create ``n`` cells with their own size, shade, brightness and cell-cycle phase."""
        rng = self.rng
        self.x, self.y, self.z = np.zeros(n), np.zeros(n), np.full(n, 0.5)
        self.theta, self.pitch = np.zeros(n), np.zeros(n)
        self._nodes = np.zeros((n, dynamics.NODES, 3))
        self._seen = np.zeros((n, 3))
        self.alive = np.ones(n, dtype=bool)
        self.colony_id = np.full(n, -1, dtype=int)
        self.is_running = np.ones(n, dtype=bool)
        # speed fraction, turning rate, tilting rate, run timer, tumble timer, tumble rates
        self._motion = np.zeros((n, 7))
        self._motion[:, 0] = 1.0
        self._motion[:, 3] = rng.exponential(1.0, n)
        self._speed_factor = np.clip(rng.normal(1.0, 0.2, n), 0.5, 1.5)
        self._curl = rng.normal(0.35, 0.22, n)
        self._light = np.ones(n)
        self._drift = rng.normal(0.0, 1.0, (n, 3))
        self._hinge = np.zeros(n)
        self._spin = rng.uniform(1.0, 3.0, n) * rng.choice([-1.0, 1.0], n)
        self._grip = np.zeros(n)
        self._leaving = np.zeros(n, dtype=bool)
        self._crowd, self._press = np.zeros(n), np.zeros(n)
        self._ghost, self._death_age, self._bulge = np.zeros(n), np.zeros(n), np.zeros(n)
        self._damage, self._limit = np.zeros(n), rng.exponential(1.0, n)

        self._cycle_duration = self._draw_cycle(n)
        self.division_timer = rng.uniform(0.03, 1.0, n) * self._cycle_duration
        self.size_factor = np.clip(rng.normal(1.0, 0.13, n), 0.72, 1.40)
        self._elongation = self._draw_elongation(self.size_factor, rng)
        self._cold_elongation = np.zeros(n)
        self.width_factor = np.clip(rng.normal(1.0, 0.055, n), 0.84, 1.18)
        self._cell_curvature = np.clip(rng.normal(0.0, 0.085, n), -0.22, 0.22)
        self._filament_curvature = rng.uniform(-0.35, 0.35, n)
        self._phase_density = np.clip(rng.normal(1.0, 0.09, n), 0.75, 1.22)
        # Clones differ in expression by a factor of two or three
        self._gfp_cell_factor = np.clip(np.exp(rng.normal(-0.42, 0.42, n)), 0.20, 1.35)
        self._dapi_cell_factor = np.clip(np.exp(rng.normal(0.0, 0.17, n)), 0.68, 1.45)
        for trait, goal in self._DRIFTING_TRAITS[:-1]:
            setattr(self, goal, getattr(self, trait).copy())
        self._texture_shift = rng.uniform(0.0, 128.0, n)   # µm along the body axis
        self._texture_phase = rng.uniform(0.0, 2.0 * np.pi, n)
        self._wobble = rng.uniform(0.0, 2.0 * np.pi, n)
        # Some cells carry a lump of aggregated protein at their old pole
        self._inclusion = np.where(rng.random(n) < 0.16, rng.uniform(0.4, 1.0, n), 0.0)
        self._inclusion_goal = self._inclusion.copy()
        self._inclusion_pole = rng.choice([-1.0, 1.0], n)
        self.gfp_expression = np.zeros(n)
        self._lobe_jitter = rng.normal(0.0, 1.0, (n, raster.LOBES, 2))
        self._lobes, self._lobe_len = np.zeros((n, raster.LOBES, 2)), np.zeros(n)
        self._move_nucleoids(None)

    def _lay_out(self, idx, x, y, z, theta, pitch=0.0) -> None:
        """Put cells in place, each bent by its own curvature."""
        idx = np.atleast_1d(idx)
        x, y, z, theta, pitch = (np.broadcast_to(np.asarray(v, float), idx.shape)
                                 for v in (x, y, z, theta, pitch))
        lengths = self._cell_lengths(idx)
        axis = lengths - self._cell_widths(idx)
        kappa = self._cell_bends(idx, lengths) / lengths
        for i, *p in zip(idx, x, y, z, theta, pitch, axis, kappa):
            dynamics.place(self._nodes, int(i), *(float(v) for v in p))
        self._read_pose()

    def _populate(self, n_cells: int, attached_fraction: float) -> None:
        """Microcolonies of all sizes on the glass and swimmers above it."""
        n_stuck = min(n_cells, max(0, int(round(n_cells * attached_fraction))))
        rng = self.rng
        w = float(self.width)
        # A few big colonies and many small ones, the largest in the middle of the field
        sizes, left, share = [], n_stuck, 0.27 * min(1.0, 220.0 / max(n_stuck, 1)) ** 0.6
        while left > 0:
            s = int(np.clip(round(left * share * rng.uniform(0.7, 1.2)), 1, left))
            sizes.append(s)
            left -= s
            share *= 0.95
        spots = [(0.5 * w + rng.uniform(-9, 3), 0.5 * w + rng.uniform(-4, 9))]
        reach = [2.2 + 1.35 * np.sqrt(sizes[0])] if sizes else [0.0]
        for k, s in enumerate(sizes[1:], start=1):
            r = 2.2 + 1.35 * np.sqrt(s)
            for _ in range(200):
                if k <= 4:       # company within the field of a 100x and of a 40x lens
                    d = rng.uniform(16, 34) if k <= 2 else rng.uniform(34, 62)
                    a = rng.uniform(0, 2 * np.pi)
                    q = (0.5 * w + d * np.cos(a), 0.5 * w + d * np.sin(a))
                elif k <= 7:     # and of a 20x lens
                    d = min(125.0, 0.5 * w - 12)
                    q = tuple(0.5 * w + rng.uniform(-d, d, 2))
                else:
                    q = tuple(rng.uniform(12, w - 12, 2))
                if all(np.hypot(q[0] - c[0], q[1] - c[1]) > r + b + (2.5 if k <= 4 else 22.0) for c, b in zip(spots, reach)):
                    break
            spots.append(q)
            reach.append(r)
        self._new_cells(len(sizes))
        if sizes:
            at = np.array(spots[:len(sizes)])
            every = np.arange(len(sizes))
            self._grip[:] = 1.0
            self.colony_id = every.copy()
            self._lay_out(every, at[:, 0], at[:, 1], 0.5, rng.uniform(0, 2 * np.pi, len(sizes)))
            self._grow_founders(np.array(sizes))
        self._next_colony_id = len(sizes)
        n_free = n_cells - n_stuck
        if n_free > 0:
            self._add_swimmers(n_free)
        self._total_divisions = 0
        self._time = 0.0

    def _grow_founders(self, sizes: np.ndarray) -> None:
        """Let every founder grow into a colony of the wanted size, as it would on the glass."""
        dt = 0.5
        for _ in range(600):
            count = np.bincount(self.colony_id, minlength=len(sizes))
            if np.all(count >= sizes):
                break
            open_ = (count < sizes)[self.colony_id]
            self._grow_and_push(dt, open_.astype(float))
            for i in np.flatnonzero(self.division_timer <= 0.0):
                c = self.colony_id[i]
                if count[c] < sizes[c]:
                    count[c] += 1
                    self._divide(i)
                else:
                    self.division_timer[i] = 0.02 * self._cycle_duration[i]
        self._move_nucleoids(None)

    def _add_swimmers(self, n: int) -> None:
        """Append free cells: half of them near the glass, half anywhere in the medium."""
        kept = {name: getattr(self, name) for name in self._CELL_ARRAYS}
        self._new_cells(n)
        rng = self.rng
        w = float(self.width)
        m = min(60.0, max(12.0, w / 8.0))
        near_centre = rng.random(n) < 0.5
        x = np.where(near_centre, rng.normal(0.5 * w, 0.13 * w, n), rng.uniform(m, w - m, n))
        y = np.where(near_centre, rng.normal(0.5 * w, 0.13 * w, n), rng.uniform(m, w - m, n))
        x, y = np.clip(x, m, w - m), np.clip(y, m, w - m)
        low = rng.random(n) < 0.5
        z = np.where(low, rng.uniform(0.6, 2.5, n), rng.uniform(2.0, dynamics.CHAMBER_HEIGHT - 3.0, n))
        stuck = kept["_grip"] > 0.5
        for k in range(n):       # nobody starts inside a colony
            for _ in range(50):
                if z[k] > 4.0 or not np.any(np.hypot(kept["x"][stuck] - x[k], kept["y"][stuck] - y[k]) < 6.0):
                    break
                x[k], y[k] = rng.uniform(m, w - m, 2)
        pitch = np.where(low, 0.0, rng.normal(0.0, 0.25, n))
        self._lay_out(np.arange(n), x, y, z, rng.uniform(0, 2 * np.pi, n), pitch)
        for name, old in kept.items():
            setattr(self, name, np.concatenate([old, getattr(self, name)]))

    @staticmethod
    def _draw_elongation(size_factor, rng):
        """Length at division over length at birth.

        E. coli adds a roughly constant length per cycle ("adder"), so small
        newborns more than double and long ones less, which keeps sizes stable
        although every daughter inherits exactly half of its mother.
        """
        sf = np.asarray(size_factor, dtype=np.float64)
        noise = rng.normal(0.0, 0.13, sf.shape)
        return np.clip(1.0 + 1.0 / np.maximum(sf, 0.3) + noise, 1.5, 2.7)

    def _draw_cycle(self, n: int) -> np.ndarray:
        t = self.division_time
        return np.clip(self.rng.normal(t, 0.20 * t, n), 0.5 * t, 1.7 * t)

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine initial rods."""
        self._well_boundary = boundary
        if boundary is None or len(self.x) == 0:
            return
        sdf, _, _ = boundary.sdf_and_normal(self.x, self.y)
        outside = np.asarray(sdf) > -6.0
        if np.any(outside):
            rx, ry = boundary.sample_inside(
                self.rng, int(np.count_nonzero(outside)),
                margin=6.0, width=self.width, height=self.height,
            )
            self.x[outside], self.y[outside] = rx, ry
            self._adopt_pose()

    def seed_microcolonies(
        self,
        centers: list[tuple[float, float]] | None = None,
        growth_steps: int = 95,
        dt: float = 1.0,
        temperature: float = 37.0,
    ) -> None:
        """Replace the sample by founder cells at ``centers`` and let them grow.

        Enables ``colony_mode``. Without ``centers`` the founders are spread over the
        central field of the 40x and 100x objectives.
        """
        self.colony_mode = True
        cx, cy = self.width * 0.5, self.height * 0.5
        if centers is None:
            centers = [
                (cx - 6.0, cy - 3.0), (cx + 18.0, cy + 12.0), (cx - 20.0, cy + 18.0),
                (cx + 16.0, cy - 18.0), (cx - 38.0, cy - 30.0), (cx + 38.0, cy - 28.0),
                (cx - 36.0, cy + 36.0), (cx + 36.0, cy + 34.0),
            ]
        at = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
        n = len(at)
        self._new_cells(n)
        self._grip[:] = 1.0
        self.colony_id = np.arange(n, dtype=int)
        self._next_colony_id = n
        self._lay_out(np.arange(n), at[:, 0], at[:, 1], 0.5, self.rng.uniform(0.0, 2.0 * np.pi, n))

        # Grow at the requested temperature without touching the user's device
        saved = self.state_devices.get("Temperature")
        self.state_devices["Temperature"] = {"label": str(temperature)}
        try:
            for _ in range(growth_steps):
                self.step(dt=dt)
        finally:
            if saved is None:
                self.state_devices.pop("Temperature", None)
            else:
                self.state_devices["Temperature"] = saved
        self._time = 0.0

    # ── Antibiotics, attractant, light, GFP: what an experimenter can do ──

    def place_antibiotic_disk(self, cx, cy, radius, strength=1.0):
        """Place an antibiotic disk at (cx, cy) with given radius.

        The drug blocks cell-wall synthesis: cells in reach no longer divide, grow
        into filaments, bulge and burst.
        """
        self._antibiotic_disks.append((cx, cy, radius, strength))
        self._update_kill_zone()

    def _update_kill_zone(self):
        """Recompute the antibiotic concentration field from all disks."""
        self._kill_zone[:] = 0
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        for cx, cy, radius, strength in self._antibiotic_disks:
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            conc = np.where(dist <= radius, strength,
                            strength * np.exp(-2.0 * (dist - radius) / radius))
            self._kill_zone = np.maximum(self._kill_zone, conc)

    def add_attractant_source(self, cx, cy, radius=30, emission_rate=0.5):
        """Place a continuous attractant source at (cx, cy)."""
        self._attractant_sources.append((cx, cy, radius, emission_rate))

    def add_attractant_gradient(self, direction="right", strength=1.0):
        """Set up a linear attractant gradient across the field."""
        ramp = np.linspace(0, strength, self.width, dtype=np.float32)
        if direction in ("left", "up"):
            ramp = ramp[::-1]
        if direction in ("right", "left"):
            self._attractant = np.tile(ramp, (self.height, 1))
        elif direction in ("down", "up"):
            self._attractant = np.tile(ramp[:, None], (1, self.width))

    def enable_phototaxis(self, speed_factor: float = 0.2):
        """Enable SLM-controlled phototaxis (speed reduction in light)."""
        self._phototaxis_enabled = True
        self._phototaxis_speed_factor = max(0.05, min(1.0, speed_factor))

    def _update_attractant(self, dt: float) -> None:
        """Release, spread and decay of the attractant."""
        lit = self._stim_mask is not None and np.any(self._stim_mask)
        if not lit and not self._attractant_sources:
            return
        if lit:
            self._attractant[self._stim_mask > 0] += self.slm_injection_rate * dt
        if self._attractant_sources:
            yy, xx = np.mgrid[0:self.height, 0:self.width]
            for cx, cy, radius, rate in self._attractant_sources:
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                self._attractant += (rate * dt * np.exp(-d2 / (2 * radius ** 2))).astype(np.float32)
        self._attractant *= np.exp(-self._attractant_decay * dt)
        # Diffusion in portions of half a second: a blur narrower than a pixel does nothing
        self._attractant_clock += dt
        if self._attractant_clock >= 0.5:
            sigma = min(5.0 * np.sqrt(self._attractant_clock), 12.0)
            self._attractant = fast_blur(self._attractant, sigma)
            self._attractant_clock = 0.0
        np.clip(self._attractant, 0.0, 5.0, out=self._attractant)

    def _climb(self) -> np.ndarray:
        """How much a cell postpones (or advances) its next tumble on its present course.

        E. coli compares now with a few seconds ago, relative to the background.
        """
        gain = self.chemotaxis_strength if self.chemotaxis_mode == "brw" else 0.0
        if gain == 0.0 and self._stim_mask is not None:
            gain = 1.0                              # light releases attractant: cells respond
        if gain <= 0.0 or float(self._attractant.max()) < 1e-3:
            return np.zeros(len(self.x))
        ahead = []
        for side in (6.0, -6.0):
            ix = np.clip(self.x + side * np.cos(self.theta), 0, self.width - 1).astype(int)
            iy = np.clip(self.y + side * np.sin(self.theta), 0, self.height - 1).astype(int)
            ahead.append(self._attractant[iy, ix].astype(float))
        slope = (ahead[0] - ahead[1]) / (0.5 * (ahead[0] + ahead[1]) + 0.02)
        return np.clip(6.0 * gain * slope, -2.5, 0.88)

    def induce_gfp(self, rate=0.05, max_expression=1.0, decay_rate=0.0, basal=0.0):
        """Enable GFP induction (like adding IPTG to a pLac-GFP culture)."""
        self._gfp_induced = True
        self._gfp_induction_rate = rate
        self._gfp_max_expression = max_expression
        self._gfp_decay_rate = decay_rate
        self._gfp_basal_expression = basal

    def _update_gfp(self, dt: float) -> None:
        e = self.gfp_expression
        on = self.alive
        if self._gfp_induced:
            e[on] += self._gfp_induction_rate * dt
            if self._gfp_decay_rate > 0:
                e[on] *= np.exp(-self._gfp_decay_rate * dt)
        if self._gfp_basal_expression > 0:
            low = on & (e < self._gfp_basal_expression)
            e[low] = np.minimum(e[low] + 0.002 * dt, self._gfp_basal_expression)
        if self._gfp_induced:
            np.clip(e, 0, self._gfp_max_expression, out=e)

    def _gfp_levels(self, idx) -> np.ndarray:
        """Concentration of GFP in cells ``idx``; 1 is a bright cell."""
        if self._gfp_induced or self._gfp_basal_expression > 0:
            return self.gfp_expression[idx] * self._gfp_cell_factor[idx] * 1.3
        return self._gfp_cell_factor[idx].copy()

    def get_gfp_state(self):
        """Return current GFP expression state for ground truth."""
        expr = self.gfp_expression[self.alive]
        return {
            "induced": self._gfp_induced,
            "n_expressing": int((expr > 0.1).sum()),
            "n_bright": int((expr > 0.5).sum()),
            "mean_expression": round(float(expr.mean()), 3) if len(expr) > 0 else 0.0,
            "max_expression": round(float(expr.max()), 3) if len(expr) > 0 else 0.0,
        }

    def enable_attractant_channel(self):
        """Replace the DAPI channel (mode 2) with attractant heatmap."""
        self._attractant_channel_enabled = True

    @property
    def _attractant_channel_active(self):
        return getattr(self, "_attractant_channel_enabled", False)

    # ── Temperature ──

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

    # ── Size and shape ──

    def _cell_phases(self, idx) -> np.ndarray:
        """Cell-cycle progress, 0 (newborn) to 1 (dividing)."""
        rem = self.division_timer[idx] / np.maximum(self._cycle_duration[idx], 1e-6)
        return np.clip(1.0 - rem, 0.0, 1.0)

    def _cell_lengths(self, idx) -> np.ndarray:
        """Exponential elongation within the cycle, pole to pole, in µm."""
        return (
            self._BASE_BIRTH_LENGTH * self.size_factor[idx]
            * self._elongation[idx] ** self._cell_phases(idx)
            * (1.0 + self._cold_elongation[idx])
        )

    def _cell_widths(self, idx) -> np.ndarray:
        return self._BASE_WIDTH * self.width_factor[idx]

    def _cell_bends(self, idx, lengths) -> np.ndarray:
        """Angle between the two ends of an unstressed rod.

        Proportional to length, so the halves of a bent mother keep its curve.
        Filaments pick up their stronger curvature gradually.
        """
        per_um = (0.25 * self._cell_curvature[idx]
                  + 0.085 * _smoothstep(0.5 * self._cold_elongation[idx]) * self._filament_curvature[idx])
        return 1.2 * np.tanh(per_um * lengths / 1.2)

    # The chain of nodes is the real shape; x, y, theta are read from it. They may be
    # written from outside (tests, notebooks): the chain then follows as a rigid body.

    def _read_pose(self) -> None:
        dynamics.pose(self._nodes, self.x, self.y, self.z, self.theta, self.pitch)
        self._seen = np.column_stack([self.x, self.y, self.theta])

    def _adopt_pose(self) -> None:
        now = np.column_stack([self.x, self.y, self.theta])
        if np.array_equal(now, self._seen):
            return
        for i in np.flatnonzero(np.any(now != self._seen, axis=1)):
            a = now[i, 2] - self._seen[i, 2]
            dx = self._nodes[i, :, 0] - self._seen[i, 0]
            dy = self._nodes[i, :, 1] - self._seen[i, 1]
            self._nodes[i, :, 0] = now[i, 0] + dx * np.cos(a) - dy * np.sin(a)
            self._nodes[i, :, 1] = now[i, 1] + dx * np.sin(a) + dy * np.cos(a)
        self._seen = now

    def _shift(self, idx, dx, dy) -> None:
        """Move whole cells sideways."""
        self._nodes[idx, :, 0] += np.reshape(dx, (-1, 1))
        self._nodes[idx, :, 1] += np.reshape(dy, (-1, 1))
        self.x[idx] += dx
        self.y[idx] += dy
        self._seen[idx, 0], self._seen[idx, 1] = self.x[idx], self.y[idx]

    # ── Mechanics ──

    def _grow_and_push(self, dt: float, growth: np.ndarray, speed: float = 0.0) -> None:
        """Advance cell-cycle clocks by ``growth * dt`` and let the cells move meanwhile."""
        every = slice(None)
        width = self._cell_widths(every)
        before = self._cell_lengths(every) - width
        self.division_timer -= growth * dt
        after = self._cell_lengths(every) - width
        n = len(self.x)
        kappa = self._cell_bends(every, after + width) / (after + width)
        wb = getattr(self, "_well_boundary", None)
        wall, margin = np.zeros((n, 3)), 0.0
        if wb is None:
            wall[:, 0] = -1e9
        else:
            sdf, nx, ny = wb.sdf_and_normal(self.x, self.y)
            wall[:, 0], wall[:, 1], wall[:, 2], margin = sdf, nx, ny, 6.0
        lit = np.ones(n)
        if self._phototaxis_enabled and self._slm_mask is not None and np.any(self._slm_mask):
            xi = np.clip(self.x, 0, self.width - 1).astype(int)
            yi = np.clip(self.y, 0, self.height - 1).astype(int)
            lit[self._slm_mask[yi, xi] > 0] = self._phototaxis_speed_factor
        self._light += (lit - self._light) * _relax(dt, 0.25)
        settled = bool(np.all(self._grip >= 1.0))
        n_sub = max(1, int(np.ceil(dt / (dynamics.COLONY_SUBSTEP if settled else dynamics.SUBSTEP) - 1e-9)))
        dynamics.advance(
            self._nodes, self.theta, 0.5 * width, before, after, kappa, self._grip, self._hinge,
            self._drift, self._motion, self.is_running, self.alive, self._leaving, self._spin,
            self.run_speed * speed * self._speed_factor * self._light,
            self._curl * min(1.0, 0.25 + speed), self._climb(),
            float(self._perfusion), float(np.cos(self._flow_angle)), float(np.sin(self._flow_angle)),
            wall, margin, float(self.mean_run_duration), float(self.mean_tumble_duration),
            0.55 * min(1.0, 0.3 + speed), float(dt), n_sub, self._kernel_rng, self._crowd, self._press,
        )
        self._read_pose()

    # ── One step of the culture ──

    def step(self, dt: float = 1.0):
        """Advance growth, division, motion, attachment, death and the medium."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        self._accumulate_z_drift(dt)
        self._move_particles(dt)
        if len(self.x) == 0 or dt <= 0:
            self._time += dt
            return
        self._adopt_pose()
        growth = self._temp_growth_factor()
        speed = self._temp_speed_factor()
        if self._speed_now is None:
            self._speed_now = speed
        self._speed_now += (speed - self._speed_now) * _relax(dt, 1.2)

        self._elongate_filaments(dt, growth)
        self._attach_and_release(dt, growth)
        self._grow_and_push(dt, self._growth_rates(growth), self._speed_now)
        if self.chemotaxis_strength > 0 and self.chemotaxis_mode != "brw":
            self._drift_up_gradient(dt)
        self._apply_boundary()
        for i in np.flatnonzero(self.alive & (self.division_timer <= 0.0)):
            if self._drug_at(np.array([i]))[0] > 0.3:
                self.division_timer[i] = 0.0       # no new wall: grows on as a filament
            else:
                self._divide(i)
        self._drift_traits(dt, growth)
        self._move_nucleoids(dt)
        self._die(dt, growth)
        self._update_attractant(dt)
        self._update_gfp(dt)
        self._time += dt

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step."""
        self.step(dt)

    def _growth_rates(self, growth: float) -> np.ndarray:
        """Speed of the cell cycle of every cell: temperature, food, space."""
        n_alive = int(self.alive.sum())
        rate = np.where(self.alive, growth, 0.0)
        if n_alive >= self.max_cells:
            return np.zeros(len(rate))
        if self.chemostat_mode:
            # What flows in feeds only so many cells: growth slows as the field fills up
            rate /= 1.0 + (n_alive / (1.15 * self._chemostat_target)) ** 4
        else:
            rate *= max(0.08, 1.0 - (n_alive / float(self.max_cells)) ** 2)
        if self.chemostat_mode and getattr(self, "_well_boundary", None) is not None:
            # A closed well has no outflow: the culture runs into stationary phase
            room = min(float(self.max_cells) * 0.85, self._chemostat_target * 2.2)
            rate *= max(0.0, 1.0 - (n_alive / room) ** 4)
        # Cells in the middle of a colony get less food and are squeezed
        return rate / (1.0 + 0.10 * np.maximum(self._crowd - 2.5, 0.0) + 5.0 * self._press)

    def _drug_at(self, idx) -> np.ndarray:
        if not self._antibiotic_disks:
            return np.zeros(len(idx))
        ix = np.clip(self.x[idx], 0, self.width - 1).astype(int)
        iy = np.clip(self.y[idx], 0, self.height - 1).astype(int)
        return self._kill_zone[iy, ix]

    def _elongate_filaments(self, dt: float, growth: float) -> None:
        """Cells that cannot divide keep getting longer: in the cold, and under the drug."""
        temp = self._get_temperature()
        gain = np.zeros(len(self.x))
        if temp < 10.0:
            gain += 0.05 * (10.0 - temp) / 6.0
        if self._antibiotic_disks:
            stuck = (self.division_timer <= 1e-9) & (self._drug_at(np.arange(len(self.x))) > 0.3)
            gain += np.where(stuck, 0.7 / self.division_time * growth * (1.0 + self._cold_elongation), 0.0)
        grow = self.alive & (gain > 0.0) & (self._cold_elongation < 5.0)
        if np.any(grow):
            self._cold_elongation[grow] = np.minimum(self._cold_elongation[grow] + gain[grow] * dt, 5.0)

    # ── Settling on the glass and letting go ──

    def _attach_and_release(self, dt: float, growth: float) -> None:
        held = self.colony_id >= 0
        self._grip = np.where(held, np.minimum(self._grip + dt / self._SETTLE_TIME, 1.0),
                              np.maximum(self._grip - dt / self._RELEASE_TIME, 0.0))
        self._leaving &= (self.z < 4.0) | ~self.alive

        free = self.alive & ~held & ~self._leaving & (self._grip <= 0.0) & (self.z < 1.3)
        if np.any(free):
            # A swimmer that follows the glass sooner or later catches it with one pole
            rate = np.full(len(free), 0.022)
            if self.colony_mode:
                rate[self._has_neighbour(self.adhesion_radius)] = 2.0
            land = free & (self.rng.random(len(free)) < 1.0 - np.exp(-rate * dt))
            for i in np.flatnonzero(land):
                self._join_colony(i)

        if not (self.chemostat_mode and growth > 0.0):
            return
        n_held = int(np.count_nonzero(held & self.alive))
        room = 0.62 * self._chemostat_target
        over = max(0.0, n_held / room - 1.0)
        if getattr(self, "_well_boundary", None) is None:
            n_free = int(np.count_nonzero(~held))
            goal = 2.0 + float(np.clip(40.0 * (n_free / (0.38 * self._chemostat_target) - 1.0), 0.0, 25.0))
            # The pump changes its speed slowly, so nobody is ever jerked along
            self._perfusion += (goal - self._perfusion) * _relax(dt, 4.0)
        else:
            self._perfusion = 0.0
        # Cells at the rim or on top of a colony have few neighbours to hold on to
        ids = np.where(held, self.colony_id, 0)
        size = np.bincount(ids[held], minlength=1)[ids] if np.any(held) else np.zeros(len(ids))
        loose = np.clip((3.7 - self._crowd) / 2.0, 0.0, 1.0) + 0.5 * (self.z > 1.2)
        rate = loose * (0.0015 + 0.09 * np.clip((size - 75.0) / 60.0, 0.0, 3.0) + 0.5 * over) * min(1.0, 2.0 * growth)
        go = held & self.alive & (self._grip >= 1.0) & (size > 1)
        go &= self.rng.random(len(go)) < 1.0 - np.exp(-rate * dt)
        self._let_go(go)

    def _has_neighbour(self, radius: float) -> np.ndarray:
        """Cells near the glass with another such cell within ``radius``."""
        low = np.flatnonzero(self.alive & (self.z < 1.6))
        out = np.zeros(len(self.x), dtype=bool)
        if len(low) > 1:
            d2 = (self.x[low, None] - self.x[None, low]) ** 2 + (self.y[low, None] - self.y[None, low]) ** 2
            np.fill_diagonal(d2, np.inf)
            out[low] = d2.min(axis=1) < radius * radius
        return out

    def _join_colony(self, i: int) -> None:
        """Cell ``i`` settles, next to its nearest settled neighbour or on its own."""
        held = np.flatnonzero((self.colony_id >= 0) & self.alive)
        if len(held):
            d2 = (self.x[held] - self.x[i]) ** 2 + (self.y[held] - self.y[i]) ** 2
            k = int(np.argmin(d2))
            if d2[k] < self.adhesion_radius ** 2:
                self.colony_id[i] = self.colony_id[held[k]]
                return
        self.colony_id[i] = self._next_colony_id
        self._next_colony_id += 1

    def _let_go(self, mask) -> None:
        self.colony_id[mask] = -1
        self._leaving[mask] = True
        # Attached cells have no motion state of their own yet: flagella start from rest
        self._motion[mask, 0] = 0.0
        self.is_running[mask] = True
        n = int(np.count_nonzero(mask))
        self._motion[mask, 3] = self.rng.exponential(self.mean_run_duration, n) + 1.0

    def get_colony_stats(self) -> dict:
        """Get colony statistics for ground truth."""
        ids = self.colony_id[self.alive]
        _, counts = np.unique(ids[ids >= 0], return_counts=True)
        return {
            "n_colonies": int(len(counts)),
            "n_planktonic": int((ids < 0).sum()),
            "n_colony_cells": int(counts.sum()),
            "colony_sizes": sorted(counts.tolist(), reverse=True),
        }

    # ── Leaving and entering the field ──

    def _remove_cells(self, keep_mask: np.ndarray) -> None:
        """Compact all per-cell arrays to drop washed-out cells cleanly."""
        n_drop = int(np.count_nonzero(~keep_mask))
        if n_drop <= 0:
            return
        for name in self._CELL_ARRAYS:
            setattr(self, name, getattr(self, name)[keep_mask])
        self._total_washed_out += n_drop

    def _drift_up_gradient(self, dt: float) -> None:
        """Simple chemotaxis model: swimmers drift with the gradient."""
        free = np.flatnonzero(self.alive & (self._grip <= 0.0))
        if len(free) == 0 or self._attractant.max() <= 0.01:
            return
        gy, gx = np.gradient(self._attractant)
        ix = np.clip(self.x[free], 0, self.width - 1).astype(int)
        iy = np.clip(self.y[free], 0, self.height - 1).astype(int)
        k = self.chemotaxis_strength * dt
        self._shift(free, k * gx[iy, ix], k * gy[iy, ix])

    def _apply_boundary(self) -> None:
        """Edges of the world: swimmers leave the field of view and others come in.

        The sample continues beyond the simulated square. A swimmer that has left
        it completely is either washed out (when swimmers are plentiful) or stands in
        for one that enters from the opposite side.
        """
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            nx, ny, _, _, _ = wb.confine_points(self.x, self.y, margin=6.0)
            self._shift(np.arange(len(self.x)), np.asarray(nx) - self.x, np.asarray(ny) - self.y)
            return
        m = self._EXIT_MARGIN + 0.5 * self._cell_lengths(slice(None))
        out = (self.x < -m) | (self.x > self.width + m) | (self.y < -m) | (self.y > self.height + m)
        if not np.any(out):
            return
        gone = out & ((self.colony_id >= 0) | ~self.alive)
        if self.chemostat_mode and self.boundary_mode != "periodic":
            usual = 0.38 * self._chemostat_target
            p_out = float(np.clip((np.count_nonzero(self.colony_id < 0) / usual - 0.6) / 0.6, 0.0, 1.0))
            gone |= out & (self.rng.random(len(out)) < p_out)
        back = out & ~gone
        for i in np.flatnonzero(back):
            tx = self.width + m[i] if self.x[i] < -m[i] else -m[i] if self.x[i] > self.width + m[i] else self.x[i]
            ty = self.height + m[i] if self.y[i] < -m[i] else -m[i] if self.y[i] > self.height + m[i] else self.y[i]
            self._shift(np.array([i]), tx - self.x[i], ty - self.y[i])
        if np.any(gone):
            self._remove_cells(~gone)

    # ── Life and death ──

    def _drift_traits(self, dt: float, growth: float) -> None:
        """Sisters acquire their own traits gradually during the cycle."""
        rate = _relax(dt * growth, 0.4 * max(self.division_time, 1e-6))
        for trait, goal in self._DRIFTING_TRAITS:
            value = getattr(self, trait)
            value += (getattr(self, goal) - value) * rate

    def _move_nucleoids(self, dt: float | None) -> None:
        """Nucleoids elongate, split and settle at the centres of the future daughters.

        Up to eight lobes are followed. Early in the cycle they coincide in twos and
        fours; a filament, which replicates without dividing, spreads all of them out.
        ``dt=None`` puts them in place at once.
        """
        every = slice(None)
        phase = self._cell_phases(every)
        length = self._cell_lengths(every)
        radius = 0.5 * self._cell_widths(every)
        s = 0.115 + 0.135 * _smoothstep((phase - 0.05) / 0.70)
        t = 0.0575 * _smoothstep((phase - 0.60) / 0.40)
        bits = np.arange(raster.LOBES)
        half, quarter = np.where(bits & 4, 1.0, -1.0), np.where(bits & 2, 1.0, -1.0)
        normal = s[:, None] * half + t[:, None] * quarter
        even = (bits - 3.5) / 8.0 * 0.86
        f = _smoothstep(self._cold_elongation / 1.6)[:, None]
        along = (normal * (1.0 - f) + even * f) * length[:, None]
        size = length / (1.0 + self._cold_elongation) * (1.0 - 0.5 * phase) * 0.215
        if dt is None:
            rate = 1.0
        else:
            rate = _relax(dt, 1.5)
            keep = np.exp(-dt / 5.0)
            j = self._lobe_jitter
            j *= keep
            j += np.sqrt(1.0 - keep * keep) * self._motion_rng.standard_normal(j.shape)
        goal_u = along + 0.07 * self._lobe_jitter[:, :, 0]
        goal_v = 0.13 * radius[:, None] * self._lobe_jitter[:, :, 1]
        self._lobes[:, :, 0] += (goal_u - self._lobes[:, :, 0]) * rate
        self._lobes[:, :, 1] += (goal_v - self._lobes[:, :, 1]) * rate
        self._lobe_len += (size - self._lobe_len) * rate

    def _die(self, dt: float, growth: float) -> None:
        """Cells burst: under the antibiotic, and now and then without a visible reason."""
        if self._antibiotic_disks:
            i = np.flatnonzero(self.alive)
            self._damage[i] += 0.5 * dt * self._drug_at(i)
        burst = self.alive & (self._damage >= self._limit)
        burst |= (self.alive & (self._grip >= 1.0)
                  & (self.rng.random(len(self.alive)) < 1.0 - np.exp(-dt * np.sqrt(growth) / 2600.0)))
        for i in np.flatnonzero(burst):
            self.alive[i] = False
            self._limit[i] = self.rng.uniform(25.0, 90.0)     # s until the ghost comes off
            self._shed_fragments(i)
        # The wall gives way near the middle: a blister appears there before the end
        swell = 0.62 * _smoothstep((self._damage / np.maximum(self._limit, 1e-6) - 0.45) / 0.55) * self.alive
        dead = ~self.alive
        if np.any(dead):
            self._death_age[dead] += dt
            age = self._death_age[dead]
            self._ghost[dead] = _smoothstep((age - 0.3) / self._LYSIS_TIME)
            swell[dead] = 0.58 * _smoothstep(age / 0.7) * (1.0 - _smoothstep((age - 1.0) / 2.5))
            self._let_go(dead & (self.colony_id >= 0) & (self._death_age > self._limit))
        self._bulge += (swell - self._bulge) * _relax(dt, 0.35)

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
        width = float(self._cell_widths(one)[0])
        a, b = np.empty((dynamics.NODES, 3)), np.empty((dynamics.NODES, 3))
        dynamics.halves(self._nodes, int(i), 0.5 * width, length - width, a, b)
        lobes, jitter = self._lobes[i].copy(), self._lobe_jitter[i].copy()

        for name in self._CELL_ARRAYS:
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, arr[i:i + 1]]))
        j = len(self.x) - 1
        overshoot = float(self.division_timer[i])      # <= 0: division fell inside the step
        for k, side, nodes in ((i, -1.0, a), (j, 1.0, b)):
            self._nodes[k] = nodes
            self._texture_shift[k] = (self._texture_shift[k] + side * 0.25 * length) % 128.0
            self._wobble[k] += side * 2.1 * 0.25 * length
            # Each daughter takes the half of the nucleoid lobes on its side
            mine = np.repeat(np.arange(4) + (4 if side > 0 else 0), 2)
            self._lobes[k] = lobes[mine]
            self._lobes[k, :, 0] -= side * 0.25 * length
            self._lobe_jitter[k] = jitter[mine]

            # Length is inherited exactly. A filament is divided further, with little
            # growth in between, until its fragments are back to normal size.
            half = 0.5 * length / self._BASE_BIRTH_LENGTH
            sf = float(np.clip(self.size_factor[k], 0.72, 1.35))
            surplus = max(0.0, half / sf - 1.0)
            filament = surplus > 0.35
            self._cold_elongation[k] = surplus if filament else 0.0
            self.size_factor[k] = half / (1.0 + self._cold_elongation[k])
            dur = float(self._draw_cycle(1)[0])
            if filament:
                dur *= 0.35
                self._elongation[k] = 1.1
            else:
                self._elongation[k] = float(self._draw_elongation(self.size_factor[k:k + 1], self.rng)[0])
            self._cycle_duration[k] = dur
            self.division_timer[k] = max(dur + overshoot, 0.5 * dur)
            self._limit[k] = self._damage[k] + self.rng.exponential(1.0)

            rng = self.rng
            self._width_goal[k] = np.clip(0.8 * self.width_factor[k] + 0.2 + rng.normal(0, 0.032), 0.84, 1.18)
            self._curvature_goal[k] = np.clip(0.5 * self._cell_curvature[k] + rng.normal(0, 0.07), -0.22, 0.22)
            self._density_goal[k] = np.clip(0.65 * self._phase_density[k] + 0.35 + rng.normal(0, 0.065), 0.75, 1.22)
            self._gfp_goal[k] = np.clip(self._gfp_cell_factor[k] * np.exp(rng.normal(0.0, 0.22)), 0.20, 1.35)
            self._dapi_goal[k] = np.clip(self._dapi_cell_factor[k] * np.exp(rng.normal(0.0, 0.10)), 0.68, 1.45)
            if self.colony_id[k] >= 0:
                # New poles are not joined: neighbours and glass make the pair fold
                self._hinge[k] += float(rng.normal(0.0, 0.20))
        # Aggregates stay at the old pole they sit on; the other daughter starts clean
        # and may collect its own, at its old pole
        clean = j if self._inclusion_pole[i] < 0 else i
        self._inclusion[clean] = 0.0
        self._inclusion_pole[clean] = 1.0 if clean == j else -1.0
        self._inclusion_goal[clean] = self.rng.uniform(0.4, 1.0) if self.rng.random() < 0.12 else 0.0
        # Sisters share a heading at first and part at their next tumble
        self._motion[j, 3] = self.rng.exponential(0.6 * self.mean_run_duration)
        self._speed_factor[j] = np.clip(self._speed_factor[i] + self._motion_rng.normal(0.0, 0.08), 0.5, 1.5)
        self._read_pose()

    # ── Particles in the medium ──

    def _make_particles(self) -> None:
        """Bits of medium, vesicles and cell fragments floating at all heights."""
        rng = np.random.default_rng(self._seed + 606)
        n = int(240 * (self.width / 512.0) ** 2)
        r = np.clip(rng.lognormal(np.log(0.24), 0.45, n), 0.1, 0.9)
        self._particles = {
            "x": rng.uniform(-10, self.width + 10, n), "y": rng.uniform(-10, self.height + 10, n),
            "z": np.where(rng.random(n) < 0.3, rng.uniform(0.3, 3.0, n),
                          rng.uniform(0.3, dynamics.CHAMBER_HEIGHT - 0.3, n)),
            "vx": np.zeros(n), "vy": np.zeros(n), "vz": np.zeros(n),
            "r": r, "amount": r * rng.uniform(0.35, 1.1, n), "squash": rng.uniform(0.5, 1.0, n),
            "angle": rng.uniform(0, np.pi, n), "fresh": np.ones(n), "life": np.full(n, np.inf),
            "glow": np.where(rng.random(n) < 0.12, rng.uniform(0.1, 0.5, n), 0.0),
        }

    def _shed_fragments(self, i: int) -> None:
        """A bursting cell releases a few vesicles that drift away and dissolve."""
        rng = self._motion_rng
        n = int(rng.integers(3, 7))
        k = rng.integers(2, dynamics.NODES - 2, n)
        r = rng.uniform(0.10, 0.26, n)
        new = {
            "x": self._nodes[i, k, 0] + rng.normal(0, 0.25, n), "y": self._nodes[i, k, 1] + rng.normal(0, 0.25, n),
            "z": self._nodes[i, k, 2] + rng.uniform(0.2, 0.8, n),
            "vx": np.zeros(n), "vy": np.zeros(n), "vz": np.zeros(n),
            "r": r, "amount": r * rng.uniform(0.5, 1.1, n), "squash": rng.uniform(0.7, 1.0, n),
            "angle": rng.uniform(0, np.pi, n), "fresh": np.zeros(n), "life": rng.uniform(12.0, 40.0, n),
            "glow": np.full(n, 0.35 * float(self._gfp_levels(np.array([i]))[0])),
        }
        for name, v in new.items():
            self._particles[name] = np.concatenate([self._particles[name], v])

    def _move_particles(self, dt: float) -> None:
        """Brownian motion (velocities with a short memory) plus the flow at that height."""
        p = self._particles
        n_sub = max(1, int(np.ceil(dt / 0.2)))
        h = dt / n_sub
        keep = np.exp(-h / 0.4)
        spread = 0.75 * np.sqrt(0.24 / p["r"]) * np.sqrt(1.0 - keep * keep)
        c, s = np.cos(self._flow_angle), np.sin(self._flow_angle)
        for _ in range(n_sub):
            g = self._motion_rng.standard_normal((3, len(p["x"])))
            for v, q in zip(("vx", "vy", "vz"), g):
                p[v] = p[v] * keep + spread * q
            rel = np.clip(p["z"] / dynamics.CHAMBER_HEIGHT, 0.0, 1.0)
            u = self._perfusion * 4.0 * rel * (1.0 - rel)
            p["x"] = p["x"] + (p["vx"] + u * c) * h
            p["y"] = p["y"] + (p["vy"] + u * s) * h
            # glass and ceiling reflect
            z = np.abs(p["z"] + 0.7 * p["vz"] * h - 0.15) + 0.15
            top = dynamics.CHAMBER_HEIGHT - 0.15
            p["z"] = np.where(z > top, 2.0 * top - z, z)
        p["angle"] = p["angle"] + 0.6 * p["vx"] * dt
        p["life"] = p["life"] - dt
        goal = _smoothstep(p["life"] / 8.0)
        p["fresh"] = p["fresh"] + (goal - p["fresh"]) * _relax(dt, 0.8)
        # The medium goes on beyond the field: what drifts out is replaced on the other side
        for a, size in (("x", self.width), ("y", self.height)):
            p[a] = (p[a] + 10.0) % (size + 20.0) - 10.0
        done = p["life"] < -5.0
        if np.any(done):
            for name in p:
                p[name] = p[name][~done]

    # ── Viewport geometry and rendering ──

    def _viewport_transform(self) -> tuple[float, float, float, int, int]:
        """Return (ox, oy, scale, out_h, out_w) mapping world coords to viewport px."""
        out_w = int(self.viewport_width)
        out_h = int(self.viewport_height)
        fov_world = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        scale = out_w / fov_world
        cx = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w / 2.0
        cy = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h / 2.0
        return cx - 0.5 * fov_world, cy - 0.5 * out_h / scale, scale, out_h, out_w

    def _render_transmitted_fields(self):
        """Optical path of the sample for a rig with its own condenser."""
        self._adopt_pose()
        ox, oy, scale, h, w = self._viewport_transform()
        return self._renderer.render_transmitted_fields(self, ox, oy, scale, (h, w))

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Clean photon field without the dark level of the camera."""
        raw = self._render_viewport(mode_id).astype(np.float32, copy=False)
        if mode_id == 1:
            return np.maximum(raw - np.float32(self._renderer.GFP_BG), np.float32(0.0))
        if mode_id == 2 and not self._attractant_channel_active:
            return np.maximum(raw - np.float32(self._renderer.DAPI_BG), np.float32(0.0))
        return raw

    def _modular_spectral_postprocess(self, img, exposure, intensity):
        """Rig fluorescence: the focus is already in the picture, do not blur it again."""
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return img

    def _render(self, mode: int, ox: float, oy: float, scale: float, shape) -> np.ndarray:
        self._adopt_pose()
        r = self._renderer
        if mode == 1:
            return r.render_gfp(self, ox, oy, scale, shape)
        if mode == 2:
            draw = r.render_attractant if self._attractant_channel_active else r.render_dapi
            return draw(self, ox, oy, scale, shape)
        return r.render_phase(self, ox, oy, scale, shape)

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Picture of the active channel in the current field, float32 (H, W)."""
        ox, oy, scale, h, w = self._viewport_transform()
        return self._render(mode, ox, oy, scale, (h, w))

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """SimBase contract: the whole world as BGR uint8 (extra channels, fallback)."""
        if mode in self._extra_channels:
            ch = self._extra_channels[mode]
            if "render" in ch and callable(ch["render"]):
                return ch["render"]()
            return ch["image"]
        gray = self._render(mode, 0.0, 0.0, float(self.internal_scale), (self._ih, self._iw))
        return cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # ── Exposure, camera and device hooks ──

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Nothing to do: the lens model already images every height with its own defocus."""
        return img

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
            "heights": self.z[alive_mask].tolist(),          # µm above the glass, same order
            "n_attached": int(np.count_nonzero(self.colony_id[alive_mask] >= 0)),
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
