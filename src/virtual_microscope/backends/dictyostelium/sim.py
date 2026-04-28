"""
DictyosteliumSim — Dictyostelium discoideum collective aggregation simulator.

Simulates social amoebae that aggregate via cAMP-mediated chemotaxis:
  - Individual cells with random motility
  - Pacemaker cells emit periodic cAMP pulses that propagate as waves
  - Signal relay: cells amplify cAMP waves (excitable medium)
  - Chemotaxis: cells migrate up cAMP gradients → streaming → mound formation
  - cAMP field rendered as fluorescent reporter channel

Channels:
  - mode 0: Dark-field — cells as bright dots on dark background
  - mode 1: GFP fluorescence — GFP+ cell bodies
  - mode 2: cAMP reporter — cAMP field intensity

Usage via SimulationBridge:
    sim = DictyosteliumSim(n_cells=300, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class DictyosteliumSim(SimBase):
    """Dictyostelium discoideum aggregation simulation.

    Models the starvation response: scattered amoebae begin signaling via
    cAMP, form streams, and aggregate into mounds around pacemaker centers.
    """

    continuous = True

    STATE_VEGETATIVE = 0
    STATE_STREAMING = 1
    STATE_AGGREGATED = 2

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 300,
        n_pacemakers: int = 3,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        # cAMP wave parameters
        relay_radius: float = 40.0,     # cell-to-cell signaling radius (world px)
        relay_refractory: int = 8,      # refractory period after relay (steps)
        pulse_period: int = 10,         # steps between pacemaker pulses
        # Cell motility
        random_speed: float = 0.8,      # random walk speed (px/step)
        chemo_speed: float = 3.0,       # max chemotaxis speed (px/step)
        # cAMP field (for visualization + gradient computation)
        camp_diffusion: float = 15.0,   # field diffusion coefficient
        camp_decay: float = 0.03,       # field decay rate per step
        camp_reporter_gain: float = 1.0,  # multiplier for cAMP reporter brightness
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=2,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,      # GFP
                ("mScarlet3(569/582)", "ORANGE"): 2,   # cAMP-reporter
            },
        )

        self._seed = seed  # Saved for reset_sample()
        self._noise_rng = np.random.default_rng(seed + 7777)
        self._step_count = 0
        self.n_cells = n_cells

        # Auto-step dt override
        self.auto_step_dt = 1.0

        # Temperature
        self._temperature = 22.0

        # ── Cell state arrays ──
        margin = 30
        self._cell_x = self.rng.uniform(margin, world_size - margin, n_cells).astype(np.float64)
        self._cell_y = self.rng.uniform(margin, world_size - margin, n_cells).astype(np.float64)
        self._cell_state = np.full(n_cells, self.STATE_VEGETATIVE, dtype=np.int32)
        self._cell_gfp = self.rng.random(n_cells) < 0.7
        self._cell_size = self.rng.uniform(3.0, 5.0, n_cells)
        self._cell_heading = self.rng.uniform(0, 2 * np.pi, n_cells)

        # Excitable relay state per cell
        self._cell_excited = np.zeros(n_cells, dtype=bool)     # currently firing
        self._cell_refractory = np.zeros(n_cells, dtype=np.float64)
        self._relay_radius = relay_radius
        self._relay_refractory = relay_refractory
        self._random_speed = random_speed
        self._chemo_speed = chemo_speed
        self._cell_streaming_time = np.zeros(n_cells, dtype=np.int32)

        # Per-cell chemotactic direction: persistent gradient toward wave source
        self._chemo_dx = np.zeros(n_cells, dtype=np.float64)
        self._chemo_dy = np.zeros(n_cells, dtype=np.float64)
        self._wave_source_x = np.zeros(n_cells, dtype=np.float64)  # best-known source position
        self._wave_source_y = np.zeros(n_cells, dtype=np.float64)
        self._has_source = np.zeros(n_cells, dtype=bool)

        # ── Pacemakers ──
        self._n_pacemakers = n_pacemakers
        self._pacemaker_indices = self._select_pacemakers(n_pacemakers)
        # pulse_period accepts a scalar (uniform) or a length-n_pacemakers
        # sequence (per-pm periods). Per-pm support enables multi-source
        # pick-slowest tasks (transfer of cardio→calcium recipe).
        self._pulse_periods = self._resolve_pulse_periods(pulse_period, n_pacemakers)
        self._pacemaker_timer = self.rng.uniform(0, self._pulse_periods, n_pacemakers).astype(np.float64)
        # Scalar back-compat: kept for the dark-field ring age-decay tau
        # where a single representative period is enough.
        self._pulse_period = float(self._pulse_periods.mean())

        # ── Wave ring history (for dark-field OD visualization) ──
        # Each entry: (pacemaker_x, pacemaker_y, pulse_time)
        self._pulse_history: list[tuple[float, float, float]] = []
        self._wave_speed = relay_radius * 0.8  # apparent wave speed (world px/step)
        self._wave_ring_width = 30.0  # width of each OD ring (world px)
        self._wave_accum = 0.0  # accumulates dt; fires one hop per sim-second

        # ── cAMP visualization field ──
        self._field_scale = 4
        self._fw = world_size // self._field_scale
        self._fh = world_size // self._field_scale
        self._camp = np.zeros((self._fh, self._fw), dtype=np.float64)
        self._camp_diffusion = camp_diffusion
        self._camp_decay = camp_decay
        self._camp_reporter_gain = camp_reporter_gain

        # ── Mound tracking ──
        self._mound_centers = []

        # ── SLM optogenetics (bPAC: light → cAMP) ──
        self._slm_mask = None  # world-coordinate bool mask
        self._slm_excitation_strength = 5.0  # cAMP units per illuminated step

        # ── Optical pipeline ──
        p = OpticalPipeline()
        self._pipeline = {0: p, 1: p, 2: p}

    def _select_pacemakers(self, n: int) -> np.ndarray:
        """Select well-spaced pacemaker cells using farthest-first."""
        if n <= 0:
            return np.array([], dtype=np.int32)

        cx, cy = self.width / 2, self.height / 2
        dists_to_center = np.hypot(self._cell_x - cx, self._cell_y - cy)
        # Pick from inner 2/3 of the field
        candidates = np.argsort(dists_to_center)[:self.n_cells * 2 // 3]
        selected = [self.rng.choice(candidates)]

        for _ in range(n - 1):
            min_dists = np.full(self.n_cells, np.inf)
            for s in selected:
                d = np.hypot(self._cell_x - self._cell_x[s],
                             self._cell_y - self._cell_y[s])
                min_dists = np.minimum(min_dists, d)
            for s in selected:
                min_dists[s] = -1
            selected.append(int(np.argmax(min_dists)))

        return np.array(selected, dtype=np.int32)

    @staticmethod
    def _resolve_pulse_periods(value, n: int) -> np.ndarray:
        """Coerce pulse_period (scalar or sequence) to a length-n float array."""
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
        if arr.size == 1:
            arr = np.full(n, float(arr.item()))
        elif arr.size != n:
            raise ValueError(
                f"pulse_period sequence has length {arr.size}, expected {n} "
                f"(one per pacemaker)"
            )
        if (arr <= 0).any():
            raise ValueError("pulse_period entries must be > 0")
        return arr

    def set_pacemaker_periods(self, periods) -> None:
        """Override per-pacemaker pulse periods at runtime.

        Enables asymmetric pacemaker rates for multi-source pick-slowest
        transfer tests. Resets each pacemaker's timer to a uniform random
        offset within its new period so the first fire isn't synchronised.
        """
        self._pulse_periods = self._resolve_pulse_periods(periods, self._n_pacemakers)
        self._pacemaker_timer = self.rng.uniform(0, self._pulse_periods,
                                                 self._n_pacemakers).astype(np.float64)
        self._pulse_period = float(self._pulse_periods.mean())

    # ── Temperature ──

    def _temp_rate_factor(self) -> float:
        temp = self._temperature
        if temp < 10:
            return 0.1
        factor = 2.0 ** ((temp - 22) / 10.0)
        if temp > 30:
            factor *= max(0.1, 1.0 - (temp - 30) * 0.15)
        return factor

    def _apply_slm_excitation(self):
        """Excite cells under SLM illumination (bPAC optogenetics).

        Light-activated adenylyl cyclase produces cAMP locally, exciting
        illuminated cells and making them act as artificial signal sources.
        The centroid of the illuminated region becomes the wave source.
        """
        if self._slm_mask is None:
            return

        # Find illuminated region centroid
        ys, xs = np.where(self._slm_mask)
        if len(xs) == 0:
            return
        src_x = float(np.mean(xs))
        src_y = float(np.mean(ys))

        # Excite non-refractory cells within illuminated region
        for i in range(self.n_cells):
            ix = int(self._cell_x[i])
            iy = int(self._cell_y[i])
            if (0 <= ix < self.width and 0 <= iy < self.height
                    and self._slm_mask[iy, ix]
                    and self._cell_refractory[i] <= 0):
                self._cell_excited[i] = True
                self._cell_refractory[i] = self._relay_refractory
                self._wave_source_x[i] = src_x
                self._wave_source_y[i] = src_y
                self._has_source[i] = True

        # Also deposit cAMP on the field for visualization
        camp_ys = ys // self._field_scale
        camp_xs = xs // self._field_scale
        camp_ys = np.clip(camp_ys, 0, self._fh - 1)
        camp_xs = np.clip(camp_xs, 0, self._fw - 1)
        np.add.at(self._camp, (camp_ys, camp_xs), self._slm_excitation_strength / len(xs))

    # ── Dynamics ──

    def step(self, dt: float = 1.0):
        """Advance simulation by one time step."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        self._time += dt
        self._step_count += 1

        temp_factor = self._temp_rate_factor()

        # Z-drift
        self._accumulate_z_drift(dt)

        # 1. SLM optogenetic stimulation (bPAC: light → local cAMP)
        if self._slm_mask is not None:
            self._apply_slm_excitation()

        # 2. Pacemaker pulses: excite nearby cells
        self._pacemaker_step(temp_factor, dt)

        # 3. Wave propagation: one relay hop per sim-second.
        # Accumulator ensures the same apparent wave speed regardless of tick rate.
        self._wave_accum += dt
        while self._wave_accum >= 1.0:
            self._wave_accum -= 1.0
            self._wave_propagation_step()

        # 4. Update cAMP field (for visualization + gradient)
        self._update_camp_field(dt, temp_factor)

        # 5. Chemotaxis: move cells toward cAMP sources
        self._move_cells(dt, temp_factor)

        # 6. Update cell states
        self._update_states()

        # 7. Decrement refractory counters (dt-scaled)
        mask = self._cell_refractory > 0
        self._cell_refractory[mask] -= dt

    def _pacemaker_step(self, temp_factor: float, dt: float = 1.0):
        """Pacemaker cells periodically excite nearby cells."""
        for i, cell_idx in enumerate(self._pacemaker_indices):
            self._pacemaker_timer[i] -= dt
            if self._pacemaker_timer[i] <= 0:
                self._pacemaker_timer[i] = self._pulse_periods[i]
                # Excite this cell (trigger relay cascade)
                if self._cell_refractory[cell_idx] <= 0:
                    self._cell_excited[cell_idx] = True
                    self._cell_refractory[cell_idx] = self._relay_refractory
                    # Pacemaker is its own wave source
                    self._wave_source_x[cell_idx] = self._cell_x[cell_idx]
                    self._wave_source_y[cell_idx] = self._cell_y[cell_idx]
                    self._has_source[cell_idx] = True
                    # Record pulse for dark-field wave ring visualization
                    self._pulse_history.append((
                        float(self._cell_x[cell_idx]),
                        float(self._cell_y[cell_idx]),
                        self._time,
                    ))
        # Prune old pulses (keep only those whose wavefront is still in field)
        max_radius = self.width * 1.5
        self._pulse_history = [
            (px, py, pt) for px, py, pt in self._pulse_history
            if (self._time - pt) * self._wave_speed < max_radius
        ]

    def _wave_propagation_step(self):
        """Propagate cAMP wave: excited cells excite non-refractory neighbors.

        The wavefront advances one hop per step. Old excited cells are cleared
        and replaced by newly excited neighbors, creating a propagating wave
        at ~relay_radius px per step (limited by refractory period to prevent
        backward propagation).
        """
        excited_idx = np.where(self._cell_excited)[0]
        if len(excited_idx) == 0:
            return

        new_excited = np.zeros(self.n_cells, dtype=bool)

        for ei in excited_idx:
            ex, ey = self._cell_x[ei], self._cell_y[ei]
            dx = self._cell_x - ex
            dy = self._cell_y - ey
            dists = np.sqrt(dx * dx + dy * dy)

            # Excite non-refractory, non-excited cells within radius
            can_relay = ((dists < self._relay_radius)
                         & (self._cell_refractory <= 0)
                         & ~self._cell_excited)
            new_excited |= can_relay

            # Propagate wave source info: newly excited cells inherit the
            # source position from the cell that excited them.
            # This means all cells in a wave trace back to the pacemaker.
            src_x = self._wave_source_x[ei] if self._has_source[ei] else ex
            src_y = self._wave_source_y[ei] if self._has_source[ei] else ey
            newly_relayed = can_relay & ~self._has_source
            self._wave_source_x[newly_relayed] = src_x
            self._wave_source_y[newly_relayed] = src_y
            self._has_source[newly_relayed] = True

        # Clear old wavefront (they've already propagated)
        self._cell_excited[:] = False
        # Set new wavefront
        self._cell_excited[new_excited] = True
        self._cell_refractory[new_excited] = self._relay_refractory

        # Transition vegetative → streaming on first excitation
        veg_and_excited = new_excited & (self._cell_state == self.STATE_VEGETATIVE)
        self._cell_state[veg_and_excited] = self.STATE_STREAMING

    def _update_camp_field(self, dt: float, temp_factor: float):
        """Update cAMP visualization field from excited cells."""
        # Add cAMP at excited cell positions
        excited_idx = np.where(self._cell_excited)[0]
        for i in excited_idx:
            fx = int(self._cell_x[i] / self._field_scale)
            fy = int(self._cell_y[i] / self._field_scale)
            fx = np.clip(fx, 1, self._fw - 2)
            fy = np.clip(fy, 1, self._fh - 2)
            for ddx in range(-1, 2):
                for ddy in range(-1, 2):
                    w = 3.0 if (ddx == 0 and ddy == 0) else 1.0
                    self._camp[fy + ddy, fx + ddx] += w

        # Diffuse
        sigma = np.sqrt(2 * self._camp_diffusion * dt * temp_factor) / self._field_scale
        if sigma > 0.3:
            self._camp = cv2.GaussianBlur(
                self._camp, (0, 0), sigma, borderType=cv2.BORDER_REFLECT
            )
        # Decay
        self._camp *= (1.0 - self._camp_decay * dt * temp_factor)
        np.clip(self._camp, 0, 30.0, out=self._camp)

    def _move_cells(self, dt: float, temp_factor: float):
        """Move cells: random walk + chemotaxis toward aggregation centers."""
        for i in range(self.n_cells):
            if self._cell_state[i] == self.STATE_AGGREGATED:
                # Slow drift toward wave source (mound coalescence)
                if self._has_source[i]:
                    dx_src = self._wave_source_x[i] - self._cell_x[i]
                    dy_src = self._wave_source_y[i] - self._cell_y[i]
                    dist_src = np.hypot(dx_src, dy_src) + 1e-8
                    drift = 0.5 * temp_factor * min(1.0, dist_src / 20.0)
                    self._cell_x[i] += drift * (dx_src / dist_src) + self.rng.normal(0, 0.1)
                    self._cell_y[i] += drift * (dy_src / dist_src) + self.rng.normal(0, 0.1)
                else:
                    self._cell_x[i] += self.rng.normal(0, 0.15)
                    self._cell_y[i] += self.rng.normal(0, 0.15)
                continue

            # Chemotaxis toward known wave source (pacemaker center)
            if self._has_source[i]:
                dx_src = self._wave_source_x[i] - self._cell_x[i]
                dy_src = self._wave_source_y[i] - self._cell_y[i]
                dist_src = np.hypot(dx_src, dy_src) + 1e-8
                chemo_vx = self._chemo_speed * (dx_src / dist_src) * temp_factor
                chemo_vy = self._chemo_speed * (dy_src / dist_src) * temp_factor
                # Slow down as cell approaches source
                chemo_strength = min(1.0, dist_src / 30.0)
                chemo_vx *= chemo_strength
                chemo_vy *= chemo_strength
            else:
                chemo_vx = 0.0
                chemo_vy = 0.0

            # Random walk with persistence
            self._cell_heading[i] += self.rng.normal(0, 0.4)
            rand_vx = self._random_speed * np.cos(self._cell_heading[i]) * temp_factor
            rand_vy = self._random_speed * np.sin(self._cell_heading[i]) * temp_factor

            # Streaming cells: strong chemotaxis, weak random
            if self._cell_state[i] == self.STATE_STREAMING:
                vx = chemo_vx * 1.0 + rand_vx * 0.2
                vy = chemo_vy * 1.0 + rand_vy * 0.2
            else:
                vx = chemo_vx * 0.3 + rand_vx * 1.0
                vy = chemo_vy * 0.3 + rand_vy * 1.0

            self._cell_x[i] += vx * dt
            self._cell_y[i] += vy * dt

            # Boundary reflection
            margin = 10
            if self._cell_x[i] < margin:
                self._cell_x[i] = margin + 1
                self._cell_heading[i] = self.rng.uniform(-np.pi / 2, np.pi / 2)
            elif self._cell_x[i] > self.width - margin:
                self._cell_x[i] = self.width - margin - 1
                self._cell_heading[i] = self.rng.uniform(np.pi / 2, 3 * np.pi / 2)
            if self._cell_y[i] < margin:
                self._cell_y[i] = margin + 1
                self._cell_heading[i] = self.rng.uniform(0, np.pi)
            elif self._cell_y[i] > self.height - margin:
                self._cell_y[i] = self.height - margin - 1
                self._cell_heading[i] = self.rng.uniform(-np.pi, 0)

    def _update_states(self):
        """Update cell states: streaming cells with enough neighbors → aggregated."""
        streaming_mask = self._cell_state == self.STATE_STREAMING
        self._cell_streaming_time[streaming_mask] += 1

        for i in range(self.n_cells):
            if self._cell_state[i] != self.STATE_STREAMING:
                continue
            if self._cell_streaming_time[i] < 20:
                continue

            dx = self._cell_x - self._cell_x[i]
            dy = self._cell_y - self._cell_y[i]
            dists = np.sqrt(dx * dx + dy * dy)
            nearby = (dists < 20) & (self._cell_state >= self.STATE_STREAMING)
            neighbors = np.sum(nearby) - 1

            if neighbors >= 6:
                self._cell_state[i] = self.STATE_AGGREGATED

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — SLM mask is cached between snaps."""
        self.step(dt)

    # ── Rendering ──

    def _cell_shape(self, i: int) -> tuple:
        """Return (major_axis, minor_axis, angle_deg) for cell i.

        Streaming cells elongate along their heading (real Dictyostelium
        stretch from ~10µm round to ~15-20µm polarized during chemotaxis).
        Excited cells momentarily round up (cAMP response).
        """
        r = max(2, self._s(self._cell_size[i]))
        angle = self._cell_heading[i] * 180 / np.pi

        if self._cell_state[i] == self.STATE_AGGREGATED:
            r = int(r * 1.3)
            aspect = 0.7 + 0.15 * abs(np.sin(i * 0.37))
        elif self._cell_state[i] == self.STATE_STREAMING:
            if self._cell_excited[i]:
                aspect = 0.8
            else:
                aspect = 0.45 + 0.1 * abs(np.sin(i * 0.37))
            r = int(r * 1.15)
        else:
            aspect = 0.6 + 0.3 * abs(np.sin(self._cell_heading[i] + i * 0.1))

        axes = (r, max(2, int(r * aspect)))
        return axes, angle

    def _amoeboid_contour(self, i: int) -> np.ndarray | None:
        """Generate irregular amoeboid contour with pseudopod bumps.

        Real Dictyostelium cells have 1-3 pseudopods extending from an
        irregular cell body — NOT smooth ellipses. This creates a polygon
        contour with bumps along the leading edge.
        Returns int32 array of shape (N, 1, 2) for cv2.fillPoly, or None if
        cell is too small at current scale.
        """
        axes, angle_deg = self._cell_shape(i)
        major, minor = axes
        if major < 3:
            return None

        angle_rad = angle_deg * np.pi / 180.0
        cx = self._s(self._cell_x[i])
        cy = self._s(self._cell_y[i])

        # Per-cell deterministic seed for consistent shape per cell
        seed_val = (i * 7919 + 3571) & 0xFFFFFF
        local_rng = np.random.default_rng(seed_val)

        # Base ellipse with angular perturbation
        n_pts = 24
        theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)

        # Radial perturbation: smooth bumps for pseudopods
        # Streaming/vegetative cells get 1-3 pseudopod lobes
        state = self._cell_state[i]
        if state == self.STATE_AGGREGATED:
            # Compact in mound — minimal perturbation
            n_lobes = 0
            perturb_amp = 0.08
        elif state == self.STATE_STREAMING:
            # Leading pseudopod at front + smaller lateral ones
            n_lobes = 1 + int(local_rng.random() < 0.4)  # 1-2 lobes
            perturb_amp = 0.20
        else:
            # Vegetative: 1-3 pseudopods, more irregular
            n_lobes = 1 + int(local_rng.random() * 2.5)  # 1-3 lobes
            perturb_amp = 0.25

        # Smooth base perturbation (general irregularity)
        r_perturb = np.ones(n_pts)
        harmonics = local_rng.normal(0, perturb_amp, 4)
        phases = local_rng.uniform(0, 2 * np.pi, 4)
        for h_idx in range(4):
            freq = h_idx + 2
            r_perturb += harmonics[h_idx] * np.cos(freq * theta + phases[h_idx])

        # Add pseudopod lobes (bumps in specific directions)
        for lobe in range(n_lobes):
            if lobe == 0:
                # Leading pseudopod: in direction of heading (theta=0 in cell frame)
                lobe_angle = 0.0 + local_rng.normal(0, 0.3)
                lobe_width = 0.6  # radians
                lobe_height = 0.35 + local_rng.random() * 0.2
            else:
                # Lateral pseudopods
                lobe_angle = local_rng.uniform(-np.pi, np.pi)
                lobe_width = 0.5
                lobe_height = 0.15 + local_rng.random() * 0.15

            # Smooth bump using cos²
            d_angle = np.arctan2(np.sin(theta - lobe_angle),
                                 np.cos(theta - lobe_angle))
            bump = np.maximum(0, np.cos(d_angle / lobe_width * np.pi / 2)) ** 2
            bump[np.abs(d_angle) > lobe_width] = 0
            r_perturb += bump * lobe_height

        # Construct contour in cell-local frame, then rotate
        rx = major * r_perturb * np.cos(theta)
        ry = minor * r_perturb * np.sin(theta)

        # Rotate to heading
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        px = cx + (rx * cos_a - ry * sin_a)
        py = cy + (rx * sin_a + ry * cos_a)

        pts = np.stack([px, py], axis=-1).astype(np.int32)
        return pts.reshape(-1, 1, 2)

    def _compute_od_wave_overlay(self) -> np.ndarray | None:
        """Compute analytical OD wave rings for dark-field visualization.

        Real Dictyostelium dark-field OD waves (Siegert/Weijer 1991,
        Cell Sci 93:325; Lee et al 1996, Curr Biol 5:1119) appear as
        narrow expanding annular bands ~50-100 µm wide, NOT filled
        discs.  Profile across the wavefront (radially):

          ahead of front (delta < 0):   small dark dip from cell cringe
          AT the front (delta ≈ 0):     bright peak from cell elongation
          behind front (delta > 0):     narrow bright trail decaying
                                        fast (refractory recovery)

        We model the wavefront as a TIGHT Gaussian centered on delta=0
        (so brightness lives in a band ~ring_width wide on both sides
        of the front, not a filled half-disc inward).  A small dark
        precursor sits just ahead.

        Wave collision annihilation: each pixel is assigned to its
        nearest pacemaker (Voronoi territory) and only renders waves
        from that pacemaker, creating natural collision boundaries.

        Computed at world resolution, then upscaled.

        Returns internal-resolution float32 image, or None.
        """
        if not self._pulse_history:
            return None

        s = self.internal_scale
        h, w = self.height, self.width

        yy, xx = np.ogrid[0:h, 0:w]

        # --- Build soft pacemaker territory weights (no hard angular
        # Voronoi cuts: real cAMP wave collisions destructively
        # interfere over a finite distance, not at a sharp polygon
        # edge). Each pacemaker gets a per-pixel weight = softmax over
        # negative squared-distances. The temperature controls how
        # tightly each pacemaker dominates its own basin; large
        # temperature ⇒ fully shared, small ⇒ hard Voronoi. We pick a
        # temperature on the order of (territory_radius / 6)² so the
        # transition zone is ~1/3 of a typical territory radius wide.
        pm_positions = []
        pm_lookup = {}
        for px, py, _pt in self._pulse_history:
            key = (round(px, 1), round(py, 1))
            if key not in pm_lookup:
                pm_lookup[key] = len(pm_positions)
                pm_positions.append((px, py))

        n_pm = len(pm_positions)
        if n_pm == 1:
            soft_territory = np.ones((1, h, w), dtype=np.float32)
        else:
            # Stack squared distances per pacemaker
            d2_stack = np.empty((n_pm, h, w), dtype=np.float32)
            for pm_idx, (px, py) in enumerate(pm_positions):
                d2_stack[pm_idx] = (
                    ((xx - px).astype(np.float32)) ** 2 +
                    ((yy - py).astype(np.float32)) ** 2
                )
            # Softmax over negative scaled squared-distance with a
            # temperature ~(W/8)² so the seam transition spans ~W/8 px
            # on either side of the equidistant locus.
            T = (self.width / 8.0) ** 2
            scaled = -d2_stack / T
            # Numerical stability: subtract max across pacemakers
            scaled -= scaled.max(axis=0, keepdims=True)
            exps = np.exp(scaled)
            soft_territory = exps / np.maximum(exps.sum(axis=0, keepdims=True), 1e-6)

        # --- Render waves, respecting territories ---
        overlay = np.zeros((h, w), dtype=np.float32)
        # Tight band: full bright FWHM ~ 2.355 * ring_sigma.
        # ring_width=30 → leading ring_sigma=12 → FWHM≈28 px.
        ring_sigma = self._wave_ring_width / 2.5
        # Asymmetric trail: brightness behind the front decays a bit
        # slower than ahead (refractory recovery is gradual).
        trail_sigma = self._wave_ring_width / 1.6
        # Narrow dark precursor just ahead of the front.
        precursor_sigma = self._wave_ring_width / 3.5

        for px, py, pt in self._pulse_history:
            dt_elapsed = self._time - pt
            if dt_elapsed < 0.5:
                continue

            front_r = dt_elapsed * self._wave_speed

            dist = np.sqrt(
                ((xx - px).astype(np.float32)) ** 2 +
                ((yy - py).astype(np.float32)) ** 2
            )

            delta = front_r - dist  # >0 inside (behind) front, <0 outside (ahead)

            # Bright wavefront: Gaussian centered on delta=0, with the
            # trailing side (delta > 0) using a wider sigma to mimic the
            # asymmetric refractory tail.
            sigma_band = np.where(delta >= 0, trail_sigma, ring_sigma).astype(np.float32)
            bright = np.exp(-0.5 * (delta / sigma_band) ** 2)

            # Dark precursor: only just ahead of the front (delta<0)
            dark = np.exp(-0.5 * (delta / precursor_sigma) ** 2)
            dark *= (delta < 0).astype(np.float32)

            ring = bright * 18.0 - dark * 5.0

            # Radial brightness falloff (light scattering attenuates
            # over distance) — gentle so distant rings stay visible.
            ring *= np.exp(-dist / (self.width * 1.2))
            # Age decay
            ring *= np.exp(-dt_elapsed / (self._pulse_period * 5))

            key = (round(px, 1), round(py, 1))
            pm_idx = pm_lookup[key]
            # Soft-territory weighting blends adjacent waves smoothly
            # along their collision zone instead of cutting them at a
            # hard angular boundary.
            overlay += ring * soft_territory[pm_idx]

        overlay = np.clip(overlay, -6, 22)

        # Upscale to internal resolution
        if s > 1:
            overlay = cv2.resize(overlay, (self._iw, self._ih),
                                 interpolation=cv2.INTER_LINEAR)
        return overlay

    def _render_darkfield(self) -> np.ndarray:
        """Render dark-field: cells as bright scattering objects on dark background.

        Real dark-field Dictyostelium imaging:
        - Dark substrate with faint agar texture (position-seeded)
        - OD waves as broad brightness modulation bands
        - Individual cells scatter light → bright edges, dimmer centers
        - Nucleus visible as darker region within bright cell body
        - Streaming cells connected by pseudopod extensions
        - Excited cells momentarily brighter (cringe/rounding increases scattering)
        """
        s = self.internal_scale

        # 1. Agar substrate: position-seeded heterogeneous texture
        # Real dark-field on a Dicty/agar plate is NOT uniform — there are:
        #   - large slow brightness variations (refractive-index streaks,
        #     uneven lawn density)
        #   - sparse debris specks (bacterial fragments, dust)
        #   - occasional micro-bubbles trapped in agar (faint bright rings)
        #   - rare scratches from inoculation
        img = self._render_agar_substrate()

        # 2. OD wave overlay
        if self._pulse_history:
            wave_overlay = self._compute_od_wave_overlay()
            if wave_overlay is not None:
                img += wave_overlay

        # 3. Draw pseudopod streams UNDER cells (so cells draw on top)
        self._draw_streams(img)

        # 4. Draw cells with dark-field scattering and internal structure
        for i in range(self.n_cells):
            cx = self._s(self._cell_x[i])
            cy = self._s(self._cell_y[i])
            axes, angle_deg = self._cell_shape(i)

            # Base scattering intensity depends on state
            if self._cell_state[i] == self.STATE_AGGREGATED:
                body_int = 160
                edge_int = 210
            elif self._cell_state[i] == self.STATE_STREAMING:
                body_int = 130 if not self._cell_excited[i] else 160
                edge_int = 180 if not self._cell_excited[i] else 210
            else:
                body_int = 85 if not self._cell_excited[i] else 115
                edge_int = 120 if not self._cell_excited[i] else 155

            contour = self._amoeboid_contour(i)
            if contour is not None:
                # Fill cell body
                cv2.fillPoly(img, [contour], float(body_int))

                # Per-cell granularity: 5-9 small bright/dim refractile
                # vesicles + food-vacuole specks scattered inside the
                # body. Real DF Dictyostelium cytoplasm shows internal
                # contrast — granules and vacuoles scatter light.
                # Without these, the body fill looks like a flat painted
                # disc — a cheap-fakes signal.
                cell_rng = np.random.default_rng(int(i) * 631 + 13)
                n_grain = int(cell_rng.integers(5, 10))
                ang_rad = angle_deg * np.pi / 180.0
                cos_a, sin_a = np.cos(ang_rad), np.sin(ang_rad)
                gx_local = cell_rng.uniform(-0.7, 0.7, n_grain) * axes[0]
                gy_local = cell_rng.uniform(-0.7, 0.7, n_grain) * axes[1]
                gx = cx + (gx_local * cos_a - gy_local * sin_a)
                gy = cy + (gx_local * sin_a + gy_local * cos_a)
                # Mix of brighter (refractile vesicles) and dimmer
                # (food vacuoles) granules.
                grain_signs = cell_rng.choice([-1.0, 1.0], n_grain,
                                              p=[0.4, 0.6])
                grain_amp = cell_rng.uniform(0.20, 0.45, n_grain)
                grain_int = body_int + grain_signs * grain_amp * body_int
                grain_r = max(1, int(s * 0.55))
                for gx_i, gy_i, gi in zip(gx, gy, grain_int):
                    cv2.circle(
                        img,
                        (int(gx_i), int(gy_i)),
                        grain_r,
                        float(np.clip(gi, 0, 255)),
                        -1,
                        lineType=cv2.LINE_AA,
                    )

                # Bright edge (dark-field: edges scatter more) — vary
                # along the contour so the outline is brighter on the
                # leading edge (where the cell is pushing forward and
                # piling up cortex) and dimmer on the trailing edge.
                # Avoids the uniform painted-outline look.
                pts = contour.reshape(-1, 2).astype(np.float32)
                # angle of each contour point relative to cell heading
                vx = pts[:, 0] - cx
                vy = pts[:, 1] - cy
                pt_angle = np.arctan2(vy, vx) - ang_rad
                # leading-edge brightness boost (cos ~ 1 ahead, -1 behind)
                edge_mod = 1.0 + 0.20 * np.cos(pt_angle)
                # add small per-point jitter so the line isn't perfectly
                # smooth in intensity
                edge_mod *= cell_rng.uniform(0.85, 1.05, len(pts))
                # Draw outline as a series of short segments with varying
                # intensity rather than a single uniform polylines call.
                for k in range(len(pts)):
                    p1 = pts[k]
                    p2 = pts[(k + 1) % len(pts)]
                    seg_int = float(min(255.0, edge_int * edge_mod[k]))
                    cv2.line(
                        img,
                        (int(p1[0]), int(p1[1])),
                        (int(p2[0]), int(p2[1])),
                        seg_int,
                        max(1, s // 2),
                        lineType=cv2.LINE_AA,
                    )

                # Outer bright halo (scattering fringe) — keep but
                # modulate the same way for visual consistency.
                halo_pts = contour.copy().astype(np.float64)
                centroid = halo_pts.mean(axis=0)
                halo_pts = centroid + (halo_pts - centroid) * 1.15
                halo_pts_i = halo_pts.astype(np.int32).reshape(-1, 2)
                halo_int_base = float(min(255, edge_int * 1.1))
                for k in range(len(halo_pts_i)):
                    p1 = halo_pts_i[k]
                    p2 = halo_pts_i[(k + 1) % len(halo_pts_i)]
                    cv2.line(
                        img,
                        (int(p1[0]), int(p1[1])),
                        (int(p2[0]), int(p2[1])),
                        halo_int_base * float(edge_mod[k]),
                        1,
                        lineType=cv2.LINE_AA,
                    )

                # Nucleus: darker irregular oval near cell center.
                # Real Dicty nuclei in DF show as a soft dark patch — not
                # a perfect dot. Use rotated ellipse with per-cell
                # eccentricity + small angle jitter so neighbouring
                # cells don't show identical dot geometry.
                nuc_r = max(2, int(min(axes) * 0.35))
                nuc_ox = int(-np.cos(ang_rad) * axes[0] * 0.1)
                nuc_oy = int(-np.sin(ang_rad) * axes[0] * 0.1)
                nuc_int = body_int * 0.6
                nuc_axes = (
                    nuc_r,
                    max(2, int(nuc_r * cell_rng.uniform(0.55, 0.85))),
                )
                cv2.ellipse(
                    img,
                    (cx + nuc_ox, cy + nuc_oy),
                    nuc_axes,
                    float(angle_deg + cell_rng.uniform(-25, 25)),
                    0,
                    360,
                    float(nuc_int),
                    -1,
                    lineType=cv2.LINE_AA,
                )
            else:
                # Fallback for very small cells: simple circle
                r = max(2, axes[0])
                cv2.circle(img, (cx, cy), r, float(body_int), -1)
                cv2.circle(img, (cx, cy), r + 1, float(edge_int), 1)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_agar_substrate(self) -> np.ndarray:
        """Render heterogeneous agar substrate as the dark-field background.

        Position-seeded so the substrate is consistent across frames within
        the same world. Real dark-field plate substrates show:
          - low-frequency refractive index streaks (~50-100 px scale)
          - sparse debris specks (~3-5 px bright dots, density ~0.0005/px²)
          - rare micro-bubble rings (faint bright circles ~10-20 px radius)
          - occasional scratches (thin bright lines from inoculation)
        """
        sub_rng = np.random.default_rng(12345)

        # 1. Multi-octave background: very-low-freq drift + medium texture
        # Very low frequency drift (refractive index variation): ~100 px scale
        very_coarse = sub_rng.normal(
            0, 4.0, (self.height // 16, self.width // 16)
        ).astype(np.float32)
        very_coarse = cv2.resize(
            very_coarse, (self._iw, self._ih), interpolation=cv2.INTER_CUBIC
        )
        # Medium frequency (microscale agar texture): ~16 px scale
        bg_coarse = sub_rng.normal(
            22, 2.0, (self.height // 4, self.width // 4)
        ).astype(np.float32)
        bg_coarse = cv2.resize(
            bg_coarse, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR
        )
        bg_fine = self._noise_rng.normal(
            0, 1.8, (self._ih, self._iw)
        ).astype(np.float32)
        img = np.clip(bg_coarse + bg_fine + very_coarse, 5, 50).astype(np.float64)

        # 2. Sparse debris specks (bacterial fragments / dust)
        n_debris = max(8, int(self.width * self.height * 0.0006))
        debris_x = sub_rng.uniform(0, self.width, n_debris)
        debris_y = sub_rng.uniform(0, self.height, n_debris)
        debris_r = sub_rng.uniform(0.6, 1.8, n_debris)  # world px
        debris_int = sub_rng.uniform(35, 65, n_debris)
        for dx, dy, dr, di in zip(debris_x, debris_y, debris_r, debris_int):
            cv2.circle(
                img,
                (int(dx * self.internal_scale), int(dy * self.internal_scale)),
                max(1, int(dr * self.internal_scale)),
                float(di),
                -1,
                lineType=cv2.LINE_AA,
            )

        # 3. Micro-bubbles: faint bright rings (light refraction)
        n_bubbles = sub_rng.integers(1, 4)
        for _ in range(int(n_bubbles)):
            bx = float(sub_rng.uniform(50, self.width - 50))
            by = float(sub_rng.uniform(50, self.height - 50))
            br = float(sub_rng.uniform(8, 20))  # world px
            ring_int = float(sub_rng.uniform(45, 60))
            cv2.circle(
                img,
                (int(bx * self.internal_scale), int(by * self.internal_scale)),
                int(br * self.internal_scale),
                ring_int,
                max(1, self.internal_scale // 2),
                lineType=cv2.LINE_AA,
            )

        # 4. Rare scratches (linear streaks from inoculation loop)
        if sub_rng.random() < 0.7:
            sxw = float(sub_rng.uniform(0, self.width))
            syw = float(sub_rng.uniform(0, self.height))
            angle = float(sub_rng.uniform(0, 2 * np.pi))
            length = float(sub_rng.uniform(60, 180))
            ex = sxw + length * np.cos(angle)
            ey = syw + length * np.sin(angle)
            cv2.line(
                img,
                (int(sxw * self.internal_scale), int(syw * self.internal_scale)),
                (int(ex * self.internal_scale), int(ey * self.internal_scale)),
                float(sub_rng.uniform(32, 42)),
                max(1, self.internal_scale // 3),
                lineType=cv2.LINE_AA,
            )

        return img

    def _draw_streams(self, img: np.ndarray):
        """Draw tapered pseudopod chains between streaming cells.

        Real Dictyostelium streams form long head-to-tail trains of cells
        marching toward the aggregation centre — visible as continuous bright
        lines snaking inward, NOT a sparse mesh of pairwise bridges.

        Strategy: for each streaming cell, find the nearest forward neighbour
        (closer to wave source) AND the nearest backward neighbour
        (farther from source). This builds chains that follow the gradient
        rather than isolated nearest-pair links.
        """
        s = self.internal_scale
        streaming = np.where(
            (self._cell_state == self.STATE_STREAMING) & self._has_source
        )[0]
        if len(streaming) < 2:
            return

        sx = self._cell_x[streaming]
        sy = self._cell_y[streaming]
        src_x = self._wave_source_x[streaming]
        src_y = self._wave_source_y[streaming]

        # Per-cell distance to its source (used for forward/backward ordering)
        d_to_src = np.hypot(sx - src_x, sy - src_y)

        max_dist = 22.0       # tighter linkage for chain following
        drawn = set()

        for idx in range(len(streaming)):
            dx = sx - sx[idx]
            dy = sy - sy[idx]
            dists = np.sqrt(dx * dx + dy * dy)
            dsrc = np.hypot(src_x - src_x[idx], src_y - src_y[idx])
            same_field = (dists > 0.1) & (dists < max_dist) & (dsrc < 60)
            if not np.any(same_field):
                continue

            # Forward neighbour: closer to source than self (along chain)
            forward = same_field & (d_to_src < d_to_src[idx])
            # Backward neighbour: farther from source than self
            backward = same_field & (d_to_src > d_to_src[idx])

            for mask in (forward, backward):
                if not np.any(mask):
                    continue
                cdists = dists.copy()
                cdists[~mask] = 1e9
                neighbour = int(np.argmin(cdists))
                edge = (min(idx, neighbour), max(idx, neighbour))
                if edge in drawn:
                    continue
                drawn.add(edge)
                self._draw_one_pseudopod(img, sx[idx], sy[idx],
                                         sx[neighbour], sy[neighbour], s)

    def _draw_one_pseudopod(self, img, x1w, y1w, x2w, y2w, s):
        """Draw a tapered, slightly brighter pseudopod link between two cells."""
        x1, y1 = self._s(x1w), self._s(y1w)
        x2, y2 = self._s(x2w), self._s(y2w)
        dx_line = x2 - x1
        dy_line = y2 - y1
        length = max(1, np.hypot(dx_line, dy_line))
        nx, ny = -dy_line / length, dx_line / length

        # Slightly thicker chains so they read as continuous lines
        w_end = max(1, s * 1.0)
        w_mid = max(1, s * 0.45)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2

        pts = np.array(
            [
                [x1 + nx * w_end, y1 + ny * w_end],
                [mx + nx * w_mid, my + ny * w_mid],
                [x2 + nx * w_end, y2 + ny * w_end],
                [x2 - nx * w_end, y2 - ny * w_end],
                [mx - nx * w_mid, my - ny * w_mid],
                [x1 - nx * w_end, y1 - ny * w_end],
            ],
            dtype=np.int32,
        ).reshape(-1, 1, 2)

        # Stronger contrast vs bg=22 → stream_int 75 (~30% range)
        stream_int = 75.0
        cv2.fillPoly(img, [pts], stream_int)
        # Bright pseudopod edge — close to cell-edge intensity
        cv2.polylines(img, [pts], True, 95.0, max(1, s // 3),
                      lineType=cv2.LINE_AA)

    def _render_gfp(self) -> np.ndarray:
        """Render GFP fluorescence: cytoplasmic GFP in GFP+ cells.

        GFP is a cytoplasmic marker — nucleus appears as dark hole inside
        bright cell body.  Cell shape uses amoeboid contour. Per-cell
        brightness heterogeneity from expression level variation.

        v3: lift base intensity (was below internal-PSF + downsample noise
        floor at 10x → invisible) and add a wider OOF halo so cells survive
        the internal_scale=4 downsample. Use np.random.default_rng(idx) for
        per-cell expression — hash(small_int)==int collapses heterogeneity.

        v5: replaced banded dual-fillPoly halo (visible step contours
        readable as cheap-fakes) with a single body draw + Gaussian-blurred
        glow layer composited back in. The blurred halo gives smooth
        radial falloff — no flat-color polygon edges. Also adds per-cell
        cytoplasmic granularity (vesicles / autofluorescent specks) so the
        body isn't a uniformly-filled blob.
        """
        s = self.internal_scale
        img = np.zeros((self._ih, self._iw), dtype=np.float64)
        # Separate body buffer used to synthesise the glow halo without
        # introducing nested fillPoly contour bands.
        body_layer = np.zeros((self._ih, self._iw), dtype=np.float32)

        # Slightly higher autofluorescence (real Dicty has 500-650 nm
        # autofluorescence overlapping GFP — cells emerge from a dim haze,
        # not from black).
        bg = self._noise_rng.normal(8, 1.4, (self._ih, self._iw)).astype(np.float64)
        img += np.clip(bg, 0, 16)

        for i in range(self.n_cells):
            if not self._cell_gfp[i]:
                continue
            cx = self._s(self._cell_x[i])
            cy = self._s(self._cell_y[i])

            # Per-cell expression heterogeneity (proper RNG, not hash(int))
            cell_rng = np.random.default_rng(int(i) * 911 + 7)
            # Lognormal-like: most cells near 1.0, some bright outliers
            expr_var = float(np.clip(cell_rng.lognormal(0.0, 0.45), 0.35, 2.4))

            if self._cell_state[i] == self.STATE_AGGREGATED:
                intensity = 240 * expr_var
            elif self._cell_state[i] == self.STATE_STREAMING:
                intensity = 215 * expr_var
            else:
                intensity = 185 * expr_var

            contour = self._amoeboid_contour(i)
            if contour is not None:
                # Single-layer cell body — draw into body_layer (then a
                # Gaussian blur of body_layer provides the smooth halo).
                cv2.fillPoly(body_layer, [contour], float(intensity))

                # Per-cell cytoplasmic granularity: 4-7 small bright/dim
                # spots scattered inside the contour to break the flat
                # body fill. Real Dicty cytoplasm shows vesicles, food
                # vacuoles, granules — never a uniform fluorescent disc.
                axes, angle_deg = self._cell_shape(i)
                n_grain = int(cell_rng.integers(4, 8))
                # Sample inside an inscribed ellipse around the cell
                ang = angle_deg * np.pi / 180.0
                cos_a, sin_a = np.cos(ang), np.sin(ang)
                gx_local = cell_rng.uniform(-0.7, 0.7, n_grain) * axes[0]
                gy_local = cell_rng.uniform(-0.7, 0.7, n_grain) * axes[1]
                gx = cx + (gx_local * cos_a - gy_local * sin_a)
                gy = cy + (gx_local * sin_a + gy_local * cos_a)
                grain_int = cell_rng.uniform(-0.30, 0.25, n_grain) * intensity
                grain_r = max(1, int(s * 0.5))
                for gx_i, gy_i, gi in zip(gx, gy, grain_int):
                    cv2.circle(
                        body_layer,
                        (int(gx_i), int(gy_i)),
                        grain_r,
                        float(intensity + gi),
                        -1,
                        lineType=cv2.LINE_AA,
                    )

                # Nuclear exclusion: GFP doesn't enter nucleus → dark hole
                # Slight per-cell nucleus aspect / offset to avoid a
                # perfectly-circular dot every time.
                nuc_r = max(2, int(min(axes) * 0.35))
                nuc_ox = int(-cos_a * axes[0] * 0.1)
                nuc_oy = int(-sin_a * axes[0] * 0.1)
                # Elliptical nucleus, oriented along cell heading.
                nuc_axes = (
                    nuc_r,
                    max(2, int(nuc_r * cell_rng.uniform(0.55, 0.85))),
                )
                nuc_int = intensity * 0.15  # residual fluorescence in nucleus
                cv2.ellipse(
                    body_layer,
                    (cx + nuc_ox, cy + nuc_oy),
                    nuc_axes,
                    float(angle_deg + cell_rng.uniform(-15, 15)),
                    0,
                    360,
                    float(nuc_int),
                    -1,
                    lineType=cv2.LINE_AA,
                )
            else:
                # Fallback for very small cells: simple disc, no halo bands.
                r = max(2, self._cell_shape(i)[0][0])
                cv2.circle(body_layer, (cx, cy), r, float(intensity), -1,
                           lineType=cv2.LINE_AA)

        # Gaussian halo from blurred body layer — gives smooth radial
        # falloff without visible polygon contour bands. PSF blur in the
        # OpticalPipeline further smooths viewport-scale.
        # Radius matches old ×1.75 outer halo footprint.
        halo_sigma_outer = max(1.0, s * 2.2)
        halo_sigma_inner = max(1.0, s * 1.0)
        outer_halo = cv2.GaussianBlur(
            body_layer, (0, 0), halo_sigma_outer,
            borderType=cv2.BORDER_REFLECT,
        )
        inner_halo = cv2.GaussianBlur(
            body_layer, (0, 0), halo_sigma_inner,
            borderType=cv2.BORDER_REFLECT,
        )
        # Total contribution: original body + smooth glow. Halo amplitudes
        # tuned so 10x p95 stays ≥10% of dynamic range (was the v3-v4
        # rationale) but no flat polygon contours. Stronger inner halo
        # makes individual cells survive the 4× downsample at low mag
        # without restoring the banded fillPoly artefact.
        img += body_layer.astype(np.float64)
        img += outer_halo.astype(np.float64) * 0.55
        img += inner_halo.astype(np.float64) * 0.95

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_camp(self) -> np.ndarray:
        """Render cAMP reporter: per-cell baseline + diffusing field + wavefront band.

        Real Flamindo2 / Epac-FRET cAMP reporters in Dictyostelium show
        outwardly propagating wave bands matching the OD waves
        (Hashimura et al 2019 Comm Biol 2:34; Kuwayama 2018 Comm Biol).
        We composite three contributions:
          1. constitutive cytoplasmic reporter on every cell (so cells
             stay visible between waves — Flamindo2 is expressed even
             at baseline cAMP, just dim)
          2. diffusing field from recently-excited cells
          3. propagating OD-wave overlay (the bright wavefront band)

        Background has low autofluorescence noise.

        v5: smoothed two artefacts that read as 'rendered' rather than
        'imaged':
          - per-cell field deposits showed visible 4×4-px square blocks
            after INTER_LINEAR upscale from the field_scale=4 grid →
            blur the field at native resolution before upscale and use
            INTER_CUBIC.
          - hard angular boundaries between Voronoi pacemaker
            territories in the OD overlay → soften by adding a small
            Gaussian blur on the wavefront sum so neighbouring waves
            fade into each other instead of meeting at a polygon edge.

        v8: two surviving cheap-fakes after the b49f839 fluo MAX cap
        lift:
          - cells were INVISIBLE in the cAMP-reporter channel between
            waves (raw max ~5 cnt at 40x on a real cell at t=0).
            Real Flamindo2-expressing Dicty has constitutive cytoplasmic
            reporter visible at baseline cAMP. Add per-cell baseline
            body fill (~80 cnt body, brighter when excited) so cells
            stay visible.
          - peak cAMP signal during a wavefront passage maxed at ~176
            cnt (wave_pos clipped at 22 × scale 8) — well below the 230
            ceiling the fluo MAX fix unlocked. Bump wave overlay scale
            to 12.0 and lift active-cell amplitude on excited cells so
            peak passage hits saturation. Validates Hashimura 2019
            Flamindo2 movies where the wavefront band saturates the
            sensor at peak.
        """
        s = self.internal_scale

        # ── 1. Per-cell baseline reporter (constitutive Flamindo2) ──
        # Cells are visible between waves at baseline cAMP. Excited
        # cells (currently firing) are brighter than non-excited.
        body_layer = np.zeros((self._ih, self._iw), dtype=np.float32)
        for i in range(self.n_cells):
            cx = self._s(self._cell_x[i])
            cy = self._s(self._cell_y[i])
            cell_rng = np.random.default_rng(int(i) * 1373 + 11)
            # Lognormal expression heterogeneity (Flamindo2 expression
            # varies cell-to-cell after transfection).
            expr_var = float(np.clip(cell_rng.lognormal(0.0, 0.40), 0.4, 2.2))
            if self._cell_excited[i]:
                base_int = 175 * expr_var  # firing cell: bright
            elif self._cell_state[i] == self.STATE_AGGREGATED:
                base_int = 105 * expr_var  # mound cell
            elif self._cell_state[i] == self.STATE_STREAMING:
                base_int = 90 * expr_var
            else:
                base_int = 70 * expr_var   # quiescent cell

            contour = self._amoeboid_contour(i)
            if contour is not None:
                cv2.fillPoly(body_layer, [contour], float(base_int))
                # Nuclear exclusion: dim hole inside cell (Flamindo2 is
                # cytoplasmic; nucleoplasm has lower reporter signal).
                axes, angle_deg = self._cell_shape(i)
                nuc_r = max(2, int(min(axes) * 0.32))
                ang = angle_deg * np.pi / 180.0
                nuc_axes = (
                    nuc_r,
                    max(2, int(nuc_r * cell_rng.uniform(0.55, 0.85))),
                )
                cv2.ellipse(
                    body_layer,
                    (cx, cy),
                    nuc_axes,
                    float(angle_deg + cell_rng.uniform(-15, 15)),
                    0, 360,
                    float(base_int * 0.35),
                    -1,
                    lineType=cv2.LINE_AA,
                )
            else:
                r = max(2, self._s(self._cell_size[i]))
                cv2.circle(body_layer, (cx, cy), r, float(base_int), -1,
                           lineType=cv2.LINE_AA)

        # Soft glow halo so cells survive 4× downsample at 10x without
        # banded fillPoly artefacts (same trick as the GFP renderer).
        glow = cv2.GaussianBlur(
            body_layer, (0, 0), max(1.0, s * 1.6),
            borderType=cv2.BORDER_REFLECT,
        )

        # ── 2. Diffusing field from recently-excited cells ──
        # Pre-blur at NATIVE field resolution to round off the 1-cell box
        # deposits so they don't appear as pixel squares post-upscale.
        field_smooth = cv2.GaussianBlur(
            self._camp.astype(np.float32), (0, 0), 1.2,
            borderType=cv2.BORDER_REFLECT,
        )
        field_norm = np.clip(field_smooth * self._camp_reporter_gain / 8.0, 0, 1.0)
        field_8bit = (field_norm * 200).astype(np.float32)
        field_up = cv2.resize(field_8bit, (self._iw, self._ih),
                              interpolation=cv2.INTER_CUBIC)

        # Compose: cell bodies + soft glow + diffusing field.
        img = body_layer + glow * 0.45 + field_up

        # ── 3. Wavefront band (propagating ring) ──
        # Mirrors OD overlay so the reporter shows the same expanding
        # rings. Only the bright (positive) part is used; the precursor
        # dark dip is OD-specific (cell rounding) and not a reporter
        # feature.
        wave = self._compute_od_wave_overlay()
        if wave is not None:
            wave_pos = np.maximum(wave, 0).astype(np.float32)
            # Soften Voronoi territory seams: small Gaussian feather so
            # waves from adjacent pacemakers blend into each other along
            # the collision boundary instead of meeting at a hard edge.
            wave_pos = cv2.GaussianBlur(
                wave_pos, (0, 0), max(1.0, s * 0.75),
                borderType=cv2.BORDER_REFLECT,
            )
            # v8 scale bump: 8.0 → 12.0 so peak (clipped at 22) yields
            # ~265 cnt → clipped to 255, ensuring wavefront hits sensor
            # ceiling per Hashimura 2019 Flamindo2 movies.
            img = img + (wave_pos * 12.0 * self._camp_reporter_gain).astype(np.float32)

        # Autofluorescence + read noise
        noise = self._noise_rng.normal(0, 1.5, (self.height, self.width)).astype(np.float32)
        if self.internal_scale > 1:
            noise = cv2.resize(noise, (self._iw, self._ih),
                               interpolation=cv2.INTER_LINEAR)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        return img

    def _read_temperature(self):
        temp_state = self.state_devices.get("Temperature", {})
        label = temp_state.get("label", temp_state.get("Label", "22°C"))
        try:
            self._temperature = float(label.replace("°C", ""))
        except (ValueError, AttributeError):
            pass

    def _render_for_mode(self, mode):
        if mode == 1:
            return self._render_gfp()
        elif mode == 2:
            return self._render_camp()
        return self._render_darkfield()

    def _handle_mask(self, mask):
        """Map SLM mask to world coordinates for bPAC optogenetics."""
        if np.any(mask):
            self._slm_mask = self._map_slm_to_world(mask)
        else:
            self._slm_mask = None

    def _auto_step_tick(self):
        """Read temperature, then step with auto_step_dt."""
        self._read_temperature()
        if (self.auto_step and self._snap_count > 0
                and self._snap_count % self.snaps_per_step == 0):
            self.step(self.auto_step_dt if self.fixed_dt <= 0 else self.fixed_dt)

    # ── Reset (ResetDevice hook) ──

    def reset_sample(self, seed: int | None = None) -> None:
        """Re-randomize cell positions, pacemakers, cAMP field, etc.

        Triggered by ResetDevice → state=1 ('Trigger'). Returns the sim to
        a fresh dispersed state with the same constructor distributions
        (or a new RNG seed if provided). Does NOT recreate the core or
        re-bind devices.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._noise_rng = np.random.default_rng(seed + 7777)
        else:
            # Re-seed deterministically off the original seed + a counter
            # so successive resets don't repeat the same draw.
            self._reset_count = getattr(self, "_reset_count", 0) + 1
            offset = self._reset_count * 9973
            self.rng = np.random.default_rng(self._seed + offset)
            self._noise_rng = np.random.default_rng(self._seed + 7777 + offset)

        N = self.n_cells
        margin = 30
        # Re-distribute cells
        self._cell_x = self.rng.uniform(margin, self.width - margin, N).astype(np.float64)
        self._cell_y = self.rng.uniform(margin, self.height - margin, N).astype(np.float64)
        self._cell_state = np.full(N, self.STATE_VEGETATIVE, dtype=np.int32)
        self._cell_gfp = self.rng.random(N) < 0.7
        self._cell_size = self.rng.uniform(3.0, 5.0, N)
        self._cell_heading = self.rng.uniform(0, 2 * np.pi, N)
        self._cell_excited[:] = False
        self._cell_refractory[:] = 0.0
        self._cell_streaming_time[:] = 0
        self._chemo_dx[:] = 0.0
        self._chemo_dy[:] = 0.0
        self._wave_source_x[:] = 0.0
        self._wave_source_y[:] = 0.0
        self._has_source[:] = False
        # Pacemakers
        self._pacemaker_indices = self._select_pacemakers(self._n_pacemakers)
        self._pacemaker_timer = self.rng.uniform(0, self._pulse_periods, self._n_pacemakers).astype(np.float64)
        self._pulse_history.clear()
        self._wave_accum = 0.0
        # cAMP field
        self._camp[:] = 0.0
        # Mounds
        self._mound_centers = []
        # Counters
        self._step_count = 0
        self._time = 0.0
        self._snap_count = 0

    # ── Ground truth ──

    def get_ground_truth(self) -> dict:
        n_veg = int(np.sum(self._cell_state == self.STATE_VEGETATIVE))
        n_stream = int(np.sum(self._cell_state == self.STATE_STREAMING))
        n_agg = int(np.sum(self._cell_state == self.STATE_AGGREGATED))

        agg_indices = np.where(self._cell_state == self.STATE_AGGREGATED)[0]
        mound_centers = self._find_mound_centers(agg_indices)

        return {
            "n_cells": self.n_cells,
            "n_vegetative": n_veg,
            "n_streaming": n_stream,
            "n_aggregated": n_agg,
            "n_pacemakers": self._n_pacemakers,
            "pacemaker_positions": [
                (float(self._cell_x[i]), float(self._cell_y[i]))
                for i in self._pacemaker_indices
            ],
            "mound_centers": mound_centers,
            "n_mounds": len(mound_centers),
            "camp_max": round(float(np.max(self._camp)), 2),
            "camp_mean": round(float(np.mean(self._camp)), 4),
            "step_count": self._step_count,
            "time": round(self._time, 1),
        }

    def _find_mound_centers(self, agg_indices: np.ndarray) -> list:
        """Find mound centers by iterative mean-shift-like clustering."""
        if len(agg_indices) == 0:
            return []

        ax = self._cell_x[agg_indices]
        ay = self._cell_y[agg_indices]
        assigned = np.full(len(agg_indices), -1, dtype=np.int32)
        cluster_id = 0
        radius = 80.0

        for i in range(len(agg_indices)):
            if assigned[i] >= 0:
                continue
            # Seed from this cell, iterate to find cluster center
            cx, cy = ax[i], ay[i]
            for _ in range(5):  # mean-shift iterations
                dists = np.hypot(ax - cx, ay - cy)
                mask = dists < radius
                if not np.any(mask):
                    break
                cx = np.mean(ax[mask])
                cy = np.mean(ay[mask])

            # Assign all cells near final center
            dists = np.hypot(ax - cx, ay - cy)
            near = dists < radius
            unassigned_near = near & (assigned < 0)
            if np.sum(unassigned_near) >= 5:
                assigned[unassigned_near] = cluster_id
                cluster_id += 1

        centers = []
        for cid in range(cluster_id):
            mask = assigned == cid
            n = int(np.sum(mask))
            if n >= 5:
                centers.append({
                    "x": round(float(np.mean(ax[mask])), 1),
                    "y": round(float(np.mean(ay[mask])), 1),
                    "n_cells": n,
                })

        return centers

