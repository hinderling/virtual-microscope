"""
DictyosteliumSim — Dictyostelium discoideum collective aggregation simulator.

Simulates social amoebae that aggregate via cAMP-mediated chemotaxis:
  - Individual cells with persistent amoeboid motility & undulating pseudopodia
  - Pacemaker cells emit periodic cAMP pulses that propagate as spiral/target waves
  - Signal relay: cells amplify cAMP waves (excitable medium)
  - Chemotaxis + head-to-tail stream cohesion: cells elongate, polarize along
    the gradient, form branching dendritic streaming chains, and coalesce into
    dense aggregation mounds
  - SLM optogenetics (bPAC: light -> local cAMP) creates artificial wave centers
  - Temperature modulates relay kinetics, wave frequency, and cell motility

Channels:
  - mode 0: Dark-field — bright scattered-light cortical rims, translucent
    amoeboid bodies, dendritic streaming chains, and luminous mound halos
  - mode 1: GFP fluorescence — polarized Lifeact/cytosolic GFP with bright
    leading-edge actin enrichment, granular cytoplasm, and nuclear exclusion
  - mode 2: cAMP reporter — Flamindo2/Epac-style granular cellular fluorescence
    modulated by smooth asymmetric spiral & concentric target waves

Usage via SimulationBridge:
    sim = DictyosteliumSim(n_cells=300, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.dictyostelium.render import (
    DictyosteliumRenderer,
    fast_blur,
)


class DictyosteliumSim(SimBase):
    """Dictyostelium discoideum aggregation simulation.

    Models the starvation response: scattered amoebae begin signaling via
    cAMP, form branching head-to-tail streams, and aggregate into mounds
    around pacemaker (or SLM-illuminated) centers.
    """

    continuous = True
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.5

    STATE_VEGETATIVE = 0
    STATE_STREAMING = 1
    STATE_AGGREGATED = 2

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
        relay_refractory: int = 8,      # refractory period after relay (sim-s)
        pulse_period: int = 10,         # sim-s between pacemaker pulses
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
                ("TagGFP2(483/506)", "BLUE"): 1,      # GFP
                ("mScarlet3(569/592)", "GREEN"): 2,   # cAMP-reporter
            },
        )

        self._seed = seed  # Saved for reset_sample()
        self._noise_rng = np.random.default_rng(seed + 7777)
        self._step_count = 0
        self.n_cells = n_cells
        self._current_intensity = 1.0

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
        self._cell_excited = np.zeros(n_cells, dtype=bool)
        self._cell_refractory = np.zeros(n_cells, dtype=np.float64)
        self._relay_radius = relay_radius
        self._relay_refractory = relay_refractory
        self._random_speed = random_speed
        self._chemo_speed = chemo_speed
        self._cell_streaming_time = np.zeros(n_cells, dtype=np.float64)

        # Per-cell chemotactic direction & wave source tracking
        self._chemo_dx = np.zeros(n_cells, dtype=np.float64)
        self._chemo_dy = np.zeros(n_cells, dtype=np.float64)
        self._wave_source_x = np.zeros(n_cells, dtype=np.float64)
        self._wave_source_y = np.zeros(n_cells, dtype=np.float64)
        self._has_source = np.zeros(n_cells, dtype=bool)

        # ── Pacemakers (anchored at future aggregation mound centers) ──
        self._n_pacemakers = n_pacemakers
        self._pacemaker_indices = self._select_pacemakers(n_pacemakers)
        self._pacemaker_anchor_x = (
            self._cell_x[self._pacemaker_indices].copy()
            if n_pacemakers > 0 else np.array([], dtype=np.float64)
        )
        self._pacemaker_anchor_y = (
            self._cell_y[self._pacemaker_indices].copy()
            if n_pacemakers > 0 else np.array([], dtype=np.float64)
        )
        self._pulse_periods = self._resolve_pulse_periods(pulse_period, n_pacemakers)
        self._pacemaker_timer = self._init_pacemaker_timers(self._pulse_periods)
        self._pulse_period = float(self._pulse_periods.mean()) if n_pacemakers > 0 else float(pulse_period)

        # Pacemakers know themselves as wave sources from t=0
        for i, cell_idx in enumerate(self._pacemaker_indices):
            self._wave_source_x[cell_idx] = self._pacemaker_anchor_x[i]
            self._wave_source_y[cell_idx] = self._pacemaker_anchor_y[i]
            self._has_source[cell_idx] = True

        # ── Wave pulse history (for smooth continuous wave propagation) ──
        # Each entry: (source_x, source_y, pulse_time)
        self._pulse_history: list[tuple[float, float, float]] = []
        self._pulse_chirality_map: dict[tuple[float, float], float] = {}
        self._pulse_period_map: dict[tuple[float, float], float] = {}
        self._wave_speed = relay_radius * 0.65  # apparent wave speed (world px/sim-s)
        self._wave_ring_width = 24.0            # characteristic wave band width (world px)
        self._wave_accum = 0.0                  # accumulates dt; fires one relay hop per sim-s

        # ── cAMP PDE visualization field ──
        self._field_scale = 4
        self._fw = world_size // self._field_scale
        self._fh = world_size // self._field_scale
        self._camp = np.zeros((self._fh, self._fw), dtype=np.float64)
        self._camp_diffusion = camp_diffusion
        self._camp_decay = camp_decay
        self._camp_reporter_gain = camp_reporter_gain

        # ── Mound tracking ──
        self._mound_centers = []

        # ── SLM optogenetics (bPAC: light -> cAMP) ──
        self._slm_mask = None
        self._slm_excitation_strength = 5.0
        self._slm_pulse_cooldown = 0.0

        # ── Smooth morphology, polarization & expression state (dedicated RNG) ──
        self._init_appearance_state(seed)

        # ── Fast viewport renderer & lightweight optical pipelines ──
        self._renderer = DictyosteliumRenderer(seed=seed)

        # Modular rig optics declarations (Darkfield default + Lifeact-GFP & cAMP mScarlet3)
        self._default_transmitted_modality = "darkfield"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("lifeact_gfp", 1, "eGFP", relative_brightness=1.10),
            SampleFluorophore("camp", 2, "mScarlet3", relative_brightness=1.05),
        ]
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.35, rng_seed=seed),
            1: OpticalPipeline(psf_sigma=0.55, rng_seed=seed + 1),
            2: OpticalPipeline(psf_sigma=0.55, rng_seed=seed + 2),
        }

    def _init_appearance_state(self, seed: int) -> None:
        """Initialize smooth continuous morphology, polarity, and expression arrays."""
        n = self.n_cells
        app_rng = np.random.default_rng(seed + 4242)

        # Continuous visual orientation, elongation & cAMP activation (zero popping)
        self._cell_orient = self._cell_heading.copy()
        self._cell_elongation = app_rng.uniform(0.10, 0.28, n)
        self._cell_camp_level = np.zeros(n, dtype=np.float64)

        # Smooth pseudopod undulation phase & angular frequency
        self._pseudo_phase = app_rng.uniform(0.0, 2.0 * np.pi, n)
        self._pseudo_omega = app_rng.uniform(0.55, 1.05, n) * app_rng.choice([-1.0, 1.0], n)

        # Precomputed per-cell gentle organic shape harmonics (authentic amoeboid pseudopodia)
        self._cell_body_scale = app_rng.uniform(0.88, 1.22, n)
        self._cell_amp2 = app_rng.uniform(0.09, 0.21, n)
        self._cell_amp3 = app_rng.uniform(0.06, 0.16, n)
        self._cell_ph2 = app_rng.uniform(0.0, 2.0 * np.pi, n)
        self._cell_ph3 = app_rng.uniform(0.0, 2.0 * np.pi, n)
        self._cell_nuc_aspect = app_rng.uniform(0.62, 0.88, n)
        self._cell_nuc_angle_off = app_rng.uniform(-18.0, 18.0, n)

        # Per-cell biological expression & dark-field scattering heterogeneity
        self._cell_gfp_expr = np.clip(app_rng.lognormal(0.0, 0.42, n), 0.38, 2.05)
        self._cell_camp_expr = np.clip(app_rng.lognormal(0.0, 0.34, n), 0.45, 1.85)
        self._cell_scatter_var = np.clip(app_rng.normal(1.0, 0.14, n), 0.72, 1.32)

        # Concentric target waves radiating cleanly from each aggregation mound
        self._pm_chirality = np.zeros(max(0, self._n_pacemakers), dtype=np.float64)

    # ── Exposure & optics overrides ──

    def _apply_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """Linear (exposure / 50) * intensity scaling (intensity=0 -> dark)."""
        self._current_intensity = float(intensity)
        scale = (float(exposure) / 50.0) * float(intensity)
        return np.rint(np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0)).astype(np.uint8)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Real Z-focus defocus blur using fast pyramid Gaussian blur."""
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
        f = fast_blur(img.astype(np.float32), float(sigma))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def _viewport_params(self) -> tuple[tuple[float, float], float, tuple[int, int]]:
        """World origin, px-per-world-px scale, and output (H, W) with exact XY pan."""
        vb = self._viewport_bounds(clamp=True)
        return (vb.x0, vb.y0), vb.scale, (vb.out_h, vb.out_w)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Pass viewport-sized renders through without redundant crop/resize."""
        if full.shape[0] == self.viewport_height and full.shape[1] == self.viewport_width:
            return full
        return super()._crop_fov(full)

    def _get_pad_bg(self) -> int:
        return int(self._renderer.DF_BG) if self.mode == 0 else 0

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Apply realistic fast sCMOS read + photon shot noise and dark-current hot pixels."""
        gray = viewport if viewport.ndim == 2 else cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        f = gray.astype(np.float32)
        exp_ratio = float(getattr(self, "_current_exposure", 50.0)) / 50.0
        intensity = float(getattr(self, "_current_intensity", 1.0))

        if self.mode == 0:
            read_std = 1.45
            photon_k = 0.22 / np.sqrt(max(exp_ratio, 0.15))
            offset = 0.8
        else:
            read_std = 1.65
            photon_k = 0.34 / np.sqrt(max(exp_ratio, 0.15))
            offset = 2.6
            if intensity > 0.0:
                idx, amp = self._renderer.get_hot_pixels(f.shape)
                f.reshape(-1)[idx] += amp * max(exp_ratio, 0.1)

        f += offset
        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        over = np.maximum(f - 242.0, 0.0)
        f = np.minimum(f, 242.0) + 13.0 * (1.0 - np.exp(-over / 22.0))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    # ── Pacemaker helpers ──

    def _init_pacemaker_timers(self, periods: np.ndarray) -> np.ndarray:
        """Stagger initial pacemaker timers so all mounds emit early, natural waves."""
        n = len(periods)
        if n == 0:
            return np.array([], dtype=np.float64)
        base = np.linspace(0.6, 0.55 * float(np.mean(periods)), n)
        jitter = self.rng.uniform(-0.4, 0.4, n)
        return np.clip(base + jitter, 0.25, periods * 0.85).astype(np.float64)

    def _select_pacemakers(self, n: int) -> np.ndarray:
        """Select well-spaced pacemaker cells inside a well-framed interior zone."""
        if n <= 0:
            return np.array([], dtype=np.int32)

        # Keep aggregation centers well inside the FOV so branching streams surround them
        m_lo_x = self.width * 0.20
        m_hi_x = self.width * 0.80
        m_lo_y = self.height * 0.20
        m_hi_y = self.height * 0.80
        interior = np.flatnonzero(
            (self._cell_x >= m_lo_x) & (self._cell_x <= m_hi_x)
            & (self._cell_y >= m_lo_y) & (self._cell_y <= m_hi_y)
        )
        pool = interior if len(interior) >= n else np.arange(self.n_cells, dtype=np.int32)

        cx, cy = self.width / 2.0, self.height / 2.0
        dists_to_center = np.hypot(self._cell_x[pool] - cx, self._cell_y[pool] - cy)
        first_pool = pool[np.argsort(dists_to_center)[:max(1, len(pool) * 2 // 3)]]
        selected = [int(self.rng.choice(first_pool))]

        for _ in range(n - 1):
            min_dists = np.full(len(pool), np.inf)
            for s in selected:
                d = np.hypot(
                    self._cell_x[pool] - self._cell_x[s],
                    self._cell_y[pool] - self._cell_y[s],
                )
                min_dists = np.minimum(min_dists, d)
            for s in selected:
                min_dists[pool == s] = -1.0
            selected.append(int(pool[int(np.argmax(min_dists))]))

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
        """Override per-pacemaker pulse periods at runtime."""
        self._pulse_periods = self._resolve_pulse_periods(periods, self._n_pacemakers)
        self._pacemaker_timer = self.rng.uniform(
            0, self._pulse_periods, self._n_pacemakers
        ).astype(np.float64)
        self._pulse_period = float(self._pulse_periods.mean()) if self._n_pacemakers > 0 else 10.0

    # ── Temperature ──

    def _temp_rate_factor(self) -> float:
        return self._temp_q10_factor(
            q10=2.0, t_ref=22.0, cold_cutoff=10.0, cold_floor=0.1,
            heat_cutoff=30.0, heat_slope=0.15, heat_floor=0.1,
            temp=self._temperature,
        )

    def _apply_slm_excitation(self, dt: float = 1.0):
        """Excite cells under SLM illumination (bPAC optogenetics).

        Light-activated adenylyl cyclase produces cAMP locally, exciting
        illuminated cells and making them act as artificial signal sources.
        """
        if self._slm_mask is None:
            return

        ys, xs = np.where(self._slm_mask)
        if len(xs) == 0:
            return
        src_x = float(np.mean(xs))
        src_y = float(np.mean(ys))

        # Vectorized lookup of non-refractory cells inside SLM mask (or immediately adjacent)
        ix = np.clip(self._cell_x.astype(np.int32), 0, self.width - 1)
        iy = np.clip(self._cell_y.astype(np.int32), 0, self.height - 1)
        in_mask = self._slm_mask[iy, ix]
        d_slm = np.hypot(self._cell_x - src_x, self._cell_y - src_y)
        near_slm = in_mask | (d_slm < max(24.0, self._relay_radius * 0.75))
        excite_mask = in_mask & (self._cell_refractory <= 0.0)
        if np.any(excite_mask):
            self._cell_excited[excite_mask] = True
            self._cell_refractory[excite_mask] = self._relay_refractory
            self._cell_camp_level[excite_mask] = np.maximum(self._cell_camp_level[excite_mask], 1.15)
        # Redirect illuminated & nearby cells toward the artificial bPAC cAMP source
        if np.any(near_slm):
            self._wave_source_x[near_slm] = src_x
            self._wave_source_y[near_slm] = src_y
            self._has_source[near_slm] = True
            veg_n = near_slm & (self._cell_state == self.STATE_VEGETATIVE)
            self._cell_state[veg_n] = self.STATE_STREAMING

        # Deposit cAMP on PDE field (area-independent local bPAC synthesis rate, dt-scaled)
        camp_ys = np.clip(ys // self._field_scale, 0, self._fh - 1)
        camp_xs = np.clip(xs // self._field_scale, 0, self._fw - 1)
        slm_pde = np.zeros((self._fh, self._fw), dtype=bool)
        slm_pde[camp_ys, camp_xs] = True
        self._camp[slm_pde] += self._slm_excitation_strength * 0.45 * dt

        # Periodically launch a propagating cAMP wave from the SLM centroid
        self._slm_pulse_cooldown -= dt
        if self._slm_pulse_cooldown <= 0.0:
            self._slm_pulse_cooldown = max(4.0, self._pulse_period * 0.75)
            key = (round(src_x, 1), round(src_y, 1))
            self._pulse_history.append((src_x, src_y, float(self._time)))
            self._pulse_chirality_map[key] = 0.0
            self._pulse_period_map[key] = float(self._pulse_period)

    # ── Dynamics ──

    def step(self, dt: float = 1.0):
        """Advance simulation by dt sim-seconds (smooth at dt=0.2 and dt=1.0)."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        dt = float(dt)
        self._time += dt
        self._step_count += 1

        temp_factor = self._temp_rate_factor()

        # Z-drift
        self._accumulate_z_drift(dt)

        # 1. SLM optogenetic stimulation (bPAC: light -> local cAMP)
        if self._slm_mask is not None:
            self._apply_slm_excitation(dt)
        else:
            self._slm_pulse_cooldown = 0.0

        # 2. Pacemaker pulses: excite nearby cells and record waves
        self._pacemaker_step(temp_factor, dt)

        # 3. Wave propagation: one relay hop per sim-second (dt-invariant)
        self._wave_accum += dt * temp_factor
        while self._wave_accum >= 1.0:
            self._wave_accum -= 1.0
            self._wave_propagation_step()

        # 4. Update cAMP PDE field (diffusion + decay)
        self._update_camp_field(dt, temp_factor)

        # 5. Chemotaxis + head-to-tail stream cohesion + smooth morphology update
        self._move_cells(dt, temp_factor)

        # 6. Update cell states (streaming -> aggregated)
        self._update_states(dt)

        # 7. Decrement refractory counters (dt-scaled)
        mask = self._cell_refractory > 0.0
        self._cell_refractory[mask] = np.maximum(0.0, self._cell_refractory[mask] - dt * temp_factor)

    def _pacemaker_step(self, temp_factor: float, dt: float = 1.0):
        """Pacemaker mounds periodically emit cAMP pulses that relay outward along streams."""
        for i, cell_idx in enumerate(self._pacemaker_indices):
            self._pacemaker_timer[i] -= dt * temp_factor
            if self._pacemaker_timer[i] <= 0.0:
                self._pacemaker_timer[i] += self._pulse_periods[i]
                if self._pacemaker_timer[i] <= 0.0:
                    self._pacemaker_timer[i] = self._pulse_periods[i]
                if self._cell_refractory[cell_idx] <= 0.0:
                    # Emit from the exact anchored aggregation mound center
                    px = float(self._pacemaker_anchor_x[i])
                    py = float(self._pacemaker_anchor_y[i])
                    self._cell_excited[cell_idx] = True
                    self._cell_refractory[cell_idx] = self._relay_refractory
                    self._wave_source_x[cell_idx] = px
                    self._wave_source_y[cell_idx] = py
                    self._has_source[cell_idx] = True
                    # Also ignite immediate mound-core neighbors so the mound visibly fires first
                    d_core = np.hypot(self._cell_x - px, self._cell_y - py)
                    core_nbrs = (d_core < 18.0) & (self._cell_refractory <= 0.0)
                    if np.any(core_nbrs):
                        self._cell_excited[core_nbrs] = True
                        self._cell_refractory[core_nbrs] = self._relay_refractory
                        need_s = core_nbrs & ~self._has_source
                        self._wave_source_x[need_s] = px
                        self._wave_source_y[need_s] = py
                        self._has_source[need_s] = True
                        veg_c = core_nbrs & (self._cell_state == self.STATE_VEGETATIVE)
                        self._cell_state[veg_c] = self.STATE_STREAMING
                    self._pulse_history.append((px, py, float(self._time)))
                    key = (round(px, 1), round(py, 1))
                    self._pulse_period_map[key] = float(self._pulse_periods[i])
                    if i < len(self._pm_chirality):
                        self._pulse_chirality_map[key] = float(self._pm_chirality[i])

        # Prune old pulses whose wavefront has completely left the field
        max_radius = self.width * 1.35
        self._pulse_history = [
            (px, py, pt) for px, py, pt in self._pulse_history
            if (self._time - pt) * self._wave_speed < max_radius
        ]

    def _wave_propagation_step(self):
        """Propagate cAMP wave: excited cells excite non-refractory neighbors."""
        excited_idx = np.flatnonzero(self._cell_excited)
        if len(excited_idx) == 0:
            return

        # Vectorized distance matrix: (M_excited, N_cells)
        ex = self._cell_x[excited_idx][:, None]
        ey = self._cell_y[excited_idx][:, None]
        d2 = (self._cell_x[None, :] - ex) ** 2 + (self._cell_y[None, :] - ey) ** 2
        within = d2 < (self._relay_radius ** 2)

        eligible = (self._cell_refractory <= 0.0) & ~self._cell_excited
        can_relay_mat = within & eligible[None, :]
        new_excited = np.any(can_relay_mat, axis=0)

        # Propagate wave source from nearest exciting cell to newly relayed cells
        need_src = new_excited & ~self._has_source
        if np.any(need_src):
            ns_idx = np.flatnonzero(need_src)
            sub_d2 = np.where(can_relay_mat[:, ns_idx], d2[:, ns_idx], np.inf)
            best_row = np.argmin(sub_d2, axis=0)
            src_cell = excited_idx[best_row]
            has_s = self._has_source[src_cell]
            self._wave_source_x[ns_idx] = np.where(
                has_s, self._wave_source_x[src_cell], self._cell_x[src_cell]
            )
            self._wave_source_y[ns_idx] = np.where(
                has_s, self._wave_source_y[src_cell], self._cell_y[src_cell]
            )
            self._has_source[ns_idx] = True

        # Advance wavefront
        self._cell_excited[:] = False
        self._cell_excited[new_excited] = True
        self._cell_refractory[new_excited] = self._relay_refractory

        # Transition vegetative -> streaming on first excitation
        veg_and_excited = new_excited & (self._cell_state == self.STATE_VEGETATIVE)
        self._cell_state[veg_and_excited] = self.STATE_STREAMING

    def _update_camp_field(self, dt: float, temp_factor: float):
        """Update diffusing cAMP PDE field from excited cells."""
        excited_idx = np.flatnonzero(self._cell_excited)
        if len(excited_idx) > 0:
            fx = np.clip((self._cell_x[excited_idx] / self._field_scale).astype(np.int32), 1, self._fw - 2)
            fy = np.clip((self._cell_y[excited_idx] / self._field_scale).astype(np.int32), 1, self._fh - 2)
            scale_dep = dt  # dt-invariant total deposition per sim-second
            for ddx in (-1, 0, 1):
                for ddy in (-1, 0, 1):
                    w = (3.0 if (ddx == 0 and ddy == 0) else 1.0) * scale_dep
                    np.add.at(self._camp, (fy + ddy, fx + ddx), w)

        # Diffuse (sub-pixel safe for small dt)
        sigma = float(np.sqrt(max(2.0 * self._camp_diffusion * dt * temp_factor, 0.0))) / self._field_scale
        if sigma > 0.15:
            self._camp = cv2.GaussianBlur(
                self._camp, (0, 0), sigma, borderType=cv2.BORDER_REFLECT
            )
        # Exponential decay (exact dt-invariance)
        self._camp *= float(np.exp(-self._camp_decay * dt * temp_factor))
        np.clip(self._camp, 0.0, 30.0, out=self._camp)

    def eval_pulse_wave_at(
        self, xs: np.ndarray, ys: np.ndarray
    ) -> np.ndarray:
        """Evaluate causal, mound-centered cAMP wave amplitude at world coords (xs, ys).

        Waves originate strictly at actual pacemaker mound centers (or SLM
        illumination spots), travel outward with a crisp rising front and
        exponential trailing decay, and annihilate smoothly at territory
        boundaries between neighboring mounds.
        """
        out = np.zeros(xs.shape, dtype=np.float32)
        if not self._pulse_history:
            return out

        # Collect unique active source centers to compute soft Voronoi territories
        src_coords: list[tuple[float, float]] = []
        src_index: dict[tuple[float, float], int] = {}
        for px, py, _ in self._pulse_history:
            key = (round(px, 1), round(py, 1))
            if key not in src_index:
                src_index[key] = len(src_coords)
                src_coords.append((float(px), float(py)))

        n_src = len(src_coords)
        dists = np.empty((n_src,) + xs.shape, dtype=np.float32)
        for k_idx, (sx, sy) in enumerate(src_coords):
            dists[k_idx] = np.hypot(xs - np.float32(sx), ys - np.float32(sy))

        if n_src == 1:
            terr = np.ones((1,) + xs.shape, dtype=np.float32)
        else:
            d2 = dists * dists
            # Sharp yet smooth Voronoi collision/annihilation boundary
            temp = np.float32((self.width / 12.0) ** 2)
            scaled = -d2 / temp
            scaled -= scaled.max(axis=0, keepdims=True)
            exps = np.exp(np.clip(scaled, -40.0, 0.0))
            terr = exps / np.maximum(exps.sum(axis=0, keepdims=True), 1e-6)

        wave_speed = np.float32(self._wave_speed)
        sigma_front = np.float32(max(7.5, self._wave_ring_width * 0.36))
        lam_tail = np.float32(max(22.0, self._wave_ring_width * 1.45))
        inv_atten = np.float32(1.0 / (self.width * 1.25))

        for px, py, pt in self._pulse_history:
            dt_el = float(self._time - pt)
            if dt_el < 0.0:
                continue
            k_idx = src_index[(round(px, 1), round(py, 1))]
            d_pm = dists[k_idx]
            front_r = np.float32(dt_el) * wave_speed
            delta = front_r - d_pm  # >0 behind front, <0 ahead of front

            # Steep Gaussian leading rise ahead of front, exponential decay behind
            rise = np.exp(-0.5 * np.minimum(delta / sigma_front, np.float32(0.0)) ** 2)
            tail = np.exp(-np.maximum(delta, np.float32(0.0)) / lam_tail)
            prof = np.where(delta < 0.0, rise, tail)

            # Mound-center ignition flash when pulse fires (dt_el in 0..2.2 sim-s)
            if dt_el < 3.0:
                core_flash = np.exp(-0.5 * (d_pm / np.float32(18.0)) ** 2) * np.float32(
                    np.exp(-dt_el / 1.35)
                )
                prof = np.maximum(prof, core_flash)

            # Mild radial attenuation + smooth territory annihilation
            val = prof * np.exp(-d_pm * inv_atten) * terr[k_idx]
            out = np.maximum(out, val)

        return np.clip(out, 0.0, 1.15)

    def _move_cells(self, dt: float, temp_factor: float):
        """Vectorized dt-invariant chemotaxis, dendritic stream bundling, and smooth morphology."""
        n = self.n_cells
        if n == 0:
            return

        sqrt_dt = float(np.sqrt(max(dt, 1e-6)))
        cx = self._cell_x
        cy = self._cell_y
        state = self._cell_state
        has_src = self._has_source

        # Pairwise vectors between all cells: (N, N)
        dx_all = cx[None, :] - cx[:, None]
        dy_all = cy[None, :] - cy[:, None]
        d2_all = dx_all * dx_all + dy_all * dy_all
        np.fill_diagonal(d2_all, 1e12)
        dist_all = np.sqrt(d2_all)

        # Evaluate real mound-originated cAMP wave at every cell position FIRST
        local_wave = self.eval_pulse_wave_at(
            cx.astype(np.float32), cy.astype(np.float32)
        ).astype(np.float64)

        # Wake vegetative cells touched by a propagating cAMP wavefront from their nearest active source
        if self._pulse_history:
            veg_no_src = (state == self.STATE_VEGETATIVE) & (local_wave > 0.42)
            if np.any(veg_no_src):
                vn_idx = np.flatnonzero(veg_no_src)
                # Assign to nearest active source in pulse history
                src_pts = list({(round(px, 1), round(py, 1)): (px, py) for px, py, _ in self._pulse_history}.values())
                sx_arr = np.array([p[0] for p in src_pts], dtype=np.float64)
                sy_arr = np.array([p[1] for p in src_pts], dtype=np.float64)
                d_to_s = np.hypot(
                    cx[vn_idx][:, None] - sx_arr[None, :],
                    cy[vn_idx][:, None] - sy_arr[None, :],
                )
                best_s = np.argmin(d_to_s, axis=1)
                self._wave_source_x[vn_idx] = sx_arr[best_s]
                self._wave_source_y[vn_idx] = sy_arr[best_s]
                self._has_source[vn_idx] = True
                self._cell_state[vn_idx] = self.STATE_STREAMING
                state = self._cell_state
                has_src = self._has_source

        # Soft short-range steric repulsion (keeps streaming chains and 3D mounds natural)
        rep_radius = 5.4
        rep_mask = dist_all < rep_radius
        rep_vx = np.zeros(n, dtype=np.float64)
        rep_vy = np.zeros(n, dtype=np.float64)
        if np.any(rep_mask):
            overlap = np.where(rep_mask, (rep_radius - dist_all) / rep_radius, 0.0)
            inv_d = 1.0 / np.maximum(dist_all, 0.5)
            rep_vx = -np.sum(overlap * dx_all * inv_d, axis=1) * 1.40 * temp_factor
            rep_vy = -np.sum(overlap * dy_all * inv_d, axis=1) * 1.40 * temp_factor

        # Base vector toward known wave source (pacemaker mound / SLM)
        dx_src = self._wave_source_x - cx
        dy_src = self._wave_source_y - cy
        dist_src = np.hypot(dx_src, dy_src) + 1e-8
        ux_src = np.where(has_src, dx_src / dist_src, 0.0)
        uy_src = np.where(has_src, dy_src / dist_src, 0.0)

        # Strong dendritic head-to-tail + lateral stream-bundling cohesion:
        # Cells steer toward forward neighbors AND zipper laterally with adjacent
        # streaming cells of the same mound, forming lush branching dendritic rivers!
        coh_vx = np.zeros(n, dtype=np.float64)
        coh_vy = np.zeros(n, dtype=np.float64)
        bundle_vx = np.zeros(n, dtype=np.float64)
        bundle_vy = np.zeros(n, dtype=np.float64)
        stream_mask = (state == self.STATE_STREAMING) & has_src
        if np.count_nonzero(stream_mask) >= 2:
            same_src = (
                np.hypot(
                    self._wave_source_x[None, :] - self._wave_source_x[:, None],
                    self._wave_source_y[None, :] - self._wave_source_y[:, None],
                ) < 55.0
            )
            inv_d = 1.0 / np.maximum(dist_all, 1e-4)
            fwd_cos = (dx_all * ux_src[:, None] + dy_all * uy_src[:, None]) * inv_d

            # 1) Head-to-tail forward stream following
            nbr_fwd = (
                stream_mask[:, None]
                & (state[None, :] >= self.STATE_STREAMING)
                & has_src[None, :]
                & same_src
                & (dist_all > 4.5)
                & (dist_all < 38.0)
                & (dist_src[None, :] < dist_src[:, None] - 1.2)
                & (fwd_cos > 0.25)
            )
            if np.any(nbr_fwd):
                w_coh = np.where(nbr_fwd, (1.0 - dist_all / 38.0) * (np.maximum(fwd_cos, 0.0) ** 1.2), 0.0)
                w_sum = np.sum(w_coh, axis=1)
                has_coh = w_sum > 1e-6
                if np.any(has_coh):
                    tx = np.sum(w_coh * dx_all * inv_d, axis=1) / np.maximum(w_sum, 1e-6)
                    ty = np.sum(w_coh * dy_all * inv_d, axis=1) / np.maximum(w_sum, 1e-6)
                    t_norm = np.hypot(tx, ty) + 1e-8
                    coh_vx = np.where(has_coh, (tx / t_norm) * self._chemo_speed * temp_factor, 0.0)
                    coh_vy = np.where(has_coh, (ty / t_norm) * self._chemo_speed * temp_factor, 0.0)

            # 2) Gentle lateral river-tributary bundling (forms fine 1-3 cell rivulets without chunky blobs)
            nbr_lat = (
                stream_mask[:, None]
                & (state[None, :] == self.STATE_STREAMING)
                & has_src[None, :]
                & same_src
                & (dist_all > 6.0)
                & (dist_all < 22.0)
                & (dist_src[:, None] > 24.0)
                & (fwd_cos > -0.25)
                & (fwd_cos < 0.78)
            )
            if np.any(nbr_lat):
                # Project neighbor vector onto perpendicular to radial direction
                px_src = -uy_src
                py_src = ux_src
                lat_proj = dx_all * px_src[:, None] + dy_all * py_src[:, None]
                w_lat = np.where(nbr_lat, (1.0 - dist_all / 22.0), 0.0)
                w_lsum = np.sum(w_lat, axis=1)
                has_lat = w_lsum > 1e-6
                if np.any(has_lat):
                    avg_lat = np.sum(w_lat * np.sign(lat_proj), axis=1) / np.maximum(w_lsum, 1e-6)
                    lat_mag = np.clip(avg_lat, -1.0, 1.0) * self._chemo_speed * 0.28 * temp_factor
                    bundle_vx = np.where(has_lat, px_src * lat_mag, 0.0)
                    bundle_vy = np.where(has_lat, py_src * lat_mag, 0.0)

        # Chemotaxis velocity toward wave source — pulses clearly faster when cAMP wave arrives
        # (authentic periodic chemotactic surging of Dictyostelium!)
        wave_surge = 0.44 + 0.62 * np.clip(local_wave, 0.0, 1.0)
        chemo_strength = np.minimum(1.0, dist_src / 24.0) * wave_surge
        chemo_vx = np.where(has_src, self._chemo_speed * ux_src * temp_factor * chemo_strength, 0.0)
        chemo_vy = np.where(has_src, self._chemo_speed * uy_src * temp_factor * chemo_strength, 0.0)

        # Blend direct chemotaxis + head-to-tail following + lateral tributary bundling
        has_coh_vec = (coh_vx * coh_vx + coh_vy * coh_vy) > 1e-6
        stream_chemo_vx = np.where(
            has_coh_vec,
            0.38 * chemo_vx + 0.62 * coh_vx * wave_surge,
            chemo_vx,
        ) + bundle_vx
        stream_chemo_vy = np.where(
            has_coh_vec,
            0.38 * chemo_vy + 0.62 * coh_vy * wave_surge,
            chemo_vy,
        ) + bundle_vy

        # Persistent random walk (dt-invariant angular diffusion)
        self._cell_heading += self.rng.normal(0.0, 0.40 * sqrt_dt, n)
        rand_vx = self._random_speed * np.cos(self._cell_heading) * temp_factor
        rand_vy = self._random_speed * np.sin(self._cell_heading) * temp_factor

        # Combine velocity by cell state
        agg_mask = state == self.STATE_AGGREGATED
        veg_mask = state == self.STATE_VEGETATIVE

        vx = np.zeros(n, dtype=np.float64)
        vy = np.zeros(n, dtype=np.float64)

        # Vegetative cells
        vx[veg_mask] = chemo_vx[veg_mask] * 0.30 + rand_vx[veg_mask] + rep_vx[veg_mask] * 0.6
        vy[veg_mask] = chemo_vy[veg_mask] * 0.30 + rand_vy[veg_mask] + rep_vy[veg_mask] * 0.6

        # Streaming cells
        vx[stream_mask] = stream_chemo_vx[stream_mask] + rand_vx[stream_mask] * 0.16 + rep_vx[stream_mask] * 0.60
        vy[stream_mask] = stream_chemo_vy[stream_mask] + rand_vy[stream_mask] * 0.16 + rep_vy[stream_mask] * 0.60

        # Aggregated mound cells: compact 3D mound packing centered tightly on their pacemaker
        if np.any(agg_mask):
            mound_drift = 0.72 * temp_factor * np.minimum(1.0, dist_src[agg_mask] / 14.0)
            has_s_agg = has_src[agg_mask]
            vx[agg_mask] = (
                np.where(has_s_agg, mound_drift * ux_src[agg_mask], 0.0)
                + rep_vx[agg_mask] * 0.45
            )
            vy[agg_mask] = (
                np.where(has_s_agg, mound_drift * uy_src[agg_mask], 0.0)
                + rep_vy[agg_mask] * 0.45
            )

        # Keep pacemaker cells gently anchored at their exact mound centers
        if len(self._pacemaker_indices) > 0:
            pm = self._pacemaker_indices
            vx[pm] = (self._pacemaker_anchor_x - cx[pm]) * 0.8
            vy[pm] = (self._pacemaker_anchor_y - cy[pm]) * 0.8

        # Integrate positions (exact dt scaling + sqrt(dt) thermal jitter in mounds)
        self._cell_x += vx * dt
        self._cell_y += vy * dt
        if np.any(agg_mask):
            n_agg = int(np.count_nonzero(agg_mask))
            self._cell_x[agg_mask] += self.rng.normal(0.0, 0.10 * sqrt_dt, n_agg)
            self._cell_y[agg_mask] += self.rng.normal(0.0, 0.10 * sqrt_dt, n_agg)

        # Store chemotactic direction for inspection
        self._chemo_dx = stream_chemo_vx
        self._chemo_dy = stream_chemo_vy

        # Boundary reflection (physical PlateSpec well boundary if attached)
        margin = 10.0
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            nx_d, ny_d, nh_d, _ = wb.reflect_headings(
                self._cell_x, self._cell_y, self._cell_heading, margin=12.0
            )
            self._cell_x = np.clip(nx_d, margin, self.width - margin)
            self._cell_y = np.clip(ny_d, margin, self.height - margin)
            self._cell_heading = nh_d
        else:
            lo_x = self._cell_x < margin
            hi_x = self._cell_x > self.width - margin
            lo_y = self._cell_y < margin
            hi_y = self._cell_y > self.height - margin
            if np.any(lo_x):
                self._cell_x[lo_x] = margin + 1.0
                self._cell_heading[lo_x] = self.rng.uniform(-np.pi / 2, np.pi / 2, int(np.count_nonzero(lo_x)))
            if np.any(hi_x):
                self._cell_x[hi_x] = self.width - margin - 1.0
                self._cell_heading[hi_x] = self.rng.uniform(np.pi / 2, 3 * np.pi / 2, int(np.count_nonzero(hi_x)))
            if np.any(lo_y):
                self._cell_y[lo_y] = margin + 1.0
                self._cell_heading[lo_y] = self.rng.uniform(0.0, np.pi, int(np.count_nonzero(lo_y)))
            if np.any(hi_y):
                self._cell_y[hi_y] = self.height - margin - 1.0
                self._cell_heading[hi_y] = self.rng.uniform(-np.pi, 0.0, int(np.count_nonzero(hi_y)))

        # ── Smooth continuous visual orientation, elongation, cAMP & pseudopod phase ──
        speed = np.hypot(vx, vy)
        moving = speed > 0.12
        target_angle = np.where(
            moving,
            np.arctan2(vy, vx),
            np.where(has_src, np.arctan2(uy_src, ux_src), self._cell_heading),
        )
        d_ang = np.arctan2(
            np.sin(target_angle - self._cell_orient),
            np.cos(target_angle - self._cell_orient),
        )
        turn_alpha = 1.0 - np.exp(-dt * 1.85 * temp_factor)
        self._cell_orient = (self._cell_orient + d_ang * turn_alpha) % (2.0 * np.pi)

        if np.any(stream_mask):
            d_h = np.arctan2(
                np.sin(self._cell_orient[stream_mask] - self._cell_heading[stream_mask]),
                np.cos(self._cell_orient[stream_mask] - self._cell_heading[stream_mask]),
            )
            self._cell_heading[stream_mask] += d_h * (1.0 - np.exp(-dt * 0.9 * temp_factor))

        # Smooth intracellular cAMP level (fast rise on wave arrival, realistic exponential decay)
        # Re-evaluate at updated cell positions so rendering is 100% locked to cells
        local_wave_now = self.eval_pulse_wave_at(
            self._cell_x.astype(np.float32), self._cell_y.astype(np.float32)
        ).astype(np.float64)
        target_camp = np.maximum(local_wave_now, self._cell_excited.astype(np.float64) * 1.05)
        rise = target_camp > self._cell_camp_level
        alpha_rise = 1.0 - np.exp(-dt * 2.6 * temp_factor)
        alpha_decay = 1.0 - np.exp(-dt * 0.52 * temp_factor)
        self._cell_camp_level = np.where(
            rise,
            self._cell_camp_level + (target_camp - self._cell_camp_level) * alpha_rise,
            self._cell_camp_level + (target_camp - self._cell_camp_level) * alpha_decay,
        )

        # Smooth polarization / elongation state:
        # Streaming amoebae strongly elongate as the cAMP wave crest sweeps through them!
        target_elong = np.where(
            agg_mask,
            0.26,
            np.where(stream_mask, 0.72 + 0.24 * np.minimum(local_wave_now, 1.0), 0.18),
        )
        elong_alpha = 1.0 - np.exp(-dt * 0.85 * temp_factor)
        self._cell_elongation += (target_elong - self._cell_elongation) * elong_alpha

        # Continuous pseudopod ruffling phase
        self._pseudo_phase = (
            self._pseudo_phase + self._pseudo_omega * dt * temp_factor
        ) % (2.0 * np.pi)

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine initial amoebae."""
        self._well_boundary = boundary
        if boundary is None:
            return
        sdf, _, _ = boundary.sdf_and_normal(self._cell_x, self._cell_y)
        outside = sdf > -12.0
        if np.any(outside):
            rx, ry = boundary.sample_inside(
                self.rng, int(np.count_nonzero(outside)),
                margin=12.0, width=self.width, height=self.height,
            )
            self._cell_x[outside] = rx
            self._cell_y[outside] = ry
        if len(self._pacemaker_indices) > 0:
            self._pacemaker_anchor_x = self._cell_x[self._pacemaker_indices].copy()
            self._pacemaker_anchor_y = self._cell_y[self._pacemaker_indices].copy()
            for i, cell_idx in enumerate(self._pacemaker_indices):
                self._wave_source_x[cell_idx] = self._pacemaker_anchor_x[i]
                self._wave_source_y[cell_idx] = self._pacemaker_anchor_y[i]

    def _update_states(self, dt: float = 1.0):
        """Update cell states: streaming cells arriving at dense mounds -> aggregated."""
        streaming_mask = self._cell_state == self.STATE_STREAMING
        self._cell_streaming_time[streaming_mask] += dt

        candidates = np.flatnonzero(streaming_mask & (self._cell_streaming_time >= 10.0))
        if len(candidates) == 0:
            return

        # Cells reaching close to their mound pacemaker OR densely crowded become aggregated
        d_src = np.hypot(
            self._cell_x[candidates] - self._wave_source_x[candidates],
            self._cell_y[candidates] - self._wave_source_y[candidates],
        )
        active_mask = self._cell_state >= self.STATE_STREAMING
        active_x = self._cell_x[active_mask]
        active_y = self._cell_y[active_mask]

        dx = active_x[None, :] - self._cell_x[candidates][:, None]
        dy = active_y[None, :] - self._cell_y[candidates][:, None]
        neighbors = np.sum((dx * dx + dy * dy) < (20.0 ** 2), axis=1) - 1
        # Only aggregate once a cell actually arrives near its mound/SLM center
        # (prevents mid-stream cells from stalling prematurely!)
        to_agg = candidates[((d_src < 28.0) & (neighbors >= 4)) | (d_src < 14.0)]
        if len(to_agg) > 0:
            self._cell_state[to_agg] = self.STATE_AGGREGATED

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — SLM mask is cached between snaps."""
        self.step(dt)

    # ── Rendering ──

    def _read_temperature(self):
        temp_state = self.state_devices.get("Temperature", {})
        label = temp_state.get("label", temp_state.get("Label", "22°C"))
        try:
            self._temperature = float(label.replace("°C", ""))
        except (ValueError, AttributeError):
            pass

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        origin, scale, shape = self._viewport_params()
        return self._renderer.render_transmitted_fields(self, origin, scale, shape)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS read noise."""
        origin, scale, shape = self._viewport_params()
        if mode_id == 1:
            raw = self._renderer.render_gfp(self, origin, scale, shape).astype(np.float32)
            return np.maximum(raw - np.float32(self._renderer.GFP_BG), np.float32(0.0))
        raw = self._renderer.render_camp(self, origin, scale, shape).astype(np.float32)
        return np.maximum(raw - np.float32(self._renderer.CAMP_BG), np.float32(0.0))

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render directly into viewport pixels for the requested channel mode."""
        origin, scale, shape = self._viewport_params()
        if mode == 1:
            return self._renderer.render_gfp(self, origin, scale, shape)
        if mode == 2:
            return self._renderer.render_camp(self, origin, scale, shape)
        return self._renderer.render_darkfield(self, origin, scale, shape)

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
        """Re-randomize cell positions, pacemakers, cAMP field, etc."""
        if seed is not None:
            new_seed = seed
            self.rng = np.random.default_rng(seed)
            self._noise_rng = np.random.default_rng(seed + 7777)
        else:
            self._reset_count = getattr(self, "_reset_count", 0) + 1
            offset = self._reset_count * 9973
            new_seed = self._seed + offset
            self.rng = np.random.default_rng(new_seed)
            self._noise_rng = np.random.default_rng(self._seed + 7777 + offset)

        n = self.n_cells
        margin = 30
        self._cell_x = self.rng.uniform(margin, self.width - margin, n).astype(np.float64)
        self._cell_y = self.rng.uniform(margin, self.height - margin, n).astype(np.float64)
        self._cell_state = np.full(n, self.STATE_VEGETATIVE, dtype=np.int32)
        self._cell_gfp = self.rng.random(n) < 0.7
        self._cell_size = self.rng.uniform(3.0, 5.0, n)
        self._cell_heading = self.rng.uniform(0, 2 * np.pi, n)
        self._cell_excited[:] = False
        self._cell_refractory[:] = 0.0
        self._cell_streaming_time[:] = 0.0
        self._chemo_dx[:] = 0.0
        self._chemo_dy[:] = 0.0
        self._wave_source_x[:] = 0.0
        self._wave_source_y[:] = 0.0
        self._has_source[:] = False

        # Pacemakers
        self._pacemaker_indices = self._select_pacemakers(self._n_pacemakers)
        self._pacemaker_anchor_x = (
            self._cell_x[self._pacemaker_indices].copy()
            if self._n_pacemakers > 0 else np.array([], dtype=np.float64)
        )
        self._pacemaker_anchor_y = (
            self._cell_y[self._pacemaker_indices].copy()
            if self._n_pacemakers > 0 else np.array([], dtype=np.float64)
        )
        self._pacemaker_timer = self._init_pacemaker_timers(self._pulse_periods)
        for i, cell_idx in enumerate(self._pacemaker_indices):
            self._wave_source_x[cell_idx] = self._pacemaker_anchor_x[i]
            self._wave_source_y[cell_idx] = self._pacemaker_anchor_y[i]
            self._has_source[cell_idx] = True
        self._pulse_history.clear()
        self._pulse_chirality_map.clear()
        self._pulse_period_map.clear()
        self._wave_accum = 0.0
        self._slm_pulse_cooldown = 0.0

        # cAMP field & mounds
        self._camp[:] = 0.0
        self._mound_centers = []

        # Appearance state & renderer caches
        self._init_appearance_state(new_seed)
        self._slm_mask = None
        self._renderer.reset(new_seed)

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
            cx, cy = ax[i], ay[i]
            for _ in range(5):
                dists = np.hypot(ax - cx, ay - cy)
                mask = dists < radius
                if not np.any(mask):
                    break
                cx = np.mean(ax[mask])
                cy = np.mean(ay[mask])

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
