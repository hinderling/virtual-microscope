"""
MicrofluidicsSim — Two-Pump Y-Junction Laminar Chemotaxis Microfluidics Simulator.

A physically authentic PDMS Y-junction microfluidic chip with two independently
controllable inlet syringe pumps (PumpTop = clear buffer C=0, PumpBottom =
fluorescein-tagged chemoattractant C=1), a real 2D Stokes/Poiseuille laminar
advection-diffusion PDE solver, and adherent gradient-sensing chemotactic cells.

Device geometry:
  - Left ~30% (x < ~148): two 41° angled diagonal PDMS inlet arms meeting at a
    smoothly filleted Y-apex nose.
  - Main observation chamber (x >= ~148): horizontal parallel-walled PDMS channel
    housing adherent crawling amoeboid/neutrophil-like cells.

Fluidics & transport physics:
  - Exact divergence-free 2D Stokes/Poiseuille velocity basis solved once at init
    and superposed linearly for any (PumpTop, PumpBottom) combination.
  - Dividing streamline occupies bottom flux fraction f_bot = Q_bot / (Q_top + Q_bot).
  - Unconditionally stable 2nd-order BFECC semi-Lagrangian advection + strictly
    mass-conserving Neumann-wall Fickian diffusion (dC/dt = D lap(C)).
  - Stopping both pumps (Off + Off) zeroes velocity identically and lets the
    remaining fluorescein diffuse smoothly until uniform.

Chemotaxis biology:
  - ~36 adherent amoeboid cells sample C and spatial gradient (dC/dx, dC/dy)
    across their body via receptor-occupancy sensing dR/dx ~ Kd/(Kd+C)^2 * grad(C).
  - Cells polarize (broad ruffled lamellipodium + granular cell body + trailing
    uropod) toward higher chemoattractant and actively crawl up the gradient.
  - Gentle laminar fluid shear coupling + pairwise cell-cell & PDMS wall steric
    exclusion (zero overlaps).

Channels:
  - mode 0 (phase-contrast): Micromachined PDMS Y-junction + polarized crawling cells
  - mode 1 (DAPI):           Chromatin-textured lobed/oval nuclei
  - mode 2 (fluorescein):    Live 2D laminar chemoattractant concentration field C(x,y)
                             with realistic cell dye-exclusion shadows
"""

from __future__ import annotations

import math
import numpy as np
import cv2

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from virtual_microscope.backends.microfluidics.devices import PUMP_FLOW_RATES
from virtual_microscope.backends.microfluidics.fluidics_pde import (
    YJunctionGeometry,
    YJunctionFluidicsPDE,
)


# Precomputed unit-circle angular basis for sculpted amoeboid cell polygons
_N_POLY = 40
_POLY_ANG = np.linspace(0.0, 2.0 * np.pi, _N_POLY, endpoint=False, dtype=np.float32)
_POLY_COS = np.cos(_POLY_ANG)
_POLY_SIN = np.sin(_POLY_ANG)
_POLY_COS2 = np.cos(2.0 * _POLY_ANG)
_POLY_COS3 = np.cos(3.0 * _POLY_ANG)
_POLY_COS4 = np.cos(4.0 * _POLY_ANG)
_POLY_SIN3 = np.sin(3.0 * _POLY_ANG)
_POLY_SIN5 = np.sin(5.0 * _POLY_ANG)
_POLY_COS5 = np.cos(5.0 * _POLY_ANG)
_FRONT_MASK = np.clip(_POLY_COS, 0.0, 1.0).astype(np.float32)
_REAR_MASK = np.clip(-_POLY_COS, 0.0, 1.0).astype(np.float32)
_SIDE_MASK = np.abs(_POLY_SIN).astype(np.float32)


def _parse_pump_value(val: str | float | int) -> tuple[float, str]:
    """Convert pump label or numeric rate to (flow_rate, canonical_label)."""
    if isinstance(val, str):
        rate = float(PUMP_FLOW_RATES.get(val, 1.8))
        return rate, val
    fval = max(0.0, float(val))
    # Nearest label for display
    best_lbl = min(PUMP_FLOW_RATES, key=lambda k: abs(PUMP_FLOW_RATES[k] - fval))
    return fval, best_lbl


class MicrofluidicsSim(SimBase):
    """Two-pump Y-junction laminar chemotaxis microfluidic chip simulator."""

    continuous = True
    _default_temperature = 37.0
    wellplate_supported: bool = False

    def __init__(
        self,
        n_cells: int = 36,
        channel_width: int = 152,
        flow_speed: float = 3.0,
        world_size: int = 512,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_traps: int = 0,
        gradient: bool = True,
        pump_top: str | float = "Medium",
        pump_bottom: str | float = "Medium",
        diffusion_coeff: float = 24.0,
        chemotaxis_strength: float = 1.0,
        internal_scale: int = 4,
    ) -> None:
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=1.0,
            auto_step=False,
            snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,
                ("TagGFP2(483/506)", "BLUE"): 2,
            },
        )

        self.n_cells = int(max(4, n_cells))
        self.channel_width = int(np.clip(channel_width, 84, 224))
        self.flow_speed = float(flow_speed)
        self.n_traps = int(n_traps)
        self.has_gradient = bool(gradient)
        self.chemotaxis_strength = float(max(0.0, chemotaxis_strength))
        self._diffusion_coeff = float(max(1.0, diffusion_coeff))
        self._seed = int(seed)

        # Initial pump rates (used before/without UniMMCore state devices)
        self._init_q_top, self._init_lbl_top = _parse_pump_value(pump_top)
        self._init_q_bot, self._init_lbl_bot = _parse_pump_value(pump_bottom)
        self._q_top = self._init_q_top
        self._q_bot = self._init_q_bot
        self._lbl_top = self._init_lbl_top
        self._lbl_bot = self._init_lbl_bot
        self._manual_pump_override = False

        # Optical pipeline per channel
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.50, noise={}, vignette=0.0, rng_seed=seed + 100),
            1: OpticalPipeline(psf_sigma=0.72, noise={}, vignette=0.0, rng_seed=seed + 101),
            2: OpticalPipeline(psf_sigma=0.70, noise={}, vignette=0.0, rng_seed=seed + 102),
        }

        # Modular MicroscopeRig optics declarations
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 142.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("fluorescein", 2, "FITC"),
        ]

        # Render caches (invalidated on FOV / objective change)
        self._bf_static_cache = None
        self._tx_static_cache = None
        self._fluo_static_cache = None
        self._cell_tile_cache: dict = {}
        self._rendered_viewport_ready = False
        self._defocus_applied_in_render = False
        self._current_exposure = 50.0
        self._defocus_blur_table = {10: 1.1, 20: 1.5, 40: 2.2, 100: 3.5}

        # Geometry & 2D Stokes/Advection-Diffusion PDE
        self.geom = YJunctionGeometry(
            world_size=world_size,
            channel_width=float(self.channel_width),
            x_merge=148.0,
            arm_angle_deg=41.0,
            arm_width_ratio=0.55,
            fillet_nose=15.0,
            fillet_outer=14.0,
        )
        self._channel_y0 = int(round(self.geom.y_top))
        self._channel_y1 = int(round(self.geom.y_bot))

        # Scale velocity slightly if caller passed custom flow_speed != 3.0
        vel_scale = 11.5 * max(0.25, min(2.5, self.flow_speed / 3.0))
        self.pde = YJunctionFluidicsPDE(
            self.geom,
            grid_n=128,
            diffusion_coeff=self._diffusion_coeff,
            velocity_scale=vel_scale,
        )

        # Simulation state
        self.time = 0.0
        self._rng = np.random.default_rng(self._seed)
        self._noise_rng = np.random.default_rng(self._seed + 999)

        self._init_pdms_textures()
        self._reset_simulation_state(self._seed)

    # ── Initialization & Reset ───────────────────────────────────────────────

    def _reset_simulation_state(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self.time = 0.0
        self._q_top = self._init_q_top
        self._q_bot = self._init_q_bot
        self._lbl_top = self._init_lbl_top
        self._lbl_bot = self._init_lbl_bot
        self._manual_pump_override = False

        # Converge laminar fluorescein profile to crisp initial steady state
        self.pde.set_pump_rates(self._q_top, self._q_bot)
        if self.has_gradient:
            self.pde.initialize_steady_state(n_steps=34, dt=0.65)
        else:
            self.pde.conc.fill(0.0)

        self._init_cells()
        self._init_tracers()

    def reset_sample(self, seed: int | None = None) -> None:
        """Reset fluidics concentration field, cells, and micro-tracers."""
        use_seed = self._seed if seed is None else int(seed)
        self._reset_simulation_state(use_seed)

    def _init_cells(self) -> None:
        """Populate main observation chamber with non-overlapping chemotactic cells."""
        rng = self._rng
        n = self.n_cells
        x_min = self.geom.chamber_x_min + 12.0
        x_max = self.geom.chamber_x_max - 12.0
        y_min = self.geom.y_top + 13.0
        y_max = self.geom.y_bot - 13.0

        # Precomputed per-cell morphology & chemotaxis parameters
        self._cell_x = np.zeros(n, dtype=np.float64)
        self._cell_y = np.zeros(n, dtype=np.float64)
        self._cell_radius = rng.uniform(7.0, 9.8, size=n).astype(np.float64)
        self._cell_theta = rng.uniform(-np.pi, np.pi, size=n).astype(np.float64)
        self._cell_pol = rng.uniform(0.35, 0.72, size=n).astype(np.float64)
        self._cell_vx = np.zeros(n, dtype=np.float64)
        self._cell_vy = np.zeros(n, dtype=np.float64)
        self._cell_speed = rng.uniform(2.0, 2.8, size=n).astype(np.float64)
        self._cell_kd = rng.uniform(0.24, 0.42, size=n).astype(np.float64)
        self._cell_gain = rng.uniform(0.90, 1.30, size=n).astype(np.float64)
        self._cell_phase = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float64)
        self._cell_ruffle_freq = rng.uniform(0.55, 0.95, size=n).astype(np.float64)
        self._cell_lobe_asym = rng.uniform(-0.24, 0.24, size=n).astype(np.float64)
        self._cell_elong_bias = rng.uniform(0.85, 1.28, size=n).astype(np.float64)
        self._cell_nuc_kidney = rng.uniform(0.22, 0.48, size=n).astype(np.float64)
        self._cell_nuc_bright = rng.uniform(0.72, 1.18, size=n).astype(np.float64)
        self._cell_granularity = rng.uniform(0.85, 1.35, size=n).astype(np.float64)
        self._cell_tex_off = rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32)
        self._cell_alive = np.ones(n, dtype=np.bool_)

        # Rejection-sample clean non-overlapping positions across the chamber
        placed = 0
        for i in range(n):
            ri = float(self._cell_radius[i])
            best_xy = None
            best_clearance = -1e9
            for _ in range(120):
                cx = float(rng.uniform(x_min, x_max))
                cy = float(rng.uniform(y_min, y_max))
                if self.geom.sdf_scalar(cx, cy) < ri + 4.0:
                    continue
                min_clear = 1e9
                for j in range(placed):
                    d = math.hypot(cx - self._cell_x[j], cy - self._cell_y[j])
                    clear = d - 1.22 * (ri + float(self._cell_radius[j]))
                    if clear < min_clear:
                        min_clear = clear
                if min_clear >= 0.0:
                    best_xy = (cx, cy)
                    break
                if min_clear > best_clearance:
                    best_clearance = min_clear
                    best_xy = (cx, cy)
            self._cell_x[i], self._cell_y[i] = best_xy
            placed += 1

        # Pre-polarize cells gently toward the initial local gradient so frame 0
        # immediately displays realistic leading-edge orientation!
        if self.has_gradient and self.chemotaxis_strength > 0.0:
            for i in range(n):
                c0, gx, gy = self.pde.sample_conc_and_gradient(
                    self._cell_x[i], self._cell_y[i], span=float(self._cell_radius[i])
                )
                kd = float(self._cell_kd[i])
                occ_scale = kd / ((kd + c0) * (kd + c0))
                sx, sy = occ_scale * gx, occ_scale * gy
                smag = math.hypot(sx, sy)
                if smag > 0.0025:
                    g_ang = math.atan2(sy, sx)
                    # Blend initial orientation toward local gradient with natural biological spread
                    self._cell_theta[i] = g_ang + float(rng.normal(0.0, 0.32))
                    self._cell_pol[i] = float(
                        np.clip(0.35 + 0.60 * math.tanh(smag * 18.0), 0.28, 0.92)
                    )

    def _init_tracers(self) -> None:
        """Initialize tiny fluid-borne laminar micro-tracer particles."""
        rng = self._rng
        n_tr = 42
        self._tracer_x = np.zeros(n_tr, dtype=np.float64)
        self._tracer_y = np.zeros(n_tr, dtype=np.float64)
        self._tracer_r = rng.uniform(0.75, 1.25, size=n_tr).astype(np.float32)
        self._tracer_amp = rng.uniform(0.55, 1.0, size=n_tr).astype(np.float32)
        for k in range(n_tr):
            for _ in range(100):
                tx = float(rng.uniform(4.0, self.width - 4.0))
                ty = float(rng.uniform(12.0, self.height - 12.0))
                if self.geom.sdf_scalar(tx, ty) > 4.0:
                    self._tracer_x[k] = tx
                    self._tracer_y[k] = ty
                    break

    def _init_pdms_textures(self) -> None:
        """Precompute world-space matte PDMS elastomer micro-texture & specks."""
        w, h = self.width, self.height
        rng = np.random.default_rng(self._seed + 777)

        low = rng.standard_normal((max(4, h // 28), max(4, w // 28))).astype(np.float32)
        low = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        mid = rng.standard_normal((max(8, h // 10), max(8, w // 10))).astype(np.float32)
        mid = cv2.resize(mid, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = rng.standard_normal((h, w)).astype(np.float32)
        fine = cv2.GaussianBlur(fine, (0, 0), 1.35)
        row_var = rng.standard_normal((h, 1)).astype(np.float32)
        row_var = cv2.GaussianBlur(row_var, (1, 17), 3.0)
        self._pdms_tex_world = (
            1.45 * low + 0.72 * mid + 0.25 * fine + 0.32 * row_var
        ).astype(np.float32)

        # Static dust/micro-bubble specks on PDMS surface (strictly outside fluid)
        self._pdms_specks: list[tuple[float, float, float, float, float]] = []
        for _ in range(16):
            for _ in range(40):
                sx = float(rng.uniform(12.0, w - 12.0))
                sy = float(rng.uniform(12.0, h - 12.0))
                if self.geom.sdf_scalar(sx, sy) < -14.0:
                    if rng.random() < 0.4:
                        self._pdms_specks.append(
                            (sx, sy, float(rng.uniform(1.6, 3.0)), float(rng.uniform(12.0, 24.0)), float(rng.uniform(1.8, 3.0)))
                        )
                    else:
                        self._pdms_specks.append(
                            (sx, sy, float(rng.uniform(0.6, 1.3)), float(rng.uniform(12.0, 26.0)), float(rng.uniform(0.6, 1.2)))
                        )
                    break

        # Patchy PDMS edge scatter modulation for realistic epifluorescence wall glow
        sc = rng.standard_normal((16, 16)).astype(np.float32)
        self._wall_scatter_world = np.clip(
            0.85 + 0.35 * cv2.resize(sc, (w, h), interpolation=cv2.INTER_CUBIC),
            0.25,
            1.60,
        ).astype(np.float32)

    # ── Pump & Device State Synchronization ──────────────────────────────────

    def set_pump_rates(
        self,
        pump_top: str | float | None = None,
        pump_bottom: str | float | None = None,
    ) -> None:
        """Programmatically set top (buffer) and/or bottom (chemoattractant) pumps.

        Accepts preset labels ('Off', 'Slow', 'Medium', 'Fast') or numeric flow
        rates (>= 0). Syncs ``state_devices`` if PumpTop / PumpBottom exist.
        """
        if pump_top is not None:
            rate, lbl = _parse_pump_value(pump_top)
            self._q_top = rate
            self._lbl_top = lbl
            self._manual_pump_override = True
            if "PumpTop" in self.state_devices:
                self.state_devices["PumpTop"] = {
                    "state": str(list(PUMP_FLOW_RATES.keys()).index(lbl))
                    if lbl in PUMP_FLOW_RATES else "2",
                    "label": lbl,
                    "flow_rate": rate,
                }
        if pump_bottom is not None:
            rate, lbl = _parse_pump_value(pump_bottom)
            self._q_bot = rate
            self._lbl_bot = lbl
            self._manual_pump_override = True
            if "PumpBottom" in self.state_devices:
                self.state_devices["PumpBottom"] = {
                    "state": str(list(PUMP_FLOW_RATES.keys()).index(lbl))
                    if lbl in PUMP_FLOW_RATES else "2",
                    "label": lbl,
                    "flow_rate": rate,
                }
        self.pde.set_pump_rates(self._q_top, self._q_bot)

    def _read_pump_states(self) -> None:
        """Read PumpTop & PumpBottom (and optional legacy Perfusion) from state_devices."""
        changed = False
        if "PumpTop" in self.state_devices:
            dev = self.state_devices["PumpTop"]
            lbl = dev.get("label", self._lbl_top)
            rate = float(dev["flow_rate"]) if "flow_rate" in dev else float(PUMP_FLOW_RATES.get(lbl, self._q_top))
            if abs(rate - self._q_top) > 1e-6 or lbl != self._lbl_top:
                self._q_top = max(0.0, rate)
                self._lbl_top = str(lbl)
                changed = True

        if "PumpBottom" in self.state_devices:
            dev = self.state_devices["PumpBottom"]
            lbl = dev.get("label", self._lbl_bot)
            rate = float(dev["flow_rate"]) if "flow_rate" in dev else float(PUMP_FLOW_RATES.get(lbl, self._q_bot))
            if abs(rate - self._q_bot) > 1e-6 or lbl != self._lbl_bot:
                self._q_bot = max(0.0, rate)
                self._lbl_bot = str(lbl)
                changed = True

        if changed:
            self.pde.set_pump_rates(self._q_top, self._q_bot)

    def _temp_motility_factor(self) -> float:
        """Temperature scaling for cell chemotactic motility (Q10 ~ 1.6, ref 37°C)."""
        return self._temp_q10_factor(
            q10=1.6, t_ref=37.0, cold_cutoff=8.0, cold_floor=0.08, heat_cutoff=45.0,
        )

    def _temp_diffusion_factor(self) -> float:
        """Mild Stokes-Einstein temperature scaling for molecular diffusion."""
        temp_c = self._get_temperature()
        return float(np.clip((temp_c + 273.15) / (37.0 + 273.15), 0.75, 1.15))

    def get_concentration_field(self) -> np.ndarray:
        """Return a copy of the live 2D fluorescein concentration grid (128x128)."""
        return self.pde.conc.copy()

    def sample_concentration(self, x: float, y: float) -> float:
        return self.pde.sample_concentration(x, y)

    def sample_velocity(self, x: float, y: float) -> tuple[float, float]:
        return self.pde.sample_velocity(x, y)

    # ── Physics Step: 2D PDE + Receptor-Sensing Chemotaxis + Steric Exclusion ─

    def step(self, dt: float = 1.0) -> None:
        """Advance fluidics PDE, chemotactic crawling cells, and micro-tracers."""
        dt = float(dt)
        self._read_pump_states()
        if dt <= 0.0:
            return

        self.time += dt
        self._accumulate_z_drift(dt)

        # 1. Advance 2D advection-diffusion PDE
        if self.has_gradient:
            self.pde.step(dt=dt, diffusion_scale=self._temp_diffusion_factor())

        # 2. Advance adherent gradient-sensing chemotactic cells
        self._step_cells(dt)

        # 3. Advance laminar micro-tracer particles
        self._step_tracers(dt)

    def _step_cells(self, dt: float) -> None:
        """Update cell polarity via receptor-occupancy gradient sensing and crawl."""
        rng = self._rng
        n = self.n_cells
        motility = self._temp_motility_factor()
        chemo_gain = self.chemotaxis_strength

        # Substep so cells never tunnel into walls or neighbors even for large dt
        n_sub = max(1, int(math.ceil(dt / 0.5)))
        dt_sub = dt / n_sub
        sqrt_dt = math.sqrt(max(dt_sub, 1e-6))

        x_min_ch = self.geom.chamber_x_min + 6.0
        x_max_ch = float(self.width) - 8.0
        q_tot = self._q_top + self._q_bot

        for _ in range(n_sub):
            for i in range(n):
                if not self._cell_alive[i]:
                    continue
                xi = float(self._cell_x[i])
                yi = float(self._cell_y[i])
                ri = float(self._cell_radius[i])
                th = float(self._cell_theta[i])
                pol = float(self._cell_pol[i])

                # Sample chemoattractant concentration & spatial gradient across cell body
                if self.has_gradient and chemo_gain > 0.0:
                    c0, gx, gy = self.pde.sample_conc_and_gradient(xi, yi, span=ri * 1.15)
                    kd = float(self._cell_kd[i])
                    # Receptor-occupancy gradient dR/dx = Kd / (Kd + C)^2 * grad(C)
                    occ_sens = kd / ((kd + c0) * (kd + c0))
                    # Add gentle chemokinesis sensitivity at low-to-moderate C
                    sx = chemo_gain * float(self._cell_gain[i]) * occ_sens * gx
                    sy = chemo_gain * float(self._cell_gain[i]) * occ_sens * gy
                    s_mag = math.hypot(sx, sy)
                else:
                    s_mag = 0.0
                    sx = 0.0
                    sy = 0.0

                # Smooth Langevin-Keller-Segel reorientation toward gradient
                # s0 calibrated so |dC/dy| ~ 0.015/px produces strong alignment
                s0 = 0.012
                drive = math.tanh(s_mag / s0)
                if s_mag > 1e-6:
                    theta_grad = math.atan2(sy, sx)
                    torque = 1.65 * drive * math.sin(theta_grad - th)
                else:
                    torque = 0.0

                # Rotational diffusion (lower when locked onto a strong gradient)
                rot_noise = (0.48 - 0.24 * drive) * float(rng.normal(0.0, 1.0)) * sqrt_dt
                th += torque * dt_sub + rot_noise

                # Gently steer away if cell nose points directly into top/bottom wall
                d_wall, nx_w, ny_w = self.geom.sdf_and_normal(xi, yi)
                if d_wall < ri + 14.0:
                    # Wall normal points inward; smoothly repel/turn away so cells
                    # populate the chemoattractant zone rather than stacking on glass walls
                    w_ang = math.atan2(ny_w, nx_w)
                    wall_w = 1.0 - max(0.0, (d_wall - ri) / 14.0)
                    th += 1.45 * wall_w * math.sin(w_ang - th) * dt_sub

                # Wrap angle to [-pi, pi]
                th = math.atan2(math.sin(th), math.cos(th))

                # Polarization magnitude relaxes smoothly toward gradient strength
                # (amoeboid cells retain mild spontaneous polarization even in flat media)
                pol_target = 0.34 + 0.64 * math.tanh(s_mag / (0.60 * s0))
                pol += (pol_target - pol) * (1.0 - math.exp(-dt_sub / 2.0))

                # Active amoeboid crawling velocity along polarity direction
                v_crawl = float(self._cell_speed[i]) * motility * (0.58 + 0.62 * pol)
                vx = v_crawl * math.cos(th)
                vy = v_crawl * math.sin(th)

                # Subtle laminar fluid shear drag proportional to local flow (u, v)
                if q_tot > 1e-6:
                    ux_f, vy_f = self.pde.sample_velocity(xi, yi)
                    shear_k = 0.0085
                    vx += shear_k * ux_f
                    vy += shear_k * vy_f

                # Advance position + membrane ruffling phase
                xi += vx * dt_sub
                yi += vy * dt_sub
                self._cell_phase[i] += (
                    float(self._cell_ruffle_freq[i]) * (0.5 + 0.9 * pol) * motility * dt_sub
                )

                # Keep adherent cells inside the observation chamber horizontally
                if xi < x_min_ch + ri:
                    xi = x_min_ch + ri
                    if math.cos(th) < 0.0:
                        th = math.atan2(math.sin(th), abs(math.cos(th)))
                elif xi > x_max_ch - ri:
                    # Gentle turnaround near outlet or wrap if strongly pushed
                    xi = x_max_ch - ri
                    if math.cos(th) > 0.0:
                        th = math.atan2(math.sin(th), -abs(math.cos(th)))

                self._cell_x[i] = xi
                self._cell_y[i] = yi
                self._cell_theta[i] = th
                self._cell_pol[i] = pol
                self._cell_vx[i] = vx
                self._cell_vy[i] = vy

            # Steric cell-cell & PDMS wall projection (2 passes => zero overlaps!)
            self._resolve_steric_collisions(x_min_ch, x_max_ch)

    def _resolve_steric_collisions(self, x_min_ch: float, x_max_ch: float) -> None:
        """Enforce non-overlapping cell bodies and exact PDMS wall confinement."""
        n = self.n_cells
        xs = self._cell_x
        ys = self._cell_y
        rs = self._cell_radius

        for _ in range(2):
            # Pairwise cell-cell steric exclusion
            for i in range(n):
                xi = xs[i]
                yi = ys[i]
                ri = rs[i]
                for j in range(i + 1, n):
                    dx = xs[j] - xi
                    dy = ys[j] - yi
                    min_d = 1.12 * (ri + rs[j])
                    d2 = dx * dx + dy * dy
                    if d2 < min_d * min_d:
                        d = math.sqrt(d2) if d2 > 1e-10 else 1e-5
                        overlap = 0.5 * (min_d - d)
                        nx = dx / d
                        ny = dy / d
                        xi -= overlap * nx
                        yi -= overlap * ny
                        xs[j] += overlap * nx
                        ys[j] += overlap * ny
                xs[i] = xi
                ys[i] = yi

            # Exact PDMS wall exclusion
            for i in range(n):
                ri = float(rs[i])
                xi = float(np.clip(xs[i], x_min_ch + ri, x_max_ch - ri))
                yi = float(ys[i])
                d, nx, ny = self.geom.sdf_and_normal(xi, yi)
                wall_pad = ri + 2.8
                if d < wall_pad:
                    push = wall_pad - d
                    xi += push * nx
                    yi += push * ny
                xs[i] = xi
                ys[i] = yi

    def _step_tracers(self, dt: float) -> None:
        """Advect fluid-borne micro-tracers at true local laminar velocity."""
        rng = self._rng
        q_tot = self._q_top + self._q_bot
        n_tr = len(self._tracer_x)
        sqrt_dt = math.sqrt(max(dt, 1e-6))

        for k in range(n_tr):
            tx = float(self._tracer_x[k])
            ty = float(self._tracer_y[k])
            if q_tot > 1e-6:
                # RK2 advection along live laminar streamlines
                u0, v0 = self.pde.sample_velocity(tx, ty)
                xm = tx + 0.5 * dt * u0
                ym = ty + 0.5 * dt * v0
                um, vm = self.pde.sample_velocity(xm, ym)
                tx += dt * um + float(rng.normal(0.0, 0.25)) * sqrt_dt
                ty += dt * vm + float(rng.normal(0.0, 0.25)) * sqrt_dt
            else:
                # Pure Brownian jiggle when pumps are off
                tx += float(rng.normal(0.0, 0.55)) * sqrt_dt
                ty += float(rng.normal(0.0, 0.55)) * sqrt_dt

            # Respawn at inlets proportionally to Q_top : Q_bot when exiting right edge
            if tx > self.width - 2.0 or tx < 1.0 or self.geom.sdf_scalar(tx, ty) <= 2.0:
                if q_tot > 1e-6:
                    p_top = self._q_top / q_tot
                    use_top = rng.random() < p_top
                    # Spawn near left edge of chosen diagonal arm
                    tx = float(rng.uniform(4.0, 18.0))
                    yc = (
                        self.geom.top_arm_center_y(tx)
                        if use_top
                        else self.geom.bot_arm_center_y(tx)
                    )
                    spread = 0.72 * self.geom.h_arm / max(self.geom.cos_a, 0.3)
                    ty = float(yc + rng.uniform(-spread, spread))
                    if self.geom.sdf_scalar(tx, ty) <= 2.5:
                        ty = float(yc)
                else:
                    # Push back inside fluid if Brownian step hit wall
                    d, nx, ny = self.geom.sdf_and_normal(tx, ty)
                    if d < 3.0:
                        tx += (3.0 - d) * nx
                        ty += (3.0 - d) * ny
            self._tracer_x[k] = tx
            self._tracer_y[k] = ty

    # ── Viewport & Optical Helpers ───────────────────────────────────────────

    def _current_fov(self) -> tuple[float, float, float, int, int, float]:
        """Return (x0, y0, fov_world, out_h, out_w, scale_px_per_world)."""
        obj = int(getattr(self, "current_objectiv", 10))
        fov_world = float(self._FOV_MAP.get(obj, self.width))
        cx = float(self.camera_offset[0]) + self.viewport_width * 0.5
        cy = float(self.camera_offset[1]) + self.viewport_height * 0.5
        x0 = cx - 0.5 * fov_world
        y0 = cy - 0.5 * fov_world
        out_h = int(self.viewport_height)
        out_w = int(self.viewport_width)
        scale = float(out_w) / max(fov_world, 1.0)
        return x0, y0, fov_world, out_h, out_w, scale

    def _defocus_sigma(self, dz: float) -> float:
        obj = int(getattr(self, "current_objectiv", 10))
        dof = float(self._dof_table.get(obj, 4.0))
        excess = max(0.0, abs(float(dz)) - 0.5 * dof)
        if excess <= 0.0:
            return 0.0
        k = float(self._defocus_blur_table.get(obj, 1.2))
        return min(18.0, excess * 0.32 * k)

    def _get_cell_tile(self, scale: float) -> np.ndarray:
        """Reusable fine granular cytoplasm texture tile (phase-dense organelles)."""
        key = round(float(scale), 2)
        if key not in self._cell_tile_cache:
            n = 128
            rng = np.random.default_rng(self._seed + 404)
            # Organelle granules + micro-vesicles
            coarse = rng.standard_normal((n // 4, n // 4)).astype(np.float32)
            coarse = cv2.resize(coarse, (n, n), interpolation=cv2.INTER_CUBIC)
            fine = rng.standard_normal((n, n)).astype(np.float32)
            fine = cv2.GaussianBlur(fine, (0, 0), max(0.55, 0.42 * min(scale, 3.0)))
            # Sparse punctate dark lysosomes/granules
            puncta = (rng.random((n, n)) < 0.035).astype(np.float32)
            puncta = cv2.GaussianBlur(puncta, (0, 0), max(0.6, 0.55 * min(scale, 2.5)))
            tile = (0.40 * coarse + 0.55 * fine + 1.85 * puncta).astype(np.float32)
            tile -= float(tile.mean())
            tile /= max(float(tile.std()), 1e-4)
            self._cell_tile_cache[key] = tile
        return self._cell_tile_cache[key]

    def _cell_amoeboid_polygon(
        self,
        i: int,
        px: float,
        py: float,
        scale: float,
    ) -> tuple[np.ndarray, float, float, float]:
        """Build 40-vertex sculpted polarized amoeboid cell contour in viewport px.

        Features (matching real crawling neutrophil/HL-60 phase-contrast morphology):
          - Broad flared & scalloped leading-edge lamellipodium fan pointing along theta_i
          - Elongated axial body with slender waist behind the leading fan
          - Distinct tapered trailing uropod tail opposite theta_i
        Returns (pts[40,2], r_px, theta, pol).
        """
        r_px = max(3.2, float(self._cell_radius[i]) * scale)
        th = float(self._cell_theta[i])
        pol = float(self._cell_pol[i])
        ph = float(self._cell_phase[i])
        asym = float(self._cell_lobe_asym[i])
        ebias = float(self._cell_elong_bias[i])

        # Organic membrane ruffling & pseudopod lobes concentrated on leading fan
        ruffle = (
            0.135 * (0.45 + 0.75 * pol) * np.sin(3.0 * _POLY_ANG + ph)
            + 0.085 * (0.40 + 0.85 * pol) * np.cos(5.0 * _POLY_ANG - 1.2 * ph)
            + 0.055 * np.sin(7.0 * _POLY_ANG + 0.9 * ph + float(i))
            + 0.045 * np.cos(4.0 * _POLY_ANG - 0.6 * ph + 1.7 * float(i))
        )
        # Sculpted polarized teardrop-fan profile:
        # 1) Extended broad leading lamellipodium fan (+x in local frame)
        front_fan = (0.34 * pol) * _FRONT_MASK + (0.20 * pol) * np.power(_FRONT_MASK, 0.6) * _SIDE_MASK
        # 2) Slender tapered trailing uropod (-x in local frame)
        tail_ext = (0.46 * pol) * np.power(_REAR_MASK, 2.4)
        waist_pinch = (0.36 * pol) * _SIDE_MASK * (0.30 + 0.70 * _REAR_MASK)
        lobe_bias = asym * _POLY_SIN3 * (0.4 + 0.6 * _FRONT_MASK)

        r_local = r_px * np.clip(
            0.90 + front_fan + tail_ext - waist_pinch + lobe_bias + ruffle * (0.30 + 0.95 * _FRONT_MASK),
            0.34,
            1.85,
        )

        # Axial elongation along polarity vector (1.18x when weakly polarized, up to 1.65x when climbing gradient)
        ax_stretch = 1.0 + 0.42 * pol * ebias
        lat_squeeze = 1.0 / math.sqrt(ax_stretch)
        lx = r_local * _POLY_COS * ax_stretch
        ly = r_local * _POLY_SIN * lat_squeeze

        # Rotate into viewport coordinates
        ct = math.cos(th)
        st = math.sin(th)
        pts = np.empty((_N_POLY, 2), dtype=np.float32)
        pts[:, 0] = px + lx * ct - ly * st
        pts[:, 1] = py + lx * st + ly * ct
        return pts, r_px, th, pol

    def _viewport_world_coords(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int
    ) -> tuple[np.ndarray, np.ndarray]:
        xs = x0 + (np.arange(out_w, dtype=np.float32) + 0.5) * (fov_world / out_w)
        ys = y0 + (np.arange(out_h, dtype=np.float32) + 0.5) * (fov_world / out_h)
        return np.meshgrid(xs, ys)

    # ── Static PDMS Background Builders (Cached per FOV) ─────────────────────

    def _build_bf_static(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int, scale: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build cached viewport static PDMS phase-contrast base + fluid mask + sdf."""
        key = (round(x0, 3), round(y0, 3), round(fov_world, 3), out_h, out_w)
        if self._bf_static_cache is not None and self._bf_static_cache[0] == key:
            return self._bf_static_cache[1]

        wx, wy = self._viewport_world_coords(x0, y0, fov_world, out_h, out_w)
        sdf = self.geom.sdf_array(wx, wy)
        fluid_soft = np.clip(0.5 + sdf * np.float32(0.85 * scale), 0.0, 1.0).astype(np.float32)

        # Sample world PDMS elastomer micro-texture into viewport
        map_x = np.clip(wx, 0.0, self.width - 1.001).astype(np.float32)
        map_y = np.clip(wy, 0.0, self.height - 1.001).astype(np.float32)
        tex = cv2.remap(self._pdms_tex_world, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Matte dark-gray PDMS elastomer (~104) vs slightly brighter aqueous lumen (~136)
        base_pdms = np.float32(104.0) + np.float32(1.3) * tex
        base_fluid = np.float32(136.0) + np.float32(0.25) * tex
        img = base_pdms * (1.0 - fluid_soft) + base_fluid * fluid_soft

        # Photorealistic vertical SU-8 / PDMS wall optical refraction (matches reference!):
        # 1) Razor-sharp deep dark refractive wall line right at sdf == 0
        wall_dark = np.exp(-0.5 * (sdf / np.float32(1.25)) ** 2)
        img -= np.float32(82.0) * wall_dark

        # 2) Bright Zernike phase-contrast halo immediately inside the aqueous lumen
        inner_halo = np.exp(-0.5 * ((sdf - np.float32(3.1)) / np.float32(1.65)) ** 2) * (sdf > 0.0)
        img += np.float32(34.0) * inner_halo

        # 3) Subtle vertical-wall double bevel refraction just inside the PDMS edge
        outer_bright = np.exp(-0.5 * ((sdf + np.float32(2.6)) / np.float32(1.15)) ** 2) * (sdf < 0.0)
        outer_shadow = np.exp(-0.5 * ((sdf + np.float32(5.2)) / np.float32(1.80)) ** 2) * (sdf < 0.0)
        img += np.float32(16.0) * outer_bright - np.float32(10.0) * outer_shadow

        # 4) Static PDMS elastomer dust/micro-specks
        speck_sharp = np.zeros((out_h, out_w), dtype=np.float32)
        speck_soft = np.zeros((out_h, out_w), dtype=np.float32)
        for sx, sy, sr, sd, sb in self._pdms_specks:
            px_s = (sx - x0) * scale
            py_s = (sy - y0) * scale
            if -12.0 <= px_s <= out_w + 12.0 and -12.0 <= py_s <= out_h + 12.0:
                target = speck_soft if sb > 1.5 else speck_sharp
                cv2.circle(
                    target,
                    (int(round(px_s * 4.0)), int(round(py_s * 4.0))),
                    max(1, int(round(sr * scale * 4.0))),
                    float(sd),
                    -1,
                    cv2.LINE_AA,
                    shift=2,
                )
        if np.any(speck_sharp > 0.0):
            img -= fast_blur(speck_sharp, 0.75 * scale) * (1.0 - fluid_soft)
        if np.any(speck_soft > 0.0):
            img -= fast_blur(speck_soft, 2.2 * scale) * (1.0 - fluid_soft)

        # 5) Realistic radial Köhler phase-contrast vignetting
        vig = vignette_map((out_h, out_w), strength=0.22, clip=(0.52, 1.0))
        img *= vig

        result = (img.astype(np.float32), fluid_soft, sdf)
        self._bf_static_cache = (key, result)
        return result

    def _build_fluo_static(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int, scale: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build cached viewport remap coords, fluid mask, and PDMS edge scatter weight."""
        key = (round(x0, 3), round(y0, 3), round(fov_world, 3), out_h, out_w)
        if self._fluo_static_cache is not None and self._fluo_static_cache[0] == key:
            return self._fluo_static_cache[1]

        wx, wy = self._viewport_world_coords(x0, y0, fov_world, out_h, out_w)
        sdf = self.geom.sdf_array(wx, wy)
        fluid_mask = np.clip(0.5 + sdf * np.float32(0.90 * scale), 0.0, 1.0).astype(np.float32)

        # Remap coordinates from viewport pixels -> 128x128 PDE grid
        gx = (wx / np.float32(self.pde.dx) - np.float32(0.5)).astype(np.float32)
        gy = (wy / np.float32(self.pde.dx) - np.float32(0.5)).astype(np.float32)

        # Subtle PDMS wall TIR fluorescence scatter halo (outside wall within ~6 px)
        map_wx = np.clip(wx, 0.0, self.width - 1.001).astype(np.float32)
        map_wy = np.clip(wy, 0.0, self.height - 1.001).astype(np.float32)
        sc_mod = cv2.remap(self._wall_scatter_world, map_wx, map_wy, cv2.INTER_LINEAR)
        wall_glow = (
            np.exp(-0.5 * ((sdf + np.float32(1.5)) / np.float32(2.8)) ** 2)
            * (sdf <= 0.5)
            * sc_mod
        ).astype(np.float32)

        vig = vignette_map((out_h, out_w), strength=0.10, clip=(0.75, 1.0))
        result = (gx, gy, fluid_mask, wall_glow, vig)
        self._fluo_static_cache = (key, result)
        return result

    # ── Channel 0: Phase-Contrast Rendering ──────────────────────────────────

    def _render_bf_view(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int, scale: float
    ) -> np.ndarray:
        """Render photorealistic phase-contrast Y-junction + polarized crawling cells."""
        base_img, fluid_soft, _sdf = self._build_bf_static(x0, y0, fov_world, out_h, out_w, scale)
        img = base_img.copy()

        # Subtle laminar micro-tracer particles with exposure-scaled motion streaks
        exp_fac = max(0.0, float(getattr(self, "_current_exposure", 50.0)) / 50.0)
        q_tot = self._q_top + self._q_bot
        deb_layer = np.zeros((out_h, out_w), dtype=np.float32)
        any_deb = False
        for k in range(len(self._tracer_x)):
            tx = float(self._tracer_x[k])
            ty = float(self._tracer_y[k])
            px_d = (tx - x0) * scale
            py_d = (ty - y0) * scale
            if -18.0 <= px_d <= out_w + 18.0 and -18.0 <= py_d <= out_h + 18.0:
                if q_tot > 1e-6:
                    ux_d, vy_d = self.pde.sample_velocity(tx, ty)
                    sl_x = ux_d * exp_fac * 0.22 * scale
                    sl_y = vy_d * exp_fac * 0.22 * scale
                else:
                    sl_x = 0.0
                    sl_y = 0.0
                sl_len = math.hypot(sl_x, sl_y)
                amp_d = float(self._tracer_amp[k]) * 24.0 / (1.0 + 0.12 * sl_len)
                p0 = (int(round((px_d - 0.5 * sl_x) * 4.0)), int(round((py_d - 0.5 * sl_y) * 4.0)))
                p1 = (int(round((px_d + 0.5 * sl_x) * 4.0)), int(round((py_d + 0.5 * sl_y) * 4.0)))
                rad_d = max(1, int(round(float(self._tracer_r[k]) * scale)))
                cv2.line(deb_layer, p0, p1, amp_d, rad_d, cv2.LINE_AA, shift=2)
                any_deb = True
        if any_deb:
            deb_blur = fast_blur(deb_layer, 0.55 * scale)
            deb_halo = fast_blur(deb_layer, 1.55 * scale)
            img += (0.55 * deb_halo - 0.95 * deb_blur) * fluid_soft

        # Rasterize sculpted polarized amoeboid crawling cells
        mask_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        body_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        rim_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        nuc_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        gran_field = np.zeros((out_h, out_w), dtype=np.float32)

        tile = self._get_cell_tile(scale)
        tile_n = tile.shape[0]
        rim_thick = max(1, int(round(0.95 * scale)))
        margin_px = 28.0 * scale
        any_cells = False

        for i in range(self.n_cells):
            px = (float(self._cell_x[i]) - x0) * scale
            py = (float(self._cell_y[i]) - y0) * scale
            if not (-margin_px <= px <= out_w + margin_px and -margin_px <= py <= out_h + margin_px):
                continue
            any_cells = True

            pts, r_px, th, pol = self._cell_amoeboid_polygon(i, px, py, scale)
            pts_s = np.rint(pts * 4.0).astype(np.int32)

            # Full cell footprint (includes translucent leading lamellipodium)
            cv2.fillPoly(mask_u8, [pts_s], 255, lineType=cv2.LINE_AA, shift=2)
            cv2.polylines(rim_u8, [pts_s], True, 255, rim_thick, lineType=cv2.LINE_AA, shift=2)

            # Thicker phase-dense perinuclear cell body (shifted slightly rear of leading fan)
            ct, st = math.cos(th), math.sin(th)
            bx = px - 0.16 * pol * r_px * ct
            by = py - 0.16 * pol * r_px * st
            cv2.ellipse(
                body_u8,
                (int(round(bx * 4.0)), int(round(by * 4.0))),
                (max(2, int(round(0.74 * r_px * 4.0))), max(2, int(round(0.60 * r_px * 4.0)))),
                float(math.degrees(th)),
                0,
                360,
                255,
                -1,
                cv2.LINE_AA,
                shift=2,
            )

            # Subtle phase-contrast nucleus inside cell body
            nx_c = bx - 0.06 * r_px * ct
            ny_c = by - 0.06 * r_px * st
            cv2.ellipse(
                nuc_u8,
                (int(round(nx_c * 4.0)), int(round(ny_c * 4.0))),
                (max(2, int(round(0.38 * r_px * 4.0))), max(2, int(round(0.30 * r_px * 4.0)))),
                float(math.degrees(th)),
                0,
                360,
                255,
                -1,
                cv2.LINE_AA,
                shift=2,
            )

            # Organelle/cytoplasmic granularity texture anchored to cell center
            bx0 = max(0, int(np.floor(pts[:, 0].min())) - 1)
            by0 = max(0, int(np.floor(pts[:, 1].min())) - 1)
            bx1 = min(out_w, int(np.ceil(pts[:, 0].max())) + 2)
            by1 = min(out_h, int(np.ceil(pts[:, 1].max())) + 2)
            if bx1 > bx0 and by1 > by0:
                ox = int(self._cell_tex_off[i, 0] * tile_n)
                oy = int(self._cell_tex_off[i, 1] * tile_n)
                ix = (np.arange(bx0, bx1) - int(round(px)) + ox) % tile_n
                iy = (np.arange(by0, by1) - int(round(py)) + oy) % tile_n
                gran_field[by0:by1, bx0:bx1] = tile[iy[:, None], ix[None, :]] * float(
                    self._cell_granularity[i]
                )

        if any_cells:
            inv255 = np.float32(1.0 / 255.0)
            mask_f = fast_blur(mask_u8.astype(np.float32) * inv255, 0.35 * scale)
            body_f = fast_blur(body_u8.astype(np.float32) * inv255, 0.90 * scale) * mask_f
            rim_f = fast_blur(rim_u8.astype(np.float32) * inv255, 0.30 * scale)
            nuc_f = fast_blur(nuc_u8.astype(np.float32) * inv255, 0.55 * scale) * mask_f

            # Crisp bright Zernike phase-contrast outer halo immediately outside cell membrane
            halo_outer = np.clip(
                fast_blur(mask_f, 1.35 * scale) - np.float32(0.72) * mask_f, 0.0, None
            )
            # Phase-contrast intensity modulation (matching high-contrast 20x/10x phase optics):
            # - Translucent ruffled lamellipodium slightly darker than medium (-18)
            # - Phase-dense granular cell body noticeably darker (-36) with dark organelle granules
            # - Crisp dark refractive plasma membrane rim (-26)
            # - Bright glowing Zernike phase-contrast halo tightly outlining cell (+68)
            cell_delta = (
                np.float32(68.0) * halo_outer
                - np.float32(18.0) * mask_f
                - np.float32(36.0) * body_f
                - np.float32(26.0) * rim_f
                + np.float32(8.0) * nuc_f
                - np.float32(17.5) * gran_field * (np.float32(0.35) * mask_f + np.float32(0.65) * body_f)
            )
            img += cell_delta * fluid_soft

        # Optical defocus blur
        sigma_z = self._defocus_sigma(float(self.focal_plane) - float(self.tissue_z))
        if sigma_z >= 0.3:
            img = fast_blur(img, sigma_z)

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Channel 1: DAPI Nuclear Epifluorescence ──────────────────────────────

    def _render_nuc_view(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int, scale: float
    ) -> np.ndarray:
        """Render sharp chromatin-textured oval/kidney-lobed DAPI nuclei."""
        nuc_f = np.zeros((out_h, out_w), dtype=np.float32)
        chrom_f = np.zeros((out_h, out_w), dtype=np.float32)
        tile = self._get_cell_tile(scale)
        tile_n = tile.shape[0]
        margin_px = 24.0 * scale

        for i in range(self.n_cells):
            px = (float(self._cell_x[i]) - x0) * scale
            py = (float(self._cell_y[i]) - y0) * scale
            if not (-margin_px <= px <= out_w + margin_px and -margin_px <= py <= out_h + margin_px):
                continue

            r_px = max(3.2, float(self._cell_radius[i]) * scale)
            th = float(self._cell_theta[i])
            pol = float(self._cell_pol[i])
            ct, st = math.cos(th), math.sin(th)
            # Nucleus sits rear-of-center behind the leading lamellipodium
            nx_c = px - 0.18 * pol * r_px * ct
            ny_c = py - 0.18 * pol * r_px * st
            bright = 185.0 * float(self._cell_nuc_bright[i])
            kidney = float(self._cell_nuc_kidney[i])

            # Two softly overlapping lobes create realistic neutrophil/HL-60 indented nucleus
            lobe_off = 0.18 * kidney * r_px
            perp_x, perp_y = -st, ct
            rx_l = max(1.6, 0.34 * r_px)
            ry_l = max(1.4, 0.27 * r_px)
            for sgn in (-1.0, 1.0):
                lx = nx_c + sgn * lobe_off * perp_x - 0.05 * r_px * ct * (1.0 - abs(sgn))
                ly = ny_c + sgn * lobe_off * perp_y
                cv2.ellipse(
                    nuc_f,
                    (int(round(lx * 4.0)), int(round(ly * 4.0))),
                    (max(2, int(round(rx_l * 4.0))), max(2, int(round(ry_l * 4.0)))),
                    float(math.degrees(th + sgn * 0.22)),
                    0,
                    360,
                    bright,
                    -1,
                    cv2.LINE_AA,
                    shift=2,
                )

            # Heterochromatin texture inside nucleus bbox
            rad_b = int(math.ceil(0.65 * r_px)) + 2
            bx0 = max(0, int(round(nx_c)) - rad_b)
            by0 = max(0, int(round(ny_c)) - rad_b)
            bx1 = min(out_w, int(round(nx_c)) + rad_b)
            by1 = min(out_h, int(round(ny_c)) + rad_b)
            if bx1 > bx0 and by1 > by0:
                ox = int(self._cell_tex_off[i, 0] * tile_n) + 17
                oy = int(self._cell_tex_off[i, 1] * tile_n) + 31
                ix = (np.arange(bx0, bx1) - int(round(nx_c)) + ox) % tile_n
                iy = (np.arange(by0, by1) - int(round(ny_c)) + oy) % tile_n
                chrom_f[by0:by1, bx0:bx1] = tile[iy[:, None], ix[None, :]]

        # Soft nuclear envelope dome + chromatin clumping
        nuc_dome = fast_blur(nuc_f, 0.65 * scale)
        img = nuc_dome * np.clip(1.0 + 0.18 * chrom_f, 0.65, 1.38)
        # Widefield PSF + faint out-of-focus bloom
        img = fast_blur(img, 0.55 * scale) + np.float32(0.12) * fast_blur(img, 2.2 * scale)

        sigma_z = self._defocus_sigma(float(self.focal_plane) - float(self.tissue_z))
        if sigma_z >= 0.3:
            img = fast_blur(img, sigma_z)

        # Realistic sCMOS dark floor (~4.0 ADU)
        img += np.float32(4.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Channel 2: Fluorescein Chemoattractant Epifluorescence ───────────────

    def _render_grad_view(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int, scale: float
    ) -> np.ndarray:
        """Render live 2D laminar fluorescein field C(x,y) with cell exclusion shadows."""
        gx, gy, fluid_mask, wall_glow, vig = self._build_fluo_static(
            x0, y0, fov_world, out_h, out_w, scale
        )

        # Extrapolate concentration 1 cell into wall neighbors before cubic remap
        # so fluid edges near PDMS never sample artificial 0 from solid cells!
        c_pad = self.pde.conc.copy()
        fluid_g = self.pde.fluid
        solid_g = ~fluid_g
        if np.any(solid_g):
            # Average of valid fluid 4-neighbors into 1-pixel solid collar
            acc = np.zeros_like(c_pad)
            cnt = np.zeros_like(c_pad)
            acc[1:, :] += c_pad[:-1, :] * fluid_g[:-1, :]
            cnt[1:, :] += fluid_g[:-1, :]
            acc[:-1, :] += c_pad[1:, :] * fluid_g[1:, :]
            cnt[:-1, :] += fluid_g[1:, :]
            acc[:, 1:] += c_pad[:, :-1] * fluid_g[:, :-1]
            cnt[:, 1:] += fluid_g[:, :-1]
            acc[:, :-1] += c_pad[:, 1:] * fluid_g[:, 1:]
            cnt[:, :-1] += fluid_g[:, 1:]
            collar = solid_g & (cnt > 0.5)
            c_pad[collar] = acc[collar] / cnt[collar]

        # Smooth bicubic upsample from 128x128 PDE grid to full 512x512 viewport
        c_view = cv2.remap(
            c_pad, gx, gy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        np.clip(c_view, 0.0, 1.0, out=c_view)

        # Crisp dye intensity strictly confined to exact analytic fluid channel
        # Plus subtle TIR PDMS-wall fluorescence glow proportional to adjacent C
        dye_fluid = c_view * fluid_mask
        wall_scatter = c_view * wall_glow * np.float32(0.14)
        fluo = np.float32(218.0) * (dye_fluid + wall_scatter)

        # Physical dye displacement by crawling cell bodies (cells exclude aqueous fluorescein)
        excl_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        margin_px = 26.0 * scale
        any_excl = False
        for i in range(self.n_cells):
            px = (float(self._cell_x[i]) - x0) * scale
            py = (float(self._cell_y[i]) - y0) * scale
            if not (-margin_px <= px <= out_w + margin_px and -margin_px <= py <= out_h + margin_px):
                continue
            any_excl = True
            pts, _, _, _ = self._cell_amoeboid_polygon(i, px, py, scale)
            pts_s = np.rint(pts * 4.0).astype(np.int32)
            cv2.fillPoly(excl_u8, [pts_s], 255, lineType=cv2.LINE_AA, shift=2)

        if any_excl:
            excl_f = fast_blur(excl_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.75 * scale)
            # Adherent cells occupy ~52% of channel depth -> realistic semi-dark exclusion shadows
            fluo *= np.float32(1.0) - np.float32(0.52) * excl_f

        # Widefield PSF bloom + illumination vignetting
        fluo = (
            np.float32(0.88) * fast_blur(fluo, 0.65 * scale)
            + np.float32(0.12) * fast_blur(fluo, 2.8 * scale)
        ) * vig

        sigma_z = self._defocus_sigma(float(self.focal_plane) - float(self.tissue_z))
        if sigma_z >= 0.3:
            fluo = fast_blur(fluo, sigma_z)

        fluo += np.float32(3.8)
        return np.clip(fluo, 0.0, 255.0).astype(np.uint8)

    # ── Modular MicroscopeRig Optics Hooks ───────────────────────────────────

    def _build_tx_static(
        self, x0: float, y0: float, fov_world: float, out_h: int, out_w: int, scale: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build cached physical (opd, absorb, scatter, fluid_soft) for PDMS Y-junction."""
        key = (round(x0, 3), round(y0, 3), round(fov_world, 3), out_h, out_w)
        if self._tx_static_cache is not None and self._tx_static_cache[0] == key:
            return self._tx_static_cache[1]

        wx, wy = self._viewport_world_coords(x0, y0, fov_world, out_h, out_w)
        sdf = self.geom.sdf_array(wx, wy)
        fluid_soft = np.clip(0.5 + sdf * np.float32(0.85 * scale), 0.0, 1.0).astype(np.float32)
        pdms_mask = np.float32(1.0) - fluid_soft

        map_x = np.clip(wx, 0.0, self.width - 1.001).astype(np.float32)
        map_y = np.clip(wy, 0.0, self.height - 1.001).astype(np.float32)
        tex = cv2.remap(self._pdms_tex_world, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        wall_band = np.exp(-0.5 * (sdf / np.float32(1.6)) ** 2).astype(np.float32)
        opd = np.float32(0.65) * pdms_mask + np.float32(0.03) * tex * pdms_mask + np.float32(0.45) * wall_band
        absorb = np.float32(0.10) * pdms_mask + np.float32(0.42) * wall_band
        scatter = np.float32(0.06) * pdms_mask + np.float32(0.85) * wall_band

        np.clip(opd, 0.0, None, out=opd)
        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        result = (opd.astype(np.float32), absorb.astype(np.float32), scatter.astype(np.float32), fluid_soft)
        self._tx_static_cache = (key, result)
        return result

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport physical OpticalPathField for Brightfield/Phase/DIC/Darkfield."""
        x0, y0, fov_world, out_h, out_w, scale = self._current_fov()
        opd_s, abs_s, scat_s, fluid_soft = self._build_tx_static(
            x0, y0, fov_world, out_h, out_w, scale
        )
        opd = opd_s.copy()
        absorb = abs_s.copy()
        scatter = scat_s.copy()

        mask_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        body_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        rim_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
        gran_field = np.zeros((out_h, out_w), dtype=np.float32)

        tile = self._get_cell_tile(scale)
        tile_n = tile.shape[0]
        rim_thick = max(1, int(round(0.95 * scale)))
        margin_px = 28.0 * scale
        any_cells = False

        for i in range(self.n_cells):
            px = (float(self._cell_x[i]) - x0) * scale
            py = (float(self._cell_y[i]) - y0) * scale
            if not (-margin_px <= px <= out_w + margin_px and -margin_px <= py <= out_h + margin_px):
                continue
            any_cells = True
            pts, r_px, th, pol = self._cell_amoeboid_polygon(i, px, py, scale)
            pts_s = np.rint(pts * 4.0).astype(np.int32)
            cv2.fillPoly(mask_u8, [pts_s], 255, lineType=cv2.LINE_AA, shift=2)
            cv2.polylines(rim_u8, [pts_s], True, 255, rim_thick, lineType=cv2.LINE_AA, shift=2)
            ct, st = math.cos(th), math.sin(th)
            bx = px - 0.16 * pol * r_px * ct
            by = py - 0.16 * pol * r_px * st
            cv2.ellipse(
                body_u8,
                (int(round(bx * 4.0)), int(round(by * 4.0))),
                (max(2, int(round(0.74 * r_px * 4.0))), max(2, int(round(0.60 * r_px * 4.0)))),
                float(math.degrees(th)),
                0,
                360,
                255,
                -1,
                cv2.LINE_AA,
                shift=2,
            )
            bx0 = max(0, int(np.floor(pts[:, 0].min())) - 1)
            by0 = max(0, int(np.floor(pts[:, 1].min())) - 1)
            bx1 = min(out_w, int(np.ceil(pts[:, 0].max())) + 2)
            by1 = min(out_h, int(np.ceil(pts[:, 1].max())) + 2)
            if bx1 > bx0 and by1 > by0:
                ox = int(self._cell_tex_off[i, 0] * tile_n)
                oy = int(self._cell_tex_off[i, 1] * tile_n)
                ix = (np.arange(bx0, bx1) - int(round(px)) + ox) % tile_n
                iy = (np.arange(by0, by1) - int(round(py)) + oy) % tile_n
                gran_field[by0:by1, bx0:bx1] = tile[iy[:, None], ix[None, :]]

        if any_cells:
            inv255 = np.float32(1.0 / 255.0)
            mask_f = fast_blur(mask_u8.astype(np.float32) * inv255, 0.35 * scale)
            body_f = fast_blur(body_u8.astype(np.float32) * inv255, 0.85 * scale) * mask_f
            rim_f = fast_blur(rim_u8.astype(np.float32) * inv255, 0.30 * scale)
            gran = gran_field * body_f
            opd += (np.float32(0.28) * mask_f + np.float32(0.55) * body_f + np.float32(0.18) * rim_f + np.float32(0.12) * gran) * fluid_soft
            absorb += (np.float32(0.08) * body_f + np.float32(0.18) * rim_f + np.float32(0.10) * np.clip(gran, 0.0, None)) * fluid_soft
            scatter += (np.float32(0.38) * rim_f + np.float32(0.32) * np.abs(gran)) * fluid_soft

        np.clip(opd, 0.0, None, out=opd)
        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=scale)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (
            round(float(self.time), 6),
            round(float(self._q_top), 4),
            round(float(self._q_bot), 4),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark floor or double defocus."""
        if mode_id in (1, 2):
            x0, y0, fov_world, out_h, out_w, scale = self._current_fov()
            saved_fp = self.focal_plane
            try:
                self.focal_plane = self.tissue_z
                if mode_id == 1:
                    raw = self._render_nuc_view(x0, y0, fov_world, out_h, out_w, scale).astype(np.float32)
                    floor = np.float32(4.0)
                else:
                    raw = self._render_grad_view(x0, y0, fov_world, out_h, out_w, scale).astype(np.float32)
                    floor = np.float32(3.8)
            finally:
                self.focal_plane = saved_fp
            return np.maximum(raw - floor, np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render directly at viewport resolution for the active FOV & objective."""
        x0, y0, fov_world, out_h, out_w, scale = self._current_fov()
        self._rendered_viewport_ready = True
        self._defocus_applied_in_render = True
        if mode == 1:
            return self._render_nuc_view(x0, y0, fov_world, out_h, out_w, scale)
        if mode == 2:
            return self._render_grad_view(x0, y0, fov_world, out_h, out_w, scale)
        return self._render_bf_view(x0, y0, fov_world, out_h, out_w, scale)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        if self._rendered_viewport_ready:
            self._rendered_viewport_ready = False
            return full
        return super()._crop_fov(full)

    def snap_frame(self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs):
        self._current_exposure = float(exposure)
        return super().snap_frame(mask=mask, exposure=exposure, intensity=intensity, **kwargs)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        f = viewport.astype(np.float32) * scale
        if self.mode == 0:
            read_std, photon_gain = 1.5, 8.5
        elif self.mode == 1:
            read_std, photon_gain = 1.8, 3.6
        else:
            read_std, photon_gain = 1.8, 4.0

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        std = np.sqrt(read_std * read_std + np.maximum(f, 0.0) / photon_gain)
        f += noise * std
        return np.clip(f, 0.0, 255.0).astype(viewport.dtype)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        if self._defocus_applied_in_render:
            self._defocus_applied_in_render = False
            return img
        sigma = self._defocus_sigma(float(self.focal_plane) - float(self.tissue_z))
        if sigma < 0.3:
            return img
        return np.clip(fast_blur(img.astype(np.float32), sigma), 0.0, 255.0).astype(img.dtype)

    # ── Ground Truth & Photobleaching ────────────────────────────────────────

    def get_ground_truth(self) -> dict:
        """Return quantitative fluidics & chemotaxis telemetry."""
        q_tot = self._q_top + self._q_bot
        f_bot = self._q_bot / q_tot if q_tot > 1e-6 else 0.5

        # Measure live vertical concentration profile at mid-chamber x = 320
        ys = np.linspace(self.geom.y_top + 4.0, self.geom.y_bot - 4.0, 64)
        cs = np.array([self.pde.sample_concentration(320.0, float(y)) for y in ys], dtype=np.float64)
        idx_mid = int(np.argmin(np.abs(cs - 0.5)))
        interface_y = float(ys[idx_mid])
        dy_sample = float(ys[1] - ys[0])
        grad_abs = np.abs(np.gradient(cs, dy_sample))

        positions = []
        alignments = []
        for i in range(self.n_cells):
            xi, yi = float(self._cell_x[i]), float(self._cell_y[i])
            c0, gx, gy = self.pde.sample_conc_and_gradient(xi, yi, span=float(self._cell_radius[i]))
            gmag = math.hypot(gx, gy)
            if gmag > 1e-4:
                align = (math.cos(self._cell_theta[i]) * gx + math.sin(self._cell_theta[i]) * gy) / gmag
                alignments.append(float(align))
            positions.append({
                "x": round(xi, 2),
                "y": round(yi, 2),
                "radius": round(float(self._cell_radius[i]), 2),
                "polarity_rad": round(float(self._cell_theta[i]), 3),
                "polarization": round(float(self._cell_pol[i]), 3),
                "local_conc": round(float(c0), 3),
                "grad_y": round(float(gy), 5),
                "alive": bool(self._cell_alive[i]),
            })

        return {
            "n_cells": self.n_cells,
            "channel_width": self.channel_width,
            "pump_top": self._lbl_top,
            "pump_bottom": self._lbl_bot,
            "q_top": round(float(self._q_top), 3),
            "q_bot": round(float(self._q_bot), 3),
            "expected_bottom_fraction": round(float(f_bot), 3),
            "interface_y_mid": round(interface_y, 2),
            "max_vertical_gradient": round(float(grad_abs.max()), 5),
            "mean_vertical_gradient": round(float(grad_abs.mean()), 5),
            "mean_cell_y": round(float(self._cell_y.mean()), 2),
            "mean_chemotactic_alignment": round(float(np.mean(alignments)) if alignments else 0.0, 3),
            "time": round(float(self.time), 2),
            "cell_positions": positions,
        }

    def enable_photobleaching(self, rate: float = 0.001) -> None:
        self._pipeline[1].photobleach_rate = rate
        self._pipeline[2].photobleach_rate = rate

    def reset_photobleaching(self) -> None:
        self._pipeline[1].reset_bleach()
        self._pipeline[2].reset_bleach()
