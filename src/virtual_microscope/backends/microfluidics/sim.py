"""
MicrofluidicsSim — two-pump PDMS Y-junction chip for chemotaxis.

PumpTop delivers buffer (C = 0), PumpBottom fluorescein-tagged chemoattractant (C = 1).
The parts:

``fluidics_pde``  geometry, laminar flow and the advection-diffusion of the dye
``bubble``        air that stayed behind in the channel
``chip``          the individual PDMS chip: rough leaning walls, deposits, dust
``flaws``         casting and handling flaws, dealt out over the slab
``particles``     debris, red cells, remains of dead cells, strands on the walls
``cells``         neutrophils: they arrive, stick, crawl and leave (``membrane``: contours)
``painter``       turns this state into maps of thickness, optical path, nuclei, dye
``render``        image formation of all channels from these common maps

Channels:
  - mode 0 (phase-contrast): chip, drifting debris, red cells and crawling cells
  - mode 1 (DAPI):           segmented nuclei; lint and dust glow faintly
  - mode 2 (fluorescein):    dye concentration times channel depth, displaced by cells;
                             cells that were in the stream keep glowing endosomes
"""

from __future__ import annotations

import math

import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from virtual_microscope.backends.microfluidics import render
from virtual_microscope.backends.microfluidics.bubble import GONE_UM
from virtual_microscope.backends.microfluidics.cells import AmoeboidCells
from virtual_microscope.backends.microfluidics.chip import PDMSChip
from virtual_microscope.backends.microfluidics.devices import PUMP_FLOW_RATES
from virtual_microscope.backends.microfluidics.fluidics_pde import (
    YJunctionGeometry,
    YJunctionFluidicsPDE,
)
from virtual_microscope.backends.microfluidics.painter import CellPainter
from virtual_microscope.backends.microfluidics.particles import SuspendedParticles

DARK_LEVEL = 3.8      # camera offset in the fluorescence channels
SETTLE_S = 14.0       # crawling before the first frame, so that no cell starts as a disc
SLAB_MARGIN = 48.0    # the stage reaches this far over the PDMS above and below the channel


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

        # Render caches: the chip per field of view and focus, cells and dye per state
        self._chip_cache: dict = {}
        self._air_cache = None
        self._cell_cache = None
        self._dye_cache = None
        self._state_id = 0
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
            bubble_seed=self._seed + 555,
        )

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

        self.chip = PDMSChip(self.geom, self._seed + 777)
        self._painter = CellPainter(self._seed + 404)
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

        self.geom.fill()
        self.pde.follow_bubbles()
        self.chip.follow_bubbles()
        self._air_drawn = self._air_key()

        # Converge laminar fluorescein profile to crisp initial steady state
        self.pde.time = 0.0
        self.pde.set_pump_rates(self._q_top, self._q_bot, settle=True)
        if self.has_gradient:
            self.pde.initialize_steady_state(n_steps=34, dt=0.65)
        else:
            self.pde.conc.fill(0.0)
            self.pde.creeping.fill(0.0)
            self.pde.bound.fill(0.0)

        wall = (self.chip.free, self.chip.map_origin, 1.0 / self.chip.map_step)
        self.cells = AmoeboidCells(self.n_cells, self._rng, self.geom, *wall)
        self.particles = SuspendedParticles(self.geom, self._rng, *wall)
        # The cells have been crawling before the first image, not yet sensing
        self._step_cells(SETTLE_S, chemo_gain=0.0)
        self._state_id += 1

    def reset_sample(self, seed: int | None = None) -> None:
        """Reset dye, trapped air, cells and debris. The chip stays the same."""
        use_seed = self._seed if seed is None else int(seed)
        self._reset_simulation_state(use_seed)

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
        """Advance flow and dye, crawling cells, and drifting debris by ``dt`` seconds."""
        dt = float(dt)
        self._read_pump_states()
        if dt <= 0.0:
            return

        self.time += dt
        self._accumulate_z_drift(dt)

        # 1. Trapped air, then the advection-diffusion of the dye around it
        self._step_air(dt)
        if self.has_gradient:
            self.pde.step(dt=dt, diffusion_scale=self._temp_diffusion_factor())

        # 2. Crawling cells sense the live concentration field
        self._step_cells(dt, chemo_gain=self.chemotaxis_strength if self.has_gradient else 0.0)

        # 3. Debris and red cells drift with the live flow, cells push them aside
        self.particles.step(
            dt, self._rng, self.pde.u, self.pde.v, self.pde.fluid, self.pde.dx,
            self.pde.flow_top, self.pde.flow_bot, self._temp_diffusion_factor(), self.cells,
        )
        self._state_id += 1

    def _step_air(self, dt: float) -> None:
        """Bubbles creep and shrink; walls, flow and dye follow in steps of 0.1 µm."""
        if not self.geom.bubbles:
            return
        speed = self.pde.velocity_scale * (self.pde.flow_top + self.pde.flow_bot)
        for b in self.geom.bubbles:
            b.step(dt, speed, self._rng)
        self.geom.bubbles = [b for b in self.geom.bubbles if b.r > GONE_UM]
        key = self._air_key()
        if key != self._air_drawn:
            self._air_drawn = key
            self.pde.follow_bubbles()
            self.chip.follow_bubbles()

    def _air_key(self) -> tuple:
        """Outline of the trapped air, coarse enough to change only now and then."""
        return tuple((*np.round(b.shape[:2], 1), round(b.r, 1), round(b.lean, 2)) for b in self.geom.bubbles)

    def _step_cells(self, dt: float, chemo_gain: float) -> None:
        self.cells.step(
            dt, self._rng, motility=self._temp_motility_factor(), chemo_gain=chemo_gain,
            conc=self.pde.conc, u=self.pde.u, v=self.pde.v, fluid=self.pde.fluid,
            grid_dx=self.pde.dx, flow=(self.pde.flow_top, self.pde.flow_bot),
        )

    # Per-cell state, read by analysis code
    @property
    def _cell_x(self) -> np.ndarray:
        return self.cells.centre[:, 0]

    @property
    def _cell_y(self) -> np.ndarray:
        return self.cells.centre[:, 1]

    @property
    def _cell_radius(self) -> np.ndarray:
        """Radius of the stiff cell body, which neighbours cannot press into."""
        return self.cells.body_radius

    @property
    def _cell_theta(self) -> np.ndarray:
        return self.cells.theta

    @property
    def _cell_pol(self) -> np.ndarray:
        """0..1: how clearly the cell has a front and a rear."""
        return np.minimum(np.hypot(*self.cells.polarity.T) * 1.35, 1.0)

    @property
    def _cell_alive(self) -> np.ndarray:
        return self.cells.alive

    @property
    def _cell_attached(self) -> np.ndarray:
        """True for cells on the glass; the others float, roll or are not in the chip."""
        return self.cells.attached

    # ── Viewport & Optical Helpers ───────────────────────────────────────────

    @property
    def stage_limits(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Stage travel. The slab is larger than the simulated field, so the stage can go
        further over the PDMS above and below the channel, at 10x too."""
        (x0, x1), (y0, y1) = self._fov_pan_limits()
        return (x0, x1), (y0 - SLAB_MARGIN, y1 + SLAB_MARGIN)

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

    def _focus_blur(self, img: np.ndarray, dz: float) -> np.ndarray:
        sigma = self._defocus_sigma(dz)
        return fast_blur(img, sigma) if sigma >= 0.3 else img

    # ── Cached views of the common state ─────────────────────────────────────

    def _chip_view(self, dz: float) -> dict:
        """Optical maps of the chip; rebuilt only when stage, objective or focus move."""
        x0, y0, fov, h, w, _ = self._current_fov()
        key = (round(x0, 3), round(y0, 3), fov, h, w, round(dz, 2), int(self.current_objectiv))
        view = self._chip_cache.get(key)
        if view is None:
            view = self.chip.view(x0, y0, fov, h, w, dz, self.current_objectiv)
            while len(self._chip_cache) >= 3:
                self._chip_cache.pop(next(iter(self._chip_cache)), None)
            self._chip_cache[key] = view
        # Air in the channel moves a little now and then and is added on top
        shapes = [np.round(b.shape, 2) for b in self.geom.bubbles]
        if not shapes:
            return view
        key = (key, tuple(s.tobytes() for s in shapes))
        if self._air_cache is None or self._air_cache[0] != key:
            self._air_cache = (key, self.chip.with_air(view, shapes, x0, y0, fov, dz, self.current_objectiv))
        return self._air_cache[1]

    def _cell_maps(self) -> dict:
        x0, y0, _, h, w, scale = self._current_fov()
        t_open = render.STREAK_S * self._current_exposure / 50.0
        key = (self._state_id, round(x0, 3), round(y0, 3), scale, h, w, t_open)
        cached = self._cell_cache
        if cached is None or cached[0] != key:
            maps = self._painter.paint(self.cells, self.particles, self.time, t_open, x0, y0, scale, h, w)
            cached = self._cell_cache = (key, maps)
        return cached[1]

    def _dye_maps(self) -> tuple[np.ndarray, np.ndarray]:
        cached = self._dye_cache
        if cached is None or cached[0] != self._state_id:
            on = self.cells.attached
            bodies = np.column_stack([self.cells.centre[on], self.cells.state.equiv_r[on]])
            cached = self._dye_cache = (self._state_id, self.pde.camera_maps(bodies))
        return cached[1]

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (
            self._state_id,
            round(float(self._q_top), 4),
            round(float(self._q_bot), 4),
        )

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport physical OpticalPathField for Brightfield/Phase/DIC/Darkfield."""
        x0, y0, fov, h, w, scale = self._current_fov()
        opd, absorb, scatter = render.transmitted_fields(self, x0, y0, fov, (h, w), scale)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=scale)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Photon field without camera offset and defocus, which the modular rig adds."""
        if mode_id not in (1, 2):
            return super()._render_raw_fluo_channel(mode_id)
        x0, y0, fov, h, w, scale = self._current_fov()
        draw = render.render_dapi if mode_id == 1 else render.render_dye
        return draw(self, x0, y0, fov, (h, w), scale, focus_blur=False)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render directly at viewport resolution for the active FOV & objective."""
        x0, y0, fov, h, w, scale = self._current_fov()
        self._rendered_viewport_ready = True
        self._defocus_applied_in_render = True
        if mode in (1, 2):
            draw = render.render_dapi if mode == 1 else render.render_dye
            img = draw(self, x0, y0, fov, (h, w), scale) + DARK_LEVEL
        else:
            img = render.render_phase(self, x0, y0, fov, (h, w), scale)
        return np.clip(img + 0.5, 0.0, 255.0).astype(np.uint8)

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

        on_glass = self._cell_attached
        positions = []
        alignments = []
        for i in range(self.n_cells):
            xi, yi = float(self._cell_x[i]), float(self._cell_y[i])
            c0, gx, gy = self.pde.sample_conc_and_gradient(xi, yi, span=float(self._cell_radius[i]))
            gmag = math.hypot(gx, gy)
            if gmag > 1e-4 and on_glass[i]:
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
                # Cells come and go with the medium: those not on the glass float above it
                # or roll; those not in the chip are waiting upstream and are not visible
                "attached": bool(on_glass[i]),
                "in_chip": bool(self.cells.present[i]),
                "height_um": round(float(self.cells.state.height[i]), 2),
                "internalised_dye": round(float(self.cells.state.dye[i]), 3),
            })
        p = self.particles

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
            "mean_cell_y": round(float(self._cell_y[on_glass].mean()) if on_glass.any() else 0.0, 2),
            "n_attached": int(on_glass.sum()),
            "mean_chemotactic_alignment": round(float(np.mean(alignments)) if alignments else 0.0, 3),
            "time": round(float(self.time), 2),
            "cell_positions": positions,
            # Other bodies a segmentation will meet: red cells have no nucleus, the remains
            # of dead cells show condensed fragments in DAPI
            "red_cells": [
                {"x": round(float(p.red_x[k]), 2), "y": round(float(p.red_y[k]), 2),
                 "height_um": round(float(p.red_z[k]), 2)} for k in p.red_present()
            ],
            "dead_cells": [{"x": round(r["x"], 2), "y": round(r["y"], 2)} for r in p.remains],
        }

    def enable_photobleaching(self, rate: float = 0.001) -> None:
        self._pipeline[1].photobleach_rate = rate
        self._pipeline[2].photobleach_rate = rate

    def reset_photobleaching(self) -> None:
        self._pipeline[1].reset_bleach()
        self._pipeline[2].reset_bleach()
