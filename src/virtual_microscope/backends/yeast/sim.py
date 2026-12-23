"""
YeastSim — budding yeast (*S. cerevisiae*) growing on glass in a perfused chamber.

What a student sees within the first minute: pimples appear on cells, swell into buds,
the nucleus slides to the neck and is stretched through it, the daughter separates and
elbows its neighbours aside; crowded cells buckle out of the plane; loosely held cells
are picked up by the medium stream and drift off, blurring as they rise.

  - ``colony``  growth, budding, contact mechanics, organelles, detachment
  - ``raster``  light paths through the cells for every pixel
  - ``optics``  wave-optical phase contrast (halo, focus rings, glare between cells)
  - ``render``  the three channels, glass, dirt, dust, illumination

Usage via SimulationBridge:
    sim = YeastSim(world_size=512, n_cells=200, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import numpy as np

from virtual_microscope.backends.yeast import colony as _col
from virtual_microscope.backends.yeast.colony import Colony
from virtual_microscope.backends.yeast.render import FOCUS, YeastRenderer
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


class YeastSim(SimBase):
    """Budding yeast simulation.

    Channels:
      - mode 0: Phase contrast
      - mode 1: Calcofluor-White (chitin: cell wall, bud scars, neck ring, septum)
      - mode 2: GFP reporter (cytosol, enriched in the nucleus, kept out of the vacuole)
    """

    continuous = True
    _default_temperature = 20.0
    wellplate_expand_world: int = 1024

    # Cell cycle phases
    PHASE_G1 = _col.G1         # no bud, growing
    PHASE_S_BUD = _col.S_BUD   # bud emerges
    PHASE_G2_BUD = _col.G2_BUD # bud grows, nucleus moves to the neck
    PHASE_M_BUD = _col.M_BUD   # nucleus divides through the neck, septum closes

    PHASE_BACKGROUND = 116.0   # grey level of empty medium at the default exposure

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 200,
        seed: int = 42,
        fixed_dt: float = 1.0,
        internal_scale: int = 4,
        division_time: float = 15.0,
        chemostat_mode: bool = True,
        continuous: bool = True,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=fixed_dt,
            auto_step=True,
            snaps_per_step=2,
            mode_map={
                ("Electra1(402/454)", "UV"): 1,
                ("TagGFP2(483/506)", "BLUE"): 2,
            },
        )
        self.continuous = bool(continuous)
        self._noise_rng = np.random.default_rng(seed + 7777)

        n_cells = int(n_cells)
        self.max_cells = max(800, int(round(n_cells * 3.5)))
        self.chemostat_mode = bool(chemostat_mode)
        self._chemostat_target = min(
            int(round(self.max_cells * 0.65)),
            max(int(round(n_cells * 1.65)), int(round(330 * (world_size / 512.0) ** 2))),
        )
        self.gfp_expression = True
        self._well_boundary = None
        self._total_washed_out = 0
        self._stamp = 0                     # changes whenever the sample changes

        # Per-channel pipelines keep photobleaching, adaptive optics and vignette separate.
        # Shot and read noise are added after exposure scaling in ``_apply_exposure``.
        self._pipeline = {
            0: OpticalPipeline(vignette=0.03, rng_seed=seed + 101),
            1: OpticalPipeline(vignette=0.09, rng_seed=seed + 102),
            2: OpticalPipeline(vignette=0.09, rng_seed=seed + 103),
        }
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 158.0
        self._sample_fluorophores = [
            SampleFluorophore("calcofluor", 1, "Calcofluor-White", relative_brightness=9.0),
            SampleFluorophore("gfp", 2, "eGFP", relative_brightness=1.10),
        ]

        # Drug state
        self._drug_active = False
        self._drug_arrest_phase = None
        self._drug_name = None
        self._drug_death_threshold = 0.0

        self.colony = Colony(n_cells, world_size, seed, division_time, self.max_cells)
        self._renderer = YeastRenderer(seed=seed, size=world_size)

        # Fine particles that drift through the chamber above the cells
        rng = np.random.default_rng(seed + 555)
        k = int(round(46 * (world_size / 512.0) ** 2))
        self._specks = np.column_stack([
            rng.uniform(0, world_size + 120, k), rng.uniform(0, world_size + 120, k),
            rng.uniform(5.0, 34.0, k), rng.uniform(0.10, 0.45, k), rng.uniform(0, 6.283, k)])

    # ── the culture, in the terms used by exercises and other modules ──

    @property
    def n_cells(self) -> int:
        """Rows in the cell arrays (includes cells that are drifting away)."""
        return self.colony.n

    @property
    def division_time(self) -> float:
        return self.colony.T

    @division_time.setter
    def division_time(self, value: float) -> None:
        self.colony.T = float(value)

    @property
    def x(self) -> np.ndarray:
        return self.colony.S.pos[:, 0, 0]

    @property
    def y(self) -> np.ndarray:
        return self.colony.S.pos[:, 0, 1]

    @property
    def radius(self) -> np.ndarray:
        return self.colony.S.r[:, 0]

    @property
    def phase(self) -> np.ndarray:
        return self.colony.S.phase

    @property
    def phase_timer(self) -> np.ndarray:
        return self.colony.S.timer

    @property
    def gfp_intensity(self) -> np.ndarray:
        return self.colony.S.gfp

    @property
    def _dead_cells(self) -> np.ndarray:
        return self.colony.S.dead

    @property
    def _arrest_time(self) -> np.ndarray:
        return self.colony.S.arrest

    @property
    def alive(self) -> np.ndarray:
        """Cells in the monolayer (dead ones included); False once a cell has lifted off."""
        S, n = self.colony.S, self.colony.n
        out = np.zeros(len(S.phase), dtype=bool)
        out[:n] = (S.fly[:n] == 0) | (S.pos[:n, 0, 2] - S.r[:n, 0] < 3.0)
        return out

    @property
    def bud_size(self) -> np.ndarray:
        """Bud radius relative to the mother (0 = unbudded)."""
        r = self.colony.S.r
        return r[:, 1] / np.maximum(r[:, 0], 1e-6)

    @property
    def bud_angle(self) -> np.ndarray:
        """Direction of the bud (or of the next bud site) in the image plane, in radians."""
        S = self.colony.S
        return np.mod(S.th[:, 0] + S.bang, 2.0 * np.pi)

    @property
    def _bud_scars(self) -> list[np.ndarray]:
        """Scar directions per cell; the ring at the neck of a growing bud is not a scar yet."""
        S = self.colony.S
        return [S.scar[i, : max(0, S.nscar[i] - (S.phase[i] > 0)), :3] for i in range(self.colony.n)]

    @property
    def _total_divisions(self) -> int:
        return self.colony.births

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well: cells live inside its wall, without a stream."""
        self._well_boundary = boundary
        n = self.colony.n
        if boundary is None or n <= 0:
            return
        sdf, _, _ = boundary.sdf_and_normal(self.x[:n], self.y[:n])
        outside = np.asarray(sdf) > -8.0
        if np.count_nonzero(outside) > 0.75 * n:       # tiny well: settle everyone inside
            rx, ry = boundary.sample_inside(self.rng, int(outside.sum()), margin=8.0,
                                            width=self.width, height=self.height)
            S = self.colony.S
            shift = np.column_stack([rx, ry]) - S.pos[:n, 0, :2][outside]
            S.pos[:n, 0, :2][outside] += shift
            S.pos[:n, 1, :2][outside] += shift
        else:
            self.colony.drop(outside)
        self._stamp += 1

    # ── Drug response API ──

    def apply_drug(
        self,
        drug_name: str = "nocodazole",
        arrest_phase: int | None = None,
        death_threshold: float = 0.0,
    ):
        """Apply a drug that arrests cells at a specific phase.

        Growth goes on during the arrest, so each drug leaves its textbook signature:
        nocodazole and hydroxyurea give large-budded cells with one nucleus stuck at the
        neck, alpha factor gives unbudded cells that stretch out a mating projection.

        Parameters
        ----------
        drug_name : str
            Drug name: 'nocodazole' (M arrest), 'hydroxyurea' (S arrest),
            'alpha_factor' (G1 arrest), or custom name with arrest_phase.
        arrest_phase : int, optional
            Phase to arrest at (overrides drug_name default).
        death_threshold : float
            Time steps arrested before cell dies (0 = no death).
        """
        phase_map = {
            "nocodazole": self.PHASE_M_BUD,
            "hydroxyurea": self.PHASE_S_BUD,
            "alpha_factor": self.PHASE_G1,
        }
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_arrest_phase = (
            arrest_phase if arrest_phase is not None else phase_map.get(drug_name, self.PHASE_M_BUD)
        )
        self._drug_death_threshold = float(death_threshold)
        self.colony.S.arrest[:] = 0.0

    def remove_drug(self):
        """Wash the drug out: arrested cells resume, nearly in step with each other."""
        S, n = self.colony.S, self.colony.n
        held = (S.arrest[:n] > 0.0) & (S.phase[:n] == self._drug_arrest_phase) & ~S.dead[:n]
        if self._drug_arrest_phase is not None and self._drug_arrest_phase != self.PHASE_M_BUD:
            # in M the timer also places the dividing nucleus, so there it just runs on
            wait = self.division_time * np.abs(self.rng.normal(0.05, 0.015, n))
            S.timer[:n] = np.where(held, np.minimum(S.timer[:n], wait), S.timer[:n])
        self._drug_active = False
        self._drug_name = None
        self._drug_arrest_phase = None
        S.arrest[:] = 0.0

    # ── Temperature response ──

    def _temp_growth_factor(self) -> float:
        """Cell-cycle rate multiplier. S. cerevisiae optimal at 30°C.

        - < 8°C (incl. 4°C): 0.0 (cold arrest)
        - 8..30°C: Q10 = 2.0 rising to 1.0 at 30°C (0.5 at 20°C)
        - 30..37°C: mild heat stress (0.58 at 37°C)
        - 37..42°C: steep decline to 0.0 at 42°C (lethal heat shock >= 42°C)
        """
        temp = self._get_temperature()
        if temp < 8.0 or temp >= 42.0:
            return 0.0
        if temp <= 30.0:
            return float(2.0 ** ((temp - 30.0) / 10.0))
        if temp <= 37.0:
            return float(1.0 - 0.06 * (temp - 30.0))
        return float(max(0.0, 0.58 * (42.0 - temp) / 5.0))

    # ── time ──

    def step(self, dt: float | None = None):
        """Advance the sample by ``dt`` time units (default ``fixed_dt``, or 1)."""
        if dt is None:
            dt = self.fixed_dt if self.fixed_dt > 0 else 1.0
        self._advance(float(dt))

    def _advance(self, dt: float, h_max: float = _col.H_MAX) -> None:
        temp = self._get_temperature()
        streaming = self.chemostat_mode and self._well_boundary is None
        lost = self.colony.advance(
            dt,
            self._temp_growth_factor(),
            hot=1.0 + 0.5 * (temp - 42.0) if temp >= 42.0 else 0.0,
            drug=self._drug_arrest_phase if self._drug_active else -1,
            death_after=self._drug_death_threshold,
            target=float(self._chemostat_target) if streaming else 0.0,
            flow=1.0 if streaming else 0.0,
            h_max=h_max,
        )
        self._total_washed_out += lost
        self._confine()
        self._time += dt
        self._accumulate_z_drift(dt)
        self._stamp += 1

    def _confine(self) -> None:
        """Keep cells inside the well wall, or inside a closed field without a stream."""
        S, n = self.colony.S, self.colony.n
        if n == 0 or (self.chemostat_mode and self._well_boundary is None):
            return
        x0, y0 = S.pos[:n, 0, 0].copy(), S.pos[:n, 0, 1].copy()
        x, y = np.clip(x0, 6.0, self.width - 6.0), np.clip(y0, 6.0, self.height - 6.0)
        if self._well_boundary is not None:
            x, y, _, _, _ = self._well_boundary.confine_points(x, y, margin=8.0)
        for lobe in range(2):
            S.pos[:n, lobe, 0] += x - x0
            S.pos[:n, lobe, 1] += y - y0

    def fast_forward(self, lag: float) -> None:
        """Catch up after a long pause at bounded cost (coarser steps, at most 40 units)."""
        lag = float(lag)
        if lag <= 0.0:
            return
        t_end = self._time + lag
        self._advance(min(lag, 40.0), h_max=0.4)
        self._time = t_end

    def step_autonomous(self, dt: float | None = None):
        """Background dynamics — same as step."""
        self.step(dt)

    def drifting_specks(self) -> np.ndarray:
        """(x, y, height, strength) of fine particles in the medium at this moment.

        They ride the same shear flow as detached cells (faster further from the glass) and
        re-enter far outside the field, so none ever appears or vanishes in view.
        """
        s, t = self._specks, self.colony.clock
        streaming = self.chemostat_mode and self._well_boundary is None
        size = self.width + 120.0
        v = 0.55 * s[:, 2] if streaming else 0.0
        x = np.mod(s[:, 0] + v * t, size) - 60.0 + 1.2 * np.sin(0.31 * t + s[:, 4])
        y = np.mod(s[:, 1] + 0.10 * v * t, size) - 60.0 + 1.2 * np.sin(0.27 * t + 2.0 * s[:, 4])
        z = s[:, 2] + 1.5 * np.sin(0.17 * t + 3.0 * s[:, 4])
        return np.column_stack([x, y, z, s[:, 3]])

    # ── Viewport geometry & rendering ──

    @property
    def _focus_height(self) -> float:
        """Height above the glass that is in focus."""
        return FOCUS + float(self.focal_plane) - float(self.tissue_z)

    def _render_viewport(self, mode: int, zf: float = FOCUS, side: int | None = None,
                         window: tuple[float, float, float] | None = None) -> np.ndarray:
        """Clean float32 picture of the current field of view, focused at height ``zf``."""
        vb = self._viewport_bounds(clamp=True)
        x0, y0, fov = window or (vb.x0, vb.y0, vb.fov_world)
        h, w = (side, side) if side else (self.viewport_height, self.viewport_width)
        n = max(h, w)
        args = (self, x0, y0, fov * n / w, n, n, zf)
        if mode == 1:
            img = self._renderer.render_calcofluor(*args)
        elif mode == 2:
            img = self._renderer.render_gfp(*args)
        else:
            img = self.PHASE_BACKGROUND * self._renderer.render_phase_contrast(*args)
        return img[:h, :w]

    def _render_transmitted_fields(self):
        """Viewport-space physical fields for the rig's shared condenser optics."""
        vb = self._viewport_bounds(clamp=True)
        opd, absorb, scatter = self._renderer.optical_fields(
            self, vb.x0, vb.y0, vb.fov_world, self.viewport_height, self.viewport_width)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=vb.scale)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """In-focus photon field; the rig adds its own defocus, noise and exposure."""
        return self._render_viewport(mode_id).astype(np.float32, copy=False)

    def _apply_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """Linear (exposure / 50.0) * intensity scaling + realistic sCMOS noise.

        - ``intensity == 0`` or ``exposure <= 0`` produces a clean dark frame.
        - Otherwise scales signal linearly by ``(exposure / 50.0) * intensity``
          and adds signal-dependent shot noise + sCMOS read noise.
        """
        gain = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if gain <= 0.0:
            return np.zeros(viewport.shape[:2], dtype=np.uint8)

        f = viewport.astype(np.float32) * gain

        # Fast realistic sCMOS noise (read noise + photon shot noise)
        if self.mode == 0:
            read_std = 0.85
            photon_k = 0.14
            offset = 0.0
        else:
            read_std = 1.55
            photon_k = 0.25
            # Authentic dark-level pedestal on fluorescence detector (never flat 0)
            offset = 3.0 * min(1.0, gain)

        f += offset
        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        if self.mode > 0:
            # Gentle highlight shoulder above 232 prevents flat 255 septum blowouts
            over = np.maximum(f - np.float32(232.0), np.float32(0.0))
            f = np.minimum(f, np.float32(232.0)) + np.float32(19.0) * (
                np.float32(1.0) - np.exp(-over / np.float32(28.0))
            )
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def snap_frame(
        self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs
    ) -> np.ndarray:
        """Viewport-space snap preserving all SimBase device hooks."""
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

        extra = self._extra_channels.get(self.mode, {}).get("image")
        if self.mode not in (1, 2) and extra is not None:
            viewport = self._apply_defocus(self._crop_fov(extra))
        else:
            # focus is part of the picture formation, so there is no blur step here
            viewport = self._render_viewport(self.mode, self._focus_height)
            viewport = np.clip(viewport, 0.0, 255.0).astype(np.uint8)

        # Standard SimBase optical device hooks (zero-cost when inactive)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)
        viewport = self._apply_lightsheet_envelope(viewport)
        viewport = self._apply_sim_pattern(viewport)
        viewport = self._apply_pipeline(viewport, exposure)
        viewport = self._apply_exposure(viewport, exposure, intensity)
        return self._finalize_output(viewport)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Whole-world render (satisfies the SimBase ABC when called directly)."""
        extra = self._extra_channels.get(mode, {}).get("image")
        if extra is not None:
            return extra
        img = self._render_viewport(mode, side=self._iw, window=(0.0, 0.0, float(self.width)))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Ground truth ──

    def get_ground_truth(self) -> dict:
        """Ground truth for budding-index, colony-counting, and drug-assay grading.

        Counts what is in the monolayer; cells that have lifted off are not included.
        """
        S, n = self.colony.S, self.colony.n
        here = self.alive[:n]
        live = here & ~S.dead[:n]
        ph = S.phase[:n]
        n_live = int(live.sum())
        budding = int((live & (ph > 0)).sum())
        scars = (S.nscar[:n] - (ph > 0))[here]
        gt = {
            "n_cells": int(here.sum()),
            "n_live": n_live,
            "n_dead": int((here & S.dead[:n]).sum()),
            "n_budding": budding,
            "bud_index": round(budding / n_live, 3) if n_live else 0.0,
            "phase_distribution": {
                k: int((live & (ph == p)).sum()) for p, k in enumerate(("G1", "S", "G2", "M"))
            },
            "mean_bud_scars": round(float(scars.mean()), 1) if len(scars) else 0.0,
            "max_bud_scars": int(scars.max()) if len(scars) else 0,
            "total_divisions": int(self._total_divisions),
            "total_washed_out": int(self._total_washed_out),
            "chemostat_mode": bool(self.chemostat_mode),
            "time": round(self._time, 2),
            "positions": [(float(a), float(b)) for a, b in S.pos[:n, 0, :2][here]],
        }
        if self._drug_active:
            gt["drug"] = self._drug_name
            gt["arrest_phase"] = self._drug_arrest_phase
            gt["n_arrested"] = int((live & (ph == self._drug_arrest_phase) & (S.arrest[:n] > 0)).sum())
        return gt

    def add_channel(
        self,
        channel_id: int,
        name: str,
        filter_label: str,
        led_label: str,
        image: np.ndarray = None,
    ):
        """Register an extra imaging channel."""
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
