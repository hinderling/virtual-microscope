"""OptoErkSim: multi-well optoFGFR + ERK-KTR translocation biosensor backend.

Crawling cells with substrate-fixed adhesions (Numba, see ``cells.py``)
carrying an optogenetic receptor (optoFGFR-mVenus), an ERK kinase
translocation reporter (ERK-KTR-mScarlet3), and a nuclear marker
(H2B-miRFP670), grown inside rounded-square multi-well slides.

Channels (FPbase-referenced):
  * ``phase-contrast`` (mode 0): LED=WHITE, Filter Wheel=Open
  * ``miRFP``          (mode 1): LED=RED, Filter Wheel=miRFP670(642/670) — H2B nuclei
  * ``mVenus``         (mode 2): LED=CYAN, Filter Wheel=mVenus(515/527) — optoFGFR membrane
  * ``CyanStim``       (mode 3): LED=BLUE, Filter Wheel=Open — projected SLM stimulation light
  * ``mScarlet``       (mode 4): LED=GREEN, Filter Wheel=mScarlet3(569/592) — ERK-KTR reporter

Geometry & Hardware:
  * ``n_wells`` rounded-square wells (``well_size`` um, pitch ``well_size + well_gap``)
    in a plastic slide. Well walls are hard boundaries visible in phase contrast.
  * Stage ``(0, 0)`` centres the viewport on the first well; ``well_positions``
    gives the stage coordinates of every well centre.
  * ``slm_affine`` (default ``None`` = identity) is a 2x3 SLM -> sensor affine
    matrix for DMD misalignment and calibration workflows.
"""

from __future__ import annotations

import cv2
import numpy as np

from .cells import OptogeneticCell, Population, well_sdf
from .optics import Optics, blur
from .render import CellRenderer, ZernikeEngine
from virtual_microscope.base import ModularOpticsMixin
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Objective label -> camera pixel size in um (unbinned).
# 10x = 1.0 um/px (512 um FOV); matches virtual-microscope's ObjectiveDevice
# (10x/20x/40x/100x) plus teaching objectives (4x/60x).
OBJECTIVES: dict[str, float] = {
    "4x": 2.5,
    "10x": 1.0,
    "20x": 0.5,
    "40x": 0.25,
    "60x": 1.0 / 6.0,
    "100x": 0.125,
}

SENSOR_SIZE = 512
SLM_SHAPE = (512, 512)
FIELD_UM = SENSOR_SIZE * OBJECTIVES["10x"]

# (Filter Wheel label, LED label) -> render mode
_MODE_MAP: dict[tuple[str, str], int] = {
    ("Open", "WHITE"): 0,               # phase-contrast
    ("miRFP670(642/670)", "RED"): 1,    # H2B-miRFP670: nuclei, far-red
    ("mVenus(515/527)", "CYAN"): 2,     # optoFGFR-mVenus: membrane actuator
    ("Open", "BLUE"): 3,                # CyanStim: projected blue SLM light path
    ("mScarlet3(569/592)", "GREEN"): 4, # ERK-KTR-mScarlet3: translocation reporter
}


class OptoErkSim(ModularOpticsMixin):
    """Multi-well optoFGFR + ERK-KTR translocation biosensor simulation."""

    continuous = True
    world_pixel_size_um = 1.0
    instrument_class: str = "compound_microscope"
    supports_transmitted: bool = True
    wellplate_supported: bool = True
    wellplate_viewport_direct: bool = True
    wellplate_step_dt: float = 0.05
    _spectral_vignette_strength: float = 0.08

    @classmethod
    def wellplate_params(
        cls, plate, well_world_size, params: dict, sig_params, accepts_varkw: bool
    ) -> None:
        """Configure single-well OptoErkSim kwargs spanning the physical PlateSpec well."""
        well_min_um = min(plate.well_size_um)
        params["n_wells"] = 1
        if "well_size" not in params:
            params["well_size"] = float(
                well_world_size if well_world_size is not None else well_min_um
            )
        if "corner_radius" not in params:
            params["corner_radius"] = (
                params["well_size"] * 0.4999
                if plate.circular
                else min(plate.corner_radius_um, params["well_size"] * 0.49)
            )
        if "max_cells_per_well" not in params and (
            "max_cells_per_well" in sig_params or accepts_varkw
        ):
            params["max_cells_per_well"] = 480

    def __init__(
        self,
        n_cells: int = 45,
        well_size: float = 2048.0,
        n_wells: int | tuple[int, int] = 2,
        well_gap: float = 256.0,
        corner_radius: float = 256.0,
        base_radius: float = 20.0,
        seed: int = 0,
        sensor_size: int = SENSOR_SIZE,
        max_cells_per_well: int | None = None,
        turnover: float = 1.0,
    ):
        """
        Args:
            n_cells: Cell density as cells per 10x field of view (512 x 512 um).
                Each well holds ``n_cells * (well_size / 512)^2`` cells.
            well_size: Side length of each rounded-square well (um).
            n_wells: Number of wells side by side along x, or ``(nx, ny)`` grid.
            well_gap: Plastic spacing between neighbouring wells (um).
            corner_radius: Corner rounding radius of each well (um).
            base_radius: Mean cell radius (um).
            seed: Deterministic population and noise seed.
            sensor_size: Camera sensor side in pixels (default 512).
            turnover: Pace of life: scales how often cells divide, die (which sends ERK waves
                through their neighbours) and fire on their own.  0 gives a quiet culture with a
                constant number of cells, e.g. to calibrate a light response.
        """
        self.turnover = float(turnover)
        self.well_size = float(well_size)
        self.well_half = self.well_size / 2.0
        self.well_gap = float(well_gap)
        self.corner_radius = float(corner_radius)
        nx, ny = (n_wells, 1) if isinstance(n_wells, int) else map(int, n_wells)
        self.wells_nx, self.wells_ny = int(nx), int(ny)
        self.n_wells = self.wells_nx * self.wells_ny
        self.base_radius = float(base_radius)
        self.sensor_size = int(sensor_size)
        self.viewport_width = self.sensor_size
        self.viewport_height = self.sensor_size

        pitch = self.well_size + self.well_gap
        margin = self.well_size / 4.0
        self.wells = np.array(
            [
                [margin + self.well_half + ix * pitch,
                 margin + self.well_half + iy * pitch]
                for iy in range(self.wells_ny)
                for ix in range(self.wells_nx)
            ],
            dtype=np.float64,
        )
        self.width = int(round(
            2.0 * margin
            + self.wells_nx * self.well_size
            + (self.wells_nx - 1) * self.well_gap
        ))
        self.height = int(round(
            2.0 * margin
            + self.wells_ny * self.well_size
            + (self.wells_ny - 1) * self.well_gap
        ))

        fields = (self.well_size / FIELD_UM) ** 2
        self.cells_per_field = int(n_cells)
        cells_per_well = max(1, int(round(n_cells * fields)))
        if max_cells_per_well is not None:
            cells_per_well = min(cells_per_well, max(1, int(max_cells_per_well)))
        self.cells_per_well = cells_per_well      # as seeded; divisions and deaths change the number

        # Device-facing state
        self.state_devices: dict = {}
        self._draw_walls = True
        self.stage = np.zeros(2, dtype=np.float64)  # um; (0, 0) = centre of well 0
        self.focal_plane = 0.0
        self.mode = 0
        self.current_objective = "10x"
        self.binning = 1
        self.slm_affine: np.ndarray | None = None   # 2x3 SLM -> sensor affine

        # Static substrate debris (phase contrast only): ~2 particles per 10x FOV (capped for large plates)
        drng = np.random.default_rng(seed + 900)
        n_debris = min(600, max(1, int(round(2 * self.width * self.height / FIELD_UM ** 2))))
        debris = np.column_stack(
            [
                drng.uniform(0, self.width, n_debris),
                drng.uniform(0, self.height, n_debris),
                drng.uniform(1.0, 3.0, n_debris),
            ]
        )
        self._debris = debris

        # Per-channel optics (diffraction-limited PSF matched to sensor noise)
        fluo = dict(
            psf_sigma=0.58,
            read_std=1.85,
            photon_k=0.36,
            glow=0.07,
            vignette=0.12,
            vignette_center=(0.16, -0.10),
            offset=6.0,
        )
        self._optics = {
            0: Optics(seed + 300, psf_sigma=0.42, read_std=1.6, photon_k=0.26),
            1: Optics(seed + 301, **fluo),
            2: Optics(seed + 302, **fluo),
            3: Optics(seed + 303, psf_sigma=1.5, read_std=2.8, photon_k=0.45),
            4: Optics(seed + 304, **fluo),
        }

        self._seed = seed
        self._rng = np.random.RandomState(seed)

        # Modular rig optics (TransmittedOpticsEngine + FPbase SpectralChannelMixer)
        # Mode IDs match CellRenderer.render(): 1=miRFP670 (H2B), 2=mVenus (optoFGFR), 4=mScarlet3 (ERK-KTR)
        self._default_transmitted_modality: str = "phase"
        self._transmitted_bg_level: float = 140.0
        self._transmitted_engine = None
        self._spectral_mixer = None
        self._spectral_bleedthrough: bool = True
        self._spectral_rng = np.random.default_rng(seed + 41009)
        self._tx_fields_cache: tuple | None = None
        self._sample_fluorophores: list[SampleFluorophore] = [
            SampleFluorophore("mvenus", 2, "mVenus", relative_brightness=1.35),
            SampleFluorophore("mirfp", 1, "miRFP670"),
            SampleFluorophore("ktr", 4, "mScarlet3"),
        ]

        self._populate()

    # ── Geometry & Bridge Sync ──────────────────────────────────────────

    def set_stage_um(self, ldx: float, ldy: float) -> None:
        """Position the stage relative to well 0 center in micrometers."""
        self.stage[:] = (float(ldx), float(ldy))

    def set_well_boundary(self, boundary) -> None:
        """Attach an external wellplate boundary and suppress duplicate internal walls."""
        self._well_boundary = boundary
        if getattr(boundary, "render_walls", True):
            self._draw_walls = self.renderer.draw_walls = False

    @property
    def pixel_size_um(self) -> float:
        """Camera pixel size (unbinned) for the current objective."""
        if self.current_objective in OBJECTIVES:
            return OBJECTIVES[self.current_objective]
        try:
            mag = float(self.current_objective.lower().rstrip("x"))
            return 10.0 / mag
        except ValueError:
            return 1.0

    @property
    def current_objectiv(self) -> int:
        """Integer magnification for SimulationBridge / SLMProcessor compat."""
        try:
            return int(round(float(self.current_objective.lower().rstrip("x"))))
        except ValueError:
            return 10

    @property
    def scale(self) -> float:
        """Sensor pixels per world um (= objective magnification / 10)."""
        return self.world_pixel_size_um / self.pixel_size_um

    @property
    def fov_um(self) -> float:
        """Side of the imaged field for the current objective (um)."""
        return self.sensor_size * self.pixel_size_um

    @property
    def view_origin(self) -> np.ndarray:
        """World position (um) of sensor pixel (0, 0)."""
        half = self.fov_um / 2.0
        return self.wells[0] + self.stage - half

    # Stage travel stops slightly inside the well extent (um)
    STAGE_INSET_X, STAGE_INSET_Y = 8.0, 24.0

    @property
    def stage_limits(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Stage travel range ((x_min, x_max), (y_min, y_max)) in um."""
        x_last = float(self.wells[:, 0].max() - self.wells[0, 0])
        y_last = float(self.wells[:, 1].max() - self.wells[0, 1])
        rx = self.well_half - self.STAGE_INSET_X
        ry = self.well_half - self.STAGE_INSET_Y
        return ((-rx, x_last + rx), (-ry, y_last + ry))

    def clamp_stage(self, x: float, y: float) -> tuple[float, float]:
        """Clamp a requested stage position (um) to the travel range."""
        (x0, x1), (y0, y1) = self.stage_limits
        return (float(min(max(x, x0), x1)), float(min(max(y, y0), y1)))

    @property
    def well_positions(self) -> list[tuple[float, float]]:
        """Stage coordinates (um) of each well centre; first well = (0, 0)."""
        return [
            (float(w[0] - self.wells[0, 0]), float(w[1] - self.wells[0, 1]))
            for w in self.wells
        ]

    def well_distance(self, x: float, y: float, well: int = 0) -> float:
        """Signed distance (um, negative inside) from world point to well wall."""
        c = self.wells[well]
        return well_sdf(x - c[0], y - c[1], self.well_half, self.corner_radius)[0]

    @property
    def camera_offset(self) -> np.ndarray:
        """Bridge-compatible rendering origin synchronized with ``self.stage``.

        ``SimulationBridge.set_stage(x, y)`` writes
        ``[width/2 + x - 256, height/2 + y - 256]``; this property maps that
        bijectively onto ``self.stage = (x, y)`` relative to well 0.
        """
        return np.array(
            [
                self.width / 2.0 + self.stage[0] - 256.0,
                self.height / 2.0 + self.stage[1] - 256.0,
            ],
            dtype=np.float64,
        )

    @camera_offset.setter
    def camera_offset(self, value) -> None:
        arr = np.asarray(value, dtype=np.float64)
        sx = float(arr[0]) + 256.0 - self.width / 2.0
        sy = float(arr[1]) + 256.0 - self.height / 2.0
        cx, cy = self.clamp_stage(sx, sy)
        self.stage[0] = cx
        self.stage[1] = cy

    # ── Population ──────────────────────────────────────────────────────

    def _populate(self) -> None:
        """Seed the wells with cells that have already been crawling for a while."""
        n = self.cells_per_well * self.n_wells
        seeds = self._rng.randint(0, 1 << 31, n)
        base_r = self.base_radius * self._rng.uniform(0.76, 1.24, n)
        cell_well = np.repeat(np.arange(self.n_wells), self.cells_per_well)
        self.population = pop = Population(
            self._seed_positions(base_r, cell_well), seeds, base_r, self.base_radius, cell_well,
            self.wells, self.well_half, self.corner_radius, self._seed, self.turnover,
        )
        self._cell_views: tuple = (-1, [])
        self.renderer = CellRenderer(pop, debris=self._debris)
        self.renderer.draw_walls = self._draw_walls
        self.time = 0.0
        self._step_count = 0

    def _seed_positions(self, base_r: np.ndarray, cell_well: np.ndarray) -> np.ndarray:
        """Cells the way they are found a day after plating: islands of all sizes, pairs and loners.

        A new cell either settles on its own or next to one that is already there (its offspring),
        preferably where it touches several.  Large islands therefore attract more cells.
        """
        rng = self._rng
        placed = np.empty((len(base_r), 2), dtype=np.float64)
        for w in range(self.n_wells):
            rows = np.flatnonzero(cell_well == w)
            xy, rad = np.empty((len(rows), 2)), 0.92 * base_r[rows]
            for n, r in enumerate(rad):
                lim = self.well_half - r - 2.0
                best, score = None, -np.inf
                for attempt in range(60):
                    if n and rng.uniform() < 0.8 and attempt < 40:
                        k, a = rng.randint(n), rng.uniform(0.0, 2.0 * np.pi)
                        cand = xy[k] + (r + rad[k]) * rng.uniform(0.98, 1.1) * np.array([np.cos(a), np.sin(a)])
                    else:
                        cand = rng.uniform(-lim, lim, 2)
                    if well_sdf(cand[0], cand[1], self.well_half, self.corner_radius)[0] > -(r + 2.0):
                        continue
                    gap = np.hypot(*(xy[:n] - cand).T) - (rad[:n] + r)
                    if n and gap.min() < -0.12 * r:
                        if best is None:
                            best, score = cand, -1e6          # crowded well: better too close than nowhere
                        continue
                    touching = float((gap < 0.3 * r).sum())
                    if touching > score:
                        best, score = cand, touching
                    if attempt >= 5 and score >= 0:
                        break
                xy[n] = best if best is not None else cand
            placed[rows] = self.wells[w] + xy
        return placed

    # Ground truth.  Rows belong to living cells and change when others divide or die;
    # ``cell_ids`` follow a cell for life and ``lineage`` records who came from whom.
    n_cells = property(lambda self: self.population.n)
    centers = property(lambda self: self.population.centers)
    velocities = property(lambda self: self.population.velocities)
    radii = property(lambda self: self.population.radii)
    signals = property(lambda self: self.population.signals)
    angles = property(lambda self: self.population.angles)
    cell_well = property(lambda self: self.population.cell_well)
    cell_ids = property(lambda self: self.population.ids)
    lineage = property(lambda self: self.population.lineage)

    @property
    def _cells(self) -> list[OptogeneticCell]:
        """One view per living cell, in row order."""
        pop = self.population
        if self._cell_views[0] != pop.version:
            known = {c.id: c for c in self._cell_views[1]}
            self._cell_views = (pop.version, [known.get(i) or OptogeneticCell(pop, i) for i in pop.ids.tolist()])
        return self._cell_views[1]

    def step(self, dt: float = 0.05) -> None:
        """Advance crawling, contacts, divisions, deaths and ERK signalling."""
        self.time += dt
        self._step_count += 1
        self.population.step(dt)

    # ── Optogenetic Stimulation ─────────────────────────────────────────

    @property
    def stim_light_on(self) -> bool:
        """True while the blue stimulation light path (CyanStim) is selected."""
        if "EpiLED" in self.state_devices:
            epi_dev = self.state_devices.get("EpiLED") or {}
            epi_lbl = epi_dev.get("label") or epi_dev.get("Label") or "Off"
            epi_pow = float(epi_dev.get("power", 100.0))
            fw_dev = self.state_devices.get("Filter Wheel") or {}
            fw_lbl = fw_dev.get("label") or fw_dev.get("Label") or "Open"
            return epi_lbl == "BLUE" and fw_lbl == "Open" and epi_pow > 0.0
        if "LED" in self.state_devices:
            return self.state_devices.get("LED", {}).get("label") == "BLUE"
        return self.mode == 3

    def slm_on_sensor(self, mask: np.ndarray) -> np.ndarray:
        """Map an SLM pattern (512x512) onto the camera sensor via ``slm_affine``."""
        m = (np.asarray(mask) > 0).astype(np.uint8) * 255
        size = (self.sensor_size, self.sensor_size)
        if self.slm_affine is not None:
            m = cv2.warpAffine(
                m,
                np.asarray(self.slm_affine, np.float64)[:2],
                size,
                flags=cv2.INTER_NEAREST,
            )
        elif m.shape != size:
            m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
        return m

    def _deliver_sensor_mask(self, mask: np.ndarray | None) -> None:
        """Deliver a sensor-space SLM pulse to cells inside the current FOV."""
        self.population.lit[:] = False
        if mask is None or not np.any(mask):
            return
        sensor = self.slm_on_sensor(mask)
        origin = tuple(self.view_origin)
        scale = self.scale
        fov = self.fov_um
        reach = self.radii.max(axis=1)
        near = (
            (self.centers[:, 0] + reach > origin[0])
            & (self.centers[:, 0] - reach < origin[0] + fov)
            & (self.centers[:, 1] + reach > origin[1])
            & (self.centers[:, 1] - reach < origin[1] + fov)
        )
        self.population.illuminate(np.flatnonzero(near), sensor, origin=origin, scale=scale)

    def stimulate(self, mask: np.ndarray | None) -> None:
        """Directly deliver a sensor-space SLM stimulation pulse (ignores LED gate)."""
        self._deliver_sensor_mask(mask)

    def _handle_mask(self, mask: np.ndarray | None) -> None:
        """Bridge/SLM hook: gated on the CyanStim (LED=BLUE) light path.

        When called from ``SimulationBridge.set_slm_mask``, ``mask`` may be
        the world-sized ``SLMProcessor.raw_mask``; in that case we retrieve
        the original sensor-space SLM mask from the bridge so ``slm_affine``
        remains exact.
        """
        if not self.stim_light_on:
            self.population.lit[:] = False
            return

        if mask is not None and mask.shape != (self.sensor_size, self.sensor_size):
            try:
                bridge = getattr(self, "_rig_bridge", None)
                if bridge is None:
                    import virtual_microscope.engine.simulation_bridge as _bm
                    bridge = _bm.GLOBAL_BRIDGE
                if (
                    bridge is not None
                    and bridge._sim is self
                    and bridge._current_slm_mask is not None
                ):
                    mask = bridge._current_slm_mask
            except Exception:
                pass

        self._deliver_sensor_mask(mask)

    # ── Device Hooks ────────────────────────────────────────────────────

    def set_focal_plane(self, z: float) -> None:
        self.focal_plane = float(z)

    def _update_from_devices(self) -> None:
        if "LED" in self.state_devices or "Filter Wheel" in self.state_devices:
            led = self.state_devices.get("LED", {}).get("label", "WHITE")
            filt = self.state_devices.get("Filter Wheel", {}).get("label", "Open")
            self.mode = _MODE_MAP.get((filt, led), 0)
        obj = self.state_devices.get("Objective", {}).get("label")
        if obj:
            self.current_objective = obj

    # ── Modular Rig Optics (Transmitted Condenser & FPbase Spectral) ────

    def _get_transmitted_engine(self):
        if self._transmitted_engine is None:
            self._transmitted_engine = ZernikeEngine(int(self._seed) + 7001, self)
        return self._transmitted_engine

    def _get_modular_viewport_shape(self) -> tuple[int, int]:
        """Return binned ``(H, W)`` sensor frame shape."""
        b = max(1, int(self.binning))
        out = self.sensor_size // b
        return (out, out)

    def _get_modular_exposure_scale(self, exposure: float) -> float:
        """Linear exposure scale including camera ``binning**2`` signal gain."""
        b = max(1, int(self.binning))
        return (float(exposure) / 50.0) * float(b * b)

    def _render_transmitted_fields(
        self,
        shape: tuple[int, int] | None = None,
        scale: float | None = None,
    ) -> OpticalPathField:
        """Render viewport-space OpticalPathField of migrating adherent epithelial cells,
        nuclei/nucleoli, perinuclear organelles, rounded mitotic cells, debris & well walls."""
        b = max(1, int(self.binning))
        out_shape = shape if shape is not None else (self.sensor_size // b, self.sensor_size // b)
        eff_scale = float(scale) if scale is not None else float(self.scale / b)
        origin = self.view_origin
        cache_key = (
            int(self._step_count),
            round(float(self.time), 6),
            round(float(origin[0]), 4),
            round(float(origin[1]), 4),
            out_shape,
            round(eff_scale, 6),
        )
        cached = self._tx_fields_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        fields = self.renderer.transmitted_fields(origin, eff_scale, out_shape, self.time)
        self._tx_fields_cache = (cache_key, fields)
        return fields

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 binned fluorescence field with background floor removed."""
        b = max(1, int(self.binning))
        shape = (self.sensor_size // b, self.sensor_size // b)
        scale = self.scale / b
        raw = self.renderer.render(
            mode_id, self.view_origin, scale, shape, self.time
        )
        return np.maximum(
            raw - np.float32(self.renderer.FLUO_BG),
            np.float32(0.0),
        )

    def _spectral_state_key(self) -> tuple:
        b = max(1, int(self.binning))
        shape = (self.sensor_size // b, self.sensor_size // b)
        scale = self.scale / b
        origin = self.view_origin
        return (
            int(self._step_count),
            round(float(self.time), 6),
            round(float(origin[0]), 4),
            round(float(origin[1]), 4),
            shape,
            round(float(scale), 6),
        )

    def _modular_spectral_postprocess(
        self,
        img: np.ndarray,
        exposure: float,
        intensity: float,
    ) -> np.ndarray:
        """Apply camera PSF, Z-defocus, and widefield glow scaled for objective & binning."""
        b = max(1, int(self.binning))
        scale = self.scale / b
        defocus = self.focal_plane * 0.4
        sigma = (0.58 * (scale ** 0.5) + abs(defocus)) / float(b)
        if sigma > 0.05:
            img = cv2.GaussianBlur(img, (0, 0), sigma)
        return img + np.float32(0.07) * blur(img, 7.0 * scale)

    def _render_cyan_stim(
        self,
        mask: np.ndarray | None,
        exposure: float,
        intensity: float,
    ) -> np.ndarray:
        """Render CyanStim DMD projection + faint cell reflection through optics[3]."""
        b = max(1, int(self.binning))
        out = self.sensor_size // b
        shape = (out, out)
        scale = self.scale / b
        faint = self.renderer.render(
            0, self.view_origin, scale, shape, self.time
        )
        view = faint * 0.05
        if mask is not None:
            proj = self.slm_on_sensor(mask)
            if proj.shape != shape:
                proj = cv2.resize(proj, shape, interpolation=cv2.INTER_AREA)
            view += proj.astype(np.float32) * (200.0 / 255.0)
        return self._optics[3].apply(
            np.clip(view, 0, 255).astype(np.uint8),
            exposure=exposure,
            intensity=intensity,
            defocus=self.focal_plane * 0.4,
            scale=scale,
            binning=b,
        )

    def _try_modular_snap(
        self,
        exposure: float,
        intensity: float,
        mask: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Route snap through modular optics, preserving CyanStim DMD projection path."""
        sd = self.state_devices
        if "EpiLED" in sd:
            epi = sd.get("EpiLED") or {}
            epi_label = epi.get("label") or epi.get("Label") or "Off"
            epi_power = float(epi.get("power", 100.0)) / 100.0
            fw = sd.get("Filter Wheel") or {}
            fw_label = fw.get("label") or fw.get("Label") or "Open"
            if epi_label == "BLUE" and fw_label == "Open" and epi_power > 0.0:
                self.mode = 3
                return self._render_cyan_stim(
                    mask, exposure, float(intensity) * epi_power
                )
        return super()._try_modular_snap(exposure, intensity)

    # ── Imaging ─────────────────────────────────────────────────────────

    def snap_frame(
        self,
        mask: np.ndarray | None = None,
        exposure: float = 50.0,
        intensity: float = 1.0,
        binning: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Render one uint8 camera frame (``sensor_size // binning`` square)."""
        self._update_from_devices()
        if binning is not None:
            self.binning = int(binning)
        b = max(1, int(self.binning))

        if mask is not None:
            self._handle_mask(mask)

        modular_out = self._try_modular_snap(exposure, intensity, mask=mask)
        if modular_out is not None:
            return modular_out

        if self.mode == 3:
            return self._render_cyan_stim(mask, exposure, intensity)

        out = self.sensor_size // b
        shape = (out, out)
        scale = self.scale / b
        view = self.renderer.render(
            self.mode, self.view_origin, scale, shape, self.time
        )
        return self._optics[self.mode].apply(
            view,
            exposure=exposure,
            intensity=intensity,
            defocus=self.focal_plane * 0.4,
            scale=scale,
            binning=b,
        )

    # ── Reset ───────────────────────────────────────────────────────────

    def reset(
        self,
        seed: int | None = None,
        *,
        n_cells: int | None = None,
        base_radius: float | None = None,
    ) -> None:
        """Restore the initial population and deterministic noise streams."""
        if seed is not None:
            self._seed = int(seed)
        if base_radius is not None:
            self.base_radius = float(base_radius)
        if n_cells is not None:
            fields = (self.well_size / FIELD_UM) ** 2
            self.cells_per_field = int(n_cells)
            self.cells_per_well = max(1, int(round(n_cells * fields)))
        self._rng = np.random.RandomState(self._seed)
        self._spectral_rng = np.random.default_rng(self._seed + 41009)
        self._tx_fields_cache = None
        if self._spectral_mixer is not None:
            self._spectral_mixer.invalidate()
        for o in self._optics.values():
            o.reset()
        try:
            rig_bridge = getattr(self, "_rig_bridge", None)
            if rig_bridge is not None and rig_bridge._sim is self:
                rig_bridge._current_slm_mask = None
            import virtual_microscope.engine.simulation_bridge as _bm

            if _bm.GLOBAL_BRIDGE is not None and _bm.GLOBAL_BRIDGE._sim is self:
                _bm.GLOBAL_BRIDGE._current_slm_mask = None
        except Exception:
            pass
        self._populate()

    reset_sample = reset


# Backwards-compatible alias for scripts migrated from virtual-microscope-teaching
OptoCellSim = OptoErkSim
