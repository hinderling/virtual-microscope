"""OptoErkSim: multi-well optoFGFR + ERK-KTR translocation biosensor backend.

Vertex-model crawling cells (Numba-accelerated physics, see ``cells.py``)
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

from .cells import (
    SIG_MOTILITY,
    OptogeneticCell,
    build_grid,
    conform_membranes,
    resolve_all_collisions,
    update_all_cells_parallel,
    update_signalling,
    well_sdf,
)
from .optics import Optics, blur
from .render import CellRenderer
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


class OptoErkSim:
    """Multi-well optoFGFR + ERK-KTR translocation biosensor simulation."""

    continuous = True
    world_pixel_size_um = 1.0
    instrument_class: str = "compound_microscope"
    supports_transmitted: bool = True
    wellplate_supported: bool = True
    wellplate_viewport_direct: bool = True
    wellplate_step_dt: float = 0.05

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
        n_cells: int = 20,
        well_size: float = 2048.0,
        n_wells: int | tuple[int, int] = 2,
        well_gap: float = 256.0,
        corner_radius: float = 256.0,
        base_radius: float = 20.0,
        seed: int = 0,
        sensor_size: int = SENSOR_SIZE,
        max_cells_per_well: int | None = None,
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
        """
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
        self.cells_per_well = cells_per_well
        self.n_cells = self.cells_per_well * self.n_wells

        # Device-facing state
        self.state_devices: dict = {}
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
        self.renderer = CellRenderer(
            self.wells, self.well_half, self.corner_radius, debris=debris
        )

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

        self._cells = self._create_cells()
        self._resolve_initial_overlaps()
        self._init_arrays()
        self._step_count = 0

    # ── Geometry & Bridge Sync ──────────────────────────────────────────

    def set_stage_um(self, ldx: float, ldy: float) -> None:
        """Position the stage relative to well 0 center in micrometers."""
        self.stage[:] = (float(ldx), float(ldy))

    def set_well_boundary(self, boundary) -> None:
        """Attach an external wellplate boundary and suppress duplicate internal walls."""
        self._well_boundary = boundary
        if getattr(boundary, "render_walls", True) and hasattr(self, "renderer"):
            self.renderer.draw_walls = False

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

    # ── Population Setup ────────────────────────────────────────────────

    def _create_cells(self) -> list[OptogeneticCell]:
        return [
            OptogeneticCell(
                self.base_radius,
                vertices=32,
                seed=self._rng.randint(0, 10000),
            )
            for _ in range(self.n_cells)
        ]

    def _resolve_initial_overlaps(
        self, min_gap: float = 2.0, max_attempts: int = 500
    ) -> None:
        """Rejection-sample positions inside each well without overlaps."""
        self.cell_well = np.repeat(np.arange(self.n_wells), self.cells_per_well)
        placed = np.empty((self.n_cells, 2), dtype=np.float64)
        placed_r = np.empty(self.n_cells, dtype=np.float64)
        n_placed = 0
        for cell, w in zip(self._cells, self.cell_well):
            cx, cy = self.wells[w]
            lim = self.well_half - cell.base_r - min_gap
            cand = np.array([cx, cy], dtype=np.float64)
            for _ in range(max_attempts):
                cand = np.array(
                    [
                        cx + self._rng.uniform(-lim, lim),
                        cy + self._rng.uniform(-lim, lim),
                    ]
                )
                if self.well_distance(cand[0], cand[1], w) > -(cell.base_r + min_gap):
                    continue
                if n_placed == 0:
                    break
                d = cand - placed[:n_placed]
                if np.all(
                    np.hypot(d[:, 0], d[:, 1])
                    >= cell.base_r + placed_r[:n_placed] + min_gap
                ):
                    break
            cell.center = cand
            placed[n_placed] = cand
            placed_r[n_placed] = cell.base_r
            n_placed += 1

    def _init_arrays(self) -> None:
        """Population arrays; each cell holds views into its own row."""
        n = self.n_cells
        nv = len(self._cells[0].r)
        self.centers = np.zeros((n, 2))
        self.velocities = np.zeros((n, 2))
        self.radii = np.zeros((n, nv))
        self.rest_radii = np.zeros((n, nv))
        self.adhesions = np.zeros((n, nv))
        self.polarities = np.zeros(n)
        self.motions = np.zeros((n, 2))
        self.drives = np.zeros(n)
        self._pushes = np.zeros((n, 2))
        self.time = 0.0
        self.signals = np.zeros((n, 5))
        self._sig_rng = np.random.default_rng(self._seed + 500)
        self.golgi_dirs = np.zeros((n, 2))
        self.fibre_xy = np.zeros((0, 2))
        self.fibre_cell = np.zeros(0, dtype=int)
        self.fibre_age = np.zeros(0)
        self.fibre_cooldown = np.zeros(n)
        self.renderer.fibres = (self.fibre_xy, self.fibre_cell, self.fibre_age)
        n_fronts = len(self._cells[0].front_ttl)
        self.front_angs = np.zeros((n, n_fronts))
        self.front_ttls = np.zeros((n, n_fronts))
        self.base_radii = np.zeros(n)
        self.areas = np.zeros(n)
        self.angles = np.linspace(0, 2 * np.pi, nv, endpoint=False)
        for i, c in enumerate(self._cells):
            self.centers[i] = c.center
            self.velocities[i] = c.vel
            self.radii[i] = c.r
            self.rest_radii[i] = c.rest_r
            self.adhesions[i] = c.adhesion
            self.polarities[i] = c.polarity[0]
            self.motions[i] = c.motion
            self.front_angs[i] = c.front_ang
            self.front_ttls[i] = c.front_ttl
            self.base_radii[i] = c.base_r
            self.areas[i] = c.area0
            c.center = self.centers[i]
            c.vel = self.velocities[i]
            c.r = self.radii[i]
            c.rest_r = self.rest_radii[i]
            c.adhesion = self.adhesions[i]
            c.polarity = self.polarities[i : i + 1]
            c.motion = self.motions[i]
            c.front_ang = self.front_angs[i]
            c.front_ttl = self.front_ttls[i]
            self.golgi_dirs[i] = (np.cos(c.polarity[0]), np.sin(c.polarity[0]))
            c.golgi_dir = self.golgi_dirs[i]
            self.signals[i] = c._sig
            c._sig = self.signals[i]
            c.angles = self.angles

    # ── Physics ─────────────────────────────────────────────────────────

    FIBRE_LIFE = 8.0
    FIBRE_MAX_UM = 22.0
    FIBRE_COOLDOWN = 1.5

    def _update_fibres(self, adh_before: np.ndarray, dt: float) -> None:
        self.fibre_age += dt
        self.fibre_cooldown -= dt
        speed = np.hypot(self.motions[:, 0], self.motions[:, 1])
        back = np.arctan2(-self.motions[:, 1], -self.motions[:, 0])
        rear = np.cos(self.angles[None, :] - back[:, None])
        new = (
            (adh_before > 0)
            & (self.adhesions <= 0)
            & (rear > 0.8)
            & (speed[:, None] > 0.3)
            & (self.fibre_cooldown[:, None] <= 0)
        )
        ci = np.flatnonzero(new.any(axis=1))
        if len(ci):
            vi = np.argmax(np.where(new[ci], rear[ci], -2.0), axis=1)
            a = self.angles[vi]
            pts = self.centers[ci] + self.radii[ci, vi, None] * np.column_stack(
                [np.cos(a), np.sin(a)]
            )
            self.fibre_xy = np.vstack([self.fibre_xy, pts])
            self.fibre_cell = np.concatenate([self.fibre_cell, ci])
            self.fibre_age = np.concatenate([self.fibre_age, np.zeros(len(ci))])
            self.fibre_cooldown[ci] = self.FIBRE_COOLDOWN
        if len(self.fibre_age):
            c = self.fibre_cell
            vx = self.centers[c, 0, None] + self.radii[c] * np.cos(self.angles)
            vy = self.centers[c, 1, None] + self.radii[c] * np.sin(self.angles)
            d = np.hypot(vx - self.fibre_xy[:, :1], vy - self.fibre_xy[:, 1:]).min(1)
            keep = (self.fibre_age < self.FIBRE_LIFE) & (d < self.FIBRE_MAX_UM)
            if not keep.all():
                self.fibre_xy = self.fibre_xy[keep]
                self.fibre_cell = self.fibre_cell[keep]
                self.fibre_age = self.fibre_age[keep]
        self.renderer.fibres = (
            self.fibre_xy,
            self.fibre_cell,
            self.fibre_age / self.FIBRE_LIFE,
        )

    def step(self, dt: float = 0.05) -> None:
        """Advance cell mechanics, collisions, retraction fibres, and ERK signalling."""
        self.time += dt
        adh_before = self.adhesions.copy()
        update_all_cells_parallel(
            self.centers,
            self.velocities,
            self.radii,
            self.rest_radii,
            self.adhesions,
            self.polarities,
            self.motions,
            self.front_angs,
            self.front_ttls,
            self.angles,
            self.base_radii,
            self.areas,
            self.drives,
            self.cell_well,
            self.wells,
            self.well_half,
            self.corner_radius,
            dt,
            step_count=self._step_count,
        )
        self._step_count += 1

        snapshot = self.radii.copy()
        size = 2.0 * float(snapshot.max()) + 2.0
        grid = build_grid(self.centers, size)
        conform_membranes(
            self.centers,
            snapshot,
            self.radii,
            self.rest_radii,
            self.base_radii,
            self.angles,
            self.cell_well,
            self._pushes,
            dt,
            *grid,
        )
        self.centers += self._pushes
        resolve_all_collisions(
            self.centers,
            self.velocities,
            self.radii,
            self.base_radii,
            self.cell_well,
            self.wells,
            self.well_half,
            self.corner_radius,
            *grid,
        )

        u = np.column_stack([np.cos(self.polarities), np.sin(self.polarities)])
        self.golgi_dirs += (u - self.golgi_dirs) * min(1.0, dt / 40.0)
        self.golgi_dirs /= np.maximum(
            np.hypot(self.golgi_dirs[:, 0], self.golgi_dirs[:, 1]), 1e-9
        )[:, None]
        self._update_fibres(adh_before, dt)
        update_signalling(
            self.signals, dt, self._sig_rng.standard_normal(self.n_cells)
        )
        self.drives[:] = self.signals[:, SIG_MOTILITY]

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
        if mask is None or not np.any(mask):
            for c in self._cells:
                c.is_stimulated = False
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
        for i, c in enumerate(self._cells):
            if near[i]:
                c.stimulate(sensor, origin=origin, scale=scale)
            else:
                c.is_stimulated = False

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
            for c in self._cells:
                c.is_stimulated = False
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

    def get_sample_fluorophores(self) -> list[SampleFluorophore]:
        """Return this sample's FPbase fluorophore declarations."""
        return list(self._sample_fluorophores)

    def _get_transmitted_engine(self):
        """Lazily create and return this sample's TransmittedOpticsEngine."""
        if self._transmitted_engine is None:
            from virtual_microscope.pipeline.transmitted_optics import TransmittedOpticsEngine
            self._transmitted_engine = TransmittedOpticsEngine(seed=self._seed + 7001)
        return self._transmitted_engine

    def _get_spectral_mixer(self):
        """Lazily create and return this sample's SpectralChannelMixer."""
        if self._spectral_mixer is None:
            from virtual_microscope.pipeline.spectral import SpectralChannelMixer
            self._spectral_mixer = SpectralChannelMixer(seed=self._seed + 8001)
        return self._spectral_mixer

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
        fields = self.renderer.render_transmitted_fields(
            self._cells, origin, eff_scale, out_shape, sim_time=self.time
        )
        self._tx_fields_cache = (cache_key, fields)
        return fields

    def _try_modular_snap(
        self,
        mask: np.ndarray | None,
        exposure: float,
        intensity: float,
        shape: tuple[int, int],
        scale: float,
        b: int,
    ) -> np.ndarray | None:
        """Route snap through TransmittedOpticsEngine / SpectralChannelMixer when mounted
        on a modular MicroscopeRig (Condenser, EpiLED, or TransmittedLED present)."""
        sd = self.state_devices
        has_epi_dev = "EpiLED" in sd
        has_tx_dev = "TransmittedLED" in sd
        has_cond_dev = "Condenser" in sd
        if not (has_cond_dev or has_epi_dev or has_tx_dev):
            return None

        has_dual_led = has_epi_dev or has_tx_dev
        epi = sd.get("EpiLED") or {}
        tx = sd.get("TransmittedLED") or {}
        fw = sd.get("Filter Wheel") or {}
        cond = sd.get("Condenser") or {}

        epi_label = epi.get("label") or epi.get("Label") or "Off"
        epi_power = float(epi.get("power", 100.0)) / 100.0
        epi_on = (epi_label not in ("Off", "", None)) and (epi_power > 0.0)

        if has_tx_dev:
            tx_label = tx.get("label") or tx.get("Label") or "Off"
            tx_power = float(tx.get("power", 100.0)) / 100.0
            tx_on = (tx_label not in ("Off", "", None)) and (tx_power > 0.0)
        elif not has_epi_dev:
            tx_label = "WHITE"
            tx_power = 1.0
            tx_on = (self.mode == 0)
        else:
            tx_label = "Off"
            tx_power = 0.0
            tx_on = False

        fw_label = fw.get("label") or fw.get("Label") or "Open"
        origin = self.view_origin
        defocus = self.focal_plane * 0.4

        # Special DMD optogenetic stimulation path: CyanStim (EpiLED=BLUE, Filter Wheel=Open)
        if epi_on and epi_label == "BLUE" and fw_label == "Open":
            self.mode = 3
            faint = self.renderer.render(
                self._cells, 0, origin, scale, shape, sim_time=self.time
            )
            view = faint.astype(np.float32) * 0.05
            if mask is not None:
                proj = self.slm_on_sensor(mask)
                if proj.shape != shape:
                    proj = cv2.resize(proj, shape, interpolation=cv2.INTER_AREA)
                view += proj.astype(np.float32) * (200.0 / 255.0)
            return self._optics[3].apply(
                np.clip(view, 0, 255).astype(np.uint8),
                exposure=exposure,
                intensity=float(intensity) * epi_power,
                defocus=defocus,
                scale=scale,
                binning=b,
            )

        # Case 0: Dual-LED rig with all illumination Off
        if has_dual_led and not epi_on and not tx_on:
            mixer = self._get_spectral_mixer()
            mixer.last_weights = {}
            dark = mixer.render_dark_frame(shape)
            return np.clip(dark, 0.0, 255.0).astype(np.uint8)

        # Case 1: Epi-fluorescence -> FPbase SpectralChannelMixer
        if has_epi_dev and epi_on:
            mixer = self._get_spectral_mixer()
            state_key = (
                int(self._step_count),
                round(float(self.time), 6),
                round(float(origin[0]), 4),
                round(float(origin[1]), 4),
                shape,
                round(float(scale), 6),
            )

            def _render_raw_fluo(mode_id: int) -> np.ndarray:
                raw = self.renderer.render(
                    self._cells, mode_id, origin, scale, shape, sim_time=self.time
                )
                return np.maximum(
                    raw.astype(np.float32) - np.float32(self.renderer.FLUO_BG),
                    np.float32(0.0),
                )

            raw_mixed = mixer.mix(
                epi_label,
                fw_label,
                self.get_sample_fluorophores(),
                state_key=state_key,
                render_fn=_render_raw_fluo,
                shape=shape,
                power=epi_power,
                bleedthrough=bool(self._spectral_bleedthrough),
            )
            if not mixer.last_weights:
                return np.clip(raw_mixed, 0.0, 255.0).astype(np.uint8)

            gain = max(0.0, (float(exposure) / 50.0) * float(intensity) * float(b * b))
            if gain <= 0.0:
                return np.clip(mixer.render_dark_frame(shape), 0.0, 255.0).astype(np.uint8)

            f_img = raw_mixed.astype(np.float32, copy=False)
            sigma = (0.58 * (scale ** 0.5) + abs(defocus)) / float(b)
            if sigma > 0.05:
                f_img = cv2.GaussianBlur(f_img, (0, 0), sigma)
            f_img = f_img + np.float32(0.07) * blur(f_img, 7.0 * scale)

            engine = self._get_transmitted_engine()
            vig = engine._vignette(shape[0], shape[1], 0.08)
            sig = f_img * (vig * np.float32(gain))
            sigma_map = np.sqrt(
                np.maximum(sig, np.float32(0.0)) * np.float32(0.15)
                + np.float32(mixer.read_sigma ** 2)
            )
            noise = self._spectral_rng.standard_normal(shape, dtype=np.float32) * sigma_map
            out_img = sig + np.float32(mixer.pedestal) + noise
            return np.clip(out_img, 0.0, 255.0).astype(np.uint8)

        # Case 2: Transmitted-light condenser -> Unified TransmittedOpticsEngine
        if tx_on and not epi_on:
            fields = self._render_transmitted_fields(shape=shape, scale=scale)
            modality = (
                cond.get("label")
                or cond.get("Label")
                or self._default_transmitted_modality
            )
            dic_angle = float(cond.get("dic_angle", 45.0))
            engine = self._get_transmitted_engine()
            frame = engine.render(
                fields,
                modality=modality,
                defocus_um=float(self.focal_plane),
                dic_angle_deg=dic_angle,
                bg_level=float(self._transmitted_bg_level),
                illumination_power=tx_power * float(intensity),
                exposure_scale=(float(exposure) / 50.0) * float(b * b),
            )
            return np.clip(frame, 0.0, 255.0).astype(np.uint8)

        return None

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

        out = self.sensor_size // b
        shape = (out, out)
        scale = self.scale / b

        modular_out = self._try_modular_snap(mask, exposure, intensity, shape, scale, b)
        if modular_out is not None:
            return modular_out

        origin = self.view_origin
        defocus = self.focal_plane * 0.4

        if self.mode == 3:
            # CyanStim: projected SLM light + faint cell reflection
            faint = self.renderer.render(
                self._cells, 0, origin, scale, shape, sim_time=self.time
            )
            view = faint.astype(np.float32) * 0.05
            if mask is not None:
                proj = self.slm_on_sensor(mask)
                if proj.shape != shape:
                    proj = cv2.resize(proj, shape, interpolation=cv2.INTER_AREA)
                view += proj.astype(np.float32) * (200.0 / 255.0)
            return self._optics[3].apply(
                np.clip(view, 0, 255).astype(np.uint8),
                exposure=exposure,
                intensity=intensity,
                defocus=defocus,
                scale=scale,
                binning=b,
            )

        view = self.renderer.render(
            self._cells, self.mode, origin, scale, shape, sim_time=self.time
        )
        return self._optics[self.mode].apply(
            view,
            exposure=exposure,
            intensity=intensity,
            defocus=defocus,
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
            self.n_cells = self.cells_per_well * self.n_wells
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
        self._cells = self._create_cells()
        self._resolve_initial_overlaps()
        self._init_arrays()
        self._step_count = 0

    reset_sample = reset


# Backwards-compatible alias for scripts migrated from virtual-microscope-teaching
OptoCellSim = OptoErkSim
