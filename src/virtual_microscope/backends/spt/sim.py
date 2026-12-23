"""Single-particle tracking on living cells, seen through a 100x/1.49 TIRF microscope.

The sample is a sparse culture of spread cells on a coverslip. The cell under stage position (0, 0)
expresses a GFP-tagged membrane protein at the density one hopes for in a tracking experiment;
three kinds of motion are mixed in it, each with known ground truth:

  FREE      Brownian diffusion in the basal membrane     MSD = 4 D t
  CONFINED  diffusion inside a round membrane corral     MSD levels off at the corral radius^2
  DIRECTED  vesicles hauled along microtubules           MSD ~ v^2 t^2 during runs

Everything that makes real data hard is there too, and hangs together: the cell footprint with its
moving edge, adhesions, filopodia and retraction fibres; molecules that blink, bleach in one step
and are replaced from the interior; vesicles that fuse with the membrane in a flash; dye and beads
on the glass; haze from the cell body; laser fringes, camera noise and a slowly drifting stage.

Scale: one world pixel is 0.5 µm. The objectives give 0.5, 0.25, 0.125 and 0.0625 µm per camera
pixel (10x, 20x, 40x, 100x); at 100x the camera sees 32 x 32 µm, about one cell.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from . import kernels as K
from .cells import (
    CellField,
    N_RUF,
    NT,
    blend_tiles,
    cell_optical_path,
    edge_distance,
    microtubules,
    move_edge,
    noise_tiles,
)
from .optics import OBJECTIVES, PSF, Camera, illumination_map

_PSF_CACHE: dict[tuple, PSF] = {}

SLOW_TICKS = 10      # cell edges, filopodia, ... move every 0.1 s
FAR_EVERY = 5        # cells other than the main one every 0.5 s
TEXTURE_TICKS = 100  # molecules feel the slowly changing membrane-glass distance, updated every 1 s

# Churning texture: (periods in s, weights) of its three spatial scales, and sparse patchiness.
_TEXTURE = {
    "membrane": (np.array([210.0, 95.0, 41.0]), np.array([0.50, 0.55, 0.50]), 1.0),
    "body": (np.array([150.0, 61.0, 41.0]), np.array([0.70, 0.42, 0.0]), 0.0),   # soft: out of focus
}


class SPTSim(SimBase):
    """Single-molecule TIRF / widefield microscope on a field of living cells."""

    continuous = True
    instrument_class: str = "compound_microscope"
    supports_transmitted: bool = False
    free_pan = True                     # the culture repeats seamlessly beyond the simulated region
    wellplate_viewport_direct = True    # ... so a well plate must not mask it either

    _FOV_MAP = {100: 64, 40: 128, 20: 256, 10: 512}
    PX_SCALE = 0.5                      # µm per world pixel

    # Expected camera counts at 50 ms exposure and intensity 1, in the middle of the field.
    _MOLECULE = 2600.0                  # one GFP touching the glass, summed over its spot (100x)
    _GLASS_TIRF, _GLASS_WF = 11.0, 44.0  # medium, immersion oil
    _MEMBRANE_TIRF, _MEMBRANE_WF = 66.0, 11.0
    _HAZE_WF = 18.0                     # per µm of cell thickness

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_free: int = 105,
        n_confined: int = 60,
        n_directed: int = 30,
        D_free: float = 0.1,              # µm²/s
        D_confined: float = 0.01,         # µm²/s (inside corral)
        D_directed: float = 0.004,        # µm²/s jitter along the track
        confinement_radius: float = 0.5,  # µm corral radius
        directed_speed: float = 0.5,      # µm/s transport speed
        blink_rate: float = 0.05,         # per second: dark-state entry
        recovery_rate: float = 0.30,      # per second: dark-state exit
        bleach_rate: float = 0.002,       # per second at normal laser power
        replenish_rate: float | None = None,  # per second: replacement of bleached molecules
        seed: int = 42,
        fixed_dt: float = 0.0,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=1,
            fixed_dt=fixed_dt,
            auto_step=False,
            snaps_per_step=1,
            mode_map={("TagGFP2(483/506)", "BLUE"): 1},
        )
        self.world_pixel_size_um = self.PX_SCALE
        self.sample_capabilities = {
            "instrument_class": "compound_microscope",
            "supports_transmitted": False,
            "supports_tirf": True,
        }
        self._default_transmitted_modality = "phase"
        self._sample_fluorophores = [SampleFluorophore("molecules", 0, "TagGFP2")]
        self._step_count = 0
        self._seed = int(seed)
        self._noise_rng = np.random.default_rng([self._seed, 9999])   # camera only
        self._slow_rng = np.random.default_rng([self._seed, 11])

        self.D_free, self.D_confined, self.D_directed = float(D_free), float(D_confined), float(D_directed)
        self.confinement_radius_um = float(confinement_radius)
        self.directed_speed_um = float(directed_speed)
        self.blink_rate, self.recovery_rate = float(blink_rate), float(recovery_rate)
        self.bleach_rate = float(bleach_rate)
        if replenish_rate is None:
            # Balanced exchange with the cell interior: about three quarters of the molecules are lit
            # at any time, forever.
            self.replenish_rate = max(3.0 * self.bleach_rate, 0.006) if bleach_rate > 0 else 0.0
        else:
            self.replenish_rate = max(0.0, float(replenish_rate))
        self._n_replenished = 0
        self._laser_power = 1.0

        self.n_free, self.n_confined, self.n_directed = int(n_free), int(n_confined), int(n_directed)
        self.n_total = self.n_free + self.n_confined + self.n_directed

        self._world_um = world_size * self.PX_SCALE
        self._cells = CellField(self._world_um, self._seed)
        self._tiles = noise_tiles(self._seed)
        self._tile = np.empty((512, 512), np.float32)       # membrane-glass distance felt by molecules
        blend_tiles(*self._tiles, 0.0, *_TEXTURE["membrane"], self._tile)
        self._shown: dict[str, tuple[float, np.ndarray]] = {}   # the same texture, as last drawn
        self._tracks, self._track_len = microtubules(self._cells, 18, 96, self._seed)
        self._make_surface()
        self._make_particles()
        self._make_glass()
        self._pending = 0.0       # simulated time not yet covered by a full internal tick
        self._tick = 0
        self._drift_v = np.zeros(2)
        self._warm_up()

        self._cameras: dict[tuple[int, int], Camera] = {}
        self._illum_cache: dict[tuple, np.ndarray] = {}
        self._cell_layer_cache: tuple[tuple, np.ndarray] | None = None
        # SimBase photobleaching / adaptive-optics hooks look for these.
        self._pipeline = {
            m: OpticalPipeline(psf_sigma=0.0, noise={}, vignette=0.0, rng_seed=seed + 100 * (m + 1)) for m in (0, 1)
        }

    # ── Building the sample ──────────────────────────────────────────────────

    def _make_surface(self) -> None:
        """Filopodia, retraction fibres, adhesions and autofluorescent granules of all cells."""
        rng = self._slow_rng
        n = self._cells.n
        self._filo_cell = np.concatenate([np.zeros(16, np.int64), np.repeat(np.arange(1, n), 7)])
        self._filo = np.zeros((len(self._filo_cell), 8))
        self._filo[:, K.F_TIMER] = rng.exponential(6.0, len(self._filo))
        self._fib_cell = np.concatenate([np.zeros(20, np.int64), np.repeat(np.arange(1, n), 10)])
        nb = len(self._fib_cell)
        self._fib = np.column_stack([
            rng.uniform(0, 2 * np.pi, nb), np.zeros(nb), rng.uniform(0.35, 1.0, nb),
            rng.normal(0, 0.12, nb), rng.uniform(10, 70, nb),
        ])
        self._adh_cell = np.concatenate([np.zeros(64, np.int64), np.repeat(np.arange(1, n), 26)])
        self._adh = np.zeros((len(self._adh_cell), 7))
        c = self._cells
        for i in range(len(self._adh)):
            K.place_adhesion(i, self._adh_cell, self._adh, c.cx, c.cy, c.R, c.S, c.rmax, c.lead, rng)
        self._adh[:, K.A_AGE] = rng.uniform(0, 1, len(self._adh)) * self._adh[:, K.A_LIFE]
        self._gran_cell = np.concatenate([np.zeros(46, np.int64), np.repeat(np.arange(1, n), 16)])
        ng = len(self._gran_cell)
        # Overexpressing neighbours: thousands of molecules that are in the picture but not in the ground
        # truth. They look the same at any time, so they are only moved while somebody looks at them.
        crowd = np.flatnonzero(c.dense)
        self._crowd_in_view = False
        self._crowd_rng = np.random.default_rng([self._seed, 13])
        self._crowd_cell = np.repeat(crowd, (2600 * c.dense[crowd]).astype(int))
        self._crowd = np.empty((len(self._crowd_cell), 2))
        for i, q in enumerate(self._crowd_cell):
            self._crowd[i] = K.random_in_cell(q, 0.3, c.cx, c.cy, c.R, c.S, c.rmax, rng)
        self._crowd_z = np.full(len(self._crowd), 0.07)
        self._crowd_amp = rng.lognormal(-0.3, 0.45, len(self._crowd))
        a, rad = rng.uniform(0, 2 * np.pi, ng), rng.normal(8.8, 2.4, ng).clip(5.0, 15.0)
        self._gran = np.zeros((ng, 6))
        self._gran[:, K.G_X] = c.cx[self._gran_cell] + c.nuc[self._gran_cell, 0] + rad * np.cos(a)
        self._gran[:, K.G_Y] = c.cy[self._gran_cell] + c.nuc[self._gran_cell, 1] + rad * np.sin(a)
        self._gran[:, K.G_Z] = 0.2 + rng.exponential(0.9, ng).clip(0, 3.5)
        self._gran[:, K.G_AMP] = 0.55 * rng.lognormal(0, 0.55, ng) * c.haze[self._gran_cell] ** 0.5

    def _make_particles(self) -> None:
        rng = self.rng
        # Untracked molecules of the main cell: fast ones in the cytosol, slow ones in the upper membrane.
        n_cyto = int(np.clip(1.1 * self.n_total, 60, 400))
        n_dorsal = int(np.clip(0.5 * self.n_total, 30, 250))
        self._kind = np.repeat(
            np.arange(5, dtype=np.int64), [self.n_free, self.n_confined, self.n_directed, n_cyto, n_dorsal]
        )
        self._ptype = self._kind[: self.n_total]
        n = len(self._kind)
        self._st = np.zeros((n, K.N_STATE))
        self._st[:, K.VIS] = 1.0
        self._mode = np.zeros(n, np.int64)
        self._track = np.zeros(n, np.int64)
        self._non = np.ones(n, np.int64)
        self._noff = np.zeros(n, np.int64)
        self._ident = np.arange(n, dtype=np.int64)
        self._next_id = self.n_total
        self._events = np.zeros((16, 5))
        self._ev_ptr = 0
        self._units = np.array([1.0, 0.62])          # brightness of one fluorophore: molecule, vesicle
        self._param = np.zeros(K.N_PARAM)
        self._sync_parameters()
        c = self._cells
        for i in range(n):
            if self._kind[i] == K.DIRECTED:
                K.new_vesicle(i, self._st, self._mode, self._track, self._non, self._noff, self._tracks,
                              self._track_len, self._units[1], self._param, rng, True)
                self._st[i, K.Z] = self._st[i, K.ZT]
            else:
                K.new_molecule(i, self._kind[i], self._st, self._non, self._noff, self._units[0], self._param,
                               c.cx, c.cy, c.R, c.S, c.rmax, self._tile, rng)
                if self._kind[i] == K.CYTOSOL:
                    self._non[i], self._st[i, K.Z] = 1, 0.1 + rng.exponential(0.6)
                elif self._kind[i] == K.DORSAL:
                    self._st[i, K.Z] = 1.0
        shape = (K.HIST, n)
        self._hx, self._hy, self._hz = (np.zeros(shape, np.float64) for _ in range(3))
        self._ha = np.zeros(shape, np.float32)
        self._head = 0

    def _make_glass(self) -> None:
        """What sticks to the coverslip: stray dye, clumps, trails of departed cells, tracking beads."""
        rng = np.random.default_rng([self._seed, 53])
        W, c = self._world_um, self._cells
        rows = []
        for _ in range(int(0.016 * W * W)):                               # single dye molecules
            rows.append((*rng.uniform(0, W, 2), 0.0, rng.lognormal(-0.45, 0.35), 1.0, 1.0, 0.0))
        for _ in range(int(0.0035 * W * W)):                              # small stable aggregates
            rows.append((*rng.uniform(0, W, 2), 0.0, rng.lognormal(0.35, 0.5), 1.0, 1.0, 1.0))
        for _ in range(int(W * W / 1500)):                                # irregular clumps of debris
            x, y = rng.uniform(0, W, 2)
            for _ in range(int(rng.integers(4, 12))):
                dx, dy = rng.normal(0, 0.28, 2)
                rows.append((x + dx * 1.6, y + dy, abs(rng.normal(0, 0.5)), rng.lognormal(0.2, 0.6), 1.0, 1.0, 1.0))
        for q in range(0, c.n, 2):                                        # migration trail behind a cell
            a = c.front[q] + np.pi
            for _ in range(int(rng.integers(1, 4))):
                b = a + rng.normal(0, 0.35)
                r = np.interp(b % (2 * np.pi), np.arange(NT) * 2 * np.pi / NT, c.Rh[q], period=2 * np.pi)
                bend = rng.normal(0, 0.02)
                for s in np.cumsum(rng.exponential(0.8, int(rng.integers(6, 18)))):
                    x = c.cx[q] + (r + s) * np.cos(b + bend * s) + rng.normal(0, 0.07)
                    y = c.cy[q] + (r + s) * np.sin(b + bend * s) + rng.normal(0, 0.07)
                    rows.append((x % W, y % W, 0.0, rng.lognormal(-0.5, 0.5), 1.0, 1.0, 1.0))
        # Bright beads for drift correction, a few of them within the first field of view.
        spots = [rng.uniform(0, W, 2) for _ in range(int(W * W / 800))]
        spots = [p for p in spots if np.hypot(*(p - W / 2)) > 24.0]
        f = c.front[0]
        for side in (-1, 1):
            a = f + side * rng.uniform(0.35, 0.75)
            spots.append(W / 2 + rng.uniform(12.0, 15.5) * np.array([np.cos(a), np.sin(a)]))
        for p in spots:
            rows.append((*p, 0.05, rng.uniform(6.0, 11.0), 1.0, 1.0, 2.0))
        self._specks = np.array(rows, float)

    def _warm_up(self) -> None:
        """Let shapes, filopodia and motion blur settle before the first image (no clock, no bleaching)."""
        for _ in range(int(60.0 / 0.5)):
            self._slow_step(0.5, everything=True, dark=True)
        self._advance(K.HIST, dark=True)
        self._drift_accumulator[:] = 0.0

    # ── Dynamics ─────────────────────────────────────────────────────────────

    def _sync_parameters(self) -> None:
        p, c = self._param, self._cells
        p[K.P_DF], p[K.P_DC], p[K.P_DD] = self.D_free, self.D_confined, self.D_directed
        p[K.P_RC], p[K.P_V] = self.confinement_radius_um, self.directed_speed_um
        p[K.P_BLINK], p[K.P_RECOV] = self.blink_rate, self.recovery_rate
        p[K.P_BLEACH], p[K.P_REPL] = self.bleach_rate, self.replenish_rate
        p[K.P_HLAM], p[K.P_HNUC], p[K.P_FUSE] = c.h_lam[0], c.h_nuc[0], 0.35

    def _advance(self, n_ticks: int, dark: bool) -> None:
        c = self._cells
        self._head, self._next_id, self._ev_ptr, born = K.advance(
            n_ticks, self._kind, self._st, self._mode, self._track, self._non, self._noff, self._ident,
            self._next_id, self._hx, self._hy, self._hz, self._ha, self._head, self._events, self._ev_ptr,
            c.cx, c.cy, c.R, c.S, c.rmax, c.nuc, self._tile, self._tracks, self._track_len, self._param,
            self._units, dark, self._laser_power, self.rng,
        )
        self._n_replenished += born

    def _slow_step(self, h: float, everything: bool, dark: bool) -> None:
        """Cell edges and everything attached to them, dirt on the glass, stage drift."""
        c, rng = self._cells, self._slow_rng
        scratch = np.empty(max(NT, N_RUF))
        for q in range(c.n if everything else 1):
            move_edge(q, h if q == 0 else max(h, 0.1 * FAR_EVERY), c.cx, c.cy, c.R, c.Rh, c.S, c.lead, c.slow, c.ruf, c.vel, c.rmax, c.world, scratch, rng)
        K.step_filopodia(h, self._filo_cell, self._filo, c.lead, rng)
        K.step_fibres(h, self._fib_cell, self._fib, c.R, rng)
        K.step_adhesions(h, self._adh_cell, self._adh, c.cx, c.cy, c.R, c.S, c.rmax, c.lead, rng)
        K.step_granules(h, self._gran_cell, self._gran, c.cx, c.cy, c.R, c.S, c.nuc, c.h_lam, c.h_nuc, rng)
        if self._crowd_in_view:
            K.step_crowd(h, self._crowd_cell, self._crowd, self.D_free, c.cx, c.cy, c.R, c.S, self._crowd_rng)
        K.step_specks(h, self._specks, self._world_um, dark, self._laser_power, rng)
        # Thermal drift of the stage: a few nanometres per second, wandering, never far.
        k = np.exp(-h / 25.0)
        self._drift_v = self._drift_v * k + 0.008 * np.sqrt(1 - k * k) * rng.standard_normal(2)
        self._drift_accumulator += h * (self._drift_v / self.PX_SCALE - self._drift_accumulator / 200.0)

    def step(self, dt: float = 0.1) -> None:
        """Advance the sample by *dt* seconds (on a fixed internal clock of 10 ms)."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        dt = float(dt)
        if dt <= 0.0:
            return
        self._step_count += 1
        self._time += dt
        self._pending += dt
        # Unobserved wells sit in the dark: nothing bleaches there while they catch up.
        dark = bool(getattr(self, "_in_catchup", False))
        self._sync_parameters()
        todo = int(self._pending / K.H + 1e-6)
        self._pending -= todo * K.H
        while todo > 0:
            n = min(todo, SLOW_TICKS - self._tick % SLOW_TICKS)
            self._advance(n, dark)
            self._tick += n
            todo -= n
            if self._tick % SLOW_TICKS == 0:
                self._slow_step(0.1, everything=self._tick % (SLOW_TICKS * FAR_EVERY) == 0, dark=dark)
            if self._tick % TEXTURE_TICKS == 0:
                blend_tiles(*self._tiles, self._tick * K.H, *_TEXTURE["membrane"], self._tile)
        self._accumulate_z_drift(dt)

    def step_autonomous(self, dt: float = 0.1) -> None:
        """Advance without SLM effects (for RealtimeEngine)."""
        self.step(dt)

    # ── Rendering ────────────────────────────────────────────────────────────

    def _view(self) -> tuple[float, float, float]:
        """Centre of the field of view (µm, sample frame) and camera pixels per µm."""
        cx = (self.camera_offset[0] + self._drift_accumulator[0] + self.viewport_width * 0.5) * self.PX_SCALE
        cy = (self.camera_offset[1] + self._drift_accumulator[1] + self.viewport_height * 0.5) * self.PX_SCALE
        fov = self._FOV_MAP.get(self.current_objectiv, 512) * self.PX_SCALE
        return float(cx), float(cy), self.viewport_width / fov

    def _optics(self, tirf: bool) -> tuple[PSF, float, float, float]:
        """PSF, pixels per µm, 1/evanescent depth (0 = none), and the objective's NA."""
        obj = self.current_objectiv if self.current_objectiv in OBJECTIVES else 100
        na, depth = OBJECTIVES[obj]
        mult = float(self._active_modality_profile().get("psf_sigma_mult", 1.0))
        sat = self._active_sted_saturation()
        if sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
            mult *= sted_psf_sigma_mult(sat)
        um_px = 1.0 / self._view()[2]
        key = (na, round(um_px, 5), round(mult, 3))
        if key not in _PSF_CACHE:
            _PSF_CACHE[key] = PSF(na, um_px / mult)
        return _PSF_CACHE[key], 1.0 / um_px, (1.0 / depth if tirf and depth > 0 else 0.0), na

    def _texture(self, name: str) -> np.ndarray:
        """Churning texture at the current time, redrawn when it has visibly changed (every 0.1 s)."""
        t, tile = self._shown.get(name, (-1e9, None))
        if abs(self._time - t) >= 0.1 - 1e-9:
            tile = np.empty((512, 512), np.float32) if tile is None else tile
            blend_tiles(*self._tiles, self._time, *_TEXTURE[name], tile)
            self._shown[name] = (self._time, tile)
        return tile

    def _cell_layer(self, tirf: bool, inv_d: float) -> np.ndarray:
        """Diffuse fluorescence of glass and cells, evaluated on half the camera resolution."""
        xc, yc, ppu = self._view()
        c = self._cells
        focus = float(self.focal_plane - self.tissue_z)
        key = (tirf, inv_d, xc, yc, ppu, focus, self._time, self._step_count)
        if self._cell_layer_cache is not None and self._cell_layer_cache[0] == key:
            return self._cell_layer_cache[1]
        evan = inv_d > 0.0
        leak = 1.0 if not evan else (0.035 if inv_d > 5.0 else 0.10)
        glass = (self._GLASS_TIRF if evan else (0.65 if tirf else 1.0) * self._GLASS_WF)
        gh, gw = self.viewport_height // 2, self.viewport_width // 2
        coarse = np.full((gh, gw), glass, np.float32)
        soft = max(0.11, 0.7 / ppu)
        gain = 0.65 if (tirf and not evan) else 1.0
        K.draw_cells(
            coarse, xc, yc, 2.0 / ppu, self._world_um, c.cx, c.cy, c.R, c.S, c.vel, c.rmax, c.nuc, c.h_lam, c.h_nuc,
            c.haze, c.membrane, c.dense, self._texture("membrane" if evan else "body"), soft, inv_d, leak * gain,
            self._MEMBRANE_TIRF if evan else gain * self._MEMBRANE_WF, self._HAZE_WF,
        )
        blur = abs(focus) * 0.45 * ppu * 0.5
        if blur > 0.4:
            coarse = cv2.GaussianBlur(coarse, (0, 0), min(blur, 40.0))
        full = cv2.resize(coarse, (self.viewport_width, self.viewport_height), interpolation=cv2.INTER_LINEAR)
        self._cell_layer_cache = (key, full)
        return full

    def _render_field(self, tirf: bool, exposure_ms: float) -> np.ndarray:
        """Expected camera counts per pixel at 50 ms and unit laser power, before the illumination profile."""
        psf, ppu, inv_d, _na = self._optics(tirf)
        xc, yc, _ = self._view()
        W, c = self._world_um, self._cells
        focus = float(self.focal_plane - self.tissue_z)
        buf = self._cell_layer(tirf, inv_d).copy()
        lut = (psf.lut, psf.DZ, psf.Z_MAX, psf.DR, psf.cut)

        # The lamp is set so that the background is equally bright at every magnification; a point
        # source then loses out against it in proportion to the sample area seen by one pixel.
        point = self._MOLECULE * (ppu / 16.0) ** 2 * (1.0 if inv_d > 0.0 else (0.42 if tirf else 0.55))
        evan = inv_d > 0.0
        sig = float(np.hypot(psf.sigma_px, 0.05 * ppu))
        dim = 1.0 / (1.0 + (focus / 0.45) ** 2)
        sig_f = float(np.hypot(sig, 0.35 * focus * ppu))
        mem = (26.0 if evan else 9.0) * min(1.0, 0.24 * ppu / sig)
        K.draw_fibres(buf, self._fib_cell, self._fib, c.cx, c.cy, c.R, xc, yc, ppu, W, sig_f, mem, c.membrane, dim)
        K.draw_filopodia(buf, self._filo_cell, self._filo, c.cx, c.cy, c.R, xc, yc, ppu, W, sig_f, mem, c.membrane, dim)
        if evan:
            K.draw_adhesions(buf, self._adh_cell, self._adh, xc, yc, ppu, W, float(np.hypot(sig_f, 0.13 * ppu)), 24.0 * dim, c.membrane)
        g, s = self._gran, self._specks
        K.draw_points(buf, g[:, 0], g[:, 1], g[:, 2], g[:, 3], xc, yc, ppu, W, focus, inv_d, point * 1.7, *lut)
        K.draw_points(buf, s[:, 0], s[:, 1], s[:, 2], s[:, 3] * s[:, 4] * s[:, 5], xc, yc, ppu, W, focus, inv_d, point * 0.75, *lut)

        half = 0.5 * self.viewport_width / ppu
        far = [np.abs((v[c.dense > 0] - o + W / 2) % W - W / 2) for v, o in ((c.cx, xc), (c.cy, yc))]
        self._crowd_in_view = bool(np.any(np.maximum(*far) < half + 26.0))
        if self._crowd_in_view:
            K.draw_points(buf, self._crowd[:, 0], self._crowd[:, 1], self._crowd_z, self._crowd_amp, xc, yc, ppu, W,
                          focus, inv_d, point, *lut)
        n_sub = int(np.clip(round(exposure_ms / (1000.0 * K.H)), 1, K.HIST))
        hist = (self._hx, self._hy, self._hz, self._ha, self._head, n_sub)
        view = (xc, yc, ppu, W, focus, inv_d)
        K.draw_movers(buf, *hist, 0, self.n_total, *view, point, *lut)
        K.draw_movers(buf, *hist, self.n_total, len(self._kind), *view, point * 0.8, *lut)
        K.draw_puffs(buf, self._events, xc, yc, ppu, W, inv_d, point, sig_f, 0.35)
        return buf

    def _illumination(self, tirf: bool) -> np.ndarray:
        key = (tirf, self.current_objectiv, self.viewport_height, self.viewport_width)
        if key not in self._illum_cache:
            self._illum_cache[key] = illumination_map(tirf, self.current_objectiv, key[2], key[3], self._seed)
        return self._illum_cache[key]

    def _camera(self) -> Camera:
        shape = (self.viewport_height, self.viewport_width)
        if shape not in self._cameras:
            self._cameras[shape] = Camera(shape, self._seed)
        return self._cameras[shape]

    def snap_frame(self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs) -> np.ndarray:
        """Expose the camera for *exposure* ms at laser power *intensity*. Never moves the sample."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        exposure, intensity = max(float(exposure), 0.0), max(float(intensity), 0.0)
        self._current_exposure = exposure
        # Molecules bleach in proportion to the light they get until the next change of laser power.
        self._laser_power = min(intensity, 20.0)

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        tirf = self.mode != 0
        modality = self._active_modality_profile()
        allowed = modality.get("channels_allowed")
        if allowed is not None:
            fw = self.state_devices.get("Filter Wheel") or {}
            if (fw.get("label") or fw.get("Label") or "") not in allowed:
                return np.zeros((self.viewport_height, self.viewport_width), np.uint8)
        exposure = min(exposure, modality.get("exposure_ceiling_ms", float("inf")))
        scale = exposure / 50.0 * intensity
        if tirf:
            scale *= self._brightness_scale_for_active_fluorophore()
        if scale <= 0.0:
            return self._camera().read_out(None, exposure, self._noise_rng)

        field = self._render_field(tirf, exposure)
        field *= self._illumination(tirf) * np.float32(scale)
        zernike = self._active_zernike_coeffs()
        if any(abs(z) > 1e-9 for z in zernike):
            from virtual_microscope.pipeline.optical_pipeline import zernike_to_psf_params
            field = self._pipeline[int(tirf)]._apply_psf(
                np.clip(field, 0, 255).astype(np.uint8), psf_params=zernike_to_psf_params(zernike, 0.8)
            ).astype(np.float32)
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            field = hook(field)
        pipe = self._pipeline[int(tirf)]
        if tirf and pipe.photobleach_rate > 0:
            field = pipe._apply_photobleach(np.clip(field, 0, 255).astype(np.uint8), exposure).astype(np.float32)
        return self._camera().read_out(field.astype(np.float32, copy=False), exposure, self._noise_rng)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """SimBase hook: clean photon field of the current view."""
        return self._render_field(mode != 0, getattr(self, "_current_exposure", 50.0))

    # ── Channels and modular rig ─────────────────────────────────────────────

    def _is_tirf_illumination(self) -> bool | None:
        """Position of the TIRF/widefield switch, or None when the microscope has none."""
        illum = self.state_devices.get("Illumination")
        label = str((illum or {}).get("label", (illum or {}).get("Label", ""))).strip().lower()
        return {"tirf": True, "widefield": False}.get(label)

    def _update_mode(self) -> None:
        """Widefield (0) or TIRF (1), set by the Illumination device."""
        tirf = self._is_tirf_illumination()
        if tirf is None:
            super()._update_mode()
        else:
            self.mode = int(tirf)

    def get_sample_fluorophores(self) -> list:
        return [SampleFluorophore("molecules", int(bool(self._is_tirf_illumination())), "TagGFP2")]

    def _spectral_state_key(self) -> tuple:
        drift = tuple(np.round(self._drift_accumulator, 4))
        return super()._spectral_state_key() + (self._is_tirf_illumination(), drift, getattr(self, "_current_exposure", 50.0))

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._render_field(mode_id != 0, getattr(self, "_current_exposure", 50.0))

    def _modular_spectral_postprocess(self, img, exposure, intensity):
        """Defocus is already in the PSF of every molecule: only the spatial hooks remain."""
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return img

    def _render_transmitted_fields(self) -> OpticalPathField:
        """The same cells in transmitted light (single molecules themselves are invisible there)."""
        xc, yc, ppu = self._view()
        c, g = self._cells, self._gran
        h, w = self.viewport_height, self.viewport_width
        coarse = np.zeros((h // 2, w // 2), np.float32)
        cell_optical_path(coarse, xc, yc, 2.0 / ppu, self._world_um, c.cx, c.cy, c.R, c.S, c.rmax, c.nuc,
                          c.h_lam, c.h_nuc, self._texture("body"))
        opd = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        for x, y, amp in zip(g[:, 0], g[:, 1], g[:, 3]):
            dx, dy = x - xc, y - yc
            dx -= self._world_um * round(dx / self._world_um)
            dy -= self._world_um * round(dy / self._world_um)
            K.dab(opd, dx * ppu + 0.5 * w, dy * ppu + 0.5 * h, max(0.28 * ppu, 0.7), 0.16 * min(amp, 1.5))
        return OpticalPathField(opd=opd, absorb=0.02 * opd, scatter=0.10 * opd, scale=float(ppu * self.PX_SCALE))

    # ── Ground truth ─────────────────────────────────────────────────────────

    @property
    def _bleached(self) -> np.ndarray:
        """True where every fluorophore of a tracked particle is gone."""
        n = self.n_total
        return (self._non[:n] + self._noff[:n]) == 0

    @property
    def _bright(self) -> np.ndarray:
        """True where at least one fluorophore of a tracked particle is emitting."""
        return self._non[: self.n_total] > 0

    def get_visible_particles(self, at_objective: int = None) -> list:
        """All tracked particles as dicts, with their position in the sample and on the camera.

        ``x_world``/``y_world`` are world pixels (0.5 µm). ``x_px``/``y_px`` are camera pixels of the
        given objective, stage drift included, ready to be compared with a localisation. A bleached
        slot is reused by a new molecule under the same ``idx`` but with a new ``track_id``.
        """
        obj = self.current_objectiv if at_objective is None else at_objective
        fov = float(self._FOV_MAP.get(obj, 512))
        zoom = self.viewport_width / fov
        W, H = self.viewport_width, self.viewport_height
        cx = float(self.camera_offset[0] + self._drift_accumulator[0]) + W * 0.5
        cy = float(self.camera_offset[1] + self._drift_accumulator[1]) + H * 0.5
        bright, bleached = self._bright, self._bleached
        names = ("free", "confined", "directed")
        motion = ("run", "pause", "leaving", "docked")
        out = []
        for i in range(self.n_total):
            s = self._st[i]
            kind = int(self._kind[i])
            x, y = float(s[K.X]) / self.PX_SCALE, float(s[K.Y]) / self.PX_SCALE
            dx = (x - cx + self.width / 2) % self.width - self.width / 2
            dy = (y - cy + self.height / 2) % self.height - self.height / 2
            p = {
                "idx": i,
                "track_id": int(self._ident[i]),
                "x_world": x,
                "y_world": y,
                "x_px": dx * zoom + W * 0.5 - 0.5,
                "y_px": dy * zoom + H * 0.5 - 0.5,
                "z_um": float(s[K.Z]),
                "type": names[kind],
                "bright": bool(bright[i]),
                "bleached": bool(bleached[i]),
                "n_fluorophores": int(self._non[i] + self._noff[i]),
                "in_fov": abs(dx) <= fov / 2 and abs(dy) <= fov * H / W / 2,
            }
            if kind == K.CONFINED:
                p["corral_cx"] = float(s[K.AX]) / self.PX_SCALE
                p["corral_cy"] = float(s[K.AY]) / self.PX_SCALE
            elif kind == K.DIRECTED:
                p["motion"] = motion[int(self._mode[i])]
            out.append(p)
        return out

    def get_gt_summary(self) -> dict:
        """Ground-truth summary for scoring."""
        bright, bleached = self._bright, self._bleached
        return {
            "n_free": self.n_free,
            "n_confined": self.n_confined,
            "n_directed": self.n_directed,
            "n_total": self.n_total,
            "n_currently_active": int(np.sum(bright & ~bleached)),
            "n_bleached": int(np.sum(bleached)),
            "n_replenished": int(self._n_replenished),
            "n_fusions": int(self._ev_ptr),
            "replenish_rate": float(self.replenish_rate),
            "D_free_um2s": self.D_free,
            "D_confined_um2s": self.D_confined,
            "confinement_radius_um": self.confinement_radius_um,
            "directed_speed_ums": self.directed_speed_um,
            "px_scale_um_per_px": self.PX_SCALE,
            "world_size_px": self.width,
            "world_size_um": self.width * self.PX_SCALE,
        }

    def get_cell_outline(self, n_points: int = 256) -> np.ndarray:
        """Current outline of the tracked cell, (n, 2) world pixels."""
        c = self._cells
        th = np.arange(n_points) * 2 * np.pi / n_points
        r = np.interp(th, np.arange(NT) * 2 * np.pi / NT, c.R[0], period=2 * np.pi)
        return np.stack([c.cx[0] + r * np.cos(th), c.cy[0] + r * np.sin(th)], 1) / self.PX_SCALE

    def distance_to_edge(self, x_world: float, y_world: float) -> float:
        """Distance (µm) of a sample position from the edge of the tracked cell, positive inside."""
        c = self._cells
        return float(edge_distance(x_world * self.PX_SCALE, y_world * self.PX_SCALE, 0, c.cx, c.cy, c.R, c.S))
