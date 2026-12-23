"""ScatteredCellSim - migrating fibroblasts that can be steered with light."""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField
from virtual_microscope.sims.cell.dirt import Dirt
from virtual_microscope.sims.cell.motility import (
    F_S, F_X, F_Y, P_AREA, S_AREA, S_CX, S_CY, S_LIT, S_NR, S_NX, S_NY, S_ROUND, S_VX, S_VY,
)
from virtual_microscope.sims.cell.population import FLOATING, Population, edge_towards
from virtual_microscope.sims.cell.renderer import CellRenderer, View

PHASES = ("interphase", "prophase", "metaphase", "anaphase", "spreading", "apoptosis", "detached")
N_RAY = 24              # directions in which the ground-truth outline is reported
LIGHT_BLUR = 3.2        # px: spread of the pattern by scatter and by diffusion of active Rac


class CellView:
    """Read-only look at one cell of the population."""

    __slots__ = ("_sim", "_i")

    def __init__(self, sim: "ScatteredCellSim", i: int):
        self._sim, self._i = sim, i

    @property
    def id(self) -> int:
        return int(self._sim.pop.born[self._i])

    @property
    def center(self) -> np.ndarray:
        """Centre of the nucleus in world px."""
        return self._sim._wrapped(self._sim.pop.st[self._i, [S_NX, S_NY]])

    @property
    def vel(self) -> np.ndarray:
        return self._sim.pop.st[self._i, [S_VX, S_VY]].copy()

    @property
    def base_r(self) -> float:
        """Radius of a disc with the cell's resting spread area."""
        return math.sqrt(self._sim.pop.par[self._i, P_AREA] / math.pi)

    @property
    def area(self) -> float:
        return float(self._sim.pop.st[self._i, S_AREA])

    @property
    def r(self) -> np.ndarray:
        """Distance from the nucleus to the outline in 24 directions."""
        return self._sim._rays(self._i)

    @property
    def phase(self) -> str:
        return PHASES[int(self._sim.pop.mode[self._i])]


class ScatteredCellSim(SimBase):
    """Scattered fibroblasts on glass; blue light through the SLM activates Rac where it falls.

    ``cell_type`` is ``"optogenetic"`` (all cells carry the light-sensitive Rac),
    ``"normal"`` (none does - the control dish) or ``"mixed"`` (30 % do).

    **Light** is on for as long as the SLM shows a pattern.  :meth:`apply_optogenetic_stimulator`
    switches it on from a script; a black pattern or ``None`` switches it off.
    """

    continuous = True
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.1
    default_step_dt: float = 0.1

    # signal per ms of exposure (grey levels)
    GAIN = {0: 2.0, 1: 2.35, 2: 3.1}

    def __init__(self, width: int = 1500, height: int = 1500, n_cells: int = 240,
                 cell_type: str = "optogenetic", viewport_width: int = 512, viewport_height: int = 512,
                 base_radius: float = 20.0, seed: int = 0):
        super().__init__(
            width=width, height=height, viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1, fixed_dt=0.1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("mScarlet3(569/592)", "GREEN"): 2,    # membrane
            },
        )
        share = {"optogenetic": 1.0, "normal": 0.0, "mixed": 0.3}
        if cell_type not in share:
            raise ValueError(f"Unknown cell type {cell_type!r}; expected one of {sorted(share)}")
        self.seed = int(seed)
        self.cell_type = cell_type
        self.base_radius = float(base_radius)
        self._n_start = int(n_cells)
        self._sensitive = share[cell_type]

        # bleaching, adaptive optics and modality switches act through these
        self._pipeline = {m: OpticalPipeline(rng_seed=seed + 300 + m) for m in (0, 1, 2)}
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 136.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("actin", 2, "mScarlet3"),
        ]
        self._well_boundary = None
        self._create()

    def _create(self) -> None:
        # a crowded dish needs less time to look lived-in, and start-up stays short
        warm = 22.0 * min(1.0, 45.0 / max(self._n_start, 1))
        self.pop = Population(self.width, self.height, self._n_start, self.base_radius, self.seed,
                              light_sensitive=self._sensitive, warm_up=warm)
        self.dirt = Dirt(self.width, self.height, self.seed)
        self.renderer = CellRenderer(self.pop, self.dirt, self.seed)
        self._camera_rng = np.random.default_rng(self.seed + 300)
        self._mask_seen = None
        self._step_count = 0
        self._time = 0.0
        self._tx_cache = None
        self._ray_cache: dict = {}

    def reset(self, seed: int | None = None) -> None:
        """Back to the freshly seeded dish."""
        if seed is not None:
            self.seed = int(seed)
        super().reset(self.seed)
        self._create()
        if self._well_boundary is not None:
            self.set_well_boundary(self._well_boundary)

    # ── time ──────────────────────────────────────────────────────────

    def step(self, dt: float = 0.1) -> None:
        """Advance the dish by ``dt`` seconds (of compressed time)."""
        dt = float(dt)
        if dt <= 0.0:
            return
        self.pop.step(dt)
        self.dirt.time += dt
        self._time += dt
        self._step_count += 1

    # ── light ─────────────────────────────────────────────────────────

    @property
    def _stim_mask(self):
        """Light pattern on the world grid (the bridge sets ``None`` when the SLM is cleared)."""
        return self.pop.light

    @_stim_mask.setter
    def _stim_mask(self, value) -> None:
        if value is None:
            self.pop.light[:] = 0.0
            self._mask_seen = None

    def _handle_mask(self, mask: np.ndarray) -> None:
        bridge = getattr(self, "_rig_bridge", None)
        if bridge is not None:
            proc = getattr(bridge, "_slm_processor", None)
            if proc is not None and mask is proc.raw_mask:
                # the bridge announces a new pattern on its own world grid: use the original
                if bridge._current_slm_mask is not None:
                    self.apply_optogenetic_stimulator(bridge._current_slm_mask)
                return
            if getattr(bridge, "_current_slm_mask", None) is None and not np.any(mask):
                return          # no pattern was ever loaded: leave scripted light alone
        self.apply_optogenetic_stimulator(mask)

    def apply_optogenetic_stimulator(self, mask: np.ndarray | None) -> None:
        """Project ``mask`` (camera px, 0..255 or bool) onto the sample until the next call."""
        if mask is None:
            self._stim_mask = None
            return
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m.max(axis=2)
        origin = self._view_origin()
        key = (m.shape, origin, int(self.current_objectiv), hash(m.tobytes()))
        if key == self._mask_seen:
            return
        self._mask_seen = key
        light = self.pop.light
        light[:] = 0.0
        if not m.any():
            return
        m = m.astype(np.float32)
        m /= max(255.0 if m.max() > 1.0 else 1.0, 1e-6)
        x0, y0, s = origin
        h, w = m.shape
        fw, fh = self.viewport_width / s, self.viewport_height / s
        nx, ny = int(math.ceil(fw)) + 1, int(math.ceil(fh)) + 1
        ix, iy = math.floor(x0), math.floor(y0)
        # pattern averaged onto the world grid
        a = np.array([[fw / w, 0, x0 - ix + (0.5 * fw / w - 0.5)], [0, fh / h, y0 - iy + (0.5 * fh / h - 0.5)]])
        if fw / w < 1.0:
            m = cv2.GaussianBlur(m, (0, 0), 0.45 * w / fw)
        pad = int(4 * LIGHT_BLUR)
        a[:, 2] += pad
        patch = cv2.warpAffine(m, a, (nx + 2 * pad, ny + 2 * pad), flags=cv2.INTER_LINEAR)
        patch = cv2.GaussianBlur(patch, (0, 0), LIGHT_BLUR)
        xs = (np.arange(patch.shape[1]) + ix - pad) % self.width
        ys = (np.arange(patch.shape[0]) + iy - pad) % self.height
        # the world is periodic: overlapping rims add up by taking the brighter one
        flat = light.ravel()
        np.maximum.at(flat, (ys[:, None] * self.width + xs[None, :]).ravel(), patch.ravel())
        np.clip(light, 0.0, 1.0, out=light)

    # ── well walls ────────────────────────────────────────────────────

    def set_well_boundary(self, boundary) -> None:
        """Confine the cells to a physical well; cells that lie outside are moved in."""
        self._well_boundary = boundary
        pop = self.pop
        if boundary is None:
            pop.wall[:] = 0.0
            return
        y, x = np.mgrid[:self.height, :self.width]
        sdf, _, _ = boundary.sdf_and_normal(x, y)
        pop.wall[:] = np.clip((np.asarray(sdf) + 7.0) / 3.0, 0.0, 1.5)
        rng = np.random.default_rng(self.seed + 12345)
        margin = 1.9 * self.base_radius
        moved = False
        for i in np.flatnonzero(pop.alive):
            c = self._wrapped(pop.st[i, [S_CX, S_CY]])
            if float(boundary.sdf_and_normal(c[0], c[1])[0]) <= -margin:
                continue
            best, gap = c, -1.0
            others = self._wrapped(pop.st[pop.alive][:, [S_CX, S_CY]])
            for _ in range(40):
                qx, qy = boundary.sample_inside(rng, 1, margin=margin, width=self.width, height=self.height)
                q = np.array([float(qx[0]), float(qy[0])])
                g = float(np.hypot(*(others - q).T).min())
                if g > gap:
                    best, gap = q, g
            d = np.round(best - pop.st[i, [S_CX, S_CY]]).astype(int)
            pop._translate(i, int(d[0]), int(d[1]))
            moved = True
        if moved:
            pop.step(2.0)       # neighbours make room

    # ── ground truth ──────────────────────────────────────────────────

    def _wrapped(self, p: np.ndarray) -> np.ndarray:
        return np.mod(p, (self.width, self.height))

    @property
    def _live(self) -> np.ndarray:
        """Slots of the cells that sit on the glass."""
        return np.flatnonzero(self.pop.alive & (self.pop.mode != FLOATING))

    @property
    def n_cells(self) -> int:
        return len(self._live)

    @property
    def _cells(self) -> list[CellView]:
        return [CellView(self, int(i)) for i in self._live]

    @property
    def centers(self) -> np.ndarray:
        """``(n, 2)`` nucleus centres in world px."""
        return self._wrapped(self.pop.st[self._live][:, [S_NX, S_NY]])

    @property
    def velocities(self) -> np.ndarray:
        return self.pop.st[self._live][:, [S_VX, S_VY]]

    @property
    def areas(self) -> np.ndarray:
        return self.pop.st[self._live, S_AREA]

    @property
    def base_radii(self) -> np.ndarray:
        return np.sqrt(self.pop.par[self._live, P_AREA] / math.pi)

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(0.0, 2.0 * math.pi, N_RAY, endpoint=False)

    @property
    def radii(self) -> np.ndarray:
        """``(n, 24)`` distances from nucleus to outline."""
        return np.array([self._rays(int(i)) for i in self._live]).reshape(-1, N_RAY)

    def _rays(self, i: int) -> np.ndarray:
        p = self.pop
        x, y = p.st[i, S_NX], p.st[i, S_NY]
        out = np.empty(N_RAY)
        for k, a in enumerate(self.angles):
            _, _, d = edge_towards(p.phi, p.org, i, x + 0.75 * p.P * math.cos(a), y + 0.75 * p.P * math.sin(a), x, y)
            out[k] = 0.75 * p.P - d if d >= 0.0 else 0.0
        return out

    def get_ground_truth(self) -> dict:
        """What a perfect image analysis would find in the current field of view.

        ``labels`` and ``nuclei`` are viewport-sized label images whose values are the cell
        ``ids``; positions are given in world px and in camera px."""
        live, p = self._live, self.pop
        view = self._view()
        labels, nuclei = self.renderer.label_images(view, live)
        c = self.centers
        x0, y0, s = self._view_origin()
        px = (c - (x0, y0)) % (self.width, self.height) * s
        return {
            "ids": p.born[live].copy(),
            "centers": c,
            "centers_px": px,
            "areas": self.areas.copy(),
            "velocities": self.velocities.copy(),
            "phase": [PHASES[int(m)] for m in p.mode[live]],
            "lit_fraction": p.st[live, S_LIT].copy(),
            "roundness": p.st[live, S_ROUND].copy(),
            "nuclear_radii": p.st[live, S_NR].copy(),
            "adhesions": [p.fa[i][p.fa[i, :, F_S] > 0.1][:, [F_X, F_Y]] for i in live],
            "labels": labels,
            "nuclei": nuclei,
            "time": self._time,
        }

    # ── imaging ───────────────────────────────────────────────────────

    def _view_origin(self) -> tuple[float, float, float]:
        """World position of the image corner, and viewport px per world px."""
        fov = float(self._FOV_MAP.get(self.current_objectiv, 512))
        s = self.viewport_width / fov
        x = float(self.camera_offset[0] + self._drift_accumulator[0]) + 0.5 * (self.viewport_width - fov)
        y = float(self.camera_offset[1] + self._drift_accumulator[1]) + 0.5 * (self.viewport_height - self.viewport_height / s)
        return x, y, s

    def _view(self) -> View:
        x, y, s = self._view_origin()
        return View(x, y, s, self.viewport_width, self.viewport_height)

    def _focus(self) -> tuple[float, float]:
        """Blur per um (viewport px) and height of the focal plane above the cells."""
        dz = float(self.focal_plane - self.tissue_z)
        half = 0.5 * self._dof_table.get(self.current_objectiv, 6.0)
        # within the depth of field nothing blurs
        dz = math.copysign(max(abs(dz) - half, 0.0), dz)
        return self._blur_scale_table.get(self.current_objectiv, 0.5), dz

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Signal of the chosen channel, in grey levels per 100 ms."""
        view, (blur, dz) = self._view(), self._focus()
        if mode == 1:
            return 100.0 * self.GAIN[1] * self.renderer.dapi(view, blur, dz)
        if mode == 2:
            return 100.0 * self.GAIN[2] * self.renderer.actin(view, blur, dz)
        return 100.0 * self.GAIN[0] * self.renderer.phase(view, blur, dz)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Photon field for spectral mixing (the rig adds focus, exposure and noise)."""
        blur, _ = self._focus()
        draw = self.renderer.dapi if mode_id == 1 else self.renderer.actin
        return 90.0 * self.GAIN[mode_id] * draw(self._view(), blur, 0.0)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Optical path of the sample for the rig's own condenser optics."""
        view = self._view()
        key = (self._step_count, view.key())
        if self._tx_cache is None or self._tx_cache[0] != key:
            path, scat, glare = self.renderer.optical_path(view, self._focus()[0], 0.0)
            m = (view.H - self.viewport_height) // 2
            path, scat = 1.35 * (path + 0.6 * glare)[m:-m, m:-m], scat[m:-m, m:-m]
            self._tx_cache = (key, OpticalPathField(opd=path.astype(np.float32), absorb=0.35 * scat, scatter=scat,
                                                    scale=view.scale))
        return self._tx_cache[1]

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """The renderer already draws the field of view itself."""
        return full

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Focus is part of the rendering: cells, floating cells and dirt lie at different heights."""
        return img

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Lamp profile, exposure, photon and read noise, 8-bit camera."""
        h, w = viewport.shape[:2]
        gain = float(intensity) * float(exposure) * 0.01
        img = viewport.astype(np.float32, copy=False)
        if self.mode == 0:
            img = img * self.dirt.lamp(h, w) * np.float32(gain)
            offset, shot, read = 0.0, 0.016, 0.7
        else:
            lamp = np.float32(0.35) * self.dirt.lamp(h, w) + np.float32(0.65)
            img = (img + np.float32(2.4)) * lamp * np.float32(gain)
            offset, shot, read = 4.0, 0.055, 1.05
        noise = self._camera_rng.standard_normal((h, w), dtype=np.float32)
        img = img + offset + noise * np.sqrt(np.maximum(img, 0.0) * np.float32(shot) + np.float32(read * read))
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)
