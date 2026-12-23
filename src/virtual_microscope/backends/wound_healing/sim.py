"""WoundHealingSim: scratch and laser wounds in a living epithelial sheet.

The biology lives in :mod:`~.sheet` (cell bodies, free edge, junctions), the drawing in
:mod:`~.render` and the floating remains of dead cells in :mod:`~.debris`.  This module
connects them to the microscope: devices, laser ablation, ground truth and channels.

``DynamicVoronoiSim`` provides temperature, perfusion, fluidics, clocks and the per-cell
bookkeeping.  Its per-cell arrays (``centers``, ``alive``, ``cell_polygons``, ...) list every
cell that has ever been inside the imaged world and are refreshed after each step.
"""

from __future__ import annotations

import copy
import math
from functools import lru_cache

import cv2
import numpy as np

from virtual_microscope.backends.cleavage_furrow.litter import FLOW, dust_map, light_field
from virtual_microscope.backends.cleavage_furrow.texture import Churn
from virtual_microscope.backends.wound_healing import debris as db
from virtual_microscope.backends.wound_healing import render as rd
from virtual_microscope.backends.wound_healing.debris import (  # noqa: F401  (public for tools and tests)
    MAX_ACTIVE_LASER_DEBRIS as _MAX_ACTIVE_LASER_DEBRIS,
)
from virtual_microscope.backends.wound_healing.debris import _render_laser_debris_phase  # noqa: F401
from virtual_microscope.backends.wound_healing.dish import Dish
from virtual_microscope.backends.wound_healing.sheet import DIVISION_RATE, GRID, N_DIR, Sheet, smooth
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField
from virtual_microscope.sims.voronoi.tissue_dynamics import _ELECTRODE_VECTORS, DynamicVoronoiSim

SPEED_REF = 2.4             # ``migration_speed`` at which the sheet moves with its reference speed
MOTILITY_REF = 0.5          # the same for ``random_motility``
GALVANO_DRIFT = 0.16        # px / step of directed crawling per unit of galvanotaxis strength
BORDER = 6.0                # cells are listed from this depth inside the world until as far outside
CLOSED_AREA = 6.0           # px^2 of bare substrate below which a wound counts as closed
LEAP_FROM, SETTLE = 16.0, 6.0      # unobserved time (steps) that is skipped / simulated after skipping
KILL_FRACTION = 0.25        # illuminated share of a cell that is lethal

PHASE_LEVEL = 118.0         # grey level of the empty field in phase contrast
PHASE_CONTRAST = 0.92
SHOULDER, HEADROOM = 165.0, 75.0      # highlights approach SHOULDER + HEADROOM ...
TOE, FOOTROOM = 66.0, 45.0            # ... and shadows TOE - FOOTROOM
DAPI_GAIN, ECAD_GAIN = 190.0, 112.0
DAPI_STAIN = 1.9            # DAPI is a dim dye, but nuclei bind a lot of it
FLUO_FLOOR = 5.0            # camera offset and medium autofluorescence
HAZE = 0.10                 # out-of-focus light in widefield fluorescence

# In-focus point-spread widths (output px) for 10x, 20x, 40x, 100x
_PSF = {
    1: {10: 0.62, 20: 0.85, 40: 1.35, 100: 2.4},
    2: {10: 0.55, 20: 0.80, 40: 1.35, 100: 2.4},
}

# Per-cell arrays of the parent classes that ``_divide_append_one`` does not extend
_EXTRA_PER_CELL = (
    "has_cytoplasm_marker", "cytoplasm_intensity", "velocities", "_motility_vel", "_galvano_lat_vel",
    "_gene_expression", "_gene_baseline", "_cumulative_illumination", "_transloc_nuc_fraction",
    "_transloc_total_reporter", "_per_cell_drug_conc", "_per_cell_drug_conc_b",
)
# ... and those that it does extend
_PER_CELL = _EXTRA_PER_CELL + (
    "centers", "alive", "has_nucleus_marker", "has_membrane_marker", "nucleus_intensity", "membrane_intensity",
    "cell_gray", "apoptosis_stage", "_renderable", "_nuc_offset_frac", "_nuc_offset_angle", "_nuc_aspect",
    "_nuc_orient", "_laser_damage", "_ablated", "_converted", "_conversion_exposure", "_ghost_weight",
)


class WoundHealingSim(DynamicVoronoiSim):
    """Epithelial sheet that closes scratches and laser wounds."""

    # Do not mirror-tile a scratch wound across a well; expand the continuous world instead
    wellplate_tiling: str | None = None
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.45),
            SampleFluorophore("ecad", 2, "mScarlet3", relative_brightness=1.0),
        ]
        # The camera adds its noise in ``_finalize_output``; the pipelines only blur, bleach and shade
        self._bf_pipeline = OpticalPipeline(vignette=0.08, rng_seed=self.seed + 1000)
        self._nuc_pipeline = OpticalPipeline(psf_sigma=0.8, vignette=0.05, rng_seed=self.seed + 2000)
        self._mem_pipeline = OpticalPipeline(psf_sigma=0.8, vignette=0.05, rng_seed=self.seed + 3000)
        self._pipeline.update({0: self._bf_pipeline, 1: self._nuc_pipeline, 2: self._mem_pipeline})

        self._slm_ablation_events: list[dict] = []
        self._last_slm_ablation_time: float | None = None
        self._last_slm_ablation_mask: np.ndarray | None = None
        self._last_slm_ablation_result: dict | None = None
        self._last_snap_raw_mask: np.ndarray | None = None
        self._wound_sparse_debris: list[dict] = []
        self._debris_rng = np.random.default_rng(int(self.seed) + 48271)
        self._wound_rng = np.random.default_rng(int(self.seed) + 4242)

        self._layers_cache: tuple | None = None
        self._shading_maps: dict[tuple, np.ndarray] = {}
        self._viewport_direct = False
        self._churn = Churn(self.seed)
        self._dish = Dish(self.width, self.height, self.seed)
        self._sheet = Sheet(self.width, self.height, self.n_cells, self.seed)
        self._cell_slot = self._sheet.first.copy()
        self._alive_seen = np.ones(self.n_cells, bool)
        self._gone = np.zeros(self.n_cells, bool)       # an index is never given to another cell
        self._recompute_tissue()
        self._remember_start()
        # Load or compile the drawing kernels before the first image is taken
        scene = rd.Scene(self._sheet, self._churn, self._marks(), 0.0, 0.0, 0.125, 64, 64, 0.0)
        scene.light(), scene.dna(), scene.junctions()

    # ── Sheet <-> public per-cell arrays ──────────────────────────────────

    def _inside(self, margin: float) -> np.ndarray:
        """Slots of living cells whose centre lies in the world, enlarged by ``margin``."""
        s = self._sheet
        return s.alive & (s.x >= -margin) & (s.x <= self.width + margin) & (s.y >= -margin) & (s.y <= self.height + margin)

    def _recompute_tissue(self) -> None:
        """Refresh the public per-cell arrays from the sheet."""
        s = getattr(self, "_sheet", None)
        if s is None:                       # still inside the parent constructor
            super()._recompute_tissue()
            return
        n = self.n_cells
        slot = self._cell_slot
        killed = slot[self._alive_seen & ~self.alive[:n]]
        killed = killed[s.alive[killed]]
        if len(killed):                     # e.g. targeted laser ablation of single cells
            dead = np.zeros(s.cap, bool)
            dead[killed] = True
            s.wound(dead, None)

        # Newcomers: daughters of listed cells and cells that crawled in from outside
        listed = np.zeros(s.cap, bool)
        current = slot[self._live_listed()]
        listed[current] = True
        s.born, born = [], s.born
        s.freed[:] = False
        mothers = {d: m for m, d in born}
        for c in np.flatnonzero(self._inside(-BORDER) & ~listed):
            self._list_cell(int(c), mothers.get(int(c)))
        for c, m in mothers.items():        # a daughter is listed with its mother even at the rim
            if listed[m] and s.alive[c] and c not in self._cell_slot[n:]:
                self._list_cell(int(c), m)

        n = self.n_cells
        slot = self._cell_slot
        live = self._live_listed() & self._inside(BORDER)[slot]
        self.centers[:n][live] = np.column_stack([s.x[slot[live]], s.y[slot[live]]])
        self.velocities[:n][live] = np.column_stack([s.vx[slot[live]], s.vy[slot[live]]])
        self.velocities[:n][~live] = 0.0
        self.alive[:n] = live
        self._renderable[:n] = live
        self._gone[:n] |= ~live
        self._alive_seen = live.copy()

        self._outline_polygons(live)
        self._update_wound_state()
        self._transloc_dirty = True
        self._render_hooks_dirty = set(self._render_hooks)
        self._invalidate_render_cache()

    def _live_listed(self) -> np.ndarray:
        """Which public cells still exist."""
        return self._sheet.alive[self._cell_slot] & ~self._gone[: self.n_cells]

    def _list_cell(self, slot: int, mother_slot: int | None) -> None:
        """Append sheet cell ``slot`` to the public arrays."""
        s = self._sheet
        n = self.n_cells
        here = np.array([s.x[slot], s.y[slot]])
        parent = None
        if mother_slot is not None:
            k = np.flatnonzero((self._cell_slot == mother_slot) & self._live_listed())
            parent = int(k[0]) if len(k) else None
        if parent is None:
            like = int(np.argmin(((self.centers[:n] - here) ** 2).sum(1)))
        else:
            like = parent
        super()._divide_append_one(like, here)
        if parent is None:                  # keep the brightness it had outside the world
            self.nucleus_intensity[n], self.membrane_intensity[n] = self._default_brightness(slot)
        for name in _EXTRA_PER_CELL:
            a = getattr(self, name, None)
            if isinstance(a, np.ndarray) and len(a) == n:
                setattr(self, name, np.concatenate([a, a[like:like + 1]]))
        self._cell_slot = np.append(self._cell_slot, slot)
        self._gone = np.append(self._gone, False)
        self._alive_seen = np.append(self._alive_seen, True)

    def _default_brightness(self, slot):
        """Marker brightness of cells that are not listed (yet)."""
        t = self._sheet.look[slot]
        return 0.7 + 0.3 * t[..., 1], 0.6 + 0.3 * t[..., 5]

    def _marks(self) -> dict:
        """Relative DAPI and E-cadherin brightness of every sheet cell."""
        dna, ecad = self._default_brightness(slice(None))
        live = self.alive[: self.n_cells]
        slot = self._cell_slot[live]
        dna[slot] = (self.nucleus_intensity * self.has_nucleus_marker)[: self.n_cells][live]
        ecad[slot] = (self.membrane_intensity * self.has_membrane_marker)[: self.n_cells][live]
        return {"dna": dna, "ecad": ecad / 0.75}

    def _outline_polygons(self, live: np.ndarray) -> None:
        """Outlines, areas and nuclear radii of all listed cells."""
        n, s = self.n_cells, self._sheet
        none = np.zeros((0, 2))
        polys = [none] * n
        self.cell_centroids = self.centers[:n].astype(float).copy()
        self.cell_areas = np.full(n, 1.0)
        self.nucleus_radii = np.full(n, 5.0)
        idx = np.flatnonzero(live)
        if len(idx):
            slot = self._cell_slot[idx]
            order = np.argsort(slot)
            idx, slot = idx[order], slot[order]
            th = 2.0 * math.pi * np.arange(N_DIR) / N_DIR
            ext = s.outlines(slot)
            px = np.clip(self.centers[idx, :1] + ext * np.cos(th), 0.0, self.width)
            py = np.clip(self.centers[idx, 1:] + ext * np.sin(th), 0.0, self.height)
            qx, qy = np.roll(px, -1, 1), np.roll(py, -1, 1)
            cross = px * qy - qx * py
            area = np.maximum(0.5 * cross.sum(1), 1.0)
            self.cell_areas[idx] = area
            self.cell_centroids[idx, 0] = ((px + qx) * cross).sum(1) / (6.0 * area)
            self.cell_centroids[idx, 1] = ((py + qy) * cross).sum(1) / (6.0 * area)
            self.nucleus_radii[idx] = s.r0[slot] * np.sqrt(s.nuc_axes[slot].prod(1))
            for k, i in enumerate(idx):
                polys[i] = np.column_stack([px[k], py[k]])
        self.cell_polygons = polys
        self.render_polygons = polys

    def get_neighbor_graph(self):
        self._compute_voronoi()
        self._outline_polygons(self.alive[: self.n_cells].copy())
        return super().get_neighbor_graph()

    def get_contact_lengths(self):
        self._compute_voronoi()
        self._outline_polygons(self.alive[: self.n_cells].copy())
        return super().get_contact_lengths()

    # ── Dynamics ──────────────────────────────────────────────────────────

    def _drive(self) -> tuple[float, tuple[float, float]]:
        """Motility relative to the reference, and directed drift in an electric field."""
        speed = self.migration_speed / SPEED_REF * float(getattr(self, "_perfusion_migration_factor", 1.0))
        strength = float(getattr(self, "_galvanotaxis_strength", 0.0))
        vec = _ELECTRODE_VECTORS.get(self.state_devices.get("Electrode", {}).get("label", "Off"))
        if strength <= 0.0 or vec is None:
            return speed, (0.0, 0.0)
        return speed, tuple(GALVANO_DRIFT * strength * min(speed, 2.0) * vec)

    def _migrate(self, dt: float, max_sub: int | None = None, coarse: float = 1.0) -> None:
        """Advance the whole sheet, including proliferation, by ``dt`` (at 37 C)."""
        if dt <= 0.0:
            return
        s = self._sheet
        s.roam = self.random_motility / MOTILITY_REF
        s.division_rate = DIVISION_RATE + self.division_rate
        s.death_rate = self.apoptosis_rate
        if self.homeostatic:
            n = max(int(self.alive[: self.n_cells].sum()), 1)
            s.division_rate += self._homeostatic_base_div * min(self.target_cells / n, 3.0)
            s.death_rate += self._homeostatic_base_apo * min(n / max(self.target_cells, 1), 3.0)
        speed, field = self._drive()
        s.step(dt, speed, field, coarse)
        self._churn.step(dt)

    # Migration, wound closure, division and death are all part of the sheet
    def _update_wound_phantoms(self, dt: float, max_sub: int | None = None) -> None: ...
    def _prune_empty_wound_phantoms(self) -> None: ...
    def _colonize_ghosts(self) -> None: ...
    def _homeostatic_step(self, dt: float) -> None: ...
    def _divide(self, dt: float) -> None: ...
    def _apoptose(self, dt: float) -> None: ...

    def _step_debris(self, dt: float) -> None:
        """Debris lifts off, drifts, fades; cells that crawl under attached debris lift it."""
        if dt <= 0.0:
            return
        s = self._sheet
        label = str(getattr(self, "_fluidics_target_label", "") or "")
        self._dish.step(dt, 0.35 * FLOW.get(label, 0.0), s)
        items = self._wound_sparse_debris
        # Dying cells are squeezed out of the sheet as refractile balls
        known = {d.get("host", -1) for d in items}
        for c in np.flatnonzero(s.alive & (s.leave >= 0.0)):
            if int(c) not in known:
                items.append(db.corpse(c, s.x[c], s.y[c], s.r_mean, self._time, self._debris_rng))
        for d in items:
            c = d.get("host", -1)
            if c >= 0:
                if s.alive[c] and s.leave[c] >= 0.0:
                    d["x"], d["y"], d["alpha"] = float(s.x[c]), float(s.y[c]), float(smooth((s.leave[c] - 14.0) / 22.0))
                    d["vx"], d["vy"] = float(s.vx[c]), float(s.vy[c])
                else:
                    d["host"] = -1
            elif d.get("stuck"):
                d["stuck"] = bool(s.coverage_at(d["x"], d["y"]) < 0.7)
        while dt > 1e-9:
            part = min(dt, 2.0)
            items = db.step(items, part, self._debris_rng, self.width, self.height)
            dt -= part
        self._wound_sparse_debris = items
        self._invalidate_render_cache()

    def step(self, dt: float = 1.0) -> None:
        self._stim_mask = None
        super().step(dt=dt)
        if not getattr(self, "_fluidics_fixed", False):
            self._step_debris(dt)

    def step_autonomous(self, dt: float = 1.0) -> None:
        self._stim_mask = None
        super().step_autonomous(dt=dt)
        self._step_debris(dt)

    def fast_forward(self, dt: float) -> None:
        """Catch up a long unobserved period: skip most of it, then let the sheet settle."""
        dt = float(dt)
        if dt <= 0.0:
            return
        if getattr(self, "_fluidics_fixed", False):
            self._time += dt
            return
        part = dt * self._temp_rate_factor()
        if part > LEAP_FROM:
            self._sheet.leap(part - SETTLE, self._drive()[0])
            self._migrate(SETTLE)
        else:
            self._migrate(part)
        self._sync_perfusion_drug_state(part)
        self._sync_fluidics_state(part)
        self._apply_translocation(part)
        for hook in self._step_hooks:
            hook(part)
        self._step_debris(dt)
        self._accumulate_z_drift(dt)
        self._recompute_tissue()
        self.frame_count += 1
        self._time += dt

    # ── Wounds ────────────────────────────────────────────────────────────

    def _update_wound_state(self) -> None:
        """Publish the remaining bare area; forget the wound once it has closed."""
        if self.wound_region is None:
            return
        s = self._sheet
        self._bare_area = s.bare_area()
        if self._bare_area < CLOSED_AREA:
            self.wound_region = self._wound_mask = self._wound_phantoms = self._wound_phantom_weights = None
            return
        rows, cols = s._world_slices()
        S = s.S[rows, cols]
        j, i = np.nonzero(S[::4, ::4] < 0.5)
        if len(j) == 0:
            j, i = (np.array([v // 4]) for v in np.unravel_index(int(np.argmin(S)), S.shape))
        self._wound_phantoms = np.column_stack([i, j]) * 4.0 * GRID
        self._wound_phantom_weights = np.zeros(len(j))

    def _open_wound(self, dead: np.ndarray, cut: np.ndarray | None, region: tuple, area: np.ndarray, append: bool) -> dict:
        """Kill the listed cells ``dead`` and expose the substrate below them."""
        n = self.n_cells
        slots = np.zeros(self._sheet.cap, bool)
        slots[self._cell_slot[dead]] = True
        if region[0] == "rectangle":        # a pipette tip also clears the cells beyond the field
            s = self._sheet
            (cx, cy), (w, h) = region[1:]
            tall = h >= 0.9 * self.height
            slots |= (s.alive & ~self._inside(BORDER) & (np.abs(s.x - cx) < 0.5 * w)
                      & (tall | (np.abs(s.y - cy) < 0.5 * h)))
        self._sheet.wound(slots, cut)
        self.alive[:n][dead] = False
        self._gone[:n][dead] = True
        self.wound_region = region
        if append and self._wound_mask is not None:
            area = area | self._wound_mask
        self._wound_mask = area
        self._recompute_tissue()
        return {"n_killed": int(dead.sum()), "n_alive": int(self.alive[: self.n_cells].sum())}

    def create_wound(self, shape: str = "rectangle", center: tuple = (512, 512), size: tuple = (200, 1024),
                     jagged: float = 0.0) -> dict:
        """Tear out all cells within a rectangle or circle, as with a pipette tip.

        ``jagged`` (0 .. 1) makes it a matter of chance whether cells at the rim are torn off.
        """
        n = self.n_cells
        (cx, cy), (x, y) = center, self.centers[:n].T
        yy, xx = np.mgrid[: self.height, : self.width]
        if shape == "circle":
            r = size[0] if isinstance(size, tuple) else size
            dist, area = np.hypot(x - cx, y - cy) - r, np.hypot(xx - cx, yy - cy) < r
            size = (r, r)
        else:
            w, h = size
            dist = np.maximum(np.abs(x - cx) - w / 2, np.abs(y - cy) - h / 2)
            area = (np.abs(xx - cx) < w / 2) & (np.abs(yy - cy) < h / 2)
        zone = max(0.8 * jagged * math.sqrt(self.width * self.height / max(int(self.alive[:n].sum()), 1)), 1e-6)
        dead = self.alive[:n] & (self._wound_rng.random(n) < np.clip(0.5 - 0.5 * dist / zone, 0.0, 1.0))
        sites = self.centers[:n][dead].copy()
        foot, _ = self._sheet.footprint(self._cell_slot[dead], self.height, self.width)
        res = self._open_wound(dead, None, (shape, center, size), area, append=False)
        if shape != "circle":
            self._dish.scratch(center, size, foot)
        self._wound_sparse_debris = db.scrapings(sites, self._sheet.r_mean, self._time, self.seed)
        return res

    def create_wound_from_mask(self, world_mask: np.ndarray, append: bool = True) -> dict:
        """Destroy everything below a boolean world mask."""
        n = self.n_cells
        mask = self._as_world_mask(world_mask)
        res = {"n_killed": 0, "n_alive": int(self.alive[:n].sum()), "ablation_mask_area": 0, "ablated_centers": []}
        if not mask.any():
            return res
        dead = np.zeros(n, bool)
        for i in np.flatnonzero(self.alive[:n]):
            x, y = self.centers[i]
            if mask[int(np.clip(y, 0, self.height - 1)), int(np.clip(x, 0, self.width - 1))]:
                dead[i] = True
                continue
            pts = self.cell_polygons[i]
            pts = np.concatenate([pts * f + (1.0 - f) * self.centers[i] for f in (0.45, 0.75, 0.97)])
            hit = mask[np.clip(pts[:, 1], 0, self.height - 1).astype(int), np.clip(pts[:, 0], 0, self.width - 1).astype(int)]
            dead[i] = hit.mean() > KILL_FRACTION
        ys, xs = np.nonzero(mask)
        region = ("mask", (float(xs.mean()), float(ys.mean())), (float(np.ptp(xs) + 1), float(np.ptp(ys) + 1)))
        centers = [tuple(map(float, c)) for c in self.centers[:n][dead]]
        self._dish.burn(*self._sheet.footprint(self._cell_slot[dead], self.height, self.width), mask)
        res = self._open_wound(dead, mask, region, mask.copy(), append)
        return {**res, "ablation_mask_area": int(mask.sum()), "ablated_centers": centers}

    def get_wound_area(self) -> float:
        """Substrate (px^2) inside the world that is not covered by cells."""
        return 0.0 if self.wound_region is None else float(self._bare_area)

    # ── SLM laser ablation (arbitrary shape, repeatable) ──────────────────

    def _as_world_mask(self, mask: np.ndarray) -> np.ndarray:
        m = np.asarray(mask, dtype=bool)
        if m.shape == (self.height, self.width):
            return m
        return cv2.resize(m.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_NEAREST).astype(bool)

    def _map_slm_to_world_mask(self, mask: np.ndarray) -> np.ndarray:
        """Map a viewport-space or world-space SLM mask to ``(height, width)`` bool."""
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m.any(axis=-1)
        m = m.astype(bool)
        fov = self._FOV_MAP.get(int(self.current_objectiv), min(512, self.width))
        view = (self.viewport_height, self.viewport_width)
        if m.shape == view and (fov != self.width or view != (self.height, self.width)):
            return self._map_slm_to_world(m)
        return self._as_world_mask(m)

    def _nothing_ablated(self) -> dict:
        self._last_slm_ablation_mask = None
        self._last_snap_raw_mask = None
        return {"n_killed": 0, "n_alive": int(self.alive[: self.n_cells].sum())}

    def ablate_mask(self, world_mask: np.ndarray, append: bool = True) -> dict:
        """Laser-ablate the cells under a world-space boolean mask.

        The cells are lysed into drifting debris; the exposed area has the shape of the mask
        plus the territories of the killed cells.  Surviving neighbours recoil, then spread
        and close the wound.  Can be repeated at any time.
        """
        wm = self._as_world_mask(world_mask)
        if not wm.any():
            return {**self._nothing_ablated(), "ablation_mask_area": 0, "ablated_centers": []}
        res = self.create_wound_from_mask(wm, append=append)
        now = float(self._time)
        items = self._wound_sparse_debris + db.lysate(
            res["ablated_centers"], wm, len(self._slm_ablation_events), now, int(self.seed))
        if len(items) > _MAX_ACTIVE_LASER_DEBRIS:       # keep the newest and brightest
            items.sort(key=lambda d: (d["created_time"], d["alpha"]))
            items = items[-_MAX_ACTIVE_LASER_DEBRIS:]
        self._wound_sparse_debris = items
        self._invalidate_render_cache()
        ys, xs = np.nonzero(wm)
        self._slm_ablation_events.append({
            "time": now,
            "n_killed": res["n_killed"],
            "n_alive": res["n_alive"],
            "mask_area": res["ablation_mask_area"],
            "center": (float(xs.mean()), float(ys.mean())),
        })
        self._last_slm_ablation_time = now
        self._last_slm_ablation_mask = wm.copy()
        self._last_slm_ablation_result = res
        return res

    def _handle_mask(self, world_mask: np.ndarray) -> dict:
        """Bridge hook for SLM updates: fires one laser pulse.

        ``setSLMImage`` followed by ``displaySLMImage`` at the same time point counts as one
        pulse; the same mask ablates again after the sample has moved on.
        """
        self._stim_mask = None              # the laser is not an optogenetic stimulus
        if world_mask is None:
            return self._nothing_ablated()
        wm = self._as_world_mask(world_mask)
        if not wm.any():
            return self._nothing_ablated()
        last = self._last_slm_ablation_mask
        if last is not None and abs(self._time - self._last_slm_ablation_time) < 1e-9 and np.array_equal(last, wm):
            return self._last_slm_ablation_result
        return self.ablate_mask(wm, append=True)

    def apply_slm_mask(self, mask: np.ndarray, append: bool = True) -> dict:
        """Apply a viewport-space or world-space SLM laser-ablation mask directly."""
        self._stim_mask = None
        wm = None if mask is None else self._map_slm_to_world_mask(mask)
        if wm is None or not wm.any():
            return self._nothing_ablated()
        self._last_snap_raw_mask = np.asarray(mask, dtype=bool).copy()
        return self.ablate_mask(wm, append=append)

    def get_ablation_history(self) -> list[dict]:
        """Return list of recorded SLM laser-ablation events."""
        return list(self._slm_ablation_events)

    def get_laser_debris(self) -> list[dict]:
        """Return diagnostic snapshots of active laser-ablation debris particles."""
        keys = ("kind", "event_id", "x", "y", "x0", "y0", "vx", "vy", "z_float", "age", "lifetime", "alpha", "r", "has_dapi")
        return [{k: d[k] for k in keys} for d in self._wound_sparse_debris if d["source"] == "laser"]

    def snap_frame(self, mask=None, **kwargs):
        """Snap a frame; a new ``mask`` fires the laser once, a stale one is ignored."""
        m = None if mask is None else np.asarray(mask, dtype=bool)
        if m is None or not m.any():
            self._last_snap_raw_mask = None
        elif self._last_snap_raw_mask is None or not np.array_equal(self._last_snap_raw_mask, m):
            wm = self._map_slm_to_world_mask(m)
            last = self._last_slm_ablation_mask
            self._last_snap_raw_mask = m.copy()
            if last is None or not np.array_equal(last, wm):
                self.ablate_mask(wm, append=True)
        self._stim_mask = None
        return super().snap_frame(mask=None, **kwargs)

    # ── Sample preparation ────────────────────────────────────────────────

    def initialize_wound(self, wound_width: float = 120.0, equilibrate_steps: int = 5) -> None:
        """Let the confluent sheet settle, remember it for ``reset_sample`` and cut a scratch."""
        for _ in range(max(0, int(equilibrate_steps))):
            self.step(dt=1.0)
        self._remember_start()
        self._scratch(wound_width)

    def _remember_start(self) -> None:
        self._sheet_start = copy.deepcopy(self._sheet)
        self._slot_start = self._cell_slot.copy()
        self._alive_start = self.alive[: self.n_cells].copy()

    def _scratch(self, wound_width: float) -> None:
        if wound_width and wound_width > 0:
            width = min(float(wound_width), 0.85 * self.width)
            self.create_wound("rectangle", (self.width // 2, self.height // 2), (width, self.height), jagged=0.5)

    def reset_sample(self, seed_override=None) -> None:
        """Restore the settled sheet and cut the configured scratch again."""
        self._sheet = copy.deepcopy(self._sheet_start)
        self._sheet.version = -1
        self._churn = Churn(self.seed)
        self._dish = Dish(self.width, self.height, self.seed)
        # Forget all cells that were listed since the sheet settled
        self._cell_slot = self._slot_start.copy()
        n = len(self._cell_slot)
        for name in _PER_CELL:
            a = getattr(self, name, None)
            if isinstance(a, np.ndarray) and len(a) == self.n_cells:
                setattr(self, name, a[:n].copy())
        self.n_cells = n
        self._gone = ~self._alive_start
        self._alive_seen = self._alive_start.copy()
        self.alive[:] = self._alive_start
        self.apoptosis_stage[:] = 0
        self.wound_region = self._wound_mask = self._wound_phantoms = self._wound_phantom_weights = None
        self._wound_sparse_debris = []
        self._slm_ablation_events = []
        self._last_slm_ablation_time = self._last_slm_ablation_result = None
        self._nothing_ablated()
        self._debris_rng = np.random.default_rng(int(self.seed) + 48271)
        self._wound_rng = np.random.default_rng(int(self.seed) + 4242)
        self._recompute_tissue()
        kw = getattr(self, "_wound_init_kwargs", None) or {}
        if not kw.get("confluent", False):
            self._scratch(float(kw.get("wound_width", 120.0)))

    def on_mount(self, rig) -> None:
        """Cut a scratch if the sample is mounted unwounded (unless configured confluent)."""
        kw = getattr(self, "_wound_init_kwargs", None) or {}
        if not kw.get("confluent", False) and self.wound_region is None:
            self.initialize_wound(wound_width=float(kw.get("wound_width", 120.0)), equilibrate_steps=5)

    # ── Rendering ─────────────────────────────────────────────────────────

    def _render_full_tissue(self) -> None:
        """Images are drawn on demand for the current field of view only."""
        self._invalidate_render_cache()

    def _invalidate_render_cache(self) -> None:
        super()._invalidate_render_cache()
        self._layers_cache = None

    def _view(self) -> tuple[float, float, float, int, int]:
        """World origin, scale and shape of the current field of view."""
        w, h = int(self.viewport_width), int(self.viewport_height)
        fov = self._FOV_MAP.get(self.current_objectiv, min(512, self.width))
        cx = int(self.camera_offset[0] + self._drift_accumulator[0]) + w // 2
        cy = int(self.camera_offset[1] + self._drift_accumulator[1]) + h // 2
        x0 = max(0.0, min(cx - 0.5 * fov, float(self.width - fov)))
        y0 = max(0.0, min(cy - 0.5 * fov, float(self.height - fov)))
        return x0, y0, w / float(fov), h, w

    def _augment_transmitted_fields_full(self, opd, absorb, scatter, tx_scale, ox=0.0, oy=0.0) -> None:
        """Add floating and attached debris to the transmitted-light fields."""
        if self._wound_sparse_debris:
            out = np.zeros((3, *opd.shape), np.float32)
            db.add_debris(self._wound_sparse_debris, out, ox, oy, float(tx_scale), self._focus())
            opd += out[0]
            absorb += out[1]
            scatter += out[2]

    def _focus(self) -> float:
        """Signed distance (um) of the focal plane from the mid-plane of the sheet."""
        return float(self.focal_plane - self.tissue_z)

    def _scene(self) -> rd.Scene:
        """The current field of view, shared by all channels."""
        view = self._view()
        key = (view, self._focus(), self._sheet.version)
        if self._layers_cache is None or self._layers_cache[0] != key:
            ox, oy, scale, h, w = view
            self._layers_cache = (key, rd.Scene(self._sheet, self._churn, self._marks(), ox, oy, scale, h, w, self._focus()), {})
        return self._layers_cache[1]

    def _transmitted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Optical path, absorption and scatter of the whole sample in view."""
        scene, done = self._scene(), self._layers_cache[2]
        if "light" not in done:
            out = scene.light().copy()
            self._dish.draw(out, scene.covered(), scene.ox, scene.oy, scene.scale, scene.focus)
            self._augment_transmitted_fields_full(*out, scene.scale, scene.ox, scene.oy)
            done["light"] = out
        return done["light"]

    def _phase_image(self) -> np.ndarray:
        scale = self._view()[2]
        blur = 0.50 + 0.30 * math.sqrt(scale)
        rel = rd.phase_contrast(*self._transmitted(), scale, blur)
        rel *= self._shading(0, rel.shape)
        img = np.float32(PHASE_LEVEL) * (np.float32(1.0) + np.float32(PHASE_CONTRAST) * (rel - np.float32(1.0)))
        # Refractile cells are many times brighter than the field; the camera curve compresses them
        over = np.maximum(img - np.float32(SHOULDER), np.float32(0.0))
        img += over / (np.float32(1.0) + over * np.float32(1.0 / HEADROOM)) - over
        # ... and stray light keeps the shadows from getting black
        under = np.maximum(np.float32(TOE) - img, np.float32(0.0))
        return img + under - under / (np.float32(1.0) + under * np.float32(1.0 / FOOTROOM))

    def _fluo_image(self, mode: int) -> np.ndarray:
        """Photon signal of DAPI (1) or E-cadherin (2) without camera offset."""
        ox, oy, scale, h, w = self._view()
        scene = self._scene()
        if mode == 1:
            sig = np.float32(DAPI_GAIN) * scene.dna()
            if self._wound_sparse_debris:
                extra = np.zeros((1, h, w), np.float32)
                db.add_debris_dna(self._wound_sparse_debris, extra, ox, oy, scale, self._focus())
                sig += extra[0]
        else:
            sig = np.float32(ECAD_GAIN) * scene.junctions()
        sig += np.float32(HAZE) * fast_blur(sig, 9.0 * math.sqrt(scale))
        sig *= self._shading(mode, sig.shape)
        return sig

    def _shading(self, mode: int, shape: tuple[int, int]) -> np.ndarray:
        """Uneven illumination and dust on the optics; both stay put when the stage moves."""
        fluo, obj = int(mode > 0), int(self.current_objectiv)
        key = (fluo, obj, shape)
        if key not in self._shading_maps:
            seed = int(self.seed) + 17 * fluo
            self._shading_maps[key] = light_field(shape, seed, (0.13, 0.20)[fluo]) * dust_map(shape, int(self.seed), 0 if fluo else obj)
        return self._shading_maps[key]

    def _render_for_mode(self, mode: int) -> np.ndarray:
        self._viewport_direct = mode in (0, 1, 2)
        if not self._viewport_direct:       # optional extra channels use the generic renderer
            return super()._render_for_mode(mode)
        if self.stage_drift_rate > 0 or self.stage_drift_noise > 0:
            self._apply_stage_drift()
        if mode == 0:
            img = self._phase_image()
        else:
            self._pipeline[mode].psf_sigma = _PSF[mode].get(int(self.current_objectiv), 0.8)
            img = self._fluo_image(mode) + np.float32(FLUO_FLOOR)
            # The optical blur that follows averages the noise: scale it up so that enough is left
            img += np.float32(max(1.0, 3.5 * self._pipeline[mode].psf_sigma)) * self._dither(img.shape)
        return cv2.convertScaleAbs(np.maximum(img, 0.0, out=img))

    @staticmethod
    @lru_cache(maxsize=4)
    def _dither(shape: tuple[int, int]) -> np.ndarray:
        """Fixed sub-level noise; hides contour lines that 8-bit rounding leaves in dim gradients."""
        return np.random.default_rng(0).uniform(-0.5, 0.5, shape).astype(np.float32)

    def _brightness_scale_for_active_fluorophore(self) -> float:
        return super()._brightness_scale_for_active_fluorophore() * (DAPI_STAIN if self.mode == 1 else 1.0)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full if self._viewport_direct else super()._crop_fov(full)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        if mode_id not in (1, 2):
            return super()._render_raw_fluo_channel(mode_id)
        return cv2.GaussianBlur(self._fluo_image(mode_id), (0, 0), _PSF[mode_id].get(int(self.current_objectiv), 0.8))

    def _render_transmitted_fields(self) -> OpticalPathField:
        opd, absorb, scatter = self._transmitted()
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=self._view()[2])

    def _build_transmitted_fields_full(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Transmitted-light fields of the whole world at one sample per world px."""
        out = rd.Scene(self._sheet, self._churn, self._marks(), 0.0, 0.0, 1.0, self.height, self.width, self._focus()).light().copy()
        self._augment_transmitted_fields_full(*out, 1)
        return out[0], out[1], out[2], 1
