"""State of the monolayer: particles, cell shapes, homeostasis and view assembly."""

from __future__ import annotations

import math

import numpy as np

from virtual_microscope.backends.cleavage_furrow import sheet as sh
from virtual_microscope.backends.cleavage_furrow.organelles import Organelles, StressFibres
from virtual_microscope.backends.cleavage_furrow.tissue import (
    BINUCLEATE,
    BULGE_DECAY,
    BULGE_YOUNG,
    CELL,
    CLEFT,
    CORPSE,
    DAUGHTER_SIZE,
    DIVIDING,
    DRIFT_SD,
    DRIFT_TAU,
    EXTRUDE_DUR,
    FREE,
    GROWTH_DUR,
    MOTHER_ROUGHNESS,
    N_EXT,
    NUC_SD,
    PEEL_GAP,
    PEEL_HOLD,
    PEEL_IN,
    PEEL_OUT,
    PEEL_SKIRT,
    R_MATURE,
    REACH,
    RESERVED,
    RUFFLE_TAU,
    SHAPE_SD,
    SHAPE_TAU,
    SPIN_SD,
    SPIN_TAU,
    _smooth,
    _sway,
    relax_particles,
)
from virtual_microscope.backends.cleavage_furrow.texture import TILE_WORLD

REACH_SPEED = 2.5       # px / step at which the contents of a cell can follow its border


class Tissue:
    """Particle state, per-cell appearance and homeostasis of the monolayer."""

    PAD = 70.0  # tissue continues this far outside the imaged world

    def __init__(self, world_size: int, slot_xy: np.ndarray, slot_r: np.ndarray, seed: int):
        self.rng = np.random.default_rng(int(seed) * 7919 + 4242)
        self.world = float(world_size)
        n_slots = len(slot_r)
        side = self.world + 2.0 * self.PAD
        r_new: list[float] = []
        area = float(np.pi * np.sum(slot_r ** 2))
        while area < 1.02 * side * side:
            r = self._mature_radius()
            r_new.append(r)
            area += math.pi * r * r
        n0 = n_slots + len(r_new)
        self.n_target = n0
        cap = n0 + 4 * n_slots + 32
        self.cap = cap

        self.state = np.zeros(cap, np.int8)
        for name in ("x", "y", "vx", "vy", "r_flat", "r", "r_mit", "mh", "lift", "age", "extrude",
                     "crowd", "nuc_vis", "rot", "long_axis", "stretch", "rank"):
            setattr(self, name, np.zeros(cap, np.float64))
        self.nuc_axes = np.zeros((cap, 2))
        self.nuc_off = np.zeros((cap, 2))
        self.twin = np.zeros((cap, 3))                 # second nucleus: angle, distance, size (0: none)
        self.tex_off = np.zeros((cap, 2))
        self.myosin = np.ones(cap)
        # Fluctuating quantities (unit variance), driven by their own random stream
        self.noise = np.random.default_rng(int(seed) * 104729 + 17)

        def _unit(*shape):
            return self.noise.standard_normal((cap, *shape), dtype=np.float32)
        self.shape = _unit(8)                          # outline harmonics
        self.nuc_drift = _unit(2)
        self.nuc_spin = _unit()
        self.roughness = np.full(cap, MOTHER_ROUGHNESS)
        # Both lobes start with the mother's outline and end with those of the daughters
        self.lobe_kids = np.zeros((cap, 2), np.int64)
        self.lobe_mix = np.zeros(cap)
        self.reach = np.zeros((cap, N_EXT), np.float32)  # distance to the border, all around
        self.tracked = np.zeros(cap, bool)
        self.nuc_form = np.clip(_unit(8), -1.8, 1.8)   # permanent dents of the nuclear envelope ...
        self.nuc_wave = _unit(8)                       # ... and its slow undulation
        # Their (normalised) rates of change
        self.shape_v, self.nuc_drift_v, self.nuc_spin_v, self.nuc_wave_v = _unit(8), _unit(2), _unit(), _unit(8)
        self.sister = np.full(cap, -1)
        self.since = np.full(cap, 1e3)                 # steps since separation from the sister
        self.tele = np.full(cap, 1e3)                  # steps since the anaphase that made the nucleus
        # Lobe geometry of DIVIDING cells: axis (2), half distance, lobe radii (2), axial shift
        self.lobes = np.zeros((cap, 6))
        self.total_extrusions = 0
        self.shed: list[int] = []                      # cells that left the layer in the last step
        self.organelles = Organelles(cap, seed)
        self.fibres = StressFibres(cap, seed)

        n = n_slots
        self.x[:n], self.y[:n] = slot_xy[:, 0], slot_xy[:, 1]
        self.r_flat[:n] = slot_r
        # Fill the space between the cycling cells by best-candidate sampling; large cells
        # claim more room than small ones
        pts = [(*p, r) for p, r in zip(slot_xy, slot_r)]
        for k, r in enumerate(r_new):
            c = self.rng.uniform(-self.PAD, self.world + self.PAD, (24, 2))
            q = np.asarray(pts) if pts else np.array([[-1e4, -1e4, 0.0]])
            d = np.min(np.hypot(c[:, None, 0] - q[None, :, 0], c[:, None, 1] - q[None, :, 1]) - q[None, :, 2], axis=1)
            best = c[int(np.argmax(d))]
            pts.append((float(best[0]), float(best[1]), r))
            self.x[n + k], self.y[n + k] = best
            self.r_flat[n + k] = r
        for i in range(n0):
            self.state[i] = CELL
            self.age[i] = GROWTH_DUR + self.rng.uniform(0.0, 200.0)
            self.new_appearance(i)
            if i >= n_slots and self.rng.random() < BINUCLEATE:
                self.twin[i] = self.rng.uniform(0.0, 2.0 * math.pi), 1.0, self.rng.uniform(0.80, 1.0)
        self.nuc_vis[:] = 1.0

    def _mature_radius(self) -> float:
        """Cells of a layer differ several-fold in area."""
        return float(np.clip(self.rng.lognormal(math.log(0.96 * R_MATURE), 0.20), 23.0, 54.0))

    # ── Appearance ──

    def new_appearance(self, i: int) -> None:
        """Draw the long axis, nucleus and organelles; lengths are relative to cell size."""
        rng = self.rng
        self.long_axis[i] = rng.uniform(0.0, math.pi)
        self.stretch[i] = 0.55 * rng.beta(1.3, 1.6)
        # Nuclei are aligned with the cell, but only loosely
        self.rot[i] = self.long_axis[i] + rng.normal(0.0, 0.45)
        rx = np.clip(rng.lognormal(math.log(0.385), 0.12), 0.29, 0.52)
        self.nuc_axes[i] = rx, rx * rng.uniform(0.62, 0.95)
        a, q = rng.uniform(0.0, 2.0 * math.pi), rng.beta(1.6, 1.4)
        self.nuc_off[i] = q * math.cos(a), q * math.sin(a)
        self.twin[i] = 0.0
        self.rank[i] = rng.uniform(0.0, 1.0)
        self.tex_off[i] = rng.uniform(0.0, 1.0, 2)
        self.myosin[i] = np.clip(np.exp(rng.normal(0.0, 0.34)), 0.45, 2.1)
        self.organelles.fill(i)

    def allocate(self) -> int:
        """Return a free slot (evicting the furthest-extruded cell if ever exhausted)."""
        free = np.flatnonzero(self.state == FREE)
        i = int(free[0]) if len(free) else int(np.argmax(np.where(self.state == CELL, self.extrude, -1.0)))
        self.state[i] = RESERVED
        for a in (self.vx, self.vy, self.mh, self.lift, self.age, self.extrude, self.crowd):
            a[i] = 0.0
        self.nuc_vis[i] = 1.0
        self.roughness[i] = 1.0
        self.sister[i] = -1
        self.since[i] = 1e3
        self.tele[i] = 0.0
        self.nuc_form[i] = np.clip(self.noise.standard_normal(8), -1.8, 1.8)
        self.new_appearance(i)
        return i

    def separate(self, a: int, b: int) -> None:
        """Start the active separation of two sister cells."""
        self.sister[a], self.sister[b] = b, a
        self.since[[a, b]] = 0.0

    def peel(self) -> np.ndarray:
        """Detachment of every cell from its sister: 0 (ordinary junction) .. 1 (repelled)."""
        sis = self.sister
        ok = (sis >= 0) & (self.state == CELL) & (self.state[sis] == CELL) & (self.sister[sis] == np.arange(self.cap))
        return ok * _smooth(self.since / PEEL_IN) * (1.0 - _smooth((self.since - PEEL_HOLD) / PEEL_OUT))

    def nuclear_outline(self, ids) -> np.ndarray:
        # Mostly oval and bean-like deviations; strong higher harmonics would look angular
        order = np.array([1.0, 1.0, 0.85, 0.85, 0.4, 0.4, 0.3, 0.3])
        return (NUC_SD * order * (self.nuc_form[ids] + 0.35 * self.nuc_wave[ids])).astype(np.float32)

    def reformed(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """(visibility, size) of nuclei that rebuild their envelope and swell after anaphase."""
        t = self.tele[ids]
        return _smooth((t - 27.0) / 26.0), 0.60 + 0.40 * _smooth((t - 32.0) / 95.0)

    def size(self) -> np.ndarray:
        """Cell-cycle growth: radius relative to the mature flat radius."""
        return DAUGHTER_SIZE + (1.0 - DAUGHTER_SIZE) * _smooth(self.age / GROWTH_DUR)

    # ── Dynamics ──

    def _fluctuate(self, dt: float) -> None:
        """Random, but smooth motion of outlines, nuclei and organelles."""
        rng = self.noise
        _sway(self.shape, self.shape_v, SHAPE_TAU, dt, rng)
        _sway(self.nuc_drift, self.nuc_drift_v, DRIFT_TAU, dt, rng)
        _sway(self.nuc_wave, self.nuc_wave_v, 0.7 * SHAPE_TAU, dt, rng)
        _sway(self.nuc_spin, self.nuc_spin_v, SPIN_TAU, dt, rng)
        self.rot += SPIN_SD * self.nuc_spin * dt
        flat = (self.state == CELL) & (self.mh == 0.0)
        self.roughness[flat] += (MOTHER_ROUGHNESS - self.roughness[flat]) * (1.0 - math.exp(-dt / 20.0))
        live = np.flatnonzero(self.state != FREE)
        r = self.r_flat[live] * self.size()[live]
        busy = np.zeros(self.cap)
        busy[:] = np.where(self.state == CELL, self.lift, 1.0)
        length = np.full(self.cap, 20.0)
        length[live] = r * (1.0 - self.nuc_axes[live, 0])
        self.organelles.step(dt, live, busy, length)

    def outline(self, ids) -> np.ndarray:
        """Relative outline harmonics of fully raised cells."""
        return self.shape[ids] * (SHAPE_SD * self.roughness[ids][..., None])

    def lobe_outlines(self, c: int) -> np.ndarray:
        """Outline harmonics of both lobes of dividing cell ``c``."""
        mix = self.lobe_mix[c]
        return ((1.0 - mix) * self.outline(np.array([c, c])) + mix * self.outline(self.lobe_kids[c])).astype(np.float32)

    def _update_radii(self) -> None:
        s = _smooth(self.extrude)
        flat = self.r_flat * self.size() * (1.0 - s)
        self.r[:] = (1.0 - self.mh) * flat + self.mh * self.r_mit
        ext = self.extrude > 0.0
        self.r[ext] = flat[ext]

    def _particles(self):
        """Mechanical particles: one per cell, two linked ones per dividing cell."""
        single = np.flatnonzero(self.state == CELL)
        div = np.flatnonzero(self.state == DIVIDING)
        ax, ay, d, r1, r2, shift = self.lobes[div].T
        parent = np.concatenate([single, np.repeat(div, 2)])
        sgn = np.tile([-1.0, 1.0], len(div))
        px = self.x[parent].copy()
        py = self.y[parent].copy()
        pr = self.r[parent].copy()
        k = len(single)
        off = np.repeat(shift, 2) + sgn * np.repeat(d, 2)
        px[k:] += off * np.repeat(ax, 2)
        py[k:] += off * np.repeat(ay, 2)
        pr[k:] = np.column_stack([r1, r2]).ravel()
        weight = np.ones(len(parent))
        weight[k:] = np.repeat(0.5 + 0.5 * np.clip(d / np.maximum(0.9 * r1, 1e-6), 0.0, 1.0), 2)
        return parent, px, py, pr, weight, k

    def relax(self, n_iter: int, mu: float) -> None:
        self._update_radii()
        parent, px, py, pr, weight, k = self._particles()
        if len(px) == 0:
            return
        x_old, y_old = px.copy(), py.copy()
        crowd = np.zeros(len(px))
        lo, hi = -self.PAD, self.world + self.PAD
        # Freshly separated daughters gain traction only as they respread
        respreading = (self.state[parent] == CELL) & (self.age[parent] < 1.0)
        mobility = np.where(respreading, 1.0 - 0.85 * self.mh[parent], 1.0)
        where = np.full(self.cap + 1, -1)
        where[parent[:k]] = np.arange(k)
        peel = self.peel()[parent]
        sister = np.where(peel > 0.0, where[self.sister[parent]], -1)
        tall = np.where(np.arange(len(px)) < k, self.lift[parent], 1.0)
        relax_particles(px, py, pr, weight, mobility, tall, parent, sister, peel, int(n_iter), float(mu), lo, lo, hi, hi, crowd)
        # Linked lobes share one displacement, so plain assignment is correct
        self.x[parent] += px - x_old
        self.y[parent] += py - y_old
        self.crowd[parent] = crowd / np.maximum(pr, 1.0)

    def step(self, dt: float, dt_growth: float, protected: np.ndarray) -> None:
        """Advance growth, extrusion, motility and mechanics.

        ``protected`` lists cells that may not be extruded (the cycling pool).
        """
        self.shed = []
        if dt <= 0.0:
            return
        self._fluctuate(dt)
        self.since += dt_growth
        self.tele += dt_growth
        cells = self.state == CELL
        self.age[cells & (self.mh < 0.5)] += dt_growth

        out = cells & (self.extrude > 0.0)
        self.extrude[out] += dt_growth / EXTRUDE_DUR
        gone = out & (self.extrude >= 1.0)
        self.state[gone] = FREE
        self.shed = np.flatnonzero(gone).tolist()
        self.total_extrusions += int(gone.sum())
        out &= ~gone
        s = _smooth(self.extrude[out])
        self.mh[out] = 0.75 * s
        self.lift[out] = _smooth(self.extrude[out] / 0.62)
        self.r_mit[out] = CORPSE * self.r_flat[out] * self.size()[out]
        self.nuc_vis[out] = 1.0 - _smooth(self.extrude[out] / 0.8)

        # Homeostasis: squeeze out the most compressed quiescent cells
        staying = (self.state == CELL) & (self.extrude == 0.0)
        surplus = int(staying.sum() + np.sum(self.state == DIVIDING)) - self.n_target
        if surplus > 0:
            ok = staying & (self.age >= GROWTH_DUR) & (self.mh == 0.0)
            ok[protected] = False
            # A cell squeezed by a rounding neighbour is only transiently crowded
            for j in np.flatnonzero((self.mh > 0.0) | (self.state == DIVIDING)):
                if self.state[j] in (CELL, DIVIDING):
                    ok &= np.hypot(self.x - self.x[j], self.y - self.y[j]) > 85.0
            cand = np.flatnonzero(ok)
            if len(cand):
                order = cand[np.argsort(-self.crowd[cand])]
                self.extrude[order[:surplus]] = 1e-3

        # Weak persistent motility keeps junctions alive
        n = self.cap
        a = math.exp(-0.06 * dt)
        kick = 0.032 * math.sqrt(max(0.0, 1.0 - a * a))
        self.vx = a * self.vx + kick * self.rng.standard_normal(n)
        self.vy = a * self.vy + kick * self.rng.standard_normal(n)
        live = cells & (self.mh < 0.5)
        self.x[live] += self.vx[live] * dt
        self.y[live] += self.vy[live] * dt

        n_iter = int(np.clip(math.ceil(dt), 1, 6))
        self.relax(n_iter, min(0.14, 0.07 * dt / n_iter))
        self._track_reach(max(dt, dt_growth))
        self.fibres.step(dt, self.state == CELL, self.x, self.y, self.r_flat * self.size(), self.long_axis)

    # ── View assembly ──

    def half_length(self, ids) -> np.ndarray:
        """Half length of the segment a flat cell is stretched along; round cells have none."""
        spread = (1.0 - self.peel()[ids]) * (1.0 - self.mh[ids]) ** 2 * (1.0 - _smooth(self.extrude[ids]))
        return self.stretch[ids] * self.r[ids] * spread

    def _footprints(self, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, ...]:
        """``(ids, lobe, side, half, c, shape)``: parameters of all footprints in a rectangle."""
        parent, px, py, pr, _, k = self._particles()
        m = 105.0
        vis = np.flatnonzero((px > x0 - m) & (px < x1 + m) & (py > y0 - m) & (py < y1 + m))
        ids = parent[vis]
        lobe = vis >= k
        px, py, r = px[vis], py[vis], pr[vis]
        mh = np.where(lobe, 1.0, self.mh[ids])
        small = np.clip(r / 15.0, 0.0, 1.0)
        half = np.where(lobe, 0.0, self.half_length(ids))

        young = BULGE_YOUNG * np.exp(-self.age[ids] / BULGE_DECAY) * np.where(lobe, 0.0, 1.0)
        shape = self.outline(ids)
        side = (vis - k) % 2  # lobes are stored in (-, +) pairs
        for j in np.flatnonzero(lobe):
            shape[j] = self.lobe_outlines(int(ids[j]))[side[j]]
        ruffle = np.where(lobe, 0.0, 0.8 * np.exp(-self.since[ids] / RUFFLE_TAU))
        shape = (shape * ((1.0 - (1.0 - mh) * (1.0 - ruffle)) * small)[:, None]).astype(np.float32)

        c = np.zeros((len(ids), sh.N_COL), np.float32)
        c[:, sh.PX], c[:, sh.PY], c[:, sh.HALF] = px, py, half
        c[:, sh.UX], c[:, sh.UY] = np.cos(self.long_axis[ids]), np.sin(self.long_axis[ids])
        # The footprint of a leaving cell closes before the cell is gone, and in the end it no
        # longer keeps its neighbours away either
        leave = np.where(lobe, 0.0, self.extrude[ids])
        closing = 11.0 * _smooth((leave - 0.5) / 0.45) + 70.0 * _smooth((leave - 0.65) / 0.33)
        c[:, sh.W] = r + CLEFT * mh * small - 0.64 * half - closing
        c[:, sh.R] = r
        c[:, sh.CUT] = r + REACH * (1.0 - mh) * small - 0.5 * half
        c[:, sh.MH] = mh
        c[:, sh.BULGE] = 1.0 - (1.0 - mh) * (1.0 - young)
        c[:, sh.WOB] = r * np.sum(np.hypot(shape[:, ::2], shape[:, 1::2]), axis=1)
        c[:, sh.RANK] = self.rank[ids]
        c[:, sh.LOBE] = lobe

        # Trailing edge of cells that are peeling off their sister
        peel = np.where(lobe, 0.0, self.peel()[ids])
        sis = self.sister[ids]
        sdx, sdy = self.x[sis] - px, self.y[sis] - py
        dist = np.hypot(sdx, sdy) + 1e-6
        sdx, sdy = sdx / dist, sdy / dist
        face = np.clip(0.5 * (dist - PEEL_GAP), 0.6 * r, 1.05 * r + PEEL_SKIRT) - PEEL_SKIRT
        c[:, sh.PEEL], c[:, sh.SDX], c[:, sh.SDY], c[:, sh.FACE] = peel, sdx, sdy, face

        return ids, lobe, side, half, c, shape

    def _reach_now(self, c: np.ndarray, todo: np.ndarray) -> np.ndarray:
        """Distance from the centres to the borders of the footprints ``todo``, all around."""
        ext = sh.territory_radii(c, todo, N_EXT)
        th = 2.0 * math.pi * np.arange(N_EXT) / N_EXT
        f = np.clip((np.cos(th) * c[:, sh.SDX, None] + np.sin(th) * c[:, sh.SDY, None]) / 0.8, 0.0, 1.0)
        f = f * f * (3.0 - 2.0 * f) * c[:, sh.PEEL, None]
        cut = c[:, sh.CUT]
        return np.minimum(ext, cut[:, None] - f * np.maximum(cut - c[:, sh.FACE] - PEEL_SKIRT, 0.0)[:, None])

    def _track_reach(self, dt: float) -> None:
        """Let the reach of every flat cell follow its borders at a limited speed.

        Nucleus and organelles are laid out inside this reach.  A border can jump along a ray
        that grazes a neighbour's corner; the contents of the cell must not jump with it.
        """
        m = self.world + 2.0 * self.PAD
        ids, lobe, _, _, c, _ = self._footprints(-m, -m, 2.0 * m, 2.0 * m)
        ids, now = ids[~lobe], self._reach_now(c, ~lobe)[~lobe]
        old = np.where(self.tracked[ids, None], self.reach[ids], now)
        self.tracked[:] = False
        self.tracked[ids] = True
        self.reach[ids] = old + np.clip(now - old, -REACH_SPEED * dt, REACH_SPEED * dt)

    def table(self, x0: float, y0: float, x1: float, y1: float) -> dict:
        """Parameter table (:mod:`.sheet` columns) and outlines of all cells in a rectangle."""
        ids, lobe, side, half, c, shape = self._footprints(x0, y0, x1, y1)
        px, py, r, mh = c[:, sh.PX], c[:, sh.PY], c[:, sh.R], c[:, sh.MH]
        known = self.tracked[ids] & ~lobe
        ext = self.reach[ids]
        if not known.all():
            ext[~known] = self._reach_now(c, ~known)[~known]
        th = 2.0 * math.pi * np.arange(N_EXT) / N_EXT
        area = 0.5 * np.sum(ext ** 2, axis=1) * (2.0 * math.pi / N_EXT) + 1e-3
        sx = np.sum(ext ** 3 * np.cos(th), axis=1) / (1.5 * np.sum(ext ** 2, axis=1) + 1e-6)
        sy = np.sum(ext ** 3 * np.sin(th), axis=1) / (1.5 * np.sum(ext ** 2, axis=1) + 1e-6)
        size = self.size()[ids]
        r_ref = self.r_flat[ids] * size
        # Constant volume: a squeezed cell gets taller, a stretched one thinner
        c[:, sh.HV] = np.clip(np.pi * r_ref ** 2 / area, 0.72, 1.6)

        # Nucleus: anywhere in the cell where it fits, not pinned to the centre
        soft = 1.0 - mh
        vis_n, grown = self.reformed(ids)
        nrx = self.nuc_axes[ids, 0] * r_ref * grown * (1.0 - 0.45 * _smooth(self.extrude[ids]))
        nry = nrx * self.nuc_axes[ids, 1] / self.nuc_axes[ids, 0]
        inner = ext.min(axis=1)
        fit = np.where(lobe, 1.0, np.clip(inner / (1.2 * nrx), 0.55, 1.0) * soft + mh)
        nrx, nry = np.maximum(nrx * fit, 1.0), np.maximum(nry * fit, 1.0)
        room = 0.95 * np.maximum(inner + 0.35 * half - nrx - 2.0, 0.0)
        ox = soft * (0.7 * sx + self.nuc_off[ids, 0] * room + DRIFT_SD * self.nuc_drift[ids, 0] * r_ref)
        oy = soft * (0.7 * sy + self.nuc_off[ids, 1] * room + DRIFT_SD * self.nuc_drift[ids, 1] * r_ref)
        about = np.empty_like(ext)
        sh.radii_about(ext, ox.astype(np.float32), oy.astype(np.float32), about)
        c[:, sh.NX], c[:, sh.NY] = px + ox, py + oy
        return {
            "ids": ids, "lobe": lobe, "side": np.where(lobe, 2.0 * side - 1.0, 0.0), "c": c, "shape": shape,
            "ext": ext, "about": about, "nx": px + ox, "ny": py + oy, "nrx": nrx, "nry": nry,
            "nvis": self.nuc_vis[ids] * vis_n, "r_ref": r_ref,
        }

    def nuclei(self, v: dict, gid_of) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nucleus table, envelope harmonics and nucleoli of the cells in view ``v``."""
        ids, single = v["ids"], np.flatnonzero(~v["lobe"])
        rows = [single]
        twins = single[self.twin[ids[single], 2] > 0.0]
        rows.append(twins)
        k = np.concatenate(rows)
        i = ids[k]
        n = np.zeros((len(k), sh.N_NCOL), np.float32)
        second = np.arange(len(k)) >= len(single)
        # Two nuclei of one cell lie side by side and share its cytoplasm
        tw = self.twin[i]
        apart = np.where(tw[:, 2] > 0.0, 0.62 * (v["nrx"][k] + v["nry"][k]) * 0.62, 0.0) * np.where(second, 1.0, -1.0)
        size = np.where(tw[:, 2] > 0.0, 0.72, 1.0) * np.where(second, tw[:, 2], 1.0)
        rot = self.rot[i] + np.where(second, 0.9, 0.0)
        n[:, sh.N_X] = v["nx"][k] + apart * np.cos(tw[:, 0])
        n[:, sh.N_Y] = v["ny"][k] + apart * np.sin(tw[:, 0])
        n[:, sh.N_C], n[:, sh.N_S] = np.cos(rot), np.sin(rot)
        n[:, sh.N_RX], n[:, sh.N_RY] = v["nrx"][k] * size, v["nry"][k] * size
        n[:, sh.N_VIS] = v["nvis"][k]
        n[:, sh.N_GID] = gid_of[k]
        n[:, sh.N_SEED] = 211.0 * self.tex_off[i, 0] + np.where(second, 57.0, 0.0)
        form = self.nuclear_outline(i)
        form[second] = -form[second]
        nucl = self.organelles.nucleolus_pose(i)
        nucl[second, :, :2] = -nucl[second][:, :, 1::-1]
        return n, form, nucl

    @property
    def tile_shift(self) -> float:
        """World length of one texture period (units of ``tex_off``)."""
        return float(TILE_WORLD)
