"""A field of starving amoebae: lawn, waves, streams, mounds, slugs and newcomers.

:mod:`amoebae` moves single cells.  This module looks after what only exists for
the group: where a mound is, which way it rotates, when it turns into a slug, and
the exchange of cells with the rest of the dish.

The visible field is a window in a larger dish.  Cells also live in a strip
around it (``margin``); a slug that leaves the window is replaced by amoebae that
wander in from outside, so the story never ends: lawn → waves → streams → mound →
slug → fresh amoebae → next aggregation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from virtual_microscope.backends.dictyostelium import amoebae as am
from virtual_microscope.backends.dictyostelium.amoebae import K, NP

H_MAX = 0.1          # longest mechanical sub-step (sim-s)

# Slug outline along the body (0 = tip, 1 = tail) relative to its half width: a
# nipple-like tip, a swollen front, a thinning tail.  Cells are spread so that
# every cross-section is packed equally.
_SLUG_Q = np.linspace(0.0, 1.0, 101)
_SLUG_W = ((0.36 + 0.64 * np.sin(0.5 * np.pi * np.clip(_SLUG_Q / 0.34, 0, 1)) ** 1.4)
           * (1.0 - 0.34 * np.clip((_SLUG_Q - 0.4) / 0.6, 0, 1) ** 1.6))
_SLUG_CDF = np.concatenate([[0.0], np.cumsum(0.5 * (_SLUG_W[1:] ** 2 + _SLUG_W[:-1] ** 2))])
_SLUG_FILL = float(_SLUG_CDF[-1] / (len(_SLUG_Q) - 1))   # volume relative to a cylinder
_SLUG_CDF /= _SLUG_CDF[-1]
_BIN = 8.0           # bin of the cell-density map used to find mounds (µm)
_CELL_VOLUME = 268.0 # µm³ of a cell with a 4 µm radius


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@dataclass
class Aggregate:
    """One mound or slug (a group of cells, not a drawn object)."""

    uid: int
    x: float
    y: float
    n: int = 0
    age: float = 0.0
    spin: float = 0.0          # direction of rotation, follows the cells
    phase: str = "mound"       # "mound" → "slug"
    ripe: float = 40.0         # age at which the tip forms
    radius: float = 20.0
    growth: float = 0.0        # cells arriving per second (smoothed)
    stays: bool = False        # never migrates, only raises a tip
    aspect: float = 9.0        # slender or stout slug
    rise: float = 0.0          # 0..1 height of the tip on top of the mound
    # the smooth dome around the cells of a mound
    mx: float = 0.0
    my: float = 0.0
    shape: np.ndarray | None = None  # xx, xy, yy of the footprint ellipse (um^2)
    volume: float = 0.0
    dome: float = 0.0          # 0..1 heap of cells -> closed tissue
    left: float = 1.0          # share of the mound not yet drawn into the slug
    turn: float = 0.0          # how far the mound has rotated
    axis: np.ndarray | None = None   # direction in which the mound stretches into a slug
    # slug only
    heading: float = 0.0
    wander: np.ndarray = field(default_factory=lambda: np.zeros(4))
    path: np.ndarray | None = None   # x, y, distance crawled by the tip
    n_path: int = 0
    length: float = 100.0
    half_width: float = 15.0
    size: float = 0.0          # 0..1 grows with the tip, shrinks when it falls apart
    time: float = 0.0
    tail: float | None = None  # way of the tail, up to here the sheath is laid


class Population:
    """State and dynamics of all amoebae."""

    def __init__(self, *, world: float, n: int, n_pacemakers: int, periods: np.ndarray,
                 rng: np.random.Generator, relay_radius: float, refractory: float,
                 diffusion: float, decay: float, speed: float):
        self.world = float(world)
        self.n = int(n)
        self.rng = rng
        self.margin = 44.0
        self.boundary = None
        self.v0 = float(speed)
        self.t = 0.0

        # cAMP grid covers window + strip
        self.dx = 5.0
        self.origin = -self.margin
        self.span = self.world + 2.0 * self.margin
        m = int(np.ceil(self.span / self.dx))
        self.camp = np.zeros((m, m))
        self._spare = np.zeros((m, m))
        # Sparse lawns still relay: reach grows with the distance between cells
        density = max(self.n, 1) / self.span ** 2
        gap = np.clip(np.sqrt(1.0 / density) / 18.0, 0.8, 2.4)
        self.D = diffusion * (relay_radius / 40.0) ** 2 * gap ** 1.6
        self.decay = decay
        self.release = 2.9 / (density * self.dx ** 2)
        self.t_abs = 0.50 * refractory
        self.t_rel = 0.32 * refractory

        # fine grid of beads (contacts) and coarse grid of rear ends (sensing)
        n = max(self.n, 1)
        self.cell = 8.0
        self.g = int(np.ceil(self.span / self.cell)) + 2
        self._start = np.zeros(self.g * self.g + 1, dtype=np.int64)
        self._idx = np.zeros(n * K, dtype=np.int64)
        self._sorted = np.zeros((n * K, 6))
        self._corr = np.zeros((n * K, 7))
        self._press = np.zeros(n)
        self.sense = 20.0
        self.gs = int(np.ceil(self.span / self.sense)) + 2
        self._head = np.zeros(self.gs * self.gs, dtype=np.int64)
        self._next = np.zeros(n, dtype=np.int64)

        self.C = np.zeros((self.n, am.NC))
        self.B = np.zeros((self.n, K, 3))
        self.P = np.zeros((self.n, NP, am.NPC))
        self.agg = np.full(self.n, -1, dtype=np.int64)   # aggregate of each cell
        self.track = np.arange(self.n, dtype=np.int64)   # identity (new for newcomers)
        self._next_track = self.n
        # place of each cell in a slug: rank along the body, radius, angle
        self.rank = rng.random(self.n)
        self.cross = np.sqrt(rng.random(self.n))
        self.angle = rng.uniform(0, 2 * np.pi, self.n)

        self.aggregates: dict[int, Aggregate] = {}
        self._next_uid = 1
        self._scan = 0.0
        self._drawn_in = np.zeros(self.n)
        self.fading: list[Aggregate] = []
        self._place_lawn()
        self.pacemakers = self._choose_pacemakers(n_pacemakers)
        self.set_periods(periods)

    # ── Seeding ──────────────────────────────────────────────────────────────

    def _new_traits(self, idx: np.ndarray, dev: np.ndarray) -> None:
        """Give cells their individual properties (no two amoebae are alike)."""
        rng, C, m = self.rng, self.C, len(idx)
        C[idx] = 0.0
        C[idx, am.C_R0] = np.clip(rng.normal(3.55, 0.33, m), 2.7, 4.5)
        # a few fused, multinucleate giants, as in every axenic culture
        giant = idx[rng.random(m) < 0.02]
        C[giant, am.C_R0] = rng.uniform(4.5, 5.2, len(giant))
        C[idx, am.C_RAD] = C[idx, am.C_R0]
        C[idx, am.C_LEN] = 1.5
        C[idx, am.C_SPD] = np.clip(rng.normal(1.0, 0.17, m), 0.55, 1.5)
        C[idx, am.C_DEV] = dev
        C[idx, am.C_THR] = np.clip(rng.lognormal(0.0, 0.22, m), 0.6, 1.8)
        C[idx, am.C_TSF] = rng.uniform(5.0, 14.0, m)
        C[idx, am.C_SIDE] = rng.choice([-1.0, 1.0], m)
        C[idx, am.C_NEXT] = rng.uniform(0.0, 1.5, m)
        C[idx, am.C_CLIMB] = rng.uniform(-1.0, 1.0, m)
        C[idx, am.C_DEAD] = rng.random(m) < 0.018
        self.agg[idx] = -1
        self.P[idx] = 0.0

    def _put(self, idx, x, y, angle) -> None:
        C, B = self.C, self.B
        self.P[idx] = 0.0      # pseudopods do not stay behind
        c, s = np.cos(angle), np.sin(angle)
        C[idx, am.C_PX], C[idx, am.C_PY] = c, s
        C[idx, am.C_CX], C[idx, am.C_CY] = x, y
        for k in range(K):
            back = (k - (K - 1) / 2.0) * C[idx, am.C_LEN] / (K - 1)
            B[idx, k, 0] = x - c * back
            B[idx, k, 1] = y - s * back
            B[idx, k, 2] = C[idx, am.C_RAD] * 0.9
        C[idx, am.C_CZ] = B[idx, 0, 2]

    def _place_lawn(self) -> None:
        """Uneven lawn: pipetted cells settle in drifts and leave thin patches."""
        rng, n = self.rng, self.n
        if n == 0:
            return
        coarse = cv2.GaussianBlur(rng.standard_normal((32, 32)).astype(np.float32), (0, 0), 2.6)
        coarse = np.exp(0.28 * coarse / max(float(coarse.std()), 1e-6))
        x = np.empty(0)
        y = np.empty(0)
        while len(x) < n:
            cx = rng.uniform(0, self.span, 4 * n)
            cy = rng.uniform(0, self.span, 4 * n)
            p = coarse[(cy / self.span * 32).astype(int), (cx / self.span * 32).astype(int)]
            ok = rng.random(4 * n) < p / float(coarse.max())
            x = np.concatenate([x, cx[ok]])
            y = np.concatenate([y, cy[ok]])
        idx = np.arange(n)
        self._new_traits(idx, rng.uniform(0.30, 0.65, n))
        self._put(idx, x[:n] + self.origin, y[:n] + self.origin, rng.uniform(0, 2 * np.pi, n))
        self.settle(14)
        # a few seconds of undirected crawling: at t = 0 the sample is alive
        for _ in range(35):
            self._move(0.1)
        self.C[:, am.C_AGE] = 0.0

    def settle(self, rounds: int) -> None:
        """Let overlapping cells push each other apart (no crawling)."""
        for _ in range(rounds):
            self._contacts()
            am.relax(0.1, self.B, self.C, self._corr, self._press, 1.0)
            self._confine()
        self.C[:, [am.C_VX, am.C_VY, am.C_PRESS]] = 0.0
        self.C[:, am.C_AGE] = 0.0

    def _choose_pacemakers(self, m: int) -> np.ndarray:
        """Well separated cells in the inner part of the field start the first waves."""
        m = min(int(m), self.n)
        if m <= 0:
            return np.empty(0, dtype=np.int64)
        x, y = self.C[:, am.C_CX], self.C[:, am.C_CY]
        alive = self.C[:, am.C_DEAD] < 0.5
        lo, hi = 0.16 * self.world, 0.84 * self.world
        pool = np.flatnonzero((x > lo) & (x < hi) & (y > lo) & (y < hi) & alive)
        if len(pool) < m:
            pool = np.arange(self.n)
        chosen = [int(self.rng.choice(pool))]
        while len(chosen) < m:
            d = np.min([np.hypot(x[pool] - x[c], y[pool] - y[c]) for c in chosen], axis=0)
            # one of the far ones, not always the farthest: no regular triangle
            order = pool[np.argsort(d)[::-1]]
            order = [int(c) for c in order[: max(1, len(order) // 7)] if c not in chosen]
            chosen.append(int(self.rng.choice(order)) if order else int(pool[np.argmax(d)]))
        return np.asarray(chosen, dtype=np.int64)

    def set_periods(self, periods: np.ndarray) -> None:
        self.C[:, am.C_PERIOD] = 0.0
        m = len(self.pacemakers)
        if m:
            p = np.asarray(periods, dtype=float)[:m]
            self.C[self.pacemakers, am.C_PERIOD] = p
            self.C[self.pacemakers, am.C_PTIM] = np.linspace(0.8, 0.45 * p.mean(), m)
            self.C[self.pacemakers, am.C_DEV] = 0.6

    # ── Stepping ─────────────────────────────────────────────────────────────

    def _contacts(self) -> None:
        o, g = self.origin - self.cell, self.g
        am.sort_beads(self.B, self.C, o, o, 1.0 / self.cell, g, g, self._start, self._idx, self._sorted)
        am.contacts(self.C, g, g, self._start, self._idx, self._sorted, self._corr, self._press)

    def step(self, dt: float, light: np.ndarray | None = None, light_gain: float = 0.0,
             h_max: float = H_MAX) -> None:
        """Advance by ``dt`` (already temperature-scaled) in short sub-steps."""
        if dt <= 0.0 or self.n == 0:
            return
        m = max(1, int(np.ceil(dt / h_max - 1e-9)))
        h = dt / m
        for _ in range(m):
            self.t += h
            self._illuminate(h, light)
            am.signal_step(h, self.C, self.B, self.camp, self._spare, self.origin, self.origin,
                           1.0 / self.dx, self.D, self.decay, self.release, 0.085, 1.1,
                           self.t_abs, self.t_rel, light_gain * self.release)
            self._scan -= h
            if self._scan <= 0.0:
                self._scan += 0.5
                self._find_aggregates()
            self._guide(h)
            self._move(h)

    def _move(self, h: float) -> None:
        o = self.origin - self.cell
        self._contacts()
        am.sort_cells(self.B, o, o, 1.0 / self.sense, self.gs, self.gs, self._head, self._next)
        am.crawl(h, self.B, self.C, self.P, self.rng.random((self.n, 8)), o, o,
                 1.0 / self.cell, self.g, self.g, self._start, self._sorted, self._idx,
                 1.0 / self.sense, self.gs, self._head, self._next, self.v0)
        am.relax(h, self.B, self.C, self._corr, self._press, 0.9)
        self._confine()

    def _illuminate(self, h: float, light: np.ndarray | None) -> None:
        C = self.C
        if light is None:
            if C[:, am.C_LIGHT].any():
                C[:, am.C_LIGHT] *= np.exp(-h * 1.5)
                C[C[:, am.C_LIGHT] < 1e-3, am.C_LIGHT] = 0.0
            return
        ny, nx = light.shape
        ix = C[:, am.C_CX].astype(int)
        iy = C[:, am.C_CY].astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < nx) & (iy < ny)
        lit = np.zeros(self.n)
        lit[ok] = light[iy[ok], ix[ok]]
        lit[C[:, am.C_DEAD] > 0.5] = 0.0
        C[:, am.C_LIGHT] += (lit - C[:, am.C_LIGHT]) * (1.0 - np.exp(-h * 2.5))

    # ── Edge of the sample ───────────────────────────────────────────────────

    def _confine(self) -> None:
        if self.boundary is not None:
            x, y = self.B[:, :, 0], self.B[:, :, 1]
            sdf, nx, ny = self.boundary.sdf_and_normal(x, y)
            push = np.maximum(sdf + 9.0, 0.0)
            if push.any():
                self.B[:, :, 0] = x - push * nx
                self.B[:, :, 1] = y - push * ny
                hit = push.max(axis=1) > 0
                self._turn_inwards(np.flatnonzero(hit), nx, ny)
            return
        # Open field: cells outside the strip have left; others come in instead
        lo, hi = self.origin, self.origin + self.span
        x, y = self.C[:, am.C_CX], self.C[:, am.C_CY]
        gone = np.flatnonzero((x < lo) | (y < lo) | (x > hi) | (y > hi))
        if len(gone):
            self._arrive(gone)

    def _turn_inwards(self, idx, nx, ny) -> None:
        """Contact with the well wall slowly turns the polarity along the wall."""
        C = self.C
        ox, oy = nx[idx, 0], ny[idx, 0]
        out = C[idx, am.C_PX] * ox + C[idx, am.C_PY] * oy
        k = np.maximum(out, 0.0) * 0.12
        px, py = C[idx, am.C_PX] - k * ox, C[idx, am.C_PY] - k * oy
        r = np.hypot(px, py) + 1e-9
        C[idx, am.C_PX], C[idx, am.C_PY] = px / r, py / r

    def _arrive(self, idx: np.ndarray) -> None:
        """Hungry newcomers enter through the least crowded parts of the strip."""
        rng, m = self.rng, len(idx)
        keep = self.C[idx][:, [am.C_PERIOD, am.C_PTIM]].copy()
        self._new_traits(idx, rng.uniform(0.0, 0.5, m))
        self.C[idx, am.C_PERIOD], self.C[idx, am.C_PTIM] = keep[:, 0], keep[:, 1]
        inner = self.margin - 14.0
        others_x, others_y = self.C[:, am.C_CX], self.C[:, am.C_CY]
        for i in idx:
            along = rng.uniform(self.origin, self.origin + self.span, 6)
            depth = self.origin + rng.uniform(4.0, inner, 6)
            side = rng.integers(0, 4, 6)
            far = self.world - depth
            x = np.where(side == 0, depth, np.where(side == 1, far, along))
            y = np.where(side < 2, along, np.where(side == 2, depth, far))
            d = np.min((others_x[None] - x[:, None]) ** 2 + (others_y[None] - y[:, None]) ** 2
                       + 1e9 * (np.arange(self.n) == i), axis=1)
            j = int(np.argmax(d))
            inward = np.arctan2(self.world / 2 - y[j], self.world / 2 - x[j])
            one = np.array([i])
            self._put(one, np.array([x[j]]), np.array([y[j]]), np.array([inward + rng.normal(0, 0.5)]))
            self.track[i] = self._next_track
            self._next_track += 1
        self.rank[idx] = rng.random(m)
        self.cross[idx] = np.sqrt(rng.random(m))
        self.angle[idx] = rng.uniform(0, 2 * np.pi, m)

    def set_boundary(self, boundary) -> None:
        """Confine the sample to a physical well."""
        self.boundary = boundary
        if boundary is None:
            return
        C = self.C
        sdf, _, _ = boundary.sdf_and_normal(C[:, am.C_CX], C[:, am.C_CY])
        x, y = C[:, am.C_CX], C[:, am.C_CY]
        out = np.flatnonzero((sdf > -14.0) | (x < 0) | (y < 0) | (x > self.world) | (y > self.world))
        if len(out):
            nx, ny = boundary.sample_inside(self.rng, len(out), margin=14.0,
                                            width=self.world, height=self.world)
            self._put(out, nx, ny, self.rng.uniform(0, 2 * np.pi, len(out)))
        self.settle(10)

    # ── Mounds and slugs ─────────────────────────────────────────────────────

    def _find_aggregates(self) -> None:
        """Mounds are wherever cells are piled up more densely than one layer."""
        C = self.C
        x, y = C[:, am.C_CX], C[:, am.C_CY]
        free = C[:, am.C_DEAD] < 0.5
        for a in self.aggregates.values():
            if a.phase == "slug":
                free &= self.agg != a.uid
        m = int(self.span / _BIN) + 1
        gx = np.clip(((x - self.origin) / _BIN).astype(int), 0, m - 1)
        gy = np.clip(((y - self.origin) / _BIN).astype(int), 0, m - 1)
        count = np.zeros((m, m), np.float32)
        np.add.at(count, (gy[free], gx[free]), 1.0)
        # cells per ~900 µm² (one closed layer holds about 16)
        dens = cv2.GaussianBlur(count, (0, 0), 12.0 / _BIN, borderType=cv2.BORDER_CONSTANT) * 905.0 / _BIN ** 2
        num, lab = cv2.connectedComponents((dens > 13.0).astype(np.uint8), connectivity=4)
        old_uid = self.agg.copy()
        cell_lab = np.where(free, lab[gy, gx], 0)
        taken: set[int] = set()
        for c in range(1, num):
            peak = float(dens[lab == c].max())
            idx = np.flatnonzero(cell_lab == c)
            if len(idx) < 40:
                continue
            uids, cnt = np.unique(old_uid[idx][old_uid[idx] >= 0], return_counts=True)
            uids = [int(u) for u in uids[np.argsort(-cnt)] if int(u) not in taken]
            if uids:
                a = self.aggregates[uids[0]]
            elif peak > 21.0:
                a = Aggregate(self._next_uid, float(x[idx].mean()), float(y[idx].mean()))
                a.ripe = float(self.rng.uniform(30.0, 48.0))
                a.aspect = float(self.rng.uniform(6.5, 12.5))
                a.stays = bool(self.rng.random() < 0.22)
                self._next_uid += 1
                self.aggregates[a.uid] = a
            else:
                continue
            taken.add(a.uid)
            # members: those that reached the pile, not the stream that feeds it
            r = np.hypot(x[idx] - a.x, y[idx] - a.y)
            near = idx[r < 1.45 * a.radius + 8.0]
            self.agg[near] = a.uid
            a.growth += (2.0 * (len(near) - a.n) - a.growth) * 0.12
            a.n = len(near)
        # cells that fell off, and mounds that dissolved
        for uid, a in list(self.aggregates.items()):
            mine = np.flatnonzero(self.agg == uid)
            if a.phase == "mound":
                far = np.hypot(x[mine] - a.x, y[mine] - a.y) > 1.9 * a.radius + 14.0
                self.agg[mine[far]] = -1
                a.n = int((~far).sum())
                if a.n < 12:
                    self.agg[self.agg == uid] = -1
                    self.fading.append(self.aggregates.pop(uid))
            elif a.size < 0.02 and a.time > 5.0 or self._out_of_sight(a):
                self.agg[mine] = -1
                del self.aggregates[uid]

    def _guide(self, h: float) -> None:
        """Smooth group-level cues for the cells of each aggregate."""
        C = self.C
        ease = 1.0 - np.exp(-h * 0.45)
        in_mound = np.zeros(self.n)
        in_slug = np.zeros(self.n)
        coat = np.zeros(self.n)
        self._drawn_in = np.zeros(self.n)
        for a in self.fading:            # swallowed by a bigger neighbour
            a.dome *= np.exp(-h / 1.5)
        self.fading = [a for a in self.fading if a.dome > 0.01]
        for a in list(self.aggregates.values()):
            idx = np.flatnonzero(self.agg == a.uid)
            a.age += h
            if len(idx) == 0:
                if a.phase == "slug":
                    self._guide_slug(a, idx, h)
                continue
            if a.phase == "mound":
                self._guide_mound(a, idx, h)
                # a small clump still follows the waves of its bigger neighbours
                in_mound[idx] = np.clip((a.n - 35) / 90.0, 0.0, 1.0)
                # slime and tight junctions turn the heap of cells into a tissue
                xx, xy, yy = a.shape
                half, diff = 0.5 * (xx + yy), np.hypot(0.5 * (xx - yy), xy)
                stretched = np.sqrt((half + diff) / max(half - diff, 1.0))   # long clumps round up first
                closed = (_smooth((a.n - 28) / 40.0) * _smooth((a.age - 3.0) / 17.0)
                          * (1.0 - _smooth((stretched - 1.45) / 0.6)))
                a.dome += (closed - a.dome) * ease
                q = self._ellipse_radius(a, C[idx, am.C_CX], C[idx, am.C_CY])
                coat[idx] = closed * (1.0 - _smooth((q - 0.95) / 0.40))    # streams stay cells
                self._drawn_in[idx] = closed * (1.0 - _smooth((q - 0.72) / 0.28))
                # A tip rises on top.  Most mounds then stretch into a slug; small ones
                # and a few others stay where they are.
                remain = (a.stays and a.n < 260) or a.n < 45
                tipped = a.n >= 30 and a.age > (60.0 if remain else a.ripe - 8.0)
                a.rise += (float(tipped) - a.rise) * (1.0 - np.exp(-h / (12.0 if remain else 5.0)))
                if not remain and a.age > a.ripe and (a.growth < 0.5 or a.age > a.ripe + 28.0):
                    self._start_slug(a, idx)
            else:
                a.dome += (1.0 - a.dome) * ease
                a.rise *= np.exp(-h / 6.0)
                self._guide_slug(a, idx, h)
                in_mound[idx] = 1.0
                in_slug[idx] = min(1.0, a.time / 6.0)
                coat[idx] = self._drawn_in[idx]
        C[:, am.C_AGG] += (in_mound - C[:, am.C_AGG]) * ease
        C[:, am.C_SLUG] += (in_slug - C[:, am.C_SLUG]) * ease
        C[:, am.C_COAT] += (coat - C[:, am.C_COAT]) * (1.0 - np.exp(-h * 0.35))
        C[:, am.C_BODY] += (self._drawn_in - C[:, am.C_BODY]) * (1.0 - np.exp(-h * 0.7))

    @staticmethod
    def _ellipse_radius(a: Aggregate, x, y) -> np.ndarray:
        """Distance from the middle of the mound; 1 = edge of its footprint."""
        xx, xy, yy = a.shape
        dx, dy = x - a.mx, y - a.my
        return np.sqrt(np.maximum((yy * dx * dx - 2.0 * xy * dx * dy + xx * dy * dy) / (xx * yy - xy * xy), 0.0))

    @staticmethod
    def _lean(a: Aggregate, f: float) -> float:
        """A mound stretches and leans the way its slug leaves (0..1)."""
        return _smooth(a.time / 18.0) * (1.0 - 0.5 * a.left) * f

    def domes(self) -> np.ndarray:
        """Mounds as smooth domes: ``x y ixx ixy iyy height turn uid tip`` (inverse shape matrix)."""
        rows = []
        for a in [*self.aggregates.values(), *self.fading]:
            f = _smooth(a.left / 0.12) * np.cbrt(a.left) if a.phase == "slug" else 1.0
            if a.shape is None or a.dome < 0.01 or f < 0.02:
                continue
            shape, x, y = a.shape * f * f, a.mx, a.my
            if a.phase == "slug":
                lean = self._lean(a, f)
                ex, ey = a.axis
                shape = shape + 0.9 * lean * a.radius ** 2 * f * np.array([ex * ex, ex * ey, ey * ey])
                x, y = x + 0.45 * lean * a.radius * ex, y + 0.45 * lean * a.radius * ey
            xx, xy, yy = shape
            det = xx * yy - xy * xy
            flat = np.sqrt(det)
            height = min(1.5 * a.volume * f ** 3 / (np.pi * flat), 1.05 * np.sqrt(flat)) * a.dome
            rows.append((x, y, yy / det, -xy / det, xx / det, height, a.turn, a.uid, a.rise))
        return np.array(rows).reshape(-1, 9)

    def _guide_mound(self, a: Aggregate, idx: np.ndarray, h: float) -> None:
        C = self.C
        x, y = C[idx, am.C_CX], C[idx, am.C_CY]
        slow = 1.0 - np.exp(-h * 0.6)
        a.x += (float(x.mean()) - a.x) * slow
        a.y += (float(y.mean()) - a.y) * slow
        volume = _CELL_VOLUME * float(np.sum((C[idx, am.C_R0] / 4.0) ** 3))
        a.radius += ((volume * 0.66) ** (1 / 3) - a.radius) * slow
        dx, dy = x - a.x, y - a.y
        r = np.hypot(dx, dy) + 1e-6
        # Footprint: a dome of radius R seen from above has a variance of R^2 / 5
        w = 1.0 - _smooth((r / a.radius - 1.0) / 0.5) + 1e-3
        w /= w.sum()
        cx, cy = float(w @ x), float(w @ y)
        now = 5.0 * np.array([w @ (x - cx) ** 2, w @ ((x - cx) * (y - cy)), w @ (y - cy) ** 2]) + (4.0, 0.0, 4.0)
        now = 0.75 * now + 0.25 * 0.5 * (now[0] + now[2]) * np.array([1.0, 0.0, 1.0])   # surface tension
        if a.shape is None:
            a.mx, a.my, a.shape, a.volume = cx, cy, now, volume / 0.70
        a.mx += (cx - a.mx) * slow
        a.my += (cy - a.my) * slow
        a.shape = a.shape + (now - a.shape) * slow
        a.volume += (volume / 0.70 - a.volume) * slow
        a.turn += 1.9 * a.spin / max(a.radius, 10.0) * h
        # Self-organised vortex: whichever way the cells happen to circle wins
        turn = float(np.mean((dx * C[idx, am.C_VY] - dy * C[idx, am.C_VX]) / r))
        want = np.tanh(3.0 * turn + 1.5 * a.spin)
        a.spin += (want - a.spin) * (1.0 - np.exp(-h * 0.12))
        q = r / max(a.radius, 6.0)
        inward = 0.10 + np.clip((q - 0.55) / 0.5, 0.0, 1.0)
        around = a.spin * np.clip(q * 1.5, 0.0, 1.0)
        ease = 1.0 - np.exp(-h * 1.2)
        C[idx, am.C_MX] += ((-dx * inward - dy * around) / r - C[idx, am.C_MX]) * ease
        C[idx, am.C_MY] += ((-dy * inward + dx * around) / r - C[idx, am.C_MY]) * ease

    def _start_slug(self, a: Aggregate, idx: np.ndarray) -> None:
        """A tip forms at one side; the cells behind it will be drawn into it."""
        a.phase = "slug"
        a.time = 0.0
        volume = _CELL_VOLUME * float(np.sum((self.C[idx, am.C_R0] / 4.0) ** 3)) / 0.70
        a.half_width = float(np.clip((volume / (np.pi * 0.62 * _SLUG_FILL * a.aspect)) ** (1 / 3), 5.5, 27.0))
        a.length = volume / (np.pi * 0.62 * _SLUG_FILL * a.half_width ** 2)
        # Slugs head for light: a common direction for the dish, with scatter
        base = getattr(self, "_light_side", None)
        if base is None:
            base = self._light_side = float(self.rng.uniform(0, 2 * np.pi))
        # ... and away from whatever is in the way
        others = np.array([(b.x, b.y) for b in self.aggregates.values() if b is not a]).reshape(-1, 2) - (a.mx, a.my)
        cost, a.heading = np.inf, base
        for guess in base + self.rng.normal(0, 0.8, 12):
            along = np.clip(others[:, 0] * np.cos(guess) + others[:, 1] * np.sin(guess), 0.0, 220.0)
            gap = np.hypot(others[:, 0] - along * np.cos(guess), others[:, 1] - along * np.sin(guess))
            c = float(np.sum(np.clip(1.0 - gap / 80.0, 0.0, 1.0))) + 0.15 * abs(guess - base)
            if c < cost:
                cost, a.heading = c, float(guess)
        a.wander = np.array([*self.rng.uniform(0, 2 * np.pi, 2), *self.rng.uniform(0.09, 0.2, 2)])
        a.path = np.zeros((2048, 3))
        a.path[0, :2] = a.mx, a.my
        a.n_path = 1
        # place in the body: cells on the tip side come first
        x, y = self.C[idx, am.C_CX] - a.x, self.C[idx, am.C_CY] - a.y
        lead = x * np.cos(a.heading) + y * np.sin(a.heading) + self.rng.normal(0, 0.35 * a.radius, len(idx))
        order = np.argsort(-lead)
        j = np.arange(len(idx))
        self.rank[idx[order]] = (j + 0.5) / len(idx)
        # every cell keeps its place: off the axis in the mound = off the axis in the slug
        a.radius = float((a.shape[0] * a.shape[2] - a.shape[1] ** 2) ** 0.25)
        dx, dy = self.C[idx, am.C_CX] - a.mx, self.C[idx, am.C_CY] - a.my
        self.cross[idx] = np.clip(np.hypot(dx, dy) / (max(a.radius, 6.0) - 2.8), 0.05, 1.0)
        self.angle[idx] = np.arctan2(dy, dx) - a.heading - 0.5 * np.pi
        a.axis = np.array([np.cos(a.heading), np.sin(a.heading)])

    @staticmethod
    def _slug_width(a: Aggregate, q: np.ndarray) -> np.ndarray:
        """Half width at ``q`` (0 = tip, 1 = tail) with slow waves running to the rear."""
        wave = 1.0 + 0.075 * np.sin(2 * np.pi * (a.time / 7.5 - 1.5 * q)) * np.clip(q / 0.2, 0.0, 1.0)
        return a.half_width * np.interp(q, _SLUG_Q, _SLUG_W) * wave

    def slug_body(self, a: Aggregate) -> np.ndarray:
        """The body as a row of spheres along the way of the tip: ``x y radius q``."""
        s = a.path[: a.n_path, 2]
        drawn = min(a.length, float(s[-1]))
        m = max(2, int(drawn / max(0.11 * a.half_width, 0.8)) + 1)
        back = np.linspace(0.0, drawn, m)
        at = s[-1] - back
        q = back / a.length
        return np.column_stack([np.interp(at, s, a.path[: a.n_path, 0]), np.interp(at, s, a.path[: a.n_path, 1]),
                                a.size * self._slug_width(a, q), q])

    def _out_of_sight(self, a: Aggregate) -> bool:
        if a.time < 20.0:
            return False
        x, y, r, _ = self.slug_body(a).T
        r = r + 12.0
        return bool(np.all((x < -r) | (y < -r) | (x > self.world + r) | (y > self.world + r)))

    def _guide_slug(self, a: Aggregate, idx: np.ndarray, h: float) -> None:
        C = self.C
        a.time += h
        # A slug that cannot leave its well settles and falls apart from the rear
        settling = self.boundary is not None and a.time > 110.0
        grow = 1.0 - np.exp(-h * (0.10 if settling else 0.22))
        a.size += (float(not settling) - a.size) * grow
        if settling:
            a.left *= np.exp(-h * 0.10)
        # Tip: crawls in pulses along a gently winding path
        ramp = min(1.0, a.time / 10.0) * (a.size if settling else 1.0)
        v = (1.7 + 0.045 * a.half_width) * ramp * (1.0 + 0.28 * np.sin(2 * np.pi * a.time / 9.0))
        w = a.wander
        turn = 0.034 * np.sin(w[2] * a.time + w[0]) + 0.024 * np.sin(1.7 * w[3] * a.time + w[1])
        tip = a.path[a.n_path - 1]
        for b in self.aggregates.values():
            if b is a:
                continue
            bx, by = (b.path[b.n_path - 1, :2] if b.phase == "slug" else (b.x, b.y))
            ox, oy = tip[0] - bx, tip[1] - by
            d = np.hypot(ox, oy) + 1e-6
            if d < 110.0:   # steers clear of its neighbours
                turn += 0.15 * (1 - d / 110.0) * np.sin(np.arctan2(oy, ox) - a.heading)
        if self.boundary is not None:
            sdf, nx, ny = self.boundary.sdf_and_normal(np.array([tip[0]]), np.array([tip[1]]))
            near = np.clip(1.0 + (float(sdf[0]) + 2.0 * a.half_width) / 120.0, 0.0, 1.0)
            turn += 0.25 * near * np.sin(np.arctan2(-float(ny[0]), -float(nx[0])) - a.heading)
        most = v / (3.4 * a.half_width)           # a thick body cannot bend sharply
        a.heading += float(np.clip(turn, -most, most)) * h
        new = (tip[0] + v * h * np.cos(a.heading), tip[1] + v * h * np.sin(a.heading), tip[2] + v * h)
        # the last point is the tip itself; a new one is kept every micrometre
        if a.n_path == 1 or tip[2] - a.path[a.n_path - 2, 2] >= 1.0:
            if a.n_path >= len(a.path):
                a.path = np.concatenate([a.path, np.zeros_like(a.path)])
            a.n_path += 1
        a.path[a.n_path - 1] = new
        a.x, a.y = float(new[0]), float(new[1])
        if len(idx) == 0:
            return

        path = a.path[: a.n_path]
        s = path[:, 2]
        q = np.interp(self.rank[idx], _SLUG_CDF, _SLUG_Q)      # 0 = tip, 1 = tail
        want = s[-1] - q * a.length
        inside = np.clip(want, 0.0, None)
        px, py = np.interp(inside, s, path[:, 0]), np.interp(inside, s, path[:, 1])
        ahead = np.minimum(inside + 4.0, s[-1])
        back = np.maximum(ahead - 8.0, 0.0)
        tx = np.interp(ahead, s, path[:, 0]) - np.interp(back, s, path[:, 0]) + 1e-6 * np.cos(a.heading)
        ty = np.interp(ahead, s, path[:, 1]) - np.interp(back, s, path[:, 1]) + 1e-6 * np.sin(a.heading)
        tn = np.hypot(tx, ty)
        tx, ty = tx / tn, ty / tn
        body = self._slug_width(a, q)
        # What has not been drawn into the slug yet still sits in the mound
        waiting = _smooth(-want / max(0.18 * a.length, 1.0))
        a.left += (float(np.mean(_smooth(-want / max(0.09 * a.length, 1.0)))) - a.left) * (1.0 - np.exp(-h * 0.8))
        f = max(a.left, 0.02) ** (1 / 3)
        rest_r = a.radius * f
        lean = self._lean(a, f)
        half = body + (rest_r - body) * waiting
        # cells corkscrew through the tissue at crawling speed
        self.angle[idx] += h * a.spin * np.minimum(1.8 / half, 0.2)
        # cell centres stay one cell radius below the surface
        out = self.cross[idx] * np.maximum(half - 2.8, 0.5)
        side, lift = np.cos(self.angle[idx]), np.sin(self.angle[idx])
        u = out * side
        lag = waiting * (0.45 * lean * a.radius - out * lift * np.sqrt(1.0 + 0.9 * lean))
        z = 0.62 * half * (1.0 + 0.85 * self.cross[idx] * lift)
        layer = (self.rank[idx] * 97.0) % 1.0                  # height within the mound
        z += (rest_r * np.sqrt(1.0 - 0.9 * self.cross[idx] ** 2) * layer - z) * waiting
        C[idx, am.C_TX] = px - ty * u + tx * lag
        C[idx, am.C_TY] = py + tx * u + ty * lag
        C[idx, am.C_TZ] = np.maximum(z, 2.4)
        C[idx, am.C_MX], C[idx, am.C_MY] = tx, ty
        # part of the tissue is who has reached its place; the others still crawl up to it
        away = np.hypot(C[idx, am.C_TX] - C[idx, am.C_CX], C[idx, am.C_TY] - C[idx, am.C_CY])
        self._drawn_in[idx] = (1.0 - _smooth((away - 5.0) / 7.0)) * (1.0 - settling)

        # The rear loses cells; they stay behind on the trail and live on
        p = h * np.where(q > 0.86, 1 / 70.0, 1 / 1500.0) * min(1.0, a.time / 30.0)
        lost = idx[self.rng.random(len(idx)) < p]
        if settling:
            lost = idx[self.rng.random(len(idx)) < h * 0.12 * (0.3 + q)]
        if len(lost):
            self.agg[lost] = -1
            C[lost, am.C_DEV] = self.rng.uniform(0.1, 0.5, len(lost))
