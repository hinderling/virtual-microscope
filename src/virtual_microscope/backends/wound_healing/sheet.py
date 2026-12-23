"""An epithelial sheet with a living free edge: what cells want and do.

:mod:`.bodies` moves the borders of deformable cells.  This module holds everything that a
cell "decides" and remembers:

* **At the free edge** a cell flattens, extends a ruffling lamellipodium and crawls onto the
  bare plastic.  Some edge cells become leaders: larger, faster, with a broad lamella, each
  followed by a train of cells that crawl after it.  This is how fingers form.
* **Behind it** cells polarise in the direction in which their neighbours move (contact
  following), and the pull on their junctions stretches them.
* **Wounding** makes the edge recoil first; leaders recover first.
* **The cell cycle** runs through rounding, metaphase, cleavage and respreading.  Stretched
  cells divide more often, crowded ones not at all, and squeezed cells are extruded.

The tissue continues ``pad`` px beyond the imaged world.  Cells flow in from there as the
sheet advances; stretched cells of that reservoir simply split in two, unseen.

Lengths are world pixels (1 um), times are simulation steps.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import _sway
from virtual_microscope.backends.wound_healing import bodies as bd
from virtual_microscope.backends.wound_healing.bodies import GRID, NOISE, XI

R_REF = 21.5          # cell radius to which the lengths below refer

# Bodies
STIFFNESS = 2.6       # border speed per unit of relative area excess
CROWDING = 1.03       # preferred area of the confluent sheet relative to the space it has
WOBBLE = 0.60         # restlessness of borders (px / step)
CABLE = 5.0           # shortening of concave free edges by an actin cable
SUB_STEP = 0.34
FOLLOW_TAU = 2.6      # steps in which the cell body catches up with its borders
FOLLOW_MAX = 11.0     # ... from this distance at most (limits its speed)

# Crawling (px / step at the default migration speed)
EDGE_CRAWL, LEADER_CRAWL, TRAIN_CRAWL = 0.42, 1.70, 1.25
CONTACT_FOLLOWING = 0.80     # share of the neighbours' velocity that a cell takes over
POL_TAU = 7.0         # steps in which it does so
ROAM_SD, ROAM_TAU = 0.10, 30.0      # weak persistent motility of every cell
ADHESION_TAU = 4.0    # traction builds up and is let go as focal adhesions turn over

# Free edge
PROTRUSION = 1.5      # drive of the edge at full activity
ACTIVITY = 0.85       # its fluctuations: where negative enough the edge retracts
LAM_EDGE, LAM_LEADER, LAM_TAU = 7.0, 26.0, 9.0      # reach beyond the cell body
RING_CELLS = 22.0     # wounds smaller than this many cells are closed by a joint contractile ring ...
RING_LAM, RING_CABLE = 8.0, 1.3                    # ... which adds to reach and line tension

# Response to wounding
SHOCK_TAU = 7.0       # recoil and lag before spreading starts
RECOIL = 0.34         # contraction of a wounded edge cell / its area
SPREAD_TAU = 13.0     # flattening of edge cells
SPREAD_AREA, LEADER_AREA = 0.30, 0.85               # gain in area
LEADER_GAP = 115.0    # minimum distance between leader cells of the same front
LEADER_ROOM = 34.0    # bare substrate ahead that a leader needs
LEADER_RATE, LEADER_TAU = 0.10, 6.0
TRAIN = (2, 4)        # cells that a leader takes along
THIN_TAU = 40.0       # cells that were stretched regain their height
JUNCTION_TAU, JUNCTION_LOSS = 20.0, 5.0   # growth / disassembly of E-cadherin contacts
RUFFLE_TIME = 11.0    # steps between successive ruffles
FRONT_SPEED = 0.75    # of either side of a wound on average (px / step), for skipped periods
FILL_TAU = 7.0        # cytoplasm flows into a new lamella with this delay

# Cell cycle: one timer runs through rounding, metaphase, separation and respreading
DIVISION_RATE = 1.0 / 1700.0      # of cells that have room
BUSY_SHARE = 0.05     # share of cells in mitosis from which on others wait
REGROW = 4.0          # cells that were stretched divide more often
M_ROUND, M_SPLIT, M_APART, M_FLAT = 11.0, 23.0, 36.0, 60.0
SISTER_GAP = 0.76     # half the final distance of round daughters / radius of their mother
ROUND_R = 0.60        # radius of a mitotic cell relative to the spread cell
GROWTH_DUR = 90.0
EXTRUDE_RATE, EXTRUDE_DUR = 1.0 / 350.0, 50.0   # removal of squeezed cells from a crowded layer
GOOD_AREA = 0.80      # cells below this share of their preferred area do not divide ...
TIGHT = 0.88          # ... and below this one they are extruded

# Fluctuations: (standard deviation, correlation time)
NUC_SD = np.repeat([0.055, 0.040, 0.020, 0.011], 2)      # nuclear outline, harmonics 2..5
SPIN_SD, SPIN_TAU = 0.010, 25.0
DRIFT_SD, DRIFT_TAU = 0.06, 60.0

N_NUCL = 5            # nucleoli per nucleus, at most
N_VES = 42            # vesicles and droplets that are drawn one by one, per cell
N_DIR = 32            # directions in which outlines are sampled
OUTLINE_TAU = 3.0     # organelles follow a moving outline with this delay


def smooth(x):
    """C2-continuous step from 0 to 1."""
    u = np.clip(x, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


class DriftingNoise:
    """Periodic unit-variance noise maps that renew themselves smoothly in place.

    Three randomly shifted copies of a fixed map fade in and out one after the other; the
    squares of their weights add up to one.  A map is a function of time only, so it does
    not depend on the step size.
    """

    COPIES = 3

    def __init__(self, sigmas, life: float, seed: int, period: int = 512):
        self.life = float(life)
        self.seed = int(seed) & 0x7FFFFFFF
        self.period = n = int(period)
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        rng = np.random.default_rng(20260711)
        self.base = []
        for sig in sigmas:
            f = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-2.0 * (np.pi * sig) ** 2 * k2)
            t = np.real(np.fft.ifft2(f))
            self.base.append(((t - t.mean()) / t.std()).astype(np.float32))
        self.time = 0.0
        self._keys: dict = {}
        self._now: tuple | None = None

    def step(self, dt: float) -> None:
        self.time += float(dt)

    def _key(self, layer: int, k: int, number: int) -> np.ndarray:
        cached = self._keys.get((layer, k))
        if cached is None or cached[0] != number:
            rng = np.random.default_rng((self.seed, layer, k, number))
            dy, dx = rng.integers(0, self.period, 2)
            t = np.roll(self.base[layer], (int(dy), int(dx)), (0, 1))
            cached = (number, np.ascontiguousarray(t if rng.random() < 0.5 else -t))
            self._keys[(layer, k)] = cached
        return cached[1]

    @property
    def now(self) -> list[np.ndarray]:
        if self._now is None or self._now[0] != self.time:
            out = []
            for layer in range(len(self.base)):
                acc = None
                for k in range(self.COPIES):
                    u = self.time / self.life + k / self.COPIES
                    w = math.sqrt(2.0 / self.COPIES) * math.sin(math.pi * (u - math.floor(u)))
                    t = self._key(layer, k, math.floor(u))
                    acc = t * np.float32(w) if acc is None else cv2.scaleAdd(t, w, acc)
                out.append(acc)
            self._now = (self.time, out)
        return self._now[1]

    def sample(self, k: int, x, y) -> np.ndarray:
        """Map ``k`` at the given positions."""
        n = self.period
        return self.now[k][np.floor(y).astype(int) % n, np.floor(x).astype(int) % n]

    def view(self, ox: float, oy: float, scale: float, h: int, w: int, layers=None) -> list[np.ndarray]:
        """The maps resampled on an ``h x w`` viewport; they are fixed to the substrate."""
        n = self.period
        i0, j0 = math.floor(ox) - 1, math.floor(oy) - 1
        cols, rows = (np.arange(a, a + int(math.ceil(b / scale)) + 4) % n for a, b in ((i0, w), (j0, h)))
        m = np.array([[1.0 / scale, 0.0, ox - i0 + 0.5 / scale - 0.5], [0.0, 1.0 / scale, oy - j0 + 0.5 / scale - 0.5]])
        maps = self.now if layers is None else [self.now[k] for k in layers]
        return [cv2.warpAffine(t[rows][:, cols], m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE) for t in maps]


# ── Kernels ──────────────────────────────────────────────────────────────────

@njit(cache=True)
def _settle(x, y, r, n_iter):
    """Relax soft discs into an even but irregular packing."""
    n = x.shape[0]
    for _ in range(n_iter):
        for a in range(n):
            fx = fy = 0.0
            for b in range(n):
                dx, dy = x[b] - x[a], y[b] - y[a]
                rest = 0.952 * (r[a] + r[b])
                d2 = dx * dx + dy * dy
                if b == a or d2 > rest * rest:
                    continue
                d = math.sqrt(d2) + 1e-6
                fx -= dx / d * (rest - d)
                fy -= dy / d * (rest - d)
            x[a] += 0.12 * fx
            y[a] += 0.12 * fy


@njit(cache=True)
def _tessellate(phi, org, box, ids, x, y, r, ny, nx, reach, bend_x, bend_y):
    """Cell shapes from centres and radii: a weighted Voronoi partition with soft borders.

    Cells extend at most ``reach`` px beyond their radius, so wide gaps stay open.  ``bend_*``
    displaces the grid (px), which curves the borders.
    """
    size = phi.shape[1]
    one = np.full((ny, nx), 1e6)
    two = np.full((ny, nx), 1e6)
    who = np.full((ny, nx), -1, np.int64)
    for turn in range(2):
        for k in range(ids.shape[0]):
            c = ids[k]
            if turn == 0:
                org[c, 0] = int(x[k] / GRID) - size // 2
                org[c, 1] = int(y[k] / GRID) - size // 2
                phi[c] = np.float32(0.0)
            far = r[k] + reach + 12.0 + 1.5 * r.mean()
            half = min(size // 2 - 1, int(far / GRID) + 1)
            # The box spans what has been written, which lies on the grid
            a0 = b0 = size
            a1 = b1 = 0
            for b in range(size // 2 - half, size // 2 + half):
                for a in range(size // 2 - half, size // 2 + half):
                    i, j = org[c, 0] + a, org[c, 1] + b
                    if not (0 <= i < nx and 0 <= j < ny):
                        continue
                    e = math.sqrt((i * GRID + bend_x[j, i] - x[k]) ** 2 + (j * GRID + bend_y[j, i] - y[k]) ** 2) - r[k]
                    if turn == 0:
                        if e < one[j, i]:
                            two[j, i], one[j, i], who[j, i] = one[j, i], e, k
                        elif e < two[j, i]:
                            two[j, i] = e
                    else:
                        other = two[j, i] if who[j, i] == k else one[j, i]
                        d = min(0.5 * (other - e), reach - e) / XI
                        f = 1.0 / (1.0 + math.exp(min(max(-d, -30.0), 30.0)))
                        if f > 1e-3:
                            phi[c, b, a] = f
                            a0, a1, b0, b1 = min(a0, a), max(a1, a + 1), min(b0, b), max(b1, b + 1)
            if a1 <= a0:                # nothing left of it
                a0, a1, b0, b1 = size // 2, size // 2, size // 2, size // 2
            box[c, 0], box[c, 1], box[c, 2], box[c, 3] = a0, a1, b0, b1


@njit(cache=True, fastmath=True)
def _outlines(phi, org, ids, x, y, out):
    """Distance from the centre of each cell to its border in ``N_DIR`` directions."""
    size = phi.shape[1]
    for k in range(ids.shape[0]):
        c = ids[k]
        u0, v0 = x[k] / GRID - org[c, 0], y[k] / GRID - org[c, 1]
        for m in range(N_DIR):
            th = 2.0 * math.pi * m / N_DIR
            dx, dy = math.cos(th), math.sin(th)
            last, t = 1.0, 0.0
            r = 1.0
            while True:
                u, v = u0 + t * dx, v0 + t * dy
                i, j = int(u), int(v)
                if u < 0.0 or v < 0.0 or i >= size - 1 or j >= size - 1:
                    break
                fu, fv = u - i, v - j
                f = ((phi[c, j, i] * (1.0 - fu) + phi[c, j, i + 1] * fu) * (1.0 - fv)
                     + (phi[c, j + 1, i] * (1.0 - fu) + phi[c, j + 1, i + 1] * fu) * fv)
                if f < 0.5:
                    r = max(t - 0.75 * (0.5 - f) / max(last - f, 1e-3), 0.5)
                    break
                last = f
                t += 0.75
                r = t
            out[k, m] = r * GRID


@njit(cache=True)
def _neighbour_flow(x, y, r, vx, vy, out):
    """Mean velocity of the cells around each cell."""
    n = x.shape[0]
    for a in range(n):
        sx = sy = sw = 0.0
        for b in range(n):
            if a == b:
                continue
            d2 = (x[a] - x[b]) ** 2 + (y[a] - y[b]) ** 2
            q = 1.35 * (r[a] + r[b])
            if d2 < q * q:
                w = 1.0 - d2 / (q * q)
                sx += w * vx[b]
                sy += w * vy[b]
                sw += w
        out[a, 0] = sx / max(sw, 1e-6)
        out[a, 1] = sy / max(sw, 1e-6)


# ── Sheet ────────────────────────────────────────────────────────────────────

class Sheet:
    """All living cells and the cosmetic state attached to them."""

    _SCALARS = ("x", "y", "vx", "vy", "r0", "r", "area", "polx", "poly", "roamx", "roamy", "swayx", "swayy", "lam",
                "leader", "spread", "thin", "shock", "edge", "train", "headx", "heady", "mit", "leave", "axis", "age",
                "strain", "rot", "since", "goal", "gripx", "gripy", "xx", "xy", "yy", "wobx", "woby")

    def __init__(self, width: int, height: int, n_cells: int, seed: int):
        self.width, self.height = float(width), float(height)
        self.rng = np.random.default_rng(int(seed) * 7919 + 1201)
        self.noise = np.random.default_rng(int(seed) * 104729 + 29)
        self.r_mean = math.sqrt(width * height / (math.pi * max(n_cells, 1)))
        self.size = float(np.clip(self.r_mean / R_REF, 0.6, 1.5))     # scales the lengths above
        self.pad = GRID * math.ceil(max(84.0, 3.6 * self.r_mean) / GRID)
        self.gnx = int(round((self.width + 2.0 * self.pad) / GRID)) + 1
        self.gny = int(round((self.height + 2.0 * self.pad) / GRID)) + 1
        self.patch = int(np.clip(8 * math.ceil(7.4 * self.r_mean / GRID / 8.0), 48, 120))
        side = (self.width + 2.0 * self.pad) * (self.height + 2.0 * self.pad)
        n = int(round(n_cells * side / (self.width * self.height)))
        self.cap = 0
        self.alive = np.zeros(0, bool)
        self._grow(int(1.3 * n) + 32)

        shape = (self.gny, self.gnx)
        self.S = np.zeros(shape, np.float32)                # coverage by cells
        self._work = [np.zeros(shape, np.float32) for _ in range(4)]
        # The tissue goes on beyond the grid
        ex = np.minimum(np.arange(self.gnx), np.arange(self.gnx)[::-1]) * GRID
        ey = np.minimum(np.arange(self.gny), np.arange(self.gny)[::-1]) * GRID
        self._rim = (1.0 / (1.0 + np.exp((np.minimum(ex[None], ey[:, None]) - 5.0) / XI))).astype(np.float32)
        self.wobble = DriftingNoise((3.2,), 40.0, seed + 5, NOISE)          # restless borders
        self.activity = DriftingNoise((3.4,), 15.0, seed + 6, NOISE)        # protrusion of the free edge
        self.texture = DriftingNoise((6.5, 5.0, 9.0), 26.0, seed + 7)       # ruffles, unevenness of borders
        self.rough = DriftingNoise((1.7, 1.7), 45.0, seed + 8)              # fine irregularity of borders
        self.ruffle_phase = 0.0

        x, y = self._pack(n)
        self.packing = DriftingNoise((9.0, 42.0), 240.0, seed + 77)   # patches of loose and dense tissue
        patch = self.packing.sample(1, x, y)
        r0 = self.r_mean * np.clip(np.exp(self.rng.normal(0.0, 0.17, n) - 0.10 * patch), 0.66, 1.5)
        _settle(x, y, r0, 120)
        # Rescale slightly so that exactly ``n_cells`` lie inside the imaged world
        cx, cy = 0.5 * self.width, 0.5 * self.height
        far = np.maximum(np.abs(x - cx) / cx, np.abs(y - cy) / cy)
        rank = np.argsort(far)
        m = int(np.clip(n_cells, 1, n - 1))
        s = 2.0 / (far[rank[m - 1]] + far[rank[m]])
        x, y = cx + s * (x - cx), cy + s * (y - cy)
        self.alive[:n] = True
        self.x[:n], self.y[:n] = x, y
        self.age[:n] = GROWTH_DUR * self.rng.uniform(1.0, 3.0, n)
        self.roamx[:n], self.roamy[:n] = self.rng.standard_normal((2, n))
        for i in range(n):
            self._appearance(i)
        ids = self._ids()
        straight = np.zeros(shape, np.float32)
        _tessellate(self.phi, self.org, self.box, ids, x + self.pad, y + self.pad, r0, self.gny, self.gnx, 60.0, straight, straight)

        self.fill = np.ones(shape, np.float32)       # how far the cytoplasm has spread towards the edge
        self.mature = np.ones(shape, np.float32)     # age of the junctions
        self.open = False          # bare plastic anywhere in the world
        self.healing = False       # some cells still carry traces of the wound
        self.version = 0
        self.division_rate = DIVISION_RATE
        self.death_rate = 0.0
        self.roam = 1.0
        self.ring = 0.0            # share of closure by a contractile ring around a small wound
        self.bare = 0.0
        self.born: list[tuple[int, int]] = []      # (mother, daughter) since last collected

        self._recount(ids)
        self._measure(ids)
        area = self.area[ids]
        # Preferred sizes follow the space that each cell has, but not entirely
        rest = np.sqrt(area / math.pi) * np.exp(self.rng.normal(0.0, 0.06, n))
        self.r0[ids] = self.goal[ids] = rest * math.sqrt(CROWDING * area.sum() / (math.pi * (rest ** 2).sum()))
        self._pick_mitoses()
        for _ in range(14):
            self._move(ids, 1.0, np.zeros((self.cap, 2)))
        self.x[ids], self.y[ids] = self._target(ids)
        self.vx[:] = self.vy[:] = 0.0
        # Shift the field of view by a few nodes if this brings exactly ``n_cells`` into it
        def _seen(shift):
            x, y = self.x[ids] + shift[0] * GRID, self.y[ids] + shift[1] * GRID
            return (x >= 0.0) & (x <= self.width) & (y >= 0.0) & (y <= self.height)
        shifts = sorted(((i, j) for i in range(-6, 7) for j in range(-6, 7)), key=lambda v: v[0] ** 2 + v[1] ** 2)
        shift = min(shifts, key=lambda v: abs(int(_seen(v).sum()) - n_cells))
        self.x[ids] += shift[0] * GRID
        self.y[ids] += shift[1] * GRID
        far = np.maximum(np.abs(self.x[ids] - cx) / cx, np.abs(self.y[ids] - cy) / cy)
        self.first = np.sort(ids[np.argsort(far)[:m]])        # the cells that are in view at the start
        self.org[ids] += shift
        self._crop(ids)
        self._recount(ids)
        self._measure(ids)
        self.ext[ids] = self.outlines(ids)

    def _pack(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Evenly but irregularly spaced points (best candidate sampling)."""
        lo = -self.pad
        hi = np.array([self.width + self.pad, self.height + self.pad])
        pts = np.empty((n, 2))
        for k in range(n):
            c = self.rng.uniform(lo, hi, (8, 2))
            if k:
                d = ((c[:, None] - pts[None, :k]) ** 2).sum(-1).min(1)
                pts[k] = c[int(np.argmax(d))]
            else:
                pts[k] = c[0]
        return pts[:, 0].copy(), pts[:, 1].copy()

    # ── Storage and appearance ──

    def _ids(self) -> np.ndarray:
        return np.flatnonzero(self.alive)

    def _grow(self, cap: int) -> None:
        def _pad(a):
            out = np.zeros((cap, *a.shape[1:]), a.dtype)
            out[: len(a)] = a
            return out
        if self.cap == 0:
            for name in self._SCALARS:
                setattr(self, name, np.zeros(0))
            self.sister = np.zeros(0, np.int64)
            self.freed = np.zeros(0, bool)           # emptied since the owner last looked; not reused before
            self.ahead = np.zeros(0, np.int64)       # next cell towards the tip of a finger
            self.nuc_axes = np.zeros((0, 2))
            self.nuc_off = np.zeros((0, 2))
            self.nucleoli = np.zeros((0, N_NUCL, 6))
            self.look = np.zeros((0, 8))             # chance traits of a cell: density, granularity, ...
            self.vesicles = np.zeros((0, N_VES, 6))
            self.ext = np.zeros((0, N_DIR))
            p = self.patch
            self.phi = np.zeros((0, p, p), np.float32)
            self.scratch = np.zeros((0, p, p), np.float32)
            self.org = np.zeros((0, 2), np.int64)
            self.box = np.zeros((0, 4), np.int64)
            for name, shape in (("nucl_walk", (N_NUCL, 3)), ("nuc_drift", (2,)), ("nuc_spin", (1,)), ("nuc_form", (8,)),
                                ("nuc_wave", (8,)), ("ves_walk", (N_VES, 3))):
                setattr(self, name, np.zeros((0, *shape), np.float32))
                setattr(self, name + "_v", np.zeros((0, *shape), np.float32))
            self._arrays = [k for k, v in vars(self).items() if isinstance(v, np.ndarray)]
        old = self.cap
        for name in self._arrays:
            setattr(self, name, _pad(getattr(self, name)))
        for name in ("nucl_walk", "nuc_drift", "nuc_spin", "nuc_form", "nuc_wave", "ves_walk"):
            for a in (getattr(self, name), getattr(self, name + "_v")):
                a[old:] = self.noise.standard_normal(a[old:].shape, dtype=np.float32)
        np.clip(self.nuc_form, -1.7, 1.7, out=self.nuc_form)
        self.sister[old:] = self.ahead[old:] = -1
        self.mit[old:] = self.leave[old:] = -1.0
        self.since[old:] = 1e3
        self.cap = cap

    def _appearance(self, i: int) -> None:
        """Nucleus, nucleoli and organelles of one cell."""
        rng = self.noise
        self.rot[i] = rng.uniform(0.0, math.pi)
        rx = rng.uniform(0.39, 0.50)
        self.nuc_axes[i] = rx, rx * rng.uniform(0.68, 0.92)
        self.nuc_off[i] = rng.uniform(-0.10, 0.10, 2)
        self.nucleoli[i] = 0.0
        spots: list[tuple[float, float]] = []
        big = rng.uniform(0.8, 1.15)
        for k in range(int(rng.choice([1, 1, 2, 2, 3, 4, 5], p=[0.13, 0.12, 0.2, 0.2, 0.2, 0.1, 0.05]))):
            for _ in range(20):
                fx, fy = rng.uniform(-0.62, 0.62, 2)
                if fx * fx + fy * fy < 0.40 and all(math.hypot(fx - a, fy - b) > 0.36 for a, b in spots):
                    spots.append((fx, fy))
                    size = big * (rng.uniform(0.055, 0.085) if k == 0 else rng.uniform(0.022, 0.062))
                    self.nucleoli[i, k] = (fx, fy, size, rng.uniform(-1.0, 1.0), rng.uniform(0.55, 1.0), rng.uniform(0.0, math.pi))
                    break
        self.look[i] = look = rng.uniform(0.0, 1.0, 8)
        # Organelles gather on one side of the nucleus, where the Golgi apparatus sits
        g, m, side = self.vesicles[i], N_VES, rng.uniform(0.0, 2.0 * math.pi)
        g[:, 0] = np.where(rng.random(m) < 0.55, rng.normal(side, 0.8, m), rng.uniform(0.0, 2.0 * math.pi, m))
        g[:, 1] = 0.30 + 0.62 * rng.beta(1.3, 2.4, m)
        g[:, 2] = np.clip(rng.lognormal(math.log(0.50), 0.42, m), 0.22, 1.5)
        g[:, 3] = rng.uniform(0.25, 1.0, m) * (0.35 + 0.9 * look[2])
        g[:, 4] = rng.uniform(-1.0, 1.0, m)
        droplets = rng.random() < 0.22                      # a few cells store refractile lipid droplets
        g[:, 5] = (rng.random(m) < (0.45 if droplets else 0.05)).astype(float)
        self.wobx[i], self.woby[i] = rng.integers(0, NOISE, 2)

    def _allocate(self) -> int:
        free = np.flatnonzero(~self.alive & ~self.freed)
        if len(free) == 0:
            self._grow(int(1.4 * self.cap) + 32)
            free = np.flatnonzero(~self.alive & ~self.freed)
        i = int(free[0])
        for name in self._SCALARS:
            getattr(self, name)[i] = 0.0
        self.mit[i], self.leave[i], self.sister[i], self.since[i] = -1.0, -1.0, -1, 1e3
        self.ahead[i] = -1
        self.roamx[i], self.roamy[i], self.swayx[i], self.swayy[i] = self.rng.standard_normal(4)
        self.phi[i] = 0.0
        self.alive[i] = True
        self._appearance(i)
        return i

    def kill(self, ids) -> None:
        self.alive[ids] = False
        self.freed[ids] = True
        self.sister[np.isin(self.sister, ids)] = -1
        self.ahead[np.isin(self.ahead, ids)] = -1

    # ── Derived quantities ──

    def rounding(self, ids=slice(None)) -> np.ndarray:
        """Mitotic rounding: 0 flat .. 1 spherical."""
        t = self.mit[ids]
        up = smooth(t / M_ROUND)
        return np.where(t < 0.0, 0.0, up * (1.0 - smooth((t - M_APART) / (M_FLAT - M_APART))))

    def compact(self, ids) -> np.ndarray:
        """How far the outline of a rounding cell has really drawn in: 0 still spread .. 1 ball."""
        goal = self.r0[ids] * np.where(self.leave[ids] >= 0.0, 0.42, ROUND_R * np.where(self.sister[ids] >= 0, 1.0 - 0.24 * self.apart(ids), 1.0))
        return smooth((1.42 - self.r[ids] / goal) / 0.36)

    def apart(self, ids=slice(None)) -> np.ndarray:
        """Separation of two sister cells: 0 one body .. 1 ordinary neighbours."""
        return smooth(self.since[ids] / (M_APART - M_SPLIT))

    def signed(self) -> np.ndarray:
        """Distance (px) to the free edge, > 0 below cells; exact near the edge, limited to +-9."""
        s = np.clip(cv2.GaussianBlur(self.S, (0, 0), 0.8), 1e-2, 1.0 - 1e-2)
        return XI * np.log(s / (1.0 - s))

    def _world_slices(self):
        k = int(round(self.pad / GRID))
        return slice(k, k + int(self.height / GRID)), slice(k, k + int(self.width / GRID))

    def _bare_area(self) -> float:
        s = self.S[self._world_slices()]
        s = s[s < 0.62]
        if len(s) == 0:
            return 0.0
        s = np.clip(s, 1e-3, None)
        return float(np.clip(0.5 - XI / GRID * np.log(s / (1.0 - s)), 0.0, 1.0).sum()) * GRID * GRID

    def bare_area(self) -> float:
        """Area (px^2) of bare substrate inside the imaged world."""
        return self.bare

    def outlines(self, ids) -> np.ndarray:
        """Distance from each cell centre to its border in ``N_DIR`` directions."""
        ids = np.asarray(ids)
        out = np.empty((len(ids), N_DIR))
        _outlines(self.phi, self.org, ids, self.x[ids] + self.pad, self.y[ids] + self.pad, out)
        return out

    def inside(self, ids, angle, share) -> tuple[np.ndarray, np.ndarray]:
        """Points at ``share`` of the way from the centre of each cell to its border."""
        u = (angle % (2.0 * math.pi)) * (N_DIR / (2.0 * math.pi))
        k = np.floor(u).astype(np.int64) % N_DIR
        f = u - np.floor(u)
        rows = np.arange(len(ids))[:, None]
        ext = self.ext[ids]
        r = share * (ext[rows, k] * (1.0 - f) + ext[rows, (k + 1) % N_DIR] * f)
        return self.x[ids][:, None] + r * np.cos(angle), self.y[ids][:, None] + r * np.sin(angle)

    def pole_offset(self, ids) -> np.ndarray:
        """Vector from the body of a dividing cell to the middle of the round daughter it becomes."""
        out = np.zeros((len(ids), 2))
        m = self.rounding(ids)
        k = np.flatnonzero((self.sister[ids] >= 0) & (m > 0.0))
        if len(k):
            i = ids[k]
            j = self.sister[i]
            gap = np.where(i < j, -1.0, 1.0) * SISTER_GAP * ROUND_R * self.r0[i] * self.apart(i)
            for a, (pos, turn) in enumerate(((self.x, np.cos), (self.y, np.sin))):
                out[k, a] = m[k] * (0.5 * (pos[j] - pos[i]) + gap * turn(self.axis[i]))
        return out

    def footprint(self, ids, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        """World maps of the outlines of the given cells and of the area they cover."""
        ridge, body = np.zeros_like(self.S), np.zeros_like(self.S)
        for c in ids:
            a0, a1, b0, b1 = self.box[c]
            f = self.phi[c, b0:b1, a0:a1]
            i, j = self.org[c]
            ridge[j + b0:j + b1, i + a0:i + a1] += 2.0 * f * (1.0 - f)
            body[j + b0:j + b1, i + a0:i + a1] += f
        rows, cols = self._world_slices()
        return tuple(cv2.resize(m[rows, cols], (w, h), interpolation=cv2.INTER_LINEAR) for m in (ridge, body))

    def coverage_at(self, x, y) -> np.ndarray:
        i = np.clip(np.rint((np.asarray(x) + self.pad) / GRID).astype(int), 0, self.gnx - 1)
        j = np.clip(np.rint((np.asarray(y) + self.pad) / GRID).astype(int), 0, self.gny - 1)
        return self.S[j, i]

    # ── Bodies ──

    def _crop(self, ids) -> None:
        """Cut off whatever lies beyond the grid."""
        for axis, nodes in enumerate((self.gnx, self.gny)):
            for c in ids:
                lo, hi = max(-int(self.org[c, axis]), 0), min(nodes - int(self.org[c, axis]), self.patch)
                body = self.phi[c].T if axis == 0 else self.phi[c]
                body[:lo] = body[max(hi, 0):] = 0.0
                self.box[c, 2 * axis: 2 * axis + 2] = np.clip(self.box[c, 2 * axis: 2 * axis + 2], lo, max(hi, lo))

    def _recount(self, ids) -> None:
        """Rebuild the coverage and the areas from the cell shapes."""
        self.S[:] = self._rim
        bd.cover(self.phi, self.org, self.box, ids, self.S)
        self.area[ids] = [max(self._patch_area(c), 1.0) for c in ids]

    def _measure(self, ids) -> np.ndarray:
        out = np.zeros((self.cap, 8))
        bd.measure(self.phi, self.org, self.box, ids, self.S, out)
        self.xx[ids], self.xy[ids], self.yy[ids] = out[ids, 2:5].T
        self.r[ids] = np.sqrt(self.area[ids] / math.pi)
        self._measured = out
        return out

    def _patch_area(self, c: int) -> float:
        return float(self.phi[c].sum()) * GRID * GRID

    def _target(self, ids) -> tuple[np.ndarray, np.ndarray]:
        """Where the cell body belongs: the middle of the area it covers."""
        return self._measured[ids, 0] - self.pad, self._measured[ids, 1] - self.pad

    def _preferred_area(self, ids) -> np.ndarray:
        size = 0.55 + 0.45 * smooth(self.age[ids] / GROWTH_DUR)
        m = self.rounding(ids)
        full = math.pi * self.r0[ids] ** 2
        flat = full * size * (1.0 + SPREAD_AREA * self.spread[ids] + LEADER_AREA * self.leader[ids]
                              - RECOIL * np.minimum(self.shock[ids], 1.0) * self.edge[ids])
        ball = full * ROUND_R ** 2 * np.where(self.sister[ids] >= 0, 0.5 + 0.14 * self.apart(ids), 1.0)
        going, gone = smooth(self.leave[ids] / 16.0), smooth((self.leave[ids] - 14.0) / (EXTRUDE_DUR - 14.0))
        return ((1.0 - m) * flat + m * ball) * (1.0 - going * (0.80 + 0.195 * gone))

    def _move(self, ids, dt: float, crawl: np.ndarray, speed: float = 1.0) -> None:
        """Let all borders follow the forces on them for ``dt``."""
        par = np.zeros((self.cap, bd.N_PAR), np.float32)
        m = self.rounding(ids)
        par[ids, bd.CX], par[ids, bd.CY] = self.x[ids] + self.pad, self.y[ids] + self.pad
        par[ids, bd.UX], par[ids, bd.UY] = crawl[ids, 0], crawl[ids, 1]
        # The nucleus is the stiffest part of the cell
        c, s = np.cos(self.rot[ids]), np.sin(self.rot[ids])
        a, b = ((1.32 * self.nuc_axes[ids, k] * self.r0[ids]) ** -2.0 for k in (0, 1))
        par[ids, bd.SHAPE_XX] = a * c * c + b * s * s
        par[ids, bd.SHAPE_XY] = (a - b) * c * s
        par[ids, bd.SHAPE_YY] = a * s * s + b * c * c
        par[ids, bd.CORE] = 5.0 * (1.0 - m) * (1.0 - smooth(self.leave[ids] / 10.0)) * smooth(self.age[ids] / 30.0)
        ball = ROUND_R * self.r0[ids] * np.where(self.sister[ids] >= 0, 1.0 - 0.20 * self.apart(ids), 1.0)
        going = smooth(self.leave[ids] / 16.0)
        par[ids, bd.BALL] = np.maximum(m, going)
        par[ids, bd.RADIUS] = ball * (1.0 - going) + going * 0.42 * self.r0[ids] * (1.0 - 1.1 * smooth((self.leave[ids] - 14.0) / (EXTRUDE_DUR - 14.0)))
        # Sisters are pushed apart along the spindle axis
        gap = self.pole_offset(ids)
        par[ids, bd.CX] += gap[:, 0]
        par[ids, bd.CY] += gap[:, 1]
        par[ids, bd.RUFFLED] = self.edge[ids] * (1.0 - m)
        shock = np.minimum(self.shock[ids], 1.0)
        par[ids, bd.REACH] = self.r[ids] * 1.04 + self.lam[ids]
        par[ids, bd.PUSH] = PROTRUSION * speed * (1.0 - 1.5 * shock) * (1.0 + 0.6 * self.leader[ids])
        par[ids, bd.WOBBLE] = WOBBLE * (1.0 - 0.75 * np.maximum(m, going)) * min(1.0, 0.4 + 0.6 * speed)
        par[ids, bd.SPAN] = self.r[ids] * 1.30 + self.lam[ids]
        par[ids, bd.OFF_X], par[ids, bd.OFF_Y] = self.wobx[ids], self.woby[ids]
        area0 = np.ones(self.cap)
        area0[ids] = self._preferred_area(ids)
        rim = ids[self.edge[ids] > 0.3]
        cable = 1.0 - 0.9 * float(np.minimum(self.shock[rim], 1.0).mean()) if len(rim) else 1.0
        cable *= CABLE * (1.0 + RING_CABLE * self.ring) * min(1.0, 0.25 + 0.75 * speed)
        n_sub = max(1, math.ceil(dt / SUB_STEP))
        wob, act = (np.concatenate([a, a[:, : self.patch]], axis=1) for a in (self.wobble.now[0], ACTIVITY * self.activity.now[0]))
        bd.advance(self.phi, self.org, self.box, ids, par, area0, self.area, self.S, self._rim, wob, act, STIFFNESS, cable, dt, n_sub, self.scratch, *self._work)
        bd.recentre(self.phi, self.org, self.box, ids, np.empty((self.patch, self.patch), np.float32))
        self.strain[ids] = self.area[ids] / area0[ids]
        self._measure(ids)

    # ── Dynamics ──

    def step(self, dt: float, speed: float = 1.0, field=(0.0, 0.0), coarse: float = 1.0) -> None:
        """Advance everything by ``dt``.

        ``speed`` scales motility (1 = default migration speed without drugs), ``field`` is
        an additional drift from galvanotaxis, ``coarse`` the largest internal time step.
        """
        while dt > 1e-9:
            part = min(dt, coarse)
            self._advance(part, max(float(speed), 0.0), field)
            dt -= part
        self.version += 1

    def leap(self, dt: float, speed: float = 1.0) -> None:
        """Skip a long time that nobody watched.

        Cells are treated as discs that divide, spread into the gap and push each other
        apart; then they get new outlines.  Follow it by a few ordinary steps, which turn
        these into natural shapes.
        """
        self.kill(np.flatnonzero(self.alive & (self.leave >= 0.0)))
        for noise in (self.wobble, self.activity, self.texture, self.rough, self.packing):
            noise.step(dt)
        self._fluctuate(min(dt, 200.0))
        self.ruffle_phase += dt / RUFFLE_TIME
        ids = self._ids()
        self.age[ids] += dt
        self.r0[ids] = self.goal[ids]
        # Whoever was dividing has finished; others have divided until the sheet is dense again
        cells_fit = self.gnx * self.gny * GRID ** 2 * 1.06 / float(np.mean(math.pi * self.r0[ids] ** 2))
        missing = max(cells_fit - len(ids), 0.0) * (1.0 - math.exp(-9.0 * dt * self.division_rate))
        due = ids[(self.mit[ids] >= 0.0) & (self.sister[ids] < 0)]
        rest = np.setdiff1d(ids, due)
        big = rest[np.argsort(-self.area[rest] * self.rng.uniform(0.7, 1.3, len(rest)))]
        for i in np.concatenate([due, big[: int(missing)]]):
            if self.area[i] < 0.3 * math.pi * self.r_mean ** 2:
                continue
            j = self._split(int(i), 0.5 * math.atan2(2.0 * self.xy[i], self.xx[i] - self.yy[i]))
            self.born.append((int(i), j))
            for n in (i, j):
                self.r0[n] = self.goal[n]
                self.age[n] = self.rng.uniform(0.5, 1.0) * min(dt, 2.0 * GROWTH_DUR)
                self.x[n], self.y[n] = self._measured[n, 0] - self.pad, self._measured[n, 1] - self.pad
        ids = self._ids()
        self.sister[ids], self.mit[ids], self.since[ids] = -1, -1.0, 1e3
        for name in ("shock", "leader", "train", "lam", "gripx", "gripy", "polx", "poly", "vx", "vy"):
            getattr(self, name)[ids] = 0.0
        self.ahead[ids] = -1
        self.thin[ids] *= math.exp(-dt / THIN_TAU)

        # How far has the front come, compared with the width of the gap?
        gap = GRID * float(cv2.distanceTransform((self.S < 0.5).astype(np.uint8), cv2.DIST_L2, 5).max())
        done = min(max(dt - 10.0, 0.0) * speed * FRONT_SPEED / max(gap, 1.0), 1.0)
        x, y, r = self.x[ids] + self.pad, self.y[ids] + self.pad, self.r0[ids]
        room = 1.10 * math.sqrt(self.gnx * self.gny * GRID ** 2 / float((math.pi * r ** 2).sum()))
        r = r * (1.0 + max(room - 1.0, 0.0) * done)
        # The tissue beyond the grid gives no room
        wide, high = (self.gnx - 1) * GRID, (self.gny - 1) * GRID
        fixed = np.minimum(np.minimum(x, wide - x), np.minimum(y, high - y)) < 1.4 * self.r_mean
        x0, y0 = x[fixed], y[fixed]
        for _ in range(4 + int(20.0 * done)):
            _settle(x, y, r, 10)
            x[fixed], y[fixed] = x0, y0
        x, y = np.clip(x, 4.0, wide - 4.0), np.clip(y, 4.0, high - 4.0)
        bend = [cv2.resize(t, (self.gnx, self.gny), interpolation=cv2.INTER_LINEAR) * np.float32(0.16 * self.r_mean)
                for t in (self.texture.now[0], self.texture.now[1])]
        _tessellate(self.phi, self.org, self.box, ids, x, y, r, self.gny, self.gnx, 0.40 * self.r_mean if done < 1.0 else 200.0, *bend)
        self._recount(ids)
        out = self._measure(ids)
        self.x[ids], self.y[ids] = self._target(ids)
        self.edge[ids] = np.clip(out[ids, 7] / (0.42 * self.r0[ids]) - 0.9, 0.0, 1.0)
        self.spread[ids] = self.edge[ids]
        self.ext[ids] = self.outlines(ids)
        self._pick_mitoses()
        self.bare = self._bare_area()
        self._ripen(dt)
        self.version += 1

    def _advance(self, dt: float, speed: float, field) -> None:
        self._fluctuate(dt)
        pace = min(1.6, 0.35 + 0.65 * speed)
        for noise in (self.wobble, self.activity, self.texture, self.rough):
            noise.step(dt * pace)
        self.ruffle_phase += dt * pace / RUFFLE_TIME
        self.packing.step(dt)
        self._cycle(dt)
        ids = self._ids()
        out = self._measured
        self._polarise(ids, out[ids, 5], out[ids, 6], out[ids, 7], dt, speed)
        self._move(ids, dt, self._crawl(ids, dt, speed, field), speed)

        # The body, with nucleus and organelles, is dragged after the borders (critically damped)
        tx, ty = self._target(ids)
        ex, ey = tx - self.x[ids], ty - self.y[ids]
        far = np.maximum(np.hypot(ex, ey) / (FOLLOW_MAX * self.size), 1.0)
        w = 1.0 / FOLLOW_TAU
        e = math.exp(-w * dt)
        for pos, vel, d in ((self.x, self.vx, ex / far), (self.y, self.vy, ey / far)):
            u, v = -d, vel[ids]
            k = (v + w * u) * dt
            pos[ids] += (u + k) * e - u
            vel[ids] = (v - w * k) * e
        # Nuclei align with the long axis of their cell, slowly
        long = 0.5 * np.arctan2(2.0 * self.xy[ids], self.xx[ids] - self.yy[ids])
        lean = np.hypot(self.xx[ids] - self.yy[ids], 2.0 * self.xy[ids]) / (self.xx[ids] + self.yy[ids] + 1e-6)
        turn = np.sin(2.0 * (long - self.rot[ids])) * np.clip(2.5 * lean, 0.0, 1.0) * (self.mit[ids] < 0.0)
        self.rot[ids] += turn * (1.0 - math.exp(-dt / 25.0))

        self.ext[ids] += (self.outlines(ids) - self.ext[ids]) * (1.0 - math.exp(-dt / OUTLINE_TAU))
        self.bare = self._bare_area()
        self.open = self.bare > 0.0
        self.ring = 1.0 - float(smooth(self.bare / (RING_CELLS * math.pi * self.r_mean ** 2))) if self.open else 0.0
        self._ripen(dt)
        self._refill()

    def _crawl(self, ids, dt: float, speed: float, field) -> np.ndarray:
        """Velocity with which every body crawls."""
        x, y = self.x[ids], self.y[ids]
        calm = (1.0 - self.rounding(ids)) * (1.0 - np.minimum(self.shock[ids], 1.0))
        flow = np.empty((len(ids), 2))
        _neighbour_flow(x, y, self.r[ids], self.vx[ids], self.vy[ids], flow)
        turn = 1.0 - math.exp(-dt / POL_TAU)
        self.polx[ids] += turn * (flow[:, 0] - self.polx[ids])
        self.poly[ids] += turn * (flow[:, 1] - self.poly[ids])
        lead, edge = self.leader[ids], self.edge[ids] * self.spread[ids]
        push = speed * (EDGE_CRAWL * edge * (1.0 - lead) + LEADER_CRAWL * lead)
        norm = np.maximum(np.hypot(self.headx[ids], self.heady[ids]), 1e-6)
        roam = ROAM_SD * self.roam * min(speed, 1.5)
        ax = push * self.headx[ids] / norm + CONTACT_FOLLOWING * self.polx[ids] + roam * self.roamx[ids] + field[0]
        ay = push * self.heady[ids] / norm + CONTACT_FOLLOWING * self.poly[ids] + roam * self.roamy[ids] + field[1]
        tail = np.flatnonzero((self.ahead[ids] >= 0) & (self.train[ids] > 1e-3))
        if len(tail):                   # cells of a finger crawl after the one in front
            i, j = ids[tail], self.ahead[ids[tail]]
            dx, dy = self.x[j] - self.x[i], self.y[j] - self.y[i]
            d = np.hypot(dx, dy) + 1e-6
            k = TRAIN_CRAWL * speed * self.train[i] * np.clip(d / (self.r[i] + self.r[j]) - 0.35, 0.0, 1.0) / d
            ax[tail] += k * dx
            ay[tail] += k * dy
        out = np.zeros((self.cap, 2))
        hold = 1.0 - math.exp(-dt / ADHESION_TAU)
        for held, a, k in ((self.gripx, ax, 0), (self.gripy, ay, 1)):
            held[ids] += hold * (calm * a - held[ids])
            out[ids, k] = held[ids]
        return out

    def _polarise(self, ids, tx, ty, arc, dt: float, speed: float) -> None:
        """Edge cells flatten and extend lamellipodia; some of them become leaders."""
        self.shock[ids] *= np.exp(-dt / SHOCK_TAU * (0.4 + 0.6 * min(speed, 2.0)) * (1.0 + 1.5 * self.leader[ids]))
        dt *= 0.4 + 0.6 * min(speed, 2.0)       # drugs and motility also set how fast cells respond

        def _relax(a, goal, tau):
            a[ids] += (goal - a[ids]) * (1.0 - np.exp(-dt / tau))
        _relax(self.edge, np.clip(arc / (0.42 * self.r0[ids]) - 0.9, 0.0, 1.0), 4.0)
        edge = self.edge[ids]
        ready = 1.0 - smooth(self.shock[ids] / 0.7)
        size = np.maximum(np.hypot(tx, ty), 1e-9)
        for a, t in ((self.headx, tx), (self.heady, ty)):
            _relax(a, np.where(edge > 0.2, t / size, a[ids]), 10.0)

        goal = np.where((edge > 0.3) & (self.leader[ids] > 0.0) & self.open, 1.0, 0.0)
        if self.open:
            chosen = ids[goal > 0.0]
            cand = ids[(edge > 0.7) & (goal == 0.0) & (self.shock[ids] < 0.85) & (self.mit[ids] < 0.0)
                       & (self.r0[ids] > 0.92 * self.r_mean) & (self.leave[ids] < 0.0)]
            for i in self.rng.permutation(cand):
                if self.rng.random() >= LEADER_RATE * dt:
                    continue
                same = chosen[self.headx[chosen] * self.headx[i] + self.heady[chosen] * self.heady[i] > 0.0]
                if len(same) and np.hypot(self.x[same] - self.x[i], self.y[same] - self.y[i]).min() < LEADER_GAP * self.size:
                    continue
                if not (self._room_ahead(i) and self._protrudes(i, ids[edge > 0.5])):
                    continue
                self.leader[i] = 1e-3
                self._recruit(i, ids)
                chosen = np.append(chosen, i)
            ahead = np.array([self._room_ahead(i, 0.5) for i in chosen], bool)
            goal[np.isin(ids, chosen[ahead])] = 1.0
            goal[np.isin(ids, chosen[~ahead])] = 0.0
        _relax(self.leader, goal, LEADER_TAU)
        self.leader[ids[(goal == 0.0) & (self.leader[ids] < 1e-2)]] = 0.0

        # A train lasts as long as its leader, then it dissolves from the tip backwards
        tail = ids[self.ahead[ids] >= 0]
        front = self.ahead[tail]
        led = (self.leader[front] > 0.0) | (self.ahead[front] >= 0)
        self.train[ids] += -self.train[ids] * (1.0 - math.exp(-dt / LEADER_TAU))
        self.train[tail] += led * (1.0 - math.exp(-dt / LEADER_TAU))
        self.ahead[tail[~led & (self.train[tail] < 0.02)]] = -1

        lead = self.leader[ids]
        flat = 1.0 - self.rounding(ids)
        _relax(self.spread, edge * ready * flat, SPREAD_TAU)
        gain = self.spread[ids] > self.thin[ids]
        self.thin[ids] = np.where(gain, self.spread[ids], self.thin[ids])
        _relax(self.thin, self.spread[ids], THIN_TAU)
        reach = self.size * (LAM_EDGE + RING_LAM * self.ring + (LAM_LEADER - LAM_EDGE) * lead)
        _relax(self.lam, edge * ready * flat * reach, LAM_TAU * (1.0 - 0.45 * lead))

    def _room_ahead(self, i: int, share: float = 1.0) -> bool:
        """Whether a wide stretch of bare substrate lies in front of edge cell ``i``."""
        h = math.hypot(self.headx[i], self.heady[i]) + 1e-9
        d = self.r[i] + (LAM_EDGE + share * LEADER_ROOM * np.array([0.35, 0.7, 1.0])) * self.size
        return bool((self.coverage_at(self.x[i] + d * self.headx[i] / h, self.y[i] + d * self.heady[i] / h) < 0.3).all())

    def _protrudes(self, i: int, rim: np.ndarray) -> bool:
        """Whether edge cell ``i`` is not behind the cells of the same front around it."""
        dx, dy = self.x[rim] - self.x[i], self.y[rim] - self.y[i]
        ahead = dx * self.headx[i] + dy * self.heady[i]
        near = (np.hypot(dx, dy) < 5.0 * self.r_mean) & (self.headx[rim] * self.headx[i] + self.heady[rim] * self.heady[i] > 0.0)
        return bool(ahead[near].mean() < 0.15 * self.r_mean)

    def _recruit(self, i: int, live) -> None:
        """Line up the cells behind the new leader ``i`` that will follow it as a finger."""
        norm = math.hypot(self.headx[i], self.heady[i]) + 1e-9
        hx, hy = self.headx[i] / norm, self.heady[i] / norm
        for _ in range(int(self.rng.integers(TRAIN[0], TRAIN[1] + 1))):
            dx, dy = self.x[i] - self.x[live], self.y[i] - self.y[live]
            d = np.hypot(dx, dy) + 1e-6
            behind = (dx * hx + dy * hy) / d
            score = np.where((behind > 0.55) & (self.ahead[live] < 0) & (self.leader[live] == 0.0), d * (2.0 - behind), np.inf)
            k = int(np.argmin(score))
            if score[k] > 5.0 * self.r_mean:
                return
            self.ahead[live[k]] = i
            i = int(live[k])

    def _ripen(self, dt: float) -> None:
        """Cytoplasm flows into new lamellae; junctions mature where cells stay in contact."""
        if self.bare > 0.0:
            self.healing = True
        if not self.healing:
            return
        S = np.minimum(self.S, 1.0)
        near = cv2.GaussianBlur(S, (0, 0), 7.0 * self.size / GRID)
        a = 1.0 - math.exp(-dt / FILL_TAU)
        # Retraction takes the cytoplasm along at once, spreading does not
        self.fill += np.where(near > self.fill, np.float32(a), np.float32(1.0 - (1.0 - a) ** 3)) * (near - self.fill)
        goal = np.clip((near - 0.80) / 0.16, 0.0, 1.0)
        up, down = 1.0 - math.exp(-dt / JUNCTION_TAU), 1.0 - math.exp(-dt / JUNCTION_LOSS)
        self.mature += np.where(goal > self.mature, np.float32(up), np.float32(down)) * (goal - self.mature)
        if self.bare == 0.0 and self.mature.min() > 0.995 and self.fill.min() > 0.99:
            self.healing = False

    def _fluctuate(self, dt: float) -> None:
        """Confined random walks of nuclei and organelles, persistent motility; all with inertia."""
        rng = self.noise
        _sway(self.nucl_walk, self.nucl_walk_v, (45.0, 45.0, 80.0), dt, rng)
        _sway(self.nuc_drift, self.nuc_drift_v, DRIFT_TAU, dt, rng)
        _sway(self.nuc_wave, self.nuc_wave_v, np.repeat([50.0, 35.0, 24.0, 18.0], 2), dt, rng)
        _sway(self.ves_walk, self.ves_walk_v, (26.0, 22.0, 18.0), dt, rng)
        _sway(self.nuc_spin, self.nuc_spin_v, SPIN_TAU, dt, rng)
        self.rot += SPIN_SD * self.nuc_spin[:, 0] * dt
        a = math.exp(-dt / ROAM_TAU)
        for v in (self.roamx, self.roamy):
            v *= a
            v += math.sqrt(1.0 - a * a) * self.rng.standard_normal(self.cap)

    # ── Cell cycle ──

    def _cycle(self, dt: float) -> None:
        """Divisions of cells that have room, by rounding and splitting; extrusion of squeezed cells."""
        a = self.alive
        self.since[a] += dt
        self.age[a & (self.mit < 0.0)] += dt
        busy = a & (self.mit >= 0.0)
        split = busy & (self.mit < M_SPLIT) & (self.mit + dt >= M_SPLIT)
        self.mit[busy] += dt
        self.mit[busy & (self.mit >= M_FLAT)] = -1.0
        self.r0 += (self.goal - self.r0) * (1.0 - math.exp(-dt / GROWTH_DUR)) * (self.mit < 0.0)
        for i in np.flatnonzero(split):
            self._split(int(i), self.axis[i])
        a = self.alive
        going = a & (self.leave >= 0.0)
        self.leave[going] += dt
        closed = (self.area < 9.0) | (self.leave > 1.6 * EXTRUDE_DUR)          # the neighbours have met below it
        self.kill(np.flatnonzero(going & (self.leave >= 0.7 * EXTRUDE_DUR) & closed))
        a = self.alive
        calm = a & (self.leave < 0.0) & (self.mit < 0.0) & (self.strain > 0.0)
        tight = calm & (self.edge < 0.05)
        excess = np.clip((TIGHT - self.strain) / 0.1, 0.0, 3.0)
        self.leave[tight & (self.rng.random(self.cap) < dt * (EXTRUDE_RATE * excess + self.death_rate))] = 0.0
        ok = calm & (self.leave < 0.0) & (self.age >= GROWTH_DUR) & (self.leader == 0.0) & (self.shock < 0.2)
        room = np.clip((self.strain - GOOD_AREA) / 0.12, 0.0, 1.3)
        # Divisions come one after the other rather than in a burst
        spare = np.clip(1.5 - busy.sum() / (BUSY_SHARE * max(a.sum(), 1)), 0.0, 1.0)
        go = ok & (self.rng.random(self.cap) < self.division_rate * dt * room * spare * (1.0 + REGROW * self.thin))
        self.start_mitosis(np.flatnonzero(go))
        # The spindle aligns the condensing nucleus with the future division plane
        m = a & (self.mit >= 0.0) & (self.mit < M_SPLIT)
        turn = (self.axis[m] + 0.5 * math.pi - self.rot[m] + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        self.rot[m] += turn * (1.0 - math.exp(-dt / 4.0))

    def _pick_mitoses(self) -> None:
        """A few cells are about to divide at any time."""
        cx, cy = 0.5 * self.width, 0.5 * self.height
        far = np.maximum(np.abs(self.x - cx) / cx, np.abs(self.y - cy) / cy)
        inside = np.flatnonzero(self.alive & (self.mit < 0.0) & (self.leave < 0.0) & (self.edge < 0.1) & (far < 0.93))
        ripe = self.rng.permutation(inside)[: max(1, round(0.018 * len(inside)))]
        self.start_mitosis(ripe)
        self.mit[ripe] = self.rng.uniform(1.0, M_SPLIT - 6.0, len(ripe))

    def start_mitosis(self, ids) -> None:
        """Cells round up and divide along their long axis, more or less (Hertwig's rule)."""
        self.mit[ids] = 0.0
        long = 0.5 * np.arctan2(2.0 * self.xy[ids], self.xx[ids] - self.yy[ids])
        self.axis[ids] = long + self.rng.normal(0.0, 0.35, len(ids))

    def _split(self, i: int, axis: float) -> int:
        """Replace a cell by two sisters that together still cover exactly the same area."""
        j = self._allocate()
        for name in self._SCALARS:
            if name not in ("wobx", "woby"):
                getattr(self, name)[j] = getattr(self, name)[i]
        for name in ("nuc_form", "nuc_wave", "nuc_drift", "nuc_spin"):
            for n in (name, name + "_v"):
                getattr(self, n)[j] = getattr(self, n)[i]
        for name in ("nuc_axes", "nuc_off", "look", "ext", "vesicles", "ves_walk", "ves_walk_v"):
            getattr(self, name)[j] = getattr(self, name)[i]
        self.org[j], self.box[j] = self.org[i], self.box[i]
        c, s = math.cos(axis), math.sin(axis)
        k = np.arange(self.patch) * GRID
        cx, cy = self._measured[i, 0], self._measured[i, 1]
        along = (k[None, :] + self.org[i, 0] * GRID - cx) * c + (k[:, None] + self.org[i, 1] * GRID - cy) * s
        part = (1.0 / (1.0 + np.exp(np.clip(along / XI, -30.0, 30.0)))).astype(np.float32)
        lo, hi = (i, j) if i < j else (j, i)          # the sister with the lower index sits at the lower end
        whole = self.phi[i].copy()
        self.phi[lo], self.phi[hi] = whole * part, whole * (1.0 - part)
        for n in (i, j):
            self.age[n] = self.since[n] = 0.0
            self.area[n] = self._patch_area(n)
        # Daughters start alike and grow to different sizes
        for n in (i, j):
            self.goal[n] = 0.6 * self.r_mean * float(np.clip(math.exp(self.rng.normal(0.0, 0.17)), 0.7, 1.4)) + 0.4 * self.r0[i]
        self.sister[i], self.sister[j] = j, i
        self._measure(np.array([i, j]))
        return j

    def _refill(self) -> None:
        """Stretched cells of the reservoir outside the field of view split in two, unseen."""
        ids = self._ids()
        b = self.box[ids]
        x0, x1 = ((self.org[ids, 0] + b[:, k]) * GRID - self.pad for k in (0, 1))
        y0, y1 = ((self.org[ids, 1] + b[:, k]) * GRID - self.pad for k in (2, 3))
        far = 12.0                          # borders with cells in view must not show it either
        hidden = (x1 < -far) | (x0 > self.width + far) | (y1 < -far) | (y0 > self.height + far)
        for i in ids[hidden & (self.strain[ids] > 1.45) & (self.mit[ids] < 0.0)][:4]:
            j = self._split(int(i), 0.5 * math.atan2(2.0 * self.xy[i], self.xx[i] - self.yy[i]))
            self.sister[i] = self.sister[j] = -1
            for n in (i, j):
                self.mit[n], self.age[n], self.since[n] = -1.0, 2.0 * GROWTH_DUR, 1e3
                self.x[n], self.y[n] = self._measured[n, 0] - self.pad, self._measured[n, 1] - self.pad
                rank = self.look[n, 4]
                self._appearance(int(n))
                self.look[n, 4] = rank
        gone = ids[(self.area[ids] < 0.04 * math.pi * self.r_mean ** 2) & (self.leave[ids] < 0.0)]
        self.kill(gone)

    # ── Wounding ──

    def wound(self, dead: np.ndarray, cut: np.ndarray | None) -> None:
        """Remove the cells ``dead`` (mask over slots) and everything below ``cut``.

        ``cut`` is a boolean world map of destroyed area, or ``None`` if cells were torn
        out whole, as by a pipette tip.
        """
        self.kill(np.flatnonzero(dead & self.alive))
        ids = self._ids()
        if cut is not None:
            # A cut that reaches the rim of the world continues beyond it
            k = int(math.ceil(self.pad))
            wide = np.pad(cut, k, mode="edge").astype(np.uint8)
            sd = cv2.distanceTransform(1 - wide, cv2.DIST_L2, 5) - cv2.distanceTransform(wide, cv2.DIST_L2, 5)
            xs = np.clip(np.arange(self.gnx) * GRID - self.pad + k, 0, wide.shape[1] - 1).astype(int)
            ys = np.clip(np.arange(self.gny) * GRID - self.pad + k, 0, wide.shape[0] - 1).astype(int)
            keep = (1.0 / (1.0 + np.exp(np.clip(-sd[np.ix_(ys, xs)] / XI, -30.0, 30.0)))).astype(np.float32)
            for c in ids:
                a0, a1, b0, b1 = self.box[c]
                i0, j0 = self.org[c]
                mask = keep[j0 + b0:j0 + b1, i0 + a0:i0 + a1]
                if mask.min(initial=1.0) > 0.99:
                    continue
                part = self.phi[c, b0:b1, a0:a1]
                part *= mask
                # A cell that was cut in two survives as its larger piece
                n, lab, stat, _ = cv2.connectedComponentsWithStats((part > 0.3).astype(np.uint8))
                if n > 2:
                    big = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
                    part *= cv2.dilate((lab == big).astype(np.uint8), np.ones((3, 3), np.uint8))
                self.area[c] = self._patch_area(c)
        self.kill(ids[self.area[ids] < 0.10 * math.pi * self.r_mean ** 2])
        ids = self._ids()
        self._recount(ids)
        out = self._measure(ids)
        hit = ids[out[ids, 7] > 6.0]
        self.shock[hit] = np.maximum(self.shock[hit], self.rng.uniform(0.75, 1.3, len(hit)))
        self.edge[hit] = np.maximum(self.edge[hit], np.clip(out[hit, 7] / (0.42 * self.r0[hit]) - 0.9, 0.0, 1.0))
        size = np.maximum(np.hypot(out[hit, 5], out[hit, 6]), 1e-9)
        self.headx[hit], self.heady[hit] = out[hit, 5] / size, out[hit, 6] / size
        self.bare = self._bare_area()
        self.open = self.healing = True
        S = np.minimum(self.S, 1.0)
        near = cv2.GaussianBlur(S, (0, 0), 3.0 * self.size / GRID)
        np.minimum(self.fill, near, out=self.fill)          # torn cells are thick up to their margin
        self.version += 1
