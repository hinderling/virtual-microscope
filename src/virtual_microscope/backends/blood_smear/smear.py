"""The smear itself: which cell lies where, and how its neighbours bent it.

A drop of blood is pushed along a slide and dries within seconds. What an
examiner finds depends on where they look:

* thick part (``x < 0``): cells pile up, overlap and stack into rouleaux, dried
  plasma protein tints the glass between them;
* monolayer (``0 <= x < W``, the "world" with the requested cell counts): cells
  touch here and there, their central pallor is easy to read;
* feather edge (``x > W``): red cells are flattened, lose their pallor, press
  each other into polygons and end in ragged fingers. Large white cells were
  dragged there. Behind it: bare glass.

The slide has no border: it is generated tile by tile when the stage gets there.
Red cells are soft bodies described by a radius per direction. They are pushed
apart, flatten where they touch, keep their area, and wrap around the much
stiffer white cells. Some pairs simply dried on top of each other.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
from numba import njit

UM_PER_UNIT = 0.647  # a 7.5 um red cell is 11.6 world units wide
RBC_R = 5.8
K = 96  # directions per outline
STRIP = 18.0  # width of the seam strips shared by neighbouring tiles
THETA = np.linspace(0.0, 2.0 * np.pi, K, endpoint=False)
_COS, _SIN = np.cos(THETA), np.sin(THETA)

KINDS = (
    "normal", "sickle", "target", "spherocyte", "elliptocyte", "schistocyte",
    "polychromatic", "howell_jolly", "basophilic_stippling", "echinocyte",
    "teardrop", "stomatocyte",
)
KIND = {name: i for i, name in enumerate(KINDS)}
SICKLE_DISCS = 21

# Columns of RedCells.look (what the light sees; consumed by stain.raster_red)
(L_THICK, L_PALLOR, L_PIN, L_POUT, L_OX, L_OY, L_PASP, L_PANG, L_ASYM, L_ASYMANG,
 L_MOTTLE, L_TU, L_TV, L_EDGE, L_RIM, L_TARGET, L_WET, L_OPD) = range(18)
N_LOOK = 18


# ── Soft-body packing ────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, inline="always")
def fast_atan2(y, x):
    """atan2 in [0, 2 pi), good to 0.005 rad: enough to look up an outline."""
    ax, ay = abs(x), abs(y)
    big = max(ax, ay)
    if big < 1e-12:
        return 0.0
    a = min(ax, ay) / big
    s = a * a
    r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a
    if ay > ax:
        r = 1.5707963267948966 - r
    if x < 0.0:
        r = 3.141592653589793 - r
    if y < 0.0:
        r = 6.283185307179586 - r
    return r


@njit(cache=True, nogil=True, inline="always")
def outline_radius(R, i, ang):
    n = R.shape[1]
    t = ang * (n / 6.283185307179586)
    k = int(np.floor(t))
    f = t - k
    k = k % n
    k1 = k + 1 if k + 1 < n else 0
    return R[i, k] * (1.0 - f) + R[i, k1] * f


@njit(cache=True, nogil=True, inline="always")
def _pair_hash(a, b):
    """Symmetric pseudo-random number in [0, 1) for a pair of cell ids."""
    lo, hi = (a, b) if a < b else (b, a)
    h = (lo * 73856093) ^ (hi * 19349663)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFFF) / 1048576.0


@njit(cache=True, nogil=True)
def _find_pairs(x, y, rmax, mob, soft, reach, period):
    n = len(x)
    order = np.argsort(x)
    big = 0.0
    for i in range(n):
        big = max(big, rmax[i])
    out = np.empty((max(16, 12 * n), 2), dtype=np.int32)
    m = 0
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            dx = x[j] - x[i]
            if dx > rmax[i] + big + reach:
                break
            if mob[i] == 0.0 and mob[j] == 0.0 and soft[i] == 0.0 and soft[j] == 0.0:
                continue
            dy = y[j] - y[i]
            if period > 0.0:
                dy -= period * np.round(dy / period)
            lim = rmax[i] + rmax[j] + reach
            if dx * dx + dy * dy < lim * lim:
                if m == len(out):
                    grown = np.empty((2 * m, 2), dtype=np.int32)
                    grown[:m] = out
                    out = grown
                out[m, 0] = i
                out[m, 1] = j
                m += 1
    return out[:m]


@njit(cache=True, nogil=True)
def _settle(x, y, R, mob, uid, overlap, stack, pos, bond, pairs, n_iter, contact, period):
    """Cells slide apart until they only touch, unless the pair dried overlapping.

    Neighbours that are almost touching are drawn together: capillary bridges of
    the drying plasma leave chains and clusters with free glass in between.
    """
    n = len(x)
    fx, fy = np.zeros(n), np.zeros(n)
    for _ in range(n_iter):
        fx[:] = 0.0
        fy[:] = 0.0
        for q in range(len(pairs)):
            i, j = pairs[q, 0], pairs[q, 1]
            dx, dy = x[j] - x[i], y[j] - y[i]
            if period > 0.0:
                dy -= period * np.round(dy / period)
            d = np.sqrt(dx * dx + dy * dy) + 1e-9
            corr = 0.0
            if stack[i] >= 0 and stack[i] == stack[j]:
                gap = abs(int(pos[i]) - int(pos[j]))
                if gap == 1:
                    corr = (bond[i if pos[i] < pos[j] else j] - d) * 0.5
                else:
                    want = 0.86 * gap * bond[i]
                    if d < want:
                        corr = (want - d) * 0.25
            else:
                a = fast_atan2(dy, dx)
                s = outline_radius(R, i, a) + outline_radius(R, j, a + np.pi)
                p = 0.5 * (overlap[i] + overlap[j])
                h = _pair_hash(uid[i], uid[j])
                want = s * (0.52 + 0.42 * h / p) if h < p else s * contact
                if d < want:
                    corr = (want - d) * 0.5
                elif d < s + 1.0 and h >= p:
                    corr = -(d - want) * 0.03
            if corr != 0.0:
                tot = mob[i] + mob[j]
                if tot > 0.0:
                    c = 2.0 * corr / d / tot
                    fx[i] -= dx * c * mob[i]
                    fy[i] -= dy * c * mob[i]
                    fx[j] += dx * c * mob[j]
                    fy[j] += dy * c * mob[j]
        for i in range(n):
            f = np.sqrt(fx[i] ** 2 + fy[i] ** 2)
            k = 0.7 if f < 1.0 else 0.7 / f
            x[i] += fx[i] * k
            y[i] += fy[i] * k


@njit(cache=True, nogil=True)
def _press(x, y, R, rest, soft, uid, overlap, stack, pairs, n_iter, period):
    """Touching membranes give way: each outline retreats by its share of the
    penetration, the rest of the cell bulges to keep its area."""
    n, k_n = R.shape
    step = 6.283185307179586 / k_n
    cs, sn = np.empty(k_n), np.empty(k_n)
    for k in range(k_n):
        cs[k], sn[k] = np.cos(k * step), np.sin(k * step)
    area0 = np.empty(n)
    for i in range(n):
        s = 0.0
        for k in range(k_n):
            s += rest[i, k] * rest[i, k]
        area0[i] = s
    cut = np.zeros((n, k_n), dtype=np.float32)
    touched = np.zeros(n, dtype=np.uint8)
    u, v = np.empty(k_n), np.empty(k_n)
    sector = int(1.15 / step)
    for _ in range(n_iter):
        cut[:] = 0.0
        for q in range(len(pairs)):
            a, b = pairs[q, 0], pairs[q, 1]
            if stack[a] >= 0 and stack[a] == stack[b]:
                continue
            if _pair_hash(uid[a], uid[b]) < 0.5 * (overlap[a] + overlap[b]):
                continue
            for side in range(2):
                i, j = (a, b) if side == 0 else (b, a)
                if soft[i] <= 0.0:
                    continue
                w = soft[i] / (soft[i] + soft[j])
                dx, dy = x[j] - x[i], y[j] - y[i]
                if period > 0.0:
                    dy -= period * np.round(dy / period)
                k0 = int(fast_atan2(dy, dx) / step + 0.5)
                for kk in range(k0 - sector, k0 + sector + 1):
                    k = kk % k_n
                    px, py = R[i, k] * cs[k] - dx, R[i, k] * sn[k] - dy
                    rho = np.sqrt(px * px + py * py)
                    pen = outline_radius(R, j, fast_atan2(py, px)) + 0.05 - rho
                    if pen > 0.0:
                        touched[i] = 1
                        if pen * w > cut[i, k]:
                            cut[i, k] = pen * w
        for i in range(n):
            if touched[i] == 0:
                continue
            for k in range(k_n):
                u[k] = R[i, k] - 0.6 * cut[i, k] - rest[i, k]
            for _s in range(2):  # bending stiffness of the membrane
                for k in range(k_n):
                    v[k] = 0.5 * u[k] + 0.25 * (u[k - 1] + u[(k + 1) % k_n])
                for k in range(k_n):
                    u[k] = v[k]
            area = 0.0
            per = 0.0
            for k in range(k_n):
                r = max(0.25 * rest[i, k], rest[i, k] + 0.985 * u[k])
                R[i, k] = r
                area += r * r
                per += 2.0 * r
            grow = 0.35 * (area0[i] - area) / per
            for k in range(k_n):
                if cut[i, k] <= 0.0:
                    R[i, k] += grow


@njit(cache=True, nogil=True)
def covered_by(px, py, x, y, R):
    """Index of the first outline that contains each point, or -1."""
    out = np.full(len(px), -1, dtype=np.int32)
    for q in range(len(px)):
        for i in range(len(x)):
            dx, dy = px[q] - x[i], py[q] - y[i]
            if abs(dx) < 22.0 and abs(dy) < 22.0:
                if dx * dx + dy * dy < outline_radius(R, i, fast_atan2(dy, dx)) ** 2:
                    out[q] = i
                    break
    return out


# ── Containers ───────────────────────────────────────────────────────────────

@dataclass
class RedCells:
    x: np.ndarray
    y: np.ndarray
    R: np.ndarray  # (n, K) outline after pressing
    kind: np.ndarray
    uid: np.ndarray
    overlap: np.ndarray
    look: np.ndarray  # (n, N_LOOK)
    dye: np.ndarray  # (n, 3) optical density of a full-thickness cell in R, G, B
    discs: np.ndarray  # (n, SICKLE_DISCS, 3) relative x, y, r (sickles only)
    stack: np.ndarray
    pos: np.ndarray
    bond: np.ndarray

    def __len__(self):
        return len(self.x)

    def take(self, idx, dy=0.0):
        d = {k: v[idx] for k, v in self.__dict__.items()}
        d["y"] = d["y"] + dy
        return RedCells(**d)

    @staticmethod
    def join(parts):
        return RedCells(**{k: np.concatenate([p.__dict__[k] for p in parts])
                           for k in parts[0].__dict__})


@dataclass
class WhiteCell:
    kind: str
    x: float
    y: float
    radius: float
    R: np.ndarray
    seed: int


@dataclass
class Blobs:
    """Platelets, stain grains and dust: small bodies with an own outline."""
    x: np.ndarray
    y: np.ndarray
    R: np.ndarray
    body: np.ndarray  # (n, 3) OD of the matrix
    grain: np.ndarray  # (n, 3) OD of the granules
    look: np.ndarray  # (n, 6) texture u, v, halo, OPD, edge width, height above the cells

    def __len__(self):
        return len(self.x)

    @staticmethod
    def join(parts):
        return Blobs(**{k: np.concatenate([p.__dict__[k] for p in parts])
                        for k in parts[0].__dict__})


@dataclass
class Tile:
    red: RedCells
    white: list = field(default_factory=list)
    ghosts: list = field(default_factory=list)  # smudge cells: not counted as white cells
    platelets: Blobs | None = None
    dirt: Blobs | None = None
    stacks: list = field(default_factory=list)
    dots: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))  # red cell inclusions


# ── Outlines ─────────────────────────────────────────────────────────────────

def _harmonics(rng, n, amps, k0=2):
    """Sum of random low harmonics: (n, K) relative outline modulation."""
    out = np.zeros((n, K))
    for i, a in enumerate(amps):
        amp = a * np.abs(rng.normal(0.0, 1.0, (n, 1)))
        ph = rng.uniform(0, 2 * np.pi, (n, 1))
        out += amp * np.cos((k0 + i) * THETA[None] + ph)
    return out


def _smooth_ring(a, n):
    for _ in range(n):
        a = 0.5 * a + 0.25 * (np.roll(a, 1, -1) + np.roll(a, -1, -1))
    return a


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _schistocyte(rng):
    """Red cell fragments: helmets, triangles and small pointed pieces."""
    r = RBC_R * rng.uniform(0.72, 0.98)
    phi = rng.uniform(0, 2 * np.pi)
    style = rng.random()
    if style < 0.5:  # helmet: a bite torn off, two horns left
        d = r * rng.uniform(0.10, 0.42)
        dt = _wrap(THETA - phi)
        c = np.cos(dt)
        half = np.arccos(d / r)
        chord = np.where(c > 0.05, d / np.maximum(c, 0.05), 1e9)
        chord = chord * (1.0 - rng.uniform(0.05, 0.25) * np.cos(np.clip(dt / half, -1, 1) * np.pi / 2))
        out = np.minimum(r * (1 + 0.05 * np.cos(2 * dt + rng.uniform(0, 6))), chord)
        for sgn, h in ((-1, rng.uniform(0.05, 0.30)), (1, rng.uniform(0.0, 0.22))):
            out = out + r * h * np.exp(-(_wrap(dt - sgn * half) / 0.20) ** 2)
        return _smooth_ring(out, 2)
    if style < 0.8:  # triangle with drawn-out corners
        c = np.sort(rng.uniform(-0.35, 0.35, 3) + np.arange(3) * 2 * np.pi / 3) + phi
        out = np.full(K, 0.62 * r)
        for a in c:
            out += r * rng.uniform(0.38, 0.75) * np.exp(-np.abs(_wrap(THETA - a) / rng.uniform(0.34, 0.50)) ** 1.5)
        return _smooth_ring(out, 3)
    out = 0.55 * r * (1 + _harmonics(rng, 1, (0.10, 0.06, 0.03))[0])
    out = out + r * rng.uniform(0.2, 0.55) * np.exp(-(_wrap(THETA - phi) / 0.3) ** 2)
    return _smooth_ring(out, 2)


def _echinocyte(rng):
    """Burr cell: many short, blunt, not quite evenly spaced projections."""
    n = int(rng.integers(11, 18))
    c = (np.arange(n) + rng.normal(0, 0.16, n)) * 2 * np.pi / n + rng.uniform(0, 6)
    out = np.full(K, 0.90)
    for a in c:
        out += rng.uniform(0.04, 0.16) * np.exp(-(_wrap(THETA - a) / rng.uniform(0.09, 0.15)) ** 2)
    return RBC_R * rng.uniform(0.86, 0.98) * out * (1 + _harmonics(rng, 1, (0.03, 0.015))[0])


def _sickle(rng):
    """Polymerised haemoglobin stretches the cell into a bent spindle.

    Returns the discs that build it and the star-shaped outline used for packing."""
    half = rng.uniform(6.6, 9.8)
    width = rng.uniform(1.55, 2.75)
    bend = rng.uniform(0.10, 0.62) * rng.choice([1.0, 1.0, 1.0, 0.25])
    kink = rng.normal(0, 0.10)
    s = np.linspace(-1, 1, SICKLE_DISCS)
    skew = rng.uniform(-0.25, 0.25)
    t = np.clip(s + skew * (1 - s * s), -1, 1)
    w = width * np.maximum(1 - np.abs(t) ** rng.uniform(1.6, 2.6), 0) ** rng.uniform(0.75, 1.05)
    w = np.maximum(w * (1 + 0.05 * np.sin(5 * s + rng.uniform(0, 6))), rng.uniform(0.12, 0.3))
    ang = 1.5 * bend * s + kink * np.sin(np.pi * s)  # tangent angle along the arc
    ds = half * 2 / (SICKLE_DISCS - 1)
    x, y = np.cumsum(np.cos(ang)) * ds, np.cumsum(np.sin(ang)) * ds
    rot = rng.uniform(0, 2 * np.pi)
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    x, y = x * np.cos(rot) - y * np.sin(rot), x * np.sin(rot) + y * np.cos(rot)
    proj = x[:, None] * _COS + y[:, None] * _SIN
    off2 = (x * x + y * y)[:, None] - proj * proj
    reach = np.where(off2 < (w * w)[:, None], proj + np.sqrt(np.maximum((w * w)[:, None] - off2, 0)), 0)
    outline = np.maximum(reach.max(0), 0.8)
    return np.stack([x, y, w], 1), _smooth_ring(outline, 1)


def _rest_outline(rng, kind):
    """Unstressed outline of one unusual red cell."""
    if kind == "schistocyte":
        return _schistocyte(rng)
    if kind == "echinocyte":
        return _echinocyte(rng)
    wob = 1 + _harmonics(rng, 1, (0.02, 0.012, 0.007, 0.005))[0]
    if kind == "elliptocyte":
        a = RBC_R * rng.uniform(1.14, 1.42)
        b = a * rng.uniform(0.46, 0.70)
        t = THETA - rng.uniform(0, np.pi)
        return a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2) * wob * (1 + 0.04 * np.cos(t))
    if kind == "teardrop":
        t = _wrap(THETA - rng.uniform(0, 2 * np.pi))
        tail = rng.uniform(0.45, 1.05) * np.exp(-np.abs(t / rng.uniform(0.20, 0.30)) ** 1.35)
        return RBC_R * 0.90 * (1 + 0.10 * np.cos(t) + tail) * wob
    size = {"spherocyte": rng.uniform(0.70, 0.82), "polychromatic": rng.uniform(1.08, 1.22),
            "target": rng.uniform(1.0, 1.12)}.get(kind, rng.normal(1.0, 0.045))
    return RBC_R * size * wob


# ── Red cell appearance ──────────────────────────────────────────────────────

# Optical density of eosin-stained haemoglobin and of the RNA-tinted young cell
HB = np.array([0.135, 0.420, 0.375])
HB_YOUNG = np.array([0.190, 0.410, 0.330])


def _appearance(rng, kinds, flat, wet):
    n = len(kinds)
    L = np.zeros((n, N_LOOK), dtype=np.float32)
    L[:, L_THICK] = rng.normal(1.0, 0.085, n).clip(0.76, 1.28) * (1 - 0.06 * flat)
    # Pallor: from a faint dimple to a wide, clean window. Lost where cells dried flat.
    depth = rng.beta(4.5, 2.6, n) * 0.92
    L[:, L_PALLOR] = depth * (1 - 0.93 * flat)
    L[:, L_POUT] = rng.normal(0.74, 0.07, n).clip(0.52, 0.90)
    L[:, L_PIN] = L[:, L_POUT] * rng.uniform(0.0, 0.55, n) ** 1.3
    off = np.abs(rng.normal(0, 0.085, n))
    a = rng.uniform(0, 2 * np.pi, n)
    L[:, L_OX], L[:, L_OY] = off * np.cos(a), off * np.sin(a)
    L[:, L_PASP] = 1 + np.abs(rng.normal(0, 0.16, n))
    L[:, L_PANG] = rng.uniform(0, np.pi, n)
    L[:, L_ASYM] = np.abs(rng.normal(0, 0.10, n)).clip(0, 0.30)
    # Plasma drained in one direction: the thicker side is mostly the same one.
    L[:, L_ASYMANG] = rng.normal(0.6, 0.9, n)
    L[:, L_MOTTLE] = rng.uniform(0.035, 0.085, n)
    L[:, L_TU], L[:, L_TV] = rng.random(n), rng.random(n)
    L[:, L_EDGE] = rng.uniform(0.55, 0.95, n)
    L[:, L_RIM] = rng.uniform(0.02, 0.13, n) + 0.05 * flat
    L[:, L_WET] = wet
    L[:, L_OPD] = rng.uniform(0.85, 1.15, n)
    dye = HB[None] * (1 + np.stack([rng.normal(0, 0.035, n), rng.normal(0, 0.012, n), rng.normal(0, 0.022, n)], 1))

    for i, k in enumerate(kinds):
        name = KINDS[k]
        if name == "spherocyte":
            L[i, L_THICK] *= 1.30
            L[i, L_PALLOR] = 0.0
            L[i, L_EDGE] = rng.uniform(1.3, 2.0)  # a ball, not a disc
            L[i, L_ASYM] *= 0.4
        elif name == "sickle":
            L[i, L_THICK] *= 1.18
            L[i, L_PALLOR] = 0.0
        elif name == "schistocyte":
            L[i, L_THICK] *= 1.12
            L[i, L_PALLOR] *= rng.choice([0.0, 0.0, 0.45])
        elif name == "target":
            L[i, L_TARGET] = rng.uniform(0.35, 0.95)
            L[i, [L_OX, L_OY]] = rng.normal(0, 0.065, 2)
            L[i, L_PASP] = 1 + abs(rng.normal(0, 0.28))
            L[i, L_PALLOR] = rng.uniform(0.72, 0.92)
            L[i, L_POUT] = rng.uniform(0.78, 0.86)
            L[i, L_PIN] = rng.uniform(0.32, 0.56)
        elif name == "polychromatic":
            L[i, L_PALLOR] *= 0.25
            L[i, L_THICK] *= 0.95
            mix = rng.uniform(0.35, 0.95)
            dye[i] = HB * (1 - mix) + HB_YOUNG * mix
        elif name == "echinocyte":
            L[i, L_PALLOR] *= 0.75
            L[i, L_MOTTLE] = 0.12
        elif name == "stomatocyte":
            L[i, L_PASP] = rng.uniform(1.9, 3.0)
            L[i, L_POUT], L[i, L_PIN] = 0.80, rng.uniform(0.0, 0.22)
            L[i, L_PALLOR] = rng.uniform(0.7, 0.9)
        elif name in ("elliptocyte", "teardrop"):
            L[i, L_PALLOR] *= 0.9
        elif name in ("howell_jolly", "basophilic_stippling"):
            L[i, L_PALLOR] *= 0.7
    return L, dye.astype(np.float32)


# ── White cell and platelet outlines ─────────────────────────────────────────

WHITE_OUTLINE = {  # relative low-harmonic roughness, softness against red cells
    "neutrophil": ((0.028, 0.022, 0.015, 0.012, 0.008), 0.10),
    "lymphocyte": ((0.030, 0.018, 0.010, 0.006, 0.004), 0.16),
    "monocyte": ((0.055, 0.042, 0.034, 0.024, 0.016), 0.38),
    "eosinophil": ((0.028, 0.022, 0.016, 0.010, 0.008), 0.10),
    "basophil": ((0.034, 0.026, 0.018, 0.012, 0.010), 0.14),
    "smudge": ((0.24, 0.12, 0.06, 0.04, 0.03), 0.55),
}


def _tiny_outline(rng, n, r, rough=(0.16, 0.10, 0.08, 0.06, 0.05)):
    """Irregular outline for platelets, grains and dust; r is (n,)."""
    m = 1 + _harmonics(rng, n, rough)
    return (np.asarray(r)[:, None] * np.maximum(m, 0.45)).astype(np.float32)


# ── The slide ────────────────────────────────────────────────────────────────

def _ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Smear:
    """Lazily generated, endless slide. The tile (0, 0) carries the exact counts."""

    def __init__(self, size, n_rbc, n_wbc, n_platelets, white_types, differential,
                 abnormal, rouleaux_fraction, seed, featured=None):
        self.W = float(size)
        self.n_rbc, self.n_wbc, self.n_platelets = int(n_rbc), int(n_wbc), int(n_platelets)
        self.white_types = white_types
        self.differential = differential
        self.abnormal = dict(abnormal)
        self.abnormal.setdefault("polychromatic", 0.010)
        self.rouleaux_fraction = float(rouleaux_fraction)
        self.seed = int(seed)
        self.featured = list(featured or [])
        self._tiles: dict = {}
        self._strips: dict = {}
        self._making = threading.Lock()
        self._wanted: list = []
        self._worker = None

    # -- zones along the smear ------------------------------------------------

    def density(self, x):
        t = np.asarray(x) / self.W
        return np.where(t < 0, 1.12 + 1.15 * _ramp(-t / 1.4), np.where(t < 1, 1.12 - 0.24 * t, 0.88))

    def overlap(self, x):
        t = np.asarray(x) / self.W
        return np.where(t < 0, 0.17 + 0.55 * _ramp(-t / 1.1), 0.17 - 0.12 * np.clip(t, 0, 1))

    def flatness(self, x):
        """0 = biconcave with pallor, 1 = dried flat as at the feather edge."""
        return _ramp((np.asarray(x) / self.W - 1.0) / 0.42)

    def edge(self, y, j=0):
        """Where the smear ends (x), with fingers; continuous across tiles."""
        W, t = self.W, np.asarray(y) / self.W
        f = t - np.floor(t)
        fixed = np.random.default_rng([self.seed, 77])
        own = np.random.default_rng([self.seed, 78, j & 0xFFFF])
        out = np.full(np.shape(t), 1.52)
        for h in (1, 2, 3, 5, 8, 13):
            a = fixed.normal(0, 0.075) / h ** 0.55
            out = out + a * np.sin(2 * np.pi * h * f + fixed.uniform(0, 6.28))
            b = own.normal(0, 0.10) / h ** 0.45
            out = out + b * np.sin(np.pi * f) ** 2 * np.sin(2 * np.pi * h * f + own.uniform(0, 6.28))
        return np.clip(out, 1.2, 1.9) * W

    def height(self, x, y):
        """Height of the cells above the nominal focus (um): glass is never perfectly
        flat and the film gets thicker. Zero where the slide is first looked at."""
        ph = np.random.default_rng([self.seed, 92]).uniform(0, 6.28, 4)

        def h(x, y):
            u, v = x / 512.0, y / 512.0
            return (0.16 * np.sin(5.1 * u + 1.7 * v + ph[0]) + 0.13 * np.sin(1.9 * u - 5.7 * v + ph[1])
                    + 0.07 * np.sin(9.3 * u + 7.1 * v + ph[2]) + 0.45 * _ramp(-x / self.W / 1.4))

        return float(h(x, y) - h(0.5 * self.W, 0.5 * self.W))

    # -- red cells --------------------------------------------------------------

    def _rng(self, tag, k=0, j=0):
        return np.random.default_rng([self.seed, tag, k & 0xFFFF, j & 0xFFFF])

    def _seed_red(self, rng, n, x0, x1, y0, y1, keep_out):
        """n random positions: denser towards the thick end, with free patches."""
        if n <= 0:
            return np.zeros(0), np.zeros(0)
        gx = np.linspace(x0, x1, 65)
        cdf = np.cumsum(self.density(0.5 * (gx[1:] + gx[:-1])))
        cdf = np.concatenate([[0], cdf / cdf[-1]])
        waves = [(rng.normal(0, 1), *(rng.normal(0, 1, 2) * 2 * np.pi / rng.uniform(45, 130)), rng.uniform(0, 6.28))
                 for _ in range(14)]
        xs, ys = [], []
        for attempt in range(60):
            m = 3 * n + 16
            x, y = np.interp(rng.random(m), cdf, gx), rng.uniform(y0, y1, m)
            lump = sum(a * np.sin(kx * x + ky * y + p) for a, kx, ky, p in waves) / np.sqrt(7.0)
            ok = rng.random(m) < np.clip(0.55 + 0.27 * lump * (1 - 0.45 * np.clip(-x / self.W, 0, 1)), 0.10, 1.0)
            for wx, wy, wr in keep_out:
                ok &= (x - wx) ** 2 + (y - wy) ** 2 > (wr + 2.0) ** 2
            xs.append(x[ok]), ys.append(y[ok])
            if sum(map(len, xs)) >= n:
                break
        x, y = np.concatenate(xs)[:n], np.concatenate(ys)[:n]
        if len(x) < n:  # white cells everywhere: accept any place
            m = n - len(x)
            x = np.concatenate([x, rng.uniform(x0, x1, m)])
            y = np.concatenate([y, rng.uniform(y0, y1, m)])
        return x, y

    def _make_red(self, rng, x, y, kinds):
        n = len(x)
        flat = self.flatness(x) if n else np.zeros(0)
        # Drying artefact ("water artefact"): refractile holes, in patches
        ph = np.random.default_rng([self.seed, 91]).uniform(0, 6.28, 4)
        patch = (np.sin(x / 61 + ph[0]) + np.sin(y / 53 + ph[1]) + np.sin((x + y) / 83 + ph[2])
                 + np.sin((x - 1.7 * y) / 97 + ph[3]))
        wet = np.where((patch > 2.55) & (rng.random(n) < 0.62), rng.uniform(0.35, 1.0, n), 0.0)
        look, dye = _appearance(rng, kinds, flat, wet)
        r0 = RBC_R * rng.normal(1.0, 0.045, n)[:, None] * (1 + 0.07 * flat[:, None])
        rest = r0 * (1 + _harmonics(rng, n, (0.020, 0.017, 0.010, 0.006, 0.004)))
        # Pulled along by the spreading film: weak common elongation
        el = (np.abs(rng.normal(0, 0.05, n)) * np.where(rng.random(n) < 0.07, 2.4, 1.0))[:, None]
        rest *= 1 + el * np.cos(2 * (THETA[None] - rng.normal(0.25, 0.7, (n, 1))))
        discs = np.zeros((n, SICKLE_DISCS, 3), dtype=np.float32)
        for i in np.flatnonzero(kinds):
            name = KINDS[kinds[i]]
            if name == "sickle":
                discs[i], rest[i] = _sickle(rng)
            else:
                rest[i] = _rest_outline(rng, name)
        return RedCells(
            x=np.asarray(x, float).copy(), y=np.asarray(y, float).copy(), R=rest.astype(np.float32),
            kind=np.asarray(kinds, np.int8), uid=rng.integers(1, 2**31 - 1, n),
            overlap=self.overlap(x).astype(np.float64) if n else np.zeros(0), look=look, dye=dye,
            discs=discs, stack=np.full(n, -1, np.int64), pos=np.zeros(n, np.int64), bond=np.zeros(n))

    def _pack(self, red, frozen=None, white=(), period=0.0):
        """Settle `red` among frozen neighbours and white cells, then press outlines."""
        n = len(red)
        nw, nf = len(white), 0 if frozen is None else len(frozen)
        if n == 0:
            return
        cat = np.concatenate
        fz = frozen if nf else red.take(slice(0, 0))
        x = cat([red.x, fz.x, [w.x for w in white]])
        y = cat([red.y, fz.y, [w.y for w in white]])
        wR = np.array([w.R for w in white], np.float32).reshape(nw, K)
        R = cat([red.R, fz.R, wR]).astype(np.float32)
        rest = R.copy()
        mob = cat([np.ones(n), np.zeros(nf + nw)])
        soft = cat([np.where(red.kind == KIND["sickle"], 0.0, 1.0) * np.where(red.kind == KIND["spherocyte"], 0.3, 1.0),
                    np.zeros(nf), [WHITE_OUTLINE[w.kind][1] for w in white]]).astype(np.float64)
        soft[:n] = np.maximum(soft[:n], 1e-3)
        uid = cat([red.uid, fz.uid, [w.seed for w in white]]).astype(np.int64)
        overlap = cat([red.overlap, fz.overlap, np.full(nw, -1.0)])  # nothing lies on a white cell
        stack = cat([red.stack, fz.stack, np.full(nw, -1)]).astype(np.int64)
        pos = cat([red.pos, fz.pos, np.zeros(nw, np.int64)]).astype(np.int64)
        bond = cat([red.bond, fz.bond, np.zeros(nw)])
        for n_iter, contact in ((30, 1.0), (30, 0.97), (30, 0.94)):
            pairs = _find_pairs(x, y, R.max(1).astype(np.float64), mob, soft, 3.5, period)
            _settle(x, y, R, mob, uid, overlap, stack, pos, bond, pairs, n_iter, contact, period)
        # Sickles are stiff polymers: they push, but keep their own shape.
        soft[:n][red.kind == KIND["sickle"]] = 0.0
        pairs = _find_pairs(x, y, R.max(1).astype(np.float64), np.zeros(len(x)), soft, 0.3, period)
        _press(x, y, R, rest, soft, uid, overlap, stack, pairs, 40, period)
        red.x[:], red.y[:], red.R[:] = x[:n], y[:n], R[:n]
        for i, w in enumerate(white):
            w.R = R[n + nf + i].copy()

    def _random_kinds(self, rng, n):
        kinds, u, acc = np.zeros(n, np.int8), rng.random(n), 0.0
        for name, frac in self.abnormal.items():
            if name in KIND and frac > 0:
                kinds[(u >= acc) & (u < acc + frac)] = KIND[name]
                acc += float(frac)
        return kinds

    def _seam(self, which, k):
        """Strip of cells shared by all tiles of a column: 'V' its left seam
        (periodic in y), 'H' its lower seam (the same for every row)."""
        key = (which, k)
        if key not in self._strips:
            W, S = self.W, STRIP
            rng = self._rng(1 if which == "V" else 2, k)
            box = (k * W, k * W + S, 0.0, W) if which == "V" else (k * W + S, (k + 1) * W, 0.0, S)
            xm = np.linspace(box[0], box[1], 33)
            n = int(round(self.n_rbc / W**2 * float(self.density(xm).mean()) * (box[1] - box[0]) * (box[3] - box[2])))
            if box[0] > 1.95 * W:
                n = 0
            x, y = self._seed_red(rng, n, *box, ())
            red = self._make_red(rng, x, y, self._random_kinds(rng, n))
            if which == "V":
                self._pack(red, period=W)
            else:
                red = self._cut_edge(red, 0)
                self._pack(red, frozen=self._near_seams(k, 0, (-S, 2 * S)))
            self._strips[key] = red
        return self._strips[key]

    def _near_seams(self, k, j, yspan):
        """Copies of the vertical seams left and right of tile k that reach into yspan."""
        parts = []
        for kk in (k, k + 1):
            v = self._seam("V", kk)
            for dj in (-1, 0, 1):
                yy = v.y + dj * self.W
                parts.append(v.take((yy > yspan[0] - 20) & (yy < yspan[1] + 20), (j + dj) * self.W))
        return RedCells.join(parts)

    def _cut_edge(self, red, j):
        """Remove cells beyond the feather edge."""
        if len(red) == 0 or red.x.max() < 1.15 * self.W:
            return red
        return red.take(red.x < self.edge(red.y, j))

    # -- whole tiles --------------------------------------------------------------

    def tile(self, k, j):
        t = self._tiles.get((k, j))
        if t is None:
            with self._making:
                t = self._tiles.get((k, j))  # the background thread may have been faster
                if t is None:
                    t = self._make_tile(k, j)
                    if len(self._tiles) > 60:  # a long walk over the slide: forget the oldest
                        self._tiles.pop(next(iter(self._tiles)))
                    self._tiles[(k, j)] = t
        return t

    def prepare(self, keys):
        """Make tiles in the background, so that the stage never stops at a seam.

        A tile depends on the seed and its place only, so who makes it, and when,
        changes nothing in the picture."""
        self._wanted = [key for key in keys if key not in self._tiles]
        if self._wanted and (self._worker is None or not self._worker.is_alive()):
            self._worker = threading.Thread(target=self._work, name="blood-smear-tiles", daemon=True)
            self._worker.start()

    def _work(self):
        while wanted := self._wanted:
            self.tile(*wanted.pop(0))

    def _place_white(self, rng, k, j):
        W, S = self.W, STRIP
        x0, x1 = k * W + S + 17, (k + 1) * W - 17
        y0, y1 = j * W + S + 17, (j + 1) * W - 17
        if x1 <= x0:
            x0 = x1 = (k + 0.5) * W
        if y1 <= y0:
            y0 = y1 = (j + 0.5) * W
        home = (k, j) == (0, 0)
        names = list(self.differential)
        frac = np.array([max(0.0, float(self.differential[t])) for t in names])
        frac = frac / (frac.sum() or 1.0)
        spots = []
        if home:
            types, left = [], self.n_wbc
            for i, t in enumerate(names):
                c = left if i == len(names) - 1 else min(left, int(round(frac[i] * self.n_wbc)))
                types += [t] * c
                left -= c
            rng.shuffle(types)
            for i, (t, fx, fy) in enumerate(self.featured[: self.n_wbc]):
                types[i] = t
                spots.append((fx, fy))
            if types and not spots:  # something to look at where the stage starts, even at 100x
                a = rng.uniform(0, 2 * np.pi)
                spots.append((W / 2 + 27 * np.cos(a), W / 2 + 27 * np.sin(a)))
        else:
            n = int(rng.poisson(self.n_wbc * (1.0 if k <= 0 else 0.75))) if k <= 1 else 0
            types = [names[i] for i in rng.choice(len(names), n, p=frac)]
        ghosts = [] if (k > 1 or self.n_wbc == 0) else ["smudge"] * int(
            home and self.n_wbc >= 8 or (not home and rng.random() < 0.4))
        out = []
        for i, t in enumerate(types + ghosts):
            radius = (self.white_types[t]["size_um"] / 2 / UM_PER_UNIT) * rng.uniform(0.93, 1.07)
            if t == "lymphocyte" and rng.random() < 0.25:  # large lymphocyte
                radius *= rng.uniform(1.12, 1.35)
            if i < len(spots):
                x, y = spots[i]
            else:
                best, x, y = -1.0, x0, y0
                for _ in range(30):
                    cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
                    if k == 1:  # large cells collect along the feather edge
                        e = float(self.edge(cy, j)) - 12
                        if rng.random() < 0.55:
                            cx = e - abs(rng.normal(0, 26))
                        cx = float(np.clip(min(cx, e), x0, x1))
                    gap = min([np.hypot(cx - o.x, cy - o.y) - o.radius - radius for o in out] or [1e9])
                    if gap > best:
                        best, x, y = gap, cx, cy
                    if gap > 14:
                        break
            rough, _ = WHITE_OUTLINE[t]
            R = radius * (1 + _harmonics(rng, 1, rough)[0])
            out.append(WhiteCell(t, float(x), float(y), float(radius), R.astype(np.float32),
                                 int(rng.integers(1, 2**31 - 1))))
        return [w for w in out if w.kind != "smudge"], [w for w in out if w.kind == "smudge"]

    def _make_tile(self, k, j):
        W, S = self.W, STRIP
        rng = self._rng(3, k, j)
        home = (k, j) == (0, 0)
        if k > 1:  # behind the feather edge: bare glass
            red = self._seam("V", 0).take(slice(0, 0))
            t = Tile(red=red)
            t.platelets = self._make_platelets(rng, t, k, j)
            t.dirt = self._make_dirt(rng, t, k, j)
            return t
        white, ghosts = self._place_white(rng, k, j)
        v, h = self._seam("V", k), self._seam("H", k)
        x0, x1, y0, y1 = k * W + S, (k + 1) * W, j * W + S, (j + 1) * W
        xm = np.linspace(x0, x1, 33)
        if home:
            n = max(0, self.n_rbc - len(v) - len(h))
        else:
            n = int(round(self.n_rbc / W**2 * float(self.density(xm).mean()) * (x1 - x0) * (y1 - y0)))
        keep_out = [(w.x, w.y, w.radius) for w in white + ghosts]
        x, y = self._seed_red(rng, n, x0, x1, y0, y1, keep_out)
        if home:
            kinds = self._exact_kinds(rng, n, v, h)
        else:
            kinds = self._random_kinds(rng, n)
            if k == 1:  # slow drying at the edge crenates some cells
                kinds[(kinds == 0) & (rng.random(n) < 0.035 * self.flatness(x))] = KIND["echinocyte"]
        red = self._make_red(rng, x, y, kinds)
        if k == 1:
            red = self._cut_edge(red, j)
        frac = self.rouleaux_fraction if k >= 0 else max(self.rouleaux_fraction, 0.16 if k == -1 else 0.30)
        stacks = self._stack_coins(rng, red, frac, keep_out, home)
        frozen = RedCells.join([self._near_seams(k, j, (0.0, W)),
                                h.take(slice(None), j * W), h.take(slice(None), (j + 1) * W)])
        self._pack(red, frozen, white + ghosts)
        for s in stacks:
            s["center"] = (float(red.x[s["indices"]].mean()), float(red.y[s["indices"]].mean()))
        tile = Tile(red=RedCells.join([red, v.take(slice(None), j * W), h.take(slice(None), j * W)]),
                    white=white, ghosts=ghosts, stacks=stacks)
        tile.dots = self._make_inclusions(rng, tile.red)
        tile.platelets = self._make_platelets(rng, tile, k, j)
        tile.dirt = self._make_dirt(rng, tile, k, j)
        return tile

    def _exact_kinds(self, rng, n, v, h):
        """Kinds of the interior cells so that the whole tile has the requested fractions."""
        kinds = np.zeros(n, np.int8)
        free = rng.permutation(n)
        at = 0
        for name, frac in self.abnormal.items():
            if name not in KIND or frac <= 0:
                continue
            code = KIND[name]
            want = int(round(float(frac) * self.n_rbc)) - int((v.kind == code).sum()) - int((h.kind == code).sum())
            want = int(np.clip(want, 0, n - at))
            kinds[free[at: at + want]] = code
            at += want
        return kinds

    def _stack_coins(self, rng, red, fraction, keep_out, home):
        """Turn a fraction of the cells into rouleaux: chains of overlapping coins."""
        want = int(fraction * (self.n_rbc if home else len(red)))
        pool = list(rng.permutation(np.flatnonzero(red.kind == 0)))
        stacks = []
        while want >= 3 and len(pool) >= 3:
            m = min(want, len(pool), int(rng.choice([4, 5, 6, 7, 8, 10, 13])))
            if want - m in (1, 2):
                m = min(want, len(pool))
            idx = [int(pool.pop()) for _ in range(m)]
            want -= m
            step = RBC_R * 2 * rng.uniform(0.30, 0.50)
            ang, turn = rng.uniform(0, 2 * np.pi), rng.normal(0, 0.13)
            x, y = red.x[idx[0]], red.y[idx[0]]
            for _ in range(12):
                if all(np.hypot(x - a, y - b) > r + 16 for a, b, r in keep_out):
                    break
                x, y = red.x[int(rng.integers(len(red)))], red.y[int(rng.integers(len(red)))]
            for q, i in enumerate(idx):
                red.x[i], red.y[i] = x, y
                red.stack[i], red.pos[i] = int(red.uid[idx[0]]), q
                red.bond[i] = step * rng.uniform(0.70, 1.35)
                t = THETA - ang
                squeeze = rng.uniform(0.80, 0.92)  # coins lean against each other
                red.R[i] = RBC_R * 1.03 / np.sqrt((np.cos(t) / squeeze) ** 2 + np.sin(t) ** 2) \
                    * (1 + _harmonics(rng, 1, (0.012, 0.010, 0.006))[0])
                red.look[i, L_THICK] *= 0.72
                red.look[i, L_PALLOR] *= 0.45
                red.look[i, L_RIM] += 0.14
                x += np.cos(ang) * red.bond[i]
                y += np.sin(ang) * red.bond[i]
                ang += turn + rng.normal(0, 0.16)
            stacks.append({"indices": idx, "center": (0.0, 0.0),
                           "angle_deg": float(np.degrees(ang) % 180.0), "n_cells": m})
        return stacks

    def _make_inclusions(self, rng, red):
        """Howell-Jolly bodies (one round DNA remnant, off-centre) and basophilic
        stippling (many fine blue RNA dots). Rows: x, y, r, OD r, g, b, DNA."""
        rows = []
        for i in np.flatnonzero(red.kind == KIND["howell_jolly"]):
            a, rho = rng.uniform(0, 2 * np.pi), rng.uniform(0.35, 0.68)
            r = rho * red.R[i, int(a / (2 * np.pi) * K) % K]
            rows.append((red.x[i] + r * np.cos(a), red.y[i] + r * np.sin(a), rng.uniform(0.62, 0.92), 0.95, 1.30, 0.42, 0.7))
        for i in np.flatnonzero(red.kind == KIND["basophilic_stippling"]):
            for _ in range(int(rng.integers(30, 90))):
                a, rho = rng.uniform(0, 2 * np.pi), 0.88 * np.sqrt(rng.random())
                r = rho * red.R[i, int(a / (2 * np.pi) * K) % K]
                q = rng.uniform(0.12, 0.72)
                rows.append((red.x[i] + r * np.cos(a), red.y[i] + r * np.sin(a), rng.uniform(0.16, 0.38),
                             0.70 * q, 0.62 * q, 0.20 * q, 0.0))
        return np.array(rows, float).reshape(-1, 7)

    # -- platelets, stain and dirt --------------------------------------------------

    def _make_platelets(self, rng, tile, k, j):
        W = self.W
        n = self.n_platelets if (k, j) == (0, 0) else int(rng.poisson(self.n_platelets * (1.0 if k < 1 else 0.7))) if k <= 1 else 0
        red, white = tile.red, tile.white + tile.ghosts
        x, y = np.empty(n), np.empty(n)
        clump = None
        for i in range(n):
            if clump is None or clump[2] <= 0:
                clump = None
                if rng.random() < 0.16:
                    clump = [0.0, 0.0, int(rng.integers(2, 7))]
            for attempt in range(40):
                if clump is not None and clump[0]:
                    px, py = clump[0] + rng.normal(0, 2.6), clump[1] + rng.normal(0, 2.6)
                else:
                    px, py = rng.uniform(k * W + 4, (k + 1) * W - 4), rng.uniform(j * W + 4, (j + 1) * W - 4)
                if any(np.hypot(px - w.x, py - w.y) < w.radius * 1.12 + 1.5 for w in white):
                    continue
                on = len(red) and covered_by(np.array([px]), np.array([py]), red.x, red.y, red.R)[0] >= 0
                close = i > 0 and np.min(np.hypot(px - x[:i], py - y[:i])) < 2.2
                if not close and (not on or rng.random() < 0.05):
                    break
            x[i], y[i] = px, py
            if clump is not None:
                if not clump[0]:
                    clump[0], clump[1] = px, py
                clump[2] -= 1
        r = np.where(rng.random(n) < 0.05, rng.uniform(3.0, 4.2, n), rng.uniform(1.45, 2.5, n))
        on = covered_by(x, y, red.x, red.y, red.R) >= 0 if len(red) and n else np.zeros(n, bool)
        look = np.stack([rng.random(n), rng.random(n), np.where(on, rng.uniform(0.5, 0.9, n), 0.0),
                         rng.uniform(0.35, 0.6, n), rng.uniform(0.5, 0.8, n), np.zeros(n)], 1).astype(np.float32)
        tone = rng.normal(1, 0.14, (n, 1)).clip(0.6, 1.4)
        body = np.array([[0.150, 0.250, 0.090]]) * tone * rng.normal(1, 0.06, (n, 3))
        grain = np.array([[0.44, 0.86, 0.32]]) * tone * rng.uniform(0.6, 1.15, (n, 1))
        R = _tiny_outline(rng, n, r, (0.12, 0.07, 0.045, 0.03, 0.02, 0.02))
        return Blobs(x, y, R, body.astype(np.float32), grain.astype(np.float32), look)

    def _make_dirt(self, rng, tile, k, j):
        """Stain precipitate, protein crumbs and dust: sparse, and rarely on a cell."""
        W = self.W
        area = (W / 512.0) ** 2
        rows = []

        def add(x, y, r, body, opd, height, edge=0.5):
            rows.append((x, y, r, body, opd, height, edge))

        def anywhere():
            return rng.uniform(k * W, (k + 1) * W), rng.uniform(j * W, (j + 1) * W)

        purple = np.array([1.05, 1.55, 0.72])
        for _ in range(int(rng.poisson(2.2 * area))):  # precipitated dye, above the cells
            x, y = anywhere()
            for _ in range(int(rng.integers(3, 16))):
                add(x + rng.normal(0, 3.4), y + rng.normal(0, 2.6), rng.lognormal(-0.75, 0.45),
                    purple * rng.uniform(0.4, 1.0), 0.5, rng.uniform(0.55, 1.1), 0.35)
        for _ in range(int(rng.poisson(120 * area))):  # crumbs of protein and lysed cells in the film
            x, y = anywhere()
            c = np.array([[0.10, 0.16, 0.07], [0.16, 0.15, 0.06], [0.07, 0.13, 0.12]])[rng.integers(3)]
            add(x, y, rng.lognormal(-0.70, 0.45), c * rng.lognormal(0.0, 0.5), 0.12, rng.uniform(-0.1, 0.3), 0.5)
        for _ in range(int(rng.poisson(7 * area))):  # refractile dust, colourless
            x, y = anywhere()
            add(x, y, rng.lognormal(-0.15, 0.4), np.array([0.22, 0.22, 0.24]) * rng.uniform(0.4, 1.2),
                0.9, rng.uniform(0.8, 2.6), 0.4)
        n = len(rows)
        if n == 0:
            z = np.zeros((0, 3), np.float32)
            return Blobs(np.zeros(0), np.zeros(0), np.zeros((0, K), np.float32), z, z, np.zeros((0, 6), np.float32))
        x, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        body = np.array([r[3] for r in rows], np.float32)
        look = np.zeros((n, 6), np.float32)
        look[:, 0:2] = rng.random((n, 2))
        look[:, 3] = [r[4] for r in rows]
        look[:, 4] = [r[6] for r in rows]
        look[:, 5] = [r[5] for r in rows]
        # Dirt does not sit on white cells: they must stay readable
        ok = np.ones(n, bool)
        for w in tile.white:
            ok &= np.hypot(x - w.x, y - w.y) > w.radius * 1.2 + 3
        R = _tiny_outline(rng, n, np.array([r[2] for r in rows]).clip(0.25, 2.6))
        return Blobs(x[ok], y[ok], R[ok], body[ok], np.zeros((int(ok.sum()), 3), np.float32), look[ok])
