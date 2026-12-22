"""Mechanically coupled epithelial monolayer: vertex-free tissue model + raster kernels.

Every cell (cycling or quiescent) is one soft particle ``(x, y, r)``.

* **Mechanics** — overdamped soft repulsion / cadherin-like adhesion between
  neighbours.  A cell that rounds up shrinks its substrate footprint, so its
  neighbours creep in; daughters that respread grow theirs and shove the
  neighbours back out.  Dividing cells take part as two rigidly linked lobes.
* **Shape** — cell territories are the additively weighted Voronoi partition of
  the particles, with a finite spreading reach.  Flat cells therefore share
  exactly one border (never overlap), and bare glass shows only where nobody
  can reach.
  Junctions hold neighbours onto a rounding cell: the ownership function of a
  round cell is steep, which pins the shared border to its circular rim.  The
  adjoining edges are dragged inwards and wrap around it, and bulge outwards
  again ahead of respreading daughters.
* **Separation** — sisters do not adhere to each other at first.  They push off and
  crawl apart, the contact peels open into a gap between two curved trailing edges
  (filled by neighbours where these can reach), and a new junction forms later.
* **Fluctuations**: outlines, nuclei, nucleoli, organelles and the cytoplasmic texture
  perform confined random walks, so nothing inside a cell is ever quite still.
  Nucleoli and organelles lie at individual depths around the focal plane.
* **Homeostasis** — each division adds one cell; crowding-induced extrusion
  (Eisenhoffer et al. 2012) of the most compressed quiescent cell removes one.

Distances are world pixels throughout.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit

# Particle states
FREE = 0        # unused array slot
CELL = 1        # flat / rounding / respreading cell, drawn by ``raster_cells``
DIVIDING = 2    # position holder of a dumbbell drawn by the dividing-cell renderer
RESERVED = 3    # daughter whose appearance exists but which is still inside its mother

REACH = 20.0          # how far a flat cell can spread beyond its nominal radius
CLEFT = 5.0           # footprint priority of raised cells -> cleft of ~CLEFT/2 to neighbours
CLING = 6.0           # how tightly neighbours wrap around a round cell (0 = straight borders)
BULGE_YOUNG = 0.5     # residual roundness of a freshly respread daughter ...
BULGE_DECAY = 30.0    # ... and the steps over which it relaxes into a polygon
LOOSE = 1.4           # unevenness of the cleft around a raised cell, relative to its own
CHROMATIN = 0.024     # optical path of chromatin texture
EDGE_MAX = 7.0        # border distances are only resolved up to this value
CONTACT = 0.952       # hexagonal packing distance / (r_i + r_j) at equal area
N_DIR = 16            # angular samples of the cell outline
N_GRAN = 58           # granules per cell
N_NUCL = 4            # max nucleoli per cell

# Thermal / active fluctuations: (standard deviation, correlation time in steps)
SHAPE_SD = np.repeat([0.034, 0.024, 0.016, 0.010], 2)   # outline harmonics 2..5 (cos, sin) / radius
SHAPE_TAU = np.repeat([45.0, 32.0, 24.0, 18.0], 2)
MOTHER_ROUGHNESS = 0.5                  # metaphase cells are rounder than separating daughters
CAGE_SD, CAGE_TAU = 0.30, 2.5           # organelle rattling inside its cytoskeletal cage ...
HOP_SD, HOP_TAU = 1.5, 110.0            # ... and slow wandering of the cage (world px)
ROD_SD, ROD_TAU = 0.35, 70.0            # mitochondrial orientation (rad)
NUCL_SD, NUCL_TAU = 0.05, 45.0          # nucleolus position / nuclear radius
DEPTH_SD, DEPTH_TAU = 0.25, 80.0        # nucleolus depth / DEPTH_UM
DRIFT_SD, DRIFT_TAU = 0.045, 60.0       # nucleus position / cell radius
SPIN_SD, SPIN_TAU = 0.007, 25.0         # nuclear rotation (rad / step)
DEPTH_UM = 2.0                          # organelles lie within +- this depth of the focal plane

# Post-mitotic separation of sister cells ("active dewetting")
PEEL_IN, PEEL_HOLD, PEEL_OUT = 8.0, 50.0, 45.0   # steps: detach, crawl apart, re-form a junction
PEEL_PUSH = 0.30      # extra preferred distance between detached sisters
PEEL_GAP = 4.0        # width of the gap between their trailing edges (world px)
PEEL_SKIRT = 3.0      # thin margin of a trailing edge, over which neighbours can still attach
RUFFLE_TAU = 45.0     # steps over which a daughter keeps its irregular mitotic outline

# Nuclear envelope: outline harmonics 2..5 relative to the ellipse
NUC_SD = np.repeat([0.040, 0.030, 0.016, 0.009], 2)

GROWTH_DUR = 90.0     # steps for a daughter to grow back to full area
EXTRUDE_DUR = 60.0    # steps for an extruding cell to leave the layer
DAUGHTER_SIZE = 0.72  # daughter radius / mature radius (area ~ 1/2)

# Optical thickness of the cell body.  Shared with the dividing-cell renderer so
# rounding -> furrow -> respreading hand over without a jump.
FLAT_EDGE = 0.12
FLAT_LAMELLA = 0.10
FLAT_BUMP = 0.30
DOME_EDGE = 0.16
DOME_H = 1.70

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="furrow-raster")


def _smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


_NOISE_POOL: np.ndarray | None = None


def _gauss(rng: np.random.Generator, shape: tuple) -> np.ndarray:
    """Normal deviates cut from a shared pool at a random offset (~10x faster than drawing)."""
    global _NOISE_POOL
    if _NOISE_POOL is None:
        _NOISE_POOL = np.random.default_rng(77).standard_normal(1 << 20, dtype=np.float32)
    n = int(np.prod(shape))
    if n >= len(_NOISE_POOL):
        return rng.standard_normal(shape, dtype=np.float32)
    k = int(rng.integers(len(_NOISE_POOL) - n))
    return _NOISE_POOL[k:k + n].reshape(shape)


@njit(cache=True)
def _decay_and_kick(x, a, b, noise):
    """In place ``x = a * x + b * noise``; ``a`` and ``b`` vary along the last axis."""
    m = a.shape[0]
    for i in range(x.shape[0]):
        for k in range(m):
            x[i, k] = x[i, k] * a[k] + b[k] * noise[i, k]


def _diffuse(x: np.ndarray, tau, dt: float, rng: np.random.Generator) -> None:
    """Advance unit-variance Ornstein-Uhlenbeck processes (Brownian motion in a trap)."""
    a = np.exp(-dt / np.asarray(tau, dtype=np.float32), dtype=np.float32)
    b = np.sqrt(np.float32(1.0) - a * a)
    m = a.size
    _decay_and_kick(x.reshape(-1, m), np.atleast_1d(a), np.atleast_1d(b), _gauss(rng, x.shape).reshape(-1, m))


class CytosolNoise:
    """Cytoplasmic texture that churns in place instead of being carried around.

    Every step the periodic (fine, coarse) tiles decay a little and receive a randomly
    shifted, randomly signed copy of themselves.  Statistics stay constant while each
    spot performs its own random walk; fine structure is renewed faster, as in diffusion.
    """

    TAU = 10.0, 36.0

    def __init__(self, tiles: tuple[np.ndarray, np.ndarray], world_px: float, seed: int):
        self.base = tiles
        self.now = tiles
        self.world_px = float(world_px)
        self.rng = np.random.default_rng(int(seed) * 6007 + 31)
        self._scaled: tuple | None = None
        self._chromatin: tuple | None = None

    def step(self, dt: float) -> None:
        if dt <= 0.0:
            return
        new = []
        for tile, base, tau in zip(self.now, self.base, self.TAU):
            a = math.exp(-dt / tau)
            dy, dx = self.rng.integers(0, base.shape[0], 2)
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            kick = np.roll(base, (int(dy), int(dx)), (0, 1))
            new.append(cv2.addWeighted(tile, a, kick, sign * math.sqrt(1.0 - a * a), 0.0))
        self.now = tuple(new)

    def chromatin(self, scale: float) -> np.ndarray:
        """Static texture for nuclei: chromatin is far less mobile than the cytosol."""
        if self._chromatin is None or self._chromatin[0] != scale:
            n = max(16, int(round(self.world_px * scale)))
            mix = 0.45 * self.base[0] + 0.89 * self.base[1]
            self._chromatin = (scale, cv2.resize(mix, (n, n), interpolation=cv2.INTER_AREA if n < len(mix) else cv2.INTER_LINEAR))
        return self._chromatin[1]

    def at(self, scale: float) -> tuple[np.ndarray, np.ndarray]:
        """Current tiles resampled to ``scale`` output px per world px."""
        now, cached = self.now, self._scaled
        if cached is not None and cached[0] is now and cached[1] == scale:
            return cached[2]
        n = max(16, int(round(self.world_px * scale)))
        interp = cv2.INTER_AREA if n < now[0].shape[0] else cv2.INTER_LINEAR
        out = tuple(cv2.resize(a, (n, n), interpolation=interp) for a in now)
        self._scaled = (now, scale, out)
        return out


# ── Mechanics ────────────────────────────────────────────────────────────────

@njit(cache=True)
def _neighbour_pairs(px, py, pr, parent, ia, ib):
    """List interacting pairs ``a < b`` via a uniform grid; returns their number.

    Pairs come out in lexicographic order, exactly as from a double loop over all
    particles, so force sums do not depend on the grid.
    """
    n = px.shape[0]
    if n < 2:
        return 0
    # Bins as wide as the longest interaction, so the 3 x 3 neighbourhood suffices
    size = 3.0 * CONTACT * pr.max() + 6.0
    x0, y0 = px.min(), py.min()
    nx = int((px.max() - x0) / size) + 1
    ny = int((py.max() - y0) / size) + 1
    head = np.full(nx * ny, -1, np.int64)
    link = np.empty(n, np.int64)
    col = np.empty(n, np.int64)
    row = np.empty(n, np.int64)
    for a in range(n - 1, -1, -1):      # reversed, so that every bin lists ascending indices
        col[a] = int((px[a] - x0) / size)
        row[a] = int((py[a] - y0) / size)
        k = row[a] * nx + col[a]
        link[a] = head[k]
        head[k] = a
    npair = 0
    for a in range(n):
        first = npair
        for j in range(max(row[a] - 1, 0), min(row[a] + 2, ny)):
            for i in range(max(col[a] - 1, 0), min(col[a] + 2, nx)):
                b = head[j * nx + i]
                while b >= 0:
                    if b > a and parent[a] != parent[b]:
                        cut = 1.5 * CONTACT * (pr[a] + pr[b]) + 6.0
                        dx = px[b] - px[a]
                        dy = py[b] - py[a]
                        if dx * dx + dy * dy < cut * cut and npair < ia.shape[0]:
                            # Insertion sort among the partners of ``a``
                            k = npair
                            while k > first and ib[k - 1] > b:
                                ib[k] = ib[k - 1]
                                k -= 1
                            ib[k] = b
                            ia[npair] = a
                            npair += 1
                    b = link[b]
    return npair


@njit(cache=True)
def relax_particles(px, py, pr, weight, mobility, parent, sister, peel, n_iter, mu, x0, y0, x1, y1, crowd):
    """Overdamped relaxation of soft particles, in place.

    Particles sharing a ``parent`` move as one rigid body.  ``weight`` < 1 keeps two
    still-overlapping lobes from pushing twice as hard as one cell.  ``crowd`` receives the
    summed overlap of each particle, i.e. how hard it is being squeezed.  ``sister`` is the
    index of the sister particle (-1: none), which is repelled with strength ``peel``.
    """
    n = px.shape[0]
    max_pairs = 24 * n + 16
    ia = np.empty(max_pairs, np.int64)
    ib = np.empty(max_pairs, np.int64)
    fx = np.empty(n)
    fy = np.empty(n)
    npair = 0
    for it in range(n_iter):
        if it % 10 == 0:
            npair = _neighbour_pairs(px, py, pr, parent, ia, ib)
        fx[:] = 0.0
        fy[:] = 0.0
        crowd[:] = 0.0
        for k in range(npair):
            a = ia[k]
            b = ib[k]
            dx = px[b] - px[a]
            dy = py[b] - py[a]
            d = math.sqrt(dx * dx + dy * dy) + 1e-6
            rest = CONTACT * (pr[a] + pr[b])
            if sister[a] == b and peel[a] > 0.0:
                far = rest * (1.0 + PEEL_PUSH * peel[a])
                f = far - d if d < far else (1.0 - peel[a]) * min(0.0, far - d)
            elif d < rest:
                f = rest - d
                crowd[a] += f
                crowd[b] += f
            else:
                s = (d - rest) / (0.5 * rest + 1e-6)
                if s >= 1.0:
                    continue
                f = -0.5 * (d - rest) * (1.0 - s)
            f *= weight[a] * weight[b]
            ux = dx / d * f
            uy = dy / d * f
            fx[a] -= ux
            fy[a] -= uy
            fx[b] += ux
            fy[b] += uy
        for a in range(n):
            if px[a] < x0:
                fx[a] += x0 - px[a]
            elif px[a] > x1:
                fx[a] += x1 - px[a]
            if py[a] < y0:
                fy[a] += y0 - py[a]
            elif py[a] > y1:
                fy[a] += y1 - py[a]
        a = 0
        while a < n:
            # Linked lobes are stored consecutively
            if a + 1 < n and parent[a + 1] == parent[a]:
                mx = 0.5 * (fx[a] + fx[a + 1]) / weight[a]
                my = 0.5 * (fy[a] + fy[a + 1]) / weight[a]
                fx[a] = fx[a + 1] = mx
                fy[a] = fy[a + 1] = my
                a += 2
            else:
                a += 1
        for a in range(n):
            px[a] += mu * mobility[a] * fx[a]
            py[a] += mu * mobility[a] * fy[a]


@njit(cache=True)
def cell_extents(idx, px, py, w, r, cut, mh, bulge, out):
    """Distance from each listed cell's centre to its outline in ``N_DIR`` directions."""
    n = px.shape[0]
    for m in range(idx.shape[0]):
        i = idx[m]
        for k in range(N_DIR):
            out[m, k] = cut[i]
        for j in range(n):
            if j == i:
                continue
            dx = px[j] - px[i]
            dy = py[j] - py[i]
            d2 = dx * dx + dy * dy
            if d2 > 150.0 * 150.0:
                continue
            q = w[j] - w[i]
            num = d2 - q * q
            if num <= 0.0:
                continue
            rim = r[j] + 1.5
            for k in range(N_DIR):
                th = 2.0 * math.pi * k / N_DIR
                along = dx * math.cos(th) + dy * math.sin(th)
                den = 2.0 * (q + along)
                inv = den / num if den > 1e-6 else 0.0
                # Towards a round neighbour the outline runs up to its circular rim
                h2 = d2 - along * along
                arc = 0.0
                if along > 0.0 and h2 < rim * rim:
                    arc = 1.0 / max(along - math.sqrt(rim * rim - h2), 1.0)
                inv = (1.0 - bulge[j]) * inv + bulge[j] * arc
                if inv > 1e-6:
                    t = max(1.0 / inv, mh[i] * r[i])
                    if t < out[m, k]:
                        out[m, k] = t


# ── Raster kernels ───────────────────────────────────────────────────────────

@njit(cache=True, fastmath=True, inline="always")
def _tile_pair(tile_a, tile_b, u, v):
    """Periodic bilinear sample of two equally sized tiles at pixel position (u, v)."""
    n = tile_a.shape[0]
    fu = math.floor(u)
    fv = math.floor(v)
    au = np.float32(u - fu)
    av = np.float32(v - fv)
    i0 = int(fu) % n
    j0 = int(fv) % n
    i1 = i0 + 1 if i0 + 1 < n else 0
    j1 = j0 + 1 if j0 + 1 < n else 0
    one = np.float32(1.0)
    w00 = (one - au) * (one - av)
    w01 = au * (one - av)
    w10 = (one - au) * av
    w11 = au * av
    return (
        tile_a[j0, i0] * w00 + tile_a[j0, i1] * w01 + tile_a[j1, i0] * w10 + tile_a[j1, i1] * w11,
        tile_b[j0, i0] * w00 + tile_b[j0, i1] * w01 + tile_b[j1, i0] * w10 + tile_b[j1, i1] * w11,
    )


@njit(cache=True, fastmath=True)
def sample_texture(tile_f, tile_c, h, w, u0, v0):
    """Bilinearly sample both texture tiles on an ``h x w`` pixel patch."""
    fine = np.empty((h, w), np.float32)
    coarse = np.empty((h, w), np.float32)
    for y in range(h):
        for x in range(w):
            fine[y, x], coarse[y, x] = _tile_pair(tile_f, tile_c, u0 + x, v0 + y)
    return fine, coarse


@njit(cache=True, fastmath=True)
def _outline(cx, cy, c, i):
    """Outline modulation (harmonics 2..5) in the unit direction ``(cx, cy)``."""
    c2 = cx * cx - cy * cy
    s2 = np.float32(2.0) * cx * cy
    c3 = c2 * cx - s2 * cy
    s3 = s2 * cx + c2 * cy
    c4 = c2 * c2 - s2 * s2
    s4 = np.float32(2.0) * c2 * s2
    c5 = c4 * cx - s4 * cy
    s5 = s4 * cx + c4 * cy
    return (c[i, 0] * c2 + c[i, 1] * s2 + c[i, 2] * c3 + c[i, 3] * s3
            + c[i, 4] * c4 + c[i, 5] * s4 + c[i, 6] * c5 + c[i, 7] * s5)


@njit(cache=True, fastmath=True)
def _nucleus(dx, dy, c, s, rx, ry, form, i, tile, scale):
    """(body, rim, chromatin) of an irregular nucleus at offset ``(dx, dy)`` from its centre."""
    f32 = np.float32
    a = dx * c + dy * s
    b = -dx * s + dy * c
    u = a / rx
    v = b / ry
    rn = math.sqrt(u * u + v * v) + f32(1e-4)
    if rn > f32(1.6):
        return f32(0.0), f32(0.0), f32(0.0)
    u /= rn
    v /= rn
    rn /= f32(1.0) + _outline(u, v, form, i)
    q = f32(1.0) - rn * rn
    rim = max(f32(0.0), f32(1.0) - (q - f32(0.06)) ** 2 * f32(14.0))
    if rim > f32(0.0):
        # The envelope is nowhere equally steep
        rim *= rim * min(max(f32(1.0) + f32(6.0) * _outline(-v, u, form, i), f32(0.35)), f32(1.6))
    if q <= f32(0.0):
        return f32(0.0), rim, f32(0.0)
    tex, _ = _tile_pair(tile, tile, a * scale + f32(37.0) * form[i, 0] * tile.shape[0], b * scale)
    return math.sqrt(q), rim, tex * min(f32(1.0), f32(2.5) * q)


@njit(cache=True, fastmath=True)
def nucleus_fields(h, w, ox, oy, scale, nx, ny, nc, ns, nrx, nry, form, vis, tile):
    """Body, rim and chromatin maps of a few nuclei on an ``h x w`` pixel patch."""
    f32 = np.float32
    nuc = np.zeros((h, w), f32)
    rim = np.zeros((h, w), f32)
    chro = np.zeros((h, w), f32)
    for y in range(h):
        for x in range(w):
            for k in range(nx.shape[0]):
                a, b, c = _nucleus(
                    f32(ox + (x + 0.5) / scale - nx[k]), f32(oy + (y + 0.5) / scale - ny[k]),
                    nc[k], ns[k], nrx[k], nry[k], form, k, tile, f32(scale))
                nuc[y, x] = max(nuc[y, x], a * vis)
                rim[y, x] = max(rim[y, x], b * vis)
                chro[y, x] += c * vis
    return nuc, rim, chro


@njit(cache=True, fastmath=True)
def outline_offset(s, t, ax, ay, radius, shape, k):
    """Local radius change of lobe ``k``; ``(s, t)`` are spindle coordinates about its centre."""
    out = np.empty(s.shape, np.float32)
    f32 = np.float32
    for y in range(s.shape[0]):
        for x in range(s.shape[1]):
            d = math.sqrt(s[y, x] ** 2 + t[y, x] ** 2) + f32(1e-4)
            u = s[y, x] / d
            v = t[y, x] / d
            q = min(d / radius, f32(1.0))
            out[y, x] = radius * q * q * _outline(u * ax - v * ay, u * ay + v * ax, shape, k)
    return out


def raster_cells(*args, height: int) -> None:
    """Run :func:`_raster_rows` on four horizontal strips in parallel (GIL released)."""
    rows = [16 * round(height * k / 64) for k in range(4)] + [height]
    jobs = [_POOL.submit(_raster_rows, a, b, *args) for a, b in zip(rows[:-1], rows[1:]) if b > a]
    for j in jobs:
        j.result()


@njit(cache=True, fastmath=True, nogil=True)
def _raster_rows(
    row0, row1, ox, oy, scale,
    px, py, w, r, cut, mh, bulge, shape, wob, is_lobe, hv, dh,
    peel, sdx, sdy, face, nform, tile_n,
    nx, ny, nc, ns, nrx, nry, nvis, tox, toy,
    tile_f, tile_c, warp_x, warp_y,
    opd, absorb, scatter, own, edge, body, tex_f, tex_c,
):
    """Rasterise the whole monolayer in a single pass.

    ``own`` gets the index of the cell covering each pixel (-1 on glass and below
    dividing cells), ``edge`` the distance to its border, ``body`` its normalised
    cytoplasmic depth.
    """
    W = opd.shape[1]
    n = px.shape[0]
    T = 8
    f32 = np.float32
    inv = 1.0 / scale
    cand = np.empty(48, np.int64)
    ph = np.empty(48, np.float32)
    ux = np.empty(48, np.float32)   # gradient of the ownership function
    uy = np.empty(48, np.float32)
    hd = 0.7072 * T * inv
    slack = 2.0 * EDGE_MAX + 9.0
    dist = np.empty(48, np.float32)
    reach = np.empty(48, np.float32)
    phc = np.empty(n)

    for ty in range(row0, row1, T):
        for tx in range(0, W, T):
            cxw = ox + (tx + 0.5 * T) * inv
            cyw = oy + (ty + 0.5 * T) * inv
            best = 1e9
            steep = 0.0
            for i in range(n):
                dc = math.sqrt((px[i] - cxw) ** 2 + (py[i] - cyw) ** 2)
                out = dc + hd + wob[i]
                v = out - w[i] + CLING * (bulge[i] * (out - r[i]) + peel[i] * max(0.0, out - face[i]))
                if v < best:
                    best = v
                # Lower bound over the tile
                inn = max(dc - hd - wob[i], 0.0)
                phc[i] = inn - w[i] + CLING * (
                    bulge[i] * (inn - r[i] - LOOSE * wob[i]) + peel[i] * min(0.0, inn - face[i]))
                if max(bulge[i], peel[i]) > steep and dc - hd - r[i] < 2.0 * EDGE_MAX:
                    steep = max(bulge[i], peel[i])
            nc_t = 0
            for i in range(n):
                if phc[i] < best + slack * (1.0 + 0.5 * CLING * steep) and nc_t < 48:
                    cand[nc_t] = i
                    nc_t += 1

            for y in range(ty, min(row1, ty + T)):
                yw = oy + (y + 0.5) * inv
                for x in range(tx, min(W, tx + T)):
                    xw = ox + (x + 0.5) * inv
                    wxp = warp_x[y, x]
                    wyp = warp_y[y, x]
                    b = 0
                    pb = f32(1e9)
                    for k in range(nc_t):
                        i = cand[k]
                        soft = f32(1.0) - mh[i]
                        dx = f32(xw - px[i]) + soft * wxp
                        dy = f32(yw - py[i]) + soft * wyp
                        d = math.sqrt(dx * dx + dy * dy) + f32(1e-4)
                        ex = dx / d
                        ey = dy / d
                        loose = f32(0.0)
                        if wob[i] > f32(0.02):
                            # Raised cells are not perfect spheres, and the collar of
                            # neighbours follows them only loosely
                            q = min(d / r[i], f32(1.0))
                            q *= q * r[i]
                            loose = max(f32(LOOSE) * q * _outline(-ey, ex, shape, i), f32(-0.7))
                            d = max(d - q * _outline(ex, ey, shape, i), f32(1e-3))
                        pull = bulge[i]
                        ph[k] = d - w[i] + f32(CLING) * bulge[i] * (d - r[i] - loose)
                        reach[k] = cut[i]
                        if peel[i] > f32(0.01):
                            # Contracting trailing edge towards the sister cell
                            q = min(max((ex * sdx[i] + ey * sdy[i]) * f32(1.25), f32(0.0)), f32(1.0))
                            q *= q * (f32(3.0) - f32(2.0) * q) * peel[i]
                            ph[k] += f32(CLING) * q * (d - face[i])
                            pull += q
                            reach[k] -= q * max(cut[i] - face[i] - f32(PEEL_SKIRT), f32(0.0))
                        slope = f32(1.0) + f32(CLING) * pull
                        ux[k] = ex * slope
                        uy[k] = ey * slope
                        dist[k] = d
                        if ph[k] < pb:
                            pb = ph[k]
                            b = k
                    i = cand[b]
                    d = dist[b]
                    free = reach[b] - d
                    own[y, x] = -1
                    edge[y, x] = f32(0.0)
                    body[y, x] = f32(0.0)
                    if is_lobe[i] or free * scale < -0.5:
                        continue

                    # First-order distance to the border shared with each rival,
                    # smooth-min'ed so that corners are rounded.
                    e = f32(EDGE_MAX)
                    ne = f32(EDGE_MAX)
                    rival = f32(0.0)
                    for k in range(nc_t):
                        if k == b:
                            continue
                        dp = ph[k] - pb
                        g = math.sqrt((ux[k] - ux[b]) ** 2 + (uy[k] - uy[b]) ** 2)
                        ej = dp / max(g, f32(0.35))
                        if ej > f32(EDGE_MAX + 2.5):
                            continue
                        if ej < ne:
                            ne = ej
                            rival = mh[cand[k]]
                        h = max(f32(2.5) - abs(e - ej), f32(0.0)) * f32(0.4)
                        e = min(e, ej) - h * h * f32(0.625)
                    m = mh[i]
                    h = max(f32(2.5) - abs(e - free), f32(0.0)) * f32(0.4)
                    e = min(e, free) - h * h * f32(0.625)
                    e = max(e, f32(0.0))

                    cov = min(max(f32(free * scale) + f32(0.5), f32(0.0)), f32(1.0))
                    # Flat cells end just before a raised neighbour instead of touching it
                    cc = min(max(f32(ne * scale), f32(0.0)), f32(1.0))
                    rr = rival * rival
                    cov *= f32(1.0) - rr * rr * (f32(1.0) - m) * (f32(1.0) - cc)
                    if cov <= f32(0.002):
                        continue

                    te = f32(1.0) - e * f32(1.0 / EDGE_MAX)
                    te = f32(1.0) - te * te * te
                    dnx = f32(xw - nx[i])
                    dny = f32(yw - ny[i])
                    q2 = (dnx * dnx + dny * dny) / (r[i] * r[i] + f32(1.0))
                    bump = math.exp(f32(-2.6) * q2)
                    # Margins thin out towards glass and towards raised neighbours
                    margin = min(free, ne + f32(EDGE_MAX) * (f32(1.0) - max(rival, m)))
                    margin = f32(0.35) + f32(0.65) * min(f32(1.0), max(margin, f32(0.0)) * f32(0.45))
                    margin *= f32(FLAT_EDGE)
                    flat = margin + hv[i] * te * (f32(FLAT_LAMELLA) + f32(FLAT_BUMP) * bump)
                    dn = d / max(reach[b], f32(0.5))
                    dome = math.sqrt(max(f32(0.0), f32(1.0) - dn * dn))
                    # A half-raised cell slopes down to the neighbours it still touches
                    raised = m * m * m * m
                    q = max(f32(0.0), f32(1.0) - ne / (f32(EDGE_MAX) - f32(EDGE_MAX - 0.5) * m))
                    dome *= math.sqrt(max(f32(0.0), f32(1.0) - q * q))
                    dome *= dh[i]
                    env = (f32(1.0) - m) * te * (f32(0.30) + f32(0.70) * bump) + m * dome
                    thick = (f32(1.0) - m) * flat + m * (margin + raised * (f32(DOME_EDGE) - margin) + f32(DOME_H) * dome)

                    # Membrane: thin seam between flat cells, tight cortex when raised
                    es = max(min(free, ne + f32(EDGE_MAX) * raised), f32(0.0))
                    a1 = e / f32(0.85)
                    a2 = es / f32(1.0)
                    seam = (f32(1.0) - m) * math.exp(-a1 * a1) + m * math.exp(-a2 * a2)

                    # Oval nucleus
                    nuc = f32(0.0)
                    rim = f32(0.0)
                    chro = f32(0.0)
                    if nvis[i] > f32(0.01):
                        nuc, rim, chro = _nucleus(
                            dnx, dny, nc[i], ns[i], nrx[i], nry[i], nform, i, tile_n, f32(scale))
                        nuc *= nvis[i]
                        rim *= nvis[i]
                        chro *= nvis[i]

                    ut = (xw - px[i]) * scale + tox[i]
                    vt = (yw - py[i]) * scale + toy[i]
                    tf, tc = _tile_pair(tile_f, tile_c, ut, vt)
                    clear = f32(1.0) - min(f32(0.92), f32(1.7) * nuc)
                    er = (f32(0.62) * tf + f32(0.38) * tc) * env * clear

                    own[y, x] = i
                    edge[y, x] = e if m < f32(0.5) else es
                    body[y, x] = env * cov
                    tex_f[y, x] = tf
                    tex_c[y, x] = tc
                    opd[y, x] += cov * (
                        thick + (f32(0.055) + f32(0.10) * m) * seam
                        + f32(0.10) * nuc + f32(0.075) * rim + f32(0.062) * er + f32(CHROMATIN) * chro
                    )
                    absorb[y, x] += cov * (
                        f32(0.035) * env + (f32(0.03) + f32(0.10) * m) * seam + f32(0.05) * rim
                    )
                    scatter[y, x] += cov * (
                        (f32(0.08) + f32(0.55) * m) * seam + f32(0.10) * rim + f32(0.12) * m * dome
                    )


@njit(cache=True, fastmath=True)
def stamp_granules(out, own, edge, scale, gx, gy, gid, ga, gb, gc, gs, amp, power):
    """Add small ellipsoidal inclusions at output-pixel positions ``(gx, gy)``.

    Only pixels owned by cell ``gid`` are touched, so granules never leak across a
    border.  ``ga``/``gb`` are the semi-axes in output pixels.  ``power`` shapes the
    profile: 0.5 is a crisp hemisphere, 2 a soft vesicle or an out-of-focus body.
    """
    H, W = out.shape
    f32 = np.float32
    for k in range(gx.shape[0]):
        if amp[k] <= 0.004:
            continue
        a = ga[k] + f32(0.55)
        b = gb[k] + f32(0.55)
        # Keep integrated path length when a granule is smaller than a pixel
        gain = amp[k] * min(f32(1.0), (ga[k] * gb[k]) / (a * b) * f32(1.9))
        rad = a if a > b else b
        x0 = max(0, int(math.floor(gx[k] - rad)))
        x1 = min(W, int(math.ceil(gx[k] + rad)) + 1)
        y0 = max(0, int(math.floor(gy[k] - rad)))
        y1 = min(H, int(math.ceil(gy[k] + rad)) + 1)
        for y in range(y0, y1):
            dy = f32(y + 0.5) - gy[k]
            for x in range(x0, x1):
                if own[y, x] != gid[k]:
                    continue
                dx = f32(x + 0.5) - gx[k]
                u = (dx * gc[k] + dy * gs[k]) / a
                v = (-dx * gs[k] + dy * gc[k]) / b
                q = f32(1.0) - u * u - v * v
                if power[k] != f32(2.0):
                    q -= f32(0.14) * gs[k] * (u * u - f32(3.0) * v * v) * u
                if q <= f32(0.0):
                    continue
                z = q * q if power[k] == f32(2.0) else q ** power[k]
                fade = min(f32(1.0), edge[y, x] * f32(0.4))
                out[y, x] += gain * z * fade


@njit(cache=True, fastmath=True)
def stamp_chromosomes(out, s_rel, t_rel, cs, ct, ca, sa, inv_l2, inv_w2, amp):
    """Max-composite condensed chromosome arms given in spindle coordinates."""
    H, W = out.shape
    f32 = np.float32
    n = cs.shape[0]
    for y in range(H):
        for x in range(W):
            s = s_rel[y, x]
            t = t_rel[y, x]
            best = f32(0.0)
            for k in range(n):
                ds = s - cs[k]
                dt = t - ct[k]
                u = ds * ca[k] + dt * sa[k]
                v = -ds * sa[k] + dt * ca[k]
                q = u * u * inv_l2[k] + v * v * inv_w2[k]
                if q < f32(6.0):
                    z = amp[k] * math.exp(-q)
                    if z > best:
                        best = z
            out[y, x] = best


@njit(cache=True, fastmath=True)
def raster_myosin(sig, own, edge, body, tex_f, tex_c, cort, cyto, width):
    """Cortical myosin-II belt + cytoplasmic pool for all non-dividing cells."""
    H, W = sig.shape
    f32 = np.float32
    for y in range(H):
        for x in range(W):
            i = own[y, x]
            if i < 0:
                continue
            tf = tex_f[y, x]
            tc = tex_c[y, x]
            a = edge[y, x] / width[i]
            belt = math.exp(-a * a) * min(max(f32(0.74) + f32(0.34) * tf + f32(0.20) * tc, f32(0.32)), f32(1.75))
            pool = min(max(f32(0.75) + f32(0.28) * tc + f32(0.55) * max(tf - f32(0.35), f32(0.0)), f32(0.35)), f32(2.15))
            sig[y, x] += cort[i] * belt + cyto[i] * body[y, x] * pool


# ── Tissue state ─────────────────────────────────────────────────────────────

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
            r = float(self.rng.uniform(30.0, 40.0))
            r_new.append(r)
            area += math.pi * r * r
        n0 = n_slots + len(r_new)
        self.n_target = n0
        cap = n0 + 4 * n_slots + 32
        self.cap = cap

        self.state = np.zeros(cap, np.int8)
        for name in ("x", "y", "vx", "vy", "r_flat", "r", "r_mit", "mh", "age", "extrude",
                     "crowd", "nuc_vis", "nucl_vis", "nuc_scale"):
            setattr(self, name, np.zeros(cap, np.float64))
        self.rot = np.zeros(cap)
        self.nuc_axes = np.zeros((cap, 2))
        self.nuc_off = np.zeros((cap, 2))
        self.nucleoli = np.zeros((cap, N_NUCL, 6))   # x, y, radius, depth, aspect, angle
        self.granules = np.zeros((cap, N_GRAN, 7))
        self.tex_off = np.zeros((cap, 2))
        self.myosin = np.ones(cap)
        # Fluctuating quantities (unit variance), driven by their own random stream
        self.noise = np.random.default_rng(int(seed) * 104729 + 17)
        def _unit(*shape):
            return self.noise.standard_normal((cap, *shape), dtype=np.float32)
        self.shape = _unit(8)                    # outline harmonics
        self.gran_walk = _unit(N_GRAN, 5)        # cage rattle (2), cage position (2), angle
        self.nucl_walk = _unit(N_NUCL, 3)        # position (2), depth
        self.nuc_drift = _unit(2)
        self.nuc_spin = _unit()
        self.roughness = np.full(cap, MOTHER_ROUGHNESS)
        # Both lobes start with the mother's outline and end with those of the daughters
        self.lobe_kids = np.zeros((cap, 2), np.int64)
        self.lobe_mix = np.zeros(cap)
        self.nuc_form = np.clip(_unit(8), -1.7, 1.7)   # permanent dents of the nuclear envelope ...
        self.nuc_wave = _unit(8)                       # ... and its slow undulation
        self.sister = np.full(cap, -1)
        self.since = np.full(cap, 1e3)                 # steps since separation from the sister
        # Lobe geometry of DIVIDING cells: axis (2), half distance, lobe radius, axial shift
        self.lobes = np.zeros((cap, 5))
        self.total_extrusions = 0

        n = n_slots
        self.x[:n], self.y[:n] = slot_xy[:, 0], slot_xy[:, 1]
        self.r_flat[:n] = slot_r
        # Fill the space between the cycling cells by best-candidate sampling
        pts = [tuple(p) for p in slot_xy]
        for k, r in enumerate(r_new):
            c = self.rng.uniform(-self.PAD, self.world + self.PAD, (24, 2))
            q = np.asarray(pts) if pts else np.zeros((1, 2)) - 1e4
            d = np.min(np.hypot(c[:, None, 0] - q[None, :, 0], c[:, None, 1] - q[None, :, 1]), axis=1)
            best = c[int(np.argmax(d))]
            pts.append((float(best[0]), float(best[1])))
            self.x[n + k], self.y[n + k] = best
            self.r_flat[n + k] = r
        for i in range(n0):
            self.state[i] = CELL
            self.age[i] = GROWTH_DUR
            self.new_appearance(i)
        self.nuc_vis[:] = self.nucl_vis[:] = self.nuc_scale[:] = 1.0

    # ── Appearance ──

    def new_appearance(self, i: int) -> None:
        """Draw nucleus, nucleoli and granules; everything is relative to cell size."""
        rng = self.rng
        self.rot[i] = rng.uniform(0.0, math.pi)
        rx = rng.uniform(0.33, 0.41)
        self.nuc_axes[i] = rx, rx * rng.uniform(0.70, 0.90)
        self.nuc_off[i] = rng.uniform(-0.07, 0.07, 2)
        self.nucleoli[i] = 0.0
        placed: list[tuple[float, float]] = []
        for k in range(int(rng.choice([1, 2, 2, 3, 3, 4]))):
            for _ in range(20):
                fx, fy = rng.uniform(-0.55, 0.55, 2)
                if fx * fx + fy * fy < 0.34 and all(math.hypot(fx - a, fy - b) > 0.46 for a, b in placed):
                    placed.append((fx, fy))
                    self.nucleoli[i, k, :3] = fx, fy, rng.uniform(0.034, 0.066)
                    break
        self.nucleoli[i, :, 3] = self.noise.uniform(-0.9, 0.9, N_NUCL)
        self.nucleoli[i, :, 4] = self.noise.uniform(0.66, 1.0, N_NUCL)
        self.nucleoli[i, :, 5] = self.noise.uniform(0.0, math.pi, N_NUCL)
        g = self.granules[i]
        m = len(g)
        rod = rng.random(m) < 0.45                          # mitochondria vs. vesicles
        g[:, 0] = rng.uniform(0.0, 2.0 * math.pi, m)        # polar angle
        g[:, 1] = np.clip(0.40 + 0.46 * rng.beta(1.3, 2.3, m), 0.0, 0.88)  # fraction of outline
        small = rng.uniform(0.30, 0.62, m)
        big = rng.random(m) < 0.07                          # occasional lipid droplet
        g[:, 2] = np.where(rod, rng.uniform(1.1, 2.4, m), np.where(big, small + 0.55, small))
        g[:, 3] = np.where(rod, rng.uniform(0.26, 0.40, m), g[:, 2])
        g[:, 4] = np.where(rod, rng.uniform(0.35, 0.65, m), rng.uniform(0.45, 1.0, m))
        g[:, 5] = rng.uniform(-1.0, 1.0, m)                 # depth
        g[:, 6] = g[:, 0] + rng.normal(0.0, 1.3, m)         # rod orientation, weakly radial
        self.tex_off[i] = rng.uniform(0.0, 1.0, 2)
        self.myosin[i] = np.clip(np.exp(rng.normal(0.0, 0.2)), 0.65, 1.5)

    def allocate(self) -> int:
        """Return a free slot (evicting the furthest-extruded cell if ever exhausted)."""
        free = np.flatnonzero(self.state == FREE)
        i = int(free[0]) if len(free) else int(np.argmax(np.where(self.state == CELL, self.extrude, -1.0)))
        self.state[i] = RESERVED
        for a in (self.vx, self.vy, self.mh, self.age, self.extrude, self.crowd):
            a[i] = 0.0
        self.nuc_vis[i] = self.nucl_vis[i] = self.nuc_scale[i] = 1.0
        self.roughness[i] = 1.0
        self.sister[i] = -1
        self.since[i] = 1e3
        self.nuc_form[i] = np.clip(self.noise.standard_normal(8), -1.7, 1.7)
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
        return (NUC_SD * (self.nuc_form[ids] + 0.35 * self.nuc_wave[ids])).astype(np.float32)

    def size(self) -> np.ndarray:
        """Cell-cycle growth: radius relative to the mature flat radius."""
        return DAUGHTER_SIZE + (1.0 - DAUGHTER_SIZE) * _smooth(self.age / GROWTH_DUR)

    # ── Dynamics ──

    def _fluctuate(self, dt: float) -> None:
        """Brownian motion of outlines, nuclei, nucleoli and organelles."""
        rng = self.noise
        _diffuse(self.shape, SHAPE_TAU, dt, rng)
        _diffuse(self.gran_walk, (CAGE_TAU, CAGE_TAU, HOP_TAU, HOP_TAU, ROD_TAU), dt, rng)
        _diffuse(self.nucl_walk, (NUCL_TAU, NUCL_TAU, DEPTH_TAU), dt, rng)
        _diffuse(self.nuc_drift, DRIFT_TAU, dt, rng)
        _diffuse(self.nuc_wave, 0.7 * SHAPE_TAU, dt, rng)
        _diffuse(self.nuc_spin, SPIN_TAU, dt, rng)
        self.rot += SPIN_SD * self.nuc_spin * dt
        self.roughness[(self.state == CELL) & (self.mh == 0.0)] = MOTHER_ROUGHNESS

    def outline(self, ids) -> np.ndarray:
        """Relative outline harmonics of fully raised cells."""
        return self.shape[ids] * (SHAPE_SD * self.roughness[ids][..., None])

    def lobe_outlines(self, c: int) -> np.ndarray:
        """Outline harmonics of both lobes of dividing cell ``c``."""
        mix = self.lobe_mix[c]
        return ((1.0 - mix) * self.outline(np.array([c, c])) + mix * self.outline(self.lobe_kids[c])).astype(np.float32)

    def granule_pose(self, ids, calm=1.0):
        """Organelle displacement ``(dx, dy)`` in world px and orientation."""
        g, q = self.granules[ids], self.gran_walk[ids]
        # Long mitochondria are held by microtubules and rattle less
        cage = CAGE_SD * np.where(g[..., 2] > g[..., 3], 0.45, 1.0)
        return (calm * (cage * q[..., 0] + HOP_SD * q[..., 2]), calm * (cage * q[..., 1] + HOP_SD * q[..., 3]),
                g[..., 6] + ROD_SD * q[..., 4])

    def nucleolus_pose(self, ids) -> np.ndarray:
        """Nucleoli including their momentary position and depth."""
        out = self.nucleoli[ids]
        q = self.nucl_walk[ids]
        out[..., :2] += NUCL_SD * q[..., :2]
        out[..., 3] = np.clip(out[..., 3] + DEPTH_SD * q[..., 2], -1.2, 1.2)
        return out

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
        ax, ay, d, rl, shift = self.lobes[div].T
        parent = np.concatenate([single, np.repeat(div, 2)])
        sgn = np.tile([-1.0, 1.0], len(div))
        px = self.x[parent].copy()
        py = self.y[parent].copy()
        pr = self.r[parent].copy()
        k = len(single)
        off = np.repeat(shift, 2) + sgn * np.repeat(d, 2)
        px[k:] += off * np.repeat(ax, 2)
        py[k:] += off * np.repeat(ay, 2)
        pr[k:] = np.repeat(rl, 2)
        weight = np.ones(len(parent))
        weight[k:] = np.repeat(0.5 + 0.5 * np.clip(d / np.maximum(0.9 * rl, 1e-6), 0.0, 1.0), 2)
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
        relax_particles(px, py, pr, weight, mobility, parent, sister, peel, int(n_iter), float(mu), lo, lo, hi, hi, crowd)
        # Linked lobes share one displacement, so plain assignment is correct
        self.x[parent] += px - x_old
        self.y[parent] += py - y_old
        self.crowd[parent] = crowd / np.maximum(pr, 1.0)

    def step(self, dt: float, dt_growth: float, protected: np.ndarray) -> None:
        """Advance growth, extrusion, motility and mechanics.

        ``protected`` lists cells that may not be extruded (the cycling pool).
        """
        if dt <= 0.0:
            return
        self._fluctuate(dt)
        self.since += dt_growth
        cells = self.state == CELL
        self.age[cells & (self.mh < 0.5)] += dt_growth

        out = cells & (self.extrude > 0.0)
        self.extrude[out] += dt_growth / EXTRUDE_DUR
        gone = out & (self.extrude >= 1.0)
        self.state[gone] = FREE
        self.total_extrusions += int(gone.sum())
        out &= ~gone
        s = _smooth(self.extrude[out])
        self.mh[out] = 0.75 * s
        self.nuc_scale[out] = 1.0 - 0.45 * s
        self.nucl_vis[out] = 1.0 - s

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
        kick = 0.025 * math.sqrt(max(0.0, 1.0 - a * a))
        self.vx = a * self.vx + kick * self.rng.standard_normal(n)
        self.vy = a * self.vy + kick * self.rng.standard_normal(n)
        live = cells & (self.mh < 0.5)
        self.x[live] += self.vx[live] * dt
        self.y[live] += self.vy[live] * dt

        n_iter = int(np.clip(math.ceil(dt), 1, 6))
        self.relax(n_iter, min(0.14, 0.07 * dt / n_iter))

    # ── View assembly ──

    def view(self, ox: float, oy: float, fov_w: float, fov_h: float, time: float) -> dict:
        """Collect everything the raster kernels need for the cells near a viewport."""
        parent, px, py, pr, _, k = self._particles()
        m = 95.0
        vis = (px > ox - m) & (px < ox + fov_w + m) & (py > oy - m) & (py < oy + fov_h + m)
        ids = parent[vis]
        lobe = (np.arange(len(parent)) >= k)[vis]
        px, py, r = px[vis], py[vis], pr[vis]
        mh = np.where(lobe, 1.0, self.mh[ids])
        small = np.clip(r / 15.0, 0.0, 1.0)
        w = r + CLEFT * mh * small
        cut = r + REACH * (1.0 - mh) * small

        young = BULGE_YOUNG * np.exp(-self.age[ids] / BULGE_DECAY) * np.where(lobe, 0.0, 1.0)
        bulge = 1.0 - (1.0 - mh) * (1.0 - young)

        shape = self.outline(ids)
        side = (np.flatnonzero(vis) - k) % 2  # lobes are stored in (-, +) pairs
        for m_ in np.flatnonzero(lobe):
            shape[m_] = self.lobe_outlines(int(ids[m_]))[side[m_]]
        ruffle = np.where(lobe, 0.0, 0.8 * np.exp(-self.since[ids] / RUFFLE_TAU))
        shape = (shape * ((1.0 - (1.0 - mh) * (1.0 - ruffle)) * small)[:, None]).astype(np.float32)
        wob = r * np.sum(np.hypot(shape[:, ::2], shape[:, 1::2]), axis=1)

        n = len(ids)
        ext = np.empty((n, N_DIR))
        cell_extents(np.arange(n), px, py, w, r, cut, mh, bulge, ext)
        th = 2.0 * math.pi * np.arange(N_DIR) / N_DIR

        # Trailing edge of cells that are peeling off their sister
        peel = np.where(lobe, 0.0, self.peel()[ids])
        sis = self.sister[ids]
        sdx, sdy = self.x[sis] - px, self.y[sis] - py
        dist = np.hypot(sdx, sdy) + 1e-6
        sdx, sdy = sdx / dist, sdy / dist
        face = np.clip(0.5 * (dist - PEEL_GAP), 0.6 * r, 1.05 * r + PEEL_SKIRT) - PEEL_SKIRT
        f = np.clip((np.cos(th) * sdx[:, None] + np.sin(th) * sdy[:, None]) / 0.8, 0.0, 1.0)
        f = f * f * (3.0 - 2.0 * f) * peel[:, None]
        ext = np.minimum(ext, cut[:, None] - f * np.maximum(cut - face - PEEL_SKIRT, 0.0)[:, None])
        area = 0.5 * np.sum(ext ** 2, axis=1) * (2.0 * math.pi / N_DIR) + 1e-3
        sx = np.sum(ext ** 3 * np.cos(th), axis=1) / (1.5 * np.sum(ext ** 2, axis=1) + 1e-6)
        sy = np.sum(ext ** 3 * np.sin(th), axis=1) / (1.5 * np.sum(ext ** 2, axis=1) + 1e-6)
        size = self.size()[ids]
        r_ref = self.r_flat[ids] * size
        # Constant volume: a squeezed cell gets taller, a stretched one thinner
        hv = np.clip(np.pi * r_ref ** 2 / area, 0.80, 1.45)
        soft = 1.0 - mh
        nx = px + soft * (0.6 * sx + (self.nuc_off[ids, 0] + DRIFT_SD * self.nuc_drift[ids, 0]) * r_ref)
        ny = py + soft * (0.6 * sy + (self.nuc_off[ids, 1] + DRIFT_SD * self.nuc_drift[ids, 1]) * r_ref)
        ns = self.nuc_scale[ids]
        nrx = np.maximum(self.nuc_axes[ids, 0] * r_ref * ns, 1.0)
        nry = np.maximum(self.nuc_axes[ids, 1] * r_ref * ns, 1.0)
        fit = np.clip(ext.min(axis=1) / (1.25 * nrx), 0.55, 1.0) * soft + mh
        nrx, nry = nrx * fit, nry * fit
        return {
            "ids": ids, "lobe": lobe, "px": px, "py": py, "w": w, "r": r, "cut": cut,
            "mh": mh, "bulge": bulge, "shape": shape, "wob": wob, "hv": hv,
            "peel": peel, "sdx": sdx, "sdy": sdy, "face": face, "nform": self.nuclear_outline(ids), "dh": np.where(self.extrude[ids] > 0.0, np.clip(r / 20.0, 0.0, 1.0), 1.0), "nx": nx, "ny": ny, "rot": self.rot[ids],
            "nrx": nrx, "nry": nry, "nvis": self.nuc_vis[ids], "nucl_vis": self.nucl_vis[ids],
            "ext": ext, "time": time,
        }

    def granules_in_view(self, v: dict, ox: float, oy: float, scale: float, focus: float = 0.0):
        """Granule stamps (output px) that follow the momentary outline of each cell."""
        keep = np.flatnonzero(~v["lobe"])
        ids = v["ids"][keep]
        g = self.granules[ids]
        mh = v["mh"][keep][:, None]
        u = (g[..., 0] % (2.0 * math.pi)) * (N_DIR / (2.0 * math.pi))
        k0 = np.floor(u).astype(np.int64) % N_DIR
        f = u - np.floor(u)
        rows = np.arange(len(keep))[:, None]
        ext = v["ext"][keep]
        r_out = ext[rows, k0] * (1.0 - f) + ext[rows, (k0 + 1) % N_DIR] * f
        rad = g[..., 1] * r_out * (1.0 - 0.08 * mh)
        # Crowded flat cytoplasm hinders organelle motion
        jx, jy, ang = self.granule_pose(ids, 0.65 + 0.35 * mh)
        cx = v["px"][keep][:, None] + rad * np.cos(g[..., 0]) + jx
        cy = v["py"][keep][:, None] + rad * np.sin(g[..., 0]) + jy
        # Vesicles stay out of the nucleus
        dx, dy = cx - v["nx"][keep][:, None], cy - v["ny"][keep][:, None]
        c, s = np.cos(v["rot"][keep])[:, None], np.sin(v["rot"][keep])[:, None]
        rn = np.sqrt(((dx * c + dy * s) / v["nrx"][keep][:, None]) ** 2
                     + ((-dx * s + dy * c) / v["nry"][keep][:, None]) ** 2)
        amp = g[..., 4] * (1.0 - v["nvis"][keep][:, None] * (1.0 - np.clip((rn - 1.0) * 5.0, 0.0, 1.0)))
        gid = np.broadcast_to(keep[:, None], amp.shape)
        return granule_args(cx, cy, g, ang, amp, gid, ox, oy, scale, focus)

    def nucleoli_in_view(self, v: dict, ox: float, oy: float, scale: float, focus: float = 0.0):
        keep = np.flatnonzero(~v["lobe"])
        return nucleoli_args(
            self.nucleolus_pose(v["ids"][keep]), v["nx"][keep], v["ny"][keep], v["rot"][keep],
            v["nrx"][keep], v["nry"][keep], v["nucl_vis"][keep], keep, ox, oy, scale, focus,
        )


def _defocus(depth: np.ndarray, focus: float) -> np.ndarray:
    """Blur (0 sharp .. 1 fully soft) of a body at ``depth`` when focused ``focus`` um off-centre."""
    return np.clip(np.abs(depth - focus / DEPTH_UM), 0.0, 1.2) ** 1.5


def granule_args(cx, cy, g, ang, amp, gid, ox, oy, scale, focus=0.0):
    """Flatten world-space granules into ``stamp_granules`` arguments."""
    f32 = np.float32
    wide = 1.0 + 0.5 * _defocus(g[..., 5], focus)
    return tuple(
        np.ascontiguousarray(a, dtype=d).ravel() for a, d in (
            ((cx - ox) * scale, f32), ((cy - oy) * scale, f32), (gid, np.int32),
            (g[..., 2] * wide * scale, f32), (g[..., 3] * wide * scale, f32),
            (np.cos(ang), f32), (np.sin(ang), f32), (amp / wide ** 2, f32),
            (np.full(amp.shape, 2.0), f32),
        )
    )


def nucleoli_args(nucl, nx, ny, rot, nrx, nry, vis, gid, ox, oy, scale, focus=0.0):
    """Flatten nucleoli of nuclei ``(nx, ny, rot, nrx, nry)`` into stamp arguments.

    Out of the focal plane a nucleolus gets wider, softer and fainter while its
    integrated optical path is conserved.
    """
    f32 = np.float32
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    u, v = nucl[..., 0] * nrx[:, None], nucl[..., 1] * nry[:, None]
    blur = _defocus(nucl[..., 3], focus)
    wide = 1.0 + 0.55 * blur
    power = 0.5 + 1.6 * blur
    # Radii are stored relative to the cell; nuclei are ~0.37 of it
    rad = nucl[..., 2] * (nrx / 0.37)[:, None] * scale * wide
    amp = np.where(nucl[..., 2] > 0.0, vis[:, None], 0.0) * (power + 1.0) / (1.5 * wide ** 2)
    ids = np.broadcast_to(np.asarray(gid)[:, None], amp.shape)
    ang = rot[:, None] + nucl[..., 5]
    return tuple(
        np.ascontiguousarray(a, dtype=d).ravel() for a, d in (
            ((nx[:, None] + u * c - v * s - ox) * scale, f32),
            ((ny[:, None] + u * s + v * c - oy) * scale, f32),
            (ids, np.int32), (rad, f32), (nucl[..., 4] * rad, f32),
            (np.cos(ang), f32), (np.sin(ang), f32), (amp, f32), (power, f32),
        )
    )
