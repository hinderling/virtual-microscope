"""Mechanically coupled epithelial monolayer: concepts, constants and mechanics kernels.

The state lives in :class:`.layer.Tissue`; :mod:`.sheet` and :mod:`.bodies` draw it.

Every cell (cycling or quiescent) is one soft particle ``(x, y, r)`` stretched along a short
segment, so cells come out elongated and unequal.

* **Mechanics** — overdamped soft repulsion / cadherin-like adhesion between
  neighbours.  A cell that rounds up shrinks its substrate footprint, so its
  neighbours creep in; daughters that respread grow theirs and shove the
  neighbours back out.  Dividing cells take part as two rigidly linked lobes.
* **Shape** — cell territories are the additively weighted Voronoi partition of
  the particles, with a finite spreading reach (:mod:`.sheet`).  Flat cells therefore share
  exactly one border (never overlap), and bare glass shows only where nobody
  can reach.
  Junctions hold neighbours onto a rounding cell: the ownership function of a
  round cell is steep, which pins the shared border to its circular rim.  The
  adjoining edges are dragged inwards and wrap around it, and bulge outwards
  again ahead of respreading daughters.
* **Separation** — sisters do not adhere to each other at first.  They push off and
  crawl apart, the contact peels open into a gap between two curved trailing edges
  (filled by neighbours where these can reach), and a new junction forms later.
* **Fluctuations**: outlines, nuclei and organelles perform confined random walks, so
  nothing inside a cell is ever quite still.
* **Homeostasis** — each division adds one cell; crowding-induced extrusion
  (Eisenhoffer et al. 2012) of the most compressed quiescent cell removes one.  It rounds
  up on top of the layer while the neighbours close the gap below, and is then shed.

Distances are world pixels throughout.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

# Particle states
FREE = 0        # unused array slot
CELL = 1        # flat / rounding / respreading cell
DIVIDING = 2    # position holder of a two-lobed cell in cytokinesis
RESERVED = 3    # daughter whose appearance exists but which is still inside its mother

REACH = 20.0          # how far a flat cell can spread beyond its nominal radius
CLEFT = 5.0           # footprint priority of raised cells -> cleft of ~CLEFT/2 to neighbours
CLING = 6.0           # how tightly neighbours wrap around a round cell (0 = straight borders)
BULGE_YOUNG = 0.5     # residual roundness of a freshly respread daughter ...
BULGE_DECAY = 30.0    # ... and the steps over which it relaxes into a polygon
LOOSE = 1.4           # unevenness of the cleft around a raised cell, relative to its own
EDGE_MAX = 7.0        # border distances are only resolved up to this value
CONTACT = 0.952       # hexagonal packing distance / (r_i + r_j) at equal area
TALL_GAP = 0.06       # two raised cells touch without overlapping
N_EXT = 24            # angular samples of a cell outline
R_MATURE = 35.0       # typical radius of a grown flat cell

# Thermal / active fluctuations: (standard deviation, correlation time in steps)
SHAPE_SD = np.repeat([0.040, 0.026, 0.017, 0.011], 2)   # outline harmonics 2..5 (cos, sin) / radius
SHAPE_TAU = np.repeat([45.0, 32.0, 24.0, 18.0], 2)
MOTHER_ROUGHNESS = 0.6                  # metaphase cells are rounder than separating daughters
DRIFT_SD, DRIFT_TAU = 0.045, 60.0       # nucleus position / cell radius
SPIN_SD, SPIN_TAU = 0.006, 25.0         # nuclear rotation (rad / step)

# Post-mitotic separation of sister cells ("active dewetting")
PEEL_IN, PEEL_HOLD, PEEL_OUT = 8.0, 50.0, 45.0   # steps: detach, crawl apart, re-form a junction
PEEL_PUSH = 0.30      # extra preferred distance between detached sisters
PEEL_GAP = 4.0        # width of the gap between their trailing edges (world px)
PEEL_SKIRT = 3.0      # thin margin of a trailing edge, over which neighbours can still attach
RUFFLE_TAU = 45.0     # steps over which a daughter keeps its irregular mitotic outline

# Nuclear envelope: outline harmonics 2..5 relative to the ellipse
NUC_SD = np.repeat([0.050, 0.042, 0.018, 0.010], 2)

GROWTH_DUR = 90.0     # steps for a daughter to grow back to full area
EXTRUDE_DUR = 60.0    # steps for an extruding cell to leave the layer
DAUGHTER_SIZE = 0.72  # daughter radius / mature radius (area ~ 1/2)
CORPSE = 0.44         # radius of a squeezed-out cell / its former flat radius
BINUCLEATE = 0.05     # fraction of quiescent cells with two nuclei

# Used by ``wound_healing``, which shares the helpers marked below
CHROMATIN = 0.024     # optical path of chromatin texture
N_DIR = 16            # angular samples of the cell outline
N_GRAN = 58           # granules per cell
N_NUCL = 4            # max nucleoli per cell
DEPTH_UM = 2.0        # organelles lie within +- this depth of the focal plane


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


@njit(cache=True, fastmath=True, nogil=True)
def _swing(x, v, s, n1, n2):
    """Exact update of critically damped oscillators; ``s`` is the step in units of 1 / rate."""
    for k in range(x.shape[1]):
        e = math.exp(-s[k])
        q11 = max(1.0 - e * e * ((1.0 + s[k]) ** 2 + s[k] ** 2), 0.0)
        q12 = 2.0 * (s[k] * e) ** 2
        q22 = max(1.0 - e * e * ((1.0 - s[k]) ** 2 + s[k] ** 2), 0.0)
        l11 = math.sqrt(q11)
        l21 = q12 / l11 if l11 > 1e-12 else 0.0
        l22 = math.sqrt(max(q22 - l21 * l21, 0.0))
        a, b, c = np.float32(e * (1.0 + s[k])), np.float32(e * s[k]), np.float32(e * (1.0 - s[k]))
        p, q, r = np.float32(l11), np.float32(l21), np.float32(l22)
        for i in range(x.shape[0]):
            x0, v0 = x[i, k], v[i, k]
            x[i, k] = a * x0 + b * v0 + p * n1[i, k]
            v[i, k] = c * v0 - b * x0 + q * n1[i, k] + r * n2[i, k]


def _sway(x: np.ndarray, v: np.ndarray, tau, dt: float, rng: np.random.Generator) -> None:
    """Like :func:`_diffuse`, but with inertia: random motion that is smooth at any frame rate.

    A plain random walk gets an independent kick in every frame, however short, and
    trembles; here the velocity ``v`` (also unit variance) changes gradually.
    """
    s = 2.0 * float(dt) / np.atleast_1d(np.asarray(tau, dtype=np.float64))
    m = s.size
    _swing(x.reshape(-1, m), v.reshape(-1, m), s, _gauss(rng, x.shape).reshape(-1, m), _gauss(rng, x.shape).reshape(-1, m))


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
def relax_particles(px, py, pr, weight, mobility, tall, parent, sister, peel, n_iter, mu, x0, y0, x1, y1, crowd):
    """Overdamped relaxation of soft particles, in place.

    Particles sharing a ``parent`` move as one rigid body.  ``weight`` < 1 keeps two
    still-overlapping lobes from pushing twice as hard as one cell.  ``crowd`` receives the
    summed overlap of each particle, i.e. how hard it is being squeezed.  ``sister`` is the
    index of the sister particle (-1: none), which is repelled with strength ``peel``.
    ``tall`` (0..1) marks cells that stand up: two of them are stiff and do not overlap.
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
            stiff = tall[a] * tall[b]
            rest = (CONTACT + TALL_GAP * stiff) * (pr[a] + pr[b])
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
            f *= weight[a] * weight[b] * (1.0 + 1.5 * stiff)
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


# ── Raster helpers ───────────────────────────────────────────────────────────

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
