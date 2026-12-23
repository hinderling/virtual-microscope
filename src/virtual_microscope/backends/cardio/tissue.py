"""Rest-state anatomy of an iPSC-derived cardiomyocyte culture on a periodic world.

Everything that exists while the culture is relaxed is laid out here once:

* **Cells** — cardiomyocytes of very different size and shape (compact polygonal,
  rod-like, bent, branched; a fifth of them binucleated) and flat, passive stromal
  cells that sit in clusters between them.  Every cell is a short chain of soft nodes;
  the territories are the additively weighted Voronoi partition of all nodes, relaxed
  until the cells fill the dish.  Neighbours therefore always share one border and wrap
  around each other.  A few small holes stay open where the cells around them do not
  quite meet; thin lamellae reach in from the rim.
* **Organelles** — mitochondria, lipid droplets, nucleoli: individual objects at their
  own height, so that they can jiggle and go out of focus one by one.
* **Gap-junction plaques** on the borders between cardiomyocytes, denser at cell ends.
* **Dirt** — shrunken dead cells and fragments that stick to the layer.

The world is a torus: stage panning never meets an edge or a mirror plane.
Distances are micrometres (= world pixels) throughout.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

BARE = 0            # label of cell-free substrate; cells are labelled 1..n
CM, STROMA = 0, 1   # cell types
N_NODES = 6         # soft nodes per cell (5 along the axis, 1 for a side branch)
REACH = 8.0         # how far a cell spreads beyond its nodes before bare glass wins
ATLAS_PX = 2        # atlas pixels per um


# ── Periodic noise ───────────────────────────────────────────────────────────

def periodic_noise(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-variance smooth noise on an ``n x n`` torus (``sigma`` in px)."""
    coarse = n
    while sigma > 5.0 and coarse >= 64 and coarse % 2 == 0:
        coarse //= 2
        sigma /= 2.0
    ky = np.fft.fftfreq(coarse)[:, None]
    kx = np.fft.rfftfreq(coarse)[None, :]
    filt = np.exp(-2.0 * (np.pi * sigma) ** 2 * (kx * kx + ky * ky))
    f = np.fft.rfft2(rng.standard_normal((coarse, coarse))) * filt
    out = np.fft.irfft2(f, s=(coarse, coarse)).astype(np.float32)
    out = (out - out.mean()) / (out.std() + 1e-9)
    return resize_periodic(out, n) if coarse != n else out


def resize_periodic(a: np.ndarray, n: int) -> np.ndarray:
    """Cubic up-sampling of a periodic map to ``n x n`` without a seam (pixel centres kept)."""
    m = a.shape[0]
    pad = 4
    k = n // m
    big = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_WRAP)
    big = cv2.resize(big, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return big[pad * k:pad * k + n, pad * k:pad * k + n].copy()


# ── Territories ──────────────────────────────────────────────────────────────

@njit(nogil=True, cache=True)
def raster_territories(nx, ny, nr, n_cells, hole_x, hole_y, hole_r, warp_x, warp_y,
                       world, l1, l2, b1, b2):
    """Fill label / runner-up label and their distances on an ``n x n`` map of the torus."""
    n = l1.shape[0]
    h = world / n
    l1[:] = BARE
    l2[:] = BARE
    b1[:] = REACH
    b2[:] = REACH + 60.0
    n_holes = hole_x.shape[0]
    margin = 7.0
    for c in range(-n_holes, n_cells):
        kn = 1 if c < 0 else N_NODES
        lab = BARE if c < 0 else c + 1
        for k in range(kn):
            if c < 0:
                px, py, r = hole_x[c + n_holes], hole_y[c + n_holes], hole_r[c + n_holes]
            else:
                px, py, r = nx[c, k], ny[c, k], nr[c, k]
            if r <= 0.0:
                continue
            reach = r + REACH + 9.0 + margin
            if reach > 0.49 * world:
                reach = 0.49 * world
            i0 = int(math.floor((py - reach) / h))
            i1 = int(math.ceil((py + reach) / h))
            j0 = int(math.floor((px - reach) / h))
            j1 = int(math.ceil((px + reach) / h))
            for ii in range(i0, i1 + 1):
                i = ii % n
                yw = (ii + 0.5) * h - py
                for jj in range(j0, j1 + 1):
                    j = jj % n
                    dx = (jj + 0.5) * h - px + warp_x[i, j]
                    dy = yw + warp_y[i, j]
                    v = math.sqrt(dx * dx + dy * dy) - r
                    if c < 0:
                        # A flat funnel: the cells around a hole shape it.  They bulge into it
                        # and it runs out into the clefts between them.
                        v = 0.7 * (v + r) - 1.3 * r
                    if l1[i, j] == lab:
                        if v < b1[i, j]:
                            b1[i, j] = v
                    elif v < b1[i, j]:
                        b2[i, j] = b1[i, j]
                        l2[i, j] = l1[i, j]
                        b1[i, j] = v
                        l1[i, j] = lab
                    elif v < b2[i, j]:
                        b2[i, j] = v
                        l2[i, j] = lab


@njit(nogil=True, cache=True)
def _territory_moments(l1, world, cx, cy, out):
    """Area, centroid offset and second moments of every territory (periodic)."""
    n = l1.shape[0]
    h = world / n
    out[:] = 0.0
    half = 0.5 * world
    for i in range(n):
        for j in range(n):
            c = l1[i, j] - 1
            if c < 0:
                continue
            dx = (j + 0.5) * h - cx[c]
            dy = (i + 0.5) * h - cy[c]
            dx -= world * math.floor((dx + half) / world)
            dy -= world * math.floor((dy + half) / world)
            o = out[c]
            o[0] += 1.0
            o[1] += dx
            o[2] += dy
            o[3] += dx * dx
            o[4] += dy * dy
            o[5] += dx * dy
    for c in range(out.shape[0]):
        o = out[c]
        if o[0] > 0:
            for k in range(1, 6):
                o[k] /= o[0]
            o[3] -= o[1] * o[1]
            o[4] -= o[2] * o[2]
            o[5] -= o[1] * o[2]
            o[0] *= h * h


def _place_nodes(cx, cy, th, area, aspect, bend, branch, taper, scale):
    """Node chains from per-cell shape descriptors."""
    n = len(cx)
    w = np.sqrt(4.0 * area / (np.pi * aspect)) * scale
    ell = w * aspect
    half = np.maximum(0.5 * (ell - w), 0.0)
    s = np.array([0.0, -0.5, 0.5, -1.0, 1.0], np.float64)
    x = np.zeros((n, N_NODES))
    y = np.zeros((n, N_NODES))
    r = np.zeros((n, N_NODES))
    co, si = np.cos(th), np.sin(th)
    for k in range(5):
        a = s[k] * half
        b = bend * half * (s[k] ** 2 - 0.35)
        x[:, k] = cx + a * co - b * si
        y[:, k] = cy + a * si + b * co
        r[:, k] = 0.5 * w * (1.0 - taper[:, 0 if s[k] < 0 else 1] * s[k] ** 2)
    # Side branch: a short arm leaving one end of the axis at a steep angle
    has = np.abs(branch) > 0.05
    ang = th + np.sign(branch) * (0.9 + 0.5 * np.abs(branch))
    reach = 0.45 * half + 0.55 * w
    x[:, 5] = cx + np.sign(bend + 1e-9) * 0.35 * half * co + np.cos(ang) * reach
    y[:, 5] = cy + np.sign(bend + 1e-9) * 0.35 * half * si + np.sin(ang) * reach
    r[:, 5] = np.where(has, 0.26 * w, 0.0)
    return x, y, np.where(r > 0, np.maximum(r, 1.2), 0.0)


def _wrap(d, world):
    return d - world * np.round(d / world)


def _sample_grid(field, x, y, world):
    n = field.shape[0]
    j = np.floor(x / world * n).astype(int) % n
    i = np.floor(y / world * n).astype(int) % n
    return field[i, j]


def layout_cells(n_cells: int, world: float, rng: np.random.Generator) -> dict:
    """Place, shape and relax all cells; returns descriptors, nodes and holes."""
    ng = 64
    # Partial alignment: domains of ~100 um whose axis turns smoothly from one to the next
    sig = ng * 46.0 / world
    q1, q2 = periodic_noise(ng, sig, rng), periodic_noise(ng, sig, rng)
    director = 0.5 * np.arctan2(q2, q1)
    order = np.clip(np.hypot(q1, q2) / 1.2, 0.0, 1.0)
    stroma_field = periodic_noise(ng, ng * 30.0 / world, rng)

    # Dart throwing with a shrinking exclusion radius gives an irregular but even spread
    mean_area = world * world / n_cells
    cx, cy = np.empty(n_cells), np.empty(n_cells)
    for i in range(n_cells):
        best, bx, by = -1.0, 0.0, 0.0
        for px, py in rng.uniform(0.0, world, (6, 2)):
            if i == 0:
                bx, by = px, py
                break
            d = np.hypot(_wrap(cx[:i] - px, world), _wrap(cy[:i] - py, world)).min()
            if d > best:
                best, bx, by = d, px, py
        cx[i], cy[i] = bx, by

    # Stromal cells cluster (they stream between the myocyte islands)
    score = _sample_grid(stroma_field, cx, cy, world) + rng.normal(0.0, 0.55, n_cells)
    kind = np.full(n_cells, CM, np.int64)
    kind[np.argsort(-score)[: int(round(0.13 * n_cells))]] = STROMA
    is_cm = kind == CM

    area = mean_area * np.exp(rng.normal(0.0, 0.42, n_cells))
    area[~is_cm] *= 1.9              # fibroblasts spread far wider than a myocyte
    aspect = np.where(is_cm, 1.5 + rng.gamma(2.0, 1.0, n_cells), 1.8 + rng.gamma(2.0, 1.2, n_cells))
    aspect = np.clip(aspect, 1.3, 7.5)
    scatter = 0.75 - 0.5 * _sample_grid(order, cx, cy, world)
    th = _sample_grid(director, cx, cy, world) + rng.normal(0.0, 1.0, n_cells) * scatter
    bend = rng.normal(0.0, 0.32, n_cells)
    branch = np.where(rng.random(n_cells) < 0.34, rng.uniform(0.2, 1.0, n_cells), 0.0)
    branch *= rng.choice([-1.0, 1.0], n_cells)
    taper = np.clip(rng.normal(0.45, 0.28, (n_cells, 2)), 0.0, 0.92)
    taper[~is_cm] = np.clip(taper[~is_cm] + 0.2, 0.0, 0.95)

    # Holes in the layer, one or two seeds each; the cells around them give them their shape
    holes = []
    for _ in range(max(1, int(round(6 * (world / 512.0) ** 2)))):
        hx, hy = rng.uniform(0.0, world, 2)
        ang = _sample_grid(director, np.array([hx]), np.array([hy]), world)[0]
        size = rng.uniform(6.0, 12.0)
        for s in range(rng.integers(1, 3)):
            holes.append((hx + s * size * 1.25 * math.cos(ang) + rng.normal(0, 2.5),
                          hy + s * size * 1.25 * math.sin(ang) + rng.normal(0, 2.5),
                          size * rng.uniform(0.55, 1.1)))
    holes = np.asarray(holes, np.float64)

    n = 2 * int(round(world / 4.0))
    l1, l2 = np.empty((n, n), np.int32), np.empty((n, n), np.int32)
    b1, b2 = np.empty((n, n), np.float32), np.empty((n, n), np.float32)
    flat = np.zeros((n, n), np.float32)
    scale = np.full(n_cells, 0.8)
    mom = np.empty((n_cells, 6))
    for it in range(18):
        x, y, r = _place_nodes(cx, cy, th, area, aspect, bend, branch, taper, scale)
        raster_territories(x, y, r, n_cells, holes[:, 0], holes[:, 1], holes[:, 2],
                           flat, flat, world, l1, l2, b1, b2)
        _territory_moments(l1, world, cx, cy, mom)
        ok = mom[:, 0] > 30.0
        cx = np.where(ok, cx + 0.55 * mom[:, 1], cx) % world
        cy = np.where(ok, cy + 0.55 * mom[:, 2], cy) % world
        major = 0.5 * np.arctan2(2.0 * mom[:, 5], mom[:, 3] - mom[:, 4])
        turn = 0.5 * np.arctan2(np.sin(2.0 * (major - th)), np.cos(2.0 * (major - th)))
        th = th + np.where(ok, 0.2 * turn, 0.0)
        grow = np.sqrt(area / np.maximum(mom[:, 0], 0.1 * area))
        scale = np.clip(scale * grow ** 0.5, 0.25, 2.2)
        squeezed = mom[:, 0] < 0.35 * area      # rounds up instead of being cut to pieces
        aspect = np.where(squeezed, 1.3 + 0.8 * (aspect - 1.3), aspect)
        area = np.maximum(area, 0.42 * mean_area)
    x, y, r = _place_nodes(cx, cy, th, area, aspect, bend, branch, taper, scale)
    return dict(n_cells=n_cells, cx=cx, cy=cy, theta=th % np.pi, kind=kind,
                node_x=x, node_y=y, node_r=r, holes=holes)


@njit(nogil=True, cache=True)
def drop_fragments(lab, n_cells):
    """Give islands that were cut off from their cell to the cell around them."""
    n = lab.shape[0]
    comp = np.zeros((n, n), np.int32)
    stack = np.empty((n * n, 2), np.int32)
    size = [0]
    owner = [0]
    biggest = np.zeros(n_cells + 1, np.int32)
    for i0 in range(n):
        for j0 in range(n):
            if comp[i0, j0]:
                continue
            k = len(size)
            lb = lab[i0, j0]
            comp[i0, j0] = k
            stack[0, 0], stack[0, 1] = i0, j0
            top, cnt = 1, 0
            while top:
                top -= 1
                i, j = stack[top, 0], stack[top, 1]
                cnt += 1
                for q in range(4):
                    a = (i + (q == 0) - (q == 1)) % n
                    b = (j + (q == 2) - (q == 3)) % n
                    if comp[a, b] == 0 and lab[a, b] == lb:
                        comp[a, b] = k
                        stack[top, 0], stack[top, 1] = a, b
                        top += 1
            size.append(cnt)
            owner.append(lb)
            if biggest[lb] == 0 or cnt > size[biggest[lb]]:
                biggest[lb] = k
    for _ in range(40):
        left = 0
        for i in range(n):
            for j in range(n):
                k = comp[i, j]
                if owner[k] == BARE or biggest[owner[k]] == k:
                    continue
                for side in range(4):
                    a = (i + (side == 0) - (side == 1)) % n
                    b = (j + (side == 2) - (side == 3)) % n
                    q = comp[a, b]
                    if owner[q] != BARE and biggest[owner[q]] == q:
                        comp[i, j] = q
                        lab[i, j] = lab[a, b]
                        break
                else:
                    left += 1
        if left == 0:
            break


@njit(nogil=True, cache=True)
def _vote(src, i, j, rad, w, labs, votes):
    """Gaussian-weighted label votes around one pixel; returns how many labels take part."""
    n = src.shape[0]
    m = 0
    for di in range(-rad, rad + 1):
        ii = (i + di) % n
        wi = w[di + rad]
        for dj in range(-rad, rad + 1):
            lab = src[ii, (j + dj) % n]
            wt = wi * w[dj + rad]
            for k in range(m):
                if labs[k] == lab:
                    votes[k] += wt
                    break
            else:
                if m < labs.shape[0]:
                    labs[m] = lab
                    votes[m] = wt
                    m += 1
    return m


@njit(nogil=True, cache=True)
def tighten_borders(lab, near, rad, sigma, rounds):
    """Cortical tension: every border pixel joins the majority around it.

    Straightens kinks, rounds corners into triple junctions and swallows slivers.
    ``near`` marks the pixels that can change at all (close to a border).
    """
    w = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    n = lab.shape[0]
    labs = np.empty(12, np.int32)
    votes = np.empty(12, np.float64)
    src = lab.copy()
    for _ in range(rounds):
        for i in range(n):
            for j in range(n):
                if not near[i, j]:
                    continue
                m = _vote(src, i, j, rad, w, labs, votes)
                best = 0
                for k in range(1, m):
                    if votes[k] > votes[best]:
                        best = k
                lab[i, j] = labs[best]
        src[:] = lab


@njit(nogil=True, cache=True)
def border_field(lab, near, rad, sigma, second, margin):
    """Runner-up label and sub-pixel distance to the border (px) next to every border."""
    w = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    w /= w.sum()
    n = lab.shape[0]
    labs = np.empty(12, np.int32)
    votes = np.empty(12, np.float64)
    for i in range(n):
        for j in range(n):
            if not near[i, j]:
                continue
            m = _vote(lab, i, j, rad, w, labs, votes)
            if m < 2:
                continue
            a = b = -1
            for k in range(m):
                if a < 0 or votes[k] > votes[a]:
                    b = a
                    a = k
                elif b < 0 or votes[k] > votes[b]:
                    b = k
            # Votes of two half planes differ by erf(d / (sqrt2 sigma)); invert (Winitzki)
            f = min(0.999, (votes[a] - votes[b]) / (votes[a] + votes[b]))
            ln = math.log(1.0 - f * f)
            q = 4.33 + 0.5 * ln
            d = math.sqrt(max(0.0, math.sqrt(q * q - ln / 0.147) - q)) * 1.41421 * sigma
            lab[i, j] = labs[a] if lab[i, j] == labs[a] or f > 0.02 else lab[i, j]
            second[i, j] = labs[b] if lab[i, j] == labs[a] else labs[a]
            margin[i, j] = min(margin[i, j], d)


def _border_distance(lab):
    """Distance (px) of every pixel to the nearest label change, periodic."""
    pad = 48
    big = cv2.copyMakeBorder(lab.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_WRAP)
    edge = np.zeros(big.shape, bool)
    e = big[:, 1:] != big[:, :-1]
    edge[:, 1:] |= e
    edge[:, :-1] |= e
    e = big[1:] != big[:-1]
    edge[1:] |= e
    edge[:-1] |= e
    d = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5) + 0.5
    n = lab.shape[0]
    return d[pad:pad + n, pad:pad + n].copy()


def segment_layer(cells: dict, world: float, rng: np.random.Generator):
    """Label map, runner-up label and border distance (um) at atlas resolution."""
    n = int(round(world)) * ATLAS_PX
    m = n // 2
    warp = [(2.4 * periodic_noise(m, 9.0 * m / world, rng)
             + 0.8 * periodic_noise(m, 3.0 * m / world, rng)).astype(np.float32) for _ in range(2)]
    l1, l2 = np.empty((m, m), np.int32), np.empty((m, m), np.int32)
    b1, b2 = np.empty((m, m), np.float32), np.empty((m, m), np.float32)
    h = cells["holes"]
    raster_territories(cells["node_x"], cells["node_y"], cells["node_r"], cells["n_cells"],
                       h[:, 0], h[:, 1], h[:, 2], warp[0], warp[1], world, l1, l2, b1, b2)
    drop_fragments(l1, cells["n_cells"])
    tighten_borders(l1, _border_distance(l1) < 6.0, 5, 2.4, 4)
    # Fine irregularity of the cell edge: look the relaxed layer up along a short warp
    lab = cv2.resize(l1.astype(np.float32), (n, n), interpolation=cv2.INTER_NEAREST)
    gx, gy = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    for g in (gx, gy):
        g += (0.45 * periodic_noise(n, 5.0, rng) + 1.6 * periodic_noise(n, 14.0, rng)).astype(np.float32)
    lab = cv2.remap(lab, gx % n, gy % n, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP).astype(np.int32)
    dist = _border_distance(lab)
    second = lab.copy()
    border_field(lab, dist < 6.5, 5, 2.6, second, dist)
    return lab, second, (dist / ATLAS_PX).astype(np.float32)


# ── Nuclei ───────────────────────────────────────────────────────────────────

@njit(nogil=True, cache=True)
def _raster_nuclei(x, y, a, b, th, harm, world, out):
    """Signed depth below the nuclear rim (um, > 0 inside) of every nucleus, max-combined."""
    n = out.shape[0]
    h = world / n
    out[:] = -4.0
    for k in range(x.shape[0]):
        ct, st = math.cos(th[k]), math.sin(th[k])
        reach = 1.25 * a[k] + 5.0
        g = math.sqrt(a[k] * b[k])
        for ii in range(int((y[k] - reach) / h), int((y[k] + reach) / h) + 1):
            for jj in range(int((x[k] - reach) / h), int((x[k] + reach) / h) + 1):
                dx = (jj + 0.5) * h - x[k]
                dy = (ii + 0.5) * h - y[k]
                p = (dx * ct + dy * st) / a[k]
                q = (dy * ct - dx * st) / b[k]
                ph = math.atan2(q, p)
                rim = 1.0
                for m in range(3):
                    rim += harm[k, 2 * m] * math.cos((m + 2) * ph) + harm[k, 2 * m + 1] * math.sin((m + 2) * ph)
                s = (rim - math.sqrt(p * p + q * q)) * g
                if s > out[ii % n, jj % n]:
                    out[ii % n, jj % n] = s


def make_nuclei(cells, lab, depth, world, rng):
    """One nucleus near the thickest point of each cell; two in ~20 % of the myocytes."""
    n = cells["n_cells"]
    m = depth.shape[0]
    out = []
    for c in range(n):
        cm = cells["kind"][c] == CM
        th = cells["theta"][c]
        a = rng.uniform(5.2, 7.2) if cm else rng.uniform(7.5, 10.0)
        b = a * (rng.uniform(0.66, 0.92) if cm else rng.uniform(0.55, 0.78))
        two = cm and rng.random() < 0.21
        # Search the neighbourhood of the centre for enough room to every side
        cand = rng.normal(0.0, 1.0, (26, 2)) * np.array([5.5, 2.8])
        cand[0] = 0.0
        ct, st = math.cos(th), math.sin(th)
        px = cells["cx"][c] + cand[:, 0] * ct - cand[:, 1] * st
        py = cells["cy"][c] + cand[:, 0] * st + cand[:, 1] * ct
        room = depth[np.floor(py * m / world).astype(int) % m, np.floor(px * m / world).astype(int) % m]
        room = np.where(lab[np.floor(py * m / world).astype(int) % m,
                            np.floor(px * m / world).astype(int) % m] == c + 1, room, -9.0)
        k = int(np.argmax(np.minimum(room, 0.8 * b) - 0.06 * np.hypot(cand[:, 0], cand[:, 1])))
        fit = float(np.clip(room[k] / (0.95 * b), 0.62, 1.0)) if room[k] > 0 else 0.62
        a, b = a * fit ** 0.4, b * fit
        tn = th + rng.normal(0.0, 0.22)
        gap = 1.02 * a if two else 0.0
        for s in ((-1, 1) if two else (0,)):
            sh = 0.86 if two else 1.0
            out.append((c, px[k] + s * gap * ct, py[k] + s * gap * st,
                        a * sh * rng.uniform(0.94, 1.06), b * sh * rng.uniform(0.94, 1.06), tn + 0.2 * rng.normal()))
    arr = np.asarray(out, np.float64)
    harm = rng.normal(0.0, 1.0, (len(arr), 6)) * np.repeat([0.045, 0.028, 0.014], 2)
    return dict(cell=arr[:, 0].astype(np.int64), x=arr[:, 1], y=arr[:, 2], a=arr[:, 3], b=arr[:, 4],
                theta=arr[:, 5], harm=harm)


# ── Organelles, plaques, dirt ────────────────────────────────────────────────

def _scatter(weight, count, world, rng):
    """Draw ``count`` points with probability density ``weight`` (map over the torus)."""
    cum = np.cumsum(weight.ravel(), dtype=np.float64)
    k = np.searchsorted(cum, np.sort(rng.random(count)) * cum[-1])
    n = weight.shape[0]
    h = world / n
    i, j = np.divmod(np.minimum(k, n * n - 1), n)
    x = (j + rng.random(count)) * h
    y = (i + rng.random(count)) * h
    return x, y, i, j


def _sprites(x, y, z, sa, sb, th, amp, cell):
    """Pack oriented Gaussian blobs: x, y, z, sigma long / short, angle, amplitude."""
    return np.column_stack([x, y, z, sa, sb, th, amp]).astype(np.float32), np.asarray(cell, np.int32)


def make_organelles(cells, lab, depth, nuc, nuclei, world, rng):
    """Mitochondria and lipid droplets of the whole dish, plus nucleoli."""
    kind = np.concatenate([[9], cells["kind"]])[lab]
    theta = np.concatenate([[0.0], cells["theta"]])
    n = cells["n_cells"]
    outside = (nuc < -0.35) & (depth > 0.7)
    # Myocytes: packed around the nuclear poles, thinning out into rows between the fibrils
    richness = np.concatenate([[0.0], np.exp(rng.normal(0.0, 0.45, n))])[lab]
    w = np.where(kind == CM, (np.exp((nuc + 0.35) / 2.6) + 0.10) * richness, 0.0) * outside
    count = 62 * int((cells["kind"] == CM).sum())
    x, y, i, j = _scatter(w, count, world, rng)
    c = lab[i, j]
    size = np.exp(rng.normal(0.0, 0.28, count))
    mito = _sprites(x, y, rng.normal(0.6, 1.3, count), 0.52 * size * rng.uniform(0.75, 1.7, count),
                    0.33 * size, theta[c] + rng.normal(0.0, 0.5, count),
                    rng.uniform(0.18, 0.62, count), c - 1)
    # Stroma: few long threads and small vesicles in a very flat cell
    w = np.where(kind == STROMA, np.exp((nuc + 0.35) / 2.2) + 0.04, 0.0) * outside
    count = 80 * int((cells["kind"] == STROMA).sum())
    x, y, i, j = _scatter(w, count, world, rng)
    c = lab[i, j]
    thread = rng.random(count) < 0.55
    strom = _sprites(x, y, rng.normal(0.2, 0.5, count), np.where(thread, rng.uniform(0.4, 0.9, count), 0.26),
                     np.where(thread, 0.20, 0.26), theta[c] + rng.normal(0.0, 0.45, count),
                     rng.uniform(0.14, 0.42, count), c - 1)
    # Lipid droplets: only some cells store fat, a few are full of it
    fatty = np.concatenate([[0.0], np.where(rng.random(n) < 0.22, rng.gamma(1.0, 1.0, n), 0.02)])[lab]
    w = np.exp((nuc + 0.35) / 3.5) * fatty * outside
    count = int(2.2 * n)
    x, y, i, j = _scatter(w, count, world, rng)
    r = rng.uniform(0.28, 0.62, count)
    fat = _sprites(x, y, rng.normal(1.2, 1.4, count), r, r * rng.uniform(0.85, 1.0, count),
                   rng.uniform(0, np.pi, count), 0.7 + 2.0 * r, lab[i, j] - 1)
    # Nucleoli: one to four lumps per nucleus, each a cluster of a few granules
    rows, owner = [], []
    for k in range(len(nuclei["x"])):
        stroma = cells["kind"][nuclei["cell"][k]] == STROMA
        ct, st = math.cos(nuclei["theta"][k]), math.sin(nuclei["theta"][k])
        for _ in range(rng.choice([1, 2, 2, 3]) if stroma else rng.choice([1, 1, 2, 2, 3])):
            rho, ph = 0.6 * math.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
            u, v = rho * nuclei["a"][k] * math.cos(ph), rho * nuclei["b"][k] * math.sin(ph)
            s0, z0 = (rng.uniform(0.8, 1.3) if stroma else rng.uniform(0.55, 1.05)), rng.normal(0.8, 0.9)
            for _ in range(1 if stroma else rng.integers(1, 4)):
                uu, vv = u + 0.7 * s0 * rng.normal(), v + 0.7 * s0 * rng.normal()
                sg = s0 * rng.uniform(0.6, 1.0)
                rows.append((nuclei["x"][k] + uu * ct - vv * st, nuclei["y"][k] + uu * st + vv * ct, z0,
                             sg * rng.uniform(1.0, 1.35), sg, rng.uniform(0, np.pi),
                             rng.uniform(0.34, 0.55) if stroma else rng.uniform(0.20, 0.42)))
                owner.append(nuclei["cell"][k])
    a = np.asarray(rows)
    nucleoli = _sprites(*a.T, owner)
    return dict(mito=mito, stroma=strom, fat=fat, nucleoli=nucleoli)


def make_plaques(cells, lab, second, depth, nuc, world, rng):
    """Connexin-43 plaques on myocyte borders plus vesicles on their way there."""
    n = lab.shape[0]
    kind = np.concatenate([[9], cells["kind"]])
    theta = np.concatenate([[0.0], cells["theta"]])
    on = (depth < 0.32) & (kind[lab] == CM) & (kind[second] == CM) & (lab != second)
    ii, jj = np.nonzero(on)
    # Border normal from the signed distance across the border
    sgn = np.where(lab < second, 1.0, -1.0) * depth
    win = 2
    gx = np.zeros(len(ii))
    gy = np.zeros(len(ii))
    pair = lab[ii, jj].astype(np.int64) + second[ii, jj]
    for di in range(-win, win + 1):
        for dj in range(-win, win + 1):
            a, b = (ii + di) % n, (jj + dj) % n
            same = (lab[a, b].astype(np.int64) + second[a, b]) == pair
            v = np.where(same, sgn[a, b], 0.0)
            gx += dj * v
            gy += di * v
    nrm = np.arctan2(gy, gx)
    # Plaques concentrate where fibrils end (intercalated discs), sparse along the flanks
    end = np.maximum(np.abs(np.cos(nrm - theta[lab[ii, jj]])), np.abs(np.cos(nrm - theta[second[ii, jj]])))
    hot = periodic_noise(n, 5.0, rng)[ii, jj]
    w = (0.10 + end ** 3) * np.exp(1.1 * hot)
    count = int(16 * cells["n_cells"])
    k = rng.choice(len(ii), size=min(count, len(ii)), replace=False, p=w / w.sum())
    m = len(k)
    size = np.exp(rng.normal(0.0, 0.42, m)) * (0.72 + 0.4 * end[k])
    h = world / n
    disc = _sprites((jj[k] + rng.random(m)) * h, (ii[k] + rng.random(m)) * h, rng.normal(0.8, 1.2, m),
                    0.33 * size * rng.uniform(1.0, 2.1, m), 0.20 * size ** 0.5, nrm[k] + 0.5 * np.pi,
                    rng.gamma(1.05, 0.95, m) * size, lab[ii[k], jj[k]] - 1)
    w = np.where((kind[lab] == CM) & (nuc < -0.3), np.exp((nuc + 0.35) / 1.8) + 0.05, 0.0)
    count = 7 * cells["n_cells"]
    x, y, i, j = _scatter(w, count, world, rng)
    ves = _sprites(x, y, rng.normal(1.0, 1.2, count), np.full(count, 0.2), np.full(count, 0.2),
                   np.zeros(count), rng.gamma(1.5, 0.12, count), lab[i, j] - 1)
    return disc, ves


def make_dirt(cells, lab, depth, world, rng):
    """Dead cells (a shrunken body with blebs) and fragments resting on the layer."""
    area = (world / 512.0) ** 2
    rows = []
    n_dead = max(1, int(rng.poisson(3.5 * area)))
    w = (np.exp(-depth / 1.2) + 0.04) * np.exp(0.9 * periodic_noise(lab.shape[0], 60.0, rng))
    x, y, _, _ = _scatter(w, n_dead, world, rng)
    for k in range(n_dead):
        r = rng.uniform(3.4, 5.6)
        z = rng.uniform(3.0, 7.0)
        rows.append((x[k], y[k], z, r, r * rng.uniform(0.82, 1.0), rng.uniform(0, np.pi), rng.uniform(4.2, 5.6), k))
        for _ in range(rng.integers(1, 6)):
            ph, rb = rng.uniform(0, 2 * np.pi), rng.uniform(0.9, 2.4)
            rows.append((x[k] + (r + 0.55 * rb) * math.cos(ph), y[k] + (r + 0.55 * rb) * math.sin(ph),
                         z + rng.normal(0, 1.0), rb, rb * rng.uniform(0.75, 1.0), rng.uniform(0, np.pi),
                         rng.uniform(2.2, 3.6), k))
    n_bits = int(rng.poisson(70 * area))
    x, y, _, _ = _scatter(w, n_bits, world, rng)
    for k in range(n_bits):
        r = min(2.2, 0.45 * math.exp(rng.normal(0.0, 0.55)))
        rows.append((x[k], y[k], rng.uniform(0.5, 5.0), r * rng.uniform(1.0, 1.8), r, rng.uniform(0, np.pi),
                     rng.uniform(1.0, 3.0), n_dead + k))
    a = np.asarray(rows)
    return _sprites(*a.T)


def contact_graph(cells, lab, world):
    """Which cells touch, over which length, and how well the contact conducts.

    Conduction is better through cell ends than through flanks.
    Returns ``(i, j, conductance)`` with cell indices ``i < j``.
    """
    n_lab = cells["n_cells"] + 1
    pairs = []
    for ax in (0, 1):
        o = np.roll(lab, -1, axis=ax)
        k = (lab != o) & (lab > 0) & (o > 0)
        a, b = lab[k], o[k]
        pairs.append(np.minimum(a, b).astype(np.int64) * n_lab + np.maximum(a, b))
    code, cnt = np.unique(np.concatenate(pairs), return_counts=True)
    i, j = (code // n_lab - 1).astype(np.int64), (code % n_lab - 1).astype(np.int64)
    length = cnt * 0.79 * world / lab.shape[0]
    dx, dy = _wrap(cells["cx"][j] - cells["cx"][i], world), _wrap(cells["cy"][j] - cells["cy"][i], world)
    phi = np.arctan2(dy, dx)
    end = 0.5 * (np.cos(phi - cells["theta"][i]) ** 2 + np.cos(phi - cells["theta"][j]) ** 2)
    g = np.clip(length / 18.0, 0.0, 1.6) * (0.55 + 0.9 * end)
    passive = (cells["kind"][i] == STROMA).astype(int) + (cells["kind"][j] == STROMA)
    g *= np.array([1.0, 0.16, 0.10])[passive]
    keep = length > 2.5
    return i[keep], j[keep], g[keep].astype(np.float64)


def build_tissue(n_cells: int, world: float, seed: int) -> dict:
    """Complete rest-state anatomy; the same seed always gives the same dish."""
    rng = np.random.default_rng([int(seed), 7301])
    cells = layout_cells(n_cells, world, rng)
    lab, second, depth = segment_layer(cells, world, rng)
    is_cm = cells["kind"] == CM
    nuclei = make_nuclei(cells, lab, depth, world, rng)
    nuc = np.empty(lab.shape, np.float32)
    _raster_nuclei(nuclei["x"], nuclei["y"], nuclei["a"], nuclei["b"], nuclei["theta"], nuclei["harm"],
                   world, nuc)
    # Domains where the layer is thick and strong (they pull the rest towards them)
    clump = periodic_noise(64, 64 * 34.0 / world, rng)
    cl = _sample_grid(clump, cells["cx"], cells["cy"], world)
    n = n_cells
    # Optical thickness: a myocyte is a ridge of contractile cytoplasm, a stromal cell
    # a sheet of a few hundred nanometres outside its perinuclear mound.
    cells["thickness"] = np.where(is_cm, 1.02 * np.exp(rng.normal(0.0, 0.13, n) + 0.13 * cl),
                                  0.55 * np.exp(rng.normal(0.0, 0.2, n)))
    cells["strength"] = np.where(is_cm, np.exp(rng.normal(0.0, 0.42, n) + 0.35 * cl), 0.0)
    # Only part of a culture is well striated: many cells never get their myofibrils
    # into register, and those stay smooth even at 100x.
    mature = rng.random(n) < 0.55
    cells["fibrils"] = np.where(is_cm, np.where(mature, np.clip(rng.normal(0.85, 0.25, n), 0.3, 1.3),
                                                np.clip(rng.normal(0.18, 0.12, n), 0.0, 0.45)), 0.0)
    cells["sarcomere"] = rng.normal(1.92, 0.06, n)
    cells["expression"] = np.where(is_cm, np.exp(rng.normal(0.0, 0.27, n)),
                                   0.34 * np.exp(rng.normal(0.0, 0.35, n)))
    cells["area"] = np.bincount(lab.ravel(), minlength=n + 1)[1:] / ATLAS_PX ** 2
    disc, ves = make_plaques(cells, lab, second, depth, nuc, world, rng)
    return dict(world=float(world), cells=cells, nuclei=nuclei, label=lab.astype(np.int32),
                second=second.astype(np.int32), depth=depth, nuc=nuc, clump=clump,
                organelles=make_organelles(cells, lab, depth, nuc, nuclei, world, rng),
                plaques=disc, vesicles=ves, dirt=make_dirt(cells, lab, depth, world, rng),
                contacts=contact_graph(cells, lab, world))
