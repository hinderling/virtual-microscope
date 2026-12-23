"""Draws the state of a :class:`~.culture.Culture` in every channel.

Each cell is rendered into its own patch and added to the frame, so overlapping lamellae
add up as they do in a real specimen.  All curves (fibres, edges, filopodia) are splatted
with sub-pixel accuracy and conserve their integrated intensity: slow growth or motion
never snaps to the pixel grid, and a fibre looks equally bright at every magnification.

What makes the picture is hierarchy.  In phalloidin: a dim lamella, a haze over the thick
cell body, a comb of fine bundles, a few heavy cables that brighten where they are anchored,
arcs and the ruffled network at the front.  In DIC: hardly any relief at a spread edge, more at
taut flanks, and a granular hump around the nucleus.  Textures are pinned to the glass and
renewed in place; they are never dragged along like a decal.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges

from . import culture as K

MIN_SIGMA_PX = 0.55      # sampling limit: finer structures get fainter, not thinner
MAP = 1.5                # grid spacing of the smooth thickness map (um)
TILE_UM, TILE_PX = 128.0, 512

# Optical path of the parts of a cell (arbitrary units of the DIC renderer)
OPD_SHEET = 0.050        # thin lamella
OPD_BODY = 1.05          # perinuclear cytoplasm
OPD_BALL = 2.7           # a rounded cell is a sphere of cytoplasm
OPD_NUCLEUS = 0.16
OPD_ENVELOPE = 0.045
OPD_NUCLEOLUS = 0.46
OPD_ORGANELLE = 0.50
OPD_GRAIN = 0.085
OPD_NET = 0.040          # branched network of the lamellipodium

# Phalloidin brightness (grey levels before the camera curve)
F_LAMELLA, F_BODY, F_MESH, F_COMB = 15.0, 60.0, 20.0, 44.0
F_FIBRE, F_ANCHOR, F_NET, F_EDGE, F_CORTEX, F_STRAND, F_BALL = 330.0, 210.0, 250.0, 34.0, 210.0, 62.0, 95.0

NET_ANGLE = 0.61         # branches lie at about +-35 degrees to the direction of growth
N_DIR = 8                # filament directions for which the pattern is laid out
N_COMB = 16              # directions of the comb of fine ventral bundles
SPIKE = 3.2              # length of a filopodial bundle inside the lamellipodium (um)


# ── Curves ───────────────────────────────────────────────────────────────────
@njit(cache=True, fastmath=True, nogil=True)
def ribbon(img, x, y, amp, left, right, arc, bead, phase):
    """Add a soft line through ``(x, y)`` (px) with Gaussian flanks of width ``left``/``right``.

    Neighbouring segments share the plane that bisects their joint, so every pixel is
    painted once and bends show neither gaps nor bright knots.  ``bead`` modulates the
    intensity along ``arc`` (um) like the alpha-actinin / myosin periodicity.
    """
    h, w = img.shape
    n = x.shape[0]
    if n < 2:
        return
    # Points closer than a few pixels add work but no detail, except at bends
    pt = np.empty((8, n))
    m = 0
    for i in range(n):
        if 0 < i < n - 1:
            dx, dy = x[i] - pt[0, m - 1], y[i] - pt[1, m - 1]
            ex, ey = x[i + 1] - x[i], y[i + 1] - y[i]
            d2 = dx * dx + dy * dy
            if d2 < 9.0 and dx * ex + dy * ey > 0.93 * math.sqrt(d2 * (ex * ex + ey * ey)):
                continue
        pt[0, m], pt[1, m], pt[2, m], pt[3, m], pt[4, m], pt[5, m] = x[i], y[i], amp[i], left[i], right[i], arc[i]
        m += 1
    x, y, amp, left, right, arc, tx, ty = pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6], pt[7]
    for i in range(m):
        a = i - 1 if i > 0 else 0
        b = i + 1 if i + 1 < m else m - 1
        dx, dy = x[b] - x[a], y[b] - y[a]
        q = math.sqrt(dx * dx + dy * dy) + 1e-9
        tx[i], ty[i] = dx / q, dy / q
    for i in range(m - 1):
        a0, a1 = amp[i], amp[i + 1]
        if a0 < 0.25 and a1 < 0.25 and a0 * 256.0 < 1.0 and a1 * 256.0 < 1.0:
            continue
        dx, dy = x[i + 1] - x[i], y[i + 1] - y[i]
        q = math.sqrt(dx * dx + dy * dy)
        if q < 1e-6:
            continue
        ux, uy = dx / q, dy / q
        reach = 2.7 * max(left[i], left[i + 1], right[i], right[i + 1]) + 1.0
        i0 = max(int(math.floor(min(x[i], x[i + 1]) - reach)), 0)
        i1 = min(int(math.ceil(max(x[i], x[i + 1]) + reach)) + 1, w)
        j0 = max(int(math.floor(min(y[i], y[i + 1]) - reach)), 0)
        j1 = min(int(math.ceil(max(y[i], y[i + 1]) + reach)) + 1, h)
        for j in range(j0, j1):
            for k in range(i0, i1):
                px, py = k - x[i], j - y[i]
                off = px * uy - py * ux
                if off > reach or off < -reach:
                    continue
                s0 = px * tx[i] + py * ty[i]
                s1 = (x[i + 1] - k) * tx[i + 1] + (y[i + 1] - j) * ty[i + 1]
                if s0 < 0.0 or s1 <= 0.0:
                    continue
                t = s0 / (s0 + s1 + 1e-9)
                s = (left[i] + (left[i + 1] - left[i]) * t) if off < 0.0 else (right[i] + (right[i + 1] - right[i]) * t)
                g = off * off / (2.0 * s * s)
                if g > 3.7:
                    continue
                v = (a0 + (a1 - a0) * t) * math.exp(-g)
                if bead > 0.0:
                    l = arc[i] + (arc[i + 1] - arc[i]) * t
                    v *= 1.0 + bead * math.cos(5.2 * l + phase + 2.1 * math.sin(0.83 * l + 1.7 * phase)) * (0.55 + 0.45 * math.sin(0.41 * l + 3.0 * phase))
                img[j, k] += v

@njit(cache=True, fastmath=True, inline="always")
def _tile(tile, u, v):
    n = tile.shape[0]
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    i0, j0 = int(fu) % n, int(fv) % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    return ((tile[j0, i0] * (1 - a) + tile[j0, i1] * a) * (1 - b)
            + (tile[j1, i0] * (1 - a) + tile[j1, i1] * a) * b)


@njit(cache=True, fastmath=True, inline="always")
def _hash(a, k):
    """Reproducible number in 0..1 from a fibre's phase and a counter."""
    v = math.sin(a * 127.1 + k * 311.7) * 43758.5453
    return v - math.floor(v)


@njit(cache=True, fastmath=True, inline="always")
def _weave(tile, d, x, y, phase):
    """Straight filaments of direction bin ``d`` at a place on the glass (um)."""
    a = d * math.pi / N_DIR
    c, s = math.cos(a), math.sin(a)
    k = tile.shape[0] / TILE_UM
    n = _tile(tile, ((x * c + y * s) / 2.4 + 17.3 * d + 29.0 * phase) * k, ((y * c - x * s) / 0.42 + 41.7 * d + 13.0 * phase) * k)
    return max(n, 0.0)


@njit(cache=True, fastmath=True, nogil=True)
def lamellipodium(img, x, y, net, flow, tile, rough, x0, y0, scale, weave):
    """Paint the branched network that hangs behind the edge ``(x, y)`` (px, closed, n + 1 points).

    ``net`` holds its density by depth.  The filament pattern is anchored to the glass and
    carried rearwards by ``flow`` (cycles); two patterns take turns so that it renews itself
    as it goes, like the turnover of the real network.
    """
    h, w = img.shape
    m = x.shape[0] - 1
    if m < 4:
        return
    nx, ny = np.empty(m + 1), np.empty(m + 1)
    for i in range(m):
        a, b = (i - 2) % m, (i + 2) % m
        dx, dy = x[b] - x[a], y[b] - y[a]
        q = math.sqrt(dx * dx + dy * dy) + 1e-9
        nx[i], ny[i] = dy / q, -dx / q
    nx[m], ny[m] = nx[0], ny[0]
    layers = K.N_NET
    # Filaments branch sideways too: no steps along the edge
    raw, net = net, np.empty((m + 1, layers))
    for i in range(m):
        for a in range(layers):
            net[i, a] = (6.0 * raw[i, a] + 4.0 * (raw[(i - 1) % m, a] + raw[(i + 1) % m, a]) + raw[(i - 2) % m, a] + raw[(i + 2) % m, a]) / 16.0
    net[m] = net[0]
    tile_px = rough.shape[0] / TILE_UM
    dz = K.NET_DX * scale
    deep = (layers - 1) * dz
    cyc, phase, share, slide = np.empty(2), np.empty(2), np.empty(2), np.empty(2)
    for q in range(2):
        cyc[q] = flow + 0.5 * q
        phase[q] = math.floor(cyc[q])
        u = cyc[q] - phase[q]
        share[q] = 1.0 - abs(2.0 * u - 1.0)
        slide[q] = (u - 0.5) * K.FLOW_CYCLE
        phase[q] = phase[q] * 2.0 + q
    for i in range(m):
        top = 0.0
        for a in range(layers):
            top = max(top, net[i, a], net[i + 1, a])
        if top < 0.015:
            continue
        ex, ey = x[i + 1] - x[i], y[i + 1] - y[i]
        lo_x = min(x[i], x[i + 1], x[i] - deep * nx[i], x[i + 1] - deep * nx[i + 1])
        hi_x = max(x[i], x[i + 1], x[i] - deep * nx[i], x[i + 1] - deep * nx[i + 1])
        lo_y = min(y[i], y[i + 1], y[i] - deep * ny[i], y[i + 1] - deep * ny[i + 1])
        hi_y = max(y[i], y[i + 1], y[i] - deep * ny[i], y[i + 1] - deep * ny[i + 1])
        i0, i1 = max(int(math.floor(lo_x)) - 1, 0), min(int(math.ceil(hi_x)) + 2, w)
        j0, j1 = max(int(math.floor(lo_y)) - 1, 0), min(int(math.ceil(hi_y)) + 2, h)
        if i0 >= i1 or j0 >= j1:
            continue
        q = math.sqrt(ex * ex + ey * ey) + 1e-9
        ux, uy = ex / q, ey / q
        grow = math.atan2(ny[i] + ny[i + 1], nx[i] + nx[i + 1])
        for j in range(j0, j1):
            for k in range(i0, i1):
                px, py = k - x[i], j - y[i]
                # Between the two normals that bound this stretch of the edge
                s0 = px * ny[i] * -1.0 + py * nx[i]
                s1 = -(k - x[i + 1]) * -ny[i + 1] - (j - y[i + 1]) * nx[i + 1]
                if s0 < 0.0 or s1 <= 0.0:
                    continue
                z = (py * ux - px * uy) / dz
                if z < -1.5 / dz or z >= layers - 1.0:
                    continue
                z = max(z, 0.0)
                # The network is taken apart unevenly: its rear border is ragged
                gx, gy = x0 + k / scale, y0 + j / scale
                z = min(z * (1.0 + 0.30 * _tile(rough, gx * tile_px, gy * tile_px)), layers - 1.001) if z > 0.0 else z
                z = max(z, 0.0)
                t = s0 / (s0 + s1 + 1e-9)
                a = int(z)
                f = z - a
                v = ((net[i, a] * (1 - f) + net[i, a + 1] * f) * (1 - t)
                     + (net[i + 1, a] * (1 - f) + net[i + 1, a + 1] * f) * t)
                v *= min((layers - 1.0 - z) / 3.0, 1.0)
                if v < 0.01:
                    continue
                if weave > 0.0:
                    mx, my = nx[i] * (1 - t) + nx[i + 1] * t, ny[i] * (1 - t) + ny[i + 1] * t
                    tone = 0.0
                    # The mesh is no lattice: directions differ from place to place, and so does its density
                    lean = 0.65 * _tile(rough, gx * tile_px * 0.8 + 50.0, gy * tile_px * 0.8)
                    clump = _tile(tile, gx * tile_px * 0.8, gy * tile_px * 0.8)
                    for side in (-1.0, 1.0):
                        d = (grow + side * NET_ANGLE) / math.pi * N_DIR + lean
                        d0 = math.floor(d)
                        fd = d - d0
                        for r in range(2):
                            X, Y = gx + mx * slide[r], gy + my * slide[r]
                            tone += share[r] * ((1 - fd) * _weave(tile, int(d0) % N_DIR, X, Y, phase[r])
                                                + fd * _weave(tile, int(d0 + 1) % N_DIR, X, Y, phase[r]))
                    v *= max(1.0 + weave * (0.74 * (tone - 0.8) + 0.16 * clump), 0.2)
                if v > img[j, k]:
                    img[j, k] = v

@njit(cache=True, fastmath=True, nogil=True)
def bumps(img, x, y, ra, rb, c, s, amp, power):
    """Add smooth elliptical bumps ``amp * (1 - q^2)^power``."""
    h, w = img.shape
    for n in range(x.shape[0]):
        if abs(amp[n]) < 1e-4:
            continue
        r = max(ra[n], rb[n]) + 1.0
        i0, i1 = max(int(x[n] - r), 0), min(int(x[n] + r) + 2, w)
        j0, j1 = max(int(y[n] - r), 0), min(int(y[n] + r) + 2, h)
        for j in range(j0, j1):
            for i in range(i0, i1):
                dx, dy = i - x[n], j - y[n]
                u = (dx * c[n] + dy * s[n]) / ra[n]
                v = (-dx * s[n] + dy * c[n]) / rb[n]
                q = 1.0 - u * u - v * v
                if q > 0.0:
                    img[j, i] += amp[n] * q ** power[n]


# ── Outline and thickness ────────────────────────────────────────────────────

(E_X, E_Y, E_LEAD, E_CABLE, E_NX, E_NY, E_ARC, E_TONE, NE) = range(9)


@njit(cache=True, inline="always")
def _swell(t):
    """Size of a bleb over its life: out in a rush, back in slowly."""
    return K._step01(t / 0.18) * (1.0 - K._step01((t - 0.35) / 0.65))


@njit(cache=True, fastmath=True, nogil=True)
def outline(p, act, cort, n, k, c, strand, bleb, fine, coarse, out):
    """Fine outline (um) with everything that is too small for the mechanics.

    Spline through the contour nodes, plus raggedness that belongs to the glass and is renewed
    in place, plus the cusps that tethers pull out of the membrane, plus blebs.
    """
    m = n * k
    for i in range(n):
        a, b, d = (i - 1) % n, (i + 1) % n, (i + 2) % n
        for q in range(k):
            t = q / k
            w0, w1 = -0.5 * t + t * t - 0.5 * t ** 3, 1.0 - 2.5 * t * t + 1.5 * t ** 3
            w2, w3 = 0.5 * t + 2.0 * t * t - 1.5 * t ** 3, -0.5 * t * t + 0.5 * t ** 3
            r = i * k + q
            for j in range(2):
                out[r, j] = p[a, j] * w0 + p[i, j] * w1 + p[b, j] * w2 + p[d, j] * w3
            out[r, E_LEAD] = min(max(act[i] * (1 - t) + act[b] * t, 0.0), 1.3)
            out[r, E_CABLE] = min(max(cort[i] * (1 - t) + cort[b] * t, 0.0), 1.0)
    for r in range(m):
        a, b = (r - 1) % m, (r + 1) % m
        dx, dy = out[b, E_X] - out[a, E_X], out[b, E_Y] - out[a, E_Y]
        q = math.sqrt(dx * dx + dy * dy) + 1e-9
        out[r, E_NX], out[r, E_NY] = dy / q, -dx / q
    ball = c[K.ROUND]
    px = TILE_PX / TILE_UM
    move = np.empty(m)
    for r in range(m):
        x, y, lead = out[r, E_X], out[r, E_Y], out[r, E_LEAD]
        slow, fast = _tile(coarse, x * px, y * px), _tile(fine, x * px, y * px)
        out[r, E_TONE] = _tile(coarse, x * 1.3 + 211.0, y * 1.3 + 97.0)
        move[r] = ((0.13 + 0.34 * min(lead, 1.0)) * slow + 0.13 * min(lead, 1.0) * fast) * (1.0 - 0.75 * ball)
    # Membrane is drawn out where a tether holds on to the glass
    for i in range(strand.shape[0]):
        s = strand[i]
        if s[K.S_KIND] != K.RETRACT or s[K.S_W] < 0.01:
            continue
        a = 1.5 * s[K.S_W] * s[K.S_THICK] * (1.0 - 0.85 * ball)
        for r in range(m):
            dx, dy = out[r, E_X] - s[K.S_RX], out[r, E_Y] - s[K.S_RY]
            d2 = dx * dx + dy * dy
            if d2 < 16.0:
                move[r] += a * (1.0 - min(out[r, E_LEAD], 1.0)) * math.exp(-math.sqrt(d2 + 0.02) / 0.75)
    for i in range(bleb.shape[0]):
        b = bleb[i]
        if b[K.B_ON] == 0.0:
            continue
        t = b[K.B_AGE] / b[K.B_LIFE]
        a = b[K.B_SIZE] * _swell(t)
        for r in range(m):
            dx, dy = out[r, E_X] - c[K.NX], out[r, E_Y] - c[K.NY]
            q = math.atan2(dy, dx) - b[K.B_ANG]
            q = math.atan2(math.sin(q), math.cos(q)) * math.sqrt(dx * dx + dy * dy) / b[K.B_WID]
            if abs(q) < 2.2:
                move[r] += a * math.exp(-abs(q) ** 2.4)
    for r in range(m):
        out[r, E_X] += move[r] * out[r, E_NX]
        out[r, E_Y] += move[r] * out[r, E_NY]
    out[m] = out[0]
    out[0, E_ARC] = 0.0
    for r in range(1, m + 1):
        out[r, E_ARC] = out[r - 1, E_ARC] + math.sqrt((out[r, E_X] - out[r - 1, E_X]) ** 2 + (out[r, E_Y] - out[r - 1, E_Y]) ** 2)


@njit(cache=True, fastmath=True, nogil=True)
def thickness(wide, x0, y0, c, dirs, ox, oy, out):
    """Smooth maps on a coarse grid: height above the glass, nearness of the body, fibre direction."""
    nx, ny, axis, elong = c[K.NX], c[K.NY], c[K.AXIS], c[K.ELONG]
    size = max(c[K.SIZE], 0.75) ** 0.6
    ca, sa = math.cos(axis), math.sin(axis)
    la = (17.0 + 16.0 * elong) * size
    lb = (15.0 - 3.0 * elong) * size
    h, w = wide.shape
    for j in range(h):
        for i in range(w):
            out[j, i, 3] = wide[j, i]
            if wide[j, i] < 0.02:
                continue
            dx, dy = x0 + i * MAP - nx, y0 + j * MAP - ny
            u = (dx * ca + dy * sa) / la
            v = (-dx * sa + dy * ca) / lb
            r2 = u * u + v * v
            q = min(max((wide[j, i] - 0.46) / 0.50, 0.0), 1.0)
            q = q * q * (3.0 - 2.0 * q)
            body = math.exp(-r2 / 5.0)
            out[j, i, 0] = q * (0.05 + 0.20 * body + 0.75 / (1.0 + 0.9 * r2) ** 2)
            out[j, i, 1] = body
            # Fine bundles follow the same map of tension as the fibres
            d = K._director(dirs, ox, oy, x0 + i * MAP, y0 + j * MAP) - c[K.PULL]
            out[j, i, 2] = d - math.pi * math.floor(d / math.pi + 0.5)


@njit(cache=True, fastmath=True, nogil=True)
def depth_map(p, n, x0, y0, out):
    """Distance to the outline (um, positive inside) at the nodes of the coarse grid; returns its maximum."""
    h, w = out.shape
    top = 0.0
    for j in range(h):
        for i in range(w):
            x, y = x0 + i * MAP, y0 + j * MAP
            best, inside = 1e18, False
            for a in range(n):
                b = a + 1 if a + 1 < n else 0
                ex, ey = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
                dx, dy = x - p[a, 0], y - p[a, 1]
                t = min(max((dx * ex + dy * ey) / (ex * ex + ey * ey + 1e-9), 0.0), 1.0)
                d2 = (dx - t * ex) ** 2 + (dy - t * ey) ** 2
                if d2 < best:
                    best = d2
                if (p[a, 1] > y) != (p[b, 1] > y) and dx < dy * ex / ey:
                    inside = not inside
            d = math.sqrt(best)
            out[j, i] = d if inside else -d
            top = max(top, out[j, i])
    return top


@njit(cache=True, fastmath=True, inline="always")
def _dome(d, r):
    """Height of a drop at distance ``d`` from its outline: a sphere where the outline is a circle."""
    u = 1.0 - min(max(d / r, 0.0), 1.0)
    return math.sqrt(max(1.0 - u * u, 0.0))


# ── Phalloidin: everything that fills the area of a cell ─────────────────────

@njit(cache=True, fastmath=True, nogil=True)
def actin_field(img, mask, maps, gx0, gy0, ox, oy, scale, pull, stain_comb, radius, ball, fine, coarse, comb):
    """Lamella, haze of the body, cortical mesh and the comb of fine bundles in one pass.

    ``maps`` (see :func:`thickness`) are sampled on a grid of a few pixels and interpolated.
    ``comb`` holds streaks along x; it is laid out in fixed directions on the glass that take
    turns as the axis of the cell turns, as bundles reassemble instead of swivelling.
    """
    h, w = img.shape
    bs = 8 if scale >= 4.0 else 4
    k = 1.0 / (scale * MAP)
    ax, ay = (ox - gx0) / MAP, (oy - gy0) / MAP
    mh, mw = maps.shape[:2]
    px, cp = TILE_PX / TILE_UM, comb.shape[0] / TILE_UM
    du = 1.0 / scale
    cs = np.empty((N_COMB, 2))
    for d in range(N_COMB):
        cs[d, 0], cs[d, 1] = math.cos(d * math.pi / N_COMB), math.sin(d * math.pi / N_COMB)
    node = np.empty((2, w // bs + 2, 5))
    lace = scale >= 1.8
    for bj in range(0, h, bs):
        for r in range(2):
            v = min(max((bj + r * bs) * k + ay, 0.0), mh - 1.001)
            jv = int(v)
            fv = v - jv
            for bi in range(node.shape[1]):
                u = min(max(bi * bs * k + ax, 0.0), mw - 1.001)
                iu = int(u)
                fu = u - iu
                for q in range(5):
                    node[r, bi, q] = ((maps[jv, iu, q] * (1 - fu) + maps[jv, iu + 1, q] * fu) * (1 - fv)
                                      + (maps[jv + 1, iu, q] * (1 - fu) + maps[jv + 1, iu + 1, q] * fu) * fv)
        for bi in range(0, w, bs):
            b = bi // bs
            for j in range(bj, min(bj + bs, h)):
                fv = (j - bj) / bs
                for i in range(bi, min(bi + bs, w)):
                    if mask[j, i] == 0:
                        continue
                    fu = (i - bi) / bs
                    w00, w01, w10, w11 = (1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv
                    tall = node[0, b, 0] * w00 + node[0, b + 1, 0] * w01 + node[1, b, 0] * w10 + node[1, b + 1, 0] * w11
                    body = node[0, b, 1] * w00 + node[0, b + 1, 1] * w01 + node[1, b, 1] * w10 + node[1, b + 1, 1] * w11
                    turn = node[0, b, 2] * w00 + node[0, b + 1, 2] * w01 + node[1, b, 2] * w10 + node[1, b + 1, 2] * w11
                    wide = node[0, b, 3] * w00 + node[0, b + 1, 3] * w01 + node[1, b, 3] * w10 + node[1, b + 1, 3] * w11
                    X, Y = ox + i * du, oy + j * du
                    slow = _tile(coarse, X * px, Y * px)
                    broad = _tile(coarse, X * 0.7 + 60.0, Y * 0.7)          # patches of ~10 um
                    v = F_LAMELLA * (1.0 + 0.22 * broad) + F_BODY * tall * (1.0 + 0.10 * slow)
                    if lace:
                        n = _tile(fine, X * px, Y * px) + 0.35 * slow
                        n = 1.0 / (1.0 + 3.5 * n * n)
                        v += F_MESH * (0.55 + 0.9 * tall) * (n * n - 0.35)
                    if stain_comb > 0.02:
                        deep = min(max((wide - 0.60) / 0.36, 0.0), 1.0)
                        g = stain_comb * deep * (0.30 + 0.70 * min(1.5 * body, 1.0)) * max(1.0 + 0.55 * broad, 0.15)
                        if g > 0.01:
                            d = (pull + turn) / math.pi * N_COMB
                            f = math.floor(d)
                            t = d - f
                            t = t * t * (3.0 - 2.0 * t)
                            a = int(f) % N_COMB
                            bend = (0.55 * _tile(coarse, X * 0.62 + 11.0, Y * 0.62 + 77.0) + 0.8 * broad) * cp
                            q = (a + 1) % N_COMB
                            s0 = _tile(comb, (X * cs[a, 0] + Y * cs[a, 1]) * cp + 37.0 * a, (Y * cs[a, 0] - X * cs[a, 1]) * cp + 91.0 * a + bend)
                            s1 = _tile(comb, (X * cs[q, 0] + Y * cs[q, 1]) * cp + 37.0 * q, (Y * cs[q, 0] - X * cs[q, 1]) * cp + 91.0 * q + bend)
                            v += F_COMB * g * (s0 * (1 - t) + s1 * t)
                    if ball > 0.0:
                        # Cortex of a sphere in projection: brightest at its rim
                        z = _dome(node[0, b, 4] * w00 + node[0, b + 1, 4] * w01 + node[1, b, 4] * w10 + node[1, b + 1, 4] * w11, radius)
                        v += (F_BALL * (0.40 + 0.45 * z + 0.12 * (1.0 - z) ** 2 + 0.07 * slow) - v) * ball
                    img[j, i] += v * mask[j, i] * (1.0 / 255.0)


# ── Phalloidin: bundles ──────────────────────────────────────────────────────

@njit(cache=True, fastmath=True, nogil=True)
def _stroke(img, x, y, amp, sig_um, arc, scale, bead, phase, buf):
    """Splat a line of physical half-width ``sig_um`` at the resolution of the image."""
    m = x.shape[0]
    a, s = buf[0, :m], buf[1, :m]
    for i in range(m):
        w = sig_um[i] * scale
        s[i] = math.sqrt(w * w + MIN_SIGMA_PX * MIN_SIGMA_PX)
        a[i] = amp[i] * w / s[i]
    ribbon(img, x, y, a, s, s, arc, bead, phase)


@njit(cache=True, fastmath=True, nogil=True)
def draw_fibres(img, fib, fnode, ox, oy, scale, c, gain, relief):
    """Draw all stress fibres of a cell, as phalloidin signal or (``relief``) as thin ridges.

    A fibre is a bundle: strands of different length run side by side, part and join again,
    and converge on the adhesion, where the bundle is brightest and stops within a micron.
    """
    sub = 1 if scale < 1.5 else (2 if scale < 3.0 else 3)
    m = (K.N_NODE - 1) * sub + 1
    x, y, u, arc = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    tx, ty = np.empty(m), np.empty(m)
    qx, qy, amp, sig = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    buf = np.empty((2, m))
    bead = 0.0 if relief else 0.22 * min(max((scale - 2.2) / 3.0, 0.0), 1.0)
    nx, ny, rx, ry = c[K.NX], c[K.NY], c[K.NRX], c[K.NRY]
    ca, sa = math.cos(c[K.NANG]), math.sin(c[K.NANG])
    last = K.N_NODE - 1
    h, w = img.shape
    for k in range(fib.shape[0]):
        f = fib[k]
        kind, load = f[K.F_KIND], f[K.F_W]
        if kind == 0.0 or load < 0.004 or (relief and (kind == K.DORSAL or load < 0.12)):
            continue
        node = fnode[k]
        # A freed fibre shortens from its loose end; the rest stays where it was
        e0, e1 = f[K.F_E0], f[K.F_E1]
        lo_x = lo_y = 1e9
        hi_x = hi_y = -1e9
        for i in range(m):
            u[i] = i / (m - 1.0)
            t = (e0 + (1.0 - e1 - e0) * u[i]) * last
            j = min(int(t), last - 1)
            t -= j
            a, b = max(j - 1, 0), min(j + 2, last)
            w0, w1 = -0.5 * t + t * t - 0.5 * t ** 3, 1.0 - 2.5 * t * t + 1.5 * t ** 3
            w2, w3 = 0.5 * t + 2.0 * t * t - 1.5 * t ** 3, -0.5 * t * t + 0.5 * t ** 3
            x[i] = (node[a, 0] * w0 + node[j, 0] * w1 + node[j + 1, 0] * w2 + node[b, 0] * w3 - ox) * scale
            y[i] = (node[a, 1] * w0 + node[j, 1] * w1 + node[j + 1, 1] * w2 + node[b, 1] * w3 - oy) * scale
            arc[i] = 0.0 if i == 0 else arc[i - 1] + math.sqrt((x[i] - x[i - 1]) ** 2 + (y[i] - y[i - 1]) ** 2) / scale
            lo_x, hi_x, lo_y, hi_y = min(lo_x, x[i]), max(hi_x, x[i]), min(lo_y, y[i]), max(hi_y, y[i])
        pad = 3.0 * scale
        if hi_x < -pad or hi_y < -pad or lo_x > w + pad or lo_y > h + pad:
            continue
        for i in range(m):
            a, b = max(i - 1, 0), min(i + 1, m - 1)
            dx, dy = x[b] - x[a], y[b] - y[a]
            q = math.sqrt(dx * dx + dy * dy) + 1e-9
            tx[i], ty[i] = dx / q, dy / q
        long = arc[m - 1] + 1e-6
        phase, mass, s0 = f[K.F_PH], f[K.F_M], f[K.F_SIG]
        ph = 6.283 * phase
        bundle = kind == K.VENTRAL or kind == K.CAP
        strands = 1 + int(5.0 * mass + 1.6 * phase) if bundle else 1 + int(2.0 * phase)
        shown = 1 if scale < 1.5 or relief else (min(strands, 3) if scale < 3.0 else strands)
        level = gain * load * (1.0 if relief else math.sqrt(0.30 / s0)) * (1.0 if bundle else 0.55)
        if not relief and shown < strands:
            level *= 1.0 + 0.22 * (strands - shown)
        held0, held1 = max(1.0 - 9.0 * e0, 0.0), max(1.0 - 9.0 * e1, 0.0)
        spread = 0.16 + 0.95 * mass
        for q in range(shown):
            ha, hb, hc, hd = _hash(phase, 4 * q + 1), _hash(phase, 4 * q + 2), _hash(phase, 4 * q + 3), _hash(phase, 4 * q + 4)
            side = 0.0 if q == 0 else (1.0 if q % 2 else -1.0) * (0.35 + 0.65 * ha) * (1.0 + 0.45 * (q // 2)) * spread
            start, stop = (0.0, 1.0) if q == 0 or not bundle else (0.42 * hc * hc, 1.0 - 0.42 * hd * hd)
            part = (1.4 + 3.2 * hb) * (1.0 if side > 0.0 else -1.0) if q > 0 and bundle and long > 14.0 and ha < 0.40 else 0.0
            if part != 0.0:                 # this strand leaves the bundle for an adhesion nearby
                stop = 0.90 + 0.10 * hd
            for i in range(m):
                v = u[i]
                near = min(min(v, 1.0 - v) / 0.16, 1.0)
                off = side * (near * (2.0 - near)) * (1.0 + 0.55 * math.sin((3.0 + 5.0 * hb) * v + 6.28 * hc)) * scale
                if part != 0.0:
                    g = max((v if hd > 0.5 else 1.0 - v) - 0.40, 0.0) / 0.60
                    off += part * g * g * (1.25 - 0.25 * g) * scale
                off += (0.0 if relief else 0.12) * near * math.sin(9.0 * v + ph + 2.0 * q) * scale
                qx[i], qy[i] = x[i] - ty[i] * off, y[i] + tx[i] * off
                run = 1.0 + 0.30 * math.sin((3.0 + 4.0 * ha) * v + ph + q) + 0.20 * math.sin((11.0 + 6.0 * hb) * v + 2.3 * ph + 1.9 * q)
                s = (s0 if q == 0 else 0.13 + 0.07 * hb) * (0.75 + 0.40 * min(load, 1.0))
                if q > 0:
                    run *= (0.30 + 0.38 * hb) * min(max((v - start) / 0.10, 0.0), 1.0) * min(max((stop - v) / 0.10, 0.0), 1.0)
                if kind == K.ARC:
                    run *= max(math.sin(math.pi * v), 0.0) ** 0.7
                elif kind == K.DORSAL:
                    run *= (1.0 - 0.60 * v) * min(0.3 + v * long / 0.8, 1.0)
                else:
                    # Anchored ends stop short, loose ends fray
                    d0, d1 = v * long, (1.0 - v) * long
                    run *= min(max(d0 / (0.9 + 6.0 * (1.0 - held0)) + 0.25 * held0, 0.0), 1.0) * min(max(d1 / (0.9 + 6.0 * (1.0 - held1)) + 0.25 * held1, 0.0), 1.0)
                    if not relief:
                        run *= 1.0 + 0.55 * (held0 * math.exp(-(d0 / 3.0) ** 2) + held1 * math.exp(-(d1 / 3.0) ** 2))
                if kind == K.CAP and not relief:
                    # Rises above the focal plane where it crosses the nucleus
                    dx, dy = qx[i] / scale + ox - nx, qy[i] / scale + oy - ny
                    g = ((dx * ca + dy * sa) / rx) ** 2 + ((-dx * sa + dy * ca) / ry) ** 2
                    broad = 1.0 + 0.8 * math.exp(-0.9 * g)
                    s *= broad
                    run /= broad ** 0.6
                amp[i] = level * run
                sig[i] = s + (0.10 if relief else 0.0)
            _stroke(img, qx, qy, amp, sig, arc, scale, bead, ph + q, buf)


@njit(cache=True, fastmath=True, nogil=True)
def draw_strands(img, strand, ox, oy, scale, gain, spike):
    """Draw filopodia and tethers.

    Tethers are thin tubes: taut or slack, some forked, and beaded where the membrane swells.
    """
    m = 21
    x, y, amp, sig, arc = np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.zeros(m)
    buf = np.empty((2, m))
    for k in range(strand.shape[0]):
        s = strand[k]
        if s[K.S_KIND] == 0.0 or s[K.S_W] < 0.004:
            continue
        held = s[K.S_KIND] == K.RETRACT
        thick = s[K.S_THICK] if held else 0.75
        dx, dy = s[K.S_X] - s[K.S_RX], s[K.S_Y] - s[K.S_RY]
        long = math.sqrt(dx * dx + dy * dy)
        seed = s[K.S_LEN] if held else 0.5
        swell = 1.1 * max(_hash(seed, 1) - 0.35, 0.0) if held else 0.0
        limbs = 2 if held and long > 5.0 and _hash(seed, 2) < 0.30 else 1
        for limb in range(limbs):
            t0, tilt, reach = 0.0, 0.0, 1.0
            if limb == 1:                   # a side branch to a foothold of its own
                t0 = 0.30 + 0.35 * _hash(seed, 3)
                tilt = (0.25 + 0.35 * _hash(seed, 4)) * (1.0 if seed > 0.5 else -1.0)
                reach = (1.0 - t0) * (0.45 + 0.55 * _hash(seed, 5))
            wave = 0.0 if not held else s[K.S_BOW] * (1.6 * _hash(seed, 6) - 0.3)
            for i in range(m):
                t = i / (m - 1.0)
                u = t0 if limb == 1 else t
                bow = s[K.S_BOW] * 4.0 * u * (1.0 - u) + wave * math.sin(6.283 * u)
                a, b = u, bow
                if limb == 1:
                    a, b = a + reach * t, b + reach * t * (tilt + 0.3 * tilt * t)
                x[i] = (s[K.S_RX] + dx * a - dy * b - ox) * scale
                y[i] = (s[K.S_RY] + dy * a + dx * b - oy) * scale
                if held:
                    run = 0.75 + 0.30 * math.sin(7.0 * t + 40.0 * s[K.S_BOW]) + 0.5 * math.exp(-((t - 1.0) * long / 0.9) ** 2)
                    for q in range(4):
                        g = (t - 0.12 - 0.8 * _hash(seed, 8 + q + 4 * limb)) * long / 0.75
                        if abs(g) < 2.5:
                            run += swell * math.exp(-g * g)
                    if limb == 1:
                        run *= 0.7
                    else:                   # many may share one root: they thin out towards it
                        run *= 0.45 + 0.55 * min(t * long / 4.0, 1.0)
                else:
                    run = 1.0 - 0.6 * t
                amp[i] = gain * s[K.S_W] * thick * run
                sig[i] = 0.10 + 0.05 * thick
            _stroke(img, x, y, amp, sig, arc, scale, 0.0, 0.0, buf)
        if spike > 0.0 and not held:
            # The bundle is rooted in the branched network
            root = SPIKE * (0.7 + 0.8 * _hash(0.5 + 3.0 * abs(s[K.S_BOW]), 1))
            for i in range(m):
                t = i / (m - 1.0)
                x[i] = (s[K.S_RX] - s[K.S_DX] * root * t - ox) * scale
                y[i] = (s[K.S_RY] - s[K.S_DY] * root * t - oy) * scale
                amp[i] = spike * s[K.S_W] * (1.0 - t * (0.55 + 0.45 * t))
            _stroke(img, x, y, amp, sig, arc, scale, 0.0, 0.0, buf)


# ── Nucleus ──────────────────────────────────────────────────────────────────

@njit(cache=True, fastmath=True, nogil=True)
def nucleus(body, rim, tex, x, y, ang, rx, ry, form, still, churn, scale, seed):
    """Irregular nuclear body, envelope and chromatin on a patch (positions in px).

    Several nuclei may be drawn into the same patch.  Chromatin belongs to its nucleus, but part
    of its texture is renewed as it breathes.
    """
    h, w = body.shape
    c, s = math.cos(ang), math.sin(ang)
    r = 1.25 * max(rx, ry) * scale
    i0, i1 = max(int(x - r), 0), min(int(x + r) + 2, w)
    j0, j1 = max(int(y - r), 0), min(int(y + r) + 2, h)
    du = TILE_PX / TILE_UM / scale
    soft = max(0.45 / rx, 0.5 / (scale * rx))
    for j in range(j0, j1):
        for i in range(i0, i1):
            dx, dy = i - x, j - y
            a, b = dx * c + dy * s, -dx * s + dy * c
            u, v = a / (rx * scale), b / (ry * scale)
            q = math.sqrt(u * u + v * v) + 1e-6
            cu, su = u / q, v / q
            c2, s2 = cu * cu - su * su, 2 * cu * su
            c3, s3 = c2 * cu - s2 * su, s2 * cu + c2 * su
            c4, s4 = c2 * c2 - s2 * s2, 2 * c2 * s2
            c5, s5 = c4 * cu - s4 * su, s4 * cu + c4 * su
            wob = 1.0 + (form[0] * c2 + form[1] * s2 + form[2] * c3 + form[3] * s3
                         + form[4] * c4 + form[5] * s4 + form[6] * c5 + form[7] * s5)
            q /= wob
            if q > 1.22:
                continue
            e = min(max((1.0 - q) / (2.0 * soft) + 0.5, 0.0), 1.0)
            e = e * e * (3.0 - 2.0 * e)
            dome = e * (0.52 + 0.48 * math.sqrt(max(1.0 - q * q, 0.0)))
            body[j, i] = max(body[j, i], dome)
            z = (q - 0.985) / max(0.045, 0.6 * soft)
            rim[j, i] += math.exp(-z * z) * max(0.75 + 2.5 * (form[2] * c3 + form[5] * s4 + form[7] * s5) + 0.3 * form[8] * cu, 0.1)
            tex[j, i] = e * (0.80 * _tile(still, a * du + seed * 97.0, b * du + seed * 41.0)
                             + 0.55 * _tile(churn, a * du + seed * 31.0, b * du + seed * 77.0))


@njit(cache=True, fastmath=True, nogil=True)
def optical_field(path, height, mask, maps, gx0, gy0, clear, ox, oy, nx, ny, scale, fine, coarse, comb, pull, stain_comb,
                  radius, ball):
    """Optical path of cytoplasm: smooth lamella, granular hump, and the sphere of a rounded cell.

    DIC shows the slope of these maps, so they are sampled with quadratic B-splines: unlike
    bilinear or cubic interpolation these leave no trace of the coarse grid in the derivative.
    """
    h, w = path.shape
    mh, mw = maps.shape[:2]
    k = 1.0 / (scale * MAP)
    col = np.empty(w, np.int64)
    tap = np.empty((w, 3))
    for i in range(w):
        u = min(max((ox - gx0) / MAP + i * k, 1.0), mw - 2.001)
        c = int(u + 0.5)
        t = u - c
        col[i] = c - 1
        tap[i, 0], tap[i, 1], tap[i, 2] = 0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2
    row = np.empty((mw, 5))
    px, cp = TILE_PX / TILE_UM, comb.shape[0] / TILE_UM
    fp = fine.shape[0] / TILE_UM
    du = 1.0 / scale
    d = pull / math.pi * N_COMB
    f = math.floor(d)
    turn = d - f
    turn = turn * turn * (3.0 - 2.0 * turn)
    a, b = int(f) % N_COMB, (int(f) + 1) % N_COMB
    ca, sa = math.cos(a * math.pi / N_COMB), math.sin(a * math.pi / N_COMB)
    cb, sb = math.cos(b * math.pi / N_COMB), math.sin(b * math.pi / N_COMB)
    lace = scale >= 0.8
    for j in range(h):
        v = min(max((oy - gy0) / MAP + j * k, 1.0), mh - 2.001)
        r = int(v + 0.5)
        t = v - r
        t0, t1, t2 = 0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2
        for i in range(mw):
            for q in range(5):
                row[i, q] = maps[r - 1, i, q] * t0 + maps[r, i, q] * t1 + maps[r + 1, i, q] * t2
        for i in range(w):
            if mask[j, i] == 0:
                continue
            m = mask[j, i] * (1.0 / 255.0)
            X, Y = ox + i * du, oy + j * du
            r, t0, t1, t2 = col[i], tap[i, 0], tap[i, 1], tap[i, 2]
            tall = row[r, 0] * t0 + row[r + 1, 0] * t1 + row[r + 2, 0] * t2
            near = row[r, 1] * t0 + row[r + 1, 1] * t1 + row[r + 2, 1] * t2
            wide = row[r, 3] * t0 + row[r + 1, 3] * t1 + row[r + 2, 3] * t2
            height[j, i] = tall
            v = OPD_SHEET * (0.35 + 0.65 * min(max((wide - 0.45) / 0.3, 0.0), 1.0)) + 0.10 * near + OPD_BODY * tall
            z = 0.0
            if ball > 0.0:
                z = _dome(row[r, 4] * t0 + row[r + 1, 4] * t1 + row[r + 2, 4] * t2, radius)
                v += (OPD_BALL * z - v) * ball
            grit = tall * clear[j, i] * min(max((tall - 0.06) / 0.30, 0.10), 1.0)
            if lace:
                # Organelles below the resolution limit drift with the nucleus while they churn
                gx, gy = X - nx + 40.0, Y - ny + 40.0
                n = _tile(fine, gx * fp, gy * fp)
                g = grit * (1.0 - ball) + 0.9 * z * ball
                v += (OPD_GRAIN * n + 0.045 * _tile(coarse, gx * px, gy * px)) * g
                # The lamella is faintly streaked and uneven
                v += 0.010 * (1.0 - ball) * _tile(coarse, X * px, Y * px)
                if stain_comb > 0.02:
                    s0 = _tile(comb, (X * ca + Y * sa) * cp + 37.0 * a, (Y * ca - X * sa) * cp + 91.0 * a)
                    s1 = _tile(comb, (X * cb + Y * sb) * cp + 37.0 * b, (Y * cb - X * sb) * cp + 91.0 * b)
                    v += 0.022 * stain_comb * (1.0 - ball) * min(max((wide - 0.6) / 0.3, 0.0), 1.0) * (s0 * (1 - turn) + s1 * turn)
            path[j, i] += v * m


@njit(cache=True, fastmath=True, nogil=True)
def threads(img, org, first, ox, oy, scale, gain, focus, buf):
    """Mitochondria: worm-like threads that bend and creep, each at its own height."""
    m = 7
    x, y, amp, sig, arc = np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.zeros(m)
    h, w = img.shape
    for k in range(first, org.shape[0]):
        o = org[k]
        half = 0.62 * o[K.O_R] * o[K.O_ASPECT]
        px, py = (o[K.O_X] - ox) * scale, (o[K.O_Y] - oy) * scale
        if o[K.O_W] < 0.01 or px < -40.0 * scale or py < -40.0 * scale or px > w + 40.0 * scale or py > h + 40.0 * scale:
            continue
        blur = min(abs(0.8 * o[K.O_Z] - focus), 3.0)
        s = o[K.O_R] * (1.0 + 0.4 * blur)
        wig = 0.9 * math.sin(17.0 * o[K.O_Z])
        x[3], y[3] = px, py
        for side in (-1, 1):                # integrate the heading outwards from the middle
            for q in range(1, 4):
                t = (q - 0.5) / 3.0 * side
                a = o[K.O_ANG] + o[K.O_BEND] * t + wig * t * t
                x[3 + side * q] = x[3 + side * (q - 1)] + side * math.cos(a) * half / 3.0 * scale
                y[3 + side * q] = y[3 + side * (q - 1)] + side * math.sin(a) * half / 3.0 * scale
        for q in range(m):
            amp[q] = gain * o[K.O_AMP] * o[K.O_W] * (1.0 if 0 < q < m - 1 else 0.35) / (1.0 + 0.4 * blur)
            sig[q] = s
        _stroke(img, x, y, amp, sig, arc, scale, 0.0, 0.0, buf)


@njit(cache=True, nogil=True)
def sample_many(f, x, y):
    """Bilinear samples of a coarse field at many places (grid units)."""
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        out[i] = K._sample(f, x[i], y[i])[0]
    return out


# ── Evolving tiles ───────────────────────────────────────────────────────────

def _comb_levels(cu: K.Culture) -> list[np.ndarray]:
    """Bright streaks out of the Gaussian streak tile, at full, half and quarter resolution."""
    if cu.comb_levels is None or cu.comb_levels[0] is not cu.streaks:
        t = np.maximum(cu.streaks - np.float32(0.45), np.float32(0.0))
        t = t * np.sqrt(t) * np.float32(1.25)
        half = cv2.resize(t, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cu.comb_levels = cu.streaks, t, half, cv2.resize(half, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    return cu.comb_levels


def _comb(cu: K.Culture, scale: float) -> np.ndarray:
    return _comb_levels(cu)[1 if scale >= 3.0 else 2 if scale >= 1.5 else 3]


# ── One cell at one magnification ────────────────────────────────────────────

class CellView:
    """Geometry of one cell in viewport pixels, shared by all channels."""

    def __init__(self, cu: K.Culture, m: int, x0: float, y0: float, scale: float, shape: tuple[int, int], focus: float):
        s = cu.s
        self.m, self.scale, self.x0, self.y0 = m, scale, x0, y0
        self.c = c = s.c[m]
        n = int(s.n[m])
        self.ok = False
        # Cells that have come off the glass go out of focus as they rise, until nothing is left of them
        slope = min(0.28 * scale ** 0.45, 0.62)
        self.soft = slope * max(abs(c[K.LIFT] - focus) - 5.5 - 3.0 / scale, 0.0) if c[K.LIFT] > 5.5 else 0.0
        self.fade = 1.0 - float(K._step01((c[K.LIFT] - 0.45 * K.GONE) / (0.5 * K.GONE)))
        raw = s.p[m, :n]
        lo, hi = raw.min(0), raw.max(0)
        strands = s.strand[m]
        far = strands[strands[:, K.S_KIND] > 0]
        reach = np.concatenate([[lo], [hi], far[:, [K.S_X, K.S_Y]]]) if len(far) else np.stack([lo, hi])
        pad = 5.0 + 2.4 * self.soft
        a = np.floor((reach.min(0) - pad - (x0, y0)) * scale).astype(int)
        b = np.ceil((reach.max(0) + pad - (x0, y0)) * scale).astype(int)
        a = np.maximum(a, 0)
        b = np.minimum(b, (shape[1], shape[0]))
        if b[0] - a[0] < 4 or b[1] - a[1] < 4 or self.fade <= 0.0:
            return
        self.ok = True
        self.box = (slice(a[1], b[1]), slice(a[0], b[0]))
        self.shape = (int(b[1] - a[1]), int(b[0] - a[0]))
        self.org = np.array([x0 + a[0] / scale, y0 + a[1] / scale])     # world position of pixel (0, 0)
        k = int(np.clip(round(K.DS * scale / 1.9), 1, 7))
        edge = np.empty((n * k + 1, NE))
        outline(s.p[m], s.act[m], s.cort[m], n, k, c, strands, s.bleb[m], *cu.grain, edge)
        self.edge = edge
        self.ex, self.ey = self.px(edge[:, :2])
        # Smooth maps are made from this very outline so that they never trail behind it
        self.gx0, self.gy0 = lo - 9.0 * MAP
        w, h = (np.ceil((hi - lo) / MAP) + 19).astype(int)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round((raw - (self.gx0, self.gy0)) / MAP * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        near = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.7)
        wide = cv2.GaussianBlur(near, (0, 0), 2.9)
        self.maps = np.zeros((h, w, 5), np.float32)
        thickness(wide, self.gx0, self.gy0, c, s.dirs[m], s.ox[m], s.oy[m], self.maps)
        # A poorly spread cell is as voluminous as a flat one, hence thick
        self.maps[..., 0] *= np.float32(max(1.0, 0.8 / c[K.SIZE], 0.85 / max(c[K.GROWN], 0.3)))
        self.mask = np.zeros(self.shape, np.uint8)
        poly = np.round(np.stack([self.ex, self.ey], 1) * 16).astype(np.int32)
        cv2.fillPoly(self.mask, [poly], 255, cv2.LINE_AA, 4)
        # Spheres that a rounded cell consists of
        twin = c[K.TWIN] > 0.0 and c[K.SEP] > 0.0
        ax = np.array([math.cos(c[K.SEPA]), math.sin(c[K.SEPA])]) * c[K.SEP]
        self.nuclei = [(c[[K.NX, K.NY]] + ax, 0), (c[[K.NX, K.NY]] - ax, 1)] if twin else [(c[[K.NX, K.NY]], 0)]
        # A cell that rounds up is as high as its volume demands: low while it is still spread out
        self.ball = float(c[K.ROUND] * min(1.3 * math.pi * K.R_ROUND ** 2 / max(c[K.AREA], 1.0), 1.0))
        self.radius = depth_map(s.p[m], n, self.gx0, self.gy0, self.maps[..., 4]) if self.ball > 0.0 else 1.0
        # Fine bundles are there as long as the cell keeps its fibres
        f = s.fib[m]
        self.combed = float(np.clip(f[f[:, K.F_KIND] > 0, K.F_W].sum() / 4.0, 0.0, 1.0)) * (1.0 - c[K.ROUND])

    def height(self) -> np.ndarray:
        """Thickness at full resolution, for signals that only need its gross shape."""
        k = self.scale * MAP
        aff = np.array([[1 / k, 0, (self.org[0] - self.gx0) / MAP], [0, 1 / k, (self.org[1] - self.gy0) / MAP]])
        return cv2.warpAffine(self.maps[..., 0], aff, self.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def network(self, cu: K.Culture, weave: float) -> np.ndarray:
        """Branched actin of the lamellipodium by density, with ``weave`` as filament contrast."""
        s, m, n = cu.s, self.m, cu.s.n[self.m]
        img = self.blank()
        net = s.net[m, :n, :K.N_NET]
        if net.max() < 0.015:
            return img
        k = (len(self.ex) - 1) // n
        ring = np.append(np.arange(n), 0)
        # Below ~0.5 um per pixel the filaments are not resolved
        lamellipodium(img, self.ex[::k].copy(), self.ey[::k].copy(), net[ring], float(self.c[K.FLOW]), *cu.grain, *self.org, self.scale,
                      weave if self.scale >= 1.8 else 0.0)
        return img

    def px(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (p[..., 0] - self.org[0]) * self.scale, (p[..., 1] - self.org[1]) * self.scale

    def blank(self) -> np.ndarray:
        return np.zeros(self.shape, np.float32)

    def settle(self, img: np.ndarray, blur) -> np.ndarray:
        """Defocus of a cell that floats above the glass."""
        if self.soft > 0.0:
            img = blur(img, self.soft * self.scale)
        return img if self.fade >= 1.0 else img * np.float32(self.fade)


def views(cu: K.Culture, x0: float, y0: float, scale: float, shape: tuple[int, int], focus: float) -> list[CellView]:
    """The cells that reach into the viewport."""
    _comb(cu, scale)                        # refine textures once, before threads ask for them
    cu.grain_at(scale)
    return [v for v in _each(cu.rows(), lambda m: CellView(cu, m, x0, y0, scale, shape, focus)) if v.ok]


@njit(cache=True, fastmath=True, nogil=True)
def _line(img, x, y, amp, left, right, scale, buf):
    """Splat a curve given in px with physical half-widths (um) on its two sides."""
    m = x.shape[0]
    a, l, r, z = buf[0, :m], buf[1, :m], buf[2, :m], buf[3, :m]
    for i in range(m):
        wl, wr = left[i] * scale, right[i] * scale
        l[i], r[i] = math.sqrt(wl * wl + MIN_SIGMA_PX * MIN_SIGMA_PX), math.sqrt(wr * wr + MIN_SIGMA_PX * MIN_SIGMA_PX)
        a[i] = amp[i] * (wl + wr) / (l[i] + r[i])
        z[i] = 0.0
    ribbon(img, x, y, a, l, r, z, 0.0, 0.0)


@njit(cache=True, fastmath=True, nogil=True)
def _ring_mean(a, half, out):
    """Two passes of a running mean over a closed ring."""
    n = a.shape[0]
    half = min(half, (n - 1) // 2)
    src, dst = a.copy(), out
    for _ in range(2):
        t = 0.0
        for k in range(-half, half + 1):
            t += src[k % n]
        for i in range(n):
            dst[i] = t / (2 * half + 1)
            t += src[(i + half + 1) % n] - src[(i - half) % n]
        src[:] = dst


@njit(cache=True, fastmath=True, nogil=True)
def draw_edge(img, edge, ex, ey, ox, oy, scale, c, ball, strength):
    """Phalloidin along the outline: growing tips, cortex, taut flank bundles, contractile ring."""
    m = edge.shape[0]
    x, y, amp, left, right = np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    buf = np.empty((4, m))
    ax, ay = math.cos(c[K.SEPA]), math.sin(c[K.SEPA])
    ring = 260.0 * math.sin(math.pi * min(0.1 + 0.8 * c[K.FUR], 1.0)) if c[K.FUR] > 0.0 else 0.0
    for i in range(m):
        patchy = min(max(1.0 + 0.45 * edge[i, E_TONE], 0.2), 2.0)
        along = ((edge[i, E_X] - c[K.NX]) * ax + (edge[i, E_Y] - c[K.NY]) * ay) / 2.0
        amp[i] = (F_EDGE * edge[i, E_LEAD] + 7.0) * patchy + ball * (110.0 * patchy + ring * math.exp(-along * along))
        left[i], right[i] = 0.28 + 0.25 * ball, 0.12 + 0.10 * ball
    _line(img, ex, ey, amp, left, right, scale, buf)
    # Taut flanks are lined by bundles, heavier where the arc is long and held firmly
    top = 0.0
    for i in range(m):
        heavy = edge[i, E_CABLE] * min(max(0.75 + 0.55 * edge[i, E_TONE], 0.15), 1.8) * (1.0 - ball)
        x[i], y[i] = ex[i] - 0.35 * scale * edge[i, E_NX], ey[i] - 0.35 * scale * edge[i, E_NY]
        amp[i] = strength * heavy
        left[i] = right[i] = 0.13 + 0.22 * min(heavy, 1.5)
        top = max(top, amp[i])
    if top > 0.5:
        _line(img, x, y, amp, left, right, scale, buf)


@njit(cache=True, fastmath=True, nogil=True)
def draw_edge_relief(img, edge, ex, ey, scale, c, ball):
    """DIC of the outline: cables are ridges, a spread edge is a step so low that it comes and goes."""
    m = edge.shape[0]
    amp, left, right, buf = np.empty(m), np.full(m, 0.55), np.full(m, 0.16), np.empty((4, m))
    size = (38.0 * c[K.SIZE]) ** 2
    for i in range(m):
        near = math.exp(-((edge[i, E_X] - c[K.NX]) ** 2 + (edge[i, E_Y] - c[K.NY]) ** 2) / size)
        tone = edge[i, E_TONE]
        amp[i] = (0.012 * min(max(0.5 + 0.55 * tone, 0.1), 1.4) + 0.20 * edge[i, E_CABLE] * (0.25 + 0.75 * near) * (0.8 + 0.25 * tone)) * (1.0 - 0.7 * ball)
    _line(img, ex, ey, amp, left, right, scale, buf)


@njit(cache=True, fastmath=True, nogil=True)
def draw_blebs(img, bleb, edge, ox, oy, scale, c, gain):
    """Blebs are little spheres of clear cytoplasm that sit on the surface."""
    h, w = img.shape
    m = edge.shape[0]
    for k in range(bleb.shape[0]):
        b = bleb[k]
        if b[K.B_ON] == 0.0:
            continue
        size = b[K.B_SIZE] * _swell(b[K.B_AGE] / b[K.B_LIFE])
        if size < 0.05:
            continue
        ca, sa = math.cos(b[K.B_ANG]), math.sin(b[K.B_ANG])
        best, at = -2.0, 0
        for i in range(m):
            dx, dy = edge[i, E_X] - c[K.NX], edge[i, E_Y] - c[K.NY]
            g = (dx * ca + dy * sa) / (math.sqrt(dx * dx + dy * dy) + 1e-6)
            if g > best:
                best, at = g, i
        r = (0.35 * size + 0.8 * b[K.B_WID]) * scale
        x = (edge[at, E_X] - ox) * scale - 0.85 * r * edge[at, E_NX]
        y = (edge[at, E_Y] - oy) * scale - 0.85 * r * edge[at, E_NY]
        a = gain * size / 3.4
        for j in range(max(int(y - r), 0), min(int(y + r) + 2, h)):
            for i in range(max(int(x - r), 0), min(int(x + r) + 2, w)):
                q = 1.0 - ((i - x) ** 2 + (j - y) ** 2) / (r * r)
                if q > 0.0:
                    img[j, i] += a * math.sqrt(q)


@njit(cache=True, fastmath=True, nogil=True)
def draw_ruffles(img, ruf, edge, ex, ey, scale, c, gain, inner, outer, halo):
    """Ruffles are offsets of the current edge, travelling inwards; they wave, break up and overlap."""
    if not (ruf[:, K.R_ON] > 0.0).any():
        return
    n = edge.shape[0] - 1
    step = max(edge[n, E_ARC] / n, 1e-3)
    nx, ny, bx, by = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    _ring_mean(edge[:n, E_NX], int(5.0 / step) + 1, nx)
    _ring_mean(edge[:n, E_NY], int(5.0 / step) + 1, ny)
    _ring_mean(ex[:n], int(1.2 / step) + 1, bx)
    _ring_mean(ey[:n], int(1.2 / step) + 1, by)
    x, y, amp, left, right = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    buf = np.empty((4, n))
    ang, rad = np.empty(n), np.empty(n)
    for i in range(n):
        dx, dy = edge[i, E_X] - c[K.NX], edge[i, E_Y] - c[K.NY]
        ang[i], rad[i] = math.atan2(dy, dx), math.sqrt(dx * dx + dy * dy)
    for k in range(ruf.shape[0]):
        q = ruf[k]
        if q[K.R_ON] == 0.0 or q[K.R_W] < 0.006:
            continue
        t = q[K.R_ANG]
        # Start opposite to the ruffle, so that it is one unbroken stretch
        far, first = -1.0, 0
        for i in range(n):
            g = ang[i] - t
            g = abs(g - 6.283185307 * math.floor(g / 6.283185307 + 0.5))
            if g > far:
                far, first = g, i
        m = 0
        for j in range(n):
            i = (first + j) % n
            g = ang[i] - t
            d = (g - 6.283185307 * math.floor(g / 6.283185307 + 0.5)) * rad[i]
            u = d / q[K.R_WID]
            a = 0.0
            if abs(u) < 1.6:
                patch = min(max(0.72 + 0.45 * math.sin(0.62 * d + 11.0 * t) + 0.25 * edge[i, E_TONE], 0.0), 1.5)
                a = math.exp(-u ** 4) * q[K.R_W] * min(max(edge[i, E_LEAD] * 1.5, 0.0), 1.0) * patch
            elif m == 0:
                continue
            elif abs(u) > 2.0:
                break
            depth = q[K.R_D] * (1.0 + 0.22 * math.sin(0.45 * d + 7.0 * t) + 0.13 * math.sin(1.1 * d + 3.0 * t)) * scale
            x[m], y[m], amp[m] = bx[i] - depth * nx[i], by[i] - depth * ny[i], gain * a
            left[m], right[m] = inner, outer
            m += 1
        if m < 3:
            continue
        _line(img, x[:m], y[:m], amp[:m], left[:m], right[:m], scale, buf)
        if halo > 0.0:
            _line(img, x[:m], y[:m], halo * amp[:m], 2.7 * left[:m], 2.7 * right[:m], scale, buf)


def _nucleus(v: CellView, cu: K.Culture):
    s, c = cu.s, v.c
    body, rim, tex = v.blank(), v.blank(), v.blank()
    for at, k in v.nuclei:
        x, y = v.px(at)
        nucleus(body, rim, tex, float(x), float(y), c[K.NANG], c[K.NRX] * c[K.NSC], c[K.NRY] * c[K.NSC], s.form[v.m, k],
                cu.chromatin, cu.grain[1], v.scale, float(c[K.CID] % 97 + 1 + 0.5 * k))
    return body, rim, tex


def _in_nuclei(v: CellView, local: np.ndarray, k: int):
    """Pixel positions of points given in units of the semi-axes of nucleus ``k``."""
    c = v.c
    ca, sa = math.cos(c[K.NANG]), math.sin(c[K.NANG])
    u, w = local[:, 0] * c[K.NRX] * c[K.NSC], local[:, 1] * c[K.NRY] * c[K.NSC]
    at = v.nuclei[k][0]
    return v.px(np.stack([at[0] + u * ca - w * sa, at[1] + u * sa + w * ca], 1))


def _nucleoli(v: CellView, cu: K.Culture, img, amp: float, focus: float, power: float):
    c = v.c
    for _, k in v.nuclei:
        q = cu.s.nucl[v.m, k]
        q = q[q[:, 2] > 0.0]
        x, y = _in_nuclei(v, q, k)
        # Out of focus a nucleolus gets wider and fainter
        blur = np.minimum(np.abs(q[:, 3] - focus), 2.5)
        wide = 1.0 + 0.30 * blur
        size = q[:, 2] * c[K.NSC]
        r = np.sqrt((size * wide * v.scale) ** 2 + 0.6)
        a = c[K.NANG] + q[:, 5]
        level = amp * (size / 1.6) / wide ** 2
        bumps(img, x, y, r, r * q[:, 4], np.cos(a), np.sin(a), level, power + 0.5 * blur)
        # Nucleoli are lobed, not marbles
        off = 0.62 * r
        turn = a + 1.9 + 2.0 * q[:, 3]
        bumps(img, x + off * np.cos(turn), y + off * np.sin(turn), 0.62 * r, 0.55 * r, np.cos(turn), np.sin(turn), 0.6 * level, power + 0.5 * blur)


def _chromosomes(v: CellView, cu: K.Culture) -> np.ndarray:
    """Condensed chromosomes: short rods that pile up to a rosette, a plate or two bars."""
    c, h = v.c, cu.s.chrom[v.m]
    img = v.blank()
    ax = np.array([math.cos(c[K.SEPA]), math.sin(c[K.SEPA])])
    size = 0.45 + 0.55 * c[K.COND]
    for at, k in v.nuclei:
        q, ang = h[:, :2], h[:, K.H_ANG]
        if k == 1:                          # sister chromatids mirror each other
            q = q - 2.0 * np.outer(q[:, 0] * ax[0] + q[:, 1] * ax[1], ax)
            ang = 2.0 * c[K.SEPA] - ang
        x, y = v.px(at + q)
        ra = np.sqrt((0.62 * h[:, K.H_LEN] * v.scale) ** 2 + 0.7)
        rb = np.sqrt((0.62 * size * v.scale) ** 2 + 0.7)
        amp = 0.62 * (0.62 * size * v.scale / rb) * (0.62 * h[:, K.H_LEN] * v.scale / ra) * np.ones(len(x))
        bumps(img, x, y, ra, np.full(len(x), rb), np.cos(ang), np.sin(ang), amp, np.full(len(x), 0.8))
    return 1.0 - np.exp(-1.15 * img)


# ── Channels ─────────────────────────────────────────────────────────────────

def _each(items: list, work) -> list:
    """``[work(q) for q in items]`` on the shared worker threads; the kernels release the GIL."""
    out = [None] * len(items)

    def part(start: int, end: int) -> None:
        for i in range(start, end):
            out[i] = work(items[i])

    # Two threads: more of them mostly wait for the interpreter between the short kernels
    parallel_ranges(len(items), part, min_per_worker=max(len(items) // 2, 1))
    return out


def _optical_patch(cu: K.Culture, v: CellView, focus: float, blur):
    c, s, scale, m = v.c, cu.s, v.scale, v.m
    ball, cond = v.ball, float(c[K.COND])
    body, rim, chrom = _nucleus(v, cu)
    if cond > 0.0:
        for a in (body, rim, chrom):
            a *= np.float32(1.0 - cond)
    clear = np.maximum(1.0 - 1.25 * body, 0.0)
    path, height = v.blank(), v.blank()
    optical_field(path, height, v.mask, v.maps, v.gx0, v.gy0, clear, *v.org, c[K.NX], c[K.NY], scale, cu.grain_at(scale)[0], cu.grain[1],
                  _comb(cu, scale), c[K.PULL] % math.pi, v.combed, v.radius, ball)
    inside = v.mask * np.float32(1.0 / 255.0)

    # Vesicles, droplets and mitochondria, each at its own depth
    o = s.org[m]
    first = int(0.66 * K.N_ORG) + 1
    dots = v.blank()
    d = o[:first]
    x, y = v.px(np.stack([d[:, K.O_X] + 0.22 * d[:, K.O_JX], d[:, K.O_Y] + 0.22 * d[:, K.O_JY]], 1))
    off = np.minimum(np.abs(0.8 * d[:, K.O_Z] - focus), 3.0)
    big = 1.0 + 0.32 * off
    r = np.sqrt((1.45 * d[:, K.O_R] * big * scale) ** 2 + 0.7)
    amp = d[:, K.O_AMP] * d[:, K.O_W] * (d[:, K.O_R] * 1.45 * scale / r) / big
    bumps(dots, x, y, r, r, np.ones(len(x)), np.zeros(len(x)), amp, np.full(len(x), 1.4))
    threads(dots, o, first, *v.org, scale, 0.42, focus, np.empty((2, 7)))
    # Crowded vesicles hide each other instead of adding up without end
    dots = 1.3 * np.tanh(dots / 1.3)
    dots *= inside * clear * np.minimum(0.30 + 2.2 * height + ball, 1.0)
    path += OPD_ORGANELLE * dots * np.float32(1.0 + 0.25 * ball)

    path += OPD_NET * v.network(cu, 0.35) * inside

    lines = v.blank()
    draw_edge_relief(lines, v.edge, v.ex, v.ey, scale, c, ball)
    draw_ruffles(lines, s.ruf[m], v.edge, v.ex, v.ey, scale, c, 0.13, 0.9, 0.40, 0.0)
    draw_fibres(lines, s.fib[m], s.fnode[m], *v.org, scale, c, 0.060, True)
    if c[K.BLEB] > 0.0 or s.bleb[m, :, K.B_ON].any():
        draw_blebs(path, s.bleb[m], v.edge, *v.org, scale, c, 0.9)
    path += lines
    path += OPD_NUCLEUS * body + OPD_ENVELOPE * rim + 0.022 * chrom * body
    marbles = v.blank()
    if cond < 1.0:
        _nucleoli(v, cu, marbles, 1.0 - cond, focus, 0.75)
        path += OPD_NUCLEOLUS * marbles
    if cond > 0.01:                         # condensed chromatin is a smooth, dense patch
        pack = _chromosomes(v, cu) * np.float32(cond)
        path += 0.42 * pack
        marbles += 0.4 * pack

    hairs = v.blank()
    draw_strands(hairs, s.strand[m], *v.org, scale, 0.16, 0.0)
    path += hairs * (1.0 - 0.8 * inside)

    absorb = 0.05 * height * inside + 0.07 * dots + 0.10 * marbles + 0.05 * rim
    scatter = 0.45 * dots + 0.45 * marbles + 0.18 * rim + 0.8 * lines + 0.9 * hairs
    return tuple(v.settle(a, blur) for a in (path, absorb, scatter))


def optical_path(cu: K.Culture, cells: list[CellView], shape, focus: float, blur):
    """Optical path, absorption and scatter of the cells for the transmitted channels."""
    maps = tuple(np.zeros(shape, np.float32) for _ in range(3))
    for v, patch in zip(cells, _each(cells, lambda v: _optical_patch(cu, v, focus, blur))):
        for whole, part in zip(maps, patch):
            whole[v.box] += part
    return maps


def _dapi_patch(cu: K.Culture, v: CellView, focus: float, blur) -> np.ndarray:
    c, s = v.c, cu.s
    cond = float(c[K.COND])
    # The same DNA in a smaller nucleus is brighter
    dose = 150.0 * cu.stain[v.m, 0] * min(c[K.NSC] ** -1.6, 2.2)
    sig = v.blank()
    if cond < 1.0:
        body, rim, tex = _nucleus(v, cu)
        holes, spots = v.blank(), v.blank()
        _nucleoli(v, cu, holes, 0.80, focus, 0.9)
        for _, k in v.nuclei:
            q = s.spots[v.m, k]
            x, y = _in_nuclei(v, q, k)
            r = np.sqrt((q[:, 2] * v.scale) ** 2 + 0.7)
            bumps(spots, x, y, r, r * q[:, 4], np.cos(q[:, 5]), np.sin(q[:, 5]),
                  q[:, 3] * (q[:, 2] * v.scale / r) ** 2, np.full(len(x), 1.3))
        # Condensation shows first as a coarser grain
        grain = 0.17 * (1.0 + 1.6 * cond)
        sig = body * (0.92 + grain * tex + 0.75 * spots) * (1.0 - np.minimum(holes, 0.60)) + 0.05 * rim * body
        sig = dose * np.maximum(sig, 0.0) * np.float32(1.0 - cond)
    if cond > 0.0:
        sig = sig + _chromosomes(v, cu) * np.float32(cond * 330.0 * cu.stain[v.m, 0])
    # Cytoplasm is just visible: unbound dye, mitochondrial DNA, autofluorescence
    sig = sig + (1.4 + 5.0 * v.height() + 4.0 * v.ball) * v.mask * np.float32(1.0 / 255.0)
    return v.settle(sig, blur)


def dapi(cu: K.Culture, cells: list[CellView], shape, focus: float, blur) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    for v, patch in zip(cells, _each(cells, lambda v: _dapi_patch(cu, v, focus, blur))):
        out[v.box] += patch
    if not cells:
        return out
    scale = cells[0].scale
    out = blur(out, 0.22 * scale)
    return 0.92 * out + 0.12 * blur(out, 4.5 * scale)


def _actin_patch(cu: K.Culture, v: CellView, blur, aggregates: float) -> np.ndarray:
    scale, c, s, m = v.scale, v.c, cu.s, v.m
    ball = v.ball
    img = v.blank()
    actin_field(img, v.mask, v.maps, v.gx0, v.gy0, *v.org, scale, c[K.PULL] % math.pi, v.combed, v.radius, ball,
                *cu.grain, _comb(cu, scale))
    if ball < 1.0:
        body, _, _ = _nucleus(v, cu)
        img *= 1.0 - np.float32(0.20 * (1.0 - ball)) * body

    # The branched network behind the leading edge, and the growing ends right at the membrane
    img += F_NET * v.network(cu, 0.80)
    draw_edge(img, v.edge, v.ex, v.ey, *v.org, scale, c, ball, F_CORTEX)
    draw_ruffles(img, s.ruf[m], v.edge, v.ex, v.ey, scale, c, 120.0, 0.55, 0.30, 0.22)
    draw_fibres(img, s.fib[m], s.fnode[m], *v.org, scale, c, F_FIBRE, False)

    fa = s.fa[m]
    fa = fa[(fa[:, K.A_ON] > 0) & (fa[:, K.A_S] > 0.004)]
    if len(fa):
        sz = np.minimum(fa[:, K.A_S], 1.3)
        x, y = v.px(fa[:, [K.A_X, K.A_Y]])
        # Actin gathers at an adhesion as far as a bundle pulls on it; nascent ones are mere streaks
        ra = np.sqrt(((0.5 + 2.1 * sz) * scale) ** 2 + 0.7)
        rb = np.sqrt(((0.26 + 0.30 * sz) * scale) ** 2 + 0.7)
        gain = (0.5 + 2.1 * sz) * (0.26 + 0.30 * sz) * scale * scale / (ra * rb)
        load = 0.16 + 0.84 * np.minimum(fa[:, K.A_LOAD], 1.0)
        # What is left on the glass after the cell has gone is only a faint footprint
        under = sample_many(s.near[m], fa[:, K.A_X] / K.GRID - s.ox[m], fa[:, K.A_Y] / K.GRID - s.oy[m])
        under = 0.15 + 0.85 * np.clip((under - 0.15) / 0.4, 0.0, 1.0)
        bumps(img, x, y, ra, rb, np.cos(fa[:, K.A_ANG]), np.sin(fa[:, K.A_ANG]),
              F_ANCHOR * np.minimum(1.3 * sz ** 0.8, 1.2) * gain * load * under, np.full(len(x), 1.3))
    draw_strands(img, s.strand[m], *v.org, scale, F_STRAND, 3.0 * F_STRAND)
    t = s.trace[m]
    t = t[(t[:, K.T_ON] > 0) & (t[:, K.T_W] > 0.004)]
    if len(t):
        x, y = v.px(t[:, [K.T_X, K.T_Y]])
        ra, rb = np.sqrt((t[:, K.T_LEN] * scale) ** 2 + 0.7), np.sqrt((0.28 * scale) ** 2 + 0.7)
        bumps(img, x, y, ra, np.full(len(t), rb), np.cos(t[:, K.T_ANG]), np.sin(t[:, K.T_ANG]),
              55.0 * t[:, K.T_W] * t[:, K.T_LEN] * scale / ra * 0.28 * scale / rb, np.full(len(t), 1.3))
    if aggregates > 0.0:
        # Cytochalasin and latrunculin leave short actin foci
        q = s.org[m, :46]
        x, y = v.px(q[:, [K.O_X, K.O_Y]])
        r = np.sqrt(((0.55 + 1.1 * q[:, K.O_R]) * scale) ** 2 + 0.7)
        bumps(img, x, y, r, r, np.ones(len(x)), np.zeros(len(x)),
              170.0 * aggregates * q[:, K.O_AMP] * q[:, K.O_W] * ((0.55 + 1.1 * q[:, K.O_R]) * scale / r) ** 2, np.full(len(x), 1.5))
    if c[K.PHASE] >= K.DYING:               # actin of a dead cell is degraded
        img *= np.float32(1.0 - 0.6 * (K._step01((c[K.PTIME] - 8.0) / 16.0) if c[K.PHASE] == K.DYING else 1.0))
    return v.settle(cu.stain[m, 1] * img, blur).astype(np.float32)


def phalloidin(cu: K.Culture, cells: list[CellView], shape, blur, aggregates: float) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    for v, patch in zip(cells, _each(cells, lambda v: _actin_patch(cu, v, blur, aggregates))):
        out[v.box] += patch
    if not cells:
        return out
    scale = cells[0].scale
    # Widefield: everything above and below the focal plane adds a soft haze
    out = blur(out, 0.14 * scale)
    return 0.88 * out + 0.12 * blur(out, 1.8 * scale) + 0.16 * blur(out, 7.0 * scale)
