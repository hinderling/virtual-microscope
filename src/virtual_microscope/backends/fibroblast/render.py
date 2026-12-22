"""Draws the state of a :class:`~.culture.Culture` in every channel.

Each cell is rendered into its own patch and added to the frame, so overlapping lamellae
add up as they do in a real specimen.  All curves (fibres, edges, filopodia) are splatted
with sub-pixel accuracy and conserve their integrated intensity: slow growth or motion
never snaps to the pixel grid, and a fibre looks equally bright at every magnification.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges

from . import culture as K

MIN_SIGMA_PX = 0.55      # sampling limit: finer structures get fainter, not thinner
MAP = 1.25               # grid spacing of the smooth thickness map (um)
TILE_UM, TILE_PX = 128.0, 512

# Optical path of the parts of a cell (arbitrary units of the DIC renderer)
OPD_SHEET = 0.045        # thin rim of the lamella ...
OPD_FLANK = 0.175        # ... and what the cell body adds to its own edges
OPD_BODY = 0.66          # perinuclear cytoplasm
OPD_NUCLEUS = 0.20
OPD_ENVELOPE = 0.050
OPD_NUCLEOLUS = 0.56
OPD_ORGANELLE = 0.50
OPD_GRAIN = 0.075
OPD_NET = 0.050          # branched network of the lamellipodium

# Phalloidin brightness (grey levels before the camera curve)
F_VEIL, F_FIBRE, F_FA, F_NET, F_EDGE, F_CORTEX, F_STRAND = 42.0, 300.0, 150.0, 215.0, 75.0, 120.0, 60.0

NET_ANGLE = 0.61         # branches lie at about +-35 degrees to the direction of growth
N_DIR = 8                # filament directions for which the pattern is laid out
SPIKE = 3.2              # length of a filopodial bundle inside the lamellipodium (um)


# ── Kernels ──────────────────────────────────────────────────────────────────

@njit(cache=True, fastmath=True, nogil=True)
def ribbon(img, x, y, amp, left, right, arc, bead, phase):
    """Add a soft line through ``(x, y)`` (px) with Gaussian flanks of width ``left``/``right``.

    Neighbouring segments share the plane that bisects their joint, so every pixel is
    painted once and bends show neither gaps nor bright knots.  ``bead`` modulates the
    intensity along ``arc`` (um) like the alpha-actinin / myosin periodicity.
    """
    h, w = img.shape
    m = x.shape[0]
    if m < 2:
        return
    tx = np.empty(m)
    ty = np.empty(m)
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
def _weave(tile, d, x, y, phase):
    """Straight filaments of direction bin ``d`` at a place on the glass (um)."""
    a = d * math.pi / N_DIR
    c, s = math.cos(a), math.sin(a)
    k = tile.shape[0] / TILE_UM
    n = _tile(tile, ((x * c + y * s) / 3.2 + 17.3 * d + 29.0 * phase) * k, ((y * c - x * s) / 0.50 + 41.7 * d + 13.0 * phase) * k)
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
                    for side in (-1.0, 1.0):
                        d = (grow + side * NET_ANGLE) / math.pi * N_DIR
                        d0 = math.floor(d)
                        fd = d - d0
                        for r in range(2):
                            X, Y = gx + mx * slide[r], gy + my * slide[r]
                            tone += share[r] * ((1 - fd) * _weave(tile, int(d0) % N_DIR, X, Y, phase[r])
                                                + fd * _weave(tile, int(d0 + 1) % N_DIR, X, Y, phase[r]))
                    v *= 1.0 + weave * (tone - 0.8)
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


@njit(cache=True, fastmath=True, inline="always")
def _tile(tile, u, v):
    n = tile.shape[0]
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    i0, j0 = int(fu) % n, int(fv) % n
    i1, j1 = (i0 + 1) % n, (j0 + 1) % n
    return ((tile[j0, i0] * (1 - a) + tile[j0, i1] * a) * (1 - b)
            + (tile[j1, i0] * (1 - a) + tile[j1, i1] * a) * b)


@njit(cache=True, fastmath=True, nogil=True)
def texture(tile, h, w, x0, y0, scale):
    """Periodic tile sampled on a patch whose corner lies at ``(x0, y0)`` um."""
    out = np.empty((h, w), np.float32)
    k = tile.shape[0] / TILE_UM
    u0, v0, du = x0 * k, y0 * k, k / scale
    for j in range(h):
        for i in range(w):
            out[j, i] = _tile(tile, u0 + i * du, v0 + j * du)
    return out


@njit(cache=True, fastmath=True, nogil=True)
def thickness(wide, x0, y0, nx, ny, axis, elong, size, out):
    """Height above the glass (nearly flat lamella rising towards the nucleus) and nearness of the body."""
    c, s = math.cos(axis), math.sin(axis)
    la = (17.0 + 16.0 * elong) * size
    lb = (15.0 - 3.0 * elong) * size
    for j in range(out.shape[0]):
        for i in range(out.shape[1]):
            dx, dy = x0 + i * MAP - nx, y0 + j * MAP - ny
            u = (dx * c + dy * s) / la
            v = (-dx * s + dy * c) / lb
            r2 = u * u + v * v
            q = min(max((wide[j, i] - 0.46) / 0.50, 0.0), 1.0)
            q = q * q * (3.0 - 2.0 * q)
            body = math.exp(-r2 / 5.0)
            out[j, i, 0] = q * (0.04 + 0.22 * body + 0.74 * math.exp(-r2 ** 0.8 * 1.25))
            out[j, i, 1] = body


@njit(cache=True, fastmath=True, nogil=True)
def nucleus(body, rim, tex, x, y, ang, rx, ry, form, tile, scale, seed):
    """Irregular nuclear body, envelope and chromatin on a patch (positions in px)."""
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
            body[j, i] = e * (0.55 + 0.45 * math.sqrt(max(1.0 - q * q, 0.0)))
            z = (q - 0.985) / max(0.045, 0.6 * soft)
            rim[j, i] = math.exp(-z * z) * (0.75 + 2.5 * (form[2] * c3 + form[5] * s4 + form[7] * s5) + 0.3 * form[8] * cu)
            tex[j, i] = e * _tile(tile, a * du + seed * 97.0, b * du + seed * 41.0)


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
def draw_fibres(img, fib, fnode, ox, oy, scale, nx, ny, nang, rx, ry, gain, relief):
    """Draw all stress fibres of a cell, as phalloidin signal or (``relief``) as thin ridges."""
    sub = 1 if scale < 1.5 else (2 if scale < 3.0 else 3)
    m = (K.N_NODE - 1) * sub + 1
    x, y, u, amp, sig, arc = np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    qx, qy, side_amp, side_sig = np.empty(m), np.empty(m), np.empty(m), np.full(m, 0.17)
    buf = np.empty((2, m))
    bead = 0.0 if relief else 0.27 * min(max((scale - 2.2) / 3.0, 0.0), 1.0)
    ca, sa = math.cos(nang), math.sin(nang)
    last = K.N_NODE - 1
    for k in range(fib.shape[0]):
        f = fib[k]
        kind, w = f[K.F_KIND], f[K.F_W]
        if kind == 0.0 or w < 0.004 or (relief and kind == K.DORSAL):
            continue
        node = fnode[k]
        # A freed fibre shortens from its loose end; the rest stays where it was
        e0, e1 = f[K.F_E0], f[K.F_E1]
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
        ph = 6.283 * f[K.F_PH]
        s0 = f[K.F_SIG]
        level = gain * w * (1.0 if relief else math.sqrt(0.35 / s0))
        hold0, hold1 = 0.22 * (1.0 - min(8.0 * e0, 1.0)), 0.22 * (1.0 - min(8.0 * e1, 1.0))
        for i in range(m):
            v = u[i]
            run = 1.0 + 0.24 * math.sin(5.0 * v + ph) + 0.15 * math.sin(13.0 * v + 2.3 * ph)
            s = s0 * (0.75 + 0.45 * min(w, 1.0)) * (1.0 + 0.18 * math.sin(7.0 * v + 1.7 * ph))
            if kind == K.ARC:
                run *= max(math.sin(math.pi * v), 0.0) ** 0.7
            elif kind == K.DORSAL:
                run *= 1.0 - 0.65 * v
            else:
                # Fibres taper into their adhesions; loose ends fray
                run *= min(hold0 + v / 0.22, 1.0) * min(hold1 + (1.0 - v) / 0.22, 1.0)
                s *= 0.7 + 0.3 * min(min(v, 1.0 - v) / 0.2, 1.0)
            if kind == K.CAP and not relief:
                # Rises above the focal plane where it crosses the nucleus
                dx, dy = x[i] / scale + ox - nx, y[i] / scale + oy - ny
                q = ((dx * ca + dy * sa) / rx) ** 2 + ((-dx * sa + dy * ca) / ry) ** 2
                wide = 1.0 + 0.9 * math.exp(-0.9 * q)
                s *= wide
                run /= wide ** 0.6
            amp[i] = level * run
            sig[i] = s + (0.08 if relief else 0.0)
        _stroke(img, x, y, amp, sig, arc, scale, bead, ph, buf)
        if relief or f[K.F_M] < 0.40 or kind == K.ARC or kind == K.DORSAL:
            continue
        # Heavy cables are bundles: finer strands splay off between the ends
        dx, dy = x[m - 1] - x[0], y[m - 1] - y[0]
        q = math.sqrt(dx * dx + dy * dy) + 1e-6
        for side in (-1.0, 1.0):
            for i in range(m):
                d = side * (0.7 + 0.9 * f[K.F_PH]) * scale * max(math.sin(math.pi * u[i]), 0.0) ** 0.8 * (1.0 + 0.3 * math.sin(7.0 * u[i] + side + ph))
                qx[i], qy[i] = x[i] - dy / q * d, y[i] + dx / q * d
                side_amp[i] = amp[i] * (0.34 + 0.18 * side * math.sin(ph))
            _stroke(img, qx, qy, side_amp, side_sig, arc, scale, bead, ph + side, buf)


@njit(cache=True, fastmath=True, nogil=True)
def draw_strands(img, strand, ox, oy, scale, gain, taper, spike):
    """Draw filopodia and the tethers left on old adhesions, fading towards their tips."""
    m = 9
    x, y, amp, sig, arc = np.empty(m), np.empty(m), np.empty(m), np.full(m, 0.13), np.zeros(m)
    buf = np.empty((2, m))
    for k in range(strand.shape[0]):
        s = strand[k]
        if s[K.S_KIND] == 0.0 or s[K.S_W] < 0.004:
            continue
        dx, dy = s[K.S_X] - s[K.S_RX], s[K.S_Y] - s[K.S_RY]
        for i in range(m):
            t = i / (m - 1.0)
            bow = s[K.S_BOW] * 4.0 * t * (1.0 - t)
            x[i] = (s[K.S_RX] + dx * t - dy * bow - ox) * scale
            y[i] = (s[K.S_RY] + dy * t + dx * bow - oy) * scale
            amp[i] = gain * s[K.S_W] * (1.0 - taper * t)
        _stroke(img, x, y, amp, sig, arc, scale, 0.0, 0.0, buf)
        if spike > 0.0 and s[K.S_KIND] == K.FILO:
            # The bundle is rooted in the branched network
            for i in range(m):
                t = i / (m - 1.0)
                x[i] = (s[K.S_RX] - s[K.S_DX] * SPIKE * t - ox) * scale
                y[i] = (s[K.S_RY] - s[K.S_DY] * SPIKE * t - oy) * scale
                amp[i] = spike * s[K.S_W] * (1.0 - t) ** 0.7
            _stroke(img, x, y, amp, sig, arc, scale, 0.0, 0.0, buf)


# ── Smooth curves ────────────────────────────────────────────────────────────

_BASIS: dict[int, np.ndarray] = {}


def _basis(k: int) -> np.ndarray:
    if k not in _BASIS:
        t = np.arange(k) / k
        _BASIS[k] = np.stack([
            -0.5 * t + t ** 2 - 0.5 * t ** 3, 1.0 - 2.5 * t ** 2 + 1.5 * t ** 3,
            0.5 * t + 2.0 * t ** 2 - 1.5 * t ** 3, -0.5 * t ** 2 + 0.5 * t ** 3], axis=1)
    return _BASIS[k]


def closed_spline(p: np.ndarray, k: int) -> np.ndarray:
    """Catmull-Rom interpolation of the ring ``p`` (n, d) with ``k`` samples per interval."""
    q = np.stack([np.roll(p, 1, 0), p, np.roll(p, -1, 0), np.roll(p, -2, 0)])
    return np.einsum("tb,bnd->ntd", _basis(k), q).reshape(-1, p.shape[1])


def _arc(x: np.ndarray, y: np.ndarray, scale: float) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))]) / scale


# ── One cell at one magnification ────────────────────────────────────────────

class CellView:
    """Geometry of one cell in viewport pixels, shared by all channels."""

    def __init__(self, cu: K.Culture, m: int, x0: float, y0: float, scale: float, shape: tuple[int, int]):
        s = cu.s
        self.m, self.scale, self.x0, self.y0 = m, scale, x0, y0
        self.c = s.c[m]
        n = s.n[m]
        self.ok = False
        raw = s.p[m, :n]
        lo, hi = raw.min(0), raw.max(0)
        pad = 12.0
        a = np.floor((lo - pad - (x0, y0)) * scale).astype(int)
        b = np.ceil((hi + pad - (x0, y0)) * scale).astype(int)
        a = np.maximum(a, 0)
        b = np.minimum(b, (shape[1], shape[0]))
        if b[0] - a[0] < 4 or b[1] - a[1] < 4:
            return
        self.ok = True
        self.box = (slice(a[1], b[1]), slice(a[0], b[0]))
        self.shape = (int(b[1] - a[1]), int(b[0] - a[0]))
        self.org = np.array([x0 + a[0] / scale, y0 + a[1] / scale])     # world position of pixel (0, 0)
        k = int(np.clip(round(K.DS * scale / 2.5), 1, 5))
        line = np.concatenate([raw, s.act[m, :n, None], s.cort[m, :n, None]], axis=1)
        fine = closed_spline(line, k)
        self.edge = np.concatenate([fine, fine[:1]])
        self.ex, self.ey = self.px(self.edge[:, :2])
        self.lead = np.clip(self.edge[:, 2], 0.0, 1.3)
        self.cable = np.clip(self.edge[:, 3], 0.0, 1.0)
        dx, dy = np.gradient(self.ex), np.gradient(self.ey)
        q = np.hypot(dx, dy) + 1e-9
        self.nx, self.ny = dy / q, -dx / q                  # outward, contour is counter-clockwise
        # Smooth maps are made from this very outline so that they never trail behind it
        gx0, gy0 = lo - 9.0 * MAP
        w, h = (np.ceil((hi - lo) / MAP) + 19).astype(int)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round((raw - (gx0, gy0)) / MAP * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        near = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.7)
        wide = cv2.GaussianBlur(near, (0, 0), 2.9)
        t = np.empty((*near.shape, 2), np.float32)
        size = max(self.c[K.SIZE], 0.75) ** 0.6
        thickness(wide, gx0, gy0, self.c[K.NX], self.c[K.NY], self.c[K.AXIS], self.c[K.ELONG], size, t)
        aff = np.array([[1 / (scale * MAP), 0, (self.org[0] - gx0) / MAP],
                        [0, 1 / (scale * MAP), (self.org[1] - gy0) / MAP]])
        flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
        t = cv2.warpAffine(t, aff, self.shape[::-1], flags=flags)
        # A poorly spread cell is as voluminous as a flat one, hence thick
        self.height, self.body = t[..., 0] * np.float32(max(1.0, 0.8 / self.c[K.SIZE])), t[..., 1]
        m8 = np.zeros(self.shape, np.uint8)
        poly = np.round(np.stack([self.ex, self.ey], 1) * 16).astype(np.int32)
        cv2.fillPoly(m8, [poly], 255, cv2.LINE_AA, 4)
        self.mask = m8.astype(np.float32) * np.float32(1.0 / 255.0)

    def network(self, cu: K.Culture, weave: float) -> np.ndarray:
        """Branched actin of the lamellipodium by density, with ``weave`` as filament contrast."""
        s, m, n = cu.s, self.m, cu.s.n[self.m]
        img = self.blank()
        net = s.net[m, :n, :K.N_NET]
        if net.max() < 0.015:
            return img
        ring = np.append(np.arange(n), 0)
        x, y = self.px(s.p[m, ring])
        # Below ~0.5 um per pixel the filaments are not resolved
        lamellipodium(img, x, y, net[ring], float(self.c[K.FLOW]), *cu.grain_at(1.0), *self.org, self.scale,
                      weave if self.scale >= 1.8 else 0.0)
        return img

    def px(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (p[..., 0] - self.org[0]) * self.scale, (p[..., 1] - self.org[1]) * self.scale

    def blank(self) -> np.ndarray:
        return np.zeros(self.shape, np.float32)

    def fibres(self, img, cu: K.Culture, gain: float, relief: bool) -> None:
        c = self.c
        draw_fibres(img, cu.s.fib[self.m], cu.s.fnode[self.m], *self.org, self.scale,
                    c[K.NX], c[K.NY], c[K.NANG], c[K.NRX], c[K.NRY], gain, relief)

    def line(self, img, x, y, amp, left_um, right_um=None, bead=0.0, phase=0.0):
        """Splat a curve given in px whose physical half-widths are in um."""
        right_um = left_um if right_um is None else right_um
        m = len(x)
        out = []
        blur = MIN_SIGMA_PX
        for um in (left_um, right_um):
            s = np.broadcast_to(np.asarray(um, dtype=np.float64) * self.scale, (m,))
            out.append(np.sqrt(s * s + blur * blur))
        thin = 0.5 * (np.broadcast_to(left_um, (m,)) + np.broadcast_to(right_um, (m,))) * self.scale
        gain = thin / (0.5 * (out[0] + out[1]))
        a = np.ascontiguousarray(np.broadcast_to(amp, (m,)) * gain, dtype=np.float64)
        x, y = np.ascontiguousarray(x, np.float64), np.ascontiguousarray(y, np.float64)
        stride = int(max(out[0].max(), out[1].max()) / 5.0)
        if stride > 1:                      # broad glows need far fewer points
            idx = np.append(np.arange(0, m - 1, stride), m - 1)
            x, y, a, out = x[idx], y[idx], a[idx], [q[idx] for q in out]
        ribbon(img, x, y, a, np.ascontiguousarray(out[0]), np.ascontiguousarray(out[1]),
               _arc(x, y, self.scale), float(bead), float(phase))


def views(cu: K.Culture, x0: float, y0: float, scale: float, shape: tuple[int, int]) -> list[CellView]:
    """The cells that reach into the viewport."""
    cu.grain_at(scale)                      # refine the texture once, before threads ask for it
    return [v for v in _each(list(range(cu.n_cells)), lambda m: CellView(cu, m, x0, y0, scale, shape)) if v.ok]


def _smooth_ring(a: np.ndarray, um: float, v: CellView) -> np.ndarray:
    """Gaussian smoothing over ``um`` along the closed edge."""
    ring = a[:-1]
    f = np.fft.rfftfreq(len(ring), _arc(v.ex, v.ey, v.scale)[-1] / len(ring))
    out = np.fft.irfft(np.fft.rfft(ring) * np.exp(-2.0 * (np.pi * um * f) ** 2), len(ring))
    return np.append(out, out[0])


def _ruffle_lines(v: CellView, cu: K.Culture):
    """Ruffles are offsets of the current edge, travelling inwards."""
    nx, ny = _smooth_ring(v.nx, 5.0, v), _smooth_ring(v.ny, 5.0, v)
    bx, by = _smooth_ring(v.ex, 1.2, v), _smooth_ring(v.ey, 1.2, v)
    th = np.arctan2(v.edge[:, 1] - v.c[K.NY], v.edge[:, 0] - v.c[K.NX])
    r = np.hypot(v.edge[:, 1] - v.c[K.NY], v.edge[:, 0] - v.c[K.NX])
    for q in cu.s.ruf[v.m]:
        if q[K.R_ON] == 0.0 or q[K.R_W] < 0.006:
            continue
        d = np.angle(np.exp(1j * (th - q[K.R_ANG]))) * r
        amp = np.exp(-(d / q[K.R_WID]) ** 2) * q[K.R_W] * np.clip(v.lead * 1.5, 0.0, 1.0)
        on = np.flatnonzero(amp > 0.01)
        if len(on) < 3:
            continue
        # Cut the closed edge where the ruffle is absent
        gap = np.flatnonzero(np.diff(on) > 1)
        idx = np.concatenate([on[gap[0] + 1:], on[:gap[0] + 1]]) if len(gap) else on
        wave = q[K.R_D] * (1.0 + 0.25 * np.sin(0.45 * d[idx] + 7.0 * q[K.R_ANG]))
        depth = wave * v.scale
        yield bx[idx] - depth * nx[idx], by[idx] - depth * ny[idx], amp[idx]


def _nucleus(v: CellView, cu: K.Culture):
    s, c = cu.s, v.c
    body, rim, tex = v.blank(), v.blank(), v.blank()
    x, y = v.px(c[[K.NX, K.NY]])
    nucleus(body, rim, tex, float(x), float(y), c[K.NANG], c[K.NRX], c[K.NRY], s.form[v.m],
            cu.chromatin, v.scale, float(v.m + 1))
    return body, rim, tex


def _nucleoli(v: CellView, cu: K.Culture, img, amp: float, focus: float, power: float):
    q, c = cu.s.nucl[v.m], v.c
    q = q[q[:, 2] > 0.0]
    ca, sa = math.cos(c[K.NANG]), math.sin(c[K.NANG])
    u, w = q[:, 0] * c[K.NRX], q[:, 1] * c[K.NRY]
    x, y = v.px(np.stack([c[K.NX] + u * ca - w * sa, c[K.NY] + u * sa + w * ca], 1))
    # Out of focus a nucleolus gets wider and fainter
    blur = np.minimum(np.abs(q[:, 3] - focus), 2.5)
    wide = 1.0 + 0.30 * blur
    r = np.sqrt((q[:, 2] * wide * v.scale) ** 2 + 0.6)
    a = c[K.NANG] + q[:, 5]
    bumps(img, x, y, r, r * q[:, 4], np.cos(a), np.sin(a), amp * (q[:, 2] / 1.6) / wide ** 2, power + 0.5 * blur)


# ── Channels ─────────────────────────────────────────────────────────────────

def _each(items: list, work) -> list:
    """``[work(q) for q in items]`` on the shared worker threads; the kernels release the GIL."""
    out = [None] * len(items)

    def part(start: int, end: int) -> None:
        for i in range(start, end):
            out[i] = work(items[i])

    parallel_ranges(len(items), part, min_per_worker=2)
    return out


def _optical_patch(cu: K.Culture, v: CellView, focus: float):
    c, scale = v.c, v.scale
    body, rim, chrom = _nucleus(v, cu)
    clear = np.maximum(1.0 - 1.25 * body, 0.0)

    # Vesicles, droplets and mitochondria, each at its own depth
    o = cu.s.org[v.m]
    dots = v.blank()
    x, y = v.px(np.stack([o[:, K.O_X] + 0.22 * o[:, K.O_JX], o[:, K.O_Y] + 0.22 * o[:, K.O_JY]], 1))
    blur = np.minimum(np.abs(0.8 * o[:, K.O_Z] - focus), 3.0)
    wide = 1.0 + 0.32 * blur
    r = np.sqrt((1.45 * o[:, K.O_R] * wide * scale) ** 2 + 0.7)
    ra = np.maximum(r, 1.2 * o[:, K.O_R] * o[:, K.O_ASPECT] * scale)
    amp = o[:, K.O_AMP] * (o[:, K.O_R] * 1.45 * scale / r) / wide
    bumps(dots, x, y, ra, r, np.cos(o[:, K.O_ANG]), np.sin(o[:, K.O_ANG]), amp, np.full(len(x), 1.4))
    dots *= v.mask * clear * np.minimum(0.30 + 2.2 * v.height, 1.0)

    thick = v.height * v.mask
    path = (OPD_SHEET + OPD_FLANK * v.body) * v.mask + OPD_BODY * thick + OPD_ORGANELLE * dots
    if scale >= 0.8:
        # Organelles below the resolution limit drift with the nucleus while they churn
        grains = cu.grain_at(scale)
        grain = texture(grains[0], *v.shape, *(v.org - c[[K.NX, K.NY]] + 33.0 * (v.m + 1)), scale)
        # and need depth: the thin lamella is almost smooth
        rough = thick * clear * np.clip((v.height - 0.10) / 0.35, 0.08, 1.0)
        path += OPD_GRAIN * grain * rough
        # Broad, very shallow undulations
        path += 0.030 * texture(grains[1], *v.shape, *(v.org + 14.0 * (v.m + 1)), scale) * rough

    path += OPD_NET * v.network(cu, 0.35) * v.mask

    near_body = np.exp(-(((v.edge[:, 0] - c[K.NX]) ** 2 + (v.edge[:, 1] - c[K.NY]) ** 2) / (38.0 * c[K.SIZE]) ** 2))
    lines = v.blank()
    # Edge: contractile cables are ridges, the leading edge is a step of its network
    v.line(lines, v.ex, v.ey, 0.012 + 0.26 * v.cable * (0.25 + 0.75 * near_body) + 0.012 * v.lead, 0.55, 0.16)
    for x, y, a in _ruffle_lines(v, cu):
        v.line(lines, x, y, 0.09 * a, 0.9, 0.45)
    v.fibres(lines, cu, 0.055, True)
    path += lines
    path += OPD_NUCLEUS * body + OPD_ENVELOPE * rim + 0.022 * chrom * body
    marbles = v.blank()
    _nucleoli(v, cu, marbles, 1.0, focus, 0.75)
    path += OPD_NUCLEOLUS * marbles

    hairs = v.blank()
    draw_strands(hairs, cu.s.strand[v.m], *v.org, scale, 0.15, 0.6, 0.0)
    path += hairs * (1.0 - 0.8 * v.mask)

    absorb = 0.05 * thick + 0.07 * dots + 0.10 * marbles + 0.05 * rim
    scatter = 0.45 * dots + 0.45 * marbles + 0.18 * rim + 0.8 * lines + 0.9 * hairs
    return path, absorb, scatter


def optical_path(cu: K.Culture, cells: list[CellView], shape, focus: float):
    """Optical path, absorption and scatter of the cells for the transmitted channels."""
    maps = tuple(np.zeros(shape, np.float32) for _ in range(3))
    for v, patch in zip(cells, _each(cells, lambda v: _optical_patch(cu, v, focus))):
        for whole, part in zip(maps, patch):
            whole[v.box] += part
    return maps


def dapi(cu: K.Culture, cells: list[CellView], shape, focus: float, blur) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    for v in cells:
        body, rim, tex = _nucleus(v, cu)
        holes = v.blank()
        _nucleoli(v, cu, holes, 0.95, focus, 0.9)
        spots = v.blank()
        q, c = cu.s.spots[v.m], v.c
        ca, sa = math.cos(c[K.NANG]), math.sin(c[K.NANG])
        u, w = q[:, 0] * c[K.NRX], q[:, 1] * c[K.NRY]
        x, y = v.px(np.stack([c[K.NX] + u * ca - w * sa, c[K.NY] + u * sa + w * ca], 1))
        r = np.sqrt((q[:, 2] * v.scale) ** 2 + 0.7)
        bumps(spots, x, y, r, r * q[:, 4], np.cos(q[:, 5]), np.sin(q[:, 5]),
              q[:, 3] * (q[:, 2] * v.scale / r) ** 2, np.full(len(x), 1.5))
        sig = body * (1.0 + 0.20 * tex + 0.45 * spots) * (1.0 - np.minimum(holes, 0.72)) + 0.05 * np.maximum(rim, 0) * body
        out[v.box] += 150.0 * cu.stain[v.m, 0] * np.maximum(sig, 0.0)
    out = blur(out, 0.22 * cells[0].scale) if cells else out
    return out + 0.10 * blur(out, 4.5 * cells[0].scale) if cells else out


def _actin_patch(cu: K.Culture, v: CellView, blur, aggregates: float) -> np.ndarray:
    scale = v.scale
    body, _, _ = _nucleus(v, cu)
    # Cortical meshwork above and below: denser at the rim and around the nucleus, renewed in place
    inner = blur(v.mask, 3.2 * scale)
    veil = (0.26 + 0.95 * v.height + 0.45 * np.clip(1.0 - inner, 0.0, 0.5)) * v.mask * (1.0 - 0.30 * body)
    if scale >= 0.8:
        grains = cu.grain_at(scale)
        mottle = texture(grains[1], *v.shape, *(v.org + 14.0 * (v.m + 1)), scale)
        fine = texture(grains[0], *v.shape, *(v.org + 14.0 * (v.m + 1) + 47.0), scale)
        # Fine net: filaments run where the noise changes sign
        net = np.exp(-(fine + 0.35 * mottle) ** 2 * np.float32(5.0))
        veil *= 0.90 + 0.05 * mottle + 0.32 * net
    img = F_VEIL * veil

    lines = v.blank()
    # The branched network behind the leading edge, and the growing ends right at the membrane
    lines += F_NET * v.network(cu, 0.55)
    v.line(lines, v.ex, v.ey, F_EDGE * v.lead, 0.30, 0.12)
    v.line(lines, v.ex, v.ey, 10.0 + F_CORTEX * v.cable, 0.24, 0.16)
    for x, y, a in _ruffle_lines(v, cu):
        v.line(lines, x, y, 85.0 * a, 0.55, 0.40)
    v.fibres(lines, cu, F_FIBRE, False)
    lines *= np.minimum(blur(v.mask, 0.25 * scale) * 1.6, 1.0)      # nothing sticks out of the cell
    img += lines

    fa = cu.s.fa[v.m]
    fa = fa[(fa[:, K.A_ON] > 0) & (fa[:, K.A_S] > 0.004)]
    if len(fa):
        sz = fa[:, K.A_S]
        x, y = v.px(fa[:, [K.A_X, K.A_Y]])
        la, lb = 0.45 + 2.5 * np.minimum(sz, 1.3), 0.36 + 0.42 * np.minimum(sz, 1.3)
        ra = np.sqrt((la * scale) ** 2 + 0.7)
        rb = np.sqrt((lb * scale) ** 2 + 0.7)
        gain = la * lb * scale * scale / (ra * rb)
        plaques = v.blank()
        bumps(plaques, x, y, ra, rb, np.cos(fa[:, K.A_ANG]), np.sin(fa[:, K.A_ANG]),
              F_FA * np.minimum(1.4 * sz ** 0.8, 1.2) * gain, np.full(len(x), 1.3))
        # What is left on the glass after the cell has gone is only a faint footprint
        img += plaques * np.minimum(0.25 + 1.2 * blur(v.mask, 0.5 * scale), 1.0)
    draw_strands(img, cu.s.strand[v.m], *v.org, scale, F_STRAND, 0.5, 2.6 * F_STRAND)
    if aggregates > 0.0:
        # Cytochalasin and latrunculin leave short actin foci
        q = cu.s.org[v.m, :46]
        x, y = v.px(q[:, [K.O_X, K.O_Y]])
        r = np.sqrt(((0.55 + 1.1 * q[:, K.O_R]) * scale) ** 2 + 0.7)
        bumps(img, x, y, r, r, np.ones(len(x)), np.zeros(len(x)),
              150.0 * aggregates * q[:, K.O_AMP] * ((0.55 + 1.1 * q[:, K.O_R]) * scale / r) ** 2, np.full(len(x), 1.5))
    return cu.stain[v.m, 1] * img


def phalloidin(cu: K.Culture, cells: list[CellView], shape, blur, aggregates: float) -> np.ndarray:
    out = np.zeros(shape, np.float32)
    for v, patch in zip(cells, _each(cells, lambda v: _actin_patch(cu, v, blur, aggregates))):
        out[v.box] += patch
    if not cells:
        return out
    scale = cells[0].scale
    # Widefield: everything above and below the focal plane adds a soft haze
    out = blur(out, 0.16 * scale)
    return 0.88 * out + 0.10 * blur(out, 1.6 * scale) + 0.16 * blur(out, 6.5 * scale)
