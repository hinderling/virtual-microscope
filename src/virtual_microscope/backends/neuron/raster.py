"""Sub-pixel rasterisers and image formation for the neuron culture.

Nothing is baked: every frame is drawn from the node positions of the network, at the
resolution of the active objective.  All kernels accumulate *projected thickness* (world
px), which is what both contrasts see: a widefield fluorescence image is the dye integrated
along the optical axis, a phase image the refractive index integrated along it.  Thin
axons therefore come out dim and thick dendrites bright without any per-structure gain.

Out-of-focus objects are widened analytically: the drawn profile keeps the integral of the
real one, its second moment grows by the blur, so each branch has its own focus for free.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.image_utils import fast_blur

TILE = 256
N_POLAR = 128


def noise_tiles(seed: int, sigma: float, count: int = 2) -> np.ndarray:
    """Periodic, zero-mean, unit-variance noise tiles with correlation length ``sigma`` samples."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(TILE)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    filt = np.exp(-2.0 * (np.pi * sigma) ** 2 * k2)
    out = np.empty((count, TILE, TILE), np.float32)
    for i in range(count):
        t = np.fft.ifft2(np.fft.fft2(rng.standard_normal((TILE, TILE))) * filt).real
        out[i] = (t - t.mean()) / t.std()
    return out


@njit(cache=True, fastmath=True, inline="always")
def _tile(tiles, wa, wb, u, v):
    """Bilinear periodic look-up of two tiles mixed with weights (a slowly boiling texture)."""
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    i, j = int(fu) & 255, int(fv) & 255
    i1, j1 = (i + 1) & 255, (j + 1) & 255
    t = tiles
    p = (1.0 - b) * ((1.0 - a) * t[0, j, i] + a * t[0, j, i1]) + b * ((1.0 - a) * t[0, j1, i] + a * t[0, j1, i1])
    q = (1.0 - b) * ((1.0 - a) * t[1, j, i] + a * t[1, j, i1]) + b * ((1.0 - a) * t[1, j1, i] + a * t[1, j1, i1])
    return wa * p + wb * q


# ── Neurites ─────────────────────────────────────────────────────────────────


@njit(cache=True, fastmath=True, nogil=True)
def draw_ribbons(buf, X, Y, R, V, B, c0, c1, e0, e1, S, arc, tiles, wa, wb, tex, combine_max, first=0):
    """Draw tapered cylinders along polylines.

    ``X, Y`` px; ``R`` radius in world px; ``V`` value per unit thickness; ``B`` blur in px
    (diffraction and defocus).  Neighbouring segments share the bisector plane at their
    common node, so a bent neurite has neither gaps nor doubly drawn wedges.  With
    ``combine_max`` the ribbons merge (branches of one cell) instead of adding up (crossing
    neurites of different cells).  Nodes ``c0..c1`` are drawn; ``e0..e1`` is the whole chain,
    needed for the direction at the cut when a chain is drawn in two pieces.  ``first`` is the
    number of the first node when only a slice of the network is passed.
    """
    H, W = buf.shape
    iS = 1.0 / S
    for c in range(c0.shape[0]):
        a, b = c0[c], c1[c]
        if b - a < 2:
            continue
        i = a - 1 if a > e0[c] else a
        tx0, ty0 = X[a + 1] - X[i], Y[a + 1] - Y[i]
        n = math.sqrt(tx0 * tx0 + ty0 * ty0) + 1e-9
        tx0 /= n
        ty0 /= n
        shift = float(((e0[c] + first) * 97) % 251)                    # texture belongs to the chain
        for i in range(a, b - 1):
            x0, y0, x1, y1 = X[i], Y[i], X[i + 1], Y[i + 1]
            if i + 2 < e1[c]:
                tx1, ty1 = X[i + 2] - x0, Y[i + 2] - y0
            else:
                tx1, ty1 = x1 - x0, y1 - y0
            n = math.sqrt(tx1 * tx1 + ty1 * ty1) + 1e-9
            tx1 /= n
            ty1 /= n
            r0, r1 = R[i] * S, R[i + 1] * S
            v0, v1 = V[i], V[i + 1]
            s0, s1 = B[i], B[i + 1]
            # Soft support with the right second moment (bell (1-q^2)^2 has variance R^2/7)
            b0 = math.sqrt(7.0 * (0.25 * r0 * r0 + s0 * s0))
            b1 = math.sqrt(7.0 * (0.25 * r1 * r1 + s1 * s1))
            w0 = min(1.0, max(0.0, (r0 / s0 - 2.0) * 0.3))
            w1 = min(1.0, max(0.0, (r1 / s1 - 2.0) * 0.3))
            if w0 >= 1.0 and w1 >= 1.0:
                sup = max(r0, r1)
            else:
                sup = max(b0, b1)
            if (max(x0, x1) + sup < 0.0 or min(x0, x1) - sup > W or max(y0, y1) + sup < 0.0
                    or min(y0, y1) - sup > H or (v0 == 0.0 and v1 == 0.0)):
                tx0, ty0 = tx1, ty1
                continue
            xa = max(0, int(min(x0, x1) - sup))
            xb = min(W, int(max(x0, x1) + sup) + 2)
            ya = max(0, int(min(y0, y1) - sup))
            yb = min(H, int(max(y0, y1) + sup) + 2)
            dx, dy = x1 - x0, y1 - y0
            ln = math.sqrt(dx * dx + dy * dy) + 1e-9
            dxn, dyn = dx / ln, dy / ln
            for py in range(ya, yb):
                ey = py + 0.5 - y0
                for px in range(xa, xb):
                    ex = px + 0.5 - x0
                    p = ex * tx0 + ey * ty0
                    if p < 0.0:
                        continue
                    q = (dx - ex) * tx1 + (dy - ey) * ty1
                    if q <= 0.0:
                        continue
                    t = p / (p + q)
                    lat = (ey - t * dy) * dxn - (ex - t * dx) * dyn
                    d2 = lat * lat
                    w = w0 + t * (w1 - w0)
                    r = r0 + t * (r1 - r0)
                    r2 = r * r
                    val = 0.0
                    if w < 1.0:
                        rb = b0 + t * (b1 - b0)
                        g = 1.0 - d2 / (rb * rb)
                        if g > 0.0:
                            val = (1.0 - w) * 2.9452 * r2 / rb * g * g
                    if w > 0.0 and d2 < r2:
                        val += w * 2.0 * math.sqrt(r2 - d2)
                    if val <= 0.0:
                        continue
                    if tex > 0.0:
                        u = (arc[i] + t * (arc[i + 1] - arc[i])) * 0.75 + shift * 7.0
                        val *= max(0.25, 1.0 + tex * _tile(tiles, wa, wb, u, lat * iS * 6.0 + shift))
                    val *= (v0 + t * (v1 - v0)) * iS
                    if combine_max:
                        if val > buf[py, px]:
                            buf[py, px] = val
                    else:
                        buf[py, px] += val
            tx0, ty0 = tx1, ty1


@njit(cache=True, fastmath=True, nogil=True)
def stamp_spots(buf, X, Y, RU, RV, CA, SA, A):
    """Add small bodies: bells with semi-axes ``RU, RV`` (px) and peak ``A``."""
    H, W = buf.shape
    for k in range(X.shape[0]):
        ru, rv = RU[k], RV[k]
        m = max(ru, rv)
        x, y = X[k], Y[k]
        if A[k] == 0.0 or x + m < 0 or x - m > W or y + m < 0 or y - m > H:
            continue
        ca, sa, a = CA[k], SA[k], A[k]
        iu, iv = 1.0 / ru, 1.0 / rv
        for py in range(max(0, int(y - m)), min(H, int(y + m) + 2)):
            ey = py + 0.5 - y
            for px in range(max(0, int(x - m)), min(W, int(x + m) + 2)):
                ex = px + 0.5 - x
                u = (ex * ca + ey * sa) * iu
                v = (ey * ca - ex * sa) * iv
                g = 1.0 - u * u - v * v
                if g > 0.0:
                    buf[py, px] += a * g * g


def spot_shape(r, S, blur, elong=1.0):
    """Semi-axes (px) and peak thickness (world px) of a small blurred ellipsoid of radius ``r``."""
    rp = np.asarray(r) * S
    ru = np.sqrt(8.0 * (0.2 * (rp * elong) ** 2 + blur * blur))
    rv = np.sqrt(8.0 * (0.2 * rp * rp + blur * blur))
    return ru, rv, 4.0 * rp * rp * rp * elong / (ru * rv) / S


# ── Bodies given by a polar outline ──────────────────────────────────────────


@njit(cache=True, fastmath=True, nogil=True)
def polar_body(out, rim, ox, oy, S, cx, cy, table, height, power, lamella):
    """Dome over a star-shaped outline ``table`` (radius at N_POLAR diamond angles).

    ``out`` receives the thickness; ``rim`` (may be 0-sized) a thin line along the outline.
    ``lamella`` 0..1 flattens the dome into a sheet with a steep margin.
    """
    H, W = out.shape
    want_rim = rim.shape[0] > 0
    k = N_POLAR * 0.25
    iS = 1.0 / S
    for py in range(H):
        dy = (oy + py + 0.5) * iS - cy
        for px in range(W):
            dx = (ox + px + 0.5) * iS - cx
            m = abs(dx) + abs(dy) + 1e-9
            g = dy / m
            # Diamond angle in [0, 4): a cheap monotonic stand-in for atan2
            g = g if (dx >= 0.0 and dy >= 0.0) else (2.0 - g if dx < 0.0 else 4.0 + g)
            f = g * k
            i = int(f)
            f -= i
            i &= N_POLAR - 1
            r = table[i] * (1.0 - f) + table[(i + 1) & (N_POLAR - 1)] * f
            d2 = dx * dx + dy * dy
            q2 = d2 / (r * r)
            if q2 < 1.0:
                e = 1.0 - q2
                v = math.exp(power * math.log(e + 1e-9))
                if lamella > 0.0:
                    edge = (1.0 - math.sqrt(q2)) * r
                    v = (1.0 - lamella) * v + lamella * edge / (edge + 0.8)
                out[py, px] = height * v
            if want_rim:
                e = (math.sqrt(d2) - r * 0.985) / 0.42
                rim[py, px] = math.exp(-0.5 * e * e) if abs(e) < 4.0 else 0.0


_POLAR_ANGLES = None


def polar_angles() -> np.ndarray:
    """True angle of each entry of a polar table."""
    global _POLAR_ANGLES
    if _POLAR_ANGLES is None:
        g = np.arange(N_POLAR) * 4.0 / N_POLAR
        q, f = np.floor(g), g - np.floor(g)
        x = np.where(q == 0, 1 - f, np.where(q == 1, -f, np.where(q == 2, -(1 - f), f)))
        y = np.where(q == 0, f, np.where(q == 1, 1 - f, np.where(q == 2, -f, -(1 - f))))
        _POLAR_ANGLES = np.arctan2(y, x)
    return _POLAR_ANGLES


@njit(cache=True, fastmath=True, nogil=True)
def merge_bodies(a, b):
    """Smooth union of two thicknesses (``a`` in place): no crease where a dendrite leaves."""
    H, W = a.shape
    for y in range(H):
        for x in range(W):
            u, v = a[y, x], b[y, x]
            if v > 0.0:
                if u > 0.0:
                    a[y, x] = math.exp(math.log(u * u * u + v * v * v) * 0.3333333)
                else:
                    a[y, x] = v


@njit(cache=True, fastmath=True, nogil=True)
def boil(out, u0, v0, du, tiles, wa, wb):
    """Fill ``out`` with the boiling texture; ``du`` tile samples per px."""
    H, W = out.shape
    for y in range(H):
        v = v0 + y * du
        for x in range(W):
            out[y, x] = _tile(tiles, wa, wb, u0 + x * du, v)


# ── Image formation ──────────────────────────────────────────────────────────


@njit(cache=True, fastmath=True, nogil=True)
def _wave(phi, absorb, out):
    """Transmitted wave; power series (good to 1e-3 up to 4 rad) because they vectorise."""
    H, W = phi.shape
    for y in range(H):
        for x in range(W):
            q = absorb[y, x]
            a = 1.0 - 0.5 * q + 0.125 * q * q
            p = 0.5 * phi[y, x]
            p2 = p * p
            s = p * (1.0 - p2 * (0.16666667 - p2 * (0.008333333 - p2 * 0.0001984127)))
            c = 1.0 - p2 * (0.5 - p2 * (0.041666667 - p2 * (0.0013888889 - p2 * 0.0000248016)))
            out[y, x, 0] = a * (1.0 - 2.0 * s * s)
            out[y, x, 1] = a * 2.0 * s * c


@njit(cache=True, inline="always")
def _fade(v):
    """exp(-v) for v above -4, within a few per cent."""
    q = max(0.0, 1.0 - 0.0625 * v)
    q *= q
    q *= q
    q *= q
    return q * q


@njit(cache=True, fastmath=True, nogil=True)
def cell_phase(thick, grain, pale, most, half):
    """Phase of the cells (rad): saturating with thickness, clumpy, paler where the nucleus is."""
    H, W = thick.shape
    out = np.empty((H, W), np.float32)
    for y in range(H):
        for x in range(W):
            t = thick[y, x]
            out[y, x] = most * t / (t + half) * (1.0 + grain[y, x]) - pale[y, x]
    return out


@njit(cache=True, fastmath=True, nogil=True)
def _develop(wave, direct, detail, around, bulk, halo, t, share, d0r, d0i, flare):
    """Interference at the phase ring, halo and dense inclusions; see ``phase_contrast``."""
    H, W = detail.shape
    out = np.empty((H, W), np.float32)
    n = 1.0 / (t * t)
    for y in range(H):
        for x in range(W):
            dr, di = share * direct[y, x, 0] + d0r, share * direct[y, x, 1] + d0i
            # Ring: direct light is attenuated to t and advanced by a quarter wave (x -i)
            re = wave[y, x, 0] - dr + t * di
            im = wave[y, x, 1] - di - t * dr
            v = (re * re + im * im) * n + 4.0 * halo[y, x] * _fade(14.0 * bulk[y, x])
            f = detail[y, x] - 0.72 * around[y, x]
            f /= math.sqrt(1.0 + 4.0 * f * f)                # the darkest specks are still not black
            out[y, x] = (flare + (1.0 - flare) * v) * _fade(1.9 * f)
    return out


def _wide_blur(img, sigma):
    """Gaussian blur of a multi-channel image on a coarse grid."""
    h, w = img.shape[:2]
    k = 8 if sigma > 14 else 4
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def phase_contrast(phi: np.ndarray, absorb: np.ndarray, detail: np.ndarray, bulk: np.ndarray, glow: np.ndarray,
                   halo_px: float, phi0: float, ring_t: float = 0.55, flare: float = 0.27) -> np.ndarray:
    """Zernike phase contrast, relative to an empty field (= 1).

    The light that passes the phase ring consists of the undisturbed background (phase
    ``phi0``) and, because the ring has a finite width, of a low-pass version of the object
    itself.  Its interference with the diffracted light gives cells grey on a lighter
    background, paler towards the middle of thick bodies.

    ``bulk`` is the phase of whole cells.  What they diffract into the ring returns as the
    bright halo that hugs them; ``glow`` adds sources that make it lopsided.

    ``detail`` holds small dense inclusions (organelles, nucleoli, varicosities; rad).  They
    diffract out of the ring whatever they are embedded in, so they stay dark with a faint
    light surround even inside a thick cell body.  ``flare`` is light that does not take part
    in the interference and keeps real phase images from reaching black.
    """
    h, w = phi.shape
    wave = np.empty((h, w, 2), np.float32)
    _wave(phi, absorb, wave)
    share = 0.70
    spread = 0.30 * halo_px
    around = _wide_blur(detail, spread) if spread > 4.0 else cv2.GaussianBlur(detail, (0, 0), spread)
    return _develop(wave, _wide_blur(wave, halo_px), detail, around, bulk, _wide_blur(bulk + glow, 0.40 * halo_px),
                    ring_t, share, (1.0 - share) * math.cos(phi0), (1.0 - share) * math.sin(phi0), flare)


def widefield_haze(img: np.ndarray, near: float, wide: float, scale: float) -> np.ndarray:
    """Add the light that thick specimens spread over the field in a widefield microscope."""
    h, w = img.shape
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(small, (0, 0), 1.1 * math.sqrt(scale) + 0.4, borderType=cv2.BORDER_REPLICATE)
    b = fast_blur(small, 9.0 * math.sqrt(scale))
    g = cv2.resize(near * a + wide * b, (w, h), interpolation=cv2.INTER_LINEAR)
    return img + g
