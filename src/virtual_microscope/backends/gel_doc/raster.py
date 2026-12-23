"""Numba kernels: advect the sample ribbons, draw them, and read out the camera."""

from __future__ import annotations

import math

import numpy as np
from numba import njit


# ── Electrophoretic transport ───────────────────────────────────────────────


@njit(cache=True, nogil=True)
def advance_nodes(xy, speed, p, h, half_w, length, warp, noise, bubbles):
    """Move every ribbon node by one step ``h`` of the run (midpoint rule).

    xy      (species, nodes, 2) across / along the gel, origin at the well front
    speed   (species,) distance an undisturbed fragment covers in the whole run
    warp    smile, tilt, edge drag, sideways flare (fractions of the speed)
    noise   (2, gy, gx) small gel inhomogeneity: along / across
    bubbles (n, 3) x, y, radius of insulating inclusions in the gel
    """
    n, k = xy.shape[0], xy.shape[1]
    gy, gx = noise.shape[1], noise.shape[2]
    for i in range(n):
        for j in range(k):
            x0, y0 = xy[i, j, 0], xy[i, j, 1]
            x, y, pp = x0, y0, p
            vx = vy = 0.0
            for half in range(2):
                xi = min(1.1, max(-1.1, x / half_w))
                heat = min(1.0, 0.35 + pp)  # the gel warms up during the run
                m = 1.0 + heat * (warp[0] * (1.0 - 1.6 * xi * xi) + warp[1] * xi - warp[2] * xi**6)
                # gel inhomogeneity (bilinear on a coarse smooth grid)
                fx = min(gx - 1.001, max(0.0, (0.5 + 0.5 * xi) * (gx - 1)))
                fy = min(gy - 1.001, max(0.0, y / length * (gy - 1)))
                ix, iy = int(fx), int(fy)
                ax, ay = fx - ix, fy - iy
                ax, ay = ax * ax * (3 - 2 * ax), ay * ay * (3 - 2 * ay)
                w00, w01 = (1 - ax) * (1 - ay), ax * (1 - ay)
                w10, w11 = (1 - ax) * ay, ax * ay
                m += (noise[0, iy, ix] * w00 + noise[0, iy, ix + 1] * w01
                      + noise[0, iy + 1, ix] * w10 + noise[0, iy + 1, ix + 1] * w11)
                side = (warp[3] * xi * abs(xi)
                        + noise[1, iy, ix] * w00 + noise[1, iy, ix + 1] * w01
                        + noise[1, iy + 1, ix] * w10 + noise[1, iy + 1, ix + 1] * w11)
                # The current streams around an insulating bubble like water
                # around a pebble, and takes the DNA with it.
                for b in range(bubbles.shape[0]):
                    dx, dy, r = x - bubbles[b, 0], y - bubbles[b, 1], bubbles[b, 2]
                    r2 = max(dx * dx + dy * dy, r * r)
                    if r2 < 90.0 * r * r:
                        q = 0.65 * r * r / (r2 * r2)
                        m -= q * (dy * dy - dx * dx)
                        side -= 2.0 * q * dx * dy
                vy = speed[i] * m
                vx = speed[i] * side
                if half == 0:
                    x, y, pp = x0 + 0.5 * h * vx, y0 + 0.5 * h * vy, p + 0.5 * h
            xy[i, j, 0] = x0 + h * vx
            xy[i, j, 1] = y0 + h * vy


# ── Drawing ─────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def splat_ribbons(buf, X, Y, A, SL, ST, tail_f, tail_l, x0, y0, scale):
    """Add ribbons to ``buf``; the integral along a column is the amount ``A``.

    Leading side (down the gel) is a sharp Gaussian, trailing side a wider
    Gaussian plus an exponential tail of material that lags behind.
    """
    h, w = buf.shape
    inv = 1.0 / scale
    for i in range(X.shape[0]):
        lam, f = tail_l[i], tail_f[i]
        for k in range(X.shape[1] - 1):
            a0, a1 = A[i, k], A[i, k + 1]
            if a0 <= 1e-4 and a1 <= 1e-4:
                continue
            xa, xb = (X[i, k] - x0) * scale - 0.5, (X[i, k + 1] - x0) * scale - 0.5
            length = xb - xa
            if abs(length) < 1e-6:
                continue
            lo, hi = min(xa, xb), max(xa, xb)
            slope = abs(Y[i, k + 1] - Y[i, k]) / abs(length)
            c0, c1 = max(0, math.floor(lo + 0.5)), min(w - 1, math.floor(hi + 0.5))
            for c in range(c0, c1 + 1):
                # The part of this segment that lies on pixel column c. Exact
                # overlaps keep the image continuous while ribbons are dragged
                # steeply around a bubble.
                left, right = max(lo, c - 0.5), min(hi, c + 0.5)
                part = right - left
                if part <= 0.0:
                    continue
                t = (0.5 * (left + right) - xa) / length
                amp = (a0 + (a1 - a0) * t) * part
                if amp <= 1e-5:
                    continue
                yc = Y[i, k] + (Y[i, k + 1] - Y[i, k]) * t
                sl = SL[i, k] + (SL[i, k + 1] - SL[i, k]) * t
                st = ST[i, k] + (ST[i, k + 1] - ST[i, k]) * t
                rise = slope * part
                if rise > 0.2:
                    spread = rise * rise / 12.0
                    sl, st = math.sqrt(sl * sl + spread), math.sqrt(st * st + spread)
                amp /= 1.2533 * (sl + (1.0 - f) * st) + f * lam
                up = max(3.6 * st, 5.5 * lam if f > 0.0 else 0.0)
                r0 = max(0, int((yc - up - y0) * scale - 0.5))
                r1 = min(h - 1, int((yc + 3.6 * sl - y0) * scale + 0.5))
                kl, kt = -0.5 / (sl * sl), -0.5 / (st * st)
                for r in range(r0, r1 + 1):
                    d = (r + 0.5) * inv + y0 - yc
                    if d >= 0.0:
                        g = math.exp(kl * d * d)
                    else:
                        g = (1.0 - f) * math.exp(kt * d * d)
                        if f > 0.0:
                            g += f * math.exp(d / lam)
                    buf[r, c] += amp * g


@njit(cache=True, nogil=True, fastmath=True)
def compose_agarose(out, gel, trans, extra, sig, dye, v0, vx, vy, front, depth, width):
    """UV fluorescence: stained gel + DNA, dimmed by loading dye, plus stray light.

    Free ethidium runs towards the wells, opposite to the DNA, and leaves the
    bottom of the gel (below ``front``, one value per column) dimmer.
    """
    h, w = out.shape
    for r in range(h):
        for c in range(w):
            g = gel[r, c]
            v = extra[r, c]
            if g > 0.0:
                z = (v0 + vx * c + vy * r - front[c]) / width
                low = z / math.sqrt(1.0 + z * z)  # -1 above the front, +1 below
                lit = 1.0 - depth * 0.5 * (1.0 + low)
                e = g * lit + sig[r, c] * trans[r, c] * (0.35 + 0.65 * lit)
                a = dye[r, c]
                if a > 0.0:
                    e *= math.exp(-a)
                v += e
            out[r, c] = v


@njit(cache=True, nogil=True, fastmath=True)
def compose_western(out, haze, trans, extra, sig, rise, burn, inv_ref):
    """Chemiluminescence. Where much HRP sits the substrate is used up first,
    so the strongest bands dim from their middle outwards ("burnt" bands)."""
    h, w = out.shape
    for r in range(h):
        for c in range(w):
            e = sig[r, c] * trans[r, c]
            if e > 0.02:
                e *= math.exp(-burn * e * inv_ref)
            out[r, c] = extra[r, c] + rise * (haze[r, c] + e)


@njit(cache=True, nogil=True, fastmath=True)
def compose_coomassie(out, light, gel, od, stain, spec, sig, rise, wash):
    """White light through a blue gel (Beer-Lambert), RGB.

    ``od`` is the background that stays, ``stain`` the excess dye that washes
    out during destaining (``wash`` rises when the stain goes on, then falls);
    ``rise`` is 0 for the still unstained gel."""
    h, w = od.shape
    for r in range(h):
        for c in range(w):
            d = od[r, c] * rise + stain[r, c] * wash + sig[r, c] * gel[r, c]
            l = light[r, c]
            s = spec[r, c]
            out[r, c, 0] = l * 0.985 * math.exp(-2.25 * d) + s
            out[r, c, 1] = l * 1.000 * math.exp(-1.72 * d) + s
            out[r, c, 2] = l * 0.990 * math.exp(-0.55 * d) + s


# ── Camera ──────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def read_out(out, img, optics, noise, gain, dark, bias, read, shot):
    """Exposure, lens shading, shot + read noise, and hard saturation at 255."""
    h, w, ch = img.shape
    nc = noise.shape[2]
    for r in range(h):
        for c in range(w):
            for k in range(ch):
                v = img[r, c, k] * gain * optics[r, c] + dark[r, c]
                if v < 0.0:
                    v = 0.0
                v += bias + noise[r, c, k % nc] * (read + shot * math.sqrt(v))
                v = 0.0 if v < 0.0 else (255.0 if v > 255.0 else v)
                if ch == 1:
                    b = np.uint8(v + 0.5)
                    out[r, c, 0] = b
                    out[r, c, 1] = b
                    out[r, c, 2] = b
                else:
                    out[r, c, k] = np.uint8(v + 0.5)
