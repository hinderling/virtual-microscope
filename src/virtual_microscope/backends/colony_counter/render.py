"""Light on bacteria: turns the arrival-time map into a picture.

A colony is a wet, slightly cloudy lens.  Thickness follows from how far and
how long ago the front has moved on (``_thickness``).  The thickness decides how much agar shines
through, its slope decides where the ceiling lamps are mirrored
(:func:`dish.lamps`) and which side is a bit darker, and the time since the
front passed decides how much indigo or GFP has piled up.  All kernels work on
the ``SS`` times finer arrival grid and average down to camera pixels.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

from .dish import CAM_H, lamps
from .growth import SS


@njit(cache=True, nogil=True)
def _thickness(inward, age):
    """Relative thickness ``inward`` px behind the margin where the front passed ``age`` h ago."""
    if inward <= 0.0 or age <= 0.0:
        return 0.0
    wedge = 0.5 * (1.0 - np.exp(-inward / 2.3)) + 0.5 * (1.0 - np.exp(-inward / 8.0))
    return wedge * (1.0 - 0.45 * np.exp(-age / 11.0))


@njit(cache=True, nogil=True)
def heights(t, travel, arrival, travelled, height, grain, first, last, z, thick):
    """Thickness ``z`` (px) on the fine grid and its camera-pixel average ``thick``."""
    n = arrival.shape[0]
    m = n // SS
    thick[:] = 0.0
    w = 1.0 / (SS * SS)
    for r in range(n):
        for c in range(first[r], last[r]):
            a = t - arrival[r, c]
            if a <= 0.0:
                z[r, c] = 0.0
                continue
            f = _thickness(travel - travelled[r, c], a)
            v = height[r, c] * f * (1.0 + 0.030 * grain[r, c] * f)
            z[r, c] = v
            if r // SS < m and c // SS < m:
                thick[r // SS, c // SS] += v * w


@njit(cache=True, nogil=True)
def shade_white(t, arrival, owner, z, grain, first, last, base, light, out,
                body, haze, gloss, fuzz, dye_map, dye_now, key_u, key_v, soft):
    """Composite the colonies over ``base`` (agar with shadows) under white light."""
    n = arrival.shape[0]
    half = n / SS / 2.0
    w = 1.0 / (SS * SS)
    kl = np.sqrt(key_u * key_u + key_v * key_v)
    lu, lv = key_u / kl, key_v / kl
    for r in range(1, n - 1):
        y = r // SS
        v0 = ((r + 0.5) / SS - half) / CAM_H
        for c in range(max(1, first[r]), min(n - 1, last[r])):
            h = z[r, c]
            if h <= 0.004:
                continue
            x = c // SS
            i = owner[r, c]
            gx = (z[r, c + 1] - z[r, c - 1]) * 0.5 * SS
            gy = (z[r + 1, c] - z[r - 1, c]) * 0.5 * SS
            s2 = gx * gx + gy * gy
            # cloudy medium: light enters everywhere and leaves everywhere, so the
            # shading is weak; the flank turned away from the lamps glows a little
            face = -(gx * lu + gy * lv)
            steep = np.sqrt(s2)
            e = light[y, x] * (1.0 + 0.15 * face / np.sqrt(1.0 + s2) - 0.09 * min(steep, 1.2)
                               + 0.012 * grain[r, c])
            k = haze[i] * h * max(0.0, 1.0 + fuzz[i] * grain[r, c])
            a0 = 1.0 - np.exp(-1.00 * k)
            a1 = 1.0 - np.exp(-1.08 * k)
            a2 = 1.0 - np.exp(-1.30 * k)
            age = t - arrival[r, c]
            q0 = q1 = q2 = 1.0
            if dye_map[r, c] > 0.004:
                # the dye precipitates where cells have been dense for longest: dark centre, pale rim
                dye = dye_now * dye_map[r, c] * (1.0 - np.exp(-(age / 9.0) ** 1.7)) * (1.0 + 0.10 * grain[r, c])
                q0, q1, q2 = np.exp(-3.0 * dye), np.exp(-1.45 * dye), np.exp(-0.80 * dye)
            u = ((c + 0.5) / SS - half) / CAM_H - 2.0 * gx
            v = v0 - 2.0 * gy
            # a strongly curved spot mirrors a range of directions: without this, glints twinkle
            bend = max(abs(z[r, c + 1] - 2 * h + z[r, c - 1]), abs(z[r + 1, c] - 2 * h + z[r - 1, c])) * SS
            lamp, win = lamps(u, v, key_u, key_v, soft + 2.0 * bend)
            sp = gloss[i] * min(1.0, h / 0.25)
            b0, b1, b2 = base[y, x, 0], base[y, x, 1], base[y, x, 2]
            # old cells in the middle turn dull and yellowish
            old = 1.0 - np.exp(-(age / 34.0) ** 2)
            if fuzz[i] > 0.0:                    # mould: white margin, grey-green where it sporulates
                spore = (1.0 - np.exp(-(age / 13.0) ** 3)) * (1.0 - np.exp(-(h / 0.8) ** 2))
                q0, q1, q2 = 1.0 - 0.52 * spore, 1.0 - 0.45 * spore, 1.0 - 0.58 * spore
                old = 0.0
            p0 = b0 * q0 * (1 - a0) + body[i, 0] * (1 - 0.05 * old) * e * q0 * a0 + sp * (600.0 * lamp + 20.0 * win)
            p1 = b1 * q1 * (1 - a1) + body[i, 1] * (1 - 0.08 * old) * e * q1 * a1 + sp * (605.0 * lamp + 22.0 * win)
            p2 = b2 * q2 * (1 - a2) + body[i, 2] * (1 - 0.17 * old) * e * q2 * a2 + sp * (594.0 * lamp + 24.0 * win)
            out[y, x, 0] += w * (min(p0, 1000.0) - b0)
            out[y, x, 1] += w * (min(p1, 1000.0) - b1)
            out[y, x, 2] += w * (min(p2, 1000.0) - b2)


@njit(cache=True, nogil=True)
def shade_gfp(t, arrival, owner, z, grain, first, last, base, excite, out, glow, haze):
    """Colonies under blue light: GFP plus the dim yellow-green of the cells themselves."""
    n = arrival.shape[0]
    w = 1.0 / (SS * SS)
    for r in range(n):
        y = r // SS
        for c in range(first[r], last[r]):
            h = z[r, c]
            if h <= 0.004:
                continue
            x = c // SS
            i = owner[r, c]
            age = t - arrival[r, c]
            cells = 1.35 * (1.0 - np.exp(-0.42 * h))
            # GFP needs time (and oxygen) to mature: the young margin is dimmer
            ripe = 0.30 + 0.70 * (1.0 - np.exp(-age / 3.5))
            s = excite[y, x] * cells * (1.0 + 0.05 * grain[r, c])
            g = glow[i] * ripe
            a = 1.0 - np.exp(-0.7 * haze[i] * h)
            out[y, x, 0] += w * (s * (26.0 + 70.0 * g * g + 26.0 * g) - 0.6 * a * base[y, x, 0])
            out[y, x, 1] += w * (s * (44.0 + 250.0 * g) - 0.6 * a * base[y, x, 1])
            out[y, x, 2] += w * (s * (22.0 + 54.0 * g * g + 34.0 * g) - 0.6 * a * base[y, x, 2])


@njit(cache=True, nogil=True)
def lawn_cover(t, onset, rate, load, out):
    """Turbidity (0..1) of a confluent lawn: logistic growth, slowed by antibiotic."""
    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            g = rate[r, c]
            if load[r, c] <= 0.0 or g <= 0.0:
                out[r, c] = 0.0
                continue
            out[r, c] = load[r, c] / (1.0 + np.exp(-(g * (t - onset) - 5.0)))


def spans(arrival, t_max, pad=2):
    """First and last column of each row that is ever overgrown."""
    hit = arrival < t_max
    n = arrival.shape[1]
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), n)
    last = np.where(hit.any(axis=1), n - hit[:, ::-1].argmax(axis=1), 0)
    return (np.clip(first - pad, 0, n).astype(np.int64), np.clip(last + pad, 0, n).astype(np.int64))


def cast_shadow(thick, key):
    """How much of the lamp light the colonies keep from the agar next to them."""
    soft = cv2.GaussianBlur(thick, (0, 0), 1.5)
    d = -key / np.hypot(*key) * 1.7
    m = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
    far = cv2.warpAffine(soft, m, (thick.shape[1], thick.shape[0]))
    return 1.0 - 0.17 * (1.0 - np.exp(-0.9 * far)) - 0.07 * (1.0 - np.exp(-soft))
