"""Image formation: TIRF for the two proteins, label-free interference reflection for the total mass."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from numba import njit


@njit(cache=True, nogil=True, fastmath=True)
def spots(img, x, y, sigma, amp, period_x, period_y):
    """Add Gaussian spots (screen px) including their periodic copies."""
    h, w = img.shape
    for i in range(x.shape[0]):
        a, s = amp[i], sigma[i]
        if abs(a) < 1e-4:
            continue
        r = 3.2 * s + 1.0
        q = 0.5 / (s * s)
        for jy in range(-1, 2):
            cy = y[i] + jy * period_y
            if cy < -r or cy > h - 1 + r:
                continue
            for jx in range(-1, 2):
                cx = x[i] + jx * period_x
                if cx < -r or cx > w - 1 + r:
                    continue
                y0, y1 = max(0, int(np.ceil(cy - r))), min(h - 1, int(np.floor(cy + r)))
                x0, x1 = max(0, int(np.ceil(cx - r))), min(w - 1, int(np.floor(cx + r)))
                for yy in range(y0, y1 + 1):
                    ey = a * np.exp(-q * (yy - cy) ** 2)
                    for xx in range(x0, x1 + 1):
                        img[yy, xx] += np.float32(ey * np.exp(-q * (xx - cx) ** 2))


@njit(cache=True, nogil=True, fastmath=True)
def rings(img, x, y, radius, curve, phase, amp, psf, period_x, period_y):
    """Add interference rings: light reflected by a round vesicle beats with light from the glass.

    The phase grows with the square of the distance from the contact point (``curve`` rad/px^2), so the
    rings crowd outwards; rings finer than the PSF wash out, as they do in the microscope.
    """
    h, w = img.shape
    for i in range(x.shape[0]):
        r = radius[i]
        if abs(amp[i]) < 1e-4:
            continue
        for jy in range(-1, 2):
            cy = y[i] + jy * period_y
            if cy < -r or cy > h - 1 + r:
                continue
            for jx in range(-1, 2):
                cx = x[i] + jx * period_x
                if cx < -r or cx > w - 1 + r:
                    continue
                y0, y1 = max(0, int(np.ceil(cy - r))), min(h - 1, int(np.floor(cy + r)))
                x0, x1 = max(0, int(np.ceil(cx - r))), min(w - 1, int(np.floor(cx + r)))
                wash = 2.0 * (curve[i] * psf) ** 2
                for yy in range(y0, y1 + 1):
                    for xx in range(x0, x1 + 1):
                        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
                        t = 1.0 - d2 / (r * r)
                        if t > 0.0:
                            img[yy, xx] += np.float32(
                                amp[i] * t * t * np.exp(-wash * d2) * np.cos(curve[i] * d2 + phase[i]))


@njit(cache=True, nogil=True, fastmath=True)
def sample(field, x, y):
    """Bilinear, periodic read-out of a padded field at world positions."""
    h, w = field.shape[0] - 2, field.shape[1] - 2
    out = np.empty(x.shape[0], np.float32)
    for i in range(x.shape[0]):
        fx, fy = (x[i] - 0.5) % w, (y[i] - 0.5) % h
        ix, iy = min(int(fx), w - 1), min(int(fy), h - 1)
        ax, ay = fx - ix, fy - iy
        jx, jy = (ix + 1) % w, (iy + 1) % h
        out[i] = ((1 - ay) * ((1 - ax) * field[iy + 1, ix + 1] + ax * field[iy + 1, jx + 1])
                  + ay * ((1 - ax) * field[jy + 1, ix + 1] + ax * field[jy + 1, jx + 1]))
    return out


@njit(cache=True, nogil=True, fastmath=True)
def compose(signal, gain, extra, n0, n1, n2, w0, w1, w2, out):
    """``signal * gain * (1 + boiling grain) + extra``: grain follows the protein, so gaps stay smooth."""
    h, w = signal.shape
    w0, w1, w2, one = np.float32(w0), np.float32(w1), np.float32(w2), np.float32(1.0)
    for y in range(h):
        for x in range(w):
            g = one + w0 * n0[y, x] + w1 * n1[y, x] + w2 * n2[y, x]
            out[y, x] = signal[y, x] * gain[y, x] * g + extra[y, x]


@njit(cache=True, nogil=True, fastmath=True)
def protein_maps(u, v, channel, cooperative, out):
    """Membrane-bound protein seen in one channel, from the padded Gray-Scott fields.

    0: total mass, 1: MinD (free + in complex), 2: MinE (in complex + a trace riding on dense MinD).
    MinD holds on to the membrane cooperatively (it dimerises), so sparse MinD hardly shows. Steep for the
    waves (``u**3``: a stripped band refills late), milder for standing patterns, where MinD never gets
    above half cover and would otherwise be too dim to see.
    """
    h, w = out.shape
    held = np.float32(0.48 if cooperative else 0.22)   # MinD signal per MinD-MinE complex
    for y in range(h):
        for x in range(w):
            uc = u[y + 1, x + 1]
            vc = v[y + 1, x + 1]
            d = uc * uc * uc if cooperative else uc * uc
            if channel == 1:
                out[y, x] = d + held * vc
            elif channel == 2:
                out[y, x] = np.float32(2.1) * vc + np.float32(0.13) * d
            else:
                out[y, x] = np.float32(0.55) * d + np.float32(1.9) * vc


@lru_cache(maxsize=16)
def illumination(h: int, w: int, channel: int) -> np.ndarray:
    """What belongs to the microscope and stays put when the stage moves.

    Uneven field, faint interference fringes of the laser, and out-of-focus dust on the optics (dark
    discs in white light, diffraction rings in laser light).
    """
    rng = np.random.default_rng(515 + channel)
    y = (np.arange(h, dtype=np.float32) / h - 0.5)[:, None]
    x = (np.arange(w, dtype=np.float32) / w - 0.5)[None]
    cx, cy, width = {1: (0.07, -0.05, 0.62), 2: (-0.06, 0.08, 0.58)}.get(channel, (-0.05, 0.03, 1.1))
    field = np.exp(-0.5 * (((x - cx) / width) ** 2 + ((y - cy) / (width * 0.88)) ** 2))
    if channel:
        for _ in range(3):
            ang, k = rng.uniform(0, np.pi), rng.uniform(8, 26)
            bend = rng.uniform(-3, 3)
            field = field * (1 + 0.011 * np.sin(2 * np.pi * k * (x * np.cos(ang) + y * np.sin(ang))
                                                + bend * (x * x + 2 * y * y) * 6 + rng.uniform(0, 6)))
    for _ in range(5 if channel else 7):
        px, py = rng.uniform(-0.48, 0.48, 2)
        r = rng.uniform(0.012, 0.035)
        d = np.sqrt((x - px) ** 2 + (y - py) ** 2) / r
        if channel:
            field = field * (1 - 0.035 * np.cos(5.0 * d ** 1.4) * np.exp(-(d / 2.2) ** 2))
        else:
            disc = 1.0 / (1.0 + np.exp((d - 1.0) * 9.0))
            field = field * (1 - rng.uniform(0.02, 0.055) * disc * (0.75 + 0.5 * np.minimum(d, 1.0) ** 4))
    out = field.astype(np.float32)
    out.setflags(write=False)
    return out


def defocus(img: np.ndarray, radius: float) -> np.ndarray:
    """Out-of-focus blur with a soft-edged disc: points open into small discs, not into Gaussians."""
    if radius < 0.6:
        return img
    shrink = 1
    while radius / shrink > 7.0:
        shrink *= 2
    h, w = img.shape
    small = img if shrink == 1 else cv2.resize(img, (w // shrink, h // shrink), interpolation=cv2.INTER_AREA)
    r = radius / shrink
    n = int(np.ceil(r + 1.0))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    d = np.hypot(xx, yy)
    k = np.clip(r + 0.5 - d, 0, 1) * (0.7 + 0.6 * np.minimum(d / r, 1.0) ** 2)
    small = cv2.filter2D(small, cv2.CV_32F, (k / k.sum()).astype(np.float32), borderType=cv2.BORDER_REFLECT)
    if shrink == 1:
        return small
    return cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), shrink * 0.6)
