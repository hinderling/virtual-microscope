"""How lipid droplets look through a microscope: wave-optical and fluorescence look-up tables.

A lipid droplet is a small glass ball.  Its refractive index (about 1.47) is so much
higher than that of cytoplasm (about 1.36) that it bends light like a lens: in
focus it is a bright bead with a dark rim, and moving the focus inverts it.  No linear
image filter reproduces this, so the radial intensity profile is computed once per
objective by scalar wave optics (partially coherent ring illumination, objective pupil
with phase ring, defocus) for a range of radii and focal distances, and interpolated
afterwards.

Lengths are world pixels.  One world pixel stands for ``UM_PER_PX`` of real specimen,
which makes the cells 35 um wide.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from numba import njit
from scipy import fft as sfft

UM_PER_PX = 0.35
N_MEDIUM = 1.36
OPENING = {"phase": 0.62, "brightfield": 0.80}     # share of the aperture free for refracted light
DN_LIPID = 0.105

# magnification -> numerical aperture
NA = {10: 0.42, 20: 0.70, 40: 1.00, 100: 1.25}

N_R, N_Z, N_Q = 22, 17, 72
R_MIN, R_MAX = 0.18, 20.0       # radii covered by the tables
Z_MAX = 34.0                    # focal distances covered by the tables

# Grid of the fluorescence table
N_S, N_P = 40, 64
S_MIN, S_MAX = 0.03, 40.0


def psf_sigma(mag: int) -> float:
    """In-focus fluorescence PSF (Gaussian sigma, world px)."""
    return 0.21 * 0.53 / NA.get(mag, 0.42) / UM_PER_PX


def blur_per_px(mag: int) -> float:
    """Growth of the blur sigma per px of defocus (half the marginal-ray slope)."""
    return 0.42 * math.tan(math.asin(min(NA.get(mag, 0.42) / N_MEDIUM, 0.95)))


def _radii() -> np.ndarray:
    return np.exp(np.linspace(math.log(R_MIN), math.log(R_MAX), N_R))


def _depths() -> np.ndarray:
    # Finer sampling close to focus
    u = np.linspace(-1.0, 1.0, N_Z)
    return Z_MAX * np.sign(u) * np.abs(u) ** 1.5


def extent(r):
    """Radius (px) up to which a droplet of radius ``r`` disturbs the transmitted image."""
    return 1.9 * r + 7.0


@lru_cache(maxsize=16)
def bead_table(mag: int, mode: str, dn: float = DN_LIPID) -> np.ndarray:
    """Relative intensity ``I / I_background - 1`` of a ball, shape ``(N_R, N_Z, N_Q)``.

    ``mode`` is ``"phase"`` (Zernike ring) or ``"brightfield"`` (open condenser).
    The last axis runs over distance / ``extent(r)``.
    """
    na = NA.get(mag, 0.42)
    out = np.empty((N_R, N_Z, N_Q), dtype=np.float32)
    # Points on the condenser aperture (radius / NA) with their colour (um) and weight.
    # White light washes out the finest interference rings.
    if mode == "phase":
        sources = ((0.50, 0.49, 0.9), (0.54, 0.55, 1.2), (0.52, 0.62, 0.9))
    else:
        sources = ((0.10, 0.55, 0.5), (0.24, 0.50, 1.0), (0.42, 0.59, 1.4))
    for a, r in enumerate(_radii()):
        half = 1.12 * extent(r)
        n = 96 if r < 3.0 else 128
        dx = 2.0 * half / n * UM_PER_PX
        ax = (np.arange(n) - n // 2) * dx
        rho = np.hypot(ax[None], ax[:, None])
        # Average over the pixel, otherwise small balls alias
        thick = np.zeros((n, n))
        R = r * UM_PER_PX
        for sx in (-0.25, 0.25):
            for sy in (-0.25, 0.25):
                q = (ax[None] + sx * dx) ** 2 + (ax[:, None] + sy * dx) ** 2
                thick += 0.5 * np.sqrt(np.maximum(R * R - q, 0.0))
        # A ball is a strong lens: rays near its rim are bent past the aperture and lost,
        # which draws the bold dark outline (bolder at low aperture)
        bend = OPENING[mode] * na / N_MEDIUM / (2.0 * dn / N_MEDIUM)
        crit = bend / math.hypot(1.0, bend)
        x = np.clip((rho / R - crit) / 0.055, -40.0, 40.0)
        limb = np.where(rho < R + 0.5 * dx, 1.0 - 0.80 / (1.0 + np.exp(-x)), 1.0)
        limb = cv2.GaussianBlur(limb, (0, 0), 0.7)
        f = np.fft.fftfreq(n, dx)
        fx, fy = f[None], f[:, None]
        f2 = fx ** 2 + fy ** 2
        bins = np.minimum((rho / UM_PER_PX / extent(r) * (N_Q - 1) + 0.5).astype(int), N_Q)
        count = np.maximum(np.bincount(bins.ravel(), minlength=N_Q + 1), 1)
        acc = np.zeros((N_Z, N_Q))
        norm = 0.0
        for rel, lam, weight in sources:
            pupil = 1.0 / (1.0 + np.exp(np.minimum((np.sqrt(f2) * lam / na - 1.0) / 0.02, 60.0)))
            kz = 2.0 * np.pi * np.sqrt(np.maximum((N_MEDIUM / lam) ** 2 - f2, 0.0))
            obj = np.exp(2j * np.pi / lam * dn * thick) * limb
            k = int(round(rel * na / lam * n * dx))
            wave = np.exp(2j * np.pi * k * np.arange(n) / n)[None]
            spec = sfft.fft2((obj * wave).astype(np.complex64), workers=1)
            p = pupil.astype(np.complex64)
            t = 1.0
            if mode == "phase":
                t = 0.42
                ring = np.abs(np.sqrt(f2) - abs(k) / (n * dx)) * lam / na < 0.055
                p = np.where(ring, t * np.exp(-0.5j * np.pi), p).astype(np.complex64)
            kz0 = kz[0, k]
            for b, z in enumerate(_depths()):
                prop = np.exp(1j * (kz - kz0) * (-z * UM_PER_PX)).astype(np.complex64)
                img = np.abs(sfft.ifft2(spec * p * prop, workers=1)) ** 2 / t ** 2
                acc[b] += weight * (np.bincount(bins.ravel(), weights=img.ravel(), minlength=N_Q + 1) / count)[:N_Q]
            norm += weight
        prof = acc / norm - 1.0
        # Empty bins next to the centre (coarse patches) take their neighbour's value
        for b in range(N_Q - 2, -1, -1):
            if count[b] == 1 and b > 0:
                prof[:, b] = prof[:, b + 1]
        # The lamp has a finite bandwidth and size, so fringes fade with distance from focus
        for b, z in enumerate(_depths()):
            blur = 0.055 * abs(z) / extent(r) * (N_Q - 1)
            if blur > 0.3:
                prof[b] = cv2.GaussianBlur(prof[b].astype(np.float32)[None], (0, 0), sigmaX=blur, sigmaY=0.01, borderType=cv2.BORDER_REFLECT)[0]
        # Large droplets are never perfect spheres, which blurs the target-like rings inside
        q = np.linspace(0.0, 1.0, N_Q)
        soft = cv2.GaussianBlur(prof.astype(np.float32), (0, 0), sigmaX=7.0, sigmaY=0.01, borderType=cv2.BORDER_REFLECT)
        w = min(max((r - 3.0) / 4.0, 0.0), 0.85) / (1.0 + np.exp(np.clip((q * extent(r) / r - 0.78) / 0.05, -40, 40)))
        prof = prof * (1.0 - w) + soft * w
        edge = np.clip((q - 0.72) / 0.28, 0.0, 1.0)
        fade = 1.0 - edge * edge * (3.0 - 2.0 * edge)
        prof = (prof - prof[:, -6:].mean(1, keepdims=True)) * fade
        out[a] = prof
    # Condenser and camera never deliver the contrast of an ideal system
    out = np.where(out > 0.0, 0.92 * np.tanh(out / 1.7), 0.84 * np.tanh(out / 0.72))
    return cv2.GaussianBlur(out.reshape(-1, 1, N_Q), (0, 0), sigmaX=0.6, sigmaY=0.0001).reshape(out.shape).astype(np.float32)


@lru_cache(maxsize=1)
def ball_table() -> np.ndarray:
    """Projected ball blurred by a Gaussian: ``(N_S, N_P)`` in units of the ball radius.

    Axis 0: log(sigma / r); axis 1: distance / (r + 3.2 sigma).
    """
    out = np.empty((N_S, N_P), dtype=np.float32)
    for a, s in enumerate(np.exp(np.linspace(math.log(S_MIN), math.log(S_MAX), N_S))):
        n = 161
        half = 1.0 + 3.6 * s
        ax = np.linspace(-half, half, n)
        d2 = ax[None] ** 2 + ax[:, None] ** 2
        px = ax[1] - ax[0]
        if s > 3.0:         # practically a point
            img = 4.0 / 3.0 * np.pi / (2 * np.pi * (s * s + 0.2)) * np.exp(-0.5 * d2 / (s * s + 0.2))
        else:
            img = cv2.GaussianBlur(2.0 * np.sqrt(np.maximum(1.0 - d2, 0.0)), (0, 0), s / px)
        mid = n // 2
        out[a] = np.interp(np.linspace(0.0, 1.0 + 3.2 * s, N_P), ax[mid:], img[mid, mid:])
        out[a] -= out[a, -1] * np.linspace(0.0, 1.0, N_P) ** 4
    return out


# ── Stamping kernels ─────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, fastmath=True)
def stamp_beads(prod, cover, px, py, r, dz, amp, stretch, tilt_x, tilt_y, scale, table):
    """Compose the transmitted image of every ball, sorted from bottom to top, into ``prod``.

    ``cover`` receives how completely the ball hides what lies behind it.  ``px, py``
    are pixel positions, ``r`` and ``dz`` world px; ``tilt`` is a slight misalignment
    of the condenser that shades the beads on one side.  ``stretch`` > 1 enlarges the
    pattern of a small ball, which is what a large ball of lower index looks like.
    """
    f32 = np.float32
    H, W = prod.shape
    nr, nz, nq = table.shape
    prof = np.empty(nq + 1, np.float32)
    l0 = math.log(R_MIN)
    lk = (nr - 1) / (math.log(R_MAX) - l0)
    inv = 1.0 / scale
    for i in range(px.shape[0]):
        ri = min(max(r[i], R_MIN * 1.0001), R_MAX * 0.9999)
        reach = (1.9 * ri + 7.0) * stretch[i]
        rp = reach * scale
        x0 = max(0, int(math.ceil(px[i] - rp)))
        x1 = min(W - 1, int(math.floor(px[i] + rp)))
        y0 = max(0, int(math.ceil(py[i] - rp)))
        y1 = min(H - 1, int(math.floor(py[i] + rp)))
        if x0 > x1 or y0 > y1:
            continue
        u = (math.log(ri) - l0) * lk
        a = min(int(u), nr - 2)
        fa = f32(u - a)
        v = min(max(dz[i] / Z_MAX, -1.0), 1.0)
        v = (abs(v) ** (1.0 / 1.5) * (1.0 if v >= 0.0 else -1.0) + 1.0) * 0.5 * (nz - 1)
        b = min(int(v), nz - 2)
        fb = f32(v - b)
        # Balls below the first table entry fade out with their volume
        g = f32(amp[i] * min((r[i] / R_MIN) ** 3, 1.0))
        one = f32(1.0)
        for q in range(nq):
            prof[q] = g * ((one - fa) * ((one - fb) * table[a, b, q] + fb * table[a, b + 1, q])
                           + fa * ((one - fb) * table[a + 1, b, q] + fb * table[a + 1, b + 1, q]))
        prof[nq] = f32(0.0)
        k = f32((nq - 1) / reach)
        ri *= stretch[i]
        edge = f32(ri)
        soft = f32(0.35 + 0.10 * abs(dz[i]) + 0.5 * inv)
        hide = f32(amp[i] * min(ri / 2.0, 1.0))
        tx = f32(tilt_x / ri)
        ty = f32(tilt_y / ri)
        for y in range(y0, y1 + 1):
            dy = f32((y - py[i]) * inv)
            for x in range(x0, x1 + 1):
                dx = f32((x - px[i]) * inv)
                d = math.sqrt(dx * dx + dy * dy)
                w = d * k
                if w >= nq - 1:
                    continue
                q = int(w)
                fq = f32(w - q)
                s = prof[q] * (one - fq) + prof[q + 1] * fq
                if d > edge and s > f32(0.0):
                    s *= f32(0.6)       # halos of a crowd do not add up without limit
                c = (edge - d) / soft + f32(0.5)
                if c > f32(0.0):
                    c = min(c, one) * hide
                    s += c * (dx * tx + dy * ty)
                    if c > cover[y, x]:
                        cover[y, x] = c
                    # A lens replaces the image of whatever lies underneath it
                    prod[y, x] += f32(0.85) * c * (one - prod[y, x])
                prod[y, x] *= max(one + s, f32(0.05))


@njit(cache=True, nogil=True, fastmath=True)
def stamp_balls(img, px, py, r, sigma, amp, scale, table):
    """Add the widefield fluorescence image of uniformly stained balls to ``img``."""
    f32 = np.float32
    H, W = img.shape
    ns, nq = table.shape
    prof = np.empty(nq + 1, np.float32)
    l0 = math.log(S_MIN)
    lk = (ns - 1) / (math.log(S_MAX) - l0)
    inv = 1.0 / scale
    for i in range(px.shape[0]):
        s = min(max(sigma[i] / r[i], S_MIN * 1.0001), S_MAX * 0.9999)
        reach = r[i] * (1.0 + 3.2 * s)
        rp = reach * scale
        x0 = max(0, int(math.ceil(px[i] - rp)))
        x1 = min(W - 1, int(math.floor(px[i] + rp)))
        y0 = max(0, int(math.ceil(py[i] - rp)))
        y1 = min(H - 1, int(math.floor(py[i] + rp)))
        if x0 > x1 or y0 > y1:
            continue
        u = (math.log(s) - l0) * lk
        a = min(int(u), ns - 2)
        fa = f32(u - a)
        for q in range(nq):
            prof[q] = f32(amp[i]) * ((f32(1.0) - fa) * table[a, q] + fa * table[a + 1, q])
        prof[nq] = f32(0.0)
        k = f32((nq - 1) / reach)
        for y in range(y0, y1 + 1):
            dy = f32((y - py[i]) * inv)
            for x in range(x0, x1 + 1):
                dx = f32((x - px[i]) * inv)
                w = math.sqrt(dx * dx + dy * dy) * k
                if w < nq - 1:
                    q = int(w)
                    fq = f32(w - q)
                    img[y, x] += prof[q] * (f32(1.0) - fq) + prof[q + 1] * fq


@njit(cache=True, nogil=True, fastmath=True)
def stamp_rods(img, own, px, py, ang, half, width, bend, amp, cell, scale):
    """Add soft, slightly curved capsules (mitochondria); each is clipped to its own cell."""
    f32 = np.float32
    H, W = img.shape
    for i in range(px.shape[0]):
        w = width[i] * scale
        L = half[i] * scale
        rp = L + 2.4 * w
        x0 = max(0, int(math.ceil(px[i] - rp)))
        x1 = min(W - 1, int(math.floor(px[i] + rp)))
        y0 = max(0, int(math.ceil(py[i] - rp)))
        y1 = min(H - 1, int(math.floor(py[i] + rp)))
        c = f32(math.cos(ang[i]))
        s = f32(math.sin(ang[i]))
        g = f32(0.5 / (w * w))
        A = f32(amp[i])
        k = f32(bend[i] / scale)
        Lf = f32(L)
        cut = f32(2.4 * w) ** 2
        off = f32(math.exp(-0.5 * 2.4 ** 2))
        for y in range(y0, y1 + 1):
            dy = f32(y - py[i])
            for x in range(x0, x1 + 1):
                if own[y, x] != cell[i]:
                    continue
                dx = f32(x - px[i])
                u = dx * c + dy * s
                t = abs(u) - Lf
                n = dy * c - dx * s - k * u * u
                d2 = n * n
                if t > f32(0.0):
                    d2 += t * t
                if d2 < cut:
                    img[y, x] += A * (math.exp(-d2 * g) - off)
