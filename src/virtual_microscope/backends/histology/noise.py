"""Deterministic noise for the histology slide: periodic texture bank, integer hash, sampling kernels.

Everything on the slide is a pure function of (slide position, seed). That is what lets the microscope
render the section in small tiles, in any order and at any magnification, without a seam or a surprise
when the stage comes back to the same place.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit

TEX_N = 512
TEX_MASK = TEX_N - 1
#: wavelength of the band-pass textures in texels (sample with ``16 / wavelength_um``)
TEX_WAVE = 16.0

# texture indices
BLOB, GRAIN, FIL, CLOUD, CLUMP = range(5)


@lru_cache(maxsize=1)
def texture_bank() -> np.ndarray:
    """Periodic zero-mean, unit-variance textures ``(5, 512, 512)`` float32.

    BLOB   smooth blobs of one size        GRAIN  finer, broader-band granularity
    FIL    network of thin bright strands  CLOUD  large soft clouds with detail at all scales
    CLUMP  crisp-edged clumps on a pale ground (chromatin, precipitate)
    """
    n = TEX_N
    rng = np.random.default_rng(20240611)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :])

    def band(lo, hi, slope=0.0):
        amp = np.where((f > 0), np.exp(-0.5 * (np.log(np.maximum(f, 1e-9) / np.sqrt(lo * hi)) / (0.5 * np.log(hi / lo))) ** 2), 0.0)
        if slope:
            amp = np.where((f >= lo) & (f <= hi), 1.0 / np.maximum(f, 1e-9) ** slope, 0.0)
        out = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * amp, s=(n, n))
        return (out - out.mean()) / out.std()

    def norm(a):
        return (a - a.mean()) / a.std()

    blob = band(1 / 22, 1 / 11)
    grain = 0.75 * band(1 / 13, 1 / 5) + 0.45 * band(1 / 28, 1 / 14)
    a, b = band(1 / 26, 1 / 13), band(1 / 15, 1 / 8)
    fil = norm(np.exp(-(a / 0.22) ** 2) + 0.55 * np.exp(-(b / 0.25) ** 2) + 0.12 * grain)
    cloud = band(1 / 300, 1 / 6, slope=1.7)
    c = 0.8 * band(1 / 20, 1 / 10) + 0.5 * band(1 / 11, 1 / 6)
    clump = norm(1.0 / (1.0 + np.exp(-(c - 0.55) / 0.22)))
    return np.stack([blob, norm(grain), fil, cloud, clump]).astype(np.float32)


#: number of fibre orientations in the streak bank
N_DIR = 16


@lru_cache(maxsize=1)
def streak_bank() -> np.ndarray:
    """Fibre textures ``(16, 512, 512)``: the same noise drawn out along 16 directions, strands ~10 texels wide.

    Blending the two nearest directions gives strands that follow any smooth direction field.
    """
    n = TEX_N
    rng = np.random.default_rng(77003)
    white = np.fft.rfft2(rng.standard_normal((n, n)))
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None, :]
    out = np.empty((N_DIR, n, n), np.float32)
    for k in range(N_DIR):
        t = np.pi * k / N_DIR
        along = fx * np.cos(t) + fy * np.sin(t)
        across = np.abs(-fx * np.sin(t) + fy * np.cos(t))
        amp = np.exp(-0.5 * (along * 62.0) ** 2) * (
            np.exp(-0.5 * (np.log(np.maximum(across, 1e-6) * 10.5) / 0.42) ** 2)
            + 0.75 * np.exp(-0.5 * (np.log(np.maximum(across, 1e-6) * 30.0) / 0.45) ** 2))
        a = np.fft.irfft2(white * amp, s=(n, n))
        out[k] = (a - a.mean()) / a.std()
    return out


@njit(cache=True, nogil=True)
def rnd(ix, iy, s):
    """Uniform random number in [0, 1) that depends only on three integers."""
    h = (ix * 374761393 + iy * 668265263 + s * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF
    h = h ^ (h >> 14)
    return h * (1.0 / 4294967296.0)


@njit(cache=True, nogil=True, fastmath=True)
def smp(tex, k, x, y):
    """Bilinear sample of periodic texture ``k`` at texel position (x, y)."""
    fx = np.floor(x)
    fy = np.floor(y)
    x0 = int(fx) & TEX_MASK
    y0 = int(fy) & TEX_MASK
    x1 = (x0 + 1) & TEX_MASK
    y1 = (y0 + 1) & TEX_MASK
    u = np.float32(x - fx)
    v = np.float32(y - fy)
    a = tex[k, y0, x0]
    c = tex[k, y1, x0]
    a += (tex[k, y0, x1] - a) * u
    c += (tex[k, y1, x1] - c) * u
    return a + (c - a) * v


@njit(cache=True, nogil=True, fastmath=True)
def smp_row(tex, k, x0, dx, y, out):
    """``out[i] = smp(tex, k, x0 + i * dx, y)``: a whole pixel row at a fraction of the price."""
    fy = np.floor(y)
    y0 = int(fy) & TEX_MASK
    y1 = (y0 + 1) & TEX_MASK
    fy = y - fy
    for i in range(len(out)):
        x = x0 + i * dx
        fx = np.floor(x)
        a0 = int(fx) & TEX_MASK
        a1 = (a0 + 1) & TEX_MASK
        fx = x - fx
        a = tex[k, y0, a0] + (tex[k, y0, a1] - tex[k, y0, a0]) * fx
        c = tex[k, y1, a0] + (tex[k, y1, a1] - tex[k, y1, a0]) * fx
        out[i] = a + (c - a) * fy


@njit(cache=True, nogil=True, fastmath=True)
def angle(y, x):
    """``arctan2(y, x)`` to 0.0005 rad, several times faster than the library: enough to orient a texture."""
    ax, ay = abs(x), abs(y)
    a = (ay if ay < ax else ax) / ((ax if ax > ay else ay) + 1e-12)
    s = a * a
    r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a
    if ay > ax:
        r = 0.5 * np.pi - r
    if x < 0.0:
        r = np.pi - r
    return -r if y < 0.0 else r


@njit(cache=True, nogil=True, fastmath=True)
def streak(bank, x, y, theta):
    """Fibre texture along direction ``theta`` (radians) at texel position (x, y)."""
    t = theta * (N_DIR / np.pi)
    k = int(np.floor(t))
    w = t - k
    a = smp(bank, k & (N_DIR - 1), x, y)
    b = smp(bank, (k + 1) & (N_DIR - 1), x, y)
    # the two layers are only partly alike; keep the contrast constant while one hands over to the other
    return (a * (1 - w) + b * w) / np.sqrt(1.0 - 0.9 * w * (1 - w))


@njit(cache=True, nogil=True, fastmath=True)
def sstep(a, b, x):
    """Smooth 0 -> 1 ramp between a and b."""
    t = (x - a) / (b - a)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, fastmath=True)
def smax(a, b, k):
    """Smooth maximum: rounds the crease where two surfaces meet over a width ~k."""
    h = k - abs(a - b)
    m = a if a > b else b
    if h <= 0.0:
        return m
    return m + h * h / (4.0 * k)
