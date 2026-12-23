"""Widefield optics for a specimen of points and thin layers.

The point-spread function is computed from the objective's pupil (scalar
Debye integral with a little spherical aberration, as with a watery mount under
oil). In focus an mRNA is a tight Airy spot; out of focus it opens into the
faint ringed discs that everybody who has done smFISH in widefield knows.
Light is conserved: what the core loses goes to the rings.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from numba import njit
from scipy import fft as sfft
from scipy.special import j0

from virtual_microscope.pipeline.image_utils import fast_blur

# objective -> (numerical aperture, camera blur in px)
# The NAs are effective ones: a mount is never perfectly index matched.
OBJECTIVES = {10: (0.32, 0.60), 20: (0.70, 0.70), 40: (1.05, 0.80), 100: (1.30, 0.95)}
N_MEDIUM = 1.46

Z_STEP = 0.1          # µm between tabulated defocus planes
Z_MAX = 14.0
R_STEP = 0.25         # px between tabulated radii
R_MAX = 110.0         # px


def pixels_per_um(objective: int) -> float:
    return {10: 1.0, 20: 2.0, 40: 4.0, 100: 8.0}.get(int(objective), objective / 10.0)


@dataclass(frozen=True)
class PsfTable:
    """Radial PSF for a range of defocus: ``values[iz, ir]``, in-focus peak = 1."""

    values: np.ndarray     # float32 (nz, nr)
    extent: np.ndarray     # int32 radius (px) that holds ~98 % of the light
    z0: float
    flux: float            # integrated light of a unit spot (px²)


@lru_cache(maxsize=16)
def psf_table(objective: int, wavelength_um: float, mode: str = "widefield") -> PsfTable:
    """Tabulate the PSF of ``objective``. ``mode``: widefield | confocal | sted."""
    na, cam = OBJECTIVES.get(int(objective), OBJECTIVES[40])
    ppu = pixels_per_um(objective)
    k0 = 2 * np.pi / wavelength_um
    rho = (np.arange(220) + 0.5) / 220
    sph = 0.55 * (6 * rho ** 4 - 6 * rho ** 2 + 1) * (na > 0.9)
    axial = k0 * np.sqrt(N_MEDIUM ** 2 - (na * rho) ** 2)
    axial = axial - axial[0]
    r = np.arange(0, R_MAX, R_STEP)
    bessel = j0(k0 * na * np.outer(r / ppu, rho)) * rho
    z = np.arange(-Z_MAX, Z_MAX + 1e-6, Z_STEP)
    field = np.einsum("ij,kj->ik", np.exp(1j * (np.outer(z, axial) + sph)), bessel)
    inten = np.abs(field) ** 2
    ring = r * R_STEP * 2 * np.pi
    ring[0] = np.pi * (R_STEP / 2) ** 2
    inten /= (inten * ring).sum(1, keepdims=True)
    if mode == "confocal":        # pinhole: detection gates the excitation spot
        peak = inten.max()
        inten = inten * (inten / peak) ** 0.9
    elif mode == "sted":          # donut depletion trims the lateral wings
        peak = inten.max()
        inten = inten * (inten / peak) ** 0.9 * np.exp(-(r / (0.09 * ppu)) ** 2)[None]
    inten = _radial_blur(inten, r, cam)
    iz0 = int(np.argmax(inten[:, 0]))
    peak = inten[iz0, 0]
    values = (inten / peak).astype(np.float32)
    cum = np.cumsum(values * ring, axis=1)
    total = cum[:, -1:]
    ext = np.ceil(r[np.argmax(cum >= 0.975 * total, axis=1)]).astype(np.int32) + 1
    ext = np.clip(ext, 3, int(R_MAX) - 2)
    return PsfTable(values, ext, float(z[iz0]), float(total[iz0, 0]))


def _radial_blur(inten: np.ndarray, r: np.ndarray, sigma: float) -> np.ndarray:
    """Blur radial profiles by the pixel / camera response (px)."""
    # exact 2-D Gaussian blur of a radial function through Bessel I0, on a
    # window of radii where the kernel is not negligible
    from scipy.special import ive
    s2 = sigma ** 2
    ring = r * R_STEP
    ring[0] = 0.5 * (R_STEP / 2) ** 2
    kern = np.exp(-(r[:, None] - r[None, :]) ** 2 / (2 * s2)) * ive(0, np.outer(r, r) / s2) / s2
    kern *= ring[None, :]
    kern /= np.maximum(kern.sum(1, keepdims=True), 1e-12)
    return np.einsum("ij,kj->ik", inten, kern)


@njit(cache=True, nogil=True, fastmath=True)
def _splat(img, x, y, z, amp, table, extent, z_lo, z_step, r_step):
    """Add points to ``img`` (px coordinates, z = signed defocus in µm)."""
    h, w = img.shape
    nz, nr = table.shape
    for i in range(x.shape[0]):
        if amp[i] <= 0.0:
            continue
        fz = (z[i] - z_lo) / z_step
        if fz < 0.0:
            fz = 0.0
        if fz > nz - 1.001:
            fz = nz - 1.001
        k = int(fz)
        a = fz - k
        ext = max(extent[k], extent[k + 1])
        # no visible contribution: skip the far wings of dim points
        x0, x1 = max(0, int(x[i]) - ext), min(w - 1, int(x[i]) + ext + 1)
        y0, y1 = max(0, int(y[i]) - ext), min(h - 1, int(y[i]) + ext + 1)
        r2max = float(ext * ext)
        for yy in range(y0, y1 + 1):
            dy2 = (yy - y[i]) ** 2
            for xx in range(x0, x1 + 1):
                r2 = dy2 + (xx - x[i]) ** 2
                if r2 > r2max:
                    continue
                fr = np.sqrt(r2) / r_step
                m = int(fr)
                if m >= nr - 1:
                    continue
                b = fr - m
                v0 = table[k, m] * (1 - b) + table[k, m + 1] * b
                v1 = table[k + 1, m] * (1 - b) + table[k + 1, m + 1] * b
                img[yy, xx] += amp[i] * (v0 * (1 - a) + v1 * a)


def splat_points(shape, x, y, z, amp, psf: PsfTable) -> np.ndarray:
    """Image of point emitters: px positions, defocus ``z`` (µm), in-focus peaks."""
    img = np.zeros(shape, np.float32)
    if len(x) == 0:
        return img
    z = np.clip(z + psf.z0, -Z_MAX, Z_MAX)      # best focus of the table sits at z0
    zi = np.clip((z + Z_MAX) / Z_STEP, 0, len(psf.extent) - 1).astype(int)
    ext = psf.extent[zi]
    m = (x > -ext) & (y > -ext) & (x < shape[1] + ext) & (y < shape[0] + ext) & (amp > 0)
    x, y, z, amp, ext = x[m], y[m], z[m], amp[m], ext[m]
    args = (psf.values, psf.extent, -Z_MAX, Z_STEP, R_STEP)
    far = ext > 26
    near = ~far
    f = np.float32
    if near.any():
        _splat(img, f(x[near]), f(y[near]), f(z[near]), f(amp[near]), *args)
    if far.any():
        # wide discs carry no fine detail: paint them on a 1/4 grid
        q = 4
        small = np.zeros((shape[0] // q + 1, shape[1] // q + 1), np.float32)
        coarse = _coarse_table(psf, q)
        _splat(small, f((x[far] - 1.5) / q), f((y[far] - 1.5) / q), f(z[far]), f(amp[far]), *coarse)
        big = cv2.resize(small, (small.shape[1] * q, small.shape[0] * q), interpolation=cv2.INTER_LINEAR)
        img += big[:shape[0], :shape[1]]
    return img


_COARSE: dict = {}


def _coarse_table(psf: PsfTable, q: int):
    key = (id(psf.values), q)
    if key not in _COARSE:
        ext = (psf.extent + q - 1) // q + 1
        _COARSE[key] = (psf.values, ext.astype(np.int32), -Z_MAX, Z_STEP, R_STEP / q)
    return _COARSE[key]


def defocus_sigma_px(objective: int, dz: float) -> float:
    """Gaussian width (px) equivalent to ``dz`` µm of defocus for thin layers."""
    na = OBJECTIVES.get(int(objective), OBJECTIVES[40])[0]
    slack = 0.25 * N_MEDIUM * 0.55 / na ** 2          # depth of field: no blur yet
    dz = np.hypot(dz, slack) - slack
    spread = abs(dz) * na / np.sqrt(N_MEDIUM ** 2 - na ** 2)
    return 0.5 * spread * pixels_per_um(objective)


def blur_layer(layer: np.ndarray, objective: int, dz: float, base: float = 0.0) -> np.ndarray:
    """Defocus one thin fluorescent layer by ``dz`` µm."""
    return fast_blur(layer, float(np.hypot(base, defocus_sigma_px(objective, dz))))


# ── phase contrast ───────────────────────────────────────────────────────────

@lru_cache(maxsize=16)
def _frequency_grid(n: int, ppu: float):
    f = sfft.fftfreq(n, 1.0 / ppu).astype(np.float32)
    return f[:, None] ** 2 + f[None, :] ** 2


def phase_contrast(phi: np.ndarray, absorb: np.ndarray, objective: int, dz: float,
                   pad: int = 64) -> np.ndarray:
    """Zernike phase contrast of a thin object, background = 1.

    The light that the specimen did not scatter passes the phase ring and is
    dimmed and shifted by a quarter wave. The ring has a finite width, so it
    also catches the lowest spatial frequencies of the object: that is where the
    bright halo and the shade-off inside large cells come from. Defocus is real
    Fresnel propagation, so fringes appear above and below focus.
    """
    lam = 0.55
    na = min(OBJECTIVES.get(int(objective), OBJECTIVES[40])[0], 0.95)
    ppu = pixels_per_um(objective)
    u = np.exp((-1j * phi - absorb)).astype(np.complex64)
    u = np.pad(u, pad, mode="reflect")
    f2 = _frequency_grid(u.shape[0], ppu)
    # ring half-width in cycles/µm: low magnification rings are relatively wider
    fr = {10: 0.016, 20: 0.020, 40: 0.028, 100: 0.028}.get(int(objective), 0.028)
    ring = np.exp(-f2 / (2 * fr ** 2))
    t = 0.42                                 # amplitude transmission of the ring
    transfer = (1 - ring) + ring * t * 1j    # positive contrast: dense = dark
    pupil = np.clip(1.0 + (na * 1.35 / lam - np.sqrt(f2)) * lam / na, 0, 1)
    # light comes in through an annulus: out of focus its many directions no
    # longer register, the more so the wider the cone of the objective
    smear = {10: 0.05, 20: 0.10, 40: 0.16, 100: 0.24}.get(int(objective), 0.15)
    damp = np.exp(-f2 * (smear * dz) ** 2 * (2 * np.pi) ** 2 * 0.5)
    prop = np.exp(-1j * np.pi * (lam / 1.33) * dz * f2)
    out = sfft.ifft2(sfft.fft2(u, workers=1) * (transfer * pupil * damp * prop).astype(np.complex64), workers=1)
    out = out[pad:-pad, pad:-pad]
    camera = OBJECTIVES.get(int(objective), OBJECTIVES[40])[1]
    return fast_blur((np.abs(out) ** 2 / t ** 2).astype(np.float32), 0.85 * camera)
