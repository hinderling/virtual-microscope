"""Optics of a single-molecule TIRF rig: point spread functions, laser illumination, sCMOS camera.

Everything in this module belongs to the *microscope*, not to the sample: it stays fixed on the
camera when the stage moves and never changes with simulated time.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.special import ive, j0

N_OIL = 1.515

# Objective -> (numerical aperture, evanescent penetration depth in µm; 0 = no total reflection).
# Total internal reflection at the glass/water interface needs NA > 1.33. The 40x/1.35 oil lens
# only just gets there (deep, leaky field); 10x and 20x cannot, their "TIRF" beam simply passes
# through the cell as oblique epi-illumination.
OBJECTIVES = {
    10: (0.30, 0.0),
    20: (0.75, 0.0),
    40: (1.35, 0.30),
    100: (1.49, 0.12),
}


class PSF:
    """Radially symmetric emission PSF sampled over defocus and radius (both in lookup tables).

    Scalar diffraction integral, averaged over the GFP emission band, with a little spherical
    aberration so that rings look different above and below focus (as on every real microscope).
    Each defocus plane carries the same total energy: defocused molecules become dim and wide.
    """

    DZ = 0.1       # µm between defocus planes
    Z_MAX = 6.0    # µm
    DR = 0.2       # camera px between radius samples
    R_MAX = 60.0   # camera px

    def __init__(self, na: float, um_per_px: float):
        r = np.arange(0.0, self.R_MAX, self.DR)
        z = np.arange(-self.Z_MAX, self.Z_MAX + 1e-6, self.DZ)
        rho = (np.arange(72) + 0.5) / 72.0
        amp = np.zeros((len(z), len(r)))
        for lam, weight in ((0.500, 0.3), (0.520, 0.4), (0.545, 0.3)):
            k = 2.0 * np.pi / lam
            pupil = np.sqrt(np.maximum(N_OIL**2 - (na * rho) ** 2, 0.0))
            # Cap the axial phase of marginal rays: beyond NA 1.33 light does not propagate in water.
            sph = 0.9 * (6 * rho**4 - 6 * rho**2 + 1) * (na / 1.49) ** 4
            phase = k * np.outer(z, pupil - pupil[0]) + sph
            field = np.exp(1j * phase) * rho / len(rho)
            bess = j0(k * na * np.outer(r * um_per_px, rho))
            amp += weight * np.abs(np.einsum("zp,rp->zr", field, bess)) ** 2
        # Blur by the camera pixel and by everything a real lens adds (dipole wobble, residual
        # aberration): exact radial convolution with a Gaussian.
        s2 = 0.33**2 + (0.062 / um_per_px) ** 2
        rr = r[:, None] * r[None, :] / s2
        kern = (r * self.DR / s2)[None, :] * np.exp(-((r[:, None] - r[None, :]) ** 2) / (2 * s2)) * ive(0, rr)
        kern /= kern.sum(axis=1, keepdims=True)
        lut = np.einsum("rs,zs->zr", kern, amp)
        lut /= (lut * r * 2 * np.pi * self.DR).sum(axis=1, keepdims=True)
        self.lut = np.maximum(lut, 0.0).astype(np.float32)
        # Radius at which each plane may be cut without a visible step.
        cut = np.empty(len(z))
        for i, row in enumerate(self.lut):
            cut[i] = r[np.flatnonzero(row > 0.0025 * row.max())[-1]] + 1.0
        self.cut = np.minimum(cut, self.R_MAX - 1.0).astype(np.float32)
        core = self.lut[len(z) // 2]
        self.sigma_px = float(np.sqrt((1.0 / (2 * np.pi * core[0]))))


def illumination_map(tirf: bool, objective: int, h: int, w: int, seed: int) -> np.ndarray:
    """Relative laser intensity over the camera chip.

    Laser light is coherent: every dust grain and every glass surface in the beam leaves its own
    fringes and rings. TIRF adds a tighter, off-centre Gaussian beam. Mean over the field is ~1.
    """
    rng = np.random.default_rng([seed, 71, int(tirf)])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / (w * 0.5)
    yn = (yy - h * 0.5) / (h * 0.5)
    cx, cy = rng.uniform(-0.2, 0.2, 2)
    ell = rng.uniform(0.86, 1.16)
    phi = rng.uniform(0, np.pi)
    u = (xn - cx) * np.cos(phi) + (yn - cy) * np.sin(phi)
    v = -(xn - cx) * np.sin(phi) + (yn - cy) * np.cos(phi)
    r2 = (u * ell) ** 2 + (v / ell) ** 2
    beam = np.exp(-(0.62 if tirf else 0.2) * r2)
    k_fr = 1.0 if tirf else 0.35
    fringes = np.ones_like(beam)
    # Two sets of slightly bent interference fringes that share a rough direction.
    base = rng.uniform(0, np.pi)
    for amp, period in ((0.040, rng.uniform(38, 60)), (0.028, rng.uniform(90, 150)), (0.016, rng.uniform(17, 24))):
        a = base + rng.normal(0, 0.35)
        bend = rng.uniform(-0.22, 0.22)
        t = (xn * np.cos(a) + yn * np.sin(a)) + bend * (-xn * np.sin(a) + yn * np.cos(a)) ** 2
        local = np.exp(-((xn - rng.uniform(-0.6, 0.6)) ** 2 + (yn - rng.uniform(-0.6, 0.6)) ** 2) / 0.9)
        fringes += k_fr * amp * (0.35 + 0.65 * local) * np.sin(2 * np.pi * t * (w * 0.5) / period + rng.uniform(0, 6.28))
    # Diffraction rings of dust in the laser path.
    for _ in range(3):
        qx, qy = rng.uniform(-0.95, 0.95, 2)
        rad = np.hypot(xn - qx, yn - qy) * w * 0.5
        scale = rng.uniform(260, 620)
        env = np.exp(-(rad / rng.uniform(26, 58)) ** 2)
        fringes += k_fr * rng.uniform(0.04, 0.085) * env * np.cos(rad**2 / scale + rng.uniform(0, 6.28))
    # Out-of-focus dust on the camera window / filters: faint soft shadows, in every channel.
    dust = np.random.default_rng([seed, 73])
    shade = np.ones_like(beam)
    for _ in range(4):
        qx, qy = dust.uniform(0, w), dust.uniform(0, h)
        rd = np.sqrt((xx - qx) ** 2 + ((yy - qy) * dust.uniform(0.85, 1.15)) ** 2)
        rad0 = dust.uniform(9, 20)
        disc = 1.0 / (1.0 + np.exp((rd - rad0) / 2.2))
        core = np.exp(-(rd / (0.45 * rad0)) ** 2)
        shade -= dust.uniform(0.03, 0.075) * (disc - 0.45 * core)
    out = beam * np.maximum(fringes, 0.2) * shade
    return (out * (1.18 if tirf else 1.06)).astype(np.float32)


class Camera:
    """sCMOS chip: offset, fixed pattern, a few hot and noisy pixels, shot and read noise."""

    OFFSET = 10.0      # counts
    READ_SD = 2.1      # counts
    GAIN = 0.62        # counts of variance per count of signal (photon shot noise)

    def __init__(self, shape: tuple[int, int], seed: int):
        rng = np.random.default_rng([seed, 79])
        h, w = shape
        self.offset = (
            self.OFFSET
            + rng.normal(0, 0.55, shape)
            + rng.normal(0, 0.30, (1, w))
            + rng.normal(0, 0.16, (h, 1))
        ).astype(np.float32)
        # Each sCMOS pixel has its own amplifier: read noise is not uniform, a few pixels are noisy.
        read = self.READ_SD * np.exp(rng.normal(0, 0.14, shape))
        noisy = rng.choice(h * w, max(1, h * w // 2600), replace=False)
        read.reshape(-1)[noisy] *= rng.uniform(1.8, 3.6, len(noisy))
        self.read_var = (read**2).astype(np.float32)
        n_hot = max(1, h * w // 14000)
        self.hot = rng.choice(h * w, n_hot, replace=False)
        self.hot_rate = (rng.exponential(9.0, n_hot) + 3.0).astype(np.float32)

    def read_out(self, signal: np.ndarray | None, exposure_ms: float, rng: np.random.Generator) -> np.ndarray:
        """Turn expected counts into one noisy 8-bit frame."""
        noise = rng.standard_normal(self.offset.shape, dtype=np.float32)
        return _read_out(
            self.offset if signal is None else signal, signal is None, self.offset, self.read_var,
            np.float32(self.GAIN), self.hot, self.hot_rate * np.float32(exposure_ms / 50.0), noise,
        )


@njit(cache=True, nogil=True)
def _read_out(signal, dark, offset, read_var, gain, hot, hot_amp, noise):
    h, w = offset.shape
    out = np.empty((h, w), np.uint8)
    for i in range(h):
        for j in range(w):
            s = np.float32(0.0) if dark else max(signal[i, j], np.float32(0.0))
            z = noise[i, j]
            sd = np.sqrt(read_var[i, j] + gain * s)
            # Few photons per pixel: the noise is slightly skewed towards bright outliers.
            v = offset[i, j] + s + sd * (z + np.float32(0.07) * (z * z - np.float32(1.0)))
            # Gentle shoulder below full well instead of a hard clip.
            if v > 225.0:
                v = np.float32(225.0) + np.float32(30.0) * (np.float32(1.0) - np.exp(-(v - np.float32(225.0)) / np.float32(45.0)))
            out[i, j] = 0 if v < 0.0 else (255 if v > 255.0 else int(v + np.float32(0.5)))
    for n in range(len(hot)):
        i, j = hot[n] // w, hot[n] % w
        out[i, j] = min(255.0, out[i, j] + hot_amp[n])
    return out
