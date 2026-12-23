"""Wave optics for rod-shaped cells: one lens model for phase contrast and fluorescence.

A bacterium is a thin glassy rod, about one wavelength wide. Its dark body, the bright
halo, the glare in the clefts of a colony and the rings around a swimmer that is above
the focal plane are all diffraction. Painting them never looks right, so they are
computed: the specimen is cut into a few thin sheets, and every sheet passes the
objective with the defocus of its own height.

*Phase contrast.* Averaged over the ring-shaped condenser aperture, the objective acts on
the scattered wave as a filter that depends only on spatial frequency and defocus. One
filter per sheet and one inverse transform per picture are enough. The interference term
is exact this way; the (small) square of the scattered wave is taken from its mean.

*Fluorescence.* The same pupil gives the incoherent transfer function of each sheet, so a
cell out of focus turns into haze instead of being blurred by a Gaussian.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as sfft
from numba import njit

LAMBDA = 0.55               # µm, green light for phase contrast
N_MEDIUM = 1.335
INDEX_STEP = 0.050          # refractive index of cytoplasm above the medium
PHASE_PER_UM = 2.0 * np.pi / LAMBDA * INDEX_STEP
_ABSORB = 0.045             # light lost by scattering, relative to the phase delay

# objective: (NA, NA of the phase ring, its half width, transmission of the ring)
_LENSES = {
    10: (0.30, 0.12, 0.030, 0.50),
    20: (0.50, 0.22, 0.045, 0.42),
    40: (0.75, 0.36, 0.060, 0.36),
    100: (1.30, 0.62, 0.085, 0.34),
}
# Heights of the sheets relative to the focal plane, µm: dense where the lens can tell
# them apart. A cell between two sheets is shared by both.
_SHEETS = {
    10: (0, 7, 16, 30, 50),
    20: (0, 2.8, 6.5, 13, 26, 50),
    40: (0, 1.2, 2.6, 4.6, 8, 14, 26, 50),
    100: (0, 0.7, 1.5, 2.5, 3.9, 6.0, 9.5, 16, 28, 50),
}


def _lens(mag: int):
    return _LENSES.get(int(mag), _LENSES[100])


def sheet_heights(mag: int) -> np.ndarray:
    up = np.asarray(_SHEETS.get(int(mag), _SHEETS[100]), dtype=np.float64)
    return np.concatenate([-up[:0:-1], up])


@njit(cache=True, nogil=True, fastmath=True)
def _accumulate(f, kr, ki, e):
    """e += f * k (complex; written out so that the compiler can vectorise it)."""
    for y in range(f.shape[0]):
        a, c, d, o = f[y], kr[y], ki[y], e[y]
        for x in range(a.shape[0]):
            p, q = a[x].real, a[x].imag
            o[x] += complex(p * c[x] - q * d[x], p * d[x] + q * c[x])


@njit(cache=True, nogil=True, fastmath=True)
def _accumulate_real(f, kr, ki, a, b):
    """a += f * kr, b += f * ki on the half plane of a real transform."""
    for y in range(f.shape[0]):
        o, c, d, p, q = f[y], kr[y], ki[y], a[y], b[y]
        for x in range(o.shape[0]):
            p[x] += o[x] * c[x]
            q[x] += o[x] * d[x]


@njit(cache=True, nogil=True, fastmath=True)
def _add_weak(e, a, b, s):
    """e += (i - s) * (a + i b)."""
    for y in range(e.shape[0]):
        o, p, q = e[y], a[y], b[y]
        for x in range(o.shape[0]):
            o[x] += complex(-q[x] - s * p[x], p[x] - s * q[x])


@njit(cache=True, nogil=True, fastmath=True)
def _wave_from_thickness(t, absorb, out):
    """Wave scattered by a sheet, exp(i phase) - 1, from its thickness in µm."""
    for y in range(t.shape[0]):
        a, o = t[y], out[y]
        for x in range(a.shape[0]):
            p = a[x] * np.float32(PHASE_PER_UM)
            if p == 0.0:
                o[x] = 0.0
                continue
            q = p * p
            # sine and cosine to third order; the phase stays below about 1.5
            o[x] = complex(-0.5 * q * (1.0 - q * 0.0833333) - absorb * p,
                           p * (1.0 - q * 0.1666667))


@njit(cache=True, nogil=True, fastmath=True)
def _intensity(e, ar, ai, out):
    n = 1.0 / (ar * ar + ai * ai)
    for y in range(e.shape[0]):
        r, o = e[y], out[y]
        for x in range(r.shape[0]):
            a, b = ar + r[x].real, ai + r[x].imag
            o[x] = (a * a + b * b) * n


class Lens:
    """Images sheets of the specimen through one objective onto ``shape`` pixels."""

    def __init__(self, mag: int, shape: tuple[int, int], px_per_um: float):
        self.mag, self.shape, self.scale = int(mag), tuple(shape), float(px_per_um)
        self.heights = sheet_heights(mag)
        self.na, self.ring, self.half, trans = _lens(mag)
        # Direct light: dimmed and advanced by a quarter wave in the ring (dark contrast)
        self.direct = complex(np.sqrt(trans) * np.exp(-0.5j * np.pi))
        self._wave: dict[int, tuple] = {}
        self._otf: dict[tuple, np.ndarray] = {}

    def _freq(self, real: bool) -> np.ndarray:
        h, w = self.shape
        fy = np.fft.fftfreq(h) * self.scale
        fx = np.fft.rfftfreq(w) * self.scale if real else np.fft.fftfreq(w) * self.scale
        return np.hypot(fy[:, None], fx[None, :])

    # ── phase contrast ──

    def _wave_kernel(self, j: int):
        """Ring-averaged coherent transfer for sheet ``j``, as (real, imaginary)."""
        if j not in self._wave:
            z = float(self.heights[j])
            k = np.linspace(0.0, 1.02 * (self.na + self.ring + 2 * self.half), 700)[:, None, None]
            ang = (np.arange(180) + 0.5) * np.pi / 180.0              # symmetric: half a turn
            s = self.ring + self.half * np.array([-0.75, -0.25, 0.25, 0.75])
            r2 = k ** 2 + s[None, None, :] ** 2 + 2.0 * k * s[None, None, :] * np.cos(ang)[None, :, None]
            r = np.sqrt(np.maximum(r2, 0.0))
            pupil = 1.0 / (1.0 + np.exp((r - self.na) / (0.03 * self.na)))
            inside = np.exp(-(np.abs(r - self.ring) / (1.25 * self.half)) ** 6)
            wave = np.exp(1j * np.pi * z / (LAMBDA * N_MEDIUM) * (r2 - s[None, None, :] ** 2))
            f = (pupil * (1.0 + (self.direct - 1.0) * inside) * wave).mean(axis=(1, 2))
            f[-1] = 0.0
            q = self._freq(real=False) * LAMBDA
            self._wave[j] = (np.interp(q, k[:, 0, 0], f.real, right=0.0).astype(np.float32),
                             np.interp(q, k[:, 0, 0], f.imag, right=0.0).astype(np.float32))
        return self._wave[j]

    def phase_image(self, sheets: np.ndarray, which) -> np.ndarray:
        """Intensity relative to empty medium of ``sheets[i]`` (thickness, µm) at height ``which[i]``."""
        w = self.shape[1]
        half = w // 2 + 1
        full = np.zeros(self.shape, np.complex64)
        weak_a = weak_b = None
        middle = len(self.heights) // 2
        for sheet, j in zip(sheets, which):
            kr, ki = self._wave_kernel(int(j))
            if abs(int(j) - middle) <= 2:
                u = np.empty(self.shape, np.complex64)
                _wave_from_thickness(sheet, np.float32(_ABSORB), u)
                _accumulate(sfft.fft2(u, overwrite_x=True), kr, ki, full)
                continue
            # Out of focus the wave is faint everywhere: its square can be left out, and a
            # transform of real numbers does the job
            if weak_a is None:
                weak_a = np.zeros((self.shape[0], half), np.complex64)
                weak_b = np.zeros_like(weak_a)
            _accumulate_real(sfft.rfft2(sheet), kr[:, :half], ki[:, :half], weak_a, weak_b)
        e = sfft.ifft2(full, overwrite_x=True)
        if weak_a is not None:
            a = sfft.irfft2(weak_a, s=self.shape, overwrite_x=True)
            b = sfft.irfft2(weak_b, s=self.shape, overwrite_x=True)
            a *= np.float32(PHASE_PER_UM)
            b *= np.float32(PHASE_PER_UM)
            _add_weak(e, a, b, np.float32(_ABSORB))
        out = np.empty(self.shape, np.float32)
        _intensity(e, np.float32(self.direct.real), np.float32(self.direct.imag), out)
        return out

    # ── fluorescence ──

    def _otf_kernel(self, j: int, wavelength: float) -> np.ndarray:
        """Incoherent transfer function for light from sheet ``j``; 1 at frequency zero."""
        key = (j, wavelength)
        if key not in self._otf:
            z = abs(float(self.heights[j]))
            cut = self.na / wavelength
            # Grid wide enough for the light cone at this defocus
            reach = 2.2 * z * np.tan(np.arcsin(min(self.na / 1.515, 0.95))) + 12.0 / cut
            n = 256
            while n / (4.4 * cut) < reach and n < 1024:
                n *= 2
            f = np.fft.fftfreq(n) * 4.4 * cut
            r = np.hypot(f[:, None], f[None, :]) / cut
            pupil = np.clip((1.0 - r) / 0.04 + 0.5, 0.0, 1.0)
            path = np.sqrt(np.maximum((1.515 / wavelength) ** 2 - (r * cut) ** 2, 0.0))
            psf = np.abs(np.fft.ifft2(pupil * np.exp(2j * np.pi * z * path))) ** 2
            otf = np.fft.fft2(psf).real
            otf /= otf[0, 0]
            radial = otf[0, : n // 2]
            q = self._freq(real=True)
            self._otf[key] = np.interp(q, f[: n // 2], radial, right=0.0).astype(np.float32)
        return self._otf[key]

    def fluorescence_image(self, sheets: np.ndarray, which, wavelength: float) -> np.ndarray:
        """Light collected from ``sheets[i]`` (thickness x concentration) at height ``which[i]``."""
        total = None
        for sheet, j in zip(sheets, which):
            f = sfft.rfft2(sheet)
            f *= self._otf_kernel(int(j), wavelength)
            total = f if total is None else total + f
        if total is None:
            return np.zeros(self.shape, np.float32)
        return np.maximum(sfft.irfft2(total, s=self.shape, overwrite_x=True), 0.0).astype(np.float32)
