"""Wave optics for the phase-contrast channel.

A yeast cell is a thick, strongly refracting ball: light is retarded by more than half a
wave in its middle. Filters that paint "dark inside, bright rim" cannot reproduce what
that does, so the picture is computed the way the microscope makes it:

    sample wave -> objective pupil with a phase ring -> camera intensity,

summed over a handful of points on the annular condenser aperture. The halo, the glare
between touching cells, the pale middle of thick cells, the rings around cells above or
below focus and the change of all this with the focus knob are results, not decoration.

The sample is a short stack of thin layers. Scattered waves of the layers are added, each
with the defocus phase of its own height (single scattering, good for a monolayer).
"""

from __future__ import annotations

import cv2
import numpy as np
import scipy.fft as sfft
from numba import njit

LAMBDA = 0.55       # um, green
N_MED = 1.38

# objective: (NA, NA of the phase ring, half width of the ring, intensity transmission of the
# absorbing ring, illumination points)
OBJECTIVES = {
    10: (0.30, 0.17, 0.040, 0.62, 6),
    20: (0.50, 0.29, 0.060, 0.55, 6),
    40: (0.75, 0.40, 0.072, 0.46, 8),
    100: (1.30, 0.60, 0.100, 0.42, 8),
}


def _good_size(n: float) -> int:
    """Smallest even grid of at least ``n`` points that transforms quickly."""
    n = int(np.ceil(n))
    while n % 2 or sfft.next_fast_len(n) != n:
        n += 1
    return n


@njit(cache=True, nogil=True, fastmath=True)
def _spectrum(fr, fi, G, ar, ai, ay, out):
    """out = pupil * sum over layers of F * defocus phase (separable in kx, ky).

    Real and imaginary parts are kept apart: loops written like this use the vector
    units of the processor, complex numbers do not.
    """
    J, K = fr.shape[0], fr.shape[1]
    re, im = np.empty(K, np.float32), np.empty(K, np.float32)
    for iy in range(K):
        re[:] = 0.0
        im[:] = 0.0
        for j in range(J):
            c, s = ay[j, iy, 0], ay[j, iy, 1]
            for ix in range(K):
                pr = ar[j, ix] * c - ai[j, ix] * s
                pi = ar[j, ix] * s + ai[j, ix] * c
                a, b = fr[j, iy, ix], fi[j, iy, ix]
                re[ix] += a * pr - b * pi
                im[ix] += a * pi + b * pr
        for ix in range(K):
            out[iy, ix, 0] = re[ix] * G[iy, ix, 0] - im[ix] * G[iy, ix, 1]
            out[iy, ix, 1] = re[ix] * G[iy, ix, 1] + im[ix] * G[iy, ix, 0]


@njit(cache=True, nogil=True, fastmath=True)
def _add_intensity(e, dre, dim, w, out):
    for iy in range(e.shape[0]):
        r, o = e[iy], out[iy]
        for ix in range(e.shape[1]):
            a, b = r[ix, 0] + dre, r[ix, 1] + dim
            o[ix] += w * (a * a + b * b)


def _pairs(z: np.ndarray) -> np.ndarray:
    """View of a complex64 array as float32 with (real, imaginary) as last axis."""
    return z.view(np.float32).reshape(*z.shape, 2)


class PhaseContrast:
    """Images a stack of sample layers through one objective."""

    def __init__(self, mag: int, n_pix: int, px_per_um: float, points: int | None = None,
                 max_grid: int | None = None):
        na, ring, half, self._t, ns = OBJECTIVES.get(mag, OBJECTIVES[100])
        ns = points or ns
        self.n, self.scale = n_pix, px_per_um
        # the pupil usually covers only part of the sampled band: work on the smaller grid
        need = n_pix * 2.0 * 1.12 * na / LAMBDA / px_per_um
        self.k = min(n_pix, _good_size(max(need, 64)), max_grid or n_pix)
        f = sfft.fftfreq(self.k) * self.k / (n_pix / px_per_um)      # cycles per um
        kx, ky = np.meshgrid(f, f)
        self._f = f
        self._direct = -1j * np.sqrt(self._t)
        self._src, pup = [], []
        for q in range(ns):
            a = 2.0 * np.pi * (q + 0.37) / ns
            sx, sy = ring / LAMBDA * np.cos(a), ring / LAMBDA * np.sin(a)
            rr = np.hypot(kx + sx, ky + sy) * LAMBDA
            p = 1.0 / (1.0 + np.exp((rr - na) / (0.045 * na)))
            p[p < 0.004] = 0.0
            r = np.exp(-(np.abs(rr - ring) / half) ** 4)
            pup.append((p * (1.0 + (self._direct - 1.0) * r)).astype(np.complex64))
            self._src.append((sx, sy))
        self._pupil = _pairs(np.stack(pup))
        self._dz_key, self._ax, self._ay = None, None, None

    def _defocus(self, dz: tuple[float, ...]) -> None:
        """Defocus phase exp(i pi lambda dz (|k + s|^2 - |s|^2) / n) as x and y factors."""
        if dz == self._dz_key:
            return
        c = np.pi * LAMBDA / N_MED * np.asarray(dz)[:, None]
        def factor(shift):
            return _pairs(np.exp(1j * c * (self._f ** 2 + 2.0 * self._f * shift)).astype(np.complex64))

        self._ax = [(a[..., 0].copy(), a[..., 1].copy()) for a in (factor(sx) for sx, _ in self._src)]
        self._ay = [factor(sy) for _, sy in self._src]
        self._dz_key = dz

    def image(self, field: np.ndarray, dz) -> np.ndarray:
        """Relative intensity (empty medium = 1) for layers ``field[j]`` at ``dz[j]`` um defocus."""
        n, k = self.n, self.k
        self._defocus(tuple(round(float(z), 4) for z in dz))
        F = np.empty((len(field), k, k), dtype=np.complex64)
        h = k // 2
        for j, layer in enumerate(field):
            if k == n:
                F[j] = sfft.fft2(layer)
                continue
            r = sfft.fft(layer, axis=1)              # transform rows, drop what the pupil
            r = np.concatenate([r[:, :h], r[:, -h:]], axis=1)  # blocks, then the columns
            r = sfft.fft(r, axis=0, overwrite_x=True)
            F[j, :h], F[j, -h:] = r[:h], r[-h:]
        F *= np.float32((k / n) ** 2)
        fr, fi = F.real.copy(), F.imag.copy()
        out = np.zeros((k, k), dtype=np.float32)
        spec = np.empty((k, k), dtype=np.complex64)
        w = 1.0 / (len(self._src) * self._t)
        for q in range(len(self._src)):
            _spectrum(fr, fi, self._pupil[q], *self._ax[q], self._ay[q], _pairs(spec))
            e = sfft.ifft2(spec, overwrite_x=True)
            _add_intensity(_pairs(e), self._direct.real, self._direct.imag, w, out)
        if k != n:
            # pixel centres of both grids coincide at index 0
            m = np.float32([[k / n, 0, 0], [0, k / n, 0]])
            out = cv2.warpAffine(out, m, (n, n), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
        return out


# ── out-of-focus cells drifting by ───────────────────────────────────────────

SPRITE_N, SPRITE_PX = 112, 2.0          # pixels, pixels per um
SPRITE_Z = np.concatenate([[1.5, 2.0, 2.5, 3.0, 3.5], np.geomspace(4.0, 60.0, 34)])


def ghost_stack(mag: int) -> np.ndarray:
    """Relative intensity - 1 of a round cell far from focus, one image per SPRITE_Z height."""
    pc = PhaseContrast(mag if mag > 10 else 20, SPRITE_N, SPRITE_PX, points=96)
    c = (np.arange(SPRITE_N) - SPRITE_N / 2 + 0.0) / SPRITE_PX
    d2 = c[None] ** 2 + c[:, None] ** 2
    phi = 2.0 * np.pi / LAMBDA * 0.045 * 2.0 * np.sqrt(np.maximum(2.5 ** 2 - d2, 0.0))
    u = (np.exp(1j * phi) - 1.0).astype(np.complex64)
    win = np.clip((SPRITE_N / 2 / SPRITE_PX - np.sqrt(d2)) / 8.0, 0.0, 1.0)
    win = win * win * (3 - 2 * win)
    out = np.empty((len(SPRITE_Z), SPRITE_N, SPRITE_N), dtype=np.float32)
    for i, z in enumerate(SPRITE_Z):
        im = pc.image(u[None].copy(), [-z]) - 1.0
        im = cv2.GaussianBlur(im, (0, 0), (0.5 if mag > 10 else 1.2) + 0.05 * z)
        out[i] = im * win
    return out


@njit(cache=True, nogil=True)
def add_ghost(img, stack, zs, x, y, scale, z, amp):
    """Multiply one defocused cell onto the picture (x, y in pixels, z above focus)."""
    H, W = img.shape
    n = stack.shape[1]
    j = 0
    while j < len(zs) - 2 and z > zs[j + 1]:
        j += 1
    f = min(1.0, max(0.0, (z - zs[j]) / (zs[j + 1] - zs[j])))
    R = 0.5 * n * scale / SPRITE_PX
    for iy in range(max(0, int(y - R)), min(H, int(y + R) + 1)):
        v = (iy + 0.5 - y) / scale * SPRITE_PX + 0.5 * n
        for ix in range(max(0, int(x - R)), min(W, int(x + R) + 1)):
            u = (ix + 0.5 - x) / scale * SPRITE_PX + 0.5 * n
            if u < 0 or v < 0 or u >= n - 1 or v >= n - 1:
                continue
            i0, j0 = int(u), int(v)
            a, b = u - i0, v - j0
            p = ((stack[j, j0, i0] * (1 - a) + stack[j, j0, i0 + 1] * a) * (1 - b)
                 + (stack[j, j0 + 1, i0] * (1 - a) + stack[j, j0 + 1, i0 + 1] * a) * b)
            q = ((stack[j + 1, j0, i0] * (1 - a) + stack[j + 1, j0, i0 + 1] * a) * (1 - b)
                 + (stack[j + 1, j0 + 1, i0] * (1 - a) + stack[j + 1, j0 + 1, i0 + 1] * a) * b)
            img[iy, ix] *= 1.0 + amp * (p * (1 - f) + q * f)
