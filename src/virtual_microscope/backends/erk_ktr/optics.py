"""Slim camera optics: PSF + widefield glow, uneven illumination, exposure,
binning gain, camera offset, hot pixels, sensor noise.

Fast (~2 ms per 512x512 frame) and deterministic: same seed -> bit-identical
noise sequence; ``reset()`` restores the sequence for reproducible reruns.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import (
    fast_blur,
    hot_pixels,
    vignette_map,
)

blur = fast_blur

# hot pixels are a property of the camera, shared by every channel
_HOT_SEED = 20260924
_HOT_FRACTION = 1.5e-4


@lru_cache(maxsize=8)
def grime(shape: tuple[int, int]) -> np.ndarray:
    """Relative brightness (mean 1) of the light path itself, fixed to the camera.

    Dust on the lenses far from the image plane gives large pale rings, dust near the sensor
    small dark specks, and nothing is ever lit perfectly evenly.  It stays put when the stage moves.
    """
    h, w = shape
    s = w / 512.0
    rng = np.random.default_rng(1177)
    out = np.zeros(shape, np.float32)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    for n, (lo, hi, depth, rim) in {7: (8.0, 21.0, 0.016, 0.35), 3: (1.3, 2.4, 0.075, 0.6)}.items():
        for _ in range(n):
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(lo, hi) * s
            d = np.hypot((x - cx) * rng.uniform(0.85, 1.15), y - cy) / r
            a = depth * rng.uniform(0.4, 1.0)
            out += a * (rim * np.exp(-((d - 1.18) / 0.16) ** 2) - (1.0 / (1.0 + np.exp(np.minimum(9.0 * (d - 1.0), 50.0)))) * (0.55 + 0.45 * np.minimum(d, 1.0) ** 2))
    blotch = cv2.resize(rng.standard_normal((5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    out += 0.009 * blotch
    return 1.0 + out - out.mean()


def _hot_pixels(shape: tuple[int, int]):
    """(flat indices, amplitude at 50 ms) of the camera's hot pixels."""
    return hot_pixels(
        shape,
        fraction=_HOT_FRACTION,
        seed=_HOT_SEED + shape[0],
        intensity=(12.0, 40.0),
    )


def haze(f: np.ndarray, scale: float, glow: float, glow_um: float = 7.0) -> np.ndarray:
    """Widefield: light from above and below the focal plane surrounds bright structures with a faint
    halo, and crowded regions with a broad glow."""
    near = blur(f, glow_um * scale)
    return f + np.float32(glow) * (near + np.float32(0.9) * blur(near, 5.0 * glow_um * scale))


class Optics:
    """Per-channel optical post-processing applied to a rendered camera frame."""

    def __init__(self, seed: int, psf_sigma: float = 0.8,
                 read_std: float = 2.0, photon_k: float = 0.35,
                 vignette: float = 0.08, vignette_center=(0.0, 0.0),
                 glow: float = 0.0, glow_um: float = 7.0,
                 offset: float = 3.0):
        """
        Args:
            psf_sigma: in-focus PSF, sensor px at 10x (scale 1).
            read_std, photon_k: read noise and shot-noise gain.
            vignette: illumination fall-off at the field corner.
            vignette_center: illumination hotspot offset, as a fraction of
                the half field (x, y); real epi-illumination is rarely
                perfectly centred.
            glow: widefield out-of-focus haze, as a fraction of the
                in-focus signal spread over ``glow_um``.
            offset: camera baseline (ADU), independent of exposure.
        """
        self.psf_sigma = psf_sigma
        self.read_std = read_std
        self.photon_k = photon_k
        self.vignette = vignette
        self.vignette_center = tuple(vignette_center)
        self.glow = glow
        self.glow_um = glow_um
        self.offset = offset
        self._seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """Restore the noise sequence (for deterministic experiment reruns)."""
        self.rng = np.random.default_rng(self._seed)

    def _vignette_map(self, shape: tuple[int, int]) -> np.ndarray:
        return vignette_map(shape, strength=self.vignette, center=self.vignette_center)

    def apply(self, img: np.ndarray, exposure: float = 50.0,
              intensity: float = 1.0, defocus: float = 0.0,
              scale: float = 1.0, binning: int = 1) -> np.ndarray:
        """Rendered uint8 frame -> uint8 frame with optics + noise applied.

        Args:
            exposure: ms; the signal scales linearly (50 ms = nominal).
            intensity: illumination multiplier.
            defocus: extra blur (px) from the Z stage.
            scale: output px per world um; the PSF grows with magnification.
            binning: each output pixel sums ``binning**2`` sensor pixels, so
                the signal (and its shot noise) grows by that factor while
                the read noise is paid once per output pixel. Exposure
                usually has to come down when binning up, as on a real
                8-bit camera.
        """
        f = img.astype(np.float32)

        # PSF blur (+ defocus from the Z stage), in output pixels
        sigma = (self.psf_sigma * scale ** 0.5 + abs(defocus)) / binning
        if sigma > 0.05:
            f = cv2.GaussianBlur(f, (0, 0), sigma)
        if self.glow > 0.0:
            f = haze(f, scale, self.glow, self.glow_um)
        f *= grime(f.shape)

        # exposure / illumination / binning gain and uneven illumination
        f *= (exposure / 50.0) * intensity * (binning * binning)
        f *= self._vignette_map(f.shape)

        # camera: hot pixels (dark current grows with exposure), offset
        idx, amp = _hot_pixels(f.shape)
        f.reshape(-1)[idx] += amp * (exposure / 50.0)
        f += self.offset

        # sensor noise: read noise + photon (shot) noise
        noise = self.rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (self.read_std + self.photon_k * np.sqrt(f))

        return np.clip(f, 0, 255).astype(np.uint8)
