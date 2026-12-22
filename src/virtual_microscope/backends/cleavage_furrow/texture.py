"""Evolving cytoplasmic texture and the slow undulation of cell borders."""

from __future__ import annotations

import math

import cv2
import numpy as np

TILE_WORLD = 128              # side of the periodic texture tile (world px)
TILE_RES = 3                  # its resolution (px per world px)
PERIODS = 17.0, 52.0          # life of a fine / coarse pattern (steps)
N_KEYS = 3

_TILES: tuple[np.ndarray, np.ndarray] | None = None
_WARPS: np.ndarray | None = None


def _smooth_noise(rng: np.random.Generator, n: int, sigma: float) -> np.ndarray:
    """Periodic Gaussian noise of correlation length ``sigma`` (px), zero mean, unit variance."""
    k = np.fft.fftfreq(n)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    f = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-2.0 * (np.pi * sigma) ** 2 * k2)
    t = np.real(np.fft.ifft2(f))
    return (t - t.mean()) / t.std()


def cytoplasm_tiles() -> tuple[np.ndarray, np.ndarray]:
    """Cached (fine, coarse) tiles.

    The fine tile is a crowd of small bodies of very unequal strength on a weak reticulum,
    which is what the endomembranes look like at the resolution limit; Gaussian noise alone
    reads as orange peel.
    """
    global _TILES
    if _TILES is None:
        rng = np.random.default_rng(20261101)
        n = TILE_WORLD * TILE_RES
        dots = np.zeros((n, n))
        for density, sigma, spread in ((0.055, 0.95, 0.75), (0.012, 1.6, 0.6)):
            m = int(density * n * n / 2.0)
            layer = np.zeros((n, n))
            np.add.at(layer, (rng.integers(0, n, m), rng.integers(0, n, m)), rng.lognormal(0.0, spread, m))
            pad = 12
            layer = cv2.GaussianBlur(np.pad(layer, pad, mode="wrap"), (0, 0), sigma)[pad:-pad, pad:-pad]
            dots += (layer - layer.mean()) / layer.std() * (1.0 if sigma < 1.2 else 0.8)
        net = -np.abs(_smooth_noise(rng, n, 2.1))        # thin bright lines where the noise crosses zero
        fine = dots + 0.55 * (net - net.mean()) / net.std()
        coarse = _smooth_noise(rng, n, 4.4) + 0.75 * _smooth_noise(rng, n, 9.5)
        _TILES = tuple(((t - t.mean()) / t.std()).astype(np.float32) for t in (fine, coarse))
    return _TILES


def warp_tiles() -> np.ndarray:
    """Four periodic 256-px displacement maps (world px) for organic cell borders."""
    global _WARPS
    if _WARPS is None:
        rng = np.random.default_rng(20260603)
        _WARPS = np.stack([
            2.6 * _smooth_noise(rng, 256, 9.0) + 0.7 * _smooth_noise(rng, 256, 3.2) + 0.18 * _smooth_noise(rng, 256, 1.3)
            for _ in range(4)
        ]).astype(np.float32)
    return _WARPS


class Churn:
    """Texture that is renewed in place, as in a crowded, actively stirred cytoplasm.

    Three randomly shifted copies of the tile fade in and out one after the other
    (``sin`` windows whose squares add up to one, so contrast stays constant).  The pattern
    is a function of time only: it does not depend on the step size, and rendering cannot
    advance it.
    """

    def __init__(self, seed: int):
        self.tiles = cytoplasm_tiles()
        self.seed = int(seed)
        self.time = 0.0
        self._keys: dict = {}
        self._cache: dict = {}

    def step(self, dt: float) -> None:
        self.time += float(dt)

    def _key(self, layer: int, k: int, number: int) -> np.ndarray:
        """The ``number``-th pattern shown by window ``k``."""
        cached = self._keys.get((layer, k))
        if cached is None or cached[0] != number:
            rng = np.random.default_rng((self.seed & 0x7FFFFFFF, layer, k, number))
            dy, dx = rng.integers(0, self.tiles[layer].shape[0], 2)
            t = np.roll(self.tiles[layer], (int(dy), int(dx)), (0, 1))
            if rng.random() < 0.5:
                t = t[::-1]
            cached = (number, np.ascontiguousarray(t.T if rng.random() < 0.5 else t))
            self._keys[(layer, k)] = cached
        return cached[1]

    def at(self, scale: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Current ``(fine, coarse)`` tiles and their resolution (px per world px)."""
        res = min(float(TILE_RES), max(1.0, round(float(scale))))
        key = (self.time, res)
        if self._cache.get("key") == key:
            return self._cache["out"]
        out = []
        for layer, period in enumerate(PERIODS):
            acc = None
            for k in range(N_KEYS):
                u = self.time / period + k / N_KEYS
                w = math.sqrt(2.0 / N_KEYS) * math.sin(math.pi * (u - math.floor(u)))
                t = self._key(layer, k, int(math.floor(u)))
                acc = t * np.float32(w) if acc is None else cv2.scaleAdd(t, w, acc)
            if res != TILE_RES:
                n = int(TILE_WORLD * res)
                acc = cv2.resize(acc, (n, n), interpolation=cv2.INTER_AREA)
            out.append(acc)
        self._cache = {"key": key, "out": (out[0], out[1], res)}
        return self._cache["out"]

    def still(self, scale: float) -> tuple[np.ndarray, np.ndarray, float]:
        """The unchanging tiles at the resolution of :meth:`at`."""
        res = min(float(TILE_RES), max(1.0, round(float(scale))))
        if res == TILE_RES:
            return self.tiles[0], self.tiles[1], res
        if ("still", res) not in self._keys:
            n = int(TILE_WORLD * res)
            self._keys["still", res] = tuple(cv2.resize(t, (n, n), interpolation=cv2.INTER_AREA) for t in self.tiles)
        a, b = self._keys["still", res]
        return a, b, res
