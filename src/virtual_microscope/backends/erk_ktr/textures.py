"""Random textures of the cell interior and random functions of time.

Rendering must not advance the biology, so whatever moves inside a cell is a fixed function of
simulated time: organelles perform caged Brownian motion (:func:`jiggle`), the grain of the
cytosol is a slowly rotating mixture of tiles, and the web of mitochondria and vesicles is warped
and renewed piece by piece instead of sliding along with the cell like a sticker.
"""
from __future__ import annotations

import cv2
import numpy as np
from numba import njit

_WALK = np.random.default_rng(90125).standard_normal(1 << 16).astype(np.float32)
# Brownian motion in a soft cage: (time scale in s, amplitude in um)
JIGGLE = ((0.35, 0.05), (1.1, 0.10), (3.8, 0.24), (15.0, 0.60))


@njit(cache=True, nogil=True)
def _wander(key, t, tau, amp, walk, out):
    """Add ``amp`` times a smooth random function of ``t`` for every ``key``."""
    for n in range(key.size):
        k0 = key[n]
        x = t / tau + (k0 % 997) / 997.0
        k = int(np.floor(x))
        f = x - k
        f = f * f * f * (f * (6.0 * f - 15.0) + 10.0)
        a, b = walk[(k0 * 7919 + k * 104729) & 0xFFFF], walk[(k0 * 7919 + (k + 1) * 104729) & 0xFFFF]
        out[n] += amp * (a * (1.0 - f) + b * f) / np.sqrt((1.0 - f) ** 2 + f * f)


def wander(key: np.ndarray, t: float, tau: float) -> np.ndarray:
    """Smooth unit-variance random function of ``t`` for every integer ``key``."""
    key = np.asarray(key, dtype=np.int64)
    out = np.zeros(key.size)
    _wander(key.ravel(), float(t), float(tau), 1.0, _WALK, out)
    return out.reshape(key.shape)


def jiggle(key: np.ndarray, t: float) -> np.ndarray:
    """(..., 2) displacement in um."""
    flat = key.ravel()
    out = np.zeros((2, flat.size))
    for n, (tau, amp) in enumerate(JIGGLE):
        for axis, shift in enumerate((17, 5003)):
            _wander(flat + 131 * n + shift, float(t), tau, amp, _WALK, out[axis])
    return np.stack([out[0].reshape(key.shape), out[1].reshape(key.shape)], -1)


def _organelle_web(n: int, res: float, rng: np.random.Generator) -> np.ndarray:
    """Periodic picture of mitochondria (bent threads), vesicles and granules, all over the place."""
    img = np.zeros((n, n), np.float32)

    def stamp(draw, x, y, reach):
        """Draw at (x, y), and again where it crosses the border of the tile."""
        for ox in ((0,) if reach < x < n - reach else (-n, 0, n)):
            for oy in ((0,) if reach < y < n - reach else (-n, 0, n)):
                draw(np.array([ox, oy]))

    area = (n / res) ** 2
    layer = np.zeros((n, n), np.uint8)
    for density, width, gray in ((0.055, 0.42, 150), (0.035, 0.30, 95)):      # threads per um^2
        for _ in range(int(area * density)):
            m, step = int(rng.integers(5, 14)), 0.42
            turn = np.cumsum(rng.normal(0.0, 0.30, m)) + rng.uniform(0, 2 * np.pi)
            xy = np.cumsum(np.column_stack([np.cos(turn), np.sin(turn)]) * step * res, axis=0) + rng.uniform(0, n, 2)
            g = int(gray * rng.uniform(0.5, 1.2))
            w = max(1, int(round(width * res * rng.uniform(0.7, 1.3))))
            stamp(lambda o: cv2.polylines(layer, [np.rint((xy + o) * 16).astype(np.int32)], False, g, w, cv2.LINE_AA, 4),
                  *xy.mean(axis=0), 8 * res)
    img += layer.astype(np.float32) / 150.0
    layer[:] = 0
    for _ in range(int(area * 0.22)):                                           # granules
        xy, r = rng.uniform(0, n, 2), res * (0.12 + rng.gamma(1.6, 0.09))
        g = int(255 * rng.uniform(0.25, 0.9))
        stamp(lambda o: cv2.circle(layer, tuple(np.rint((xy + o) * 16).astype(int).tolist()), int(r * 16), g, -1, cv2.LINE_AA, 4),
              *xy, 2 * res)
    img += layer.astype(np.float32) / 170.0
    img = cv2.GaussianBlur(np.pad(img, 16, mode="wrap"), (0, 0), 0.10 * res)[16:-16, 16:-16]
    # clumped: organelles come in groups
    k = np.fft.fftfreq(n) * res
    lump = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-2.0 * (np.pi * 2.6) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2)))
    lump = np.real(lump).astype(np.float32)
    img *= np.clip(1.0 + 0.55 * lump / lump.std(), 0.1, 2.4)
    return ((img - img.mean()) / img.std()).astype(np.float32)


class Tiles:
    """Periodic texture tiles, resampled to the magnification in use."""

    WORLD = 96.0                # um
    RES = 4.0                   # px per um of the noise tiles
    WEB_RES = 8.0
    TAU = 1.6, 7.0              # s: fine grain is renewed faster than coarse
    WEB_LIFE = 26.0             # s: turnover of the organelle web

    def __init__(self):
        n = int(self.WORLD * self.RES)
        rng = np.random.default_rng(4242)
        k = np.fft.fftfreq(n) * self.RES
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        def tile(sigma, k2=k2):
            spec = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-2.0 * (np.pi * sigma) ** 2 * k2)
            t = np.real(np.fft.ifft2(spec))
            return ((t - t.mean()) / t.std()).astype(np.float32)

        self.fine = [tile(0.28) for _ in range(4)]
        self.coarse = [tile(1.3) for _ in range(4)]
        self.chromatin = 0.70 * tile(0.34) + 0.75 * tile(0.95)
        # ridges running along the edge: long in x (arc length), narrow in y (depth)
        self.ridges = tile(1.0, (k[None, :] * 1.05) ** 2 + (k[:, None] * 0.36) ** 2)
        # stains and unevenness of the plastic, fixed to the sample
        self.film = 0.6 * tile(1.6) + 0.8 * tile(5.0) + 0.35 * tile(0.5)
        self.web = _organelle_web(int(self.WORLD * self.WEB_RES), self.WEB_RES, rng)
        self._cache: dict = {}
        self._now: tuple | None = None

    def _resample(self, tile, scale):
        """A tile of ``size(scale)`` px whose first row and column are repeated at the end, for the interpolation."""
        n = max(16, int(round(self.WORLD * scale)))
        if n != tile.shape[0]:
            tile = cv2.resize(tile, (n, n), interpolation=cv2.INTER_AREA if n < tile.shape[0] else cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(tile, 0, 1, 0, 1, cv2.BORDER_WRAP)

    def size(self, scale: float) -> int:
        """Side (px) of the tiles at ``scale`` px/um."""
        return max(16, int(round(self.WORLD * min(scale, 2 * self.RES))))

    def fixed(self, name, scale):
        key = (name, round(scale, 4))
        if key not in self._cache:
            if len(self._cache) > 40:
                self._cache.clear()
            self._cache[key] = self._resample(getattr(self, name), min(scale, 2 * self.RES))
        return self._cache[key]

    def cytosol(self, t: float, scale: float):
        """(fine, coarse) grain at time ``t`` resampled to ``scale`` px/um."""
        scale = min(scale, 2 * self.RES)
        key = (round(t, 6), round(scale, 4))
        if self._now is None or self._now[0] != key:
            out = []
            for n, (tiles, tau) in enumerate(zip((self.fine, self.coarse), self.TAU)):
                # two incommensurate rotations: the grain is renewed at a steady rate and
                # practically never comes back to an earlier pattern
                a, b = 1.3 * t / tau + n, 1.3 * 0.618034 * t / tau + 2.0 * n
                w = np.sqrt(0.5) * np.array([np.cos(a), np.sin(a), np.cos(b), np.sin(b)])
                mix = tiles[0] * np.float32(w[0])
                for tile, a in zip(tiles[1:], w[1:]):
                    cv2.scaleAdd(tile, float(a), mix, mix)
                out.append(self._resample(mix, scale))
            self._now = (key, tuple(out))
        return self._now[1]

    def bumps(self, x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        """Coarse grain at the points ``x, y`` (um), renewed within seconds."""
        tile = self.cytosol(t, self.RES)[1]
        n = tile.shape[0] - 1
        x, y = (x * self.RES) % n, (y * self.RES) % n
        i, j = np.minimum(x.astype(int), n - 1), np.minimum(y.astype(int), n - 1)
        fx, fy = x - i, y - j
        i1, j1 = i + 1, j + 1
        return (tile[j, i] * (1 - fx) + tile[j, i1] * fx) * (1 - fy) + (tile[j1, i] * (1 - fx) + tile[j1, i1] * fx) * fy

    def web_layers(self, keys: np.ndarray, t: float) -> np.ndarray:
        """(cell, 2 layers, [weight, x, y]): the organelle web is renewed in two alternating layers.

        A layer takes a new piece of the tile only while its weight is zero, so nothing pops.
        """
        out = np.zeros((len(keys), 2, 3))
        for n in range(2):
            x = t / self.WEB_LIFE + (keys % 1013) / 1013.0 + 0.5 * n
            k = np.floor(x).astype(np.int64)
            out[:, n, 0] = np.sin(np.pi * (x - k))
            out[:, n, 1] = ((keys + 7 * n) * 31 + k * 4799) % 9601 * 0.01
            out[:, n, 2] = ((keys + 7 * n) * 17 + k * 7717) % 9601 * 0.01
        return out


_TILES: Tiles | None = None


def shared_tiles() -> Tiles:
    global _TILES
    if _TILES is None:
        _TILES = Tiles()
    return _TILES
