"""Living texture: periodic noise tiles whose pattern keeps changing.

Every tile is a sum of independent patterns with slowly beating weights.  Nothing scrolls and
nothing repeats, the pattern just churns, as chromatin and cytoplasm do.  All cells look into the
same tile, each at its own place.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

F32 = np.float32
TILE_UM = 64.0                          # period of all tiles (um)
CHROMATIN_PX, CYTO_PX, WOBBLE_PX = 384, 384, 192
BLUR_UM = (0.0, 0.16, 0.32, 0.64, 1.3)  # resolution of the chromatin levels (sigma, um)
N_PATTERNS = 4


def _spectrum(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """White noise in Fourier space and the spatial frequencies (cycles per um)."""
    f = np.fft.fftfreq(n, TILE_UM / n)
    fx, fy = np.meshgrid(f[: n // 2 + 1], f)
    return np.fft.rfft2(rng.standard_normal((n, n))), np.hypot(fx, fy)


def _band(freq: np.ndarray, size_um: float, width: float = 0.55) -> np.ndarray:
    """Pass features of about ``size_um`` (a full light-dark period is twice as long)."""
    f0 = 0.5 / size_um
    return np.exp(-0.5 * (np.log(np.maximum(freq, 1e-6) / f0) / width) ** 2)


def _unit(img: np.ndarray) -> np.ndarray:
    img = img - img.mean()
    return img / (img.std() + 1e-9)


def _noise(n, rng, bands) -> np.ndarray:
    out = np.zeros((n, n))
    for size, weight in bands:
        white, f = _spectrum(n, rng)
        out += weight * _unit(np.fft.irfft2(white * _band(f, size), s=(n, n)))
    return _unit(out)


def _blur(img: np.ndarray, sigma_um: float) -> np.ndarray:
    n = img.shape[0]
    f = np.fft.fftfreq(n, TILE_UM / n)
    fx, fy = np.meshgrid(f[: n // 2 + 1], f)
    return np.fft.irfft2(np.fft.rfft2(img) * np.exp(-2.0 * (np.pi * sigma_um) ** 2 * (fx**2 + fy**2)), s=img.shape)


def _specks(n: int, rng: np.random.Generator, count: int, r_um: tuple[float, float]) -> np.ndarray:
    """Vesicles and granules: small dots of mixed size, a third of them hollow."""
    y, x = np.mgrid[0:n, 0:n] * (TILE_UM / n)
    out = np.zeros((n, n))
    pad = 8
    for _ in range(count):
        cx, cy, r = rng.uniform(0, TILE_UM), rng.uniform(0, TILE_UM), r_um[0] + (r_um[1] - r_um[0]) * rng.random() ** 2.5
        ix, iy = int(cx * n / TILE_UM), int(cy * n / TILE_UM)
        jj = np.arange(ix - pad, ix + pad + 1) % n
        ii = (np.arange(iy - pad, iy + pad + 1) % n)[:, None]
        dx = (x[ii, jj] - cx + TILE_UM / 2) % TILE_UM - TILE_UM / 2
        dy = (y[ii, jj] - cy + TILE_UM / 2) % TILE_UM - TILE_UM / 2
        q = (dx * dx + dy * dy) / (r * r)
        out[ii, jj] += np.exp(-0.5 * q * q) * rng.uniform(0.4, 1.0) * (1.0 if rng.random() < 0.7 else -0.8)
    return out


def _worms(n: int, rng: np.random.Generator, count: int) -> np.ndarray:
    """Mitochondria: short bent threads."""
    big = np.zeros((n + 128, n + 128), F32)               # drawn with a margin, then wrapped around
    for _ in range(count):
        m = int(rng.integers(5, 13))
        turn = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, 0.38, m))
        x = 64 + rng.uniform(0, n) + np.cumsum(2.6 * np.cos(turn))
        y = 64 + rng.uniform(0, n) + np.cumsum(2.6 * np.sin(turn))
        pts = np.round(np.stack([x, y], 1) * 16).astype(np.int32)[None]
        one = float(rng.uniform(0.5, 1.0))
        cv2.polylines(big, pts, False, one, int(rng.integers(2, 4)), cv2.LINE_AA, 4)
    big = cv2.GaussianBlur(big, (0, 0), 0.8)
    out = big[64:64 + n, 64:64 + n].copy()
    out[-64:] = np.maximum(out[-64:], big[:64, 64:64 + n])
    out[:64] = np.maximum(out[:64], big[64 + n:, 64:64 + n])
    out[:, -64:] = np.maximum(out[:, -64:], big[64:64 + n, :64])
    out[:, :64] = np.maximum(out[:, :64], big[64:64 + n, 64 + n:])
    return out


@lru_cache(maxsize=2)
def _patterns(seed: int) -> dict:
    rng = np.random.default_rng([seed, 911])
    chromatin = []
    for _ in range(N_PATTERNS):
        # Clumps of heterochromatin on a finer mesh; the crest is steeper than the trough
        base = _noise(CHROMATIN_PX, rng, ((0.62, 0.55), (1.25, 0.75), (2.9, 0.42)))
        base = _unit(np.tanh(0.62 * base + 0.22 * (base * base - 1.0)))
        chromatin.append(np.stack([_blur(base, b) if b else base for b in BLUR_UM]).astype(F32))
    cyto = []
    for _ in range(N_PATTERNS):
        soft = _noise(CYTO_PX, rng, ((0.5, 0.5), (1.5, 0.8), (3.5, 0.5)))
        fine = 1.3 * _worms(CYTO_PX, rng, 700) + 1.5 * _specks(CYTO_PX, rng, 900, (0.20, 0.75))
        cyto.append(np.stack([soft, fine]).astype(F32))
    wobble = [_noise(WOBBLE_PX, rng, ((2.4, 0.22), (5.0, 0.6), (10.0, 1.0))).astype(F32) for _ in range(N_PATTERNS)]
    return {"chromatin": np.stack(chromatin), "cyto": np.stack(cyto), "wobble": np.stack(wobble)}


class Textures:
    """The tiles of one sample at the present moment."""

    def __init__(self, seed: int):
        self._p = _patterns(int(seed) % 3)       # three sets are plenty; the cells choose their own places
        rng = np.random.default_rng([int(seed), 912])
        self._phase = rng.uniform(0.0, 2.0 * np.pi, (3, N_PATTERNS))
        self._omega = 2.0 * np.pi / rng.uniform((26.0, 13.0, 10.0), (44.0, 24.0, 19.0), (N_PATTERNS, 3)).T
        self.clock = 0.0
        self._cache: dict = {}

    def step(self, dt: float) -> None:
        self.clock += dt
        self._cache.clear()

    def _weights(self, kind: int) -> np.ndarray:
        w = np.cos(self._omega[kind] * self.clock + self._phase[kind]) + 0.25
        return (w / np.sqrt((w * w).sum())).astype(F32)

    def _mix(self, key, stack: np.ndarray, kind: int) -> np.ndarray:
        if key not in self._cache:
            w = self._weights(kind)
            out = stack[0] * w[0]
            for a, b in zip(stack[1:], w[1:]):
                out += a * b
            self._cache[key] = out
        return self._cache[key]

    def chromatin(self, blur_um: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Two neighbouring resolution levels and the share of the second."""
        level = float(np.interp(blur_um, BLUR_UM, range(len(BLUR_UM))))
        i = min(int(level), len(BLUR_UM) - 2)
        tiles = self._p["chromatin"]
        return self._mix(("c", i), tiles[:, i], 0), self._mix(("c", i + 1), tiles[:, i + 1], 0), level - i

    def cytoplasm(self) -> tuple[np.ndarray, np.ndarray]:
        """Clouds (zero mean) and organelles (mostly positive: they are denser than the cytosol)."""
        t = self._p["cyto"]
        if "organelles" not in self._cache:
            # Organelles come and go one by one, so their weights stay positive
            w = 0.5 + 0.5 * np.cos(self._omega[1] * self.clock + self._phase[1])
            w /= np.sqrt((w * w).sum())
            out = t[0, 1] * F32(w[0])
            for a, b in zip(t[1:, 1], w[1:]):
                out += a * F32(b)
            self._cache["organelles"] = out
        return self._mix("clouds", t[:, 0], 1), self._cache["organelles"]

    def wobble(self) -> np.ndarray:
        return self._mix("wobble", self._p["wobble"], 2)
