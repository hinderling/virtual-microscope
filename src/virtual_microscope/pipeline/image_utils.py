"""Shared fast image-processing & optical-field utilities.

Centralizes O(N) pyramid Gaussian blur, cached radial Köhler/lens vignette maps,
deterministic camera hot-pixel tables, periodic Fourier noise tiles, and
Beer-Lambert RGB-to-optical-density conversion so backends and pipelines share
a single canonical implementation.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast O(N) Gaussian blur for 2D or 3D arrays via separable kernels + pyramid.

    For ``sigma <= 0.25`` returns ``img`` unchanged. For ``sigma < 4.5`` applies
    exact separable ``cv2.GaussianBlur``. For larger ``sigma`` downsamples by a
    power-of-two factor (keeping each reduced dimension ``>= 8`` px) using
    ``INTER_AREA``, blurs at reduced resolution, and upsamples with
    ``INTER_LINEAR``.
    """
    if sigma <= 0.25 or img.size == 0:
        return img
    if sigma < 4.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w // k < 8 or h // k < 8):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=128)
def _vignette_map_cached(
    h: int,
    w: int,
    strength_q: float,
    cx_q: float,
    cy_q: float,
    clip_min: float | None,
    clip_max: float | None,
    mode: str,
) -> np.ndarray:
    yy = (
        (np.arange(h, dtype=np.float32) - np.float32(h * 0.5))
        / np.float32(max(h * 0.5, 1.0))
        - np.float32(cy_q)
    )
    xx = (
        (np.arange(w, dtype=np.float32) - np.float32(w * 0.5))
        / np.float32(max(w * 0.5, 1.0))
        - np.float32(cx_q)
    )
    r2 = yy[:, None] ** 2 + xx[None, :] ** 2
    if mode == "quadratic":
        vig = (np.float32(1.0) - np.float32(strength_q) * r2).astype(np.float32)
    elif mode == "cos4":
        vig = np.power(
            np.float32(1.0) / (np.float32(1.0) + np.float32(strength_q) * r2),
            np.float32(2.0),
        ).astype(np.float32)
    else:
        raise ValueError(
            f"Unknown vignette mode {mode!r}; expected 'quadratic' or 'cos4'."
        )
    if clip_min is not None or clip_max is not None:
        lo = -np.inf if clip_min is None else np.float32(clip_min)
        hi = np.inf if clip_max is None else np.float32(clip_max)
        vig = np.clip(vig, lo, hi).astype(np.float32)
    vig.setflags(write=False)
    return vig


def vignette_map(
    shape: tuple[int, int],
    strength: float = 0.08,
    center: tuple[float, float] = (0.0, 0.0),
    *,
    clip: tuple[float | None, float | None] | None = None,
    mode: str = "quadratic",
) -> np.ndarray:
    """Return a cached read-only radial illumination vignette map ``(H, W)`` float32.

    Parameters
    ----------
    shape:
        ``(H, W)`` output image dimensions.
    strength:
        Radial falloff strength at normalized radius ``r = 1`` (corners have
        ``r^2 = 2`` when centered).
    center:
        ``(cx, cy)`` illumination hotspot offset in normalized half-field units
        (``(0.0, 0.0)`` = exact center; e.g. ``(0.06, -0.05)`` for subtle
        off-center Köhler alignment).
    clip:
        Optional ``(min_val, max_val)`` clamp range (either bound may be ``None``).
    mode:
        ``"quadratic"`` (default: ``1 - strength * r^2``) or ``"cos4"``
        (``1 / (1 + strength * r^2)^2``).
    """
    h, w = int(shape[0]), int(shape[1])
    cx, cy = float(center[0]), float(center[1])
    cmin = None if clip is None or clip[0] is None else round(float(clip[0]), 6)
    cmax = None if clip is None or clip[1] is None else round(float(clip[1]), 6)
    return _vignette_map_cached(
        h,
        w,
        round(float(strength), 6),
        round(cx, 6),
        round(cy, 6),
        cmin,
        cmax,
        mode,
    )


@lru_cache(maxsize=128)
def _hot_pixels_cached(
    h: int,
    w: int,
    n: int,
    seed: int,
    lo_q: float,
    hi_q: float,
) -> tuple[np.ndarray, np.ndarray]:
    if n <= 0 or h * w <= 0:
        idx = np.empty(0, dtype=np.int64)
        amp = np.empty(0, dtype=np.float32)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(h * w, n, replace=False)
        if lo_q == hi_q:
            amp = np.full(n, np.float32(lo_q), dtype=np.float32)
        else:
            amp = rng.uniform(lo_q, hi_q, n).astype(np.float32)
    idx.setflags(write=False)
    amp.setflags(write=False)
    return idx, amp


def hot_pixels(
    shape: tuple[int, int],
    count: int | None = None,
    seed: int = 20260924,
    intensity: float | tuple[float, float] = (8.0, 26.0),
    *,
    fraction: float = 1.0e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(flat_indices, amplitudes)`` for deterministic camera hot pixels.

    Usage::

        idx, amp = hot_pixels(img.shape[:2], fraction=1.5e-4, seed=20260924 + h, intensity=(12.0, 40.0))
        img.reshape(-1)[idx] += amp * (exposure / 50.0)

    Parameters
    ----------
    shape:
        ``(H, W)`` sensor frame dimensions.
    count:
        Explicit number of hot pixels. When ``None`` (default), computed as
        ``max(1, int(fraction * H * W))`` (or ``0`` if ``fraction <= 0``).
    seed:
        Deterministic RNG seed for pixel locations and amplitudes.
    intensity:
        Uniform ``(low, high)`` amplitude range (ADU at 50 ms reference exposure),
        or a single constant float amplitude.
    fraction:
        Fraction of sensor pixels that are hot when ``count is None``.
    """
    h, w = int(shape[0]), int(shape[1])
    total = h * w
    if count is not None:
        n = min(total, max(0, int(count)))
    elif fraction > 0.0 and total > 0:
        n = min(total, max(1, int(float(fraction) * total)))
    else:
        n = 0

    if isinstance(intensity, (int, float, np.number)):
        lo = hi = float(intensity)
    else:
        lo, hi = float(intensity[0]), float(intensity[1])
    return _hot_pixels_cached(h, w, n, int(seed), round(lo, 6), round(hi, 6))


def _compute_periodic_tile(
    size: int,
    sigma_px: float,
    rng: np.random.Generator,
) -> np.ndarray:
    k = np.fft.fftfreq(size)
    g = np.exp(
        -2.0 * (np.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2)
    )
    raw = rng.standard_normal((size, size))
    tile = np.real(np.fft.ifft2(np.fft.fft2(raw) * g))
    std = float(tile.std())
    if std > 1e-6:
        tile = (tile - float(tile.mean())) / std
    return tile.astype(np.float32)


@lru_cache(maxsize=64)
def _make_periodic_tile_seeded(
    size: int,
    sigma_px_q: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tile = _compute_periodic_tile(size, sigma_px_q, rng)
    tile.setflags(write=False)
    return tile


def make_periodic_tile(
    size: int,
    sigma_px: float,
    rng_or_seed: np.random.Generator | int | None = None,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Create a zero-mean, unit-std periodic 2D Gaussian-filtered Fourier noise tile.

    Parameters
    ----------
    size:
        Tile side length in pixels (returns ``(size, size)`` float32).
    sigma_px:
        Gaussian correlation length in pixels.
    rng_or_seed:
        Optional positional ``np.random.Generator`` (advances in place, uncached)
        or integer seed (cached via ``@lru_cache``).
    seed:
        Optional keyword integer seed (cached).
    rng:
        Optional keyword ``np.random.Generator`` (uncached).
    """
    n = int(size)
    sig = float(sigma_px)
    if rng is not None:
        return _compute_periodic_tile(n, sig, rng)
    if seed is not None:
        return _make_periodic_tile_seeded(n, round(sig, 6), int(seed))
    if isinstance(rng_or_seed, np.random.Generator):
        return _compute_periodic_tile(n, sig, rng_or_seed)
    eff_seed = 0 if rng_or_seed is None else int(rng_or_seed)
    return _make_periodic_tile_seeded(n, round(sig, 6), eff_seed)


def rgb_to_beer_lambert_absorb(
    rgb: np.ndarray,
    bg_ref: np.ndarray | float | tuple[float, ...] = 240.0,
    *,
    floor: float | tuple[float, ...] | np.ndarray = 0.03,
    divisor: float = 0.85,
) -> np.ndarray:
    """Convert an RGB transmittance image to Beer-Lambert optical density ``rgb_absorb``.

    Computes ``-log(clip(rgb / bg_ref, floor, 1.0)) / divisor`` in ``float32``
    for ``OpticalPathField.rgb_absorb`` (which ``TransmittedOpticsEngine``
    renders back via ``exp(-rgb_absorb * 0.85)``).

    Parameters
    ----------
    rgb:
        Input ``(H, W, 3)`` (or ``(H, W)``) intensity image.
    bg_ref:
        Reference brightfield background level: scalar (e.g. ``244.0``),
        3-element RGB tuple/array, or 2D ``(H, W)`` / 3D ``(H, W, 3)`` array.
    floor:
        Lower transmittance clip before ``log`` (scalar or per-channel 3-tuple).
    divisor:
        Beer-Lambert absorption scaling factor matching ``TransmittedOpticsEngine``
        (default ``0.85``).
    """
    rgb_f = np.asarray(rgb, dtype=np.float32)
    ref = np.asarray(bg_ref, dtype=np.float32)
    if ref.ndim == 2 and rgb_f.ndim == 3:
        ref = ref[..., None]
    elif ref.ndim == 1 and rgb_f.ndim == 3:
        ref = ref[None, None, :]
    ref = np.maximum(ref, np.float32(1e-6))

    fl = np.asarray(floor, dtype=np.float32)
    if fl.ndim == 1 and rgb_f.ndim == 3:
        fl = fl[None, None, :]

    ratio = np.clip(rgb_f / ref, fl, np.float32(1.0))
    return (-np.log(ratio) / np.float32(divisor)).astype(np.float32, copy=False)


__all__ = [
    "fast_blur",
    "hot_pixels",
    "make_periodic_tile",
    "rgb_to_beer_lambert_absorb",
    "vignette_map",
]
