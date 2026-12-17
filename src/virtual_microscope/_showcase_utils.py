"""Shared utilities for backend showcase images."""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib import colormaps as mpl_cmaps


# ── Contrast & normalization ──────────────────────────────────────────

def contrast_stretch(img: np.ndarray, plow: float = 0.5, phigh: float = 99.5) -> np.ndarray:
    """Stretch image contrast using percentile-based min/max scaling."""
    f = img.astype(np.float32)
    lo = np.percentile(f, plow)
    hi = np.percentile(f, phigh)
    if hi <= lo:
        return img
    stretched = (f - lo) / (hi - lo) * 255.0
    return np.clip(stretched, 0, 255).astype(np.uint8)


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert to single-channel grayscale if needed."""
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.ndim == 3:
        return img[:, :, 0]
    return img


# ── Colormap application ─────────────────────────────────────────────

def apply_cmap(img: np.ndarray, cmap: str = "gray", stretch: bool = True) -> np.ndarray:
    """Apply a matplotlib colormap to a grayscale image.

    Returns (H, W, 3) uint8 RGB.

    For fluorescence channels (dark bg, bright signal), use colormaps like
    "Greens", "Reds", "Magentas", etc. — 0 maps to black, 255 to full color.

    For brightfield (bright bg, dark features), use "gray" or "gray_r".
    """
    gray = to_gray(img)
    if stretch:
        gray = contrast_stretch(gray)
    norm = gray.astype(np.float32) / 255.0
    cmap_obj = mpl_cmaps[cmap]
    rgba = cmap_obj(norm)  # (H, W, 4) float [0,1]
    return (rgba[:, :, :3] * 255).astype(np.uint8)


# Standard microscopy false-color presets (R, G, B)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
CYAN = (0, 255, 255)
MAGENTA = (255, 0, 255)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)


def tint_fluorescence(
    img: np.ndarray,
    color: tuple[float, float, float] | np.ndarray,
    *,
    plow: float | None = 5.0,
    phigh: float | None = 99.7,
    lo_cap: float | None = 8.0,
    min_span: float = 40.0,
    gamma: float = 1.0,
    gain: float | None = None,
    highlight_white: float = 0.0,
) -> np.ndarray:
    """Map bright-on-dark fluorescence sensor data directly to an RGB LUT.

    Supports both percentile-stretched LUT mapping (clipping only the small
    camera dark-current pedestal via ``lo_cap`` so background stays near-black
    without clipping sparse bright features) and pure linear gain scaling (when
    ``gain`` is provided, mapping ``clip(gray * gain / 255, 0, 1)``).

    Parameters
    ----------
    img:
        2D grayscale (or 3D RGB) fluorescence sensor frame.
    color:
        Target RGB color in ``[0, 255]`` (e.g. ``GREEN``) or normalized
        ``[0, 1]`` floats (auto-detected when ``max(color) <= 1.0``).
    plow:
        Low percentile for black-point estimation. Set ``None`` for ``lo = 0.0``.
    phigh:
        High percentile for white-point estimation (ignored when ``gain`` is set).
    lo_cap:
        Upper cap on ``lo`` (default ``8.0`` ADU) so dense fields do not clip
        real signal. Set ``None`` for uncapped percentile ``lo``.
    min_span:
        Minimum ``hi - lo`` dynamic range floor (default ``40.0`` ADU) to avoid
        amplifying pure noise on blank frames. When ``min_span <= 0`` and
        ``hi <= lo + 1.0``, outputs zeros.
    gamma:
        Optional power-law gamma applied to normalized intensity (default ``1.0``).
    gain:
        When provided, bypasses percentile stretching and uses linear scaling
        ``clip(gray * gain / 255.0, 0, 1)``.
    highlight_white:
        Optional hot-core luminance bloom strength on the top 20% intensity
        (default ``0.0``).
    """
    f = to_gray(img).astype(np.float32)

    col = np.asarray(color, dtype=np.float32)
    if float(np.max(col)) <= 1.0:
        col = col * np.float32(255.0)

    if gain is not None:
        norm = np.clip((f * np.float32(gain)) / np.float32(255.0), 0.0, 1.0)
    else:
        if plow is None:
            lo = 0.0
        else:
            lo = float(np.percentile(f, plow))
            if lo_cap is not None:
                lo = min(float(lo_cap), lo)
        hi_raw = float(np.percentile(f, phigh if phigh is not None else 99.7))
        if min_span > 0.0:
            hi = max(hi_raw, lo + float(min_span))
            norm = np.clip((f - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        else:
            if hi_raw <= lo + 1.0:
                norm = np.zeros_like(f)
            else:
                norm = np.clip((f - lo) / (hi_raw - lo), 0.0, 1.0)

    if gamma != 1.0:
        norm = np.power(norm, np.float32(gamma))

    out = np.empty((*f.shape, 3), dtype=np.float32)
    out[..., 0] = norm * col[0]
    out[..., 1] = norm * col[1]
    out[..., 2] = norm * col[2]

    if highlight_white > 0.0:
        hot = np.clip((norm - np.float32(0.80)) / np.float32(0.20), 0.0, 1.0) ** np.float32(1.5)
        out[..., 0] += hot * (np.float32(255.0) - col[0]) * np.float32(highlight_white)
        out[..., 1] += hot * (np.float32(255.0) - col[1]) * np.float32(highlight_white) * np.float32(0.55)
        out[..., 2] += hot * (np.float32(255.0) - col[2]) * np.float32(highlight_white) * np.float32(0.55)

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_color(img: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Map grayscale to a single RGB color with percentile contrast stretching.

    0→black, max→full color.
    """
    gray = to_gray(img)
    gray = contrast_stretch(gray)
    norm = gray.astype(np.float32) / 255.0
    out = np.zeros((*gray.shape, 3), dtype=np.uint8)
    out[..., 0] = (norm * color[0]).clip(0, 255).astype(np.uint8)
    out[..., 1] = (norm * color[1]).clip(0, 255).astype(np.uint8)
    out[..., 2] = (norm * color[2]).clip(0, 255).astype(np.uint8)
    return out


# ── Compositing ──────────────────────────────────────────────────────

def composite_max(*channels: np.ndarray) -> np.ndarray:
    """Max-intensity projection of multiple RGB images (fluorescence merge)."""
    result = channels[0].copy()
    for ch in channels[1:]:
        result = np.maximum(result, ch)
    return result


def composite_add(*channels: np.ndarray) -> np.ndarray:
    """Additive merge of multiple (H, W, 3) uint8 RGB images, clamped to 255."""
    acc = np.zeros_like(channels[0], dtype=np.uint16)
    for ch in channels:
        acc += ch.astype(np.uint16)
    return np.clip(acc, 0, 255).astype(np.uint8)


# ── Image utilities ──────────────────────────────────────────────────

def gray_to_rgb(img: np.ndarray, stretch: bool = True) -> np.ndarray:
    """Ensure image is (H, W, 3) uint8 RGB, with optional contrast stretching."""
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    if img.ndim == 2:
        if stretch:
            img = contrast_stretch(img)
        return np.stack([img, img, img], axis=-1)
    return img


# ── Snapping helpers ─────────────────────────────────────────────────

def snap_channel(sim, mode: int, exposure: float = 50.0, intensity: float = 1.0) -> np.ndarray:
    """Snap a single channel by setting sim.mode directly and calling snap_frame."""
    sim.mode = mode
    return sim.snap_frame(exposure=exposure, intensity=intensity)
