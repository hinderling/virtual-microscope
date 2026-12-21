"""Showcase images for the cleavage_furrow backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap,
    contrast_stretch,
    snap_channel,
)

# mRFP / mScarlet3 false-color LUT (deep crimson -> bright orange-red)
_MRFP_COLOR = np.array([255.0, 42.0, 68.0], dtype=np.float32)


def _colorize_mrfp(gray: np.ndarray) -> np.ndarray:
    """Render Myosin-II-mRFP fluorescence as realistic dark-field crimson/red."""
    f = gray.astype(np.float32)
    lo = float(np.percentile(f, 10.0))
    hi = float(np.percentile(f, 99.85))
    if hi <= lo + 1e-3:
        hi = lo + 1.0
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    vis = norm ** 0.85
    out = np.empty((*gray.shape, 3), dtype=np.uint8)
    core = np.clip((norm - 0.72) / 0.28, 0.0, 1.0) ** 1.4
    out[..., 0] = np.clip(vis * _MRFP_COLOR[0] + core * 30.0, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(vis * _MRFP_COLOR[1] + core * 145.0, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(vis * _MRFP_COLOR[2] + core * 65.0, 0, 255).astype(np.uint8)
    return out


def _composite_bf_myosin(bf_gray: np.ndarray, myo_gray: np.ndarray) -> np.ndarray:
    """Overlay glowing crimson-magenta Myosin-II-mRFP onto phase-contrast brightfield."""
    bf = contrast_stretch(bf_gray, plow=0.3, phigh=99.7).astype(np.float32)
    base = np.stack([bf, bf, bf], axis=-1) * 0.88

    f = myo_gray.astype(np.float32)
    lo = float(np.percentile(f, 55.0)) + 3.5
    hi = float(np.percentile(f, 99.85))
    if hi <= lo + 12.0:
        hi = lo + 12.0
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    vis = norm ** 0.88
    core = np.clip((norm - 0.65) / 0.35, 0.0, 1.0) ** 1.3

    glow = np.empty_like(base)
    glow[..., 0] = vis * 245.0 + core * 30.0
    glow[..., 1] = vis * 32.0 + core * 120.0
    glow[..., 2] = vis * 68.0 + core * 110.0
    return np.clip(base + glow, 0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the cleavage_furrow backend.

    1. Confluent living epithelial monolayer with staggered asynchronous mitoses (10x BF)
    2. Myosin-II-mRFP fluorescence showing active contractile rings & cortical rims (10x)
    3. Later steady-state monolayer (earlier daughters flattened, new cells dividing, 10x BF)
    4. 20x closeup composite of BF + Myosin-II-mRFP centered on an actively ingressing cell
    """
    from virtual_microscope.backends.cleavage_furrow import create_sim

    sim = create_sim(n_cells=12, seed=seed)
    sim.auto_step = False

    # 1 — Confluent monolayer with asynchronous staggered mitoses (10x BF)
    for _ in range(4):
        sim.step(dt=1.0)
    bf_early = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf_early, "gray")

    # 2 — Myosin-II-mRFP fluorescence (10x, active staggered contractile rings)
    myo_mid = snap_channel(sim, mode=1, exposure=100.0)
    img2 = _colorize_mrfp(myo_mid)

    # 4 — 20x closeup composite centered on an actively ingressing cell near mid-ingression
    ing_idx = np.flatnonzero(sim._phase == sim.PHASE_INGRESSION)
    if len(ing_idx) > 0:
        fracs = sim._ring_radius[ing_idx] / np.maximum(sim._R_equator[ing_idx], 1e-6)
        focus_idx = int(ing_idx[int(np.argmin(np.abs(fracs - 0.50)))])
    else:
        focus_idx = 0
    saved_offset = sim.camera_offset.copy()
    saved_obj = sim.current_objectiv
    sim.current_objectiv = 20
    sim.camera_offset = np.array([
        sim._mother_cx[focus_idx] - sim.viewport_width / 2.0,
        sim._mother_cy[focus_idx] - sim.viewport_height / 2.0,
    ])
    bf_mid_20x = snap_channel(sim, mode=0, exposure=50.0)
    myo_mid_20x = snap_channel(sim, mode=1, exposure=100.0)
    img4 = _composite_bf_myosin(bf_mid_20x, myo_mid_20x)

    # Restore 10x full FOV and advance into continuous steady-state turnover
    sim.current_objectiv = saved_obj
    sim.camera_offset = saved_offset
    for _ in range(90):
        sim.step(dt=1.0)
    bf_late = snap_channel(sim, mode=0, exposure=50.0)
    img3 = apply_cmap(bf_late, "gray")

    return [img1, img2, img3, img4]
