"""Showcase images of the sperm CASA backend: four 512x512 RGB frames without any annotation.

  1. 20x negative phase contrast: swimmers at several depths around a clump.
  2. 40x close-up: acrosomal cap, midpiece, tails running through focus.
  3. 40x brightfield/phase with the Hoechst-stained nuclei on top.
  4. 20x hyperactivated sample as a stroboscopic overlay of six moments.
"""

from __future__ import annotations

import cv2
import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap,
    snap_channel,
)
from virtual_microscope.pipeline.transmitted_optics import TransmittedOpticsEngine

# Hoechst blue
_DAPI_BLUE = (26.0, 78.0, 248.0)


def _best_cluster_offset(sim, fov_world: float, min_sep: float = 0.0) -> np.ndarray:
    """Camera offset of a lively field: several heads in focus, few of them overlapping."""
    xy = np.column_stack([sim._head_x, sim._head_y])
    sharp = np.abs(sim._head_z - sim.focal_plane) < 2.2
    best, best_score = xy[0], -np.inf
    for c in xy:
        d = np.abs(xy - c)
        if sim._period > 0.0:
            d = np.minimum(d, sim._period - d)
        inside = np.all(d < 0.40 * fov_world, axis=1)
        score = inside.sum() + 0.6 * (inside & sharp).sum()
        if min_sep > 0.0:
            p = xy[inside]
            gap = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
            score -= 0.9 * ((gap < min_sep).sum() - len(p))
        if score > best_score:
            best, best_score = c, score
    return best - np.array([sim.viewport_width, sim.viewport_height]) / 2.0


def _blend_bf_dapi(bf_gray: np.ndarray, dapi_gray: np.ndarray) -> np.ndarray:
    """Brightfield with the nuclear fluorescence on top."""
    base = apply_cmap(bf_gray, "gray", stretch=False).astype(np.float32)
    f = dapi_gray.astype(np.float32)
    bg = float(np.percentile(f, 50.0))
    sig = np.clip(f - bg - 4.5, 0.0, None)
    hi = max(float(np.percentile(sig, 99.92)), 105.0)
    norm = np.clip(sig / hi, 0.0, 1.0) ** 0.85

    # Rich translucent cobalt-blue nuclear fluorescence preserving head rim & chromatin glow
    alpha = 0.88 * norm
    out = base.copy()
    out[..., 0] = base[..., 0] * (1.0 - 0.86 * alpha) + _DAPI_BLUE[0] * alpha
    out[..., 1] = base[..., 1] * (1.0 - 0.56 * alpha) + _DAPI_BLUE[1] * alpha
    out[..., 2] = base[..., 2] * (1.0 - 0.12 * alpha) + _DAPI_BLUE[2] * alpha
    # Subtle royal-blue core highlight on brightest condensed chromatin (no cyan blowout)
    hot = np.clip((norm - 0.65) / 0.35, 0.0, 1.0) ** 1.35
    out[..., 0] += hot * 24.0
    out[..., 1] += hot * 42.0
    out[..., 2] += hot * 48.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_brightfield_phase_base(sim, seed: int = 0) -> np.ndarray:
    """Neutral brightfield with some phase relief, from the optical path."""
    field = sim._render_transmitted_fields()
    eng = TransmittedOpticsEngine(seed=seed + 77)
    bf = eng.render(
        field,
        modality="brightfield",
        defocus_um=-0.45,
        bg_level=146.0,
        exposure_scale=0.96,
        illumination_power=1.0,
        noise_std=1.4,
    )
    ph = eng.render(
        field,
        modality="phase",
        defocus_um=0.0,
        bg_level=152.0,
        exposure_scale=1.0,
        illumination_power=1.0,
        noise_std=0.0,
    )
    # Blend brightfield clarity with subtle phase membrane rim relief 
    mix = 0.62 * bf + 0.38 * ph
    return np.clip(mix, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return four 512x512 RGB images of the sperm CASA backend."""
    from virtual_microscope.backends.sperm import create_sim

    sim = create_sim(n_sperm=170, seed=seed)
    sim.auto_step = False
    for _ in range(4):
        sim.step(dt=0.35)

    sim.current_objectiv = 20
    sim.camera_offset = _best_cluster_offset(sim, fov_world=256.0, min_sep=11.0)
    img1 = apply_cmap(snap_channel(sim, mode=0, exposure=50.0), "gray", stretch=False)

    sim.current_objectiv = 40
    sim.camera_offset = _best_cluster_offset(sim, fov_world=128.0, min_sep=16.0)
    img2 = apply_cmap(snap_channel(sim, mode=0, exposure=50.0), "gray", stretch=False)
    img3 = _blend_bf_dapi(
        _render_brightfield_phase_base(sim, seed=seed), snap_channel(sim, mode=1, exposure=100.0))

    # Hyperactivated cells hardly progress: six moments on top of each other show how they whip.
    sim = create_sim(n_sperm=130, seed=seed + 5)
    sim.auto_step = False
    sim.state_devices["Perfusion"] = {"state": "5", "label": "Drug_B"}
    for _ in range(20):
        sim.step(dt=0.5)
    sim.current_objectiv = 20
    sim.camera_offset = _best_cluster_offset(sim, fov_world=256.0, min_sep=13.0)
    moments = []
    for _ in range(6):
        moments.append(snap_channel(sim, mode=0, exposure=50.0).astype(np.float32))
        sim.step(dt=0.32)
    background = cv2.GaussianBlur(np.min(moments, axis=0), (0, 0), 25.0)
    trail = np.zeros_like(moments[0])
    for weight, frame in zip((0.14, 0.21, 0.30, 0.42, 0.56), moments):
        trail = np.maximum(trail, weight * np.maximum(frame - background - 10.0, 0.0))
    tint = np.array([0.78, 0.96, 1.12], dtype=np.float32)
    img4 = np.maximum(moments[-1][..., None], background[..., None] + trail[..., None] * tint)
    return [img1, img2, img3, np.clip(img4, 0.0, 255.0).astype(np.uint8)]
