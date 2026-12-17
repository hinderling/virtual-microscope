"""Showcase images for the sperm CASA backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap,
    snap_channel,
)

# Authentic Hoechst / DAPI deep royal-blue LUT (clean nuclear stain, no neon cyan smudge)
_DAPI_BLUE = (52, 126, 250)


def _best_cluster_offset(sim, fov_world: float, min_sep: float = 0.0) -> np.ndarray:
    """Find a camera_offset centering a well-distributed cluster of sperm."""
    xs = sim._head_x
    ys = sim._head_y
    margin = fov_world * 0.5
    best_score = -1e9
    best_cx, best_cy = sim.width * 0.5, sim.height * 0.5

    for i in range(len(xs)):
        cx = float(np.clip(xs[i], margin, sim.width - margin))
        cy = float(np.clip(ys[i], margin, sim.height - margin))
        dx = xs - cx
        dy = ys - cy
        in_box = (np.abs(dx) < fov_world * 0.38) & (np.abs(dy) < fov_world * 0.38)
        idx = np.flatnonzero(in_box)
        count = len(idx)
        score = float(count) - 0.002 * np.hypot(cx - 256.0, cy - 256.0)
        if min_sep > 0.0 and count >= 2:
            # Penalize overlapping heads at high mag so morphology reads clearly
            px = xs[idx]
            py = ys[idx]
            dmat = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
            np.fill_diagonal(dmat, 1e6)
            overlaps = float(np.sum(dmat < min_sep)) * 0.5
            score -= 1.6 * overlaps
        if score > best_score:
            best_score = score
            best_cx, best_cy = cx, cy

    return np.array([
        best_cx - sim.viewport_width / 2.0,
        best_cy - sim.viewport_height / 2.0,
    ])


def _colorize_dapi(dapi_gray: np.ndarray) -> np.ndarray:
    """Map raw DAPI fluorescence frame to realistic dark-background blue-cyan.

    Avoids 99.5th-percentile stretching into background noise when sparse
    sperm nuclei occupy < 0.5% of the FOV.
    """
    f = dapi_gray.astype(np.float32)
    lo = float(np.percentile(f, 5.0))
    hi = max(float(np.percentile(f, 99.96)), lo + 120.0)
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0)
    # Gentle gamma so dim nuclear periphery & per-cell heterogeneity read well
    norm = norm ** 0.92
    out = np.empty((*dapi_gray.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * _DAPI_BLUE[0], 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(norm * _DAPI_BLUE[1], 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(norm * _DAPI_BLUE[2], 0, 255).astype(np.uint8)
    return out


def _blend_phase_dapi(phase_gray: np.ndarray, dapi_gray: np.ndarray) -> np.ndarray:
    """Translucent phase-contrast + DAPI nuclear fluorescence overlay."""
    base = apply_cmap(phase_gray, "gray", stretch=False).astype(np.float32)
    f = dapi_gray.astype(np.float32)
    bg = float(np.percentile(f, 50.0))
    sig = np.clip(f - bg - 5.0, 0.0, None)
    hi = max(float(np.percentile(sig, 99.92)), 90.0)
    sig = np.clip(sig / hi, 0.0, 1.0)

    out = base.copy()
    alpha = 0.62 * sig
    out[..., 0] = base[..., 0] * (1.0 - 0.55 * alpha) + _DAPI_BLUE[0] * alpha
    out[..., 1] = base[..., 1] * (1.0 - 0.22 * alpha) + _DAPI_BLUE[1] * alpha
    out[..., 2] = base[..., 2] * (1.0 - 0.06 * alpha) + _DAPI_BLUE[2] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the sperm backend.

    1. Phase-contrast 20x (t=0) — refractile pyriform heads with phase halos,
       sleek midpieces, smoothly tapering sinuous flagella, and round cells
    2. DAPI epifluorescence 20x (t=0) — oval chromatin nuclei with per-cell
       intensity heterogeneity on clean dark background
    3. Phase-contrast 20x (t=later) — progressive curvilinear swimming motion,
       updated flagellar wave phases, and head tumbling
    4. High-magnification 40x phase-contrast + DAPI composite — resolves
       acrosomal cap vs posterior DAPI nucleus (acrosomal exclusion), bright
       phase halo, mitochondrial midpiece, and delicate tapering end piece
    """
    from virtual_microscope.backends.sperm import create_sim

    sim = create_sim(n_sperm=40, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.camera_offset = _best_cluster_offset(sim, fov_world=256.0, min_sep=10.0)

    # 1 — Phase-contrast 20x (t=0)
    bf0 = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf0, "gray", stretch=False)

    # 2 — DAPI epifluorescence 20x (t=0)
    dapi0 = snap_channel(sim, mode=1, exposure=100.0)
    img2 = _colorize_dapi(dapi0)

    # 3 — Advance motility & flagellar beat; phase-contrast 20x (t=later)
    for _ in range(8):
        sim.step(dt=1.0)
    bf1 = snap_channel(sim, mode=0, exposure=50.0)
    img3 = apply_cmap(bf1, "gray", stretch=False)

    # 4 — High-magnification 40x phase-contrast + DAPI composite on clean cluster
    sim.current_objectiv = 40
    sim._dof = sim._dof_table.get(40, 1.5)
    sim.camera_offset = _best_cluster_offset(sim, fov_world=128.0, min_sep=14.0)
    bf_hi = snap_channel(sim, mode=0, exposure=50.0)
    dapi_hi = snap_channel(sim, mode=1, exposure=100.0)
    img4 = _blend_phase_dapi(bf_hi, dapi_hi)

    return [img1, img2, img3, img4]
