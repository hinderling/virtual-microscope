"""Showcase images for the spt (single-particle tracking) backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def _soft_pedestal(
    gray: np.ndarray,
    knee: float = 12.0,
    floor_slope: float = 0.26,
    width: float = 3.6,
) -> np.ndarray:
    """Smoothly compress sCMOS dark pedestal without any hard zero-clipping cliff."""
    f = gray.astype(np.float32)
    z = (f - knee) / width
    sp = np.where(z > 12.0, z, np.log1p(np.exp(np.clip(z, -20.0, 12.0))))
    out = floor_slope * f + (1.0 - floor_slope) * width * sp
    top = floor_slope * 255.0 + (1.0 - floor_slope) * (255.0 - knee)
    return np.clip(out * (255.0 / top), 0.0, 255.0)


def _tirf_gray_lut(gray: np.ndarray) -> np.ndarray:
    """Authentic raw 100x TIRF EMCCD/sCMOS grayscale display (zero false-color clipping)."""
    return gray_to_rgb(gray, stretch=False)


def _tirf_green_lut(gray: np.ndarray, pedestal: float = 0.0) -> np.ndarray:
    """Legacy helper retained for external callers; renders authentic EMCCD TIRF grayscale."""
    return _tirf_gray_lut(gray)


def _find_densest_100x_center(sim) -> tuple[float, float]:
    """Return world (cx, cy) maximizing active particles in a 64x64 100x FOV."""
    active = sim._bright & (~sim._bleached)
    px = sim._px[active]
    py = sim._py[active]
    best_cx, best_cy = sim.width / 2.0, sim.height / 2.0
    best_cnt = -1
    for cx in np.linspace(36.0, sim.width - 36.0, 9):
        for cy in np.linspace(36.0, sim.height - 36.0, 9):
            cnt = int(np.sum((np.abs(px - cx) <= 28.0) & (np.abs(py - cy) <= 28.0)))
            if cnt > best_cnt:
                best_cnt = cnt
                best_cx, best_cy = float(cx), float(cy)
    return best_cx, best_cy


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 photorealistic 512x512 RGB images of the spt backend.

    1. 100x TIRF single frame (authentic raw EMCCD grayscale) — uneven Gaussian
       TIRF dome, textured shot+read noise floor, bright + dim diffraction-limited spots
    2. 100x Widefield epifluorescence (same FOV & instant, raw grayscale) —
       diffuse cytosolic haze and defocused out-of-focus solution halos
    3. 40x TIRF full-membrane overview (raw EMCCD grayscale) — wide field across
       the Gaussian TIRF excitation profile
    4. 100x TIRF temporal maximum-intensity projection (16 frames, dt=0.16 s,
       grayscale) — pure camera MIP revealing free, confined, and directed tracks
    """
    from virtual_microscope.backends.spt import create_sim

    sim = create_sim(n_free=110, n_confined=65, n_directed=32, seed=seed)
    center_offset = np.array(
        [sim.width / 2.0 - sim.viewport_width / 2.0,
         sim.height / 2.0 - sim.viewport_height / 2.0],
        dtype=float,
    )

    # Advance a few steps for natural steady-state motility & axial wobble
    sim.current_objectiv = 100
    for _ in range(4):
        sim.step(dt=0.2)
    best_cx, best_cy = _find_densest_100x_center(sim)
    dense_offset = np.array(
        [best_cx - sim.viewport_width / 2.0,
         best_cy - sim.viewport_height / 2.0],
        dtype=float,
    )
    sim.camera_offset = dense_offset.copy()

    # 1 — Hero 100x TIRF single frame (authentic grayscale EMCCD)
    tirf_100x = snap_channel(sim, mode=1, exposure=52.0, intensity=1.0)
    img1 = _tirf_gray_lut(tirf_100x)

    # 2 — 100x Widefield epifluorescence (exact same FOV & instant)
    wf_100x = snap_channel(sim, mode=0, exposure=50.0, intensity=1.0)
    img2 = gray_to_rgb(wf_100x, stretch=False)

    # 3 — 40x TIRF full-membrane overview (grayscale)
    sim.current_objectiv = 40
    sim.camera_offset = center_offset.copy()
    tirf_40x = snap_channel(sim, mode=1, exposure=52.0, intensity=1.0)
    img3 = _tirf_gray_lut(tirf_40x)

    # 4 — 100x TIRF temporal MIP (16 frames, dt=0.16 s) showing free/confined/directed tracks
    sim.current_objectiv = 100
    sim.camera_offset = dense_offset.copy()
    mip = snap_channel(sim, mode=1, exposure=50.0, intensity=1.0)
    for _ in range(15):
        sim.step(dt=0.16)
        frame = snap_channel(sim, mode=1, exposure=50.0, intensity=1.0)
        mip = np.maximum(mip, frame)
    img4 = _tirf_gray_lut(mip)

    return [img1, img2, img3, img4]
