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


def _tirf_green_lut(gray: np.ndarray, pedestal: float = 0.0) -> np.ndarray:
    """Clean TagGFP2 false-color LUT preserving smooth sCMOS dark floor & crisp spots.

    When *pedestal* > 0, applies C-infinity soft-knee dark-pedestal compression
    instead of hard subtraction so live Gaussian/Poisson sensor noise transitions
    smoothly with zero hard-zero clipping cliff.
    """
    src = _soft_pedestal(gray, knee=pedestal) if pedestal > 0.0 else gray.astype(np.float32)
    x = np.clip(src / 255.0, 0.0, 1.0)
    rgb = np.zeros((*gray.shape, 3), dtype=np.uint8)
    highlight = np.clip((x - 0.64) / 0.36, 0.0, 1.0) ** 1.30
    rgb[..., 0] = np.clip((0.08 * x + 0.74 * highlight) * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip((0.12 * x + 0.64 * highlight) * 255.0, 0, 255).astype(np.uint8)
    return rgb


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

    1. Widefield epifluorescence overview (mode 0, raw EMCCD grayscale) —
       diffuse out-of-focus background haze + blurred solution particles
    2. TIRF optical sectioning (mode 1, same FOV) — dark clean background,
       razor-sharp surface-proximal emitters, out-of-focus particles vanished
    3. High-magnification 100x TIRF frame on dense membrane region — crisp
       diffraction-limited Airy/Gaussian PSFs and smooth short motion blur
    4. Short temporal maximum-intensity projection (16 consecutive TIRF frames,
       dt=0.14 s) — pure camera MIP revealing free, confined, and directed tracks
    """
    from virtual_microscope.backends.spt import create_sim

    sim = create_sim(n_free=20, n_confined=10, n_directed=5, seed=seed)
    center_offset = np.array(
        [sim.width / 2.0 - sim.viewport_width / 2.0,
         sim.height / 2.0 - sim.viewport_height / 2.0],
        dtype=float,
    )
    sim.camera_offset = center_offset.copy()

    # 1 — Widefield epifluorescence overview (mode 0)
    wf = snap_channel(sim, mode=0, exposure=60.0, intensity=1.0)
    img1 = gray_to_rgb(wf, stretch=False)

    # 2 — TIRF optical sectioning (mode 1, exact same FOV & instant)
    tirf = snap_channel(sim, mode=1, exposure=70.0, intensity=1.0)
    img2 = _tirf_green_lut(tirf, pedestal=11.0)

    # 3 — High-mag 100x TIRF single frame centered on densest particle region
    sim.current_objectiv = 100
    for _ in range(4):
        sim.step(dt=0.2)
    best_cx, best_cy = _find_densest_100x_center(sim)
    sim.camera_offset = np.array(
        [best_cx - sim.viewport_width / 2.0,
         best_cy - sim.viewport_height / 2.0],
        dtype=float,
    )
    tirf_100x = snap_channel(sim, mode=1, exposure=70.0, intensity=1.0)
    img3 = _tirf_green_lut(tirf_100x, pedestal=11.0)

    # 4 — Short temporal max-intensity projection (16 high-FPS frames, dt=0.14 s)
    sim.current_objectiv = 40
    sim.camera_offset = center_offset.copy()
    mip = snap_channel(sim, mode=1, exposure=65.0, intensity=1.0)
    for _ in range(15):
        sim.step(dt=0.14)
        frame = snap_channel(sim, mode=1, exposure=65.0, intensity=1.0)
        mip = np.maximum(mip, frame)
    img4 = _tirf_green_lut(mip, pedestal=13.0)

    return [img1, img2, img3, img4]
