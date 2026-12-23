"""Showcase images for the pollen_tube backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import snap_channel, to_gray


def _colorize_calcium(img: np.ndarray) -> np.ndarray:
    """Map GCaMP Ca2+ fluorescence to green without clipping tip peaks.

    Uses full dynamic range (99.98th percentile) so bright tip-focused Ca2+
    domes clearly stand out against the translucent granular shank.
    """
    gray = to_gray(img).astype(np.float32)
    lo = float(np.percentile(gray, 50.0)) + 4.0      # above the camera noise of the empty field
    hi = float(max(np.percentile(gray, 99.98), lo + 40.0))
    norm = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    # Slight gamma lift keeps granular shank visible while blazing bright at tips
    g = np.power(norm, 0.85)
    # Intense tip peaks get a subtle bright yellow-green fluorescence core
    core = np.clip((norm - 0.72) / 0.28, 0.0, 1.0) ** 1.4
    out = np.zeros((*gray.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(core * 110.0, 0.0, 255.0).astype(np.uint8)
    out[..., 1] = np.clip(g * 255.0, 0.0, 255.0).astype(np.uint8)
    out[..., 2] = np.clip(core * 65.0 + g * 18.0, 0.0, 255.0).astype(np.uint8)
    return out


def _merge_bf_fluo(bf_rgb: np.ndarray, fluo_rgb: np.ndarray) -> np.ndarray:
    """Blend grayscale brightfield base with additive green Ca2+ overlay."""
    bf_f = bf_rgb.astype(np.float32) * 0.74
    fl_f = fluo_rgb.astype(np.float32) * 1.02
    return np.clip(bf_f + fl_f, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the pollen_tube backend.

    1. 10x brightfield: grains and growing tubes
    2. Tip-focused Ca2+ fluorescence of the same moment (green)
    3. 40x brightfield: clear zone, streaming organelles and nuclei behind one tip
    4. Later, 10x composite: brightfield + Ca2+
    """
    from virtual_microscope.backends.pollen_tube import create_sim

    sim = create_sim(n_tubes=10, seed=seed)
    sim.auto_step = False  # decouple imaging from simulation stepping
    for _ in range(22):
        sim.step(dt=1.0)

    img1 = snap_channel(sim, mode=0).copy()
    img2 = _colorize_calcium(snap_channel(sim, mode=1))

    # the tip that lies closest to the middle of the field
    truth = sim.get_ground_truth()
    tips = np.array(truth["tip_positions"])
    far = np.hypot(*(tips - 256.0).T) + 1e3 * (np.array(truth["arc_lengths_px"]) < 50.0)
    i = int(np.argmin(far))
    back = 32.0 * np.array([np.cos(truth["headings_rad"][i]), np.sin(truth["headings_rad"][i])])
    home = sim.camera_offset.copy()
    sim.current_objectiv = 40
    sim.camera_offset[:] = tips[i] - back - 256.0
    img3 = snap_channel(sim, mode=0).copy()
    sim.current_objectiv = 10
    sim.camera_offset[:] = home

    for _ in range(60):
        sim.step(dt=1.0)
    img4 = _merge_bf_fluo(snap_channel(sim, mode=0), _colorize_calcium(snap_channel(sim, mode=1)))
    return [img1, img2, img3, img4]
