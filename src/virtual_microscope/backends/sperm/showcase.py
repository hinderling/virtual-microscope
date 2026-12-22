"""Showcase images for the elastohydrodynamic 3D sperm CASA backend.

Generates 4 pure-microscopy 512x512 RGB frames (no text, no UI chrome):
  1. 20x CASA negative phase-contrast swimming field with 3D Z-depth blur,
     luminous pyriform heads, edge-on 3D roll flashes, and sinusoidal flagella.
  2. 40x high-magnification negative phase-contrast close-up resolving the
     translucent acrosomal cap, brighter posterior nuclear dome, thicker
     mitochondrial midpiece sheath, tapered principal/end piece, and Z-defocus.
  3. 40x brightfield/phase + Hoechst/DAPI composite showing crisp royal-blue
     posterior nuclear chromatin staining (authentic acrosomal exclusion) and
     3D head-roll narrowing.
  4. 20x Perfusion=Drug_B (capacitation bicarbonate-caffeine) hyperactivated
     CASA stroboscopic negative phase-contrast showing vigorous high-amplitude
     asymmetric whip flagella and star-spin / figure-8 swimming trajectories.
"""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_cmap,
    snap_channel,
)
from virtual_microscope.pipeline.transmitted_optics import TransmittedOpticsEngine

# Authentic Hoechst / DAPI deep royal-blue LUT (matching sperm_bf_fluo reference)
_DAPI_BLUE = (26.0, 78.0, 248.0)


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
        in_box = (np.abs(dx) < fov_world * 0.40) & (np.abs(dy) < fov_world * 0.40)
        idx = np.flatnonzero(in_box)
        count = len(idx)
        # Prefer clusters with several sharp in-focus heads near focal_plane
        in_focus = int(np.sum(np.abs(sim._head_z[idx] - sim.focal_plane) < 2.2)) if count else 0
        score = float(count) + 0.45 * float(in_focus) - 0.002 * np.hypot(cx - 256.0, cy - 256.0)
        if min_sep > 0.0 and count >= 2:
            px = xs[idx]
            py = ys[idx]
            dmat = np.hypot(px[:, None] - px[None, :], py[:, None] - py[None, :])
            np.fill_diagonal(dmat, 1e6)
            overlaps = float(np.sum(dmat < min_sep)) * 0.5
            score -= 1.8 * overlaps
        if score > best_score:
            best_score = score
            best_cx, best_cy = cx, cy

    return np.array([
        best_cx - sim.viewport_width / 2.0,
        best_cy - sim.viewport_height / 2.0,
    ])


def _colorize_dapi(dapi_gray: np.ndarray) -> np.ndarray:
    """Map raw DAPI fluorescence frame to crisp royal-blue on clean dark background."""
    f = dapi_gray.astype(np.float32)
    lo = float(np.percentile(f, 5.0))
    hi = max(float(np.percentile(f, 99.96)), lo + 130.0)
    norm = np.clip((f - lo) / (hi - lo), 0.0, 1.0) ** 0.90
    out = np.empty((*dapi_gray.shape, 3), dtype=np.uint8)
    out[..., 0] = np.clip(norm * _DAPI_BLUE[0], 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(norm * _DAPI_BLUE[1], 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(norm * _DAPI_BLUE[2], 0, 255).astype(np.uint8)
    return out


def _blend_bf_dapi(bf_gray: np.ndarray, dapi_gray: np.ndarray) -> np.ndarray:
    """Photorealistic brightfield/positive-phase + Hoechst/DAPI nuclear overlay."""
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
    """Synthesize clean neutral brightfield/positive-phase base from OpticalPathField."""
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
    # Blend brightfield clarity with subtle phase membrane rim relief (matching sperm_bf_fluo)
    mix = 0.62 * bf + 0.38 * ph
    return np.clip(mix, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the sperm CASA backend."""
    from virtual_microscope.backends.sperm import create_sim

    # High-density 512x512 chamber so 20x (1/4 area) displays ~28-32 swimmers
    # matching real 20x CASA negative phase-contrast micrographs.
    sim = create_sim(n_sperm=112, seed=seed)
    sim.auto_step = False
    for _ in range(4):
        sim.step(dt=0.35)

    # ── Panel 1: 20x CASA negative phase-contrast swimming field with Z-blur ──
    sim.current_objectiv = 20
    sim._dof = sim._dof_table.get(20, 4.0)
    sim.focal_plane = 0.0
    sim.camera_offset = _best_cluster_offset(sim, fov_world=256.0, min_sep=11.0)
    neg20 = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(neg20, "gray", stretch=False)

    # ── Panel 2: 40x close-up (pyriform heads, midpieces, flagella, Z-defocus) ──
    sim.current_objectiv = 40
    sim._dof = sim._dof_table.get(40, 1.5)
    sim.focal_plane = 0.0
    sim.camera_offset = _best_cluster_offset(sim, fov_world=128.0, min_sep=16.0)
    neg40 = snap_channel(sim, mode=0, exposure=50.0)
    img2 = apply_cmap(neg40, "gray", stretch=False)

    # ── Panel 3: 40x brightfield/phase + Hoechst/DAPI posterior nuclear composite ──
    bf40 = _render_brightfield_phase_base(sim, seed=seed)
    dapi40 = snap_channel(sim, mode=1, exposure=100.0)
    img3 = _blend_bf_dapi(bf40, dapi40)

    # ── Panel 4: 20x Perfusion=Drug_B hyperactivated whip trajectories (stroboscopic CASA) ──
    sim_h = create_sim(n_sperm=92, seed=seed + 5)
    sim_h.auto_step = False
    sim_h.state_devices["Perfusion"] = {"state": "5", "label": "Drug_B"}
    for _ in range(14):
        sim_h.step(dt=0.5)
    sim_h.current_objectiv = 20
    sim_h._dof = sim_h._dof_table.get(20, 4.0)
    sim_h.focal_plane = 0.0
    sim_h.camera_offset = _best_cluster_offset(sim_h, fov_world=256.0, min_sep=13.0)

    # Authentic CASA multi-exposure stroboscopic capture: 6 sequential frames
    # reveal sweeping asymmetric hyperactivated whip & figure-8 trajectories
    bg_est = float(sim_h._renderer.PHASE_BG)
    strobe_frames: list[np.ndarray] = []
    for _ in range(6):
        strobe_frames.append(snap_channel(sim_h, mode=0, exposure=50.0).astype(np.float32))
        sim_h.step(dt=0.32)

    # Subtle fading multi-exposure trail in cool silver-cyan + crisp final white exposure
    latest = strobe_frames[-1]
    trail = np.zeros_like(latest)
    weights = (0.14, 0.21, 0.30, 0.42, 0.56)
    for w_k, fr_k in zip(weights, strobe_frames[:-1]):
        sig_k = np.maximum(fr_k - (bg_est + 10.0), 0.0)
        trail = np.maximum(trail, w_k * sig_k)

    # Render clean monochrome-tinted stroboscopic CASA negative phase-contrast
    comp = np.empty((*latest.shape, 3), dtype=np.float32)
    comp[..., 0] = np.maximum(latest, bg_est + 0.78 * trail)
    comp[..., 1] = np.maximum(latest, bg_est + 0.96 * trail)
    comp[..., 2] = np.maximum(latest, bg_est + 1.12 * trail)
    img4 = np.clip(comp, 0.0, 255.0).astype(np.uint8)

    return [img1, img2, img3, img4]
