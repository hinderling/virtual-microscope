"""Showcase images for the neuron backend (DIV 14 primary hippocampal neurons)."""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope._showcase_utils import apply_cmap, snap_channel

# Linear scientific widefield EGFP / GCaMP6f & mScarlet3 / Synaptophysin LUTs
_GFP_MID = np.array([38.0, 228.0, 66.0], dtype=np.float32)
_GFP_HI = np.array([188.0, 255.0, 192.0], dtype=np.float32)
_SYN_MID = np.array([242.0, 52.0, 210.0], dtype=np.float32)
_SYN_HI = np.array([255.0, 196.0, 246.0], dtype=np.float32)
_TRAIL_MID = np.array([255.0, 148.0, 64.0], dtype=np.float32)


def _tint_linear_fluo(
    gray: np.ndarray,
    mid: np.ndarray,
    hi: np.ndarray,
    gain: float = 1.12,
    floor: float = 2.0,
) -> np.ndarray:
    """Linear fluorescence tint with gentle highlight desaturation (preserves 3D nuclear shading)."""
    norm = np.clip((gray.astype(np.float32) - floor) / 245.0 * gain, 0.0, 1.0)
    peak = np.clip((norm - 0.72) / 0.28, 0.0, 1.0) ** 1.5
    rgb = norm[..., None] * mid[None, None, :]
    rgb = rgb * (1.0 - 0.35 * peak[..., None]) + (peak[..., None] * hi[None, None, :]) * 0.35
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _screen_merge(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Photographic additive/screen merge that keeps juxtaposed spines & boutons crisp."""
    af = a.astype(np.float32) / 255.0
    bf = b.astype(np.float32) / 255.0
    out = 1.0 - (1.0 - af) * (1.0 - bf)
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB panels of the neuron backend.

    1. Phase-contrast living DIV 14 hippocampal culture over an astrocyte feeder carpet
       (phase-bright somata with nucleoli, dendrites, axon bundles, glia, debris, microglia).
    2. MAP2-GFP / GCaMP6f (green) + Synaptophysin (magenta) 2-channel fluorescence merge
       with dark nuclei, faint spines and boutons strung along axons and dendrites.
    3. SLM ChR2 optogenetic stimulation & propagating synaptic cascade (cyan optical
       target ring over the stimulated neuron, its postsynaptic partners light up as well).
    4. High-mag 20x Bicuculline (GABA_A block) synchronized burst + live bidirectional
       axonal synaptophysin vesicular transport trails along crossing axons.
    """
    from virtual_microscope.backends.neuron import create_sim

    sim = create_sim(n_neurons=8, world_size=512, seed=seed, internal_scale=4)

    # ── 1. Phase-contrast living hippocampal culture over astrocyte carpet ──
    bf = snap_channel(sim, mode=0, exposure=50.0)
    img1 = apply_cmap(bf, "gray", stretch=False)

    # ── 2. MAP2-GFP (green) + Synaptophysin (magenta) 2-channel merge ──
    map2 = snap_channel(sim, mode=1, exposure=52.0)
    syn = snap_channel(sim, mode=2, exposure=52.0)
    gfp_rgb = _tint_linear_fluo(map2, _GFP_MID, _GFP_HI, gain=1.15)
    syn_rgb = _tint_linear_fluo(syn, _SYN_MID, _SYN_HI, gain=1.16)
    img2 = _screen_merge(gfp_rgb, syn_rgb)

    # ── 3. SLM ChR2 Optogenetic Stimulation & Synaptic Cascade ──
    sim_slm = create_sim(n_neurons=8, world_size=512, seed=seed, internal_scale=4)
    # No spontaneous activity in this panel: everything that lights up was set off by the light
    sim_slm.enable_calcium_activity(frequency=0.0)
    sim_slm.step(2.0)
    adj = sim_slm.get_connectivity_ground_truth().get("adjacency", {})
    # Choose a well-connected excitatory neuron near the center
    candidates = [
        i for i, n in enumerate(sim_slm.neurons)
        if not n.get("inhibitory", False) and len(adj.get(i, [])) >= 1
    ]
    target_idx = max(
        candidates,
        key=lambda i: (
            len(adj.get(i, [])),
            -abs(sim_slm.neurons[i]["soma_x"] - 256.0) - abs(sim_slm.neurons[i]["soma_y"] - 256.0),
        ),
    ) if candidates else 0
    tgt = sim_slm.neurons[target_idx]
    tx, ty = int(round(tgt["soma_x"])), int(round(tgt["soma_y"]))
    spot_r = int(round(tgt["soma_r"] * 1.45))

    slm_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(slm_mask, (tx, ty), spot_r, 255, -1)
    sim_slm.apply_slm_mask(slm_mask)
    sim_slm.step(0.5)
    sim_slm.apply_slm_mask(np.zeros((512, 512), dtype=np.uint8))
    sim_slm.step(0.1)

    map2_fire = snap_channel(sim_slm, mode=1, exposure=55.0)
    syn_fire = snap_channel(sim_slm, mode=2, exposure=46.0)
    fire_rgb = _screen_merge(
        _tint_linear_fluo(map2_fire, _GFP_MID, _GFP_HI, gain=1.18),
        _tint_linear_fluo(syn_fire, _SYN_MID, _SYN_HI, gain=0.88),
    )
    # Subtle translucent 470 nm cyan-blue ChR2 SLM stimulation spot + crisp optical ring
    img3 = fire_rgb.astype(np.float32)
    yy, xx = np.ogrid[:512, :512]
    r2 = (xx - tx) ** 2 + (yy - ty) ** 2
    disc = np.exp(-0.5 * r2 / float((spot_r * 0.95) ** 2))
    ring = np.exp(-0.5 * ((np.sqrt(r2) - spot_r) / 1.4) ** 2)
    cyan = np.array([45.0, 195.0, 255.0], dtype=np.float32)
    img3 += (0.18 * disc[..., None] + 0.55 * ring[..., None]) * cyan[None, None, :]
    img3 = np.clip(img3, 0.0, 255.0).astype(np.uint8)

    # ── 4. 20x High-Mag Bicuculline Burst + Live Bidirectional Axonal Vesicle Transport ──
    sim_tr = create_sim(n_neurons=8, world_size=512, seed=seed, internal_scale=4)
    sim_tr.current_objectiv = 20
    sim_tr._dof = sim_tr._dof_table.get(20, 3.0)
    # Center 20x FOV on a central pyramidal/multipolar neuron cluster
    cx = float(np.clip(tgt["soma_x"] - 256.0, -128.0, 128.0))
    cy = float(np.clip(tgt["soma_y"] - 256.0, -128.0, 128.0))
    sim_tr.camera_offset = np.array([cx, cy], dtype=np.float64)

    # Apply Bicuculline (GABA_A block) via Perfusion pharmacology to drive synchronized burst
    sim_tr.state_devices["Perfusion"] = {"state": 5, "label": "Drug_B"}
    sim_tr.step(3.0)
    # Wait for the next network burst, and take the picture at its height
    for _ in range(200):
        sim_tr.step(0.1)
        if np.median(sim_tr._ca_levels) > 0.45:
            break

    # Capture 6 short time-lapse frames of synaptophysin to reveal crisp bidirectional vesicle tracks!
    syn_frames = []
    for k in range(6):
        syn_frames.append(snap_channel(sim_tr, mode=2, exposure=54.0).astype(np.float32))
        if k < 5:
            sim_tr.step(0.55)

    # Isolate moving vesicle packets (difference from temporal median) -> subtle warm amber comet trails
    syn_static = np.median(np.stack(syn_frames, axis=0), axis=0)
    trail_accum = np.zeros_like(syn_static)
    weights = [0.28, 0.42, 0.58, 0.76, 0.92, 0.0]
    for f_syn, w_tr in zip(syn_frames, weights):
        if w_tr > 0.0:
            mov = np.maximum(f_syn - syn_static - 6.0, 0.0)
            trail_accum = np.maximum(trail_accum, mov * w_tr)

    map2_20x = snap_channel(sim_tr, mode=1, exposure=54.0)
    syn_now = syn_frames[-1].astype(np.uint8)
    gfp_20x = _tint_linear_fluo(map2_20x, _GFP_MID, _GFP_HI, gain=1.15)
    syn_20x = _tint_linear_fluo(syn_now, _SYN_MID, _SYN_HI, gain=1.18)
    trail_rgb = _tint_linear_fluo(
        np.clip(trail_accum * 1.45, 0.0, 255.0).astype(np.uint8),
        _TRAIL_MID,
        np.array([255.0, 240.0, 195.0], dtype=np.float32),
        gain=1.10,
        floor=0.0,
    )
    img4 = _screen_merge(_screen_merge(gfp_20x, syn_20x), trail_rgb)

    return [img1, img2, img3, img4]
