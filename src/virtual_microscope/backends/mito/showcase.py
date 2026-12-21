"""Showcase images for the mito backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel


def compose_mito_tmrm_rgb(
    mito_green: np.ndarray,
    tmrm_red: np.ndarray,
    dapi_blue: np.ndarray | None = None,
) -> np.ndarray:
    """Compose authentic 60x confocal dual-color MitoTracker Green + TMRM
    (plus optional DAPI) RGB image with rich emerald/gold/amber-orange contrast."""
    g = np.clip((mito_green.astype(np.float32) - 1.5) / 210.0, 0.0, 1.35)
    r = np.clip((tmrm_red.astype(np.float32) - 1.5) / 210.0, 0.0, 1.35)

    # Smooth confocal gamma preserving delicate peripheral filaments & warm depth haze
    g_c = np.power(g, 0.90)
    r_c = np.power(r, 0.92)

    # Pure emerald MitoTracker Green + rich burnt orange-vermilion TMRM -> vivid green/gold/orange-red
    red = 0.05 * g_c + 1.04 * r_c
    grn = 0.94 * g_c + 0.24 * r_c
    blu = 0.05 * g_c + 0.02 * r_c

    if dapi_blue is not None:
        b = np.power(np.clip((dapi_blue.astype(np.float32) - 3.0) / 225.0, 0.0, 1.15), 0.92)
        red = np.maximum(red, 0.08 * b)
        grn = np.maximum(grn, 0.42 * b)
        blu = np.maximum(blu, 0.96 * b)

    # Gentle rational highlight roll-off preserves color saturation without neon yellow clipping
    rgb = np.stack([red, grn, blu], axis=-1)
    over = np.maximum(rgb - 0.82, 0.0)
    rgb = np.minimum(rgb, 0.82) + 0.18 * (1.0 - np.exp(-over / 0.42))
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the multi-cell mito backend.

    1. 60x Confocal MitoTracker Green + TMRM dual-color multi-cell network (baseline)
    2. Phase-contrast brightfield overview of the neighboring spread cells
    3. CCCP uncoupling (Perfusion=Drug): fragmented beaded puncta & collapsed TMRM
    4. CCCP Washout recovery (Perfusion=Wash) + DAPI: re-fused golden-green reticulum & nuclei
    """
    from virtual_microscope.backends.mito import create_sim

    sim = create_sim(
        world_size=512,
        n_tubules=580,
        n_cells=3,
        fission_rate=0.04,
        fusion_rate=0.04,
        fixed_dt=1.5,
        seed=seed,
        internal_scale=4,
    )
    sim.auto_step = False

    # 1 — Hero 60x dual-color confocal MitoTracker Green + TMRM (baseline multi-cell field)
    mt0 = snap_channel(sim, mode=2, exposure=68.0)
    tm0 = snap_channel(sim, mode=3, exposure=68.0)
    img1 = compose_mito_tmrm_rgb(mt0, tm0)

    # 2 — Phase-contrast brightfield of the multi-cell monolayer
    bf0 = snap_channel(sim, mode=0, exposure=50.0)
    img2 = apply_cmap(bf0, "gray", stretch=False)

    # 3 — CCCP uncoupling via Perfusion=Drug -> depolarization + tubular fragmentation
    sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
    for _ in range(28):
        sim.step()
    mt_cccp = snap_channel(sim, mode=2, exposure=84.0)
    tm_cccp = snap_channel(sim, mode=3, exposure=68.0)
    img3 = compose_mito_tmrm_rgb(mt_cccp, tm_cccp)

    # 4 — CCCP Washout recovery via Perfusion=Wash -> re-fusion + restored TMRM + DAPI nuclei
    sim.state_devices["Perfusion"] = {"state": 6, "label": "Wash"}
    for _ in range(32):
        sim.step()
    mt_rec = snap_channel(sim, mode=2, exposure=78.0)
    tm_rec = snap_channel(sim, mode=3, exposure=82.0)
    dapi = snap_channel(sim, mode=1, exposure=50.0)
    img4 = compose_mito_tmrm_rgb(mt_rec, tm_rec, dapi_blue=dapi)

    return [img1, img2, img3, img4]
