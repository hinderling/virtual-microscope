"""Showcase images for the two-pump Y-junction chemotaxis microfluidics backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import apply_cmap, snap_channel

# Authentic epifluorescence emission tints (deep luminous emerald fluorescein + cobalt-cyan DAPI)
_FLUORESCEIN_EMERALD = np.array([0.10, 0.98, 0.22], dtype=np.float32)
_DAPI_COBALT = np.array([0.16, 0.68, 1.00], dtype=np.float32)


def _norm_fixed(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)


def _merge_phase_fluo_dapi(
    bf_gray: np.ndarray,
    fluo_raw: np.ndarray,
    dapi_raw: np.ndarray,
    grad_lo: float,
    grad_hi: float,
    dapi_lo: float,
    dapi_hi: float,
) -> np.ndarray:
    """Rich, color-saturated phase-contrast + fluorescein + DAPI merge.

    Preserves crisp dark/bright phase-contrast cell & PDMS detail while keeping
    the laminar fluorescein stream richly saturated emerald green (matching
    real dual-channel phase/epifluorescence microscopy rather than washed-out pastel).
    """
    bf = bf_gray.astype(np.float32) / 255.0
    g_n = _norm_fixed(fluo_raw, grad_lo, grad_hi)
    d_n = _norm_fixed(dapi_raw, dapi_lo, dapi_hi)

    # Start from crisp slightly toned-down phase-contrast grayscale
    rgb = np.stack([bf, bf, bf], axis=-1) * 0.88

    # Where fluorescein is present, gently attenuate R & B while adding luminous green
    # so the dye stream glows vivid emerald without washing out cell contrast!
    rgb[:, :, 0] = rgb[:, :, 0] * (1.0 - 0.72 * g_n) + g_n * _FLUORESCEIN_EMERALD[0] * 0.42
    rgb[:, :, 1] = np.clip(rgb[:, :, 1] * (1.0 - 0.18 * g_n) + g_n * _FLUORESCEIN_EMERALD[1] * 0.72, 0.0, 1.0)
    rgb[:, :, 2] = rgb[:, :, 2] * (1.0 - 0.66 * g_n) + g_n * _FLUORESCEIN_EMERALD[2] * 0.42

    # Crisp cobalt-cyan DAPI nuclear highlight inside each crawling cell
    for c in range(3):
        rgb[:, :, c] = 1.0 - (1.0 - np.clip(rgb[:, :, c], 0.0, 1.0)) * (1.0 - np.clip(d_n * _DAPI_COBALT[c] * 0.88, 0.0, 1.0))

    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of two-pump Y-junction chemotaxis.

    1. Pure phase-contrast Y-junction PDMS chip + polarized crawling amoeboid cells
    2. Balanced co-flow (PumpTop=Medium, PumpBottom=Medium): fluorescein + DAPI + phase
       showing crisp laminar interface broadening downstream and cells migrating down
    3. Shifted pump ratio (PumpTop=Slow, PumpBottom=Fast): green chemoattractant stream
       shifts high upward and adherent cells re-polarize and migrate upward
    4. Stopped flow (PumpTop=Off, PumpBottom=Off): pure Fickian diffusion flattens the
       remaining fluorescein across the channel while cells disperse in random exploration
    """
    from virtual_microscope.backends.microfluidics import create_sim

    sim = create_sim(
        n_cells=36,
        channel_width=152,
        pump_top="Medium",
        pump_bottom="Medium",
        seed=seed,
        internal_scale=4,
    )
    sim.current_objectiv = 10
    sim._dof = sim._dof_table.get(10, 8.0)

    # Panel 1 & 2: Balanced co-flow (Medium / Medium) after brief chemotactic polarization
    for _ in range(16):
        sim.step(dt=1.0)

    bf1 = snap_channel(sim, mode=0, exposure=50.0)
    dapi1 = snap_channel(sim, mode=1, exposure=60.0)
    grad1 = snap_channel(sim, mode=2, exposure=55.0)

    dapi_lo, dapi_hi = 5.0, float(max(np.percentile(dapi1, 99.92), 145.0))
    grad_lo, grad_hi = 4.5, float(max(np.percentile(grad1, 99.80), 185.0))

    # Panel 1: Pure phase-contrast Y-junction + sculpted polarized crawling cells
    img1 = apply_cmap(bf1, "gray", stretch=False)

    # Panel 2: Balanced co-flow (Medium / Medium) — vibrant emerald fluorescein + DAPI + phase
    img2 = _merge_phase_fluo_dapi(bf1, grad1, dapi1, grad_lo, grad_hi, dapi_lo, dapi_hi)

    # Panel 3: Flip pump ratio (PumpTop=Slow, PumpBottom=Fast) -> green stream shifts UP
    # and adherent cells visibly re-polarize and migrate upward across the chamber
    sim.set_pump_rates(pump_top="Slow", pump_bottom="Fast")
    for _ in range(44):
        sim.step(dt=1.0)
    bf3 = snap_channel(sim, mode=0, exposure=50.0)
    dapi3 = snap_channel(sim, mode=1, exposure=60.0)
    grad3 = snap_channel(sim, mode=2, exposure=55.0)
    img3 = _merge_phase_fluo_dapi(bf3, grad3, dapi3, grad_lo, grad_hi, dapi_lo, dapi_hi)

    # Panel 4: STOP BOTH PUMPS (PumpTop=Off, PumpBottom=Off) on the same chip!
    # Advection halts (u=0) and remaining fluorescein diffuses via Fick's 2nd law
    # until the vertical gradient flattens and cells disperse in random exploration.
    sim.set_pump_rates(pump_top="Off", pump_bottom="Off")
    for _ in range(110):
        sim.step(dt=1.0)
    bf4 = snap_channel(sim, mode=0, exposure=50.0)
    dapi4 = snap_channel(sim, mode=1, exposure=60.0)
    grad4 = snap_channel(sim, mode=2, exposure=55.0)
    img4 = _merge_phase_fluo_dapi(bf4, grad4, dapi4, grad_lo, grad_hi, dapi_lo, dapi_hi)

    return [img1, img2, img3, img4]
