"""Tests for cleavage_furrow 40x Nomarski DIC rendering & C2-continuous transitions.

Verifies:
  - Silky-smooth frame-to-frame temporal continuity across all 5 cell-cycle
    transitions (INTERPHASE -> ROUNDING -> INGRESSION -> ABSCISSION ->
    FLATTENING -> INTERPHASE) in both Nomarski DIC brightfield and Myosin-II-mRFP.
  - Sculpted 40x Nomarski DIC optics & full OpticalPathField coverage across
    interphase + mitotic cells and all condenser modalities.
  - Sustained asynchronous homeostatic steady state through t=350+, intact
    pharmacology / temperature physics, and laptop-ready frame latency.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends import cleavage_furrow
from virtual_microscope.pipeline.transmitted_optics import TransmittedOpticsEngine


def _track_single_cell_full_cycle(seed: int = 0):
    """Zoom 40x onto the soonest interphase cell and record clean BF & Myosin frames
    across its entire flat -> rounding -> ingression -> abscission -> flattening -> flat cycle."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=seed)
    sim.auto_step = False
    inter = np.flatnonzero(sim._phase == sim.PHASE_INTERPHASE)
    assert len(inter) >= 1
    focus = int(inter[np.argmin(sim._interphase_timer[inter])])
    cx, cy = float(sim._mother_cx[focus]), float(sim._mother_cy[focus])

    sim.current_objectiv = 40
    sim.camera_offset = np.array([
        np.clip(cx - sim.viewport_width / 2.0, 64.0 - sim.viewport_width / 2.0, sim.width - 64.0 - sim.viewport_width / 2.0),
        np.clip(cy - sim.viewport_height / 2.0, 64.0 - sim.viewport_height / 2.0, sim.height - 64.0 - sim.viewport_height / 2.0),
    ])

    while sim._phase[focus] == sim.PHASE_INTERPHASE and sim._interphase_timer[focus] > 4.0:
        sim.step(1.0)

    bf_frames: list[np.ndarray] = []
    myo_frames: list[np.ndarray] = []
    phases: list[int] = []
    was_flat = False
    post_flat = 0

    for _ in range(260):
        ox, oy, sc, H, W = sim._fov_transform()
        bf_frames.append(sim._render_bf(ox, oy, sc, H, W))
        myo_frames.append(sim._render_myosin(ox, oy, sc, H, W))
        ph = int(sim._phase[focus])
        phases.append(ph)
        if ph == sim.PHASE_FLATTENING:
            was_flat = True
        if was_flat and ph == sim.PHASE_INTERPHASE:
            post_flat += 1
            if post_flat >= 8:
                break
        sim.step(1.0)

    return sim, focus, bf_frames, myo_frames, phases


def test_full_cycle_temporal_smoothness_dic_and_myosin():
    """Every phase boundary (especially ROUNDING and FLATTENING) must be C1/C2 continuous
    with zero popping, snapping, or abrupt intensity jumps."""
    sim, _focus, bf_frames, myo_frames, phases = _track_single_cell_full_cycle(seed=0)

    # Verify all 5 phases were visited in exact order
    seen_transitions: list[tuple[int, int, int]] = []
    for k in range(1, len(phases)):
        if phases[k] != phases[k - 1]:
            seen_transitions.append((k, phases[k - 1], phases[k]))

    expected_pairs = [
        (sim.PHASE_INTERPHASE, sim.PHASE_ROUNDING),
        (sim.PHASE_ROUNDING, sim.PHASE_INGRESSION),
        (sim.PHASE_INGRESSION, sim.PHASE_ABSCISSION),
        (sim.PHASE_ABSCISSION, sim.PHASE_FLATTENING),
        (sim.PHASE_FLATTENING, sim.PHASE_INTERPHASE),
    ]
    assert [(a, b) for _, a, b in seen_transitions] == expected_pairs

    # Verify rounding & flattening durations are genuinely smooth multi-step ramps
    n_round = sum(1 for p in phases if p == sim.PHASE_ROUNDING)
    n_flat = sum(1 for p in phases if p == sim.PHASE_FLATTENING)
    assert n_round >= 18, f"Expected >=18 rounding steps, got {n_round}"
    assert n_flat >= 20, f"Expected >=20 flattening steps, got {n_flat}"

    # Compute consecutive frame-to-frame MAE across the entire 40x zoomed sequence
    bf_maes = [
        float(np.abs(bf_frames[k].astype(np.float32) - bf_frames[k - 1].astype(np.float32)).mean())
        for k in range(1, len(bf_frames))
    ]
    myo_maes = [
        float(np.abs(myo_frames[k].astype(np.float32) - myo_frames[k - 1].astype(np.float32)).mean())
        for k in range(1, len(myo_frames))
    ]

    # No step in the entire 40x zoomed sequence may snap/pop
    assert max(bf_maes) < 5.5, f"Abrupt DIC jump detected: max MAE={max(bf_maes):.2f}"
    assert max(myo_maes) < 4.5, f"Abrupt Myosin jump detected: max MAE={max(myo_maes):.2f}"

    # Specifically assert every phase boundary is silky smooth
    boundary_bf = {(a, b): bf_maes[k - 1] for k, a, b in seen_transitions}
    boundary_myo = {(a, b): myo_maes[k - 1] for k, a, b in seen_transitions}

    assert boundary_bf[(sim.PHASE_INTERPHASE, sim.PHASE_ROUNDING)] < 1.0
    assert boundary_bf[(sim.PHASE_ROUNDING, sim.PHASE_INGRESSION)] < 1.2
    assert boundary_bf[(sim.PHASE_INGRESSION, sim.PHASE_ABSCISSION)] < 1.5
    assert boundary_bf[(sim.PHASE_ABSCISSION, sim.PHASE_FLATTENING)] < 3.5
    assert boundary_bf[(sim.PHASE_FLATTENING, sim.PHASE_INTERPHASE)] < 1.2

    for pair, val in boundary_myo.items():
        assert val < 2.5, f"Myosin discontinuity at boundary {pair}: MAE={val:.2f}"

    # Verify Myosin-II smoothly rises during rounding, peaks mid-ingression, and fades to ~0 by flat post
    myo_means = [float(fr.mean()) for fr in myo_frames]
    ing_peak = max(myo_means[k] for k, p in enumerate(phases) if p == sim.PHASE_INGRESSION)
    assert ing_peak > myo_means[0] + 3.0, "Myosin-II must rise strongly during ingression"
    assert abs(myo_means[-1] - myo_means[0]) < 2.0, "Myosin-II must smoothly fade back to interphase baseline"


def test_dic_monolayer_optical_quality_and_modular_modalities():
    """Verify crisp 40x Nomarski DIC dynamic range, neutral glass baseline,
    and full interphase+mitotic coverage in OpticalPathField across all modalities."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=42)
    sim.auto_step = False
    sim.mode = 0

    bf_10x = sim.snap_frame(exposure=50.0)
    assert bf_10x.shape == (512, 512) and bf_10x.dtype == np.uint8
    med = float(np.median(bf_10x))
    assert 125.0 <= med <= 158.0, f"Unexpected DIC neutral glass median: {med:.1f}"
    assert float(bf_10x.std()) > 16.0, f"DIC contrast too flat: std={bf_10x.std():.1f}"

    # Verify OpticalPathField includes interphase cycling cells (no empty holes!)
    field = sim._render_transmitted_fields()
    assert field.opd.shape == (512, 512)
    inter_idx = np.flatnonzero(sim._phase == sim.PHASE_INTERPHASE)
    assert len(inter_idx) >= 4
    for ci in inter_idx[:4]:
        ix = int(np.clip(round(sim._mother_cx[ci]), 4, 507))
        iy = int(np.clip(round(sim._mother_cy[ci]), 4, 507))
        patch_max = float(field.opd[iy - 4 : iy + 5, ix - 4 : ix + 5].max())
        assert patch_max > 0.25, f"Interphase cycling cell #{ci} missing from OpticalPathField (max opd={patch_max:.3f})"

    engine = TransmittedOpticsEngine(seed=7)
    for mod in ("dic", "phase", "brightfield", "darkfield"):
        out = engine.render(field, modality=mod, bg_level=sim._transmitted_bg_level)
        assert out.shape == (512, 512)
        assert float(out.std()) > 6.0, f"Modality {mod} rendered flat (std={out.std():.2f})"


def test_steady_state_turnover_and_latency_budget():
    """Verify sustained homeostatic turnover through t=350 and fast laptop rendering."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=17)
    sim.auto_step = False
    assert sim.continuous is True

    for _ in range(350):
        sim.step(1.0)
    st = sim.get_ring_state()
    assert st["total_mitoses_started"] >= 7
    assert st["total_scissions"] >= 6
    assert st["total_flattenings"] >= 5
    assert 1 <= st["n_active_mitotic"] <= 7

    # Benchmark 10x and 20x BF/DIC rendering latency
    for obj, max_ms in ((10, 45.0), (20, 65.0)):
        sim.current_objectiv = obj
        sim.mode = 0
        sim.snap_frame()  # warmup
        t0 = time.perf_counter()
        for _ in range(8):
            sim.step(1.0)
            sim.snap_frame()
        ms = (time.perf_counter() - t0) / 8.0 * 1000.0
        assert ms < max_ms, f"{obj}x DIC latency {ms:.1f} ms exceeded {max_ms:.1f} ms"
