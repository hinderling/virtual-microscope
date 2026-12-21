"""Tests for 3D-lifting, progressively defocusing SLM laser-ablation debris in wound_healing."""

from __future__ import annotations

import os
import time

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np


def _oval_mask(shape: tuple[int, int] = (512, 512), center=(256, 256), axes=(80, 66)) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(mask, center, axes, -12.0, 0.0, 360.0, 255, -1)
    return mask


def test_slm_ablation_spawns_rich_debris_inside_mask():
    """SLM laser ablation immediately spawns ghosts, blebs, granules, and chromatin
    fragments inside the ablated mask near the coverslip (not a clean empty hole)."""
    from virtual_microscope.backends.wound_healing import setup_wound_healing

    core, sim = setup_wound_healing(
        n_cells=220, seed=7, wound_width=0, confluent=True, migration_speed=3.0, realtime=False
    )
    assert sim.get_laser_debris() == []

    mask = _oval_mask()
    core.setSLMImage("SLM", mask)
    core.displaySLMImage("SLM")

    deb = sim.get_laser_debris()
    assert len(deb) >= 30, f"Expected rich lysed debris population, got {len(deb)}"

    kinds = {d["kind"] for d in deb}
    assert {"ghost", "bleb", "granule", "chromatin"}.issubset(kinds)

    # Size ranges match physically realistic diameters (ghosts 8-22px, blebs 3-8px, granules 1.5-4px)
    ghosts = [d for d in deb if d["kind"] == "ghost"]
    blebs = [d for d in deb if d["kind"] == "bleb"]
    granules = [d for d in deb if d["kind"] == "granule"]
    assert all(3.8 <= d["r"] <= 11.2 for d in ghosts)
    assert all(1.5 <= d["r"] <= 4.1 for d in blebs)
    assert all(0.75 <= d["r"] <= 2.1 for d in granules)

    # Every spawned debris piece starts inside the ablated mask near the coverslip (0.2-1.0 um)
    inside_hits = 0
    for d in deb:
        ix = int(np.clip(round(d["x"]), 0, 511))
        iy = int(np.clip(round(d["y"]), 0, 511))
        if mask[iy, ix] > 0:
            inside_hits += 1
        assert 0.15 <= d["z_float"] <= 1.05
        assert d["alpha"] == 1.0
    assert inside_hits == len(deb), f"Expected all debris inside mask, got {inside_hits}/{len(deb)}"

    # Rendered phase-contrast frame immediately after ablation is NOT flat gray
    core.setConfig("Channel", "phase-contrast")
    core.setExposure(55.0)
    bf0 = core.snap()
    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))) > 0
    roi0 = bf0.astype(np.float32)
    assert float(roi0[eroded].std()) > 6.5, "Fresh ablated hole looks too flat/sterile"


def test_debris_3d_lift_lateral_drift_defocus_and_fade():
    """Laser debris steadily lifts off coverslip, drifts laterally, progressively
    defocuses (drops in high-frequency sharpness) & fades, and prunes cleanly."""
    from virtual_microscope.backends.wound_healing import setup_wound_healing

    core, sim = setup_wound_healing(
        n_cells=220, seed=11, wound_width=0, confluent=True, migration_speed=2.6, realtime=False
    )
    mask = _oval_mask()
    core.setSLMImage("SLM", mask)
    core.displaySLMImage("SLM")

    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))) > 0

    def _snap_metrics():
        core.setConfig("Channel", "phase-contrast")
        core.setExposure(55.0)
        img = core.snap().astype(np.float32)
        lap = cv2.Laplacian(img, cv2.CV_32F)
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        return float(img[eroded].std()), float(np.abs(lap[eroded]).mean()), float(grad[eroded].mean())

    deb0 = sim.get_laser_debris()
    z0 = float(np.mean([d["z_float"] for d in deb0]))
    drift0 = float(np.mean([np.hypot(d["x"] - d["x0"], d["y"] - d["y0"]) for d in deb0]))
    alpha0 = float(np.mean([d["alpha"] for d in deb0]))
    std0, lap0, grad0 = _snap_metrics()

    assert drift0 == 0.0
    assert alpha0 == 1.0

    for _ in range(10):
        sim.step(dt=1.0)
    deb10 = sim.get_laser_debris()
    z10 = float(np.mean([d["z_float"] for d in deb10]))
    drift10 = float(np.mean([np.hypot(d["x"] - d["x0"], d["y"] - d["y0"]) for d in deb10]))
    alpha10 = float(np.mean([d["alpha"] for d in deb10]))

    for _ in range(10):
        sim.step(dt=1.0)
    deb20 = sim.get_laser_debris()
    z20 = float(np.mean([d["z_float"] for d in deb20]))
    drift20 = float(np.mean([np.hypot(d["x"] - d["x0"], d["y"] - d["y0"]) for d in deb20]))
    alpha20 = float(np.mean([d["alpha"] for d in deb20]))
    std20, lap20, grad20 = _snap_metrics()

    # 3D lift, lateral dispersal, and fading
    assert z0 < z10 < z20
    assert z20 > z0 + 3.5
    assert 0.0 < drift10 < drift20
    assert drift20 > 3.0
    assert alpha0 > alpha10 > alpha20
    assert 0.10 < alpha20 < 0.70

    # Progressive optical defocus & contrast fade inside the ablated core
    assert lap20 < lap0 * 0.92, f"Expected Laplacian sharpness to drop: t0={lap0:.2f}, t20={lap20:.2f}"
    assert grad20 < grad0 * 0.80, f"Expected edge gradient to soften: t0={grad0:.2f}, t20={grad20:.2f}"
    assert std20 < std0 * 0.82, f"Expected debris contrast to fade: t0={std0:.2f}, t20={std20:.2f}"

    # Advance past max lifetime: all laser debris must be cleanly pruned
    for _ in range(35):
        sim.step(dt=1.0)
    assert sim.get_laser_debris() == []


def test_dapi_chromatin_debris_spawns_and_fades():
    """DAPI shows subtle dispersing lysed nuclear chromatin fragments right after
    ablation that defocus and fade cleanly as they float away."""
    from virtual_microscope.backends.wound_healing import setup_wound_healing

    core, sim = setup_wound_healing(
        n_cells=220, seed=19, wound_width=0, confluent=True, migration_speed=2.4, realtime=False
    )
    mask = _oval_mask()
    core.setSLMImage("SLM", mask)
    core.displaySLMImage("SLM")

    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))) > 0

    core.setConfig("Channel", "DAPI")
    core.setExposure(100.0)
    dapi0 = core.snap().astype(np.float32)
    p99_0 = float(np.percentile(dapi0[eroded], 99.0))
    intact_p99 = float(np.percentile(dapi0[mask == 0], 99.0))

    # Visible chromatin debris right after UV pulse, dimmer than intact nuclei
    assert p99_0 > 22.0, f"Expected dispersing DAPI chromatin debris at t=0, got p99={p99_0:.2f}"
    assert p99_0 < intact_p99 * 0.85

    # After 40 steps chromatin fragments have floated away and faded out
    for _ in range(40):
        sim.step(dt=1.0)
    dapi40 = core.snap().astype(np.float32)
    p99_40 = float(np.percentile(dapi40[eroded], 99.0))
    assert p99_40 < p99_0 * 0.55, f"Expected DAPI chromatin debris to fade: t0={p99_0:.2f}, t40={p99_40:.2f}"


def test_modular_transmitted_fields_reflect_defocusing_debris():
    """Modular optics OPD/absorbance/scatter reflect fresh lysed debris and fade cleanly."""
    from virtual_microscope.backends.wound_healing import create_sim

    sim = create_sim(n_cells=200, seed=23, wound_width=0, confluent=True, migration_speed=1.6)
    mask = _oval_mask()
    sim.apply_slm_mask(mask)

    inner_core = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(inner_core, (256, 256), 30, 1, -1)

    def _inner_scatter_and_opd():
        fields = sim._build_transmitted_fields_full()
        opd, absorb, scatter = fields[0], fields[1], fields[2]
        h, w = opd.shape
        er = cv2.resize(inner_core, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return float(opd[er].max()), float(scatter[er].std())

    opd0, sct_std0 = _inner_scatter_and_opd()
    assert opd0 > 0.15, f"Expected laser debris OPD signal in modular optics, got {opd0:.3f}"
    assert sct_std0 > 0.02, f"Expected laser debris scatter texture, got {sct_std0:.4f}"

    for _ in range(22):
        sim.step(dt=1.0)
    opd22, sct_std22 = _inner_scatter_and_opd()
    assert opd22 < opd0 * 0.75, f"Expected debris OPD to fade/defocus: t0={opd0:.3f}, t22={opd22:.3f}"
    assert sct_std22 < sct_std0 * 0.75, f"Expected debris scatter std to fade: t0={sct_std0:.4f}, t22={sct_std22:.4f}"

    for _ in range(35):
        sim.step(dt=1.0)
    assert sim.get_laser_debris() == []


def test_repeated_slm_ablations_spawn_waves_and_prune_without_leak():
    """Repeated SLM ablations spawn independent waves, stay memory-bounded,
    prune cleanly to zero, and clear on reset_sample()."""
    from virtual_microscope.backends.wound_healing import setup_wound_healing
    from virtual_microscope.backends.wound_healing.sim import _MAX_ACTIVE_LASER_DEBRIS

    core, sim = setup_wound_healing(
        n_cells=200, seed=31, wound_width=0, confluent=True, migration_speed=3.0, realtime=False
    )

    m1 = _oval_mask(center=(180, 256), axes=(48, 42))
    core.setSLMImage("SLM", m1)
    core.displaySLMImage("SLM")
    n1 = len(sim.get_laser_debris())
    assert n1 > 0

    for _ in range(8):
        sim.step(dt=1.0)

    m2 = _oval_mask(center=(335, 256), axes=(48, 42))
    core.setSLMImage("SLM", m2)
    core.displaySLMImage("SLM")
    deb_both = sim.get_laser_debris()
    event_ids = {d["event_id"] for d in deb_both}
    assert len(event_ids) == 2, f"Expected 2 distinct debris waves, got {event_ids}"
    assert len(deb_both) <= _MAX_ACTIVE_LASER_DEBRIS

    # Wave 1 has lifted higher than freshly spawned wave 2
    z_w1 = float(np.mean([d["z_float"] for d in deb_both if d["event_id"] == 0]))
    z_w2 = float(np.mean([d["z_float"] for d in deb_both if d["event_id"] == 1]))
    assert z_w1 > z_w2 + 1.0

    # Stepping 55 steps clears both waves completely (zero memory leak)
    for _ in range(55):
        sim.step(dt=1.0)
    assert sim.get_laser_debris() == []

    # Trigger another ablation and verify reset_sample() clears debris immediately
    core.setSLMImage("SLM", m1)
    core.displaySLMImage("SLM")
    assert len(sim.get_laser_debris()) > 0
    sim.reset_sample()
    assert sim.get_laser_debris() == []


def test_debris_renderer_fast_performance():
    """Multi-tier progressive defocus debris rendering stays fast."""
    from virtual_microscope.backends.wound_healing import create_sim
    from virtual_microscope.backends.wound_healing.sim import _render_laser_debris_phase

    sim = create_sim(n_cells=180, seed=5, wound_width=0, confluent=True)
    sim.apply_slm_mask(_oval_mask())
    for _ in range(10):
        sim.step(dt=1.0)

    laser = [d for d in sim._wound_sparse_debris if d.get("source") == "laser"]
    bare = np.ones((512, 512), dtype=np.float32)

    # Warmup + median timing
    _ = _render_laser_debris_phase(laser, 512, 512, 1, bare)
    times_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        out = _render_laser_debris_phase(laser, 512, 512, 1, bare)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert out.shape == (512, 512) and out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert float(np.median(times_ms)) < 12.0, f"Debris render too slow: {np.median(times_ms):.2f} ms"
