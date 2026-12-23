"""Round 2 structural rework tests for mito, spt, and gel_doc backends."""

from __future__ import annotations

import os
import time

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np
import pytest


# ── 1. mito: Multi-cell confocal MitoTracker + TMRM + reversible CCCP ───────


def test_mito_multicell_and_tmrm_channel_unimmcore():
    """MitoSim builds 3-5 spread cells and exposes brightfield, DAPI, MitoTracker, TMRM."""
    from virtual_microscope.backends.mito import setup_mito

    core, sim = setup_mito(seed=0)
    try:
        sim.auto_step = False
        gt = sim.get_ground_truth()
        assert 3 <= gt["n_cells"] <= 5
        assert gt["n_tubules"] >= 200

        channels = list(core.getAvailableConfigs("Channel"))
        assert set(channels) == {"brightfield", "DAPI", "MitoTracker", "TMRM"}

        frames = {}
        for ch in channels:
            core.setConfig("Channel", ch)
            core.setExposure(60.0)
            core.snapImage()
            img = core.getImage()
            assert img.shape == (512, 512)
            assert img.dtype == np.uint8
            frames[ch] = img

        # MitoTracker and TMRM both show rich tubular structure & differ spatially
        assert float(frames["MitoTracker"].max()) > 140
        assert float(frames["TMRM"].max()) > 140
        assert float(np.abs(frames["MitoTracker"].astype(float) - frames["TMRM"].astype(float)).mean()) > 1.5

        # DAPI cleanly labels multiple nuclei (>= 3 distinct connected nuclear regions)
        import cv2
        nuc_bin = (frames["DAPI"] > 60).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(nuc_bin)
        big_nuclei = [i for i in range(1, n_lbl) if stats[i, cv2.CC_STAT_AREA] >= 600]
        assert len(big_nuclei) >= 3
    finally:
        core.unloadAllDevices()


def test_mito_continuous_steady_state_and_reversible_cccp_washout():
    """Baseline fission/fusion stays in steady state; CCCP fragments & depolarizes TMRM;
    Wash and Off cleanly re-fuse tubules and restore Δψm."""
    from virtual_microscope.backends.mito import create_sim

    sim = create_sim(n_tubules=240, n_cells=3, fixed_dt=1.5, seed=3)
    sim.auto_step = False

    # 1. Baseline steady state over 40 steps: remains tubular with Δψm = 1.0
    for _ in range(40):
        sim.step()
    st_base = sim.get_network_state()
    assert st_base["membrane_potential"] == pytest.approx(1.0, abs=0.01)
    assert st_base["mean_length"] >= 7.0
    sim.mode = 3
    tmrm_base = float(sim.snap_frame(exposure=65.0).mean())

    # 2. Perfusion=Drug (CCCP) -> strong depolarization + fragmentation
    sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
    for _ in range(28):
        sim.step()
    st_cccp = sim.get_network_state()
    assert st_cccp["membrane_potential"] < 0.15
    assert st_cccp["mean_length"] < st_base["mean_length"] * 0.55
    assert st_cccp["n_fragments"] > st_base["n_fragments"] * 1.8
    sim.mode = 3
    tmrm_cccp = float(sim.snap_frame(exposure=65.0).mean())
    assert tmrm_cccp < tmrm_base * 0.35

    # 3. Perfusion=Wash -> recovers Δψm AND re-fuses tubules back toward baseline
    sim.state_devices["Perfusion"] = {"state": 6, "label": "Wash"}
    for _ in range(36):
        sim.step()
    st_wash = sim.get_network_state()
    assert st_wash["membrane_potential"] > 0.90
    assert st_wash["mean_length"] > st_cccp["mean_length"] * 2.0
    sim.mode = 3
    tmrm_wash = float(sim.snap_frame(exposure=65.0).mean())
    assert tmrm_wash > tmrm_cccp * 2.5

    # 4. Also verify Perfusion=Off triggers washout recovery
    sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
    for _ in range(18):
        sim.step()
    assert sim.get_network_state()["membrane_potential"] < 0.25
    sim.state_devices["Perfusion"] = {"state": 0, "label": "Off"}
    for _ in range(40):
        sim.step()
    assert sim.get_network_state()["membrane_potential"] > 0.85


# ── 1b. mito: continuity, step-size independence and bodies that do not overlap ──


def _mito_sim(**kw):
    from virtual_microscope.backends.mito import create_sim

    sim = create_sim(**kw)
    sim.auto_step = False
    return sim


def test_mito_motion_is_continuous_and_nothing_pops():
    """Frame to frame the image changes smoothly: no object appears, vanishes or jumps."""
    sim = _mito_sim(n_tubules=300, n_cells=3, fixed_dt=0.0, seed=4)
    for _ in range(30):
        sim.step(1.0)
    sim.mode = 2
    prev = sim.snap_frame(exposure=60.0).astype(np.float32)
    peaks = []
    for _ in range(40):
        sim.step(0.5)
        cur = sim.snap_frame(exposure=60.0).astype(np.float32)
        d = np.abs(cur - prev)
        # the largest change in any 5x5 neighbourhood, so camera noise does not count
        peaks.append(float(cv2.blur(d, (5, 5)).max()))
        prev = cur
    peaks = np.array(peaks)
    assert peaks.max() < 2.5 * np.median(peaks) + 12.0, f"a jump: {peaks}"


def test_mito_behaviour_does_not_depend_on_step_size():
    """Ten steps of 0.1 s do the same per second as one step of 1 s."""
    out = {}
    for dt, n in ((0.1, 300), (1.0, 30)):
        sim = _mito_sim(n_tubules=300, n_cells=3, fixed_dt=0.0, seed=4)
        for _ in range(n):
            sim.step(dt)
        st = sim.get_network_state()
        out[dt] = (sim._time, st["n_fragments"], st["total_nodes"])
    assert out[0.1][0] == pytest.approx(out[1.0][0], rel=1e-6)
    for a, b in zip(out[0.1][1:], out[1.0][1:]):
        assert abs(a - b) < 0.22 * max(a, b), f"{out}"


def test_mito_bodies_keep_their_distance_and_stay_in_their_cell():
    """Mitochondria push each other apart instead of overlapping, and stay inside their cell."""
    from virtual_microscope.backends.mito.network import CELLID, COMP, KIND, MITO, R, X, Y, Z

    sim = _mito_sim(n_tubules=420, n_cells=3, fixed_dt=0.0, seed=9)
    for _ in range(45):
        sim.step(1.0)
    net = sim.net
    n = net.n
    live = (net.g[:n, KIND] == MITO).nonzero()[0]
    xy = net.f[live][:, [X, Y]]
    z = net.f[live, Z]
    r = net.f[live, R]
    cell = net.g[live, CELLID]
    comp = net.g[live, COMP]
    # nearest neighbour of a sample of nodes: never deeply inside each other
    rng = np.random.default_rng(0)
    deep = 0
    for i in rng.choice(len(live), 400, replace=False):
        d = np.hypot(xy[:, 0] - xy[i, 0], xy[:, 1] - xy[i, 1])
        mask = comp != comp[i]          # two parts of one mitochondrion may of course touch
        # two mitochondria may cross if one lies above the other, so height counts too
        close = np.where(mask & (np.abs(z - z[i]) < r + r[i]), d, 1e9)
        k = int(np.argmin(close))
        if close[k] < 0.45 * (r[i] + r[k]):
            deep += 1
    assert deep <= 4, f"{deep} nodes sit inside another one at the same height"

    # every node is inside the cell it belongs to
    from virtual_microscope.backends.mito.cells import F_IN
    outside = 0
    for i in range(len(live)):
        k = int(cell[i])
        g = sim.cells.fields[k]
        gx = int(np.clip((xy[i, 0] + 64) / 2.0, 0, g.shape[1] - 1))
        gy = int(np.clip((xy[i, 1] + 64) / 2.0, 0, g.shape[0] - 1))
        outside += g[gy, gx, F_IN] < 0.25
    assert outside < 0.02 * len(live), f"{outside}/{len(live)} nodes left their cell"


def test_mito_ground_truth_matches_the_image():
    """The label mask of the mitochondria covers what is bright in the MitoTracker frame."""
    sim = _mito_sim(n_tubules=380, n_cells=3, fixed_dt=0.0, seed=12)
    for _ in range(40):
        sim.step(1.0)
    sim.mode = 2
    img = sim.snap_frame(exposure=70.0).astype(np.float32)
    mask = sim.get_mito_mask()
    assert mask.shape == img.shape[:2]
    assert mask.max() >= 80
    inside = img[mask > 0]
    outside = img[mask == 0]
    assert inside.mean() > 4.0 * outside.mean()
    # a plain threshold finds most of the labelled mitochondria
    found = np.unique(mask[img > np.percentile(img, 97)])
    assert len(found[found > 0]) > 0.25 * mask.max()


def test_mito_rendering_does_not_advance_the_biology():
    """Snapping frames, panning or changing objective must not move a single mitochondrion."""
    sim = _mito_sim(n_tubules=300, n_cells=3, fixed_dt=0.0, seed=6)
    for _ in range(20):
        sim.step(1.0)
    before = sim.net.f[: sim.net.n].copy()
    t0 = sim._time
    for mode in (0, 1, 2, 3):
        sim.mode = mode
        sim.snap_frame(exposure=55.0)
    sim.camera_offset = (30.0, -20.0)
    sim.state_devices["Objective"] = {"label": "40x"}
    sim.mode = 2
    sim.snap_frame(exposure=55.0)
    assert sim._time == t0
    assert np.array_equal(before, sim.net.f[: sim.net.n])


def test_mito_same_seed_same_result():
    """Two sims with the same seed stay identical, device for device."""
    a, b = _mito_sim(seed=21, fixed_dt=0.0), _mito_sim(seed=21, fixed_dt=0.0)
    for sim in (a, b):
        for _ in range(12):
            sim.step(1.0)
        sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
        for _ in range(8):
            sim.step(1.0)
    assert a.get_network_state() == b.get_network_state()
    a.mode = b.mode = 3
    assert np.array_equal(a.snap_frame(exposure=60.0), b.snap_frame(exposure=60.0))


# ── 2. spt: 100x grayscale TIRF/EMCCD + steady-state replenishment ──────────


def test_spt_tirf_grayscale_optics_and_gaussian_dome():
    """100x TIRF produces authentic EMCCD dome (center > corners), textured noise floor,
    high dynamic range spots, and cleaner sectioning than widefield."""
    from virtual_microscope.backends.spt import create_sim

    sim = create_sim(seed=0)
    sim.current_objectiv = 100
    sim.mode = 1
    tirf = sim.snap_frame(exposure=52.0, intensity=1.0)
    sim.mode = 0
    wf = sim.snap_frame(exposure=50.0, intensity=1.0)

    assert tirf.shape == (512, 512) and tirf.dtype == np.uint8
    center = tirf[192:320, 192:320]
    corners = np.concatenate([
        tirf[:80, :80].ravel(),
        tirf[:80, -80:].ravel(),
        tirf[-80:, :80].ravel(),
        tirf[-80:, -80:].ravel(),
    ])
    # Uneven Gaussian TIRF illumination dome (brighter center than corners, never flat black)
    assert float(center.mean()) > float(corners.mean()) + 15.0
    assert float(corners.mean()) > 10.0
    # Textured EMCCD/sCMOS shot + read noise floor
    assert float(np.median(tirf)) >= 20.0
    assert float(corners.std()) >= 4.0
    # Rich dynamic range of bright diffraction-limited spots
    assert int(tirf.max()) >= 180
    # Widefield has higher diffuse background than TIRF
    assert float(np.median(wf)) > float(np.median(tirf)) + 20.0


def test_spt_steady_state_replenishment_vs_irreversible_bleach():
    """With default steady-state replenishment, emitter density never collapses to empty black;
    with replenish_rate=0.0, bleaching remains irreversible."""
    from virtual_microscope.backends.spt import create_sim

    # Steady-state mode (high bleach_rate stress test over 1500s)
    sim = create_sim(bleach_rate=0.015, seed=5)
    for _ in range(1500):
        sim.step(dt=1.0)
    gt = sim.get_gt_summary()
    assert gt["n_replenished"] > 200
    assert gt["n_currently_active"] >= int(gt["n_total"] * 0.45)
    assert gt["n_bleached"] > 0

    # Explicit replenish_rate=0.0 disables replenishment (pure irreversible bleach)
    sim_nobind = create_sim(bleach_rate=0.02, replenish_rate=0.0, seed=5)
    for _ in range(600):
        sim_nobind.step(dt=1.0)
    gt0 = sim_nobind.get_gt_summary()
    assert gt0["n_replenished"] == 0
    assert gt0["n_currently_active"] < int(gt0["n_total"] * 0.10)


# ── 3. gel_doc: Crisp monochrome UV/SYBR agarose gel ────────────────────────


def test_gel_doc_monochrome_uv_agarose_default_and_modalities():
    """Default gel_doc renders crisp monochrome UV/SYBR 10-lane agarose gel without orange cast;
    Western and Coomassie modes remain distinct and crisp."""
    from virtual_microscope.backends.gel_doc import create_sim

    sim = create_sim(seed=1)
    assert sim.gel_type in ("dna", "agarose")
    assert sim.n_lanes == 10
    img = sim.snap_frame(exposure=52.0, intensity=1.0)
    assert img.shape == (512, 512, 3) and img.dtype == np.uint8

    # Neutral monochrome UV fluorescence (no orange cast!)
    r, g, b = img[:, :, 0].astype(float), img[:, :, 1].astype(float), img[:, :, 2].astype(float)
    assert float(np.abs(r - g).mean()) < 2.0
    assert float(np.abs(g - b).mean()) < 2.0

    # Pitch-black darkroom border around brighter translucent gel slab + sharp bright bands
    border_mean = float(img[:25, :, 0].mean())
    slab_median = float(np.median(img[100:400, 80:430, 0]))
    assert border_mean < 12.0
    assert slab_median > border_mean + 20.0
    assert int(img.max()) >= 225

    # Western & Coomassie remain crisp and visually distinct
    sim_w = create_sim(n_lanes=8, gel_type="western", experiment="apoptosis", seed=0)
    sim_c = create_sim(n_lanes=8, gel_type="coomassie", experiment="expression", seed=0)
    img_w = sim_w.snap_frame(exposure=55.0)
    img_c = sim_c.snap_frame(exposure=50.0)
    assert float(img_c.mean()) > 120.0  # bright white-light transilluminator
    assert float(img_c[:, :, 2].mean()) > float(img_c[:, :, 0].mean()) + 8.0  # royal-blue Coomassie
    assert float(img_w.mean()) < 70.0 and int(img_w.max()) > 200


# ── 4. Showcase & laptop-ready performance ──────────────────────────────────


def test_showcases_and_latency_targets():
    """All 3 showcases produce 4 valid 512x512 RGB frames and stay fast on CPU."""
    from virtual_microscope.backends.mito import create_sim as mk_mito
    from virtual_microscope.backends.mito.showcase import create_showcase_images as sc_mito
    from virtual_microscope.backends.spt import create_sim as mk_spt
    from virtual_microscope.backends.spt.showcase import create_showcase_images as sc_spt
    from virtual_microscope.backends.gel_doc import create_sim as mk_gel
    from virtual_microscope.backends.gel_doc.showcase import create_showcase_images as sc_gel

    for sc_fn in (sc_mito, sc_spt, sc_gel):
        frames = sc_fn(seed=0)
        assert len(frames) == 4
        for f in frames:
            assert f.shape == (512, 512, 3) and f.dtype == np.uint8

    # Latency guard (< 80 ms/frame per mode after warmup)
    for fn, modes in [
        (lambda: mk_mito(seed=0), (0, 1, 2, 3)),
        (lambda: mk_spt(seed=0), (0, 1)),
        (lambda: mk_gel(seed=0), (0,)),
    ]:
        sim = fn()
        for m in modes:
            sim.mode = m
            sim.snap_frame(exposure=50.0)
        t0 = time.perf_counter()
        for _ in range(5):
            sim.step()
            for m in modes:
                sim.mode = m
                sim.snap_frame(exposure=50.0)
        ms_per_mode = (time.perf_counter() - t0) * 1000.0 / (5 * len(modes))
        assert ms_per_mode < 80.0, f"Too slow: {ms_per_mode:.1f} ms/frame"
