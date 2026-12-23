"""Tests for the neuron backend: activity, motion, optics, devices and speed."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.neuron import BACKEND_INFO, create_sim, setup_neuron
from virtual_microscope.backends.neuron.morphology import DENDRITE
import virtual_microscope.engine.simulation_bridge as bridge_mod


def _stop_live_engine():
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and getattr(bridge, "_engine", None) is not None:
        bridge._engine.stop()


def _perfuse(sim, label):
    sim.state_devices["Perfusion"] = {"state": 0, "label": label}


def _advance(sim, seconds, dt=0.5):
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)


# ── Time ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("drug", [None, "bicuculline"])
def test_result_does_not_depend_on_the_step_size(drug):
    sims = []
    for dt, n in ((0.1, 80), (1.0, 8), (0.25, 32)):
        sim = create_sim(seed=3)
        if drug:
            sim.apply_drug(drug)
        for _ in range(n):
            sim.step(dt)
        sims.append(sim)
    ref = sims[0]
    for sim in sims[1:]:
        assert sim._fire_log == ref._fire_log
        np.testing.assert_allclose(sim._x, ref._x, atol=1e-9)
        np.testing.assert_allclose(sim._ca_levels, ref._ca_levels, atol=1e-9)
        np.testing.assert_allclose(sim._microglia.x, ref._microglia.x, atol=1e-9)
        np.testing.assert_allclose([v["s"] for v in sim.get_vesicle_positions()],
                                   [v["s"] for v in ref.get_vesicle_positions()], atol=0.011)


def test_everything_moves_smoothly():
    """At 10 frames per second no structure jumps, and calcium takes several frames to rise."""
    sim = create_sim(seed=5)
    ves = np.array([[v["x"], v["y"]] for v in sim.get_vesicle_positions()])
    x, y, ca = sim._x.copy(), sim._y.copy(), sim._ca_levels.copy()
    mg = np.stack([sim._microglia.x, sim._microglia.y], 1)
    tip = np.array(sim.get_ground_truth()["growth_cones"])
    top_ca = 0.0
    for _ in range(200):
        sim.step(0.1)
        v = np.array([[p["x"], p["y"]] for p in sim.get_vesicle_positions()])
        assert np.hypot(*(v - ves).T).max() < 1.6
        assert np.hypot(sim._x - x, sim._y - y).max() < 0.8
        m = np.stack([sim._microglia.x, sim._microglia.y], 1)
        assert np.hypot(*(m - mg).T).max() < 0.8
        q = np.array(sim.get_ground_truth()["growth_cones"])
        assert np.hypot(*(q - tip).T).max() < 1.2
        assert np.abs(sim._ca_levels - ca).max() < 0.45
        top_ca = max(top_ca, sim._ca_levels.max())
        ves, x, y, ca, mg, tip = v, sim._x.copy(), sim._y.copy(), sim._ca_levels.copy(), m, q
    assert top_ca > 0.5


def test_images_change_gradually_and_camera_noise_is_all_that_flickers():
    sim = create_sim(seed=5)
    for obj in (20, 40):
        sim.current_objectiv = obj
        last = None
        for _ in range(30):
            sim.step(0.1)
            q = sim._phase_layers()
            phi, dense = q["phi"], q["dense"]
            if last is not None:
                assert np.abs(phi - last).mean() < 0.02
            last = phi


def test_looking_does_not_advance_the_culture():
    a, b = create_sim(seed=9), create_sim(seed=9)
    for k in range(20):
        a.step(0.3)
        b.step(0.3)
        for mode in range(3):
            b.mode = mode
            b.snap_frame(exposure=50.0)
    assert a._fire_log == b._fire_log
    np.testing.assert_array_equal(a._x, b._x)
    np.testing.assert_array_equal(a._debris.x, b._debris.x)
    np.testing.assert_array_equal(a._ves["s"], b._ves["s"])


def test_something_happens_soon_after_opening():
    """A synchronous burst and several single events within the first ten seconds."""
    for seed in (0, 7, 42):
        sim = create_sim(seed=seed)
        together = 0
        for _ in range(100):
            sim.step(0.1)
            together = max(together, int((sim._ca_levels > 0.15).sum()))
        assert together >= 4
        assert len(sim._fire_log) >= 6


# ── Bodies ───────────────────────────────────────────────────────────────────


def test_microglia_go_round_somata_and_push_neurites_aside():
    pushed = 0.0
    for seed in (1, 4):
        sim = create_sim(seed=seed)
        g = sim._microglia
        for _ in range(240):
            sim.step(0.25)
            d = np.hypot(g.x[:, None] - sim._soma_xy[None, :, 0], g.y[:, None] - sim._soma_xy[None, :, 1])
            assert np.all(d > 0.8 * sim._soma_r[None, :] + 0.5 * g.r[:, None])
            for i in range(g.n):
                near = np.hypot(sim._x - g.x[i], sim._y - g.y[i]) < 1.3 * g.r[i]
                if near.any():
                    pushed = max(pushed, float(np.hypot(sim._dx, sim._dy)[near].max()))
    far = float(np.quantile(np.hypot(sim._dx, sim._dy), 0.9))
    assert pushed > 2.0 and pushed > 3.0 * far


def test_branches_stay_attached():
    """Side branches and spines follow the neurite they grow from, however it is displaced."""
    sim = create_sim(seed=2)
    net = sim._net
    side = net.parent >= 0
    a, p = net.c0[side], net.parent[side]
    rest = np.hypot(net.x[a] - net.x[p], net.y[a] - net.y[p])
    _advance(sim, 30.0)
    now = np.hypot(sim._x[a] - sim._x[p], sim._y[a] - sim._y[p])
    assert np.abs(now - rest).max() < 0.8


def test_dendritic_mitochondria_jostle_inside_their_dendrite():
    sim = create_sim(seed=5)
    net, node = sim._net, sim._mito["node"]
    assert len(node) > 60 and np.all(net.kind[sim._mito["track"]] == DENDRITE)
    x0, y0, *_ = sim._mitochondria_now()
    far = 0.0
    for _ in range(60):
        px, py, *_ = sim._mitochondria_now()
        sim.step(0.1)
        x, y, *_ = sim._mitochondria_now()
        assert np.hypot(x - px, y - py).max() < 0.8
        assert np.all(np.hypot(x - sim._x[node], y - sim._y[node]) < 5.0 + net.r[node])
        far = max(far, float(np.hypot(x - x0, y - y0).max()))
    assert far > 1.0
    # The cell bodies hold their own organelles, none may lie across a nucleus
    for i in range(sim.n_neurons):
        d = np.hypot(x - sim._soma_xy[i, 0], y - sim._soma_xy[i, 1])
        assert np.all(d[net.node_cell[node] == i] > sim._somata[i]["nuc_r"])


def test_neurons_differ_and_cover_the_field():
    sim = create_sim(seed=42)
    gt = sim.get_ground_truth()
    r = np.array([c["soma_r"] for c in gt["neurons"]])
    assert r.max() / r.min() > 1.25
    assert len({c["type"] for c in gt["neurons"]}) >= 2
    assert np.ptp([c["dendrite_length"] for c in gt["neurons"]]) > 200.0
    net = sim._net
    spiny = {i: np.isin(net.cell[np.searchsorted(net.c0, net.sp_node, side="right") - 1], [i]).sum()
             / max(1.0, gt["neurons"][i]["dendrite_length"]) for i in range(sim.n_neurons)}
    inh = [i for i, c in enumerate(gt["neurons"]) if c["inhibitory"]]
    exc = [i for i, c in enumerate(gt["neurons"]) if not c["inhibitory"]]
    assert inh and max(spiny[i] for i in inh) < min(spiny[i] for i in exc)      # interneurons are nearly smooth


# ── Activity ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", [0, 42])
def test_cell_bodies_are_grey_and_dendrites_leave_irregularly(seed):
    """Phase contrast: grey body, paler nucleus, bright rim.  Shape: 2-7 unlike dendrites per cell."""
    sim = create_sim(seed=seed)
    sim.step(2.0)
    spread = []
    for q in sim._somata[:sim.n_neurons]:
        angle = np.sort([p[0] % (2 * np.pi) for p in q["primaries"]])
        assert 2 <= len(angle) <= 7
        if len(angle) > 2:
            gaps = np.diff(np.append(angle, angle[0] + 2 * np.pi))
            spread.append(gaps.std() / gaps.mean())
        if q["type"] == "pyramidal":                         # one thick apical dendrite, thin basal ones
            r = np.sort([p[1] for p in q["primaries"]])
            assert r[-1] > 1.5 * r[-2]
    assert np.mean(spread) > 0.2                             # 0 = a regular star

    sim.mode = 0
    for objective in (10, 20, 40, 100):
        sim.current_objectiv, sim._dof = objective, sim._dof_table[objective]
        img = sim.snap_frame().astype(np.float32)
        body, nucleus = sim.get_label_image("soma") > 0, sim.get_label_image("nucleus") > 0
        around = cv2.dilate(body.astype(np.uint8), np.ones((3, 3)), iterations=objective // 10) > 0
        field = np.median(img[~around])
        assert img.min() > 20                                # nothing is black, not even a nucleolus
        assert 0.40 * field < np.median(img[body & ~nucleus]) < 0.90 * field
        if objective < 100:
            assert np.median(img[nucleus]) > np.median(img[body & ~nucleus])


def test_dendrites_taper_and_carry_irregular_spines():
    sim = create_sim(seed=0)
    net = sim._net
    dend = np.flatnonzero(net.kind == DENDRITE)
    root = [net.r[net.c0[c] + 12] for c in dend if net.c1[c] - net.c0[c] > 40 and net.s[net.c0[c]] < 20]
    tip = [net.r[net.c1[c] - 4] for c in dend if net.c1[c] - net.c0[c] > 40 and net.s[net.c0[c]] < 20]
    assert np.median(root) > 1.4 * np.median(tip)
    share = np.bincount(net.sp_kind, minlength=4) / len(net.sp_kind)
    assert share.min() > 0.05                                # mushroom, thin, stubby and filopodia
    assert net.sp_len.std() > 0.3 * net.sp_len.mean()
    a = sim._spines_now()
    sim.step(0.1)
    b = sim._spines_now()
    moved = np.hypot((b["hx"] - b["bx"]) - (a["hx"] - a["bx"]), (b["hy"] - b["by"]) - (a["hy"] - a["by"]))
    assert 0.0 < moved.max() < 0.6                           # they change shape, but slowly


def test_light_on_one_neuron_spreads_through_its_synapses():
    core, sim = setup_neuron(n_neurons=8, world_size=512, seed=3)
    _stop_live_engine()
    sim.enable_calcium_activity(frequency=0.0)              # nothing fires on its own
    sim.step(2.0)
    before = len(sim._fire_log)
    adj = sim.get_connectivity_ground_truth()["adjacency"]
    target = next(i for i, n in enumerate(sim.neurons) if not n["inhibitory"] and any(w > 0 for _, w in adj.get(i, [])))
    posts = [p for p, w in adj[target] if w > 0]
    tgt = sim.neurons[target]
    mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(mask, (int(round(tgt["soma_x"])), int(round(tgt["soma_y"]))), 10, 255, -1)

    core.setConfig("Channel", "MAP2-GFP")
    resting = core.snap().astype(np.float32)
    core.setSLMImage("SLM", mask)
    core.displaySLMImage("SLM")
    levels = []
    for _ in range(5):
        sim.step(0.1)
        levels.append(float(sim._ca_levels[target]))
    assert levels[0] < levels[1] < levels[2]                 # a rise, not a jump
    assert max(levels) > 0.45
    firing = core.snap().astype(np.float32)
    core.setSLMImage("SLM", np.zeros((512, 512), dtype=np.uint8))
    core.displaySLMImage("SLM")
    sim.step(0.5)

    log = sim._fire_log[before:]
    assert log[0][1] == target
    assert any(p in {i for _, i in log} for p in posts)

    # Cytoplasm from the label images: cell bodies are too irregular for a ring of fixed radius
    yy, xx = np.ogrid[:512, :512]
    nuc = np.hypot(xx - tgt["nuc_x"], yy - tgt["nuc_y"]) <= 0.55 * tgt["nuc_r"]
    body = cv2.erode((sim.get_label_image("soma") == target + 1).astype(np.uint8), np.ones((3, 3)))
    ring = (body > 0) & (cv2.dilate((sim.get_label_image("nucleus") > 0).astype(np.uint8), np.ones((3, 3))) == 0)
    assert ring.sum() > 40
    assert firing[ring].mean() > resting[ring].mean() + 12.0
    assert firing[nuc].mean() < 0.85 * firing[ring].mean()


def test_calcium_runs_into_the_dendrites_and_fades_slowly():
    sim = create_sim(seed=3)
    sim.enable_calcium_activity(frequency=0.0)
    sim.step(1.0)
    mask = np.zeros((512, 512), dtype=np.uint8)
    n = sim.neurons[0]
    cv2.circle(mask, (int(n["soma_x"]), int(n["soma_y"])), 6, 255, -1)
    sim.apply_slm_mask(mask)
    sim.apply_slm_mask(0 * mask)                             # a flash shorter than one step still counts
    net = sim._net
    far = (net.node_cell == 0) & (net.s > 60.0) & (net.s < 160.0)
    far &= np.repeat(net.kind == DENDRITE, net.c1 - net.c0)
    soma, tip = [], []
    for _ in range(40):
        sim.step(0.05)
        soma.append(sim._g[0])
        tip.append(sim._g_node[far].mean())
    soma, tip = np.array(soma), np.array(tip)
    half = lambda t: int(np.argmax(t > 0.5 * t.max()))
    assert half(soma) < half(tip)
    assert tip.max() < soma.max()
    peak = int(np.argmax(soma))
    fall = int(np.argmax(soma[peak:] < 0.5 * soma.max()))
    assert fall > 1.5 * peak


def test_single_synapses_light_up_over_several_frames():
    sim = create_sim(seed=9)
    sim.apply_drug("ttx")
    sim.step(8.0)
    trace = [sim._sp_g.copy()]
    for _ in range(150):
        sim.step(0.1)
        trace.append(sim._sp_g.copy())
    trace = np.array(trace)
    bright = np.flatnonzero(trace.max(0) > 0.3)
    assert len(bright) > 3
    assert np.diff(trace, axis=0).max() < 0.27              # no pop between two frames
    for j in bright:
        k = int(trace[:, j].argmax())
        dark = np.flatnonzero(trace[:k, j] < 0.1 * trace[k, j])
        if len(dark) and k + 4 < len(trace):
            rise = k - dark[-1]
            assert rise >= 3                                 # frames from dark to peak
            assert trace[k + 3, j] > 0.6 * trace[k, j]       # it fades more slowly than that


def test_ttx_bicuculline_wash_fix_and_temperature():
    sim = create_sim(n_neurons=8, world_size=512, seed=11)
    _advance(sim, 40.0)
    base = len(sim._spike_log)
    assert len(sim._fire_log) >= 8

    # TTX: no spikes, but transport and single synapses go on
    _perfuse(sim, "Drug")
    _advance(sim, 8.0)
    fires = len(sim._spike_log)
    travel = [v["ds"] for v in sim.get_vesicle_positions()]
    minis = 0.0
    for _ in range(40):
        sim.step(0.5)
        minis = max(minis, float(sim._sp_g.max()))
    assert len(sim._spike_log) == fires
    assert minis > 0.2
    assert np.abs(np.subtract([v["ds"] for v in sim.get_vesicle_positions()], travel)).sum() > 300.0
    assert sim.get_ground_truth()["drug"]["name"] == "ttx"

    _perfuse(sim, "Wash")
    _advance(sim, 25.0)
    fires = len(sim._spike_log)
    _advance(sim, 40.0)
    washed = len(sim._spike_log) - fires
    assert washed > 0.3 * base

    # Bicuculline: more spikes, and nearly everybody at the same time
    _perfuse(sim, "Drug_B")
    _advance(sim, 8.0)
    fires, together = len(sim._spike_log), 0
    for _ in range(80):
        sim.step(0.5)
        together = max(together, int((sim._ca_levels > 0.35).sum()))
    assert len(sim._spike_log) - fires > 1.4 * washed
    assert together >= 6

    _perfuse(sim, "Fix")
    sim.step(0.5)
    x, s, g = sim._x.copy(), sim._ves["s"].copy(), sim._g.copy()
    _advance(sim, 5.0)
    np.testing.assert_array_equal(sim._x, x)
    np.testing.assert_array_equal(sim._ves["s"], s)
    np.testing.assert_array_equal(sim._g, g)

    dist = {}
    for label in ("20", "37"):
        sim = create_sim(seed=19)
        sim.state_devices["Temperature"] = {"label": label}
        track = np.zeros(len(sim._ves["s"]))
        for _ in range(40):
            before = sim._ves["s"].copy()
            sim.step(0.25)
            track += np.abs(sim._ves["s"] - before)
        dist[label] = track.sum()
    assert dist["37"] > 1.6 * dist["20"]


def test_vesicles_travel_both_ways_pause_and_turn():
    sim = create_sim(seed=7)
    p0 = sim.get_vesicle_positions()
    assert len(p0) >= 48
    sim.mode = 2
    before = sim.snap_frame(exposure=50.0).astype(np.float32)
    _advance(sim, 15.0)
    p1 = sim.get_vesicle_positions()
    ds = np.array([b["s"] - a["s"] for a, b in zip(p0, p1)])
    assert (ds > 3.0).sum() >= 10 and (ds < -3.0).sum() >= 10
    assert all(0.0 <= v["s"] <= v["track_length"] for v in p1)
    vt = sim.get_ground_truth()["vesicle_transport"]
    assert vt["total_pauses"] > 0 and vt["total_reversals"] > 0
    after = sim.snap_frame(exposure=50.0).astype(np.float32)
    assert np.abs(after - before).mean() > 0.5


def test_long_run_and_well_revisit():
    sim = create_sim(seed=3)
    for _ in range(200):
        sim.step(1.0)
    assert np.isfinite(sim._x).all() and np.isfinite(sim._ca_levels).all()
    assert (sim._ca_levels >= 0.0).all() and (sim._ca_levels <= 1.5).all()
    v = np.array(sim.get_ground_truth()["calcium"]["v_mem"])
    assert (v > -80.0).all() and (v < -40.0).all()
    assert np.hypot(sim._x - sim._net.x, sim._y - sim._net.y).max() < 30.0
    t, wall = sim._time, time.perf_counter()
    sim.fast_forward(600.0)
    assert time.perf_counter() - wall < 2.0
    assert sim._time == pytest.approx(t + 600.0)


# ── Image ────────────────────────────────────────────────────────────────────


def test_label_image_matches_the_fluorescence():
    """The ground truth lies on the cells at every magnification, and somata can be segmented."""
    sim = create_sim(seed=42)
    sim.step(1.0)
    sim.mode = 1
    for obj in (10, 20, 40):
        sim.current_objectiv = obj
        img = cv2.GaussianBlur(sim.snap_frame(exposure=50.0), (0, 0), 1.0).astype(np.float32)
        soma, nuc, whole = (sim.get_label_image(k) for k in ("soma", "nucleus", "neuron"))
        assert soma.shape == img.shape
        outside = cv2.dilate((whole > 0).astype(np.uint8), np.ones((9, 9))) == 0
        assert img[(soma > 0) & (nuc == 0)].mean() > 5.0 * img[outside].mean()
        assert img[(whole > 0) & (soma == 0)].mean() > 2.0 * img[outside].mean()
        assert np.all(soma[nuc > 0] > 0)
    # A plain threshold and opening finds most cell bodies
    sim.current_objectiv = 10
    img = cv2.GaussianBlur(sim.snap_frame(exposure=50.0), (0, 0), 1.5)
    soma = sim.get_label_image("soma")
    fg = cv2.morphologyEx((img > 30).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    found = sum(fg[soma == i].mean() > 0.5 for i in range(1, 9))
    assert found >= 6


def test_focus_separates_the_layers():
    core, sim = setup_neuron(n_neurons=8, world_size=512, seed=0)
    _stop_live_engine()
    core.setConfig("Channel", "phase-contrast")
    core.setProperty("Objective", "Label", "20x")

    def sharp(z):
        core.setPosition("ZStage", z)
        img = core.snap().astype(np.float32)
        return img, float(cv2.Laplacian(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.CV_32F).var())

    img0, s0 = sharp(0.0)
    img2, _ = sharp(-2.0)
    _, s10 = sharp(10.0)
    assert s0 > 1.4 * s10
    assert np.abs(img0 - img2).mean() > 1.5


def test_optics_dirt_stays_when_the_stage_moves():
    sim = create_sim(seed=1)
    dust = sim._dust(512, 512).copy()
    sim.camera_offset = np.array([40.0, -25.0])
    np.testing.assert_array_equal(sim._dust(512, 512), dust)
    assert dust.min() < 0.985


def test_rig_modalities_and_speed():
    sim = create_sim(n_neurons=8, world_size=512, seed=0)
    for mode in (0, 1, 2):
        sim.mode = mode
        sim.snap_frame(exposure=50.0, intensity=1.0)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            img = sim.snap_frame(exposure=50.0, intensity=1.0)
            ts.append(1e3 * (time.perf_counter() - t0))
            assert img.shape == (512, 512) and img.dtype == np.uint8
        assert float(np.median(ts)) <= 60.0

    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        snap = {c: rig.snap_channel(c, exposure=50.0).astype(np.float32) for c in ("Brightfield", "Phase", "DIC", "Darkfield")}
        assert np.abs(snap["Brightfield"] - snap["Phase"]).mean() > 6.0
        assert np.abs(snap["Phase"] - snap["DIC"]).mean() > 6.0
        assert np.abs(snap["DIC"] - snap["Darkfield"]).mean() > 20.0
        assert rig.snap_channel("GFP", exposure=60.0).max() >= 80
        assert rig.snap_channel("mScarlet3", exposure=60.0).max() >= 80
        rig.unmount()
    finally:
        rig.close()
    for key in ("SLM", "Perfusion"):
        assert key in BACKEND_INFO["extra_devices"] and key in BACKEND_INFO["device_effects"]
