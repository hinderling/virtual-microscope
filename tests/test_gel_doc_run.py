"""gel_doc: the run, the blot chemistry and the staining behave like the bench."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends.gel_doc import create_sim, setup_gel_doc
from virtual_microscope.backends.gel_doc.electrophoresis import N_NODES

BLOT = dict(n_lanes=8, gel_type="western", experiment="apoptosis")
PROTEIN = dict(n_lanes=8, gel_type="coomassie", experiment="expression")


class _Silent:
    """Camera noise switched off, to see the sample alone."""

    def standard_normal(self, shape, dtype=np.float32):
        return np.zeros(shape, dtype)


def _quiet(**kw):
    sim = create_sim(**kw)
    sim._cam_rng = _Silent()
    return sim


def _xy(sim):
    return np.array([(b["x"], b["y"]) for b in sim.get_band_table()])


@pytest.mark.parametrize("kw", [dict(), BLOT, PROTEIN], ids=["dna", "blot", "protein"])
def test_result_does_not_depend_on_step_size(kw):
    ends = []
    for dt in (0.1, 1.0, 4.0):
        sim = _quiet(**kw)
        sim.start_electrophoresis(0.3)
        for _ in range(int(round(36.0 / dt))):
            sim.step(dt)
        ends.append((_xy(sim), sim.snap_frame().astype(int)))
    for xy, img in ends[1:]:
        assert np.abs(xy - ends[0][0]).max() < 0.02
        assert np.abs(img - ends[0][1]).max() <= 2


@pytest.mark.parametrize("kw,start", [(dict(seed=11), 0.5), (dict(seed=6, n_lanes=8, experiment="rt_pcr"), 0.5),
                                      (PROTEIN, 0.97)])
def test_nothing_pops(kw, start):
    """Ten times smaller steps give much smaller changes, at every moment (seeds
    with a bubble next to a lane, and the moment the current is switched off)."""
    worst = {}
    for dt in (0.1, 0.02):
        sim = _quiet(**kw)
        sim.start_electrophoresis(start)
        prev, top = sim.snap_frame(exposure=20).astype(int), 0
        for _ in range(int(14 / dt)):
            sim.step(dt)
            now = sim.snap_frame(exposure=20).astype(int)
            top, prev = max(top, np.abs(now - prev).max()), now
        worst[dt] = top
    assert worst[0.1] <= 45
    assert worst[0.02] <= 0.35 * worst[0.1] + 1


def test_dna_separates_by_size_and_lanes_never_mix():
    sim = create_sim(seed=5)
    sim.start_electrophoresis(0.05)
    spread = []
    for _ in range(12):
        rb = sim.run.ribbons(sim._migration_progress, sim._rest)
        run = sim.run
        mid = rb["y"][:, N_NODES // 2]
        for lane in range(sim.n_lanes):
            sel = np.flatnonzero(run.listed & (run.lane == lane))
            order = sel[np.argsort(-run.size[sel])]
            assert np.all(np.diff(mid[order]) > 0), "a longer fragment overtook a shorter one"
        u, _ = sim.geometry.to_gel(rb["X"], rb["Y"])
        body = slice(3, N_NODES - 3)
        for lane in range(sim.n_lanes - 1):
            assert u[run.lane == lane][:, body].max() < u[run.lane == lane + 1][:, body].min()
        ladder = mid[run.is_ladder]
        spread.append(ladder.max() - ladder.min())
        sim.step(6.0)
    assert np.all(np.diff(spread)[:10] > 0)


def test_bands_bow_around_an_air_bubble():
    sim = create_sim(seed=11, migration_progress=1.0)
    run, g = sim.run, sim.geometry
    bu, bv, r = run.bubbles[-1]
    lane = int(np.argmin(np.abs(np.abs(g.lane_u - bu) - 0.5 * g.tooth)))
    passed = np.flatnonzero(run.listed & (run.lane == lane))
    with_bubble = run.positions(1.0)[passed].copy()
    clean = create_sim(seed=11, migration_progress=1.0).run
    clean.bubbles = np.zeros((0, 3))
    without = clean.positions(1.0)[passed]
    gone_by = without[:, :, 1].min(axis=1) > bv + 4 * r
    assert gone_by.any()
    lag = (without - with_bubble)[gone_by][..., 1]
    near = np.abs(without[gone_by][..., 0] - bu) < 1.5 * r
    assert lag[near].max() > 0.8 * r  # held back in the wake of the bubble
    assert np.abs(lag[~near]).mean() < 0.35 * r


def test_taking_pictures_does_not_advance_the_run():
    sim = create_sim()
    before = _xy(sim)
    for _ in range(5):
        sim.snap_frame()
    np.testing.assert_array_equal(before, _xy(sim))
    a, b = create_sim(seed=9), create_sim(seed=9)
    a.step(3.0), b.step(3.0)
    np.testing.assert_array_equal(a.snap_frame(), b.snap_frame())


def test_ground_truth_matches_the_picture_and_band_volume_measures_amount():
    """Threshold-free densitometry as taught: lower the exposure, take a box
    around the band, subtract the local background."""
    sim = _quiet(seed=4, migration_progress=1.0)
    img = sim.snap_frame(exposure=15.0)[..., 0].astype(float)
    assert img.max() < 250  # not saturated
    bands = sim.get_band_table()
    volume, amount = [], []
    for b in bands:
        if b["amount"] < 0.2:
            continue
        near = [o for o in bands if o is not b and o["lane"] == b["lane"] and abs(o["y"] - b["y"]) < 14]
        if near:
            continue
        x, y = int(round(b["x"])), int(round(b["y"]))
        col = img[y - 12 : y + 11, x - 9 : x + 10]
        rows = col.mean(axis=1)
        assert abs(int(rows.argmax()) - 12) <= 4, b
        back = np.median(np.r_[rows[:3], rows[-3:]])
        volume.append((rows - back).sum())
        amount.append(b["amount"])
    assert len(amount) >= 12
    assert np.corrcoef(volume, amount)[0, 1] > 0.93


def test_ladder_carryover_is_faint_and_reported():
    found = 0
    for seed in range(6):
        sim = _quiet(seed=seed, experiment="pcr", migration_progress=1.0)
        gt = sim.get_ground_truth()
        for lane, fraction in gt["ladder_carryover"].items():
            assert not gt["conditions"][lane]["is_ladder"]
            assert 0.0 < fraction < 0.05
            found += 1
    assert found > 0


def test_lower_exposure_recovers_saturated_bands():
    sim = _quiet(seed=1, migration_progress=1.0)
    assert (sim.snap_frame(exposure=60)[..., 0] == 255).sum() > 50
    assert (sim.snap_frame(exposure=12)[..., 0] == 255).sum() < 5
    assert sim.snap_frame(intensity=0.0).max() < 70  # only hot pixels


def test_blot_lights_up_then_the_strongest_bands_burn_out():
    sim = _quiet(seed=0, **BLOT)
    where = _xy(sim)
    sim.start_electrophoresis()
    dark = sim.snap_frame().astype(float).mean()
    sim.step(20.0)
    fresh = sim.snap_frame(exposure=15)[..., 0].astype(float)
    assert fresh.mean() * 50 / 15 > 2 * dark
    sim.step(400.0)
    old = sim.snap_frame(exposure=15)[..., 0].astype(float)
    np.testing.assert_array_equal(where, _xy(sim))  # proteins are fixed
    table = [b for b in sim.get_band_table() if not b["is_ladder"]]
    kept = lambda b: old[int(b["y"]), int(b["x"])] / fresh[int(b["y"]), int(b["x"])]
    strong = [kept(b) for b in table if b["amount"] > 0.8]
    weak = [kept(b) for b in table if 0.15 < b["amount"] < 0.4]
    assert np.mean(strong) < 0.8 * np.mean(weak)


def test_protein_gel_is_run_stained_and_destained():
    sim = _quiet(seed=2, **PROTEIN)
    sim.start_electrophoresis(0.9)
    g = sim.geometry
    x, y = (int(v) for v in g.to_world(0.0, 0.88 * g.half_h - 12))
    blue = []
    for _ in range(14):
        patch = sim.snap_frame()[y - 5 : y + 5, x - 40 : x + 40].astype(float).mean(axis=(0, 1))
        blue.append(patch[2] - patch[0])
        sim.step(8.0)
    peak = int(np.argmax(blue))
    assert blue[0] < 10 and max(blue) > 60
    assert 1 <= peak <= 6
    assert blue[-1] < 0.6 * max(blue)


def test_reset_device_loads_the_gel_again():
    import virtual_microscope.engine.simulation_bridge as bridge_mod

    core, sim = setup_gel_doc()
    engine = getattr(bridge_mod.GLOBAL_BRIDGE, "_engine", None)
    assert engine is not None, "the gel runs live"
    engine.stop()
    sim.step(100.0)
    assert sim.migration_progress == 1.0
    core.setState("Reset", 1)
    assert sim.migration_progress < 0.1
    core.setProperty("Objective", "Label", "40x")
    core.snapImage()
    assert core.getImage().shape == (512, 512, 3)


# ── Panning over the gel ────────────────────────────────────────────────────


@pytest.fixture
def bench():
    """The instrument as a student has it, clock stopped and camera noise off."""
    import virtual_microscope.engine.simulation_bridge as bridge_mod

    core, sim = setup_gel_doc(seed=4, migration_progress=1.0)
    bridge_mod.GLOBAL_BRIDGE._engine.stop()
    sim._cam_rng = _Silent()
    return core, sim


def _snap(core, obj, x, y):
    core.setProperty("Objective", "Label", obj)
    core.setXYPosition(x, y)
    core.snapImage()
    return np.asarray(core.getImage())[..., 0].astype(np.float32)


def test_stage_is_centred_at_10x_and_never_leaves_the_tray(bench):
    core, sim = bench
    home = _snap(core, "10x", 0.0, 0.0)
    np.testing.assert_array_equal(home, sim.snap_frame()[..., 0])
    moved = _snap(core, "10x", 300.0, -300.0)  # the whole gel is already in view
    assert core.getXYPosition() == pytest.approx((0.0, 0.0))
    np.testing.assert_array_equal(home, moved)
    for obj, travel in (("20x", 128.0), ("40x", 192.0), ("100x", 224.0)):
        _snap(core, obj, 9999.0, -9999.0)
        assert core.getXYPosition() == pytest.approx((travel, -travel))
        x0, y0, scale = sim._view()
        assert x0 + 512 / scale == pytest.approx(512.0) and y0 == pytest.approx(0.0)
    _snap(core, "10x", *core.getXYPosition())
    assert core.getXYPosition() == pytest.approx((0.0, 0.0))


@pytest.mark.parametrize("obj,zoom", [("20x", 2), ("40x", 4)])
def test_gel_and_lint_move_with_the_stage_but_optics_dust_stays(bench, obj, zoom):
    core, sim = bench
    sim._dark = np.zeros_like(sim._dark)
    # exaggerate the dust on the filter so that eight-bit images show it
    dust = np.ones((512, 512), np.float32)
    dust[200:260, 150:210] = 0.6
    sim._optics = dust
    a = _snap(core, obj, -60.0, -80.0)
    b = _snap(core, obj, -40.0, -70.0)
    dx, dy = 20 * zoom, 10 * zoom
    clean_a, clean_b = (a - 3.0) / dust, (b - 3.0) / dust
    # what was at (x, y) is now dx to the left and dy further up
    same = np.abs(clean_a[dy:, dx:] - clean_b[:-dy, :-dx])
    unsaturated = (a[dy:, dx:] < 250) & (b[:-dy, :-dx] < 250)
    inner = np.s_[8:-8, 8:-8]
    assert same[inner][unsaturated[inner]].max() < 6.0
    assert np.abs(clean_a - clean_b).max() > 40.0  # and it did move
    # the shadow itself is at the same pixels in both pictures
    for img in (a, b):
        assert img[205:255, 155:205].mean() < 0.85 * img[205:255, 90:140].mean()


@pytest.mark.parametrize("obj,xy", [("10x", (0, 0)), ("20x", (-90, -40)), ("20x", (70, 10)), ("40x", (-60, 5))])
def test_ground_truth_follows_stage_and_objective(bench, obj, xy):
    core, sim = bench
    zoom = {"10x": 1, "20x": 2, "40x": 4}[obj]
    core.setExposure(12.0)
    img = _snap(core, obj, *xy)
    gt = sim.get_ground_truth()
    checked = 0
    for b in gt["bands"]:
        x, y = int(round(b["x"])), int(round(b["y"]))
        r = 5 * zoom
        inside = r + 2 <= x < 510 - r and r + 2 <= y < 510 - r
        assert b["in_view"] or not inside
        near = [o for o in gt["bands"] if o is not b and o["lane"] == b["lane"] and abs(o["y"] - b["y"]) < 2 * r]
        if not inside or near or b["amount"] < 0.25:
            continue
        rows = img[y - r : y + r + 1, x - 3 * zoom : x + 3 * zoom + 1].mean(axis=1)
        assert abs(int(rows.argmax()) - r) <= 3 * zoom, b
        assert rows.max() > 1.4 * min(rows[0], rows[-1])
        checked += 1
    assert checked >= 3


def test_distances_agree_with_the_pixel_size_at_every_objective(bench):
    core, sim = bench
    spans = []
    for obj in ("10x", "20x", "40x", "100x"):
        _snap(core, obj, 0.0, 0.0)
        ladder = [b["y"] for b in sim.get_band_table() if b["is_ladder"]]
        spans.append((max(ladder) - min(ladder)) * core.getPixelSizeUm())
    assert spans == pytest.approx([spans[0]] * 4, abs=0.02)
