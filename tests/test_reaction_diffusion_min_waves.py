"""Behaviour of the reaction_diffusion backend: Min protein waves on a patchy lipid bilayer.

Guards what makes the film believable: smooth motion that does not depend on the step size, waves that
stop at holes and annihilate when they meet, light and temperature that act gradually, and pictures that
agree with the ground truth and never disturb the sample.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.reaction_diffusion import create_sim

PRESETS = ("waves", "spirals", "spots", "stripes", "mitosis", "coral", "labyrinth")


def _sim(**kw):
    sim = create_sim(**{"grid_size": 256, "seed": 3, **kw})
    sim.auto_step = False
    return sim


def _empty(sim):
    """Membrane full of MinD, no MinE, no spontaneous nucleation."""
    sim.U, sim.V = 1.0, 0.0
    sim._pacers = []
    return sim


def _snap(sim, mode, objective=10, **kw):
    sim.mode, sim.current_objectiv = mode, objective
    return sim.snap_frame(**kw)


@pytest.mark.parametrize("preset", ["waves", "mitosis"])
def test_small_and_large_steps_follow_the_same_course(preset):
    fine, coarse = _sim(preset=preset), _sim(preset=preset)
    start = fine.V.copy()
    for _ in range(80):
        fine.step(0.1)
    for _ in range(8):
        coarse.step(1.0)
    on = fine.membrane.solid
    moved = np.abs(fine.V - start)[on].mean()
    assert moved > 0.01
    assert np.abs(fine.V - coarse.V)[on].mean() < 0.05 * moved


def test_motion_is_smooth_at_engine_rate():
    """At 10 steps/s no place on the membrane may switch state between two frames, new rings included."""
    sim = _sim(grid_size=512)
    maps = []
    for _ in range(120):
        sim.step(0.1)
        maps.append(cv2.GaussianBlur(sim._render_raw_fluo_channel(1), (0, 0), 1.0))
    peak = np.array([np.abs(b - a).max() for a, b in zip(maps, maps[1:])])
    assert peak.max() < 75.0          # of about 160 grey levels between stripped and full membrane
    assert np.median(peak) > 2.0      # and it does move


def test_proteins_stay_on_the_membrane_and_do_not_leak_through_holes():
    sim = _empty(_sim())
    sim._feed0[:], sim._kill0[:] = 0.0, 0.0
    on = sim.membrane.solid
    assert 0.80 < on.mean() < 0.999
    # A drop of MinE right on the largest hole, so its edge sees steep gradients.
    y, x = np.unravel_index(np.argmin(sim.membrane.edge), sim.membrane.edge.shape)
    sim.V = 0.3 * sim._bump(x, y, 14.0)
    sim.step(0.03)    # one substep fills the ghost cells
    # Pure diffusion plus conversion keeps the total: nothing may drain into a hole.
    before = float((sim.U + sim.V)[on].sum(dtype=np.float64))
    sim.step(5.0)
    after = float((sim.U + sim.V)[on].sum(dtype=np.float64))
    assert after == pytest.approx(before, rel=2e-3)


def test_waves_annihilate_where_they_meet():
    sim = _empty(_sim())
    sim.membrane.solid[:] = True
    sim._ghosts = tuple(a[:0] for a in sim._ghosts)
    x = np.arange(256)
    sim.V = np.broadcast_to(0.5 * (np.exp(-((x - 70) / 5.0) ** 2) + np.exp(-((x - 186) / 5.0) ** 2)), (256, 256))
    active = []
    for _ in range(30):
        sim.step(1.0)
        active.append(float((sim.V > 0.1).mean()))
    assert max(active) > 0.1
    assert active[-1] < 0.02          # solitons would pass through each other and carry on


@pytest.mark.parametrize("preset", PRESETS)
def test_patterns_stay_alive_and_keep_changing(preset):
    sim = _sim(preset=preset)
    for _ in range(60):
        sim.step(1.0)
    v = sim.V.copy()
    sim.step(5.0)
    assert 0.03 < sim.get_pattern_stats()["coverage_v"] < 0.95
    assert np.abs(sim.V - v).mean() > 5e-4
    assert np.isfinite(sim.V).all() and 0.0 <= sim.V.min() and sim.V.max() < 1.0


def test_light_starts_a_pattern_and_erases_one():
    mask = np.zeros((512, 512), bool)
    mask[190:320, 190:320] = True
    lit = np.zeros((512, 512), bool)
    lit[200:310, 200:310] = True

    sim = _empty(_sim(grid_size=512))
    rise = []
    for _ in range(40):
        sim.snap_frame(mask=mask)
        sim.step(0.1)
        rise.append(float(sim.V[lit].mean()))
    assert rise[0] < 0.05 < 0.15 < rise[-1]          # gradual, then a full-blown pattern
    assert float(sim.V[:100].max()) < 0.01           # only where the light falls

    sim = _sim(grid_size=512, preset="labyrinth")
    assert (sim.V[lit] > 0.1).mean() > 0.2
    sim.state_devices["SLM-Mode"] = {"label": "inhibit"}
    for _ in range(60):
        sim.snap_frame(mask=mask)
        sim.step(0.1)
    assert (sim.V[lit] > 0.1).mean() < 0.03
    assert (sim.V[:120] > 0.1).mean() > 0.2


def test_warm_waves_run_faster_and_cold_ones_stall():
    def progress(label):
        sim = _sim()
        sim.state_devices["Temperature"] = {"label": label}
        sim.step(12.0)                               # the chamber needs a few seconds
        v = sim.V.copy()
        sim.step(0.5)
        return float(np.abs(sim.V - v).mean())

    cold, room, warm = progress("4"), progress("20"), progress("37")
    assert cold < 0.25 * room
    assert warm > 1.2 * room


def test_taking_pictures_does_not_touch_the_sample():
    seen, unseen = _sim(), _sim()
    for _ in range(10):
        for mode in (0, 1, 2):
            _snap(seen, mode, 40)
        seen.step(0.2)
        unseen.step(0.2)
    np.testing.assert_array_equal(seen.V, unseen.V)
    np.testing.assert_array_equal(seen.membrane.clu, unseen.membrane.clu)


def test_same_seed_same_sample():
    a, b, c = _sim(seed=5), _sim(seed=5), _sim(seed=6)
    for s in (a, b, c):
        s.step(1.0)
    np.testing.assert_array_equal(_snap(a, 1), _snap(b, 1))
    assert not np.array_equal(a.V, c.V)
    a.reset()
    a.step(1.0)
    np.testing.assert_array_equal(a.V, b.V)


@pytest.mark.parametrize("objective", [10, 20, 40])
def test_threshold_on_the_mine_channel_finds_the_ground_truth(objective):
    sim = _sim(grid_size=512)
    sim.step(2.0)
    img = cv2.GaussianBlur(_snap(sim, 2, objective), (0, 0), 2.0)
    truth = sim.get_wave_mask()
    assert 0.03 < truth.mean() < 0.9
    level, found = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    found = found > 0
    dice = 2.0 * (found & truth).sum() / (found.sum() + truth.sum())
    assert dice > 0.75


def test_all_channels_show_the_same_bands():
    sim = _sim(grid_size=512)
    sim.step(2.0)
    band = sim.get_wave_mask()
    full = sim.U > 0.8
    mind, mine, label_free = (_snap(sim, m).astype(float) for m in (1, 2, 0))
    assert mine[band].mean() > 2.0 * mine[full].mean()
    assert mind[full].mean() > 1.5 * mind[band].mean()
    hole = sim.membrane.edge < -3
    assert label_free[hole].mean() > label_free[full].mean() + 15    # bare glass is brightest


def test_stage_moves_the_sample_but_not_the_dust_on_the_optics():
    sim = _sim(grid_size=512)
    a = sim._render_raw_fluo_channel(1)
    sim.camera_offset = sim.camera_offset + np.array([37.0, 21.0])
    b = sim._render_raw_fluo_channel(1)
    inner = np.s_[60:-60, 60:-60]
    np.testing.assert_allclose(np.roll(b, (21, 37), (0, 1))[inner], a[inner], atol=1.5)


def test_long_gaps_are_cheap():
    sim = _sim(grid_size=640)
    sim.step(0.1)
    t = time.process_time()
    sim.fast_forward(3600.0)
    assert time.process_time() - t < 3.0
