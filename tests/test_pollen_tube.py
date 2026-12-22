"""Behaviour that makes the pollen_tube culture believable and measurable."""

from __future__ import annotations

import numpy as np
import pytest

from virtual_microscope.backends.pollen_tube import create_sim
from virtual_microscope.backends.pollen_tube import growth as g


def _still(seed: int, **kw):
    sim = create_sim(seed=seed, **kw)
    sim.auto_step = False
    return sim


def _walls(cult):
    return cult.P[..., :2] + cult.P[..., 4:6]


def test_only_the_tip_grows():
    """Wall that was laid down stays where it is; new wall appears at the tip only."""
    sim = _still(5)
    c = sim._culture
    up = np.flatnonzero((c.state[:c.n_tubes] == g.GROWING) & (c.cnt > 30))
    before, n0 = _walls(c).copy(), c.cnt.copy()
    for _ in range(40):
        sim.step(0.25)
    grown = 0
    for i in up:
        if c.state[i] != g.GROWING:
            continue
        old = slice(0, n0[i] - 12)
        # a neighbour may push a wall aside by a fraction of the tube's width, no more
        assert np.abs(_walls(c)[i, old] - before[i, old]).max() < 0.5 * c.S[i, g.R0]
        grown += c.cnt[i] > n0[i]
    assert grown >= 3


def test_growth_does_not_depend_on_the_time_step():
    grown = {}
    for dt in (0.1, 1.0):
        total = 0.0
        for seed in (1, 2, 3):
            sim = _still(seed)
            start = np.sum(sim.get_tube_state()["arc_lengths_px"])
            for _ in range(int(round(30 / dt))):
                sim.step(dt)
            total += np.sum(sim.get_tube_state()["arc_lengths_px"]) - start
        grown[dt] = total
    assert grown[0.1] == pytest.approx(grown[1.0], rel=0.08)


@pytest.mark.parametrize("seed", [1, 3, 8])
def test_tips_deflect_or_climb_but_never_cut_through(seed):
    """Distance between a tip and any other tube, in 3-D, never falls much below contact."""
    sim = _still(seed)
    c = sim._culture
    met = 0
    for _ in range(240):
        sim.step(0.5)
        walls = _walls(c)
        met += int(np.any(c.enc >= 0))
        for i in np.flatnonzero((c.state[:c.n_tubes] == g.GROWING) & (c.cnt > 20)):
            tip = c.P[i, c.cnt[i] - 1]
            for j in range(c.n_tubes):
                if j == i or c.cnt[j] < 2 or c.S[j, g.LIFT] > 0.0:
                    continue
                n = c.cnt[j]
                d = np.sqrt(((walls[j, :n] - tip[:2]) ** 2).sum(1) + (c.P[j, :n, g.PZ] - tip[g.PZ]) ** 2)
                k = int(d.argmin())
                assert tip[g.PR] + c.P[j, k, g.PR] - d[k] < 1.5
    assert met > 20


def test_calcium_lags_growth():
    sim = _still(42)
    rate, calcium = [], []
    i = int(np.argmin(np.abs(np.array(sim.get_tube_state()["arc_lengths_px"]) - 90.0)))
    for _ in range(300):
        sim.step(0.25)
        st = sim.get_tube_state()
        rate.append(st["instantaneous_growth_rates_px"][i])
        calcium.append(st["tip_calcium"][i])
    rate, calcium = np.array(rate), np.array(calcium)
    lags = np.arange(-24, 25)
    corr = [np.corrcoef(rate[24:-24], np.roll(calcium, -k)[24:-24])[0, 1] for k in lags]
    lag = lags[int(np.argmax(corr))] * 0.25
    assert max(corr) > 0.9
    assert 0.5 < lag < 0.25 * st["oscillation_periods_steps"][i]


@pytest.mark.parametrize("mode", [0, 1])
def test_images_change_smoothly_through_plugs_bursts_and_germination(mode):
    """Noise-free frames: nothing appears, vanishes or flashes from one frame to the next."""
    sim = _still(42)
    c = sim._culture
    plugs, last = int(c.nplug.sum()), None
    steps = []
    for _ in range(240):
        sim.step(0.25)
        img = sim._render(mode, 0.0)
        img = img if img.ndim == 2 else img[..., 1]
        img = img.reshape(128, 4, 128, 4).mean((1, 3))      # 4 um blocks: ignores moving edges
        if last is not None:
            steps.append(np.abs(img - last).max())
        last = img
    steps = np.array(steps)
    assert c.bursts >= 1 and int(c.nplug.sum()) > plugs and c.germinations >= 1
    assert steps.max() < 4.0 * np.median(steps)
    # a bright tip that advances by 3 um/step fills at most this part of a block per frame
    assert steps.max() < 3.0 * 0.25 / 4.0 * (last.max() - last.min())


def test_imaging_does_not_advance_the_culture():
    a, b = _still(9), _still(9)
    for _ in range(5):
        a.step(1.0)
        b.step(1.0)
        for mode in (0, 1):
            a.mode = mode
            a.snap_frame()
    assert np.array_equal(a._culture.S, b._culture.S)
    assert np.array_equal(a._culture.O, b._culture.O)
    assert np.array_equal(a._render(0, 0.0), b._render(0, 0.0))


def test_latrunculin_swells_the_tip_and_washes_out():
    sim = _still(4)
    sim.state_devices["Perfusion"] = {"label": "Drug"}
    c = sim._culture
    i = int(np.argmax(np.where(c.state[:c.n_tubes] == g.GROWING, -np.abs(c.S[:c.n_tubes, g.LEN] - 60.0), -1e9)))
    r0, front = c.S[i, g.RT], c.S[i, g.FRONT]
    for _ in range(50):
        sim.step(1.0)
    assert c.S[i, g.RT] > 1.2 * r0                  # swollen
    assert c.S[i, g.FRONT] < 0.3 * front            # clear zone invaded
    stalled = c.S[i, g.LEN]
    sim.state_devices["Perfusion"] = {"label": "Wash"}
    for _ in range(50):
        sim.step(1.0)
    assert c.S[i, g.LEN] > stalled + 20.0           # grows on ...
    assert c.S[i, g.RT] < 1.15 * r0                 # ... with a normal tip
    assert c.P[i, :c.cnt[i], g.PR].max() > 1.2 * r0     # and leaves the bulge behind
