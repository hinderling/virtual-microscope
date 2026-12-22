"""Biology and continuity of the epithelial sheet in the wound_healing backend."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends.wound_healing import create_sim

CHANNELS = {0: ("Open", "WHITE"), 1: ("SCFP2(434/474)", "UV"), 2: ("mScarlet3(569/592)", "GREEN")}


def _snap(sim, mode: int, objective: int = 10) -> np.ndarray:
    filt, led = CHANNELS[mode]
    sim.state_devices.update({
        "Filter Wheel": {"label": filt}, "LED": {"label": led}, "Objective": {"label": f"{objective}x"}})
    return sim.snap_frame(exposure=50.0 if mode == 0 else 100.0).astype(np.float32)


def _disc(cx: float, cy: float, r: float) -> np.ndarray:
    y, x = np.mgrid[:512, :512]
    return (np.hypot(x - cx, y - cy) < r).astype(np.uint8)


def _closing_curve(dt: float, steps: int = 60, **kw) -> np.ndarray:
    sim = create_sim(**{"n_cells": 180, "seed": 1, **kw})
    area = [sim.get_wound_area()]
    for _ in range(steps):
        for _ in range(round(1.0 / dt)):
            sim.step(dt=dt)
        area.append(sim.get_wound_area())
    return np.array(area)


def test_wound_recoils_then_closes_without_jumps():
    """A cut first gapes, then shrinks steadily; coverage never jumps."""
    area = _closing_curve(1.0, 150, seed=3)
    start = area[0]
    assert area[1:6].max() >= start                     # recoil of the wounded edge
    assert area[1:6].max() < 1.10 * start
    assert area[12] > 0.75 * start                      # lag before spreading
    assert area[40] < 0.70 * start
    assert area[-1] == 0.0
    assert np.abs(np.diff(area)).max() < 0.05 * start
    assert np.diff(area[10:]).max() < 0.01 * start      # no reopening


def test_closure_does_not_depend_on_the_time_step():
    fine = np.mean([_closing_curve(0.25, seed=s) for s in (1, 2, 3)], axis=0)
    coarse = np.mean([_closing_curve(1.0, seed=s) for s in (1, 2, 3)], axis=0)
    assert np.abs(fine - coarse).max() < 0.08 * fine[0]


def test_motility_sets_the_closure_rate():
    slow, normal, fast = (_closing_curve(1.0, 40, migration_speed=v)[-1] for v in (0.7, 2.4, 4.8))
    assert slow > 1.3 * normal > 1.3 * fast


def test_cells_move_smoothly_and_never_pop_in():
    """Tracks have no jumps; new cells arise next to their mother or enter from outside."""
    sim = create_sim(n_cells=180, seed=4)
    for _ in range(140):
        n = sim.n_cells
        before, alive = sim.centers[:n].copy(), sim.alive[:n].copy()
        sim.step(dt=1.0)
        both = alive & sim.alive[:n]
        assert np.hypot(*(sim.centers[:n] - before)[both].T).max() < 3.0
        for x, y in sim.centers[n: sim.n_cells]:
            rim = min(x, y, sim.width - x, sim.height - y)
            mother = np.hypot(before[alive, 0] - x, before[alive, 1] - y).min()
            assert rim < 12.0 or mother < 4.0


@pytest.mark.parametrize("dt", [1.0, 0.25])
@pytest.mark.parametrize("n_cells, seed, laser", [(240, 5, False), (240, 3, False), (180, 6, True)])
def test_bodies_speed_up_and_slow_down_gradually(n_cells, seed, laser, dt):
    """No cell in view starts or stops at once, also not when the gap has closed under it."""
    sim = create_sim(n_cells=n_cells, seed=seed)
    if laser:                                           # cut a second wound into the healed sheet
        while sim.get_wound_area() > 0.0:
            sim.step(dt=1.0)
        for _ in range(25):
            sim.step(dt=1.0)
        sim.ablate_mask(_disc(256.0, 256.0, 54.0))
    velocity = np.zeros((0, 2))
    known = np.zeros(0, bool)
    closed = 0.0
    while closed < 15.0:
        n = sim.n_cells
        before, alive = sim.centers[:n].copy(), sim.alive[:n].copy()
        sim.step(dt=dt)
        both = alive & sim.alive[:n] & (before > 0.0).all(1) & (before < (sim.width, sim.height)).all(1)
        now = (sim.centers[:n] - before) / dt
        assert np.hypot(*now[both].T).max() < 2.5       # bodies do not outrun the front
        same = known & both[: len(known)]
        assert np.hypot(*(now[: len(known)] - velocity)[same].T).max(initial=0.0) < 0.9
        velocity, known = now, both
        closed += dt * (sim.get_wound_area() == 0.0)


def test_front_pulls_the_sheet_forward():
    """The lamellipodium leads, its cell follows, and speed decays into the sheet."""
    sim = create_sim(n_cells=180, seed=2)
    for _ in range(12):
        sim.step(dt=1.0)
    n = sim.n_cells
    x0, alive = sim.centers[:n, 0].copy(), sim.alive[:n].copy()
    area0 = sim.get_wound_area()
    for _ in range(28):
        sim.step(dt=1.0)
    ok = alive & sim.alive[:n]
    inward = np.where(x0 < 256, 1.0, -1.0) * (sim.centers[:n, 0] - x0)
    depth = np.abs(x0 - 256)
    front = ok & (depth < np.quantile(depth[ok], 0.15))
    deep = ok & (depth > np.quantile(depth[ok], 0.75))
    assert inward[front].mean() > 4.0
    assert inward[front].mean() > 2.5 * abs(inward[deep].mean())
    edge_advance = (area0 - sim.get_wound_area()) / (2.0 * sim.height)
    assert edge_advance > inward[front].mean()


def test_leaders_pull_fingers_out_of_a_wide_front():
    """In a wide gap some leaders with their followers get cell lengths ahead of the rest."""
    lead = []
    for seed in (1, 2, 3):
        sim = create_sim(n_cells=240, seed=seed, wound_width=250)
        for _ in range(70):
            sim.step(dt=1.0)
        sheet = sim._sheet
        covered = sheet.phi[sheet._world_slices()] > 0.0
        half = covered.shape[1] // 2
        for side in (covered[:, :half], covered[:, half:][:, ::-1]):
            front = 2.0 * np.cumprod(side, axis=1).sum(axis=1)      # grid nodes are 2 px apart
            lead.append((front.max() - np.median(front)) / sheet.r_mean)
        assert (sheet.train > 0.5).any()
    assert np.mean(lead) > 1.5


def test_ecadherin_sits_between_cells_but_not_on_the_free_edge():
    sim = create_sim(n_cells=180, seed=6)
    for _ in range(25):
        sim.step(dt=1.0)
    out = sim._layers()
    free, junction = out["free"], out["junction"]
    assert np.quantile(junction[free > 30.0], 0.97) > 0.6
    assert junction[(free > 0.0) & (free < 4.0)].max() < 0.05
    assert junction[free < -1.0].max() == 0.0


def test_new_junctions_mature_gradually_after_the_fronts_meet():
    sim = create_sim(n_cells=180, seed=8, confluent=True)
    sim.apply_slm_mask(_disc(256, 256, 30))
    region = _disc(256, 256, 14).astype(bool)[::2, ::2]     # the sheet grid has 2 px nodes
    sheet = sim._sheet
    signal = []
    while sim.wound_region is not None:
        sim.step(dt=1.0)
        assert sim._time < 200
    for _ in range(70):
        signal.append(float(sheet.mature[sheet._world_slices()][region].mean()))
        sim.step(dt=1.0)
    signal = np.array(signal)
    assert signal[0] < 0.35 and signal[-1] > 0.85
    assert np.abs(np.diff(signal)).max() < 0.10


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_consecutive_frames_change_gently(mode):
    """Small time steps give small image changes, also while fronts merge and cells divide."""
    sim = create_sim(n_cells=180, seed=5)
    for _ in range(62):
        sim.step(dt=1.0)
    last = _snap(sim, mode)
    change = []
    for _ in range(24):
        sim.step(dt=0.25)
        now = _snap(sim, mode)
        change.append(np.abs(now - last).mean())
        last = now
    assert max(change) < 2.0 * np.median(change) + 0.3


def test_rendering_does_not_advance_the_sample():
    a, b = (create_sim(n_cells=150, seed=7) for _ in range(2))
    for _ in range(3):
        for sim in (a, b):
            sim.step(dt=1.0)
        for mode in CHANNELS:
            for objective in (10, 20, 40):
                _snap(b, mode, objective)
    assert np.array_equal(a.centers, b.centers)
    assert np.array_equal(a._sheet.phi, b._sheet.phi)
    assert np.array_equal(a._cytosol.now[0], b._cytosol.now[0])


def test_reset_restores_the_fresh_scratch():
    sim = create_sim(n_cells=180, seed=9)
    centers, alive, area = sim.centers.copy(), sim.alive.copy(), sim.get_wound_area()
    for _ in range(60):
        sim.step(dt=1.0)
    assert sim.get_wound_area() < area
    sim.reset_sample()
    assert np.array_equal(sim.alive, alive)
    assert np.allclose(sim.centers[alive], centers[alive])
    assert sim.get_wound_area() == area


def test_density_is_restored_by_division_not_by_insertion():
    sim = create_sim(n_cells=180, seed=3)
    wounded = int(sim.alive[: sim.n_cells].sum())
    for _ in range(400):
        sim.step(dt=1.0)
    now = int(sim.alive[: sim.n_cells].sum())
    assert wounded < now < 1.2 * 180
