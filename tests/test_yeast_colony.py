"""Behaviour of the budding-yeast colony: nothing jumps, nothing overlaps, drugs act.

The pictures themselves are judged by eye; these tests guard the properties that make
them believable.
"""

import numpy as np
import pytest

from virtual_microscope.backends.yeast import colony as col
from virtual_microscope.backends.yeast import create_sim


def _sim(seed=5, temp="30", obj=100, **kw):
    sim = create_sim(seed=seed, **kw)
    sim.auto_step = False
    sim.current_objectiv = obj
    sim.state_devices["Temperature"] = {"label": temp}
    return sim


def _run(sim, units, dt=0.5):
    for _ in range(int(round(units / dt))):
        sim.step(dt)
    return sim


def _clean(sim, mode):
    """Picture without camera noise."""
    return sim._render_viewport(mode, sim._focus_height).copy()


def test_division_is_seamless_in_state_and_picture():
    """The daughter is already there as the bud: separating must not change a pixel."""
    sim = _sim()
    seen = 0
    for _ in range(400):
        sim.step(0.1)
        S, n = sim.colony.S, sim.n_cells
        due = np.flatnonzero((S.phase[:n] == col.M_BUD) & (S.timer[:n] < 0.05) & ~S.dead[:n]
                             & (np.abs(S.pos[:n, 0, :2] - 256.0).max(axis=1) < 24.0))
        if not len(due):
            continue
        i = int(due[0])
        # just before the split: septum closed
        S.timer[i] = 1e-6
        sim._stamp += 1
        before = [_clean(sim, m) for m in range(3)]
        bud = S.pos[i, 1].copy()
        births = sim.colony.births
        sim.step(1e-4)
        if sim.colony.births == births:
            continue
        S = sim.colony.S
        daughter = int(np.flatnonzero(S.bond[: sim.n_cells] == i)[-1])
        assert np.linalg.norm(S.pos[daughter, 0] - bud) < 0.02
        # a daughter placed 0.3 um off would change single pixels by 35 to 130 grey levels
        for m, a in enumerate(before):
            assert np.abs(_clean(sim, m) - a).max() < 8.0, f"picture jumps in mode {m}"
        seen += 1
        if seen == 3:
            break
    assert seen == 3


def test_attached_cells_move_smoothly():
    """No attached cell body moves by more than a fraction of its radius per 0.1 units."""
    sim = _run(_sim(), 10)
    worst, prev = 0.0, None
    for _ in range(120):
        S, n = sim.colony.S, sim.n_cells
        now = {S.tough[i]: (S.pos[i, 0].copy(), S.r[i, 0]) for i in range(n) if S.fly[i] == 0}
        if prev:
            for k, (p, r) in now.items():
                if k in prev:
                    worst = max(worst, float(np.linalg.norm(p - prev[k][0])) / r)
                    assert abs(r - prev[k][1]) < 0.05
        prev = now
        sim.step(0.1)
    assert 0.0 < worst < 0.2


def test_result_does_not_depend_on_step_size():
    counts = {dt: [] for dt in (0.1, 1.0)}
    for seed in (1, 2, 3):
        for dt in counts:
            gt = _run(_sim(seed), 24, dt).get_ground_truth()
            counts[dt].append((gt["n_cells"], gt["total_divisions"]))
    a, b = (np.mean(counts[dt], axis=0) for dt in (0.1, 1.0))
    assert np.all(np.abs(a - b) / a < 0.10), (a, b)


def test_cells_push_instead_of_overlapping():
    """In a crowded colony touching bodies are only slightly flattened against each other."""
    sim = _run(_sim(), 40)
    S, n = sim.colony.S, sim.n_cells
    squeeze = []
    for i in range(n):
        for j in range(i + 1, n):
            if S.fly[i] or S.fly[j]:
                continue
            for L in range(2):
                for M in range(2):
                    ri, rj = S.r[i, L], S.r[j, M]
                    if ri < 0.8 or rj < 0.8:
                        continue
                    d = float(np.linalg.norm(S.pos[i, L] - S.pos[j, M]))
                    if d < ri + rj:
                        squeeze.append((ri + rj - d) / min(ri, rj))
    assert len(squeeze) > 100, "cells of a colony touch"
    assert np.median(squeeze) < 0.20
    assert np.quantile(squeeze, 0.99) < 0.45


def test_same_seed_same_result_and_rendering_is_pure():
    a, b = _sim(9), _sim(9)
    for _ in range(15):
        a.step(0.3)
        b.step(0.3)
        for m in range(3):
            a.mode = m
            a.snap_frame()
    assert a.n_cells == b.n_cells
    for x, y in zip(a.colony.S, b.colony.S):
        assert np.array_equal(x[: a.n_cells], y[: b.n_cells])


@pytest.mark.parametrize("drug", ["nocodazole", "hydroxyurea"])
def test_arrest_with_large_buds_and_release(drug):
    sim = _sim(n_cells=100)
    sim.apply_drug(drug)
    _run(sim, 22)
    gt = sim.get_ground_truth()
    assert gt["bud_index"] > 0.8
    S, n = sim.colony.S, sim.n_cells
    held = (S.phase[:n] == gt["arrest_phase"]) & ~S.dead[:n] & (S.arrest[:n] > 8.0)
    assert held.sum() > 20
    assert np.median(S.r[:n, 1][held] / S.r[:n, 0][held]) > 0.6       # large buds
    before = gt["total_divisions"]
    sim.remove_drug()
    _run(sim, 12)
    assert sim.get_ground_truth()["total_divisions"] > before + 20


def test_alpha_factor_makes_mating_projections():
    sim = _sim(n_cells=100)
    sim.apply_drug("alpha_factor")
    _run(sim, 22)
    S, n = sim.colony.S, sim.n_cells
    live = ~S.dead[:n]
    assert sim.get_ground_truth()["bud_index"] < 0.1
    assert np.median(S.shmoo[:n][live]) > 0.5


def test_dirt_moves_with_the_stage_but_dust_does_not():
    """Particles sit on the glass; dust sits on the camera and stays where it is."""
    sim = _sim(n_cells=0, obj=20)
    maps = []
    for off in (0.0, 20.0):
        sim.camera_offset = np.array([off, 0.0])
        sim._stamp += 1
        maps.append(_clean(sim, 0) / sim._renderer._dust_map(20, 512, 512))
    shift = int(round(20.0 * 2.0))
    a, b = maps[0][20:-20, shift + 20:-20], maps[1][20:-20, 20:-shift - 20]
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.9


def test_focus_knob_changes_the_picture_gradually():
    sim = _sim()
    frames = []
    for z in np.arange(0.0, 3.01, 0.25):
        sim.focal_plane = float(z)
        frames.append(_clean(sim, 0))
    steps = [np.abs(b - a).mean() for a, b in zip(frames, frames[1:])]
    assert np.abs(frames[-1] - frames[0]).mean() > 8.0
    assert max(steps) < 3.0 * np.median(steps)


def test_vacuoles_only_remove_light_that_is_there(monkeypatch):
    """Nowhere, e.g. where a vacuole meets the wall, may the GFP light sum up below zero."""
    sim = _sim(11)
    merge, lowest = sim._renderer._merge, []

    def spy(*args):
        out = merge(*args)
        lowest.append(float(out.min()))
        return out

    monkeypatch.setattr(sim._renderer, "_merge", spy)
    S, n = sim.colony.S, sim.n_cells
    S.vac[:n, 0, 0] = 0.0
    S.vac[:n, 0, 0, 0] = 0.85 * S.r[:n, 0]          # large vacuoles bulging over the outline
    S.vac[:n, 0, 0, 3] = 0.55 * S.r[:n, 0]
    sim._stamp += 1
    _clean(sim, 2)
    assert len(lowest) == 1
    assert lowest[0] > -1e-3
