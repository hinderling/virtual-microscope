"""What must stay true of the crawling fibroblasts, however their look is tuned."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.optogenetic import create_sim
from virtual_microscope.sims.cell import motility as mo
from virtual_microscope.sims.cell.population import ANAPHASE, SPREADING


def _run(sim, seconds, dt=0.1):
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)


def _nuclei(sim):
    """Unwrapped nucleus positions by cell id."""
    return {c.id: sim.pop.st[c._i, [mo.S_NX, mo.S_NY]].copy() for c in sim._cells}


def test_same_seed_same_dish_and_reset():
    a, b = create_sim(n_cells=12, world_size=400, seed=4), create_sim(n_cells=12, world_size=400, seed=4)
    start = a.pop.phi.copy()
    _run(a, 2.0), _run(b, 2.0)
    assert np.array_equal(a.pop.phi, b.pop.phi)
    assert np.array_equal(a.snap_frame(exposure=50), b.snap_frame(exposure=50))
    a.reset()
    assert np.array_equal(a.pop.phi, start)


def test_looking_does_not_change_the_cells():
    watched, alone = create_sim(n_cells=12, world_size=400, seed=1), create_sim(n_cells=12, world_size=400, seed=1)
    for _ in range(8):
        for mode in (0, 1, 2):
            watched.mode = mode
            watched.snap_frame(exposure=50)
        watched.step(0.1)
        alone.step(0.1)
    for name in ("phi", "rac", "fa", "st", "gran", "mito"):
        assert np.array_equal(getattr(watched.pop, name), getattr(alone.pop, name)), name


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_nothing_jumps_between_frames(mode):
    """Through a complete division and a cell death no spot of the image changes abruptly."""
    sim = create_sim(n_cells=20, world_size=512, seed=0)
    clean, last, worst = [], None, 0.0
    ids = _nuclei(sim)
    for _ in range(260):
        sim.step(0.1)
        now = _nuclei(sim)
        for k in now.keys() & ids.keys():
            assert np.hypot(*(now[k] - ids[k])) < 1.2 or np.hypot(*(now[k] - ids[k])) > 250   # periodic images
        ids = now
        sim.mode = mode
        img = sim._render_for_mode(mode)            # without camera noise
        img = cv2.blur(img, (7, 7)) / max(np.percentile(img, 99.5), 1e-6)
        if last is not None:
            worst = max(worst, float(np.abs(img - last).max()))
        last = img
    assert worst < 0.30, worst


def test_step_length_does_not_matter():
    out = []
    for dt in (0.05, 0.5):
        speed, area = [], []
        for seed in (0, 1):
            sim = create_sim(n_cells=24, world_size=540, seed=seed)
            _run(sim, 12.0, dt)
            rest = np.array([c.phase == "interphase" for c in sim._cells])
            speed += list(np.hypot(*sim.velocities[rest].T))
            area += list(sim.areas[rest])
        out.append((np.mean(speed), np.mean(area)))
    assert out[1][1] == pytest.approx(out[0][1], rel=0.06)
    assert out[1][0] == pytest.approx(out[0][0], rel=0.35)


def test_neighbours_press_but_do_not_run_through_each_other():
    sim = create_sim(n_cells=70, world_size=500, seed=2)
    _run(sim, 15.0)
    mo.add_occupancy(sim.pop.occ, sim.pop.phi, sim.pop.box, sim.pop.org, sim.pop.weight, sim.pop.alive)
    assert np.isfinite(sim.pop.phi).all() and np.isfinite(sim.pop.rac).all()
    covered = sim.pop.occ > 0.5
    assert (sim.pop.occ > 1.5).sum() < 0.01 * covered.sum()
    assert covered.mean() > 0.5         # and it really is a crowd


def test_adhesions_stay_where_they_formed():
    sim = create_sim(n_cells=10, world_size=400, seed=3)
    fa0 = sim.pop.fa.copy()
    _run(sim, 1.5)
    fa1 = sim.pop.fa
    # the same adhesion in the same slot: it has simply grown older
    same = (fa0[..., mo.F_ON] == 1) & (fa1[..., mo.F_ON] == 1) & (fa1[..., mo.F_AGE] > 1.5)
    assert same.sum() > 20
    d = fa1[same][:, [mo.F_X, mo.F_Y]] - fa0[same][:, [mo.F_X, mo.F_Y]]
    size = 400.0
    assert np.abs(d - size * np.round(d / size)).max() < 1e-9


def test_light_ahead_of_the_nucleus_steers_only_sensitive_cells():
    """The feedback loop of the example notebook, in short."""
    moved = {}
    for kind in ("optogenetic", "normal"):
        sim = create_sim(n_cells=20, world_size=512, seed=0, cell_type=kind)
        start = _nuclei(sim)
        for _ in range(50):
            mask = np.zeros((512, 512), np.uint8)
            for x, y in sim.centers:
                cv2.circle(mask, (int(x), int(y) - 20), 12, 255, -1)
            sim.apply_optogenetic_stimulator(mask)
            _run(sim, 0.4)
        end = _nuclei(sim)
        up = [start[k][1] - end[k][1] for k in start.keys() & end.keys()]
        up = [u for u in up if abs(u) < 200]
        moved[kind] = np.median(up)
        if kind == "optogenetic":       # individuals: some race ahead, some hardly react
            assert np.percentile(up, 85) - np.percentile(up, 15) > 15.0
    assert moved["optogenetic"] > 10.0
    assert abs(moved["normal"]) < 5.0


def test_light_stays_on_until_the_pattern_is_cleared():
    sim = create_sim(n_cells=10, world_size=512, seed=0)
    mask = np.zeros((512, 512), np.uint8)
    mask[100:200, 100:300] = 255
    sim.apply_optogenetic_stimulator(mask)
    sim.step(0.1)
    assert sim.pop.light[150, 200] > 0.95 and sim.pop.light[300, 200] == 0.0
    sim._stim_mask = None
    assert not sim.pop.light.any()


@pytest.mark.parametrize("objective,offset", [(10, 0.0), (20, 0.0), (40, 0.0)])
def test_light_lands_where_the_camera_shows_it(objective, offset):
    sim = create_sim(n_cells=6, world_size=600, seed=0)
    sim.current_objectiv = objective
    mask = np.zeros((512, 512), np.uint8)
    cv2.circle(mask, (380, 140), 60, 255, -1)
    sim.apply_optogenetic_stimulator(mask)
    x0, y0, s = sim._view_origin()
    y, x = np.nonzero(sim.pop.light > 0.5 * sim.pop.light.max())
    assert x.mean() == pytest.approx(x0 + 380 / s, abs=1.0)
    assert y.mean() == pytest.approx(y0 + 140 / s, abs=1.0)


def test_daughters_part_without_a_flicker():
    """Two cells take over from one: granules, highlights and brightness must carry on."""
    sim = create_sim(n_cells=6, world_size=512, seed=1)
    p = sim.pop
    i = int(np.argmax(p.alive & (p.mode == 0)))
    p._start_mitosis(i)
    while p.mode[i] != ANAPHASE:
        sim.step(0.1)
    sim.current_objectiv, sim.mode = 20, 0
    sim.camera_offset = p.st[i, [mo.S_CX, mo.S_CY]] - 256.0
    last, parted, change = None, 0, {True: [], False: []}
    while parted < 12:
        frame = cv2.blur(sim._render_for_mode(0).astype(np.float32), (5, 5))
        now = p.mode[i] == SPREADING
        if last is not None:
            change[bool(now and parted == 1)].append(np.abs(frame - last).max())
        parted += int(now)
        last = frame
        sim.step(0.1)
    assert max(change[True]) < 1.5 * max(change[False])


def test_a_division_is_under_way_when_the_lamp_goes_on():
    sim = create_sim(seed=0)
    assert "metaphase" in sim.get_ground_truth()["phase"] or "prophase" in sim.get_ground_truth()["phase"]
    n = sim.n_cells
    _run(sim, 25.0, 0.25)
    assert sim.n_cells > n


def test_simple_segmentation_finds_what_is_there():
    """Threshold and watershed, as in class, must agree with the ground truth."""
    sim = create_sim(seed=1)
    truth = sim.get_ground_truth()
    sim.mode = 1
    dapi = cv2.GaussianBlur(sim.snap_frame(exposure=80), (0, 0), 1.0)
    _, bw = cv2.threshold(dapi, 0, 255, cv2.THRESH_OTSU)
    nuclei = truth["nuclei"] > 0
    both = np.logical_and(bw > 0, nuclei).sum() / np.logical_or(bw > 0, nuclei).sum()
    assert both > 0.75, both
    sim.mode = 2
    actin = cv2.GaussianBlur(sim.snap_frame(exposure=100), (0, 0), 1.0)
    _, bw = cv2.threshold(np.minimum(actin, 60), 0, 255, cv2.THRESH_OTSU)
    cells = truth["labels"] > 0
    both = np.logical_and(bw > 0, cells).sum() / np.logical_or(bw > 0, cells).sum()
    assert both > 0.85, both
