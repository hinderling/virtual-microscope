"""Guards for the dynamics and image formation of the microfluidic chip.

They do not judge realism. They catch defects that would destroy it: jumps, cells that
glide without working for it, flaws that do not stay on the chip, clipped dye.
"""

from __future__ import annotations

import numpy as np
import pytest

from virtual_microscope.backends.microfluidics import create_sim


def _snap(sim, mode, objective=10, centre=(256, 256), dz=0.0):
    sim.auto_step = False
    sim.current_objectiv = objective
    sim._dof = sim._dof_table[objective]
    sim.camera_offset[0] = centre[0] - 256
    sim.camera_offset[1] = centre[1] - 256
    sim.focal_plane = sim.tissue_z + dz
    sim.mode = mode
    return sim.snap_frame(exposure=50.0).astype(np.float32)


def _distance_to_contour(x, y, cx, cy):
    """Distance of each point to the polygon outline (segments, not nodes)."""
    ex, ey = np.roll(cx, -1) - cx, np.roll(cy, -1) - cy
    dx, dy = x[:, None] - cx, y[:, None] - cy
    t = np.clip((dx * ex + dy * ey) / (ex * ex + ey * ey + 1e-12), 0.0, 1.0)
    return np.hypot(dx - t * ex, dy - t * ey).min(axis=1)


def test_flow_eases_in_and_runs_down_to_zero():
    """Tubing and PDMS are elastic: a pump step reaches the channel gradually."""
    sim = create_sim(n_cells=8, seed=3)
    speed = [sim.sample_velocity(320.0, 256.0)[0]]
    sim.set_pump_rates("Fast", "Fast")
    for _ in range(100):
        sim.step(0.1)
        speed.append(sim.sample_velocity(320.0, 256.0)[0])
    assert max(np.abs(np.diff(speed))) < 0.12 * (speed[-1] - speed[0])
    assert speed[-1] > 2.0 * speed[0]
    sim.set_pump_rates("Off", "Off")
    sim.step(0.5)
    assert 0.0 < sim.sample_velocity(320.0, 256.0)[0] < speed[-1]
    for _ in range(20):
        sim.step(1.0)
    assert float(np.abs(sim.pde.u).max()) == 0.0


def test_membranes_and_organelles_move_continuously():
    """Nothing jumps, also not when the pumps are switched."""
    sim = create_sim(seed=4)
    cells = sim.cells
    worst = [0.0, 0.0, 0.0]
    for k in range(120):
        if k == 60:
            sim.set_pump_rates("Slow", "Fast")
        x, y = cells.nodes_x.copy(), cells.nodes_y.copy()
        lobes, grains = cells.lobes.copy(), cells.granules.copy()
        sim.step(0.1)
        for i in range(cells.n):
            d = _distance_to_contour(cells.nodes_x[i], cells.nodes_y[i], x[i], y[i])
            worst[0] = max(worst[0], float(d.max()))
        worst[1] = max(worst[1], float(np.hypot(*(cells.lobes - lobes).transpose(2, 0, 1)).max()))
        step = (cells.granules - grains)[..., :2].transpose(2, 0, 1)
        worst[2] = max(worst[2], float(np.hypot(*step).max()))
    assert worst[0] < 0.75 and worst[1] < 1.1 and worst[2] < 1.6, worst


def test_cells_crawl_and_do_not_glide():
    """While a cell advances, a good part of its outline keeps its grip on the glass.

    A body that is translated keeps hardly any of its outline in place.
    """
    sim = create_sim(seed=4)
    cells = sim.cells
    kept, glided = [], []
    for _ in range(12):
        x, y, c = cells.nodes_x.copy(), cells.nodes_y.copy(), cells.centre.copy()
        for _ in range(15):
            sim.step(0.1)
        move = cells.centre - c
        for i in np.flatnonzero(np.hypot(*move.T) > 1.5):
            kept.append(np.mean(_distance_to_contour(
                x[i], y[i], cells.nodes_x[i], cells.nodes_y[i]) < 0.35))
            glided.append(np.mean(_distance_to_contour(
                x[i], y[i], x[i] + move[i, 0], y[i] + move[i, 1]) < 0.35))
    assert len(kept) > 30
    assert np.mean(kept) > 1.25 * np.mean(glided)


def test_crawling_is_independent_of_the_time_step():
    speed = {}
    for dt in (0.1, 1.0):
        path = []
        for seed in (1, 2, 3):
            sim = create_sim(seed=seed)
            last = sim.cells.centre.copy()
            for _ in range(40):
                for _ in range(round(1.0 / dt)):
                    sim.step(dt)
                path.append(np.hypot(*(sim.cells.centre - last).T).mean())
                last = sim.cells.centre.copy()
        speed[dt] = np.mean(path)
    assert speed[0.1] == pytest.approx(speed[1.0], rel=0.12)


def test_outlines_stay_simple_and_off_the_wall():
    """Contours never cross themselves, keep their area, and stay in the channel."""
    sim = create_sim(seed=5)
    cells = sim.cells
    for top, bottom in (("Medium", "Medium"), ("Fast", "Fast"), ("Off", "Off")):
        sim.set_pump_rates(top, bottom)
        for _ in range(40):
            sim.step(1.0)
            x, y = cells.nodes_x, cells.nodes_y
            ang = np.arctan2(np.roll(y, -1, 1) - y, np.roll(x, -1, 1) - x)
            turn = np.angle(np.exp(1j * (np.roll(ang, -1, 1) - ang))).sum(axis=1)
            assert np.allclose(turn, 2.0 * np.pi, atol=0.05)
            ratio = cells.areas() / cells.spread_area
            assert ratio.min() > 0.5 and ratio.max() < 1.3
    d = sim.chip.sample(sim.chip.sdf, 0, 0, 512, 512, 512)
    ix = np.clip(cells.nodes_x.astype(int), 0, 511)
    iy = np.clip(cells.nodes_y.astype(int), 0, 511)
    assert d[iy, ix].min() > 0.0


def test_cells_keep_moving_after_they_found_the_attractant():
    sim = create_sim(seed=2)
    for _ in range(120):
        sim.step(1.0)
    before = sim.cells.centre.copy()
    for _ in range(25):
        sim.step(1.0)
    moved = np.hypot(*(sim.cells.centre - before).T)
    assert np.median(moved) > 4.0


def test_chip_flaws_belong_to_the_chip():
    """Dust stays at its place when the stage moves and when cells and dye change."""
    sim = create_sim(n_cells=4, seed=42)
    a = _snap(sim, 0, 20, (300, 90))
    for _ in range(20):
        sim.step(1.0)
    b = _snap(sim, 0, 20, (320, 90))   # 20 world px = 40 camera px
    solid = np.s_[:300, 40:]
    left, right = a[solid], b[:300, :-40]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    assert np.corrcoef(left.ravel(), right.ravel())[0, 1] > 0.3
    # Another chip has other flaws, the same seed gives the same chip
    assert create_sim(n_cells=4, seed=42).chip.grains == sim.chip.grains
    assert create_sim(n_cells=4, seed=43).chip.grains != sim.chip.grains


def test_dye_image_keeps_its_gradation():
    """No clipping, light spills onto dark PDMS, and cells displace dye."""
    sim = create_sim(seed=42)
    for _ in range(40):
        sim.step(1.0)
    img = _snap(sim, 2)
    assert np.percentile(img, 99.9) < 235.0
    near = img[340:348, 300:480].mean()
    far = img[480:505, 300:480].mean()
    stream = img[300:325, 300:480].mean()
    assert stream > 3.0 * near and near > far + 1.0
    under = sim._cell_maps()["thick"]
    y, x = np.mgrid[0:512, 0:512]
    lower = (y > 290) & (y < 322) & (x > 200)
    assert img[lower & (under > 3.0)].mean() < 0.96 * img[lower & (under == 0.0)].mean()


def test_channels_agree_and_imaging_changes_nothing():
    sim = create_sim(seed=8)
    for _ in range(5):
        sim.step(1.0)
    nodes, t = sim.cells.nodes_x.copy(), sim.time
    phase = _snap(sim, 0)
    dapi = _snap(sim, 1)
    _snap(sim, 2)
    assert sim.time == t and np.array_equal(nodes, sim.cells.nodes_x)
    thick = sim._cell_maps()["thick"]
    nuclei = dapi > 60.0
    assert nuclei.sum() > 200
    assert (thick[nuclei] > 0.5).mean() > 0.95
    medium = (thick == 0.0) & (sim._chip_view(0.0)["lumen"] > 0.99)
    assert phase[nuclei].mean() < 0.8 * phase[medium].mean()


def test_same_seed_same_movie():
    a, b = create_sim(seed=9), create_sim(seed=9)
    for _ in range(6):
        a.step(0.7)
        b.step(0.7)
    assert np.array_equal(a.cells.nodes_x, b.cells.nodes_x)
    assert np.array_equal(a.particles.x, b.particles.x)
    assert np.array_equal(_snap(a, 0), _snap(b, 0))
