"""spt backend: motion, ground truth and image have to tell the same, continuous story."""

from __future__ import annotations

import numpy as np
import pytest

from virtual_microscope.backends.spt import create_sim, setup_spt
from virtual_microscope.backends.spt import kernels as K
from virtual_microscope.backends.spt.cells import ChurningTexture, edge_distance


@pytest.fixture(scope="module")
def tracks():
    """60 s of ground-truth positions (µm) at 0.1 s, without bleaching."""
    sim = create_sim(seed=3, bleach_rate=0.0, replenish_rate=0.0)
    xy, ident = [], []
    for _ in range(600):
        xy.append(sim._st[: sim.n_total, :2].copy())
        ident.append(sim._ident[: sim.n_total].copy())
        sim.step(0.1)
    return sim, np.array(xy), np.array(ident)


def _msd(tracks, kind: int, lag: int) -> float:
    sim, xy, ident = tracks
    m = sim._kind[: sim.n_total] == kind
    d2 = ((xy[lag:, m] - xy[:-lag, m]) ** 2).sum(-1)
    return float(d2[ident[lag:, m] == ident[:-lag, m]].mean())


def test_motion_does_not_depend_on_step_size_or_on_looking():
    a, b, c = (create_sim(seed=7) for _ in range(3))
    for _ in range(50):
        a.step(0.1)
        a.snap_frame()
    for _ in range(5):
        b.step(1.0)
    for _ in range(200):
        c.step(0.025)
    for other in (b, c):
        np.testing.assert_array_equal(a._st, other._st)
        np.testing.assert_array_equal(a._cells.R, other._cells.R)
        np.testing.assert_array_equal(a._drift_accumulator, other._drift_accumulator)


def test_motion_types_differ_in_their_msd(tracks):
    # Free: straight line with the requested D. Confined: levels off below the corral size.
    # Directed: grows faster than linearly.
    for lag in (1, 10, 50):
        assert _msd(tracks, K.FREE, lag) / (4 * 0.1 * lag) == pytest.approx(0.1, rel=0.12)
    assert _msd(tracks, K.CONFINED, 100) < 0.6 * 10 * _msd(tracks, K.CONFINED, 10)
    assert _msd(tracks, K.CONFINED, 100) < 2 * 0.5**2
    assert _msd(tracks, K.DIRECTED, 20) > 2 * 4 * _msd(tracks, K.DIRECTED, 5)


def test_molecules_never_jump(tracks):
    _, xy, ident = tracks
    step = np.hypot(*np.moveaxis(np.diff(xy, axis=0), -1, 0))[ident[1:] == ident[:-1]]
    assert step.max() < 1.2     # µm in 0.1 s; a relocated molecule is a new one, with a new track_id


def test_molecules_stay_on_the_cell_and_cells_do_not_overlap():
    sim = create_sim(seed=1)
    for _ in range(12):
        sim.step(10.0)
        c = sim._cells
        for x, y in sim._st[: sim.n_total, :2]:
            assert edge_distance(x, y, 0, c.cx, c.cy, c.R, c.S) > -0.6
        W = sim._world_um
        th = np.linspace(0, 2 * np.pi, c.R.shape[1], endpoint=False)
        for a in range(c.n):
            px, py = c.cx[a] + c.R[a] * np.cos(th), c.cy[a] + c.R[a] * np.sin(th)
            for b in range(c.n):
                dx, dy = c.cx[a] - c.cx[b], c.cy[a] - c.cy[b]
                if b == a or np.hypot(dx - W * round(dx / W), dy - W * round(dy / W)) > c.R[a].max() + c.R[b].max():
                    continue
                ox, oy = px - W * round(dx / W), py - W * round(dy / W)
                worst = max(edge_distance(x, y, b, c.cx, c.cy, c.R, c.S) for x, y in zip(ox[::4], oy[::4]))
                assert worst < 0.5


def test_cell_edge_and_image_change_gradually():
    sim = create_sim(seed=4)
    sim.current_objectiv = 100
    sim.mode = 1
    R0 = sim._cells.R.copy()
    f0 = sim.snap_frame().astype(float)
    for _ in range(30):
        sim.step(0.1)
        assert np.abs(sim._cells.R[0] - R0[0]).max() < 0.1      # µm in 0.1 s
        f1 = sim.snap_frame().astype(float)
        assert np.abs(f1 - f0).mean() < 6.0
        assert abs(f1.mean() - f0.mean()) < 1.0
        R0, f0 = sim._cells.R.copy(), f1


def test_texture_is_continuous_and_never_repeats():
    churn = ChurningTexture(5)
    args = ((80.0, 38.0, 18.0), (0.5, 0.55, 0.5), 0.0)
    at = {}
    for t in (0.0, 0.1, 17.9, 18.1, 41.0, 95.0, 210.0, 420.0):
        at[t] = np.empty((512, 512), np.float32)
        churn.blend(t, *args, at[t])
    assert np.abs(at[0.1] - at[0.0]).max() < 0.1
    assert np.abs(at[18.1] - at[17.9]).max() < 0.2
    for t in (95.0, 210.0, 420.0):
        assert abs(np.corrcoef(at[0.0].ravel(), at[t].ravel())[0, 1]) < 0.3
        assert at[t].std() == pytest.approx(at[0.0].std(), rel=0.15)


@pytest.mark.parametrize("mode", [0, 1])
def test_ground_truth_positions_match_the_image(mode):
    sim = create_sim(seed=2)
    sim.current_objectiv = 100
    sim.mode = mode
    hits = []
    for _ in range(5):
        sim.step(2.0)
        img = sim.snap_frame(exposure=10.0).astype(float)
        pts = [p for p in sim.get_visible_particles() if p["bright"] and not p["bleached"] and p["z_um"] < 0.12]
        for p in pts:
            x, y = p["x_px"], p["y_px"]
            if not (12 < x < 499 and 12 < y < 499) or any(
                q is not p and np.hypot(q["x_px"] - x, q["y_px"] - y) < 10 for q in pts
            ):
                continue
            ix, iy = int(round(x)), int(round(y))
            box = img[iy - 5 : iy + 6, ix - 5 : ix + 6]
            ring = np.median(np.concatenate([box[0], box[-1], box[:, 0], box[:, -1]]))
            w = np.clip(box[2:-2, 2:-2] - ring, 0, None)
            hits.append((w.max() / max(ring, 1.0), (w * np.arange(-3, 4)).sum() / w.sum() + ix - x,
                         (w * np.arange(-3, 4)[:, None]).sum() / w.sum() + iy - y))
    hits = np.array(hits)
    assert len(hits) > 100
    assert np.mean(hits[:, 0] > 0.2) > 0.8                      # nearly all of them can be seen
    assert np.abs(np.median(hits[:, 1:], axis=0)).max() < 0.25  # and where the ground truth says
    assert np.median(np.hypot(hits[:, 1], hits[:, 2])) < 0.9


def test_brighter_laser_bleaches_faster():
    left = []
    for power in (0.5, 4.0):
        sim = create_sim(seed=1, bleach_rate=0.01, replenish_rate=0.0)
        for _ in range(40):
            sim.snap_frame(intensity=power)
            sim.step(1.0)
        left.append(sim.get_gt_summary()["n_currently_active"])
    assert left[1] < 0.6 * left[0]


def test_opens_at_100x_in_tirf():
    import virtual_microscope.engine.simulation_bridge as bridge

    core, _ = setup_spt()
    try:
        assert core.getProperty("Objective", "Label") == "100x"
        assert core.getCurrentConfig("Channel") == "TIRF"
    finally:
        bridge.GLOBAL_BRIDGE._engine.stop()
