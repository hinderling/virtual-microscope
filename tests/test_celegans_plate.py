"""C. elegans plate: worms move like bodies, one state drives every channel."""

import numpy as np
import pytest

from virtual_microscope.backends.celegans import create_sim
from virtual_microscope.backends.celegans import body as B
from virtual_microscope.backends.celegans import colony as C


def _sim(seed=1, **kw):
    sim = create_sim(seed=seed, **kw)
    sim.auto_step = False
    return sim


def _look(sim, mode, objective, x, y):
    """Noise-free picture with the stage at (x, y)."""
    sim.mode, sim.current_objectiv = mode, objective
    sim._dof = sim._dof_table[objective]
    sim.camera_offset = np.array([x - 256.0, y - 256.0])
    return sim._render_viewport(mode)


@pytest.mark.parametrize("seed", [1, 42])
def test_no_body_ever_jumps(seed):
    """Every point of every worm moves smoothly - reversals, omega turns, hatching."""
    sim = _sim(seed)
    col = sim._colony
    before, hatched = {}, 0
    n0 = col.uid.max()
    for _ in range(400):
        sim.step(0.1)
        now = {int(col.uid[m]): (col.X[m].copy(), col.Y[m].copy(), col.W[m, B.LEN]) for m in col.active}
        for k, (x, y, length) in now.items():
            if k in before:
                step = np.hypot(x - before[k][0], y - before[k][1]).max()
                assert step < max(6.0, 0.18 * length), f"worm {k} jumped {step:.1f} px"
        before = now
    hatched = col.uid.max() - n0
    assert hatched >= 1, "an egg should hatch within the first 40 s"


def test_behaviour_does_not_depend_on_the_time_step():
    a, b = _sim(3), _sim(3)
    for _ in range(100):
        a.step(0.1)
    for _ in range(10):
        b.step(1.0)
    assert np.allclose(a._colony.X, b._colony.X)
    # a finer step takes other random turns, but crawls at the same pace
    c = _sim(3)
    path = 0.0
    last = np.array(c.get_body_center())
    for _ in range(200):
        c.step(0.05)
        p = np.array(c.get_body_center())
        path += np.hypot(*(p - last))
        last = p
    assert 0.55 * 40.0 < path / 10.0 < 40.0


def test_worm_follows_its_own_track():
    """The tail passes where the head went: hardly any sideways slip."""
    sim = _sim(3)
    col = sim._colony
    head = []
    for _ in range(140):
        sim.step(0.1)
        head.append((col.X[0, 3], col.Y[0, 3]))
    head = np.array(head)
    tail = np.array([col.X[0, 40], col.Y[0, 40]])
    assert np.hypot(*(head - tail).T).min() < 0.5 * sim.worm_width


def test_colliding_worms_push_or_climb_but_do_not_fuse():
    """A body that lies across another one always does so by climbing."""
    sim = _sim(42)
    col = sim._colony
    for _ in range(300):
        sim.step(0.1)
        act = [m for m in col.active if col.depth[m] < 0.05]
        for i, m in enumerate(act):
            for o in act[:i]:
                if max(col.W[m, B.CLIMB], col.W[o, B.CLIMB]) > 0.05:
                    continue
                d = np.hypot(col.X[m][:, None] - col.X[o], col.Y[m][:, None] - col.Y[o])
                deep = np.count_nonzero(d < 0.35 * (col.RN[m][:, None] + col.RN[o]))
                assert deep < 25, f"worms {m} and {o} run through each other"


def test_worms_stay_inside_the_wall_and_eggs_on_the_plate():
    sim = _sim(5, world_size=1024)
    for _ in range(60):
        sim.step(1.0)
    col = sim._colony
    for m in col.active:
        assert max(B.wall_sdf(x, y, col.wall)[0] for x, y in zip(col.X[m], col.Y[m])) < 2.0
    laid = col.eggs[(col.eggs[:, C.ELIVE] > 0) & (col.eggs[:, C.EFREE] > 0)]
    assert len(laid) and np.isfinite(laid).all()


def test_same_seed_same_plate_and_looking_changes_nothing():
    a, b = _sim(7), _sim(7)
    for k in range(20):
        a.step(0.1)
        b.step(0.1)
        if k % 5 == 0:
            b.snap_frame()
    assert np.array_equal(a._colony.X, b._colony.X)
    x, y = a.get_body_center()
    assert np.array_equal(_look(a, 0, 20, x, y), _look(b, 0, 20, x, y))


def test_pharynx_can_be_segmented_and_matches_the_ground_truth():
    """A plain threshold on GFP finds the head that DIC and the ground truth show."""
    sim = _sim(3)
    for _ in range(20):
        sim.step(0.1)
    hx, hy = sim.get_head_position()
    gfp = _look(sim, 1, 20, hx, hy)
    yy, xx = np.nonzero(gfp > 60.0)
    assert len(xx) > 200
    near = np.hypot(xx - 256, yy - 256) < 110
    assert near.sum() > 200
    labels = sim.get_label_image()
    inside = labels[yy[near], xx[near]] == sim.get_ground_truth()["worms"][0]["id"]
    assert inside.mean() > 0.9


def test_groove_stays_behind_the_worm():
    sim = _sim(3)
    x, y = sim._colony.X[0, 24], sim._colony.Y[0, 24]
    for _ in range(140):
        sim.step(0.1)
    assert np.hypot(sim._colony.X[0] - x, sim._colony.Y[0] - y).min() > sim.worm_width
    assert sim._substrate.trench[int(y), int(x)] > 0.3


@pytest.mark.parametrize("drug,shorter", [("levamisole", True), ("ivermectin", False)])
def test_paralysis_sets_in_smoothly(drug, shorter):
    sim = _sim(3)
    length = sim.get_body_length()
    sim.apply_drug(drug)
    lengths = []
    for _ in range(200):
        sim.step(0.1)
        lengths.append(sim.get_body_length())
    assert np.abs(np.diff(lengths)).max() < 0.02 * length
    assert (lengths[-1] < 0.9 * length) == shorter
    p = np.array(sim.get_head_position())
    for _ in range(30):
        sim.step(0.1)
    assert np.hypot(*(np.array(sim.get_head_position()) - p)) < 8.0
