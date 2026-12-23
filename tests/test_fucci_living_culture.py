"""The FUCCI culture as a student meets it: smooth, crowded, eventful, and true to its ground truth."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.fucci import create_sim, setup_fucci


def _snap(sim, mode):
    sim.mode = mode
    img = np.asarray(sim.snap_frame(None, 50.0, 1.0))
    return (img[..., 0] if img.ndim == 3 else img).astype(np.float32)


def _gap(a, b, size=512.0):
    d = np.asarray(a) - np.asarray(b)
    return np.hypot(*((d + size / 2) % size - size / 2).T)


@pytest.fixture(scope="module")
def movie():
    """Fifteen seconds of a dish in steps of 0.1 s: per step the nuclei and levels of all cells by identity."""
    sim = create_sim(seed=5)
    for _ in range(20):
        sim.step(1.0)
    frames = []
    for _ in range(150):
        dying = np.asarray(sim.apoptotic)
        frames.append({int(i): (sim.nucleus_positions[k].copy(), float(sim.nucleus_intensity[k]), float(sim._geminin_intensity[k]),
                                float(sim.nucleus_radii[k]), int(sim._fucci_phase[k]), bool(dying[k]))
                       for k, i in enumerate(sim.cell_ids) if sim.alive[k]})
        sim.step(0.1)
    return frames


def test_nothing_jumps(movie):
    """Within 0.1 s no nucleus moves, swells or changes colour by a visible amount, not even in mitosis."""
    far, colour, size = [], [], []
    for a, b in zip(movie, movie[1:]):
        for i in a.keys() & b.keys():
            if a[i][5] or b[i][5]:
                continue                                  # floating remains may drift faster
            if (a[i][4] == 3) == (b[i][4] == 3):          # nucleus centre and plate centre differ
                far.append(_gap(a[i][0][None], b[i][0][None])[0])
            if a[i][4] != 3 and b[i][4] != 3:             # there is no nucleus during mitosis
                size.append(abs(a[i][3] - b[i][3]))
            colour.append(max(abs(a[i][1] - b[i][1]), abs(a[i][2] - b[i][2])))
    assert max(far) < 0.6, f"a nucleus jumped {max(far):.2f} um in 0.1 s"
    assert np.median(far) > 0.005, "the culture stands still"
    assert max(colour) < 0.12
    assert max(size) < 0.2


def test_sisters_look_the_same_before_and_after_the_cut():
    """At the moment of division nothing changes in the picture, neither chromatin nor cell bodies."""
    sim = create_sim(seed=5)
    for _ in range(10):
        sim.step(1.0)
    seen = 0
    for _ in range(120):
        c = sim._cult
        ripe = np.flatnonzero((c.twin >= 0) & (c.timer > 0.985 * c.durations[3]))
        if not len(ripe):
            sim.step(0.05)
            continue
        k, j = int(ripe[0]), int(c.twin[ripe[0]])
        sim.camera_offset[:] = c.x[k] - 256.0, c.y[k] - 256.0
        sim.current_objectiv = 40
        before = {m: cv2.GaussianBlur(_snap(sim, m), (0, 0), 1.5) for m in (0, 5)}
        while c.twin[k] == j:
            sim.step(0.05)
        for m, old in before.items():
            change = np.abs(cv2.GaussianBlur(_snap(sim, m), (0, 0), 1.5) - old)
            for q in (k, j):                              # look at the sisters, not at restless neighbours
                u, v = (int(256 + 4 * (d - 256.0)) for d in (c.wx[q] - sim.camera_offset[0], c.wy[q] - sim.camera_offset[1]))
                assert change[v - 20:v + 20, u - 20:u + 20].max() < 14, f"mode {m} pops at division"
        seen += 1
        if seen >= 4:
            break
    assert seen >= 2


def test_same_story_at_any_time_step():
    """dt only sets how often one looks, not what happens."""
    fine, coarse = create_sim(seed=9), create_sim(seed=9)
    for _ in range(20):
        coarse.step(1.0)
    for _ in range(200):
        fine.step(0.1)
    a, b = fine._cult, coarse._cult
    where = {int(q): k for k, q in enumerate(b.line) if b.alive[k]}
    pairs = np.array([(k, where[int(q)]) for k, q in enumerate(a.line) if a.alive[k] and int(q) in where])
    assert len(pairs) > 0.97 * a.alive.sum()
    d = _gap(np.stack([a.x, a.y], 1)[pairs[:, 0]], np.stack([b.x, b.y], 1)[pairs[:, 1]])
    assert np.median(d) < 1.5 and np.percentile(d, 95) < 6.0
    assert abs(a.n_divisions - b.n_divisions) <= 2


def test_cells_make_room_for_each_other():
    """Bodies are pressed flat, not through each other; crowded nuclei may only overlap in part."""
    sim = create_sim(seed=3)
    for _ in range(40):
        sim.step(1.0)
    c = sim._cult
    ok = np.flatnonzero(c.alive & (c.corpse < 0) & (c.phase != 3) & (c.rnd < 0.1))
    x, y, r = c.x[ok], c.y[ok], np.sqrt(c.narea[ok] / np.pi)
    dx, dy = (x[:, None] - x + 256) % 512 - 256, (y[:, None] - y + 256) % 512 - 256
    d = np.hypot(dx, dy) + 1e9 * np.eye(len(ok))
    assert (d / (c.Rb[ok][:, None] + c.Rb[ok])).min() > 0.35
    assert np.median((d / (c.Rb[ok][:, None] + c.Rb[ok])).min(axis=1)) > 0.6
    w = np.stack([c.wx[ok], c.wy[ok]], 1)
    n = np.hypot((w[:, None, 0] - w[:, 0] + 256) % 512 - 256, (w[:, None, 1] - w[:, 1] + 256) % 512 - 256) + 1e9 * np.eye(len(ok))
    assert (n < 0.45 * (r[:, None] + r)).sum() / 2 <= 0.02 * len(ok), "nuclei slide through each other"
    # Every spread cell really has its own ground, and touching neighbours
    area = {q["idx"]: q["area"] for q in sim.get_ground_truth()["cells"]}
    assert min(area[int(k)] for k in ok) > 60.0
    assert np.median([len(v) for k, v in sim.get_neighbor_graph().items() if k in set(ok.tolist())]) >= 4


def test_looking_does_not_change_the_culture():
    a, b = create_sim(seed=4), create_sim(seed=4)
    for _ in range(6):
        for mode in (0, 3, 4, 5, 6):
            _snap(a, mode)
        a.get_ground_truth()
        a.get_label_image()
        a.step(0.5)
        b.step(0.5)
    assert np.array_equal(a._cult.x, b._cult.x) and np.array_equal(a._fucci_timer, b._fucci_timer)


def test_only_camera_noise_differs_between_two_looks():
    sim = create_sim(seed=4)
    for mode in (0, 3, 4, 5, 6):
        a, b = _snap(sim, mode), _snap(sim, mode)
        assert not np.array_equal(a, b)
        smooth = cv2.GaussianBlur(a - b, (0, 0), 4)
        assert np.abs(smooth).max() < 3.0


@pytest.mark.parametrize("objective", [10, 20])
def test_label_image_is_what_a_perfect_segmentation_would_give(objective):
    """Otsu on the H2B channel finds the nuclei that the ground truth lists, pixel by pixel."""
    sim = create_sim(seed=8)
    sim.step(5.0)
    sim.current_objectiv = objective
    img, truth = _snap(sim, sim._h2b_mode_id), sim.get_label_image("nuclei")
    smooth = cv2.GaussianBlur(np.minimum(img, 70), (0, 0), 1.0).astype(np.uint8)
    _, mask = cv2.threshold(smooth, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = mask.astype(bool)
    dice = 2.0 * (mask & (truth > 0)).sum() / (mask.sum() + (truth > 0).sum())
    assert dice > 0.80, f"Dice {dice:.2f}"
    found = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:, cv2.CC_STAT_AREA]
    many, there = (found > 12 * (objective / 10) ** 2).sum(), len(np.unique(truth)) - 1
    assert 0.55 * there < many < 1.25 * there, "touching nuclei are the exercise, not a mess"
    known = {int(i) for i in sim.cell_ids}
    assert set(np.unique(truth).tolist()) - {0} <= known | {int(i) for i in sim._cult.id}


def test_reporters_follow_the_ground_truth():
    """What the table calls G1 is red, S/G2 green, in the very same pixels."""
    sim = create_sim(seed=8)
    red, green, truth = _snap(sim, 4), _snap(sim, 3), sim.get_label_image("nuclei")
    level = {q["id"]: q for q in sim.get_ground_truth()["cells"]}
    got = [(level[i]["cdt1"] * level[i]["cdt1_expression"], level[i]["geminin"] * level[i]["geminin_expression"],
            red[truth == i].mean(), green[truth == i].mean())
           for i in np.unique(truth) if i in level and level[i]["phase"] in ("G1", "S", "G2") and (truth == i).sum() > 60]
    got = np.array(got)
    assert len(got) > 150
    assert np.corrcoef(got[:, 0], got[:, 2])[0, 1] > 0.9
    assert np.corrcoef(got[:, 1], got[:, 3])[0, 1] > 0.9


def test_something_happens_within_the_first_seconds():
    sim = create_sim()
    assert 5 <= sim.get_fucci_state()["n_mitotic"] <= 40, "mitoses are there when the simulator opens"
    for _ in range(20):
        sim.step(1.0)
    st = sim.get_fucci_state()
    assert st["total_divisions"] >= 8
    assert st["n_mitotic"] >= 4


def test_stage_moves_the_sample_but_not_the_dust():
    sim = create_sim(seed=6)
    a = _snap(sim, 5)
    sim.camera_offset[0] += 100
    b = _snap(sim, 5)
    assert np.abs(a[:, 100:] - b[:, :-100]).mean() < 4.0
    assert np.abs(a - b).mean() > 10.0
    sim.camera_offset[0] += 412                           # once around the periodic dish
    assert np.abs(_snap(sim, 5) - a).mean() < 3.0


def test_same_seed_same_pictures():
    a, b = create_sim(seed=13), create_sim(seed=13)
    for sim in (a, b):
        sim.step(3.0)
    for mode in (0, 3, 4, 5, 6):
        assert np.array_equal(_snap(a, mode), _snap(b, mode))


def test_long_catch_up_keeps_a_living_dish():
    sim = create_sim(seed=2)
    sim.fast_forward(3600.0)
    st = sim.get_fucci_state()
    assert st["viability_fraction"] > 0.8 and st["n_mitotic"] > 0 and 0.6 < sim.get_confluency() <= 1.0


def test_fixation_stops_everything():
    core, sim = setup_fucci(n_cells=120, seed=3, realtime=False)
    sim.step(2.0)
    sim.state_devices["Perfusion"] = {"state": "9", "label": "Fix"}
    for _ in range(12):
        sim.step(1.0)
    x = sim._cult.x.copy()
    sim.step(5.0)
    assert np.abs(sim._cult.x - x).max() < 0.05
