"""Behaviour of the Volvox pond: smooth motion, soft contacts, life cycle, light and temperature."""

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.volvox import create_sim
from virtual_microscope.backends.volvox.pond import GEL, LAYER, frame_from_axis


def _clean(sim, mode=0, objective=10):
    """Image without camera noise."""
    sim.current_objectiv, sim.mode = objective, mode
    return np.asarray(sim._render_for_mode(mode), np.float32).copy()


def _gap(sim, a, b):
    d = a.pos - b.pos
    if sim.pond.period:
        d[:2] -= sim.pond.period * np.round(d[:2] / sim.pond.period)
    return float(np.linalg.norm(d)) - a.radius - b.radius - 2 * GEL


def test_rendering_does_not_advance_the_biology():
    a, b = create_sim(seed=5), create_sim(seed=5)
    for sim, snaps in ((a, 4), (b, 0)):
        sim.step(0.5)
        for k in range(snaps):
            sim.current_objectiv, sim.mode = (10, 20, 40, 10)[k], k % 3
            sim.snap_frame()
        sim.step(0.5)
    assert np.array_equal(a.colony_pos, b.colony_pos)
    assert np.array_equal(_clean(a), _clean(b))


def test_same_seed_same_pond_other_seed_other_pond():
    a, b, c = create_sim(seed=1), create_sim(seed=1), create_sim(seed=2)
    for sim in (a, b, c):
        sim.step(2.0)
    assert np.array_equal(a.snap_frame(), b.snap_frame())
    assert not np.array_equal(a.snap_frame(), c.snap_frame())


def test_result_does_not_depend_on_the_time_step():
    def summary(dt):
        path, births, age = [], [], []
        for seed in range(6):
            sim = create_sim(seed=seed)
            start = {s.uid: s.pos.copy() for s in sim.pond.spheroids}
            for _ in range(int(round(30.0 / dt))):
                sim.step(dt)
            path += [np.linalg.norm(s.pos - start[s.uid]) for s in sim.pond.spheroids if s.uid in start and s.vitality > 0.99]
            births.append(sim.pond.next_uid)
            age.append(sim.pond.spheroids[0].age)
        return np.mean(path), np.mean(births), np.mean(age)

    fine, coarse = summary(0.1), summary(1.0)
    assert coarse[0] == pytest.approx(fine[0], rel=0.12)
    assert coarse[1] == pytest.approx(fine[1], abs=1.5)
    assert coarse[2] == pytest.approx(fine[2], abs=1e-3)


def test_nothing_jumps_while_juveniles_hatch_and_embryos_turn_inside_out():
    sim = create_sim(seed=42)
    dt = 0.05
    sim.step(17.0)                       # the first release happens in the next seconds
    births = sim.pond.next_uid
    before = {s.uid: (s.pos.copy(), s.radius) for s in sim.pond.spheroids}
    frames = [_clean(sim, 0), _clean(sim, 2)]
    change = []
    for _ in range(160):
        sim.step(dt)
        now = {s.uid: (s.pos.copy(), s.radius) for s in sim.pond.spheroids}
        for uid in now.keys() & before.keys():
            assert np.linalg.norm(now[uid][0] - before[uid][0]) < 45.0 * dt
            assert abs(now[uid][1] - before[uid][1]) < 0.1
        before = now
        new = [_clean(sim, 0), _clean(sim, 2)]
        change.append([cv2.blur(np.abs(a - b), (15, 15)).max() for a, b in zip(new, frames)])
        frames = new
    assert sim.pond.next_uid > births
    change = np.array(change)
    assert np.all(change.max(axis=0) < 2.5 * np.median(change, axis=0) + 4.0)


def test_colliding_spheroids_flatten_and_do_not_overlap():
    sim = create_sim(seed=11)
    a, b = sorted(sim.pond.spheroids, key=lambda s: -s.radius)[:2]
    sim.pond.spheroids = [a, b]
    reach = 0.5 * (a.radius + b.radius) + 12.0
    for s, side in ((a, -1.0), (b, 1.0)):
        s.pos = np.array([256.0 + side * reach, 256.0, LAYER])
        s.frame, s.pitch = frame_from_axis(np.array([-side, 0.02, 0.0]), 0.0), 0.0
    touched, deepest = 0, 0.0
    for _ in range(300):
        sim.step(0.1)
        overlap = -_gap(sim, a, b)
        deepest = max(deepest, overlap)
        touched += overlap > 0.5 and len(a.contacts) > 0
    assert touched > 20                  # they press against each other for a while ...
    assert deepest < 9.0                 # ... which only dents the jelly
    # a dent shows as a flattened outline
    a.contacts = np.array([[1.0, 0.0, 0.0, 6.0]])
    b.pos[0] += 400.0
    sim.camera_offset = a.pos[:2] - 256.0
    mask = sim.get_label_image() == a.uid + 1
    xs = np.flatnonzero(mask.any(axis=0)) - 256
    assert xs.max() < -xs.min() - 2


def test_population_stays_separate_and_alive():
    sim = create_sim(seed=3)
    for _ in range(40):
        sim.step(5.0)
        grown = [s for s in sim.pond.spheroids if s.age > 0.05 and s.mother is None]
        for i, a in enumerate(grown):
            for b in grown[:i]:
                assert _gap(sim, a, b) > -0.35 * min(a.radius, b.radius) - 2.0
        assert len([s for s in sim.pond.spheroids if not s.diving and s.vitality > 0.98]) >= 7


def test_daughters_hatch_within_the_first_minute_and_the_mother_fades():
    sim = create_sim(seed=7)
    ids = {s.uid for s in sim.pond.spheroids}
    first = None
    while sim._time < 60.0:
        sim.step(0.5)
        if first is None and any(s.uid not in ids for s in sim.pond.spheroids):
            first = sim._time
    assert first is not None and first < 35.0
    stages = {c["stage"] for c in sim.get_colonies()}
    assert stages & {"hatching", "senescent"} and "growing" in stages


@pytest.mark.parametrize("seed", [1, 4])
def test_phototaxis_brings_spheroids_to_the_light(seed):
    spot = np.zeros((512, 512), np.uint8)
    spot[230:282, 230:282] = 255

    def distance(mask):
        sim = create_sim(seed=seed)
        ids = [s.uid for s in sim.pond.spheroids if np.hypot(*(s.pos[:2] - 256)) > 120 and s.age < 0.75]
        for _ in range(30):
            sim.snap_frame(mask=mask)
            sim.step(1.0)
        d = [s.pos[:2] - 256 for s in sim.pond.spheroids if s.uid in ids]
        d = [v - sim.pond.period * np.round(v / sim.pond.period) for v in d]
        return np.mean([np.hypot(*v) for v in d])

    assert distance(spot) < distance(np.zeros_like(spot)) - 60.0


def test_cold_water_stops_the_flagella_gradually():
    sim = create_sim(seed=6)
    sim.step(1.0)
    sim._get_temperature = lambda: 5.0
    speeds = []
    for _ in range(80):
        p = sim.colony_pos.copy()
        sim.step(0.1)
        speeds.append(np.linalg.norm(sim.colony_pos - p) / 0.1)
    assert speeds[0] > 3.0 and speeds[-1] < 0.25 * speeds[0]
    assert np.abs(np.diff(speeds)).max() < 0.25 * speeds[0]


def test_labels_and_ground_truth_match_the_image():
    sim = create_sim(seed=0)
    sim.step(1.0)
    img = _clean(sim)
    labels = sim.get_label_image()
    inside, outside = img[labels > 0], img[cv2.dilate((labels > 0).astype(np.uint8), np.ones((25, 25))) == 0]
    assert inside.mean() < outside.mean() - 25.0
    truth = {c["id"]: c for c in sim.get_colonies()}
    c = truth[sim.tracked.uid]
    ys, xs = np.nonzero(labels == c["id"] + 1)
    assert abs(xs.mean() - c["x"]) < 4 and abs(ys.mean() - c["y"]) < 4
    assert np.sqrt(len(xs) / np.pi) == pytest.approx(c["radius"], rel=0.12)


def test_focus_sections_through_the_spheroid():
    sim = create_sim(seed=0)
    s = sim.tracked
    sim.camera_offset = s.pos[:2] - 256.0

    def sharpness(height):
        sim.focal_plane = float(s.pos[2] + height * s.radius)
        img = _clean(sim, 0, 20)
        lap = cv2.Laplacian(img, cv2.CV_32F) ** 2
        y, x = np.mgrid[:512, :512] - 256
        r = np.hypot(x, y) / (2.0 * s.radius)
        return lap[r < 0.35].mean(), lap[(r > 0.93) & (r < 1.05)].mean()

    top, middle = sharpness(0.95), sharpness(0.0)
    assert top[0] > 2.0 * middle[0]      # upper cell layer in focus: detail in the centre
    assert middle[1] > 2.0 * top[1]      # equator in focus: a crisp rim


def test_small_swimmers_turn_smoothly():
    sim = create_sim(seed=42)
    swimmers = sim.pond.dirt_speed > 0
    start = sim.pond.dirt_axis[swimmers].copy()
    before, turns = start, []
    for _ in range(200):
        sim.step(0.05)
        axis = sim.pond.dirt_axis[swimmers].copy()
        turns.append(np.degrees(np.arccos(np.clip((axis * before).sum(1), -1.0, 1.0))))
        before = axis
    assert np.max(turns) < 20.0                                  # degrees per 50 ms
    assert np.max(np.abs(np.diff(turns, axis=0))) < 6.0          # no shivering
    assert np.median((before * start).sum(1)) < 0.98             # but they do wander
