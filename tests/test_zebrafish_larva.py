"""The living zebrafish larva: continuity, conservation and agreement of image and ground truth."""

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.zebrafish import create_sim


def _snap(sim, mode, objective=10, centre=None):
    sim.mode = mode
    sim.current_objectiv = objective
    if centre is not None:
        sim.camera_offset = np.array(centre, float) - 256.0
    return np.asarray(sim.snap_frame(exposure=50.0))


def _state(sim):
    return np.concatenate([[sim._time, sim._phase], sim._blood.pos.ravel(), sim._deformation()])


def test_taking_pictures_does_not_advance_the_animal():
    sim = create_sim(seed=1)
    before = _state(sim)
    for mode in (0, 1, 2):
        _snap(sim, mode)
    np.testing.assert_array_equal(before, _state(sim))


def test_same_seed_gives_the_same_animal_and_another_seed_another_one():
    pics = []
    for seed in (4, 4, 5):
        sim = create_sim(seed=seed)
        for _ in range(10):
            sim.step(0.1)
        pics.append(_snap(sim, 0).astype(int))
    np.testing.assert_array_equal(pics[0], pics[1])
    assert np.abs(pics[0] - pics[2]).mean() > 2.0


def test_heart_never_jumps_when_temperature_or_drug_change():
    sim = create_sim(seed=2)
    dt, radii, rates = 0.005, [], []
    for i in range(3600):
        if i == 800:
            sim._temp_target = 37.0
        if i == 2000:
            sim._drug_target = 0.05
        sim.step(dt)
        radii.append(sim._ventricle_state()[0])
        rates.append(sim._cardiac_freq)
    # Steps so fine that even the systole of a warm heart is gradual: a phase jump would show as > 1
    assert np.abs(np.diff(radii)).max() < 0.6
    assert np.abs(np.diff(rates)).max() < 0.02
    assert max(rates) > 4.0 and rates[-1] < 0.8 * max(rates)


def test_blood_cells_flow_without_teleporting_and_stay_in_the_body():
    sim = create_sim(seed=3)
    dt, prev = 1.0 / 30.0, sim._blood.pos.copy()
    worst = 0.0
    for _ in range(600):
        sim.step(dt)
        worst = max(worst, float(np.hypot(*(sim._blood.pos - prev)[:, :2].T).max()))
        prev = sim._blood.pos.copy()
    # 8 units = 40 um in 33 ms: the jet through the valve, about 1.2 mm/s
    assert worst < 8.0
    assert prev[:, 0].min() > 95.0 and prev[:, 0].max() < 860.0
    # every part of the network keeps its blood
    share = np.bincount(sim._blood.vessel, minlength=len(sim._blood.vessels)) / sim._n_rbc
    names = [v.name for v in sim._blood.vessels]
    assert 0.10 < share[names.index("aorta")] < 0.60
    assert 0.05 < share[names.index("vein")] < 0.60
    assert 0.01 < share[names.index("heart")] < 0.30


def test_vessels_join_end_to_end():
    """A cell that leaves one vessel enters the next one where it is, not somewhere else."""
    b = create_sim(seed=6)._blood
    for i, v in enumerate(b.vessels):
        for target, s, _ in b.exits[b.exit0[i]:b.exit0[i + 1]]:
            t = int(target)
            p = b.pts[b.start[t]:b.start[t + 1]]
            entry = p[int(round(s / b.length[t] * (len(p) - 1))), :2]
            assert np.hypot(*(entry - v.pts[-1, :2])) < 9.0, f"{v.name} -> {b.vessels[t].name}"


@pytest.mark.parametrize("seed", [1, 42])
def test_painted_vessels_form_a_network_without_loose_ends(seed):
    vessels = create_sim(seed=seed)._atlas.vessels
    loose = []
    for v in vessels:
        others = np.vstack([w.pts[:, :2] for w in vessels if w is not v])
        if v.amp > 0:
            loose += [v.name for end in (v.pts[0], v.pts[-1]) if np.hypot(*(others - end[:2]).T).min() > 4.0]
    assert set(loose) <= {"sprout", "sivf"}      # one growing tip, and the shadow of the far yolk vessels


def test_missing_segmental_vessels_leave_the_dorsal_vessel_whole():
    sim = create_sim(seed=5)
    line = next(v for v in sim._atlas.vessels if v.name == "dlav").pts
    before = _snap(sim, 1, 20, (450, 240)).astype(float)
    sim._isv_growth[:] = sim._isv_now[:] = 0.0
    after = _snap(sim, 1, 20, (450, 240)).astype(float)
    x, y = ((line[:, 0] - (450 - 128)) * 2).astype(int), ((line[:, 1] - (240 - 128)) * 2).astype(int)
    seen = (x > 10) & (x < 500)
    ridge = [np.array([im[b - 5:b + 6, a].max() for a, b in zip(x[seen], y[seen])]) for im in (before, after)]
    assert ridge[1].min() > 0.4 * np.median(ridge[0])
    assert after.sum() < before.sum()


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_behaviour_per_second_does_not_depend_on_the_step(dt):
    fine, coarse = create_sim(seed=7), create_sim(seed=7)
    for _ in range(400):
        fine.step(0.05)
    for _ in range(int(round(20.0 / dt))):
        coarse.step(dt)
    assert coarse._phase == pytest.approx(fine._phase, abs=0.05)
    assert coarse._next_twitch == fine._next_twitch and coarse._gaze == fine._gaze
    np.testing.assert_allclose(coarse._deformation(), fine._deformation(), atol=0.35)
    where = [np.bincount(s._blood.vessel == names.index("aorta")) for s in (fine, coarse) for names in [[v.name for v in s._blood.vessels]]]
    assert where[0][1] == pytest.approx(where[1][1], rel=0.25)


@pytest.mark.parametrize("phase_steps", [0, 3, 6])
def test_heart_outlines_match_the_fluorescence_picture(phase_steps):
    """A student who thresholds the mCherry channel must be able to reproduce the ground truth."""
    sim = create_sim(seed=8)
    for _ in range(phase_steps):
        sim.step(0.05)
    centre = (223.0, 304.0)
    img = _snap(sim, 2, 40, centre)[..., 0].astype(np.float32)
    truth = np.zeros((512, 512), np.uint8)
    for pts in sim.get_heart_outlines().values():
        px = (pts - centre) * 4.0 + 256.0
        cv2.fillPoly(truth, [np.round(px).astype(np.int32)], 1)
    found = cv2.GaussianBlur(img, (0, 0), 2.0) > 28.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(found.astype(np.uint8))
    found = lab == 1 + int(np.argmax(stats[1:, 4]))
    overlap = np.sum(found & (truth > 0)) / np.sum(found | (truth > 0))
    assert overlap > 0.80


def test_phenotypes_develop_smoothly():
    sim = create_sim(seed=9)
    sim.set_pericardial_edema(1.5)
    sim.set_isv_defects(n_absent=5, n_truncated=4)
    edema, isv = [0.0], [sim._isv_now.copy()]
    for _ in range(150):
        sim.step(0.1)
        edema.append(sim._edema_now)
        isv.append(sim._isv_now.copy())
    assert np.abs(np.diff(edema)).max() < 0.1 and edema[-1] == pytest.approx(1.5, abs=0.02)
    assert np.abs(np.diff(isv, axis=0)).max() < 0.05
    assert sim.get_isv_state()["n_absent"] == 5 and np.sum(isv[-1] < 0.01) == 5


def test_something_to_see_in_the_first_minute():
    sim = create_sim(seed=10)
    twitches, strokes, looks = set(), set(), set()
    for _ in range(600):
        sim.step(0.1)
        twitches.add(sim._twitch[0])
        strokes.add(sim._fin_beat[0])
        looks.add(sim._gaze[0])
    assert min(len(twitches), len(strokes), len(looks)) >= 3
