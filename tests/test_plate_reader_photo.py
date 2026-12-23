"""plate_reader: the running assay and the photograph of the plate."""

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.plate_reader import create_sim, setup_plate_reader
from virtual_microscope.backends.plate_reader import optics, photo
from virtual_microscope.backends.plate_reader.assay import PROTOCOLS, Stirring, TimeCourse

PHOTO = 2


def _photo_sim(assay="viability", seed=3, **kw):
    sim = create_sim(assay, seed=seed, **kw)
    sim.mode = PHOTO
    return sim


def _well_colours(sim, image):
    """Median colour of the middle of every well floor, (8, 12, 3)."""
    out = np.empty((96, 3))
    for w in range(96):
        x, y = sim._camera.view.to_pixels(photo.WELL_X[w], photo.WELL_Y[w], optics.Z_FLOOR)
        x, y = int(round(float(x))), int(round(float(y)))
        out[w] = np.median(image[y - 6 : y + 7, x - 6 : x + 7].reshape(-1, 3), axis=0)
    return out.reshape(8, 12, 3)


@pytest.fixture(scope="module")
def finished():
    sim = _photo_sim()
    return sim, sim.snap_frame()


# ── The assay ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("assay", ["viability", "elisa", "bradford", "kinase"])
def test_running_assay_reaches_the_endpoint(assay):
    end = np.array(create_sim(assay, seed=5).get_ground_truth()["plate_values"])
    sim = create_sim(assay, seed=5, kinetic=True)
    assert sim.get_ground_truth()["assay_running"]
    start = np.array(sim.get_ground_truth()["plate_values"])
    assert start.max() < 0.35 * end.max()
    for _ in range(100):
        sim.step(1.0)
    truth = sim.get_ground_truth()
    np.testing.assert_allclose(truth["plate_values"], end, rtol=0.01, atol=0.01)
    np.testing.assert_allclose(truth["endpoint_values"], end, rtol=1e-6)
    assert not truth["assay_running"]


@pytest.mark.parametrize("assay", ["viability", "elisa", "bradford", "kinase", "fluorescence"])
def test_signal_rises_smoothly_and_within_the_first_minute(assay):
    course = TimeCourse(PROTOCOLS[assay], 1)
    signal = np.stack([course.signal(t) for t in np.arange(0.0, 60.0, 0.05)])
    change = np.diff(signal, axis=0)
    assert change.min() > -1e-9          # colour never goes back
    assert change.max() < 0.05           # and never jumps within 50 ms
    assert signal[0].max() == 0.0
    assert signal[-1].min() > 0.97
    assert course.level(60.0).min() == pytest.approx(len(PROTOCOLS[assay].volumes) - 1)


def test_columns_start_one_after_the_other():
    course = TimeCourse(PROTOCOLS["bradford"], 0)
    first = np.array([course.since(0.0)[:, c].max() for c in range(12)])
    assert np.all(np.diff(first) < 0)


@pytest.mark.parametrize("assay", ["elisa", "kinase"])
def test_readings_and_streaks_do_not_depend_on_the_time_step(assay):
    fine, coarse = (create_sim(assay, seed=2, kinetic=True) for _ in range(2))
    for _ in range(330):
        fine.step(0.1)
    for _ in range(11):
        coarse.step(3.0)
    np.testing.assert_allclose(fine._plate_linear_primary, coarse._plate_linear_primary, rtol=1e-9)

    course = TimeCourse(PROTOCOLS[assay], 2)
    a, b = Stirring(course, 2), Stirring(course, 2)
    for t in np.arange(1, 661) * 0.03:
        a.advance_to(t)
    for t in np.arange(1, 10) * 2.2:
        b.advance_to(t)
    np.testing.assert_array_equal(a.pattern, b.pattern)


def test_stirring_keeps_the_amount_of_dye_and_fades():
    course = TimeCourse(PROTOCOLS["elisa"], 0)
    mix = Stirring(course, 0)
    uneven = {}
    c = (np.arange(mix.pattern.shape[1]) + 0.5) / mix.pattern.shape[1] * 7.2 - 3.6
    inside = c[None] ** 2 + c[:, None] ** 2 < 3.0**2
    for t in (31.0, 70.0):
        mix.advance_to(t)
        wells = mix.pattern[:, inside]
        assert np.isfinite(wells).all() and wells.min() > 0
        np.testing.assert_allclose(wells.mean(axis=1), 1.0, atol=0.25)
        uneven[t] = wells.std(axis=1).reshape(8, 12)[:, :3].mean()
    assert uneven[31.0] > 3 * uneven[70.0]   # streaks right after the acid, even later


# ── The photograph ───────────────────────────────────────────────────────────


def test_channels_have_their_own_picture_format():
    sim = _photo_sim("kinase")
    assert (sim.viewport_height, sim.viewport_width, sim.rgb_mode) == (768, 1024, True)
    image = sim.snap_frame()
    assert image.shape == (768, 1024, 3) and image.dtype == np.uint8
    sim.mode = 0
    reading = sim.snap_frame()
    assert (sim.viewport_height, sim.viewport_width, sim.rgb_mode) == (8, 12, False)
    assert reading.shape == (8, 12) and reading.dtype == np.uint16


def test_colour_of_the_wells_follows_the_reading(finished):
    sim, image = finished
    truth = sim.get_ground_truth()
    od = np.array(truth["plate_values"])
    green = np.maximum(_well_colours(sim, image)[..., 1], 1) / 255.0
    ok = np.ones((8, 12), bool)
    for r, c in truth["outlier_wells"]:
        ok[r, c] = False
    dark = -np.log10(green ** 2.2)
    assert np.corrcoef(od[ok], dark[ok])[0, 1] > 0.97


def test_a_student_can_segment_the_stained_wells(finished):
    sim, image = finished
    truth = sim.get_ground_truth()
    od = np.array(truth["plate_values"])
    saturation = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[..., 1]
    _, mask = cv2.threshold(cv2.medianBlur(saturation, 5), 70, 255, cv2.THRESH_BINARY)
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    found = {
        (int(np.argmin(np.hypot(*(np.array(sim._camera.view.to_pixels(
            photo.WELL_X, photo.WELL_Y, optics.Z_FLOOR)) - np.array(centres[i])[:, None])))))
        for i in range(1, n) if 700 < stats[i, cv2.CC_STAT_AREA] < 2600
    }
    stained = set(np.flatnonzero(od.ravel() > 0.6))
    stained -= {r * 12 + c for r, c in truth["outlier_wells"]}
    assert len(stained) > 30
    assert len(stained - found) <= 1, "stained wells are separate blobs of well size"


def test_taking_pictures_does_not_advance_the_assay():
    sim = _photo_sim("kinase", kinetic=True)
    sim.step(8.0)
    sim.snap_frame()
    before = (sim.assay_time, sim._plate_linear_primary.copy(), sim._stirring.pattern.copy())
    for _ in range(4):
        sim.snap_frame()
        sim.render_plate_image()
    assert sim.assay_time == before[0]
    np.testing.assert_array_equal(sim._plate_linear_primary, before[1])
    np.testing.assert_array_equal(sim._stirring.pattern, before[2])


def test_same_seed_gives_the_same_picture_and_other_seeds_another_plate():
    a, b, c = (_photo_sim("kinase", seed=s, kinetic=True) for s in (4, 4, 5))
    for sim in (a, b, c):
        sim.step(6.0)
    image = a.snap_frame()
    np.testing.assert_array_equal(image, b.snap_frame())
    assert np.abs(image.astype(int) - c.snap_frame()).mean() > 1.0


def test_picture_changes_gradually(finished):
    camera = finished[0]._camera             # traced already
    sim = _photo_sim(kinetic=True)
    sim._camera, camera.course = camera, sim._course
    sim.step(14.0)                           # the dispenser has left
    last, largest = None, 0.0
    for _ in range(40):
        sim.step(0.1)
        image = cv2.GaussianBlur(sim.snap_frame().astype(np.float32), (0, 0), 2.0)
        if last is not None:
            largest = max(largest, float(np.abs(image - last).max()))
        last = image
    assert largest < 22.0
    camera.course = finished[0]._course


def test_picture_of_a_given_reading_leaves_the_running_plate_alone():
    sim = _photo_sim("kinase", kinetic=True)
    given = np.full((8, 12), 30000.0)
    a = sim.render_plate_image(given, noise_seed=1)
    assert a.shape == (512, 512, 3)
    sim.step(9.0)
    sim.snap_frame()
    assert sim._stirring.t == pytest.approx(9.0, abs=0.06)


def test_missed_wells_stay_unfilled():
    for seed in range(40):
        sim = create_sim("viability", seed=seed)
        missed = [w for w, why in sim._outlier_cause.items() if why == "missed"]
        if missed:
            break
    assert missed, "some plate has a well that the pipette missed"
    camera = sim._make_camera("viability")
    r, c = missed[0]
    assert camera._volumes(1)[r * 12 + c] == PROTOCOLS["viability"].volumes[0]
    names = {f"{'ABCDEFGH'[r]}{c + 1}" for r, c in sim._outlier_cause}
    assert set(sim.get_ground_truth()["outlier_causes"]) == names


# ── Devices ──────────────────────────────────────────────────────────────────


def test_device_route_and_assay_commands():
    import virtual_microscope.engine.simulation_bridge as bridge

    core, sim = setup_plate_reader("kinase", seed=1)
    engine = getattr(bridge.GLOBAL_BRIDGE, "_engine", None)
    if engine is not None:
        engine.stop()
    core.setConfig("Channel", "photo")
    core.snapImage()
    assert np.asarray(core.getImage()).shape[:2] == (768, 1024)

    core.setProperty("Assay", "Label", "Endpoint")
    sim.step(0.1)
    end = create_sim("kinase", seed=1).get_ground_truth()["plate_values"]
    np.testing.assert_allclose(sim.get_ground_truth()["plate_values"], end, rtol=2e-3)

    core.setProperty("Assay", "Label", "Restart")
    sim.step(0.1)
    assert sim.assay_time == pytest.approx(0.1)
    core.setProperty("Assay", "Label", "Fast-forward")
    sim.step(1.0)
    assert sim.assay_time == pytest.approx(8.1)
    core.setProperty("Assay", "Label", "Run")
    sim.step(1.0)
    assert sim.assay_time == pytest.approx(9.1)

    core.setConfig("Channel", [c for c in core.getAvailableConfigs("Channel") if c != "photo"][0])
    core.snapImage()
    assert np.asarray(core.getImage()).shape == (8, 12)
