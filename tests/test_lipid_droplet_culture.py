"""Behaviour of the hepatocyte culture behind the ``lipid_droplet`` backend.

Guards what makes the sample believable: droplets are solid bodies, everything moves
smoothly and at a pace that does not depend on the time step, drugs do what a biologist
expects, and a student can still segment the images.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.lipid_droplet import create_sim

OLEIC = {"Perfusion": {"state": "4", "label": "Drug"}}
FORSKOLIN = {"Perfusion": {"state": "5", "label": "Drug_B"}}


def _run(sim, seconds: float, dt: float = 1.0, devices: dict | None = None):
    if devices is not None:
        sim.state_devices = {**devices, "Temperature": {"label": "30"}}
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)
    return sim


def _fat(sim) -> float:
    return float(sim.culture.lipid_volume()[: sim.n_cells].mean())


def _contacts(c) -> np.ndarray:
    """Relative 3-D overlap of all pairs of resolvable droplets less than 1 px apart (< 0: a gap)."""
    k = np.flatnonzero(c.r > 1.2)
    x, y, z, r, cell = c.x[k], c.y[k], c.z[k], c.r[k], c.cell[k]
    dx, dy = c._dx(x[:, None] - x), c._dy(y[:, None] - y)
    d = np.sqrt(dx ** 2 + dy ** 2 + (z[:, None] - z) ** 2)
    s = r[:, None] + r
    pair = np.triu(np.ones_like(d, bool), 1) & (cell[:, None] == cell) & (d < s + 1.0)
    return 1.0 - d[pair] / s[pair]


# ── Solid bodies ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("devices", [{}, OLEIC], ids=["rest", "crowded"])
def test_droplets_collide_and_stay_inside_their_cell(devices):
    sim = _run(create_sim(seed=3), 60, devices=devices)
    c = sim.culture
    overlap = _contacts(c)
    assert len(overlap) > 100, "droplets should cluster and touch"
    assert np.median(overlap) < 0.05
    assert np.percentile(overlap, 95) < 0.20
    big = c.r > 1.2
    border = c.planes(c.x, c.y, c.cell)[:, 0]
    assert np.mean((c.r - border)[big] > 1.0) < 0.01, "droplets poke through the cell border"
    assert np.mean(c.nuclear_clearance(c.x, c.y, c.cell)[big] < -2.0) < 0.05, "droplets sit inside nuclei"


def test_large_droplets_dent_the_nucleus():
    sim = _run(create_sim(seed=3), 60, devices=OLEIC)
    c = sim.culture
    dent = 1.0 - (c.nrad / (c.nr[:, None] * c.nform)).min(axis=1)
    assert dent.max() > 0.10
    assert c.nrad.min() > 0.3 * c.nr.min()


def test_lipid_is_conserved_when_droplets_drain_into_each_other():
    c = create_sim(seed=3).culture
    before, n = np.sum(c.r ** 3), len(c.x)
    c._move_droplets(20.0, np.zeros(n), transfer=20.0)
    assert c.transfers > 5
    assert len(c.x) < n
    assert np.sum(c.r ** 3) == pytest.approx(before, rel=1e-3)


@pytest.mark.parametrize("seed, n_cells", [(0, 25), (3, 25), (11, 25), (2, 4), (2, 80)])
def test_cells_are_whole_and_the_layer_has_no_seams(seed, n_cells):
    sim = create_sim(seed=seed, n_cells=n_cells)
    H, W = sim.height, sim.width
    cells = sim.label_images()["cells"]
    for i, (cx, cy) in enumerate(sim.centers):
        mask = np.roll(cells == i + 1, (H // 2 - int(cy), W // 2 - int(cx)), (0, 1)).astype(np.uint8)
        areas = np.sort(cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:, cv2.CC_STAT_AREA])
        assert areas[:-1].sum() < 30, f"cell {i} is torn into pieces"
    # Distances cannot change faster than the position; a step would be a visible straight edge
    g = sim.scene.geometry((0.0, 0.0, 1.0, H, W), 8.0, 10)
    edge = np.where(g["free"] > 0.5, g["edge"], np.nan)
    assert np.nanmax(np.abs(np.diff(edge, axis=0))) < 3.0
    assert np.nanmax(np.abs(np.diff(edge, axis=1))) < 3.0


def test_stage_travels_around_the_dish_without_a_seam():
    sim = create_sim(seed=5)
    home = sim._render_for_mode(0)
    sim.camera_offset = sim.camera_offset + np.array([sim.width, -sim.height])
    np.testing.assert_allclose(sim._render_for_mode(0), home, atol=0.6)


# ── Smooth, step-independent motion ──────────────────────────────────────────

@pytest.mark.parametrize("mode", [0, 2, 3])
def test_images_change_smoothly(mode):
    """Without camera noise the change per frame shrinks in proportion to the time step.

    Jitter would shrink like its square root only (ratio 2 instead of 4); pops not at all.
    """
    change = {}
    for dt in (0.05, 0.2):
        sim = create_sim(seed=4)
        sim.current_objectiv = 20
        sim.step(1.0)
        last, diffs = sim._render_for_mode(mode), []
        for _ in range(15):
            sim.step(dt)
            now = sim._render_for_mode(mode)
            diffs.append(np.abs(now - last).mean())
            last = now
        change[dt] = np.mean(diffs)
        assert max(diffs) < 2.0 * np.median(diffs), "a single frame changes much more than the others"
    assert change[0.2] / change[0.05] > 3.0


@pytest.mark.parametrize("devices", [OLEIC, FORSKOLIN], ids=["oleic", "forskolin"])
def test_drug_response_does_not_depend_on_the_time_step(devices):
    gain = [_fat(_run(create_sim(seed=2), 30, dt, devices)) for dt in (0.1, 1.0)]
    assert gain[0] == pytest.approx(gain[1], rel=0.10)


def test_births_and_deaths_happen_below_the_resolution_limit():
    sim = create_sim(seed=2)
    c = sim.culture
    _run(sim, 5, devices=OLEIC)
    for _ in range(100):
        before = dict(zip(c.uid.tolist(), c.r.tolist()))
        sim.step(0.1)
        after = dict(zip(c.uid.tolist(), c.r.tolist()))
        assert all(r < 0.4 for u, r in after.items() if u not in before)
        assert all(r < 0.4 for u, r in before.items() if u not in after)


# ── Biology a student can discover ───────────────────────────────────────────

def test_oleic_acid_fills_and_forskolin_empties_the_cells():
    start = _fat(create_sim(seed=1))
    fed = _run(create_sim(seed=1), 45, devices=OLEIC)
    assert _fat(fed) > 1.8 * start
    assert fed.get_lipid_droplet_stats()["total_droplets"] > 1.5 * create_sim(seed=1).get_lipid_droplet_stats()["total_droplets"]
    assert _fat(_run(create_sim(seed=1), 45, devices=FORSKOLIN)) < 0.6 * start
    assert _fat(_run(create_sim(seed=1), 45, devices={})) == pytest.approx(start, rel=0.15)


def test_cold_slows_the_sample_and_fixative_stops_it():
    def travelled(label, perfusion="Off"):
        sim = create_sim(seed=1)
        sim.state_devices = {"Temperature": {"label": label}, "Perfusion": {"state": "0", "label": perfusion}}
        x0 = sim.culture.mx.copy()
        for _ in range(10):
            sim.step(1.0)
        return np.std(sim.culture.mx - x0), sim

    warm, cold = travelled("37")[0], travelled("4")[0]
    assert cold < 0.5 * warm
    fixed = travelled("37", "Fix")[1]
    x = fixed.culture.x.copy()
    for _ in range(20):
        fixed.step(1.0)
    np.testing.assert_allclose(fixed.culture.x, x, atol=0.05)
    assert fixed.get_fluidics_state()["is_fixed"]


def test_imaging_does_not_advance_the_biology_and_seeds_reproduce():
    a, b = create_sim(seed=8), create_sim(seed=8)
    for i in range(6):
        a.step(0.5)
        b.step(0.5)
        for a.mode in (0, 1, 2, 3):
            a.snap_frame()
    np.testing.assert_array_equal(a.culture.x, b.culture.x)
    np.testing.assert_array_equal(a.culture.ex, b.culture.ex)
    np.testing.assert_array_equal(a._render_for_mode(3), b._render_for_mode(3))


# ── Segmentation exercises ───────────────────────────────────────────────────

@pytest.mark.parametrize("seed", [1, 42])
def test_simple_thresholds_recover_the_ground_truth(seed):
    sim = _run(create_sim(seed=seed), 5)
    sim.current_objectiv = 20
    truth = sim.label_images()

    def dice(a, b):
        return 2.0 * np.sum(a & b) / (a.sum() + b.sum())

    sim.mode = 1
    _, mask = cv2.threshold(cv2.GaussianBlur(sim.snap_frame(), (0, 0), 1.5), 0, 255, cv2.THRESH_OTSU)
    assert dice(mask > 0, truth["nuclei"] > 0) > 0.90

    sim.mode = 3
    img = cv2.GaussianBlur(sim.snap_frame(), (0, 0), 1.0)
    assert dice(img > 70, truth["droplets"] > 0) > 0.80

    # Cell borders are the brightest thing in the membrane channel
    sim.mode = 2
    img = cv2.GaussianBlur(sim.snap_frame(), (0, 0), 1.0).astype(float)
    cells = truth["cells"]
    border = cv2.dilate(cells.astype(np.float32), np.ones((3, 3))) != cv2.erode(cells.astype(np.float32), np.ones((3, 3)))
    inside = cv2.distanceTransform((~border).astype(np.uint8), cv2.DIST_L2, 3) > 12
    assert np.median(img[border]) > 2.5 * np.median(img[inside & (cells > 0)])
