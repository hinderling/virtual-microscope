"""The histology slide: one continuous piece of tissue whose picture, channels and ground truth agree."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.histology import create_sim
from virtual_microscope.backends.histology import cells as C
from virtual_microscope.backends.histology.slide import TILE, Slide


def _clean(sim, mode=0, xy=None, obj=None, z=None) -> np.ndarray:
    """Noise-free picture as float."""
    if obj is not None:
        sim.current_objectiv = obj
    if xy is not None:
        sim.camera_offset = np.array(xy, float)
    if z is not None:
        sim.focal_plane = z
    return sim._render_for_mode(mode).astype(np.float32)


@pytest.fixture(scope="module")
def normal():
    return create_sim(seed=7)


def test_same_seed_same_slide_whatever_the_order_of_the_visit():
    a, b = Slide(5), Slide(5)
    there = a.density(300.0, 40.0, 300, 300, 2, 1)
    b.density(-400.0, -100.0, 300, 300, 2, 1)
    b.density(420.0, 90.0, 300, 300, 2, 1)
    assert np.array_equal(there, b.density(300.0, 40.0, 300, 300, 2, 1))
    assert not np.array_equal(there, Slide(6).density(300.0, 40.0, 300, 300, 2, 1))


@pytest.mark.parametrize("level,nl", [(2, 1), (4, 1), (8, 3)])
def test_no_seams_between_tiles(level, nl):
    s = Slide(11)
    a = s.density(-2 * TILE / level, -2 * TILE / level, 4 * TILE, 4 * TILE, level, nl).astype(np.float32).sum((0, 3))
    for img in (a, a.T):
        step = np.abs(np.diff(img, axis=1)).mean(0)
        seam = step[[TILE - 1, 2 * TILE - 1, 3 * TILE - 1]]
        assert seam.max() < 1.6 * np.median(step)


def test_stage_moves_the_tissue_and_nothing_else(normal):
    a = _clean(normal, xy=(0, 0), obj=10, z=0.0)
    b = _clean(normal, xy=(37, 21), obj=10)
    d = np.abs(a[21:, 37:] - b[:-21, :-37])
    assert d.mean() < 2.5                                  # what is left is the uneven light, fixed to the camera
    assert np.abs(a - b).mean() > 15.0


def test_slow_stage_and_slow_focus_move_the_picture_smoothly(normal):
    f = [_clean(normal, xy=(0.02 * i, 0), obj=100, z=0.0) for i in range(12)]
    steps = [np.abs(q - p).mean() for p, q in zip(f, f[1:])]
    assert min(steps) > 0.0 and max(steps) < 2.0 * np.median(steps)
    f = [_clean(normal, xy=(0, 0), obj=40, z=0.1 * i) for i in range(25)]
    steps = [np.abs(q - p).mean() for p, q in zip(f, f[1:])]
    assert max(steps) < 1.5


def test_focus_brings_other_nuclei_up(normal):
    """A 4 um section is thicker than the depth of field at 100x: no focus position is sharp everywhere."""
    lap = [np.abs(cv2.Laplacian(cv2.GaussianBlur(_clean(normal, xy=(-20, 30), obj=100, z=z)[..., 0], (0, 0), 1.5),
                                cv2.CV_32F)) for z in (-1.3, 1.3)]
    lap = [cv2.boxFilter(v, -1, (65, 65)) for v in lap]
    r = np.log(lap[0] / lap[1])
    assert np.percentile(r, 95) > 0.2 and np.percentile(r, 5) < -0.2


@pytest.mark.parametrize("obj,grade", [(20, 0), (40, 0), (20, 3)])
def test_student_threshold_finds_the_nuclei(obj, grade):
    """Smoothing and Otsu on the hematoxylin channel must come close to the ground-truth mask."""
    sim = create_sim(seed=3, grade=grade)
    img = _clean(sim, mode=1, obj=obj, z=0.0)[..., 0]
    g = cv2.GaussianBlur(255 - img, (0, 0), 1.0).astype(np.uint8)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
    mask, truth = g > t, sim.get_nuclei_labels() > 0
    assert 2.0 * (mask & truth).sum() / (mask.sum() + truth.sum()) > 0.75


def test_labels_match_the_counts(normal):
    _clean(normal, xy=(0, 0), obj=20, z=0.0)
    lab = normal.get_nuclei_labels()
    n = normal.get_ground_truth()["n_visible"]
    assert lab.shape == (512, 512) and 0.8 * n < len(np.unique(lab)) - 1 < 1.2 * n


def test_gland_mask_holds_the_epithelium(normal):
    _clean(normal, xy=(0, 0), obj=10, z=0.0)
    m = normal.get_gland_mask()
    x0, y0, fov = normal._view()
    nu = normal.slide.objects(x0, y0, x0 + fov, y0 + fov, 1, 0.0)
    ins = m[np.clip((nu[:, C.N_Y] - y0).astype(int), 0, 511), np.clip((nu[:, C.N_X] - x0).astype(int), 0, 511)]
    kind = nu[:, C.N_KIND].astype(int)
    assert ins[kind == C.K_EPI].mean() > 0.95
    assert ins[kind == C.K_PLASMA].mean() < 0.05


def test_cells_do_not_sit_on_top_of_each_other(normal):
    nu = normal.slide.objects(-200, -100, 200, 200, 1, 0.0)
    nu = nu[(nu[:, C.N_FLAG].astype(int) & C.FL_LOBE) == 0]
    p = nu[:, [C.N_X, C.N_Y]]
    d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) + 1e3 * np.eye(len(p))
    assert np.percentile(d.min(1), 1) > 2.0


def test_carcinoma_loses_its_order():
    """Glands of the normal mucosa are evenly sized; tumour nuclei are larger and vary more."""
    a, b = create_sim(seed=2, grade=0), create_sim(seed=2, grade=3)
    epi = []
    for s in (a, b):
        nu = s._describe_world()["nuclei"]
        nu = nu[nu[:, C.N_KIND] == C.K_EPI]
        epi.append(nu[:, C.N_A] * nu[:, C.N_B])
    assert epi[1].mean() > 1.3 * epi[0].mean()
    assert epi[1].std() / epi[1].mean() > epi[0].std() / epi[0].mean()
    assert b.get_ground_truth()["n_mitotic"] > a.get_ground_truth()["n_mitotic"]


@pytest.mark.parametrize("tissue_type,kind,least", [
    ("glandular", "n_glands", 12), ("connective", "n_vessels", 5), ("adipose", "n_adipocytes", 30),
    ("epithelium", "n_epithelia", 1)])
def test_parking_position_shows_what_was_asked_for(tissue_type, kind, least):
    assert create_sim(tissue_type=tissue_type, seed=4).get_ground_truth()[kind] >= least


def test_dirt_and_stains_share_the_picture(normal):
    """Hematoxylin and eosin channels are the composite taken apart: their densities add up to it."""
    he, h, e = (_clean(normal, mode=m, xy=(0, 0), obj=20, z=0.0) for m in (0, 1, 2))
    od = [-np.log(np.maximum(v, 1.0) / 246.0) for v in (he, h, e)]
    assert np.abs(od[0] - od[1] - od[2])[..., 1].mean() < 0.12


def test_camera_noise_is_the_only_thing_that_changes_at_rest(normal):
    normal.camera_offset = np.zeros(2)
    normal.current_objectiv, normal.mode, normal.focal_plane = 10, 0, 0.0
    a, b = normal.snap_frame().astype(float), normal.snap_frame().astype(float)
    assert 0.2 < np.abs(a - b).mean() < 6.0


def test_other_camera_sizes():
    from virtual_microscope.backends.histology.sim import HistologySim

    sim = HistologySim(seed=1, viewport_width=640, viewport_height=400, world_size=640)
    for obj in (10, 40, 100):
        sim.current_objectiv = obj
        assert sim.snap_frame().shape == (400, 640, 3)
        assert sim.get_nuclei_labels().shape == sim.get_gland_mask().shape == (400, 640)
