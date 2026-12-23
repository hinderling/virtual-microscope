"""Blood smear: packing, zones, focus and ground truth of the endless slide."""

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.blood_smear.sim import BloodSmearSim
from virtual_microscope.backends.blood_smear.smear import K, RBC_R, _pair_hash, fast_atan2, outline_radius


@pytest.fixture(scope="module")
def sim():
    return BloodSmearSim(seed=3)


def look(sim, objective, x, y, dz=0.0, mode=0):
    """Noise-free picture centred on (x, y), dz micrometres away from best focus."""
    sim.current_objectiv, sim.mode = objective, mode
    sim.camera_offset = np.array([x - 256.0, y - 256.0])
    sim.focal_plane = sim.get_focus_height() + dz
    return sim._picture(mode).copy()


def test_requested_counts_are_exact():
    s = BloodSmearSim(seed=5, n_rbc=900, n_wbc=20, n_platelets=33, rouleaux_fraction=0.1,
                      abnormal_rbc={"sickle": 0.08, "target": 0.05})
    gt = s.get_ground_truth()
    assert len(gt["rbc_positions"]) == gt["n_rbc"] == 900
    assert len(gt["wbc_positions"]) == gt["n_wbc"] == 20 == sum(gt["wbc_differential"].values())
    assert gt["rbc_morphology"]["sickle"] == 72 and gt["rbc_morphology"]["target"] == 45
    assert gt["n_rbc_in_rouleaux"] == 90 == sum(r["n_cells"] for r in gt["rouleaux_stacks"])
    assert len(s._home.platelets) == 33


@pytest.mark.parametrize("kw", [dict(n_rbc=0), dict(n_wbc=0), dict(n_rbc=0, n_wbc=0, n_platelets=0),
                                dict(n_rbc=3), dict(world_size=1024, n_rbc=2000)])
def test_unusual_slides_render(kw):
    s = BloodSmearSim(seed=1, **kw)
    for objective in (10, 100):
        s.current_objectiv = objective
        frame = s.snap_frame()
        assert frame.shape == (512, 512, 3) and frame.dtype == np.uint8 and frame.mean() > 120


def test_cells_press_but_do_not_interpenetrate(sim):
    """Outlines of touching cells meet; only pairs that dried on top of each other overlap."""
    red, deep, checked = sim._home.red, 0, 0
    for i in range(len(red)):
        near = np.flatnonzero(np.hypot(red.x - red.x[i], red.y - red.y[i]) < 15)
        for j in near[near > i]:
            if _pair_hash(red.uid[i], red.uid[j]) < 0.5 * (red.overlap[i] + red.overlap[j]):
                continue
            a = fast_atan2(red.y[j] - red.y[i], red.x[j] - red.x[i])
            reach = outline_radius(red.R, i, a) + outline_radius(red.R, j, a + np.pi)
            checked += 1
            deep += reach - np.hypot(red.x[j] - red.x[i], red.y[j] - red.y[i]) > 0.12 * RBC_R
    assert checked > 1000 and deep / checked < 0.02

    ang = np.arange(K) * 2 * np.pi / K
    for w in sim._home.white:
        for i in np.flatnonzero(np.hypot(red.x - w.x, red.y - w.y) < 24):
            px, py = red.x[i] + red.R[i] * np.cos(ang) - w.x, red.y[i] + red.R[i] * np.sin(ang) - w.y
            limit = np.array([outline_radius(w.R[None], 0, fast_atan2(b, a)) for a, b in zip(px, py)])
            assert (limit - np.hypot(px, py)).max() < 1.2, "a red cell lies inside a white cell"


def test_crowded_cells_are_bent_and_keep_their_area(sim):
    red = sim._home.red
    normal = (red.kind == 0) & (red.stack < 0)
    area = np.pi * (red.R[normal].astype(float) ** 2).mean(1)
    assert 0.04 < area.std() / area.mean() < 0.16
    # strongest local flattening against the mean radius: far from a perfect disc
    rough = (red.R[normal].max(1) - red.R[normal].min(1)) / red.R[normal].mean(1)
    assert np.percentile(rough, 75) > 0.15


def test_slide_is_the_same_whichever_way_it_is_explored():
    a, b = BloodSmearSim(seed=9), BloodSmearSim(seed=9)
    a._smear.tile(1, 0), a._smear.tile(-1, 2)
    b._smear.tile(-1, 2), b._smear.tile(0, 1), b._smear.tile(1, 0)
    for key in ((1, 0), (-1, 2)):
        ta, tb = a._smear.tile(*key), b._smear.tile(*key)
        assert np.array_equal(ta.red.x, tb.red.x) and np.array_equal(ta.red.R, tb.red.R)
    assert np.array_equal(look(a, 40, 300, 280), look(b, 40, 300, 280))
    b.reset(seed=9)
    assert np.array_equal(look(a, 40, 300, 280), look(b, 40, 300, 280))


def test_tiles_are_ready_before_the_stage_gets_there():
    """No stall at a seam: neighbours are made in the background, with the same content."""
    s, t = BloodSmearSim(seed=9), BloodSmearSim(seed=9)
    look(s, 10, 120, 256)
    s._smear._worker.join(timeout=60)
    assert (-2, 0) not in s._smear._tiles and (-1, 0) in s._smear._tiles
    look(s, 10, 0, 256)
    s._smear._worker.join(timeout=60)
    ready = s._smear._tiles[(-2, 0)]  # not in view yet: that starts at x = -256
    assert np.array_equal(ready.red.R, t._smear.tile(-2, 0).red.R)


def test_no_border_around_the_world_tile(sim):
    """Cells continue across every tile seam, except behind the feather edge."""
    for x, y in ((0, 256), (512, 256), (256, 0), (256, 512), (-512, 700)):
        sim.current_objectiv = 20
        look(sim, 20, x, y)
        lab = sim.get_label_image("rbc") > 0
        halves = [lab[:, :256], lab[:, 256:], lab[:256], lab[256:]]
        assert min(h.mean() for h in halves) > 0.22
        strip = lab[:, 246:266] if y == 256 else lab[246:266]
        assert strip.mean() > 0.15


def test_zones_of_a_smear(sim):
    cover = []
    for x in (-700, 256, 1000):
        look(sim, 10, x, 256)
        cover.append((sim.get_label_image("rbc") > 0).mean())
    assert cover[0] > 1.3 * cover[1] and cover[2] < 0.05
    thin, home = sim._smear.tile(1, 0).red, sim._home.red
    flat = thin.x > 1.45 * 512
    assert np.median(thin.look[flat, 1]) < 0.35 * np.median(home.look[:, 1]), "pallor is lost at the feather edge"


def test_picture_moves_with_the_stage_without_jumps(sim):
    """A small stage step shifts the picture by exactly that much."""
    px = 100.0 / 512.0
    a, b = look(sim, 100, 256, 256), look(sim, 100, 256 + 6 * px, 256)
    sim.focal_plane = 0.0
    same = np.abs(a[:, 6:] - b[:, :-6])
    assert same.mean() < 2.5 < np.abs(a - b).mean()
    # and a sub-pixel step changes it only a little
    c = look(sim, 100, 256 + 0.25 * px, 256)
    assert np.abs(a - c).mean() < 0.35 * np.abs(a - look(sim, 100, 256 + px, 256)).mean()


def test_no_pop_in_while_scanning(sim):
    """Driving across tile seams and the feather edge: every frame is the previous one,
    shifted. Nothing appears late, vanishes early or shimmers."""
    sim.current_objectiv = 10
    for x in (505.0, 730.0):
        frames = []
        for i in range(8):
            sim.camera_offset = np.array([x + 3 * i - 256.0, 40.0])
            frames.append(sim._dye()[0][..., :3].copy())
        for a, b in zip(frames, frames[1:]):
            assert np.abs(a[:, 3:] - b[:, :-3]).max() < 0.05


def test_focus_is_sharpest_at_focus_height_and_edges_flip(sim):
    def sharp(im):
        return cv2.Laplacian(im[..., 1], cv2.CV_32F).var()

    x, y = 300.0, 260.0
    blurred = [sharp(look(sim, 100, x, y, dz)) for dz in (-3.0, 0.0, 3.0)]
    assert blurred[1] > 2 * max(blurred[0], blurred[2])
    look(sim, 100, x, y)
    cells = sim.get_label_image() > 0
    out = cv2.dilate(cells.astype(np.uint8), np.ones((7, 7))) > 0
    ring = out & ~(cv2.dilate(cells.astype(np.uint8), np.ones((3, 3))) > 0)
    mid = look(sim, 100, x, y)[..., 1][ring].mean()
    above, below = (look(sim, 100, x, y, dz)[..., 1][ring].mean() for dz in (0.6, -0.6))
    assert min(above, below) < mid < max(above, below) and abs(above - below) > 4.0


def test_simple_segmentation_matches_ground_truth(sim):
    """What a student writes first must work: threshold, compare with the labels."""
    img = look(sim, 40, 256, 256)
    truth = sim.get_label_image() > 0
    g = np.clip(img[..., 1], 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = mask.astype(bool)
    filled = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    assert max((m & truth).sum() / (m | truth).sum() for m in (mask, filled)) > 0.78

    nuc = look(sim, 10, 256, 256, mode=1)
    for w in sim.get_ground_truth()["wbc_positions"]:
        x, y = int(w["x"]), int(w["y"])
        assert nuc[max(0, y - 9): y + 10, max(0, x - 9): x + 10].max() > 60, f"{w} has no visible nucleus"


def test_visible_cells_agree_with_labels(sim):
    look(sim, 40, 700, 300)  # outside the world tile too
    lab, cells = sim.get_label_image(), sim.get_visible_cells()
    assert len(cells) > 60
    hits = [lab[int(c["py"]), int(c["px"])] == c["label"] for c in cells if c["type"] != "sickle"]
    assert np.mean(hits) > 0.9


def test_only_camera_noise_differs_between_frames(sim):
    look(sim, 40, 256, 256)
    a, b = sim.snap_frame().astype(float), sim.snap_frame().astype(float)
    assert 0.3 < np.abs(a - b).mean() < 4.0
    assert np.abs(cv2.blur(a, (32, 32)) - cv2.blur(b, (32, 32))).max() < 1.5


def test_darkfield_shows_rims_not_glowing_discs():
    """Dried cells diffract at their edges: rims bright, interiors dim, glass dark."""
    from virtual_microscope.pipeline.transmitted_optics import TransmittedOpticsEngine

    s = BloodSmearSim(seed=0)
    look(s, 100, 256, 256)
    lab = (s.get_label_image("rbc") > 0).astype(np.uint8)
    df = TransmittedOpticsEngine().render(s._render_transmitted_fields(), modality="darkfield", noise_std=0.0)
    inside = cv2.erode(lab, np.ones((15, 15), np.uint8)) > 0
    rim = (lab > 0) & ~(cv2.erode(lab, np.ones((5, 5), np.uint8)) > 0)
    glass = cv2.dilate((s.get_label_image() > 0).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    assert df[rim].mean() > 1.5 * df[inside].mean() > 1.5 * df[glass].mean()
