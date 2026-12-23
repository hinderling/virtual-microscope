"""The organoid is a living tissue: smooth, confluent, dt-independent, and true to its ground truth."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from virtual_microscope.backends.organoid import create_sim
from virtual_microscope.backends.organoid import tissue as ts


def _positions(sim):
    t = sim.tissue
    order = np.argsort(t.i["uid"][:t.n])
    return t.i["uid"][:t.n][order].copy(), t.f["pos"][:t.n][order].copy()


def _clean(sim, mode, obj=20):
    sim.current_objectiv = obj
    return np.clip(sim._clean_image(mode), 0, 255)


def _drug(sim, label, temp="37"):
    sim.state_devices = {"Perfusion": {"label": label}, "Temperature": {"label": temp}}


@pytest.fixture(scope="module")
def grown():
    """One culture watched for 60 time units."""
    sim = create_sim(n_buds=5, outer_radius=100, seed=7)
    start = sim.get_ground_truth()
    for _ in range(60):
        sim.step(1.0)
    return start, sim


def test_cells_never_jump_and_never_tremble():
    sim = create_sim(seed=3)
    for _ in range(30):
        sim.step(0.1)
    track = []
    for _ in range(60):
        track.append(_positions(sim))
        sim.step(0.1)
    common = track[0][0]
    for uid, _ in track:
        common = np.intersect1d(common, uid)
    path = np.stack([p[np.isin(uid, common)] for uid, p in track])
    step = np.diff(path, axis=0)
    speed = np.sqrt((step ** 2).sum(-1))
    turn = np.sqrt((np.diff(step, axis=0) ** 2).sum(-1))
    assert speed.max() < 0.5, "um within 0.1 time units"
    assert np.median(turn) < 0.3 * np.median(speed), "consecutive steps point the same way"


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_images_change_smoothly(mode):
    sim = create_sim(n_buds=5, outer_radius=100, seed=7)
    for _ in range(20):
        sim.step(0.1)
    prev, change = _clean(sim, mode), []
    for _ in range(40):
        sim.step(0.1)
        now = _clean(sim, mode)
        change.append(np.abs(now - prev).mean())
        prev = now
    assert max(change) < 3.0 * np.median(change) + 0.05
    assert min(change) > 0.0


def test_no_pixel_pops_when_cells_divide():
    """Anaphase starts from the one plate and the one cell that were there: nothing appears at once."""
    sim = create_sim(n_buds=6, outer_radius=104, seed=3)
    divided = sim.get_ground_truth()["n_divisions"]
    prev = {m: _clean(sim, m) for m in (0, 1)}
    for _ in range(40):
        sim.step(0.1)
        for m, limit in ((0, 25), (1, 100)):
            now = _clean(sim, m)
            assert np.count_nonzero(np.abs(now - prev[m]) > limit) == 0
            prev[m] = now
    assert sim.get_ground_truth()["n_divisions"] > divided


def test_junction_pixels_do_not_switch():
    """A junction may pass over a pixel, but no pixel jumps that was steady before and after."""
    sim = create_sim(n_buds=4, outer_radius=90, seed=21)
    frames = []
    for _ in range(40):
        frames.append(_clean(sim, 2))
        sim.step(0.1)
    d = np.abs(np.diff(np.stack(frames), axis=0))
    around = np.maximum(d[:-2], d[2:])
    assert np.count_nonzero((d[1:-1] > 15) & (d[1:-1] > 4 * around + 5)) == 0


def test_brightfield_shows_a_thick_refracting_object():
    sim = create_sim(n_buds=6, outer_radius=104, wall_thickness=25)
    for _ in range(5):
        sim.step(1.0)
    img = _clean(sim, 0, 20)
    low, mid, high = np.percentile(img, (1, 50, 99.8))
    assert high - low > 100 and low < 0.5 * mid
    assert img.min() > 5 and img.max() < 245, "nothing is clipped"
    # crypts are denser than the thin wall between them
    lab, s = sim.get_cell_labels(), sim._scene()
    crypt = dict(zip(s["uid"] + 1, s["c"]))
    c = np.vectorize(lambda u: crypt.get(u, 0.0))(lab)
    assert img[(lab > 0) & (c > 0.8)].mean() < img[(lab > 0) & (c < 0.2)].mean() - 8


def test_border_fringe_swaps_through_focus():
    """Above the equator the bright line runs inside the border of a sphere, below it outside."""
    sim = create_sim(n_buds=0, outer_radius=70, seed=9)
    side = {}
    for z in (-40.0, 40.0):
        sim.focal_plane = z
        img = _clean(sim, 0, 20)
        warp, ids, surf, res = sim._section(sim._view())
        w = np.maximum(surf[..., 2], 1e-6)
        depth, solid = -surf[..., 1] / w, surf[..., 2] > 0.5
        img = img[::2, ::2] if img.shape != depth.shape else img
        inside, outside = solid & (np.abs(depth - 1.6) < 0.6), solid & (np.abs(depth + 1.3) < 0.6)
        side[z] = img[inside].mean() - img[outside].mean()
    assert side[40.0] - side[-40.0] > 15


def test_behaviour_does_not_depend_on_dt():
    out = []
    for dt in (0.1, 1.0):
        sim = create_sim(seed=5)
        for _ in range(round(30 / dt)):
            sim.step(dt)
        out.append((sim.outer_radius, sim.n_cells, sim.tissue.cr["len"][:sim.tissue.ncr].mean()))
    fine, coarse = out
    assert coarse == pytest.approx(fine, rel=0.05)


def test_epithelium_stays_closed_and_uncrowded(grown):
    _, sim = grown
    t = sim.tissue
    own = (t.i["org"][:t.n] == 0) & (t.f["mit"][:t.n] < 0) & (t.f["die"][:t.n] < 0)
    d = cKDTree(t.f["pos"][:t.n][own]).query(t.f["pos"][:t.n][own], k=7)[0][:, 1:]
    assert np.percentile(d[:, 0], 1) > 2.5, "cells sit inside each other"
    assert np.percentile(d[:, -1], 99) < 22.0, "the sheet is torn"


def test_shed_cells_stay_in_the_lumen(grown):
    _, sim = grown
    t = sim.tissue
    k = t.nb_
    out = np.nonzero((t.b["out"][:k] >= 1.0) & (t.b_org[:k] == 0))[0]
    dist = t._surface(t.b["pos"][out], 0)[0]
    assert len(out) > 20
    assert np.mean(dist < 0) > 0.97


def test_events_happen_within_the_first_minute(grown):
    start, sim = grown
    end = sim.get_ground_truth()
    assert start["n_mitotic"] > 0
    assert end["n_divisions"] > 20
    assert end["n_shed"] > 10


def test_a_mitosis_makes_two_cells_with_new_identity():
    sim = create_sim(n_buds=5, outer_radius=100, seed=7)
    before = set(_positions(sim)[0])
    div = sim.tissue.n_div
    while sim.tissue.n_div < div + 3:
        sim.step(0.5)
    new = set(_positions(sim)[0]) - before
    assert len(new) == sim.tissue.n_div - div


def test_forskolin_swells_and_washout_folds():
    sim = create_sim(seed=2)
    r0, w0, k0 = sim.outer_radius, sim.wall_thickness, sim.tissue.ncr
    _drug(sim, "Drug")
    radii = []
    for _ in range(40):
        sim.step(1.0)
        radii.append(sim.outer_radius)
    assert radii[-1] > r0 + 12
    assert np.abs(np.diff(radii)).max() < 4.0, "swelling is gradual"
    assert sim.wall_thickness < 0.85 * w0, "a stretched wall is thin"
    assert sim.get_swelling_state()["drug_active"]
    _drug(sim, "Wash")
    for _ in range(50):
        sim.step(1.0)
    assert sim.outer_radius < radii[-1] - 12
    assert sim.tissue.ncr > k0, "the collapsing wall folds out new crypts"


def test_cytokine_sheds_cells_and_fixation_stops_life():
    calm, sick = create_sim(seed=4), create_sim(seed=4)
    _drug(calm, "Off")
    _drug(sick, "Drug_B")
    for _ in range(25):
        calm.step(1.0)
        sick.step(1.0)
    assert sick.tissue.n_shed > 3 * calm.tissue.n_shed
    assert sick.n_cells < calm.n_cells
    _drug(sick, "Fix")
    for _ in range(5):
        sick.step(1.0)
    still = _positions(sick)[1]
    sick.step(5.0)
    np.testing.assert_array_equal(still, _positions(sick)[1])


def test_cold_slows_life():
    warm, cold = create_sim(seed=4), create_sim(seed=4)
    _drug(warm, "Off", "37")
    _drug(cold, "Off", "4")
    for _ in range(20):
        warm.step(1.0)
        cold.step(1.0)
    assert warm.tissue.n_div > 3 * max(cold.tissue.n_div, 1)


def test_rendering_does_not_advance_biology_and_seed_decides_all():
    a, b = create_sim(seed=11), create_sim(seed=11)
    for k in range(10):
        a.mode = k % 3
        a.snap_frame()
        a.step(0.3)
        b.step(0.3)
    np.testing.assert_array_equal(_positions(a)[1], _positions(b)[1])
    np.testing.assert_array_equal(_clean(a, 2), _clean(b, 2))


def test_ground_truth_matches_the_image():
    """A student's threshold finds the nuclei and the outline that the ground truth reports."""
    cv2 = pytest.importorskip("cv2")
    sim = create_sim(n_buds=5, outer_radius=100, seed=7)
    img = _clean(sim, 1, 20)
    _, mask = cv2.threshold(img.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    x0, y0, *_ = sim._view()
    p = sim.get_nuclei()["position"]
    seen = p[np.abs(p[:, 2]) < 1.5]                      # slightly out of focus counts, too
    c, r = ((seen[:, 0] - x0) * 2).astype(int), ((seen[:, 1] - y0) * 2).astype(int)
    ok = (c > 5) & (c < 507) & (r > 5) & (r < 507)
    assert ok.sum() > 20
    assert (mask[r[ok], c[ok]] > 0).mean() > 0.95
    labels = sim.get_cell_labels()
    assert labels.shape == img.shape
    assert len(np.unique(labels)) > 40
    assert (labels[r[ok], c[ok]] > 0).mean() > 0.9


def test_focus_travels_through_the_volume():
    sim = create_sim(seed=42)
    top = sim.get_z_profile(9)
    assert top[0]["outer_radius"] < top[4]["outer_radius"] > top[-1]["outer_radius"]
    a = _clean(sim, 2, 10)
    sim.focal_plane = 60.0
    b = _clean(sim, 2, 10)
    assert np.abs(a - b).mean() > 1.0


def test_culture_reaches_a_steady_state():
    t = ts.Organoids(9, 70.0, 20.0, 400, 3, (256.0, 256.0, 0.0), neighbours=False)
    n0 = t.n
    dividing = []
    for _ in range(500):
        t.step(1.0, 1.0)
        dividing.append(int((t.f["mit"][:t.n] >= 0).sum()))
    assert 0.6 * n0 < t.n < 1.9 * n0
    # a crowded culture divides slowly but steadily, never in synchronous waves
    late = np.array(dividing[200:])
    assert late.min() > 0
    assert late.max() < 5 * np.median(late)
    assert t.nb_ <= ts.MAX_BODIES
    assert np.isfinite(t.f["pos"][:t.n]).all()


def test_reset_brings_back_the_same_sample():
    sim = create_sim(seed=6)
    first = _positions(sim)[1]
    _drug(sim, "Fix")
    sim.step(6.0)
    sim.focal_plane = 12.0
    sim.reset_sample()
    np.testing.assert_array_equal(first, _positions(sim)[1])
    assert sim.focal_plane == 12.0
