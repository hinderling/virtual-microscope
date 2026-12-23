"""Behaviour that makes the spheroid look alive: smooth motion, crowding, division, death, depth."""

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.spheroid import create_sim


def make(seed=3, objective=20, z=0.0, mode=1):
    sim = create_sim(seed=seed)
    sim.current_objectiv = objective
    sim._dof = sim._dof_table[objective]
    sim.focal_plane = z
    sim.mode = mode
    return sim


def positions(sim):
    t = sim.tissue
    return dict(zip(t.uid.tolist(), t.pos.copy()))


def test_same_seed_same_culture():
    a, b = make(seed=8), make(seed=8)
    for _ in range(20):
        a.step(0.5)
        b.step(0.5)
    assert np.array_equal(a.tissue.pos, b.tissue.pos)
    assert not np.array_equal(a.tissue.pos[:50], make(seed=9).tissue.pos[:50])


def test_looking_does_not_advance_the_biology():
    a, b = make(seed=5), make(seed=5)
    for _ in range(6):
        for mode in (0, 1, 2):
            a.mode = mode
            a.snap_frame()
        a.get_section_labels()
        a.step(0.5)
        b.step(0.5)
    assert np.array_equal(a.tissue.pos, b.tissue.pos)
    assert a.tissue.time == pytest.approx(b.tissue.time)


@pytest.mark.parametrize("drug", [None, "staurosporine"])
def test_cells_never_teleport(drug):
    """No cell moves faster than a crawl, and speeds change gradually, also at birth and shedding."""
    sim = make()
    if drug:
        sim.apply_drug(drug)
    before, last = positions(sim), {}
    for _ in range(150):
        sim.step(0.1)
        now = positions(sim)
        v = {k: (now[k] - before[k]) / 0.1 for k in now if k in before}
        assert max(np.linalg.norm(x) for x in v.values()) < 3.01
        jerk = [np.linalg.norm(v[k] - last[k]) for k in v if k in last]
        if jerk:
            assert max(jerk) < 0.35
        before, last = now, v


@pytest.mark.parametrize("mode,drug", [(0, None), (1, None), (2, None), (1, "staurosporine"), (0, "staurosporine")])
def test_nothing_pops_in_the_image(mode, drug):
    sim = make(mode=mode)
    if drug:
        sim.apply_drug(drug)
    last = sim._render_viewport(mode)
    for _ in range(60):
        sim.step(0.1)
        img = sim._render_viewport(mode)
        assert cv2.blur(np.abs(img - last), (9, 9)).max() < 14.0
        last = img


def test_tempo_does_not_depend_on_the_time_step():
    results = []
    for dt in (0.1, 1.0):
        sim = make(seed=11)
        start = positions(sim)
        for _ in range(round(40 / dt)):
            sim.step(dt)
        end = positions(sim)
        moved = np.median([np.linalg.norm(end[k] - start[k]) for k in end if k in start])
        results.append((moved, len(end), sim.radius))
    (m1, n1, r1), (m2, n2, r2) = results
    assert m2 == pytest.approx(m1, rel=0.25)
    assert n2 == pytest.approx(n1, rel=0.04)
    assert r2 == pytest.approx(r1, abs=1.0)


def test_neighbours_press_but_do_not_overlap():
    sim = make()
    for _ in range(60):
        sim.step(0.5)
    t = sim.tissue
    old = t.ts > 25.0                                  # sisters are born in the same place
    p, r = t.pos[old], t.radii()[old]
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    np.fill_diagonal(d, np.inf)
    overlap = d.min(axis=1) / (r + r[d.argmin(axis=1)])
    assert np.percentile(overlap, 2) > 0.5
    assert np.median(overlap) > 0.75
    assert np.median(np.linalg.norm(t.stress, axis=1)) > 0.0


def test_divisions_are_visible_in_the_first_minute_and_continuous():
    sim = make()
    assert sim.get_ground_truth()["n_mitotic"] > 20
    born, known = 0, set(sim.tissue.uid.tolist())
    for _ in range(600):
        sim.step(0.1)
        t = sim.tissue
        fresh = np.array([u not in known for u in t.uid])
        if fresh.any():
            born += int(fresh.sum())
            for i in np.flatnonzero(fresh):
                sister = t.sis[i]
                assert np.linalg.norm(t.pos[i] - t.pos[sister]) < 0.2      # one body at first
                assert t.radii()[i] == pytest.approx(t.radii()[sister], rel=1e-3)
        known.update(t.uid.tolist())
    assert born > 40


def test_layers_follow_from_depth():
    t = make().tissue
    alive = (t.dead < 0) & (t.det < 0)
    core = t.depth > t.viable_depth + 8
    rim = (t.depth < t.prolif_depth) & (t.det < 0)
    assert (~alive[core]).mean() > 0.9
    assert alive[rim].mean() > 0.9
    dividing = t.mit >= 0
    assert t.depth[dividing].mean() < 0.6 * t.viable_depth


def test_core_persists_in_a_long_culture():
    sim = make(seed=42)
    first = sim.get_ground_truth()
    for _ in range(400):
        sim.step(0.5)
    last = sim.get_ground_truth()
    assert 0.6 * first["n_necrotic"] < last["n_necrotic"] < 1.6 * first["n_necrotic"]
    assert last["spheroid_radius"] == pytest.approx(first["spheroid_radius"], abs=6.0)
    assert last["n_shed"] < 200


def test_focus_reveals_the_volume():
    """Ring with a dark core at the equator, a filled disc at the lower cap, less light from above."""
    sim = make()
    yy, xx = np.mgrid[:512, :512]
    rho = np.hypot(xx - 256, yy - 256) / 2.0
    eq = sim._render_viewport(1)
    assert eq[(rho > 55) & (rho < 70)].mean() > 2.5 * eq[rho < 18].mean()
    sim.focal_plane = -60.0
    cap = sim._render_viewport(1)
    assert cap[rho < 25].mean() > 2.5 * eq[rho < 18].mean()
    sim.focal_plane = 60.0
    assert sim._render_viewport(1)[rho < 25].mean() < 0.6 * cap[rho < 25].mean()


def test_threshold_segmentation_matches_ground_truth():
    sim = make(seed=4)
    live = sim._render_viewport(1)
    pi = sim._render_viewport(2)
    labels = sim.get_section_labels(living_only=True)
    level, _ = cv2.threshold(live.clip(0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask, truth = live > level, labels > 0
    assert (mask & truth).sum() / (mask | truth).sum() > 0.75
    # The area lit by propidium iodide gives the core radius
    core = cv2.GaussianBlur(pi, (0, 0), 6) > 40
    assert np.sqrt(core.sum() / np.pi) / 2.0 == pytest.approx(sim.get_ground_truth()["necrotic_core_radius"], abs=9.0)


def test_cells_can_be_told_apart_at_the_lower_cap():
    """Local maxima of the smoothed image count the cells of a section at 40x."""
    sim = make(objective=40, z=-60.0)
    img = cv2.GaussianBlur(sim._render_viewport(1), (0, 0), 6)
    labels = sim.get_section_labels(living_only=True)
    peaks = (img == cv2.dilate(img, np.ones((25, 25)))) & (labels > 0)
    ids = labels[peaks]
    big = [i for i in np.unique(labels[labels > 0]) if (labels == i).sum() > 600]
    assert len(set(ids.tolist()) & set(big)) > 0.5 * len(big)


def test_drug_kills_gradually_and_washout_stops_it():
    sim = make()
    sim.apply_drug("staurosporine")
    dead = []
    for _ in range(80):
        sim.step(0.5)
        dead.append(sim.get_ground_truth()["n_necrotic"])
    assert dead[-1] > 2 * dead[0]
    assert max(np.diff(dead)) < 60                     # a wave, not a switch
    sim.remove_drug()
    for _ in range(80):
        sim.step(0.5)
    killed = sim.tissue.killed_by_drug
    for _ in range(40):
        sim.step(0.5)
    assert sim.tissue.killed_by_drug - killed < 10


def test_doxorubicin_reaches_only_the_outer_cells():
    sim = make()
    sim.apply_drug("doxorubicin")
    for _ in range(30):
        sim.step(0.5)
    t = sim.tissue
    att = t.det < 0
    assert t.drug[att & (t.depth < 12)].mean() > 3 * t.drug[att & (t.depth > 40)].mean()


def test_cold_slows_the_culture():
    def moved(temperature):
        sim = make(seed=2)
        sim._get_temperature = lambda: temperature
        start = positions(sim)
        for _ in range(40):
            sim.step(0.5)
        end = positions(sim)
        return sim.tissue.clock, len(set(end) - set(start))

    warm, cold = moved(37.0), moved(8.0)
    assert cold[0] < 0.4 * warm[0]
    assert cold[1] < 0.5 * warm[1]


def test_volume_view_leaves_the_microscope_untouched():
    sim = make()
    sim.set_rotation(0.2, 0.1, 0.0)
    rgb = sim.render_3d_live_dead(yaw=40, pitch=10, degrees=True)
    assert rgb.shape == (512, 512, 3) and rgb.dtype == np.uint8 and rgb.max() > 100
    assert (sim.rot_yaw, sim.rot_pitch, sim.volumetric_3d, sim.mode) == (0.2, 0.1, False, 1)


def test_contacts_slide_instead_of_flipping_pixels():
    """A focus step far below the resolution must not switch pixels from one cell to the next."""
    sim = create_sim(seed=42)
    sim.current_objectiv, sim.mode = 40, 1
    flipped = 0
    for z in np.linspace(-80.0, -58.0, 12):
        frames = []
        for step in (0.0, 0.004):
            sim.focal_plane = float(z + step)
            frames.append(sim._render_viewport(1).copy())          # before camera noise
        flipped += int((np.abs(frames[1] - frames[0]) > 5.0).sum())
    assert flipped < 120, f"{flipped} pixels jumped in 12 images"
