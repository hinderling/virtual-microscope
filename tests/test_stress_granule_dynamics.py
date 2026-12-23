"""Behaviour of the stress_granule backend: smooth, consistent and physically sensible."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.stress_granule import create_sim
from virtual_microscope.backends.stress_granule import granules as gr
from virtual_microscope.backends.stress_granule.cells import nucleus_gap

CHANNELS = (0, 1, 2, 3)


def snap(sim, mode: int, objective: int = 10) -> np.ndarray:
    sim.current_objectiv, sim.mode = objective, mode
    return sim.snap_frame()


def run(sim, seconds: float, dt: float = 0.5) -> None:
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)


def condensed(sim) -> float:
    g = sim.granules.g
    return float((g[..., gr.G_R] ** 3 * g[..., gr.G_ON]).sum())


@pytest.fixture(scope="module")
def stressed():
    """A culture 40 s after the onset of stress."""
    sim = create_sim(seed=5)
    sim.set_stress_granule_active(True)
    run(sim, 40.0)
    return sim


def test_assembly_depletes_the_cytosol_and_dissolution_refills_it():
    sim = create_sim(seed=8)
    assert condensed(sim) == 0.0
    sim.set_stress_granule_active(True)
    run(sim, 12.0)
    early = [g["radius"] for g in sim.get_granules()]
    run(sim, 33.0)
    late = [g["radius"] for g in sim.get_granules()]
    assert len(late) > 400
    assert np.mean(late) > 1.8 * np.mean(early)            # they grow and fuse
    assert sim.granules.pool.mean() < 0.75                 # at the expense of the diffuse signal
    sim.set_stress_granule_active(False)
    run(sim, 35.0)
    assert sim.get_stress_granule_state()["total_foci"] == 0
    assert sim.granules.pool.min() == pytest.approx(1.0)


def test_result_does_not_depend_on_the_time_step():
    out = []
    for dt in (0.1, 1.0):
        sims = [create_sim(seed=s) for s in (1, 2)]
        for sim in sims:
            sim.set_stress_granule_active(True)
            run(sim, 30.0, dt)
        out.append((np.mean([condensed(s) for s in sims]),
                    np.mean([s.get_stress_granule_state()["total_foci"] for s in sims]),
                    np.mean([s.cell_areas.mean() for s in sims])))
    assert np.allclose(out[0], out[1], rtol=0.15), out


@pytest.mark.parametrize("objective", [10, 40])
def test_consecutive_frames_change_smoothly(objective):
    """Nothing pops, jumps or flickers at the 10 Hz of the realtime engine."""
    sim = create_sim(seed=3)
    sim.set_stress_granule_active(True)
    run(sim, 14.0)                                         # nucleation is in full swing
    last = {}
    for _ in range(25):
        for m in CHANNELS:
            img = cv2.GaussianBlur(snap(sim, m, objective).astype(np.float32), (0, 0), 2)
            if m in last:
                assert np.abs(img - last[m]).max() < 16.0, f"channel {m} jumps at t={sim._time:.1f}"
            last[m] = img
        sim.step(0.1)


def test_droplets_in_contact_fuse_into_one_round_droplet():
    """Fusion is continuous, keeps the protein and leaves an elongated droplet that rounds up."""
    sim = create_sim(seed=2, max_foci_per_cell=2)
    c, g = sim.culture, sim.granules
    cell = int(np.argmax(sim.cell_areas))
    x = c.nuc[cell, 0] + c.nuc[cell, 6] + 9.0
    for m, dx in enumerate((0.0, 3.0)):
        o = g.g[cell, m]
        o[:] = 0.0
        o[[gr.G_ON, gr.G_X, gr.G_Y, gr.G_R, gr.G_ID, gr.G_LEFT]] = 1.0, x + dx, c.nuc[cell, 1], 1.6 - 0.2 * m, m + 1, 1e9
    g.kin = (0.0, 0.0, 0.0, g.kin[3], g.kin[4])            # no exchange with the cytosol
    start, stretch, small = condensed(sim), [], []
    still = np.zeros((sim.n_cells, 2))
    for _ in range(400):
        g.advance(0.1, c, still, still, np.ones(sim.n_cells), sim._light)
        on = g.g[cell][g.g[cell, :, gr.G_ON] > 0]
        big = on[on[:, gr.G_R].argmax()]
        stretch.append(np.hypot(big[gr.G_C2], big[gr.G_S2]))
        small.append(on[:, gr.G_R].min() if len(on) > 1 else 0.0)
        assert condensed(sim) == pytest.approx(start, rel=2e-3)
    assert len(on) == 1
    assert np.max(np.abs(np.diff(small))) < 0.25           # it drains, it does not vanish
    assert max(stretch) > 0.16 and np.mean(stretch[-50:]) < 0.6 * max(stretch)


def test_granules_stay_in_the_cytoplasm(stressed):
    c = stressed.culture
    for q in stressed.get_granules():
        i, x, y = q["cell"], q["x"], q["y"]
        assert nucleus_gap(c.nuc[i], x, y, 0.0)[0] > -0.6           # it may lie on the slope of the nucleus
        assert cv2.pointPolygonTest(c.P[i].astype(np.float32), (x, y), True) > -0.5


def test_neighbours_collide_instead_of_passing_through(stressed):
    sim = create_sim(seed=6)
    run(sim, 60.0)
    c = sim.culture
    foreign = c.dist[c.dist < 1e8]
    assert (np.abs(foreign) < 9.0).sum() > 300             # plenty of contacts ...
    assert foreign.min() > -9.0 and np.percentile(foreign, 5) > -4.0      # ... with narrow overlaps
    d = c.nuc[:, None, :2] - c.nuc[None, :, :2]
    d -= np.round(d / 512.0) * 512.0
    assert (np.hypot(d[..., 0], d[..., 1]) + 1e3 * np.eye(sim.n_cells)).min() > 25.0


def test_imaging_does_not_change_the_sample(stressed):
    before = stressed.granules.g.copy(), stressed.culture.P.copy(), stressed.culture.rs.copy()
    for m in CHANNELS:
        snap(stressed, m, 40)
    after = stressed.granules.g, stressed.culture.P, stressed.culture.rs
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


def test_same_seed_gives_the_same_images():
    a, b = create_sim(seed=9), create_sim(seed=9)
    for sim in (a, b):
        run(sim, 5.0)
    assert all(np.array_equal(snap(a, m, 20), snap(b, m, 20)) for m in CHANNELS)


def test_ground_truth_matches_the_image(stressed):
    """Simple thresholds recover the ground truth, so segmentation exercises work."""
    masks = {}
    for m, name, cut in ((3, "cells", 13), (1, "nuclei", 45)):
        img = cv2.GaussianBlur(snap(stressed, m), (0, 0), 1.0) > cut
        truth = stressed.get_label_masks()[name] > 0
        masks[name] = (img & truth).sum() / (img | truth).sum()
    assert masks["cells"] > 0.75 and masks["nuclei"] > 0.80, masks
    img = snap(stressed, 3, 40).astype(float)
    labels = stressed.get_label_masks()
    spots = labels["granules"] > 0
    ring = cv2.dilate(spots.astype(np.uint8), np.ones((17, 17))) > 0
    ring &= ~(cv2.dilate(spots.astype(np.uint8), np.ones((9, 9))) > 0) & (labels["cells"] > 0)
    assert img[spots].mean() > img[ring].mean() + 40.0


def test_local_light_stresses_only_illuminated_cells():
    sim = create_sim(seed=4)
    sim._next_pulse = 1e9                                  # no spontaneous events
    sim.current_objectiv = 10
    mask = np.zeros((512, 512), np.uint8)
    mask[:, :200] = 1
    sim._handle_mask(mask)
    run(sim, 25.0)
    x = np.array([q["x"] % 512.0 for q in sim.get_granules()])
    assert len(x) > 60
    assert (x < 260.0).mean() > 0.9
    assert not sim.get_stress_granule_state()["stress_active"]


def test_fixation_stops_and_cold_slows_all_movement():
    def travel(devices):
        sim = create_sim(seed=7)
        sim.update_state(devices)
        run(sim, 12.0)
        before = sim.culture.org[..., :2].copy()
        run(sim, 5.0)
        return np.abs(sim.culture.org[..., :2] - before).mean()

    warm = travel({"Temperature": {"label": "37"}})
    assert travel({"Temperature": {"label": "4"}}) < 0.35 * warm
    assert travel({"Perfusion": {"state": "8", "label": "Fix"}}) < 0.05 * warm


def test_calm_culture_shows_a_spontaneous_event_within_half_a_minute():
    sim = create_sim(seed=42)
    seen = 0
    for _ in range(30):
        sim.step(1.0)
        seen = max(seen, sim.get_stress_granule_state()["total_foci"])
    assert 3 < seen < 0.2 * sim.n_cells * sim.granules.max_per_cell
