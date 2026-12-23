"""The living epithelium of the ``voronoi`` backend: motion, mechanics, events and ground truth."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.voronoi import create_sim, setup_voronoi
from virtual_microscope.backends.voronoi.mechanics import ELL, PATCH
from virtual_microscope.backends.voronoi.tissue import CUT, DONE, Epithelium


def _overlap(t: Epithelium) -> np.ndarray:
    """How deep neighbours reach into each other (grid nodes; a cell is 27 wide)."""
    share = np.clip(0.5 * t._total[:t.ny, :t.nx], 0.01, 0.99)      # field of either cell on their border
    return 2.0 * ELL * np.log(share / (1.0 - share))


@pytest.fixture(scope="module")
def film():
    """One sheet filmed for two minutes: a division and an extrusion are certain to happen."""
    t = Epithelium(512, 512, 120, 4)
    log = []
    for _ in range(120):
        before = {int(t.id[k]): t.position(np.array([k]))[0] for k in t.live}
        t.step(1.0)
        after = {int(t.id[k]): (k, t.position(np.array([k]))[0]) for k in t.live}
        box = t.box[t.live]
        log.append({
            "bare": float((t.owner < 0).mean()),
            "clipped": int(((box[:, [0, 2]] <= 0) | (box[:, [1, 3]] >= PATCH)).sum()),
            "depth": _overlap(t),
            "steps": [float(np.hypot(*t.wrap(after[i][1] - p))) for i, p in before.items()
                      if i in after and t.mit[after[i][0]] < 0 and t.ext[after[i][0]] < 0],
            "n": len(t.live)})
    return t, log


def test_sheet_stays_confluent(film):
    """Neighbours touch without gaps and do not overlap, also around dividing and dying cells."""
    _, log = film
    assert max(r["bare"] for r in log) < 0.02
    depth = np.stack([r["depth"] for r in log[::20]])
    assert np.percentile(depth, 1) > -1.5            # no gaps ...
    assert np.percentile(depth, 99) < 2.7            # ... and no cell more than a tenth inside another


def test_no_cell_is_cut_off_by_its_patch(film):
    assert sum(r["clipped"] for r in film[1]) == 0


def test_cells_divide_die_and_keep_their_number(film):
    t, log = film
    assert t.n_divisions >= 2
    assert t.n_extrusions >= 1
    n = [r["n"] for r in log]
    assert 0.85 * t.n0 < min(n) and max(n) < 1.2 * t.n0


def test_motion_is_slow_and_continuous(film):
    """Cells crawl, nobody jumps: at most a small part of a cell radius per second."""
    steps = np.concatenate([r["steps"] for r in film[1]])
    assert 0.02 < np.median(steps) < 0.6
    assert steps.max() < 4.0


def test_cells_differ_in_size(film):
    t, _ = film
    a = t.area(t.live)
    assert np.std(a) / np.mean(a) > 0.2


def _spread(dt: float) -> tuple[float, float]:
    t = Epithelium(256, 256, 40, 9)
    start = {int(t.id[k]): t.position(np.array([k]))[0] for k in t.live}
    for _ in range(int(round(30 / dt))):
        t.step(dt)
    moved = [np.hypot(*t.wrap(t.position(np.array([k]))[0] - start[int(t.id[k])])) for k in t.live if int(t.id[k]) in start]
    return float(np.mean(moved)), float(t.contact.sum())


def test_speed_does_not_depend_on_the_time_step():
    fine, coarse = _spread(0.1), _spread(1.0)
    assert fine[0] == pytest.approx(coarse[0], rel=0.45)
    assert fine[1] == pytest.approx(coarse[1], rel=0.10)


def _until(sim, condition, limit=240):
    for _ in range(limit):
        if condition():
            return True
        sim.step(1.0)
    return False


def test_something_happens_within_a_minute():
    sim = create_sim(seed=42)
    assert _until(sim, lambda: (sim._tissue.mit[sim._tissue.live] > 15.0).any(), 60)


def test_daughters_inherit_markers_and_record_their_mother():
    sim = create_sim(n_cells=60, seed=3)
    t = sim._tissue
    assert _until(sim, lambda: (t.sister[t.live] >= 0).any())
    k = int(next(k for k in t.live if t.sister[k] >= 0))
    a, b = int(t.id[k]), int(t.id[t.sister[k]])
    truth = sim.get_ground_truth()
    ids = [int(i) for i in sim.cell_ids]
    assert a in ids and b in ids
    i, j = ids.index(a), ids.index(b)
    assert sim.nucleus_intensity[i] == pytest.approx(sim.nucleus_intensity[j])
    assert truth["n_mitotic"] >= 1
    assert sim.mother_ids[i] == sim.mother_ids[j] > 0


def test_division_is_seamless_on_screen():
    """The moment one cell becomes two must not show as a jump in any channel."""
    core, sim = setup_voronoi(n_cells=60, seed=3, realtime=False)
    t = sim._tissue
    core.setStateLabel("Objective", "10x")
    core.snapImage()
    assert _until(sim, lambda: ((t.mit[t.live] > CUT - 1.6) & (t.mit[t.live] < CUT)).any())
    prev, usual, split = None, [], []
    for _ in range(40):
        view = sim._look()
        img = [cv2.GaussianBlur(c, (0, 0), 1.0) for c in (view.phase(), view.dna(), view.junctions())]
        if prev is not None:
            change = [float(np.abs(a - b).max()) for a, b in zip(img, prev[0])]
            (split if t.n_divisions > prev[1] else usual).append(change)
        prev = img, t.n_divisions
        sim.step(0.1)
    assert split
    assert np.all(np.max(split, 0) < 2.5 * np.median(usual, 0)), (np.max(split, 0), np.median(usual, 0))


def test_rendering_does_not_advance_biology():
    core, sim = setup_voronoi(n_cells=30, seed=8, realtime=False)
    core.snapImage()
    before = sim._tissue.phi.copy(), sim._debris.x.copy(), sim._textures.fine.now.copy()
    for channel in ("DAPI", "membrane", "phase-contrast"):
        core.setConfig("Channel", channel)
        core.snapImage()
    after = sim._tissue.phi, sim._debris.x, sim._textures.fine.now
    assert all(np.array_equal(a, b) for a, b in zip(before, after))


def test_same_seed_same_image():
    images = []
    for _ in range(2):
        core, sim = setup_voronoi(n_cells=40, seed=5, realtime=False)
        for _ in range(5):
            sim.step(0.5)
        core.snapImage()
        images.append(np.asarray(core.getImage()).copy())
    assert np.array_equal(*images)


def test_camera_noise_is_independent_between_frames():
    """Averaging frames must work: the noise of two frames is not a shifted copy."""
    core, sim = setup_voronoi(n_cells=40, seed=5, realtime=False)
    core.setConfig("Channel", "DAPI")
    frames = []
    for _ in range(2):
        core.snapImage()
        frames.append(np.asarray(core.getImage()).astype(np.float32))
    a, b = (f - cv2.GaussianBlur(f, (0, 0), 3.0) for f in frames)
    f = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    peak = np.abs(np.fft.ifft2(f / np.maximum(np.abs(f), 1e-6)))
    peak[0, 0] = 0.0                                  # the sample itself did not move
    peak[:3, :3] = peak[-2:, :3] = peak[:3, -2:] = peak[-2:, -2:] = 0.0
    assert peak.max() < 0.05


def test_labels_match_the_picture():
    """Otsu on the DAPI image finds the nuclei of the ground truth."""
    core, sim = setup_voronoi(seed=6, realtime=False)
    core.setStateLabel("Objective", "10x")
    core.setConfig("Channel", "DAPI")
    core.snapImage()
    img = np.asarray(core.getImage())
    truth = sim.get_label_image("nuclei") > 0
    _, mask = cv2.threshold(cv2.GaussianBlur(img, (0, 0), 1.0), 0, 1, cv2.THRESH_OTSU)
    iou = (mask.astype(bool) & truth).sum() / (mask.astype(bool) | truth).sum()
    assert iou > 0.6
    cells = sim.get_label_image("cells")
    assert (cells > 0).mean() > 0.97


def test_egta_opens_the_sheet_and_washing_closes_it():
    core, sim = setup_voronoi(n_cells=60, seed=2, realtime=False)
    core.snapImage()
    bare = lambda: float((sim._tissue.owner < 0).mean())
    assert bare() < 0.02
    core.setStateLabel("Perfusion", "Drug")
    opened = []
    for _ in range(80):
        sim.step(0.5)
        opened.append(bare())
    assert opened[-1] > 0.10
    assert np.abs(np.diff(opened)).max() < 0.05       # gradually, not at once
    core.setStateLabel("Perfusion", "Wash")
    for _ in range(140):
        sim.step(1.0)
    assert bare() < 0.03


def test_nocodazole_arrests_mitosis_until_it_is_washed_out():
    core, sim = setup_voronoi(n_cells=120, seed=2, realtime=False)
    t = sim._tissue
    core.setStateLabel("Perfusion", "Drug_B")
    for _ in range(100):
        sim.step(1.0)
    done = t.n_divisions
    for _ in range(50):
        sim.step(1.0)
    assert t.n_divisions == done
    assert (t.mit[t.live] >= 0).sum() >= 2            # round cells accumulate
    core.setStateLabel("Perfusion", "Wash")
    assert _until(sim, lambda: t.n_divisions >= done + 2, 120)


def test_cold_slows_the_cells_down():
    def crawl(label: str) -> float:
        core, sim = setup_voronoi(n_cells=60, seed=2, realtime=False)
        core.setStateLabel("Temperature", label)
        for _ in range(20):
            sim.step(1.0)
        t = sim._tissue
        start = {int(t.id[k]): t.position(np.array([k]))[0] for k in t.live}
        for _ in range(20):
            sim.step(1.0)
        return float(np.mean([np.hypot(*t.wrap(t.position(np.array([k]))[0] - start[int(t.id[k])]))
                              for k in t.live if int(t.id[k]) in start]))
    assert crawl("4") < 0.4 * crawl("37")


def test_mitosis_clock_covers_the_documented_minute():
    assert 50.0 < DONE < 75.0
