"""Biology and continuity of the epithelial sheet in the wound_healing backend."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np
import pytest

from virtual_microscope.backends.wound_healing import create_sim

CHANNELS = {0: ("Open", "WHITE"), 1: ("SCFP2(434/474)", "UV"), 2: ("mScarlet3(569/592)", "GREEN")}


def _snap(sim, mode: int, objective: int = 10) -> np.ndarray:
    filt, led = CHANNELS[mode]
    sim.state_devices.update({
        "Filter Wheel": {"label": filt}, "LED": {"label": led}, "Objective": {"label": f"{objective}x"}})
    return sim.snap_frame(exposure=50.0 if mode == 0 else 100.0).astype(np.float32)


def _disc(cx: float, cy: float, r: float) -> np.ndarray:
    y, x = np.mgrid[:512, :512]
    return (np.hypot(x - cx, y - cy) < r).astype(np.uint8)


def _closing_curve(dt: float, steps: int = 60, **kw) -> np.ndarray:
    sim = create_sim(**{"n_cells": 180, "seed": 1, **kw})
    area = [sim.get_wound_area()]
    for _ in range(steps):
        for _ in range(round(1.0 / dt)):
            sim.step(dt=dt)
        area.append(sim.get_wound_area())
    return np.array(area)


def test_wound_recoils_then_closes_without_jumps():
    """A cut first gapes, then shrinks steadily; coverage never jumps."""
    area = _closing_curve(1.0, 150, seed=3)
    start = area[0]
    assert area[1:6].max() >= start                     # recoil of the wounded edge
    assert area[1:6].max() < 1.10 * start
    assert area[12] > 0.75 * start                      # lag before spreading
    assert area[40] < 0.70 * start
    assert area[-1] == 0.0
    assert np.abs(np.diff(area)).max() < 0.05 * start
    assert np.diff(area[10:]).max() < 0.01 * start      # no reopening


def test_closure_does_not_depend_on_the_time_step():
    fine = np.mean([_closing_curve(0.25, seed=s) for s in (1, 2, 3)], axis=0)
    coarse = np.mean([_closing_curve(1.0, seed=s) for s in (1, 2, 3)], axis=0)
    assert np.abs(fine - coarse).max() < 0.08 * fine[0]


def test_motility_sets_the_closure_rate():
    slow, normal, fast = (_closing_curve(1.0, 40, migration_speed=v)[-1] for v in (0.7, 2.4, 4.8))
    assert slow > 1.3 * normal > 1.3 * fast


def test_cells_move_smoothly_and_never_pop_in():
    """Tracks have no jumps; new cells arise next to their mother or enter from outside."""
    sim = create_sim(n_cells=180, seed=4)
    for _ in range(140):
        n = sim.n_cells
        before, alive = sim.centers[:n].copy(), sim.alive[:n].copy()
        sim.step(dt=1.0)
        both = alive & sim.alive[:n]
        assert np.hypot(*(sim.centers[:n] - before)[both].T).max() < 3.0
        for x, y in sim.centers[n: sim.n_cells]:
            rim = min(x, y, sim.width - x, sim.height - y)
            mother = np.hypot(before[alive, 0] - x, before[alive, 1] - y).min()
            assert rim < 12.0 or mother < 4.0


@pytest.mark.parametrize("dt", [1.0, 0.25])
@pytest.mark.parametrize("n_cells, seed, laser", [(240, 5, False), (240, 3, False), (180, 6, True)])
def test_bodies_speed_up_and_slow_down_gradually(n_cells, seed, laser, dt):
    """No cell in view starts or stops at once, also not when the gap has closed under it."""
    sim = create_sim(n_cells=n_cells, seed=seed)
    if laser:                                           # cut a second wound into the healed sheet
        while sim.get_wound_area() > 0.0:
            sim.step(dt=1.0)
        for _ in range(25):
            sim.step(dt=1.0)
        sim.ablate_mask(_disc(256.0, 256.0, 54.0))
    velocity = np.zeros((0, 2))
    known = np.zeros(0, bool)
    closed = 0.0
    while closed < 15.0:
        n = sim.n_cells
        before, alive = sim.centers[:n].copy(), sim.alive[:n].copy()
        sim.step(dt=dt)
        both = alive & sim.alive[:n] & (before > 0.0).all(1) & (before < (sim.width, sim.height)).all(1)
        now = (sim.centers[:n] - before) / dt
        assert np.hypot(*now[both].T).max() < 2.5       # bodies do not outrun the front
        same = known & both[: len(known)]
        assert np.hypot(*(now[: len(known)] - velocity)[same].T).max(initial=0.0) < 0.9
        velocity, known = now, both
        closed += dt * (sim.get_wound_area() == 0.0)


def test_front_pulls_the_sheet_forward():
    """The lamellipodium leads, its cell follows, and speed decays into the sheet."""
    sim = create_sim(n_cells=180, seed=2)
    for _ in range(12):
        sim.step(dt=1.0)
    n = sim.n_cells
    x0, alive = sim.centers[:n, 0].copy(), sim.alive[:n].copy()
    area0 = sim.get_wound_area()
    for _ in range(28):
        sim.step(dt=1.0)
    ok = alive & sim.alive[:n]
    inward = np.where(x0 < 256, 1.0, -1.0) * (sim.centers[:n, 0] - x0)
    depth = np.abs(x0 - 256)
    front = ok & (depth < np.quantile(depth[ok], 0.15))
    deep = ok & (depth > np.quantile(depth[ok], 0.75))
    assert inward[front].mean() > 4.0
    assert inward[front].mean() > 2.5 * abs(inward[deep].mean())
    edge_advance = (area0 - sim.get_wound_area()) / (2.0 * sim.height)
    assert edge_advance > inward[front].mean()


def test_leaders_pull_fingers_out_of_a_wide_front():
    """In a wide gap some leaders with their followers get cell lengths ahead of the rest."""
    lead = []
    for seed in (1, 2, 3):
        sim = create_sim(n_cells=240, seed=seed, wound_width=250)
        for _ in range(70):
            sim.step(dt=1.0)
        sheet = sim._sheet
        covered = sheet.S[sheet._world_slices()] > 0.5
        half = covered.shape[1] // 2
        for side in (covered[:, :half], covered[:, half:][:, ::-1]):
            front = 2.0 * np.cumprod(side, axis=1).sum(axis=1)      # grid nodes are 2 px apart
            lead.append((front.max() - np.median(front)) / sheet.r_mean)
        assert (sheet.train > 0.5).any()
    assert np.mean(lead) > 1.5


def test_ecadherin_sits_between_cells_but_not_on_the_free_edge():
    sim = create_sim(n_cells=180, seed=6)
    for _ in range(25):
        sim.step(dt=1.0)
    scene = sim._scene()
    covered = scene.covered()
    depth = cv2.distanceTransform((covered > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    signal = scene.junctions()
    deep, margin = signal[depth > 40.0], signal[(depth > 0.0) & (depth < 5.0)]
    assert np.quantile(deep, 0.97) > 0.6
    assert np.quantile(margin, 0.97) < 0.25 * np.quantile(deep, 0.97)      # only the dim cytoplasmic pool
    assert signal[covered == 0.0].max() == 0.0


def test_new_junctions_mature_gradually_after_the_fronts_meet():
    sim = create_sim(n_cells=180, seed=8, confluent=True)
    sim.apply_slm_mask(_disc(256, 256, 30))
    region = _disc(256, 256, 14).astype(bool)[::2, ::2]     # the sheet grid has 2 px nodes
    sheet = sim._sheet
    signal = []
    while sim.wound_region is not None:
        sim.step(dt=1.0)
        assert sim._time < 200
    for _ in range(70):
        signal.append(float(sheet.mature[sheet._world_slices()][region].mean()))
        sim.step(dt=1.0)
    signal = np.array(signal)
    assert signal[0] < 0.35 and signal[-1] > 0.85
    assert np.abs(np.diff(signal)).max() < 0.10


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_consecutive_frames_change_gently(mode):
    """Small time steps give small image changes, also while fronts merge and cells divide."""
    sim = create_sim(n_cells=180, seed=5)
    for _ in range(62):
        sim.step(dt=1.0)
    last = _snap(sim, mode)
    change = []
    for _ in range(24):
        sim.step(dt=0.25)
        now = _snap(sim, mode)
        change.append(np.abs(now - last).mean())
        last = now
    assert max(change) < 2.0 * np.median(change) + 0.3


def test_rendering_does_not_advance_the_sample():
    a, b = (create_sim(n_cells=150, seed=7) for _ in range(2))
    for _ in range(3):
        for sim in (a, b):
            sim.step(dt=1.0)
        for mode in CHANNELS:
            for objective in (10, 20, 40):
                _snap(b, mode, objective)
    assert np.array_equal(a.centers, b.centers)
    assert np.array_equal(a._sheet.phi, b._sheet.phi)
    assert a._churn.time == b._churn.time
    assert np.array_equal(a._dish.x, b._dish.x)
    assert [d["x"] for d in a._wound_sparse_debris] == [d["x"] for d in b._wound_sparse_debris]


def test_reset_restores_the_fresh_scratch():
    sim = create_sim(n_cells=180, seed=9)
    centers, alive, area = sim.centers.copy(), sim.alive.copy(), sim.get_wound_area()
    for _ in range(60):
        sim.step(dt=1.0)
    assert sim.get_wound_area() < area
    sim.reset_sample()
    assert np.array_equal(sim.alive, alive)
    assert np.allclose(sim.centers[alive], centers[alive])
    assert sim.get_wound_area() == area


def test_density_is_restored_by_division_not_by_insertion():
    sim = create_sim(n_cells=180, seed=3)
    wounded = int(sim.alive[: sim.n_cells].sum())
    for _ in range(400):
        sim.step(dt=1.0)
    now = int(sim.alive[: sim.n_cells].sum())
    assert wounded < now < 1.2 * 180


def _nuclei(sim) -> tuple[np.ndarray, np.ndarray]:
    """Slots and nuclear radii of flat living cells inside the field of view."""
    s = sim._sheet
    ids = np.flatnonzero(s.alive & (s.leave < 0.0) & (s.mit < 0.0) & (s.age > 60.0) & (s.x > 0) & (s.x < 512) & (s.y > 0) & (s.y < 512))
    return ids, s.r0[ids] * np.sqrt(s.nuc_axes[ids].prod(1))


def test_cells_deform_against_each_other_instead_of_overlapping():
    """Confluent cells tile the plane; nuclei keep clear of each other also where the sheet is dragged."""
    sim = create_sim(n_cells=180, seed=11)
    sheet = sim._sheet
    rows, cols = sheet._world_slices()
    for _ in range(6):
        for _ in range(20):
            sim.step(dt=1.0)
        S = sheet.S[rows, cols]
        inner = cv2.erode((S > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        assert np.quantile(S[inner], 0.005) > 0.70 and np.quantile(S[inner], 0.995) < 1.25
        ids, r = _nuclei(sim)
        d = np.hypot(sheet.x[ids, None] - sheet.x[ids], sheet.y[ids, None] - sheet.y[ids]) + 1e3 * np.eye(len(ids))
        assert np.mean((d < 0.75 * (r[:, None] + r)).any(1)) < 0.03


@pytest.mark.parametrize("dt", [1.0, 0.25])
def test_outlines_change_gradually(dt):
    """No patch of substrate is covered or bared at once, also while cells round up, split and are squeezed out."""
    sim = create_sim(n_cells=180, seed=13)
    sheet = sim._sheet
    window = sheet._world_slices()
    for _ in range(round(90 / dt)):
        before = np.minimum(sheet.S[window], 1.0)
        area, alive = sheet.area.copy(), sheet.alive & (sheet.mit < 0.0)
        sim.step(dt=dt)
        k = np.flatnonzero(alive & sheet.alive[: len(alive)] & (area > 100.0))
        k = k[(sheet.x[k] > 0) & (sheet.x[k] < 512) & (sheet.y[k] > 0) & (sheet.y[k] < 512)]
        assert np.abs(sheet.area[k] / area[k] - 1.0).max() < 0.20
        # A border moves less than two grid nodes per step
        assert np.abs(np.minimum(sheet.S[window], 1.0) - before).max() < 0.95 * max(dt, 0.5)


def test_mitoses_are_seen_from_the_start_and_go_on():
    """Someone who opens the sample sees dividing cells at once, during closure and long after it."""
    sim = create_sim(n_cells=180, seed=14)
    sheet = sim._sheet

    def _round():
        inside = (sheet.x > 0) & (sheet.x < 512) & (sheet.y > 0) & (sheet.y < 512)
        return int((sheet.alive & inside & (sheet.rounding() > 0.5)).sum())
    seen = [_round()]
    for _ in range(300):
        sim.step(dt=1.0)
        seen.append(_round())
    seen = np.array(seen)
    assert seen[:30].max() >= 2
    assert all(part.mean() > 0.5 for part in np.array_split(seen, 6))
    assert seen.max() < 0.12 * 180                      # but never a synchronous burst


def test_daughters_share_the_mother_and_separate_smoothly():
    sim = create_sim(n_cells=180, seed=15, confluent=True)
    sheet = sim._sheet
    pair, gap = None, []
    for _ in range(120):
        sim.step(dt=0.5)
        if pair is None:
            new = np.flatnonzero(sheet.alive & (sheet.sister >= 0) & (sheet.since < 0.6))
            if len(new) == 0:
                continue
            i = int(new[0])
            pair = (i, int(sheet.sister[i]))
        i, j = pair
        if sheet.since[i] < 30.0:
            assert 0.6 < sheet.area[i] / sheet.area[j] < 1.0 / 0.6
            gap.append(float(np.hypot(sheet.x[i] - sheet.x[j], sheet.y[i] - sheet.y[j])))
    gap = np.array(gap)
    assert gap[0] < 4.0 and gap[-1] > 12.0
    assert np.abs(np.diff(gap)).max() < 1.8


def test_squeezed_cells_leave_as_floating_corpses():
    """A dying cell shrinks, is replaced by a refractile ball in the same place and then drifts away."""
    sim = create_sim(n_cells=180, seed=16, confluent=True)
    sheet = sim._sheet
    middle = np.hypot(sheet.x - 256, sheet.y - 256) + 1e6 * ~sheet.alive
    c = int(np.argmin(middle))
    sheet.leave[c] = 0.0
    area, gone = sheet.area[c], False
    track = []
    for _ in range(80):
        sim.step(dt=1.0)
        body = [d for d in sim._wound_sparse_debris if d["source"] == "shed" and np.hypot(d["x"] - 256, d["y"] - 256) < 60]
        track += [(d["x"], d["y"], d["alpha"], d["z_float"]) for d in body[:1]]
        gone |= not sheet.alive[c]
        if not gone:
            assert sheet.area[c] < 1.10 * area
            area = sheet.area[c]
    x, y, alpha, z = np.array(track).T
    assert gone and area < 40.0
    assert np.hypot(np.diff(x), np.diff(y)).max() < 2.0
    assert np.abs(np.diff(alpha)).max() < 0.15 and alpha.max() > 0.9
    assert z[-1] > z[0] + 3.0
    assert sim._sheet.S[sheet._world_slices()][100:156, 100:156].min() > 0.4        # the gap has closed under it


def test_scratch_marks_stay_put_while_cells_crawl_over_them():
    sim = create_sim(n_cells=180, seed=17)
    grooves = sim._dish.across.copy()
    assert len(grooves) >= 3 and np.abs(grooves - 256.0).max() < 90.0
    for _ in range(40):
        sim.step(dt=1.0)
    assert np.array_equal(sim._dish.across, grooves)
    other = create_sim(n_cells=180, seed=17, confluent=True)
    assert len(other._dish.across) == 0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_nuclei_can_be_segmented_and_match_the_ground_truth(seed):
    """A plain Otsu threshold on DAPI finds nearly every nucleus where the ground truth says."""
    sim = create_sim(n_cells=180, seed=seed)
    for _ in range(20):
        sim.step(dt=1.0)
    img = cv2.GaussianBlur(_snap(sim, 1).astype(np.uint8), (0, 0), 1.0)
    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, spots = cv2.connectedComponentsWithStats(mask)
    spots = spots[1:][stats[1:, cv2.CC_STAT_AREA] > 25]
    n = sim.n_cells
    truth = sim.centers[:n][sim.alive[:n]]
    truth = truth[((truth > 10) & (truth < 502)).all(1)]
    d = np.hypot(truth[:, None, 0] - spots[None, :, 0], truth[:, None, 1] - spots[None, :, 1]).min(1)
    assert (d < 9.0).mean() > 0.93
    assert abs(len(spots) - len(truth)) < 0.22 * len(truth)


@pytest.mark.parametrize("objective", [10, 20, 40, 100])
def test_images_have_no_holes(objective):
    """Phase contrast never clips to black patches, whatever debris is in view."""
    for seed in (3, 4):
        sim = create_sim(n_cells=180, seed=seed)
        for _ in range(3):
            assert _snap(sim, 0, objective).min() > 5.0
            for _ in range(12):
                sim.step(dt=1.0)


def test_a_long_unobserved_period_gives_the_same_picture_as_watching_it():
    """Skipping time closes the wound as far, keeps cells apart and lineages traceable."""
    for lag in (45.0, 120.0):
        watched, skipped = (create_sim(n_cells=180, seed=3) for _ in range(2))
        start = watched.get_wound_area()
        for _ in range(int(lag)):
            watched.step(dt=1.0)
        n = skipped.n_cells
        skipped.fast_forward(lag)
        assert abs(watched.get_wound_area() - skipped.get_wound_area()) < 0.2 * start
        a, b = (int(s.alive[: s.n_cells].sum()) for s in (watched, skipped))
        assert abs(a - b) < 0.12 * a
        assert skipped.alive[:n].sum() > 0.9 * watched.alive[:n].sum()
        S = skipped._sheet.S[skipped._sheet._world_slices()]
        assert np.quantile(S, 0.995) < 1.3
        assert skipped._time == watched._time


def test_wound_can_be_segmented_in_phase_contrast():
    """The usual exercise works in spite of debris and residue: the gap is where local texture is weak."""
    def _blur(im, sigma):
        return cv2.GaussianBlur(im, (0, 0), sigma)

    scores = []
    for seed in (18, 3, 9):
        sim = create_sim(n_cells=180, seed=seed)
        for _ in range(20):
            sim.step(dt=1.0)
        image = _snap(sim, 0)
        sheet = sim._sheet
        bare = (sheet.S[sheet._world_slices()] < 0.5).astype(np.uint8)
        bare = cv2.resize(bare, image.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        detail = image - _blur(image, 30)
        texture = np.sqrt(np.maximum(_blur(detail ** 2, 5) - _blur(detail, 5) ** 2, 0.0))
        texture = _blur(np.minimum(texture, np.quantile(texture, 0.97)), 4)
        best = 0.0
        for limit in np.quantile(texture, np.linspace(0.05, 0.5, 19)):
            _, labels, stats, _ = cv2.connectedComponentsWithStats((texture < limit).astype(np.uint8))
            gap = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            best = max(best, (gap & bare).sum() / (gap | bare).sum())
        scores.append(best)
    assert np.mean(scores) > 0.7 and min(scores) > 0.55, scores
