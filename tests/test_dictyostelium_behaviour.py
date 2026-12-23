"""Behaviour of the crawling, signalling amoebae of the dictyostelium backend."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends.dictyostelium import amoebae as am
from virtual_microscope.backends.dictyostelium import create_sim
from virtual_microscope.pipeline.image_utils import fast_blur


def _advance(sim, seconds: float, dt: float) -> None:
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)


def _view(sim, mode: int, objective: int) -> np.ndarray:
    sim.mode = mode
    sim.current_objectiv = objective
    sim._dof = sim._dof_table[objective]
    sim.camera_offset = np.zeros(2)
    return sim.snap_frame()


def test_story_unfolds_within_a_minute():
    """Lawn → streams → mounds: most cells have gathered after one minute."""
    sim = create_sim(seed=0)
    assert sim.get_ground_truth()["n_mounds"] == 0

    def crowding() -> float:
        """Mean number of neighbours within 12 µm."""
        x, y = sim._cell_x, sim._cell_y
        return float(np.mean([np.sum(np.hypot(x - x[i], y - y[i]) < 12.0) for i in range(0, sim.n_cells, 5)]))

    before = crowding()
    _advance(sim, 60.0, 0.5)
    gt = sim.get_ground_truth()
    assert gt["n_mounds"] + gt["n_slugs"] >= 1
    assert gt["n_aggregated"] > 0.08 * sim.n_cells
    assert crowding() > 1.8 * before


def test_camp_waves_travel_outwards_from_the_pacemakers():
    """Cells far from a lone pacemaker fire later than cells next to it."""
    sim = create_sim(seed=3, n_pacemakers=1)
    x0, y0 = sim._cell_x[sim._pacemaker_indices[0]], sim._cell_y[sim._pacemaker_indices[0]]
    dist = np.hypot(sim._cell_x - x0, sim._cell_y - y0)
    fired_at = np.full(sim.n_cells, np.nan)
    for _ in range(80):
        sim.step(0.1)
        new = np.isnan(fired_at) & (sim.population.C[:, am.C_TSF] < 0.11)
        fired_at[new] = sim._time
    ok = ~np.isnan(fired_at) & (dist < 200.0)
    assert ok.sum() > 300, "the relay must reach most of the lawn"
    assert np.corrcoef(dist[ok], fired_at[ok])[0, 1] > 0.8


@pytest.mark.parametrize("start", [5.0, 45.0, 85.0])
def test_cells_never_jump(start):
    """Position, size and pseudopods change gradually in every phase."""
    sim = create_sim(seed=0)
    _advance(sim, start, 0.5)
    pop = sim.population
    for _ in range(60):
        beads, rad, track = pop.B.copy(), pop.C[:, am.C_RAD].copy(), pop.track.copy()
        pods, tips = pop.P[..., am.P_S].copy(), pop.P[..., :2].copy()
        sim.step(0.1)
        same = pop.track == track     # newcomers enter outside the field of view
        assert np.linalg.norm(pop.B - beads, axis=2)[same].max() < 1.5
        assert np.abs(pop.C[:, am.C_RAD] - rad)[same].max() < 0.15
        assert np.abs(pop.P[..., am.P_S] - pods)[same].max() < 0.4
        seen = same[:, None] & (pods > 0.05) & (pop.P[..., am.P_S] > 0.05)
        assert np.linalg.norm(pop.P[..., :2] - tips, axis=-1)[seen].max() < 1.5


def test_newcomers_enter_out_of_sight():
    """The field is refilled from outside the window, never inside it."""
    sim = create_sim(seed=0)
    pop, seen = sim.population, 0
    for _ in range(300):
        track = pop.track.copy()
        sim.step(0.5)
        new = np.flatnonzero(pop.track != track)
        seen += len(new)
        for i in new:
            x, y = pop.C[i, am.C_CX], pop.C[i, am.C_CY]
            assert min(x, y, sim.width - x, sim.height - y) < -6.0
    assert seen > 20


def test_step_size_does_not_change_the_biology():
    """dt = 0.1 and dt = 1 give the same sample at the same time."""
    fine, coarse = create_sim(seed=5), create_sim(seed=5)
    _advance(fine, 20.0, 0.1)
    _advance(coarse, 20.0, 1.0)
    np.testing.assert_allclose(fine._cell_x, coarse._cell_x, atol=0.5)
    np.testing.assert_allclose(fine._cell_y, coarse._cell_y, atol=0.5)


def test_cells_push_each_other_apart():
    """Bodies are soft but solid, on the lawn and inside a mound."""
    sim = create_sim(seed=1)
    pop = sim.population
    for seconds in (10.0, 50.0):
        _advance(sim, seconds, 0.5)
        C = pop.C
        pos = C[:, [am.C_CX, am.C_CY, am.C_CZ]]
        d = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
        np.fill_diagonal(d, 1e9)
        touch = (C[:, None, am.C_RAD] + C[None, :, am.C_RAD])
        assert np.mean((d < 0.35 * touch).any(axis=1)) < 0.03


def test_cells_keep_their_volume():
    sim = create_sim(seed=2)
    _advance(sim, 25.0, 0.5)
    C, B = sim.population.C, sim.population.B
    length = np.linalg.norm(np.diff(B, axis=1), axis=2).sum(1)
    volume = C[:, am.C_RAD] ** 2 * (length + 4.0 / 3.0 * C[:, am.C_RAD])
    ratio = volume / (4.0 / 3.0 * C[:, am.C_R0] ** 3)
    assert 0.9 < np.median(ratio) < 1.1
    assert np.percentile(np.abs(ratio - 1.0), 95) < 0.3


def test_same_seed_same_sample_and_looking_changes_nothing():
    a, b = create_sim(seed=9), create_sim(seed=9)
    for i in range(20):
        a.step(0.5)
        b.step(0.5)
        if i % 4 == 0:
            for mode in (0, 1, 2):
                _view(b, mode, 20)
            b.get_label_image()
    np.testing.assert_array_equal(a.population.B, b.population.B)
    np.testing.assert_array_equal(a._camp, b._camp)


@pytest.mark.parametrize(("objective", "seconds"), [(10, 10.0), (20, 10.0), (40, 10.0), (10, 130.0), (20, 130.0)])
def test_label_image_matches_the_picture(objective, seconds):
    """A plain threshold finds the cells that the ground truth lists, also in mounds and slugs."""
    sim = create_sim(seed=0)
    _advance(sim, seconds, 0.5)
    img = _view(sim, 0, objective).astype(float)
    truth = sim.get_label_image() > 0
    found = img > 0.5 * (np.median(img[truth]) + np.median(img[~truth]))
    dice = 2.0 * np.sum(found & truth) / (found.sum() + truth.sum())
    assert dice > 0.85


def test_mounds_turn_into_slugs_in_one_continuous_change():
    """The surface of the tissue never moves more than a little per frame."""
    sim = create_sim(seed=0)
    sim.current_objectiv = 10
    _advance(sim, 70.0, 0.5)
    window = sim._viewport_bounds(clamp=True)
    before, slugs = None, 0
    for _ in range(500):
        height, skin = sim._renderer._tissue(sim, window)
        # A sharp edge that creeps on by 0.3 µm changes single pixels a lot; a pop
        # changes a whole neighbourhood (by up to 1).
        area = fast_blur(skin, 2.0)
        if before is not None:
            assert np.abs(height - before[0]).max() < 2.0       # µm in 0.1 s
            assert np.abs(area - before[1]).max() < 0.25
        before = height, area
        sim.step(0.1)
        slugs = max(slugs, sim.get_ground_truth()["n_slugs"])
    assert slugs >= 2


def test_slugs_come_in_all_sizes_and_some_mounds_stay():
    volumes, resting = [], 0
    for seed in (1, 2):
        sim, seen = create_sim(seed=seed), {}
        for _ in range(340):
            sim.step(0.5)
            for a in sim.population.aggregates.values():
                if a.phase == "slug":
                    seen[a.uid] = a.half_width ** 2 * a.length
        volumes += list(seen.values())
        resting += sum(a.phase == "mound" and a.stays for a in sim.population.aggregates.values())
    assert max(volumes) > 4.0 * min(volumes)
    assert resting >= 1


def test_slug_follows_its_tip_and_bends_gently():
    """The body lies on the way of the tip and never curls tighter than it is thick."""
    sim = create_sim(seed=0)
    _advance(sim, 150.0, 0.5)
    slugs = [a for a in sim.population.aggregates.values() if a.phase == "slug" and a.time > 25.0]
    assert slugs
    for a in slugs:
        way = a.path[: a.n_path]
        x, y, radius, q = sim.population.slug_body(a).T
        gap = np.hypot(x[:, None] - way[None, :, 0], y[:, None] - way[None, :, 1]).min(1)
        assert gap.max() < 1.0
        assert radius[q < 0.03].max() < 0.6 * radius.max()      # tapered tip
        heading = np.unwrap(np.arctan2(np.diff(way[:, 1]), np.diff(way[:, 0])))
        bend = np.abs(heading[10:] - heading[:-10]) / (way[11:, 2] - way[1:-10, 2])
        assert bend.max() < 1.0 / (2.5 * a.half_width)


def test_blue_light_makes_lit_cells_signal_and_attracts_the_others():
    """bPAC: the lit spot fires first and becomes an aggregation centre."""
    sim = create_sim(seed=4, n_pacemakers=1, pulse_period=1000)
    yy, xx = np.mgrid[:512, :512]
    spot = np.hypot(xx - 150, yy - 150)
    mask = (spot < 40).astype(np.uint8) * 255
    sim._handle_mask(mask)
    _advance(sim, 1.0, 0.1)
    d = np.hypot(sim._cell_x - 150, sim._cell_y - 150)
    sensor = sim.population.C[:, am.C_CAMP]
    alive = sim.population.C[:, am.C_DEAD] < 0.5
    assert sensor[(d < 35) & alive].mean() > 5.0 * sensor[d > 120].mean() + 0.2
    near = np.sum(d < 60)
    _advance(sim, 30.0, 0.5)
    assert np.sum(np.hypot(sim._cell_x - 150, sim._cell_y - 150) < 60) > 1.4 * near


def test_cold_slows_the_cells_down_gradually():
    """A temperature step takes effect over seconds, not within one frame."""
    sim = create_sim(seed=6)
    _advance(sim, 5.0, 0.5)
    warm = sim._rate
    sim._temperature = 10.0
    sim.step(0.1)
    assert sim._rate > 0.9 * warm
    _advance(sim, 10.0, 0.5)
    assert sim._rate < 0.5 * warm


def test_reset_while_the_clock_is_running():
    """The realtime engine steps in another thread; Reset must still start at t = 0."""
    import threading

    sim = create_sim(seed=0)
    stop = threading.Event()

    def clock():
        while not stop.wait(0.05):
            sim.step(0.1)

    ticking = threading.Thread(target=clock, daemon=True)
    ticking.start()
    try:
        for _ in range(4):
            sim.reset_sample()
            assert sim._time < 0.15 and sim._camp.shape == sim.population._spare.shape
            assert sim._expr_gfp.shape == (sim.n_cells,)
    finally:
        stop.set()
        ticking.join(timeout=5)
    assert not ticking.is_alive()


def test_freshly_filled_well_looks_like_a_lawn():
    """Cells moved into a round well take their pseudopods with them."""
    from virtual_microscope.engine.wellplate import PlateSpec, WellPlateBridge

    plate = PlateSpec(name="micro-circle", rows=1, columns=1, well_spacing_um=(1000.0, 1000.0),
                      well_size_um=(600.0, 600.0), circular=True)
    sim = WellPlateBridge("dictyostelium", plate=plate, seed=13).get_well_sim("A1", catch_up=False)
    pop = sim.population
    reach = np.linalg.norm(pop.P[..., :2] - pop.B[:, :1, :2], axis=-1)[pop.P[..., am.P_S] > 0.02]
    assert reach.max() < 25.0
    _view(sim, 0, 10)
    assert 0.1 < np.mean(sim.get_label_image() > 0) < 0.6
