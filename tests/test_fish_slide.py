"""The fish backend is a fixed slide: nothing moves, focus and chemistry are smooth,
and what a student counts is what the ground truth says."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from virtual_microscope.backends.fish import create_sim, setup_fish
from virtual_microscope.backends.fish import optics
from virtual_microscope.backends.fish.culture import SHAPE_PPU
from virtual_microscope.backends.fish.probes import MRNA, NASCENT

RED, GREEN = 3, 4


@pytest.fixture(scope="module")
def sim():
    return create_sim(seed=1)


def _aim(sim, mode, objective, x=256.0, y=256.0, z=0.0):
    sim.mode, sim.current_objectiv, sim.focal_plane = mode, objective, float(z)
    sim.camera_offset = np.array([x - 256.0, y - 256.0])
    sim._frames.clear()


def test_same_seed_same_slide():
    a, b, c = create_sim(n_cells=12, seed=5), create_sim(n_cells=12, seed=5), create_sim(n_cells=12, seed=6)
    for s in (a, b, c):
        _aim(s, RED, 20)
    assert np.array_equal(a.snap_frame(), b.snap_frame())
    assert a.get_fish_copy_numbers() == b.get_fish_copy_numbers()
    assert not np.array_equal(a._clean(RED), c._clean(RED))


@pytest.mark.parametrize("mode", [0, 1, 2, RED, GREEN])
def test_time_and_exposures_do_not_change_the_specimen(sim, mode):
    _aim(sim, mode, 40)
    before = sim._clean(mode).copy()
    for _ in range(3):
        sim.snap_frame()
    sim.step(30.0)
    sim._frames.clear()
    assert np.array_equal(before, sim._clean(mode))


@pytest.mark.parametrize("mode", [0, 1, 2, RED])
def test_world_has_no_seam(sim, mode):
    """One world width further on, the same place comes back; it wraps without an edge."""
    _aim(sim, mode, 40, x=3.0, y=500.0)
    here = sim._clean(mode).copy()
    _aim(sim, mode, 40, x=3.0 + sim.width, y=500.0 - sim.height)
    np.testing.assert_allclose(here, sim._clean(mode), atol=0.05)


def test_wash_and_probe_are_smooth_and_independent_of_dt():
    def run(dt):
        s = create_sim(n_cells=8, seed=2)
        out = []
        for label, seconds in (("wash", 24), ("buffer", 12), ("probe", 24)):
            s.state_devices["Fluidics"] = {"label": label}
            for _ in range(int(round(seconds / dt))):
                s.step(dt)
                out.append(s.occupancy)
        return np.array(out)

    fine, coarse = run(0.1), run(2.0)
    np.testing.assert_allclose(fine[19::20], coarse, atol=0.02)
    assert np.abs(np.diff(fine)).max() < 0.02          # no jump between frames
    assert fine[239] < 0.12 and fine[-1] > 0.9         # stripped, then hybridised again


def test_washed_slide_keeps_only_background():
    core, s = setup_fish(seed=7, realtime=False)
    core.setState("Objective", 2)
    core.setConfig("Channel", "fish-channel")
    full = core.snap().astype(float)
    core.setStateLabel("Fluidics", "wash")
    s.step(60.0)
    bare = core.snap().astype(float)
    assert np.percentile(bare, 99.8) < 0.5 * np.percentile(full, 99.8)
    assert np.median(bare) > 5.0                       # autofluorescence stays
    core.setConfig("Channel", "DAPI")
    assert core.snap().max() > 160                     # the wash leaves DNA stain alone


@pytest.mark.parametrize("objective", [20, 40, 100])
def test_defocus_spreads_light_instead_of_losing_it(objective):
    psf = optics.psf_table(objective, 0.58)
    one = np.array([256.0])

    def spot(dz):
        return optics.splat_points((512, 512), one, one, np.array([dz]), np.array([1.0]), psf)

    sharp, soft = spot(0.0), spot(2.5)
    assert soft.max() < 0.6 * sharp.max()
    assert abs(soft.sum() / sharp.sum() - 1) < 0.12


def test_focus_is_continuous(sim):
    """Each 0.1 µm step changes little; the way through the cell changes a lot."""
    frames = []
    for z in np.arange(-1.0, 3.01, 0.1):
        _aim(sim, RED, 100, z=z)
        frames.append(sim._clean(RED).copy())
    steps = [np.abs(b - a).mean() for a, b in zip(frames, frames[1:])]
    assert max(steps) < 4.0 * np.median(steps)
    assert np.abs(frames[-1] - frames[0]).mean() > 3.0 * np.median(steps)


def test_molecules_sit_where_they_belong(sim):
    lab = sim.get_label_image()
    for ch in (0, 1):
        sp = sim.hybrid.spots[ch]
        m = sp.kind == MRNA
        ix, iy = (sp.x[m] * SHAPE_PPU).astype(int) % lab.shape[1], (sp.y[m] * SHAPE_PPU).astype(int) % lab.shape[0]
        assert np.mean(lab[iy, ix] == sp.cell[m] + 1) > 0.93      # the rest lies in overlaps
        counted = np.bincount(sp.cell[m], minlength=sim.n_cells)
        assert counted.tolist() == [k.mrna[ch] for k in sim.hybrid.cells]
        for i, c in enumerate(sim.culture.cells):
            k = sp.of(i, NASCENT)
            if c.mitotic:
                assert len(k) == 0                                # chromatin is silent
            elif len(k):
                dx, dy = sim.culture.wrap(sp.x[k] - c.nucleus.x, sp.y[k] - c.nucleus.y)
                assert c.nucleus.rho(c.nucleus.x + dx, c.nucleus.y + dy).max() < 1.05


def test_reset_restores_the_slide_or_loads_another():
    s, other = create_sim(n_cells=8, seed=2), create_sim(n_cells=8, seed=9)
    fresh = s.get_fish_copy_numbers()
    s.state_devices["Fluidics"] = {"label": "wash"}
    s.step(20.0)
    s.reset()
    assert s.occupancy == 1.0 and s.get_fish_copy_numbers() == fresh
    s.reset(9)
    assert s.get_fish_copy_numbers() == other.get_fish_copy_numbers()
    _aim(s, RED, 20), _aim(other, RED, 20)
    assert np.array_equal(s._clean(RED), other._clean(RED))


def test_neighbours_and_masks_agree(sim):
    lab, graph = sim.get_label_image(), sim.get_neighbor_graph()
    assert set(np.unique(lab)) - {0} == set(range(1, sim.n_cells + 1))
    assert all(i in graph[j] for i in graph for j in graph[i])
    assert np.mean([len(v) for v in graph.values()]) > 1.5        # cells touch instead of floating apart
    for i, cell in enumerate(sim.get_ground_truth()["cells"]):
        shown = np.count_nonzero(lab == i + 1) / SHAPE_PPU ** 2
        assert 0.6 * cell["area"] < shown <= 1.02 * cell["area"]  # overlaps hide a part


def test_stage_and_focus_drift_move_the_view():
    s = create_sim(n_cells=8, seed=2)
    _aim(s, 0, 40)
    before = s._clean(0).copy()
    s.stage_drift_rate, s.z_drift_rate = 0.5, 0.02
    s.fast_forward(10.0)
    assert s.get_stage_drift()[0] == pytest.approx(5.0) and s.get_z_drift() == pytest.approx(0.2)
    s.focal_plane = s.tissue_z                                     # refocus: only the shift is left
    np.testing.assert_allclose(s._clean(0)[100:400, 100:400], before[100:400, 120:420], atol=0.3)


def test_deleted_gene_is_a_true_negative():
    gt = create_sim(seed=3, deleted_fraction=0.6).get_fish_copy_numbers()["per_cell"]
    lost = [p for p in gt if p["copy_number"] == 0]
    assert lost and all(p["n_mrna"] == 0 and p["n_spots"] == 0 for p in lost)


def test_student_can_count_spots(sim):
    """z-stack, maximum projection, difference of Gaussians, local maxima."""
    field, tiles = 128, range(4)
    world = np.zeros((2048, 2048), np.float32)
    for iy in tiles:
        for ix in tiles:
            top = 0
            for z in np.arange(-1.2, 4.3, 0.7):
                _aim(sim, RED, 40, (ix + 0.5) * field, (iy + 0.5) * field, z)
                top = np.maximum(top, sim.snap_frame().astype(np.float32))
            world[iy * 512:(iy + 1) * 512, ix * 512:(ix + 1) * 512] = top
    dog = ndi.gaussian_filter(world, 1.0, mode="wrap") - ndi.gaussian_filter(world, 2.2, mode="wrap")
    ys, xs = np.nonzero((dog == ndi.maximum_filter(dog, 3, mode="wrap")) & (dog > 12))
    owner = sim.get_label_image()[ys // 2, xs // 2]
    found = np.bincount(owner, minlength=sim.n_cells + 1)[1:]
    truth = np.array([p["n_mrna"] for p in sim.get_fish_copy_numbers()["per_cell"]])
    assert np.corrcoef(found, truth)[0, 1] > 0.95
    assert 0.7 < found.sum() / truth.sum() < 1.3
