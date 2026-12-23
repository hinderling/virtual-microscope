"""The agar plate: growth is smooth, colonies compete and never interpenetrate, truth matches the picture."""
import numpy as np
import pytest

from virtual_microscope.backends.colony_counter import create_sim
from virtual_microscope.backends.colony_counter.growth import SS
from virtual_microscope.backends.colony_counter.sim import ColonySim


def _photo(sim, mode=0):
    sim.mode = mode
    return sim.snap_frame().astype(np.float32)


def test_same_seed_same_plate_and_photos_do_not_advance_time():
    a, b = create_sim(seed=5), create_sim(seed=5)
    a.step(12.0)
    b.step(12.0)
    np.testing.assert_array_equal(a._scene(0), b._scene(0))
    before = a.get_ground_truth()
    for mode in (0, 1, 2):
        _photo(a, mode)
    assert a.get_ground_truth() == before


def test_growth_does_not_depend_on_the_time_step():
    a, b = create_sim(seed=5), create_sim(seed=5)
    for _ in range(12):
        a.step(1.0)
    for _ in range(120):
        b.step(0.1)
    np.testing.assert_allclose(a.plate.radii(a.incubation_h), b.plate.radii(b.incubation_h), atol=1e-6)
    np.testing.assert_allclose(a._scene(0), b._scene(0), atol=0.05)


@pytest.mark.parametrize("kw,mode", [({"staining": "blue-white"}, 0), ({"staining": "gfp"}, 2),
                                     ({"plate_type": "streak"}, 0)])
def test_nothing_pops(kw, mode):
    """At the live tick (0.1 s) no camera pixel may change visibly from one frame to the next."""
    sim = create_sim(seed=7, **kw)
    for warm in (0.0, 25.0, 60.0):
        sim.step(warm)
        prev = np.clip(sim._scene(mode), 0, 255)               # what the 8-bit camera can show
        for _ in range(12):
            sim.step(0.1)
            now = np.clip(sim._scene(mode), 0, 255)
            change = np.abs(now - prev)
            assert change.max() < 14.0 and change.mean() < 0.1
            prev = now


def test_first_minute_shows_growth_contact_and_colour():
    sim = create_sim(seed=5, staining="blue-white")
    first = sim.get_ground_truth()
    blue = [c for c in first["colony_positions"] if c["is_blue"] and c["radius"] > 2.0]
    at = tuple(np.array([[int(c["y"]), int(c["x"])] for c in blue]).T)
    red0 = sim._scene(0)[at][:, 0].mean()
    sim.step(60.0)
    last = sim.get_ground_truth()
    assert last["mean_colony_radius"] > 1.8 * first["mean_colony_radius"]
    assert sim._scene(0)[at][:, 0].mean() < red0 - 50          # indigo swallows red light, later than the colony itself
    assert first["n_colonies"] > 100


def test_colonies_share_borders_but_never_overlap():
    sim = create_sim(seed=3)
    t = 60.0
    covered = (sim.plate.arrival < t).sum() / SS ** 2
    summed = (np.pi * sim.plate.radii(t) ** 2).sum()
    assert abs(summed - covered) / covered < 0.08
    # and there really are contacts: neighbouring points owned by different colonies
    own = np.where(sim.plate.arrival < t, sim.plate.owner, -1)
    a, b = own[:, 1:], own[:, :-1]
    assert ((a != b) & (a >= 0) & (b >= 0)).sum() > 200


def test_surface_is_continuous_across_contacts():
    sim = create_sim(seed=3)
    sim.step(60.0)
    sim._scene(0)
    own, z = sim.plate.owner, sim._z
    contact = (own[:, 1:] != own[:, :-1]) & (z[:, 1:] > 0.3) & (z[:, :-1] > 0.3)
    assert contact.sum() > 100
    assert np.percentile(np.abs(z[:, 1:] - z[:, :-1])[contact], 99) < 0.6


def test_crowding_keeps_colonies_small():
    lonely, crowded = create_sim(n_colonies=25, seed=2), create_sim(n_colonies=700, seed=2)
    assert np.median(lonely.plate.radii(48.0)) > 1.4 * np.median(crowded.plate.radii(48.0))


def test_satellites_have_lost_the_plasmid_and_mould_is_not_counted():
    sim = create_sim(seed=8, staining="blue-white", satellite_fraction=0.2)
    assert sim._sat.sum() > 5
    assert not sim._blue[sim._sat].any()
    mouldy = next(s for s in (create_sim(seed=k) for k in range(7, 30)) if s._mould.any())
    mouldy.step(200.0)
    truth = mouldy.get_ground_truth()
    assert truth["n_contaminants"] == 1
    i = int(np.nonzero(mouldy._mould)[0][0])
    where = np.array([[c["x"], c["y"]] for c in truth["colony_positions"]])
    here = np.array([mouldy.x[i] + mouldy.cx, mouldy.y[i] + mouldy.cy])
    assert np.hypot(*(where - here).T).min() > 2.0


@pytest.mark.parametrize("staining", [None, "blue-white"])
def test_every_colony_in_the_truth_can_be_seen(staining):
    sim = create_sim(seed=4, staining=staining, dynamic=False)
    img = sim._scene(0)
    empty = create_sim(seed=4, staining=staining, dynamic=False, n_colonies=0)._scene(0)
    diff = np.abs(img - empty).max(axis=2)
    truth = sim.get_ground_truth()
    assert truth["n_colonies"] > 180
    seen = [diff[int(c["y"]), int(c["x"])] for c in truth["colony_positions"]]
    assert np.mean(np.array(seen) > 15) > 0.98
    assert truth["n_blue"] == sum(c["is_blue"] for c in truth["colony_positions"])


def test_blue_filter_separates_white_and_blue_colonies():
    sim = create_sim(seed=4, staining="blue-white", dynamic=False)
    img = sim._scene(1)[..., 2]
    big = [c for c in sim.get_ground_truth()["colony_positions"] if c["radius"] > 4]
    val = {b: np.array([img[int(c["y"]), int(c["x"])] for c in big if c["is_blue"] == b]) for b in (True, False)}
    assert np.percentile(val[False], 5) > np.percentile(val[True], 95) + 20


def test_zone_of_inhibition_has_the_stated_diameter():
    disc = {"x": 256, "y": 256, "radius": 60, "antibiotic": "AMP"}
    sim = create_sim(seed=1, plate_type="lawn", zone_discs=[disc], dynamic=False)
    sim._scene(0)
    clear = sim._lawn < 0.5 * np.median(sim._lawn[sim._lawn > 0.3])
    yy, xx = np.mgrid[:512, :512]
    near = np.hypot(yy - 256, xx - 256) < 120
    measured = 2 * np.sqrt((clear & near).sum() / np.pi)
    assert measured == pytest.approx(sim.get_ground_truth()["zones_of_inhibition"][0]["zone_diameter"], rel=0.06)


@pytest.mark.parametrize("kw", [{"n_colonies": 0}, {"n_colonies": 1}, {"plate_type": "lawn"},
                                {"distribution": "clustered"}, {"distribution": "regular"},
                                {"colony_size_range": (1, 4)}, {"colony_size_range": (6, 30), "max_colony_radius": 40},
                                {"zone_discs": [{"x": 150, "y": 200, "radius": 50}]},
                                {"distribution": "regular", "n_colonies": 2000}])
def test_unusual_plates_render(kw):
    sim = create_sim(seed=1, staining="xgal", **kw)
    sim.step(30.0)
    for mode in (0, 1, 2):
        img = _photo(sim, mode)
        assert img.shape == (512, 512, 3) and img.std() > 2
    sim.get_ground_truth()
    sim.get_growth_data()


def test_small_dish():
    sim = ColonySim(n_colonies=60, plate_diameter=300, seed=1)
    assert np.hypot(sim.x, sim.y).max() < 150
    assert _photo(sim).shape == (512, 512, 3)


def test_finished_plate_stays_finished():
    sim = create_sim(seed=1, dynamic=False)
    a = sim._scene(0).copy()
    sim.step(50.0)
    np.testing.assert_array_equal(a, sim._scene(0))
    assert sim.continuous is False and create_sim(seed=1).continuous is True
