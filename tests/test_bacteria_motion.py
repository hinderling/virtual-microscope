"""Bacteria move smoothly: no jitter in colonies, no snapping, no popping."""

import numpy as np
import pytest

from virtual_microscope.backends import bacteria


def _colony(seed=0, growth_steps=70):
    sim = bacteria.create_sim(n_cells=30, seed=seed)
    sim.auto_step = False
    c = 256.0
    sim.seed_microcolonies(
        centers=[(c - 9, c - 7), (c + 13, c + 9), (c - 14, c + 15), (c + 15, c - 15)],
        growth_steps=growth_steps,
    )
    sim.state_devices["Temperature"] = {"label": "37.0"}
    return sim


def _phase_image(sim):
    """Noise-free 100x phase image."""
    sim.current_objectiv = 100
    return sim._render_viewport(0)


@pytest.mark.parametrize("dt", [0.05, 0.1, 0.35])
def test_colony_cells_do_not_jitter(dt):
    """Pushed cells slide along smooth paths instead of trembling about them."""
    sim = _colony()
    n = len(sim.x)
    path = []
    for _ in range(int(round(4.0 / dt))):
        path.append(np.c_[sim.x[:n], sim.y[:n]])
        sim.step(dt)
    path = np.array(path)
    steps = np.hypot(*np.diff(path, axis=0).transpose(2, 0, 1))
    # The stored position of a dividing cell passes to a daughter; leave those out
    whole = steps.max(axis=0) < 0.6
    assert whole.sum() > 15
    net = np.hypot(*(path[-1] - path[0]).T)
    straightness = np.median((net / steps.sum(axis=0))[whole])
    assert straightness > 0.75, f"cells tremble: net/path = {straightness:.2f}"


def test_division_is_invisible_when_it_happens():
    """The two daughters cover the mother exactly; no frame shows a jump."""
    sim = _colony(growth_steps=60)
    sim.division_timer[:6] = 0.3 + 0.35 * np.arange(6)       # six divisions in 2 s
    before = _phase_image(sim)
    quiet, dividing = [], []
    for _ in range(120):
        n = sim._total_divisions
        sim.step(0.02)
        now = _phase_image(sim)
        change = float(np.abs(now - before).max())
        (dividing if sim._total_divisions > n else quiet).append(change)
        before = now
    assert len(dividing) >= 5
    assert max(dividing) < max(2.0 * np.percentile(quiet, 95), 12.0)


def test_swimmers_turn_through_tumbles():
    """A tumble rotates the body; headings never snap, positions never leap."""
    sim = bacteria.create_sim(n_cells=60, seed=5)
    sim.auto_step = False
    dt = 0.02
    turns, moves, tumbled = [], [], np.zeros(60, bool)
    for _ in range(150):
        th, x, y = sim.theta.copy(), sim.x.copy(), sim.y.copy()
        sim.step(dt)
        if len(sim.x) != len(th):
            break
        inside = np.hypot(sim.x - x, sim.y - y) < 50.0     # not one that re-entered
        turns.append(np.abs(sim.theta - th)[inside].max())
        moves.append(np.hypot(sim.x - x, sim.y - y)[inside].max())
        tumbled[:len(th)] |= ~sim.is_running[:60]
    assert tumbled.sum() > 20
    assert max(moves) < 1.6 * sim.run_speed * dt
    assert max(turns) < 0.65


def test_swimming_does_not_depend_on_the_step():
    spread = []
    for dt in (0.1, 1.0):
        sim = bacteria.create_sim(n_cells=400, seed=8)
        sim.auto_step = False
        sim.width = sim.height = 100000                    # no edges
        sim.x[:] = sim.y[:] = 50000.0
        sim.division_timer[:] = 1e6
        for _ in range(int(round(12 / dt))):
            sim.step(dt)
        spread.append(np.sqrt(np.mean((sim.x - 50000) ** 2 + (sim.y - 50000) ** 2)))
    assert 0.8 < spread[0] / spread[1] < 1.25


def test_cells_are_only_removed_out_of_sight():
    for colony in (False, True):
        sim = _colony(growth_steps=130) if colony else bacteria.create_sim(n_cells=300, seed=2)
        sim.auto_step = False
        sim.state_devices["Temperature"] = {"label": "37.0"}
        removed = []
        original = sim._remove_cells

        def spy(keep, original=original, sim=sim, removed=removed):
            removed.extend(zip(sim.x[~keep], sim.y[~keep]))
            original(keep)

        sim._remove_cells = spy
        for _ in range(140):
            sim.step(0.5)
        assert removed
        inside = [(x, y) for x, y in removed if 0 < x < sim.width and 0 < y < sim.height]
        assert not inside


def test_cytoplasm_texture_travels_with_the_cell():
    """Moving a rod moves its interior pattern too, rather than sliding under it."""
    sim = bacteria.create_sim(n_cells=1, seed=4)
    sim.auto_step = False
    sim.x[:], sim.y[:], sim.theta[:] = 250.0, 256.0, 0.3
    sim.current_objectiv = 100
    a = sim._render_viewport(1)
    sim.x[:] += 5.0                                         # exactly 40 px at 100x
    b = sim._render_viewport(1)
    assert np.abs(a[:, 60:300] - b[:, 100:340]).max() < 0.5


def test_filaments_regain_normal_length_after_rewarming():
    sim = _colony(growth_steps=40)
    normal = sim._cell_lengths(slice(None)).max()
    sim.state_devices["Temperature"] = {"label": "4.0"}
    for _ in range(60):
        sim.step(1.0)
    long = sim._cell_lengths(slice(None)).max()
    assert long > 2.0 * normal
    sim.state_devices["Temperature"] = {"label": "37.0"}
    lengths = []
    for _ in range(200):
        total = sim._cell_lengths(slice(None)).sum()
        sim.step(0.2)
        lengths.append(sim._cell_lengths(slice(None)).sum() / total)
    assert min(lengths) > 0.97                              # no length is lost in divisions
    assert np.median(sim._cell_lengths(slice(None))) < 1.3 * normal
