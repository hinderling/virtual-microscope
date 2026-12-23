"""Bacteria move smoothly and keep out of each other; pictures and ground truth agree."""

import cv2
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
    """A tumble swings the body round; directions never snap, positions never leap.

    Swimmers live in 3D: one that turns through the vertical flips its heading in the
    picture although the body itself turns smoothly, so the axis in space is compared.
    """
    sim = bacteria.create_sim(n_cells=60, seed=5, attached_fraction=0.0)
    sim.auto_step = False
    dt = 0.02
    turns, moves, tumbled = [], [], np.zeros(60, bool)

    def direction():
        d = sim._nodes[:, -1] - sim._nodes[:, 0]
        return d / np.linalg.norm(d, axis=1)[:, None]

    for _ in range(150):
        th, x, y = direction(), sim.x.copy(), sim.y.copy()
        sim.step(dt)
        if len(sim.x) != len(th):
            break
        inside = np.hypot(sim.x - x, sim.y - y) < 50.0     # not one that re-entered
        turns.append(np.arccos(np.clip((direction() * th).sum(axis=1), -1, 1))[inside].max())
        moves.append(np.hypot(sim.x - x, sim.y - y)[inside].max())
        tumbled[:len(th)] |= ~sim.is_running[:60]
    assert tumbled.sum() > 20
    assert max(moves) < 1.6 * sim.run_speed * dt
    assert max(turns) < 0.35


def test_swimming_does_not_depend_on_the_step():
    spread = []
    for dt in (0.1, 1.0):
        sim = bacteria.create_sim(n_cells=400, seed=8, attached_fraction=0.0)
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
    lamp = sim._renderer._dust((512, 512))[1]               # what is fixed to the picture ...
    sim._renderer._speck_glow[:] = sim._particles["glow"][:] = 0.0        # ... and to the glass
    a = sim._render_viewport(1) / lamp
    sim.x[:] += 5.0                                         # exactly 40 px at 100x
    b = sim._render_viewport(1) / lamp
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


# ── The sample as a whole ──

def _warm(seconds, dt=0.1, **kwargs):
    sim = bacteria.create_sim(**kwargs)
    sim.auto_step = False
    sim.state_devices["Temperature"] = {"label": "37.0"}
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)
    return sim


def _closest_approach(sim):
    """Distance between the axes of every pair of neighbours over the sum of their radii."""
    t = np.linspace(0.0, 1.0, 4, endpoint=False)[:, None, None]
    chain = sim._nodes[sim.alive]
    radius = 0.5 * sim._cell_widths(np.flatnonzero(sim.alive))
    points = np.concatenate([chain[:, :-1] * (1 - u) + chain[:, 1:] * u for u in t], axis=1)
    middle = chain.mean(axis=1)
    out = []
    for i in range(len(chain)):
        near = np.flatnonzero(np.linalg.norm(middle - middle[i], axis=1) < 7.0)
        for j in near[near > i]:
            d = np.linalg.norm(points[i][:, None] - points[j][None], axis=2).min()
            out.append(d / (radius[i] + radius[j]))
    return np.array(out)


@pytest.mark.parametrize("dt", [0.1, 1.0])
def test_cells_do_not_run_through_each_other(dt):
    """Colony cells, swimmers and cells in the second layer all keep their distance."""
    sim = _warm(40, dt=dt, seed=3)
    gap = _closest_approach(sim)
    touching = gap[gap < 1.15]
    assert len(touching) > 200                              # colonies really are in contact
    assert np.percentile(touching, 1) > 0.80
    assert gap.min() > 0.45                                 # not even briefly on top of each other


def test_growth_does_not_depend_on_the_step():
    length, reach = [], []
    for dt in (0.1, 1.0):
        sim = _colony(growth_steps=40)
        sim.chemostat_mode = False
        for _ in range(int(round(20 / dt))):
            sim.step(dt)
        length.append(sim._cell_lengths(slice(None)).sum())
        inside = (sim.colony_id >= 0) & (np.hypot(sim.x - 256, sim.y - 256) < 45)
        reach.append(np.sqrt(sim.x[inside].var() + sim.y[inside].var()))
    assert 0.9 < length[0] / length[1] < 1.1
    assert 0.9 < reach[0] / reach[1] < 1.1


def test_no_cell_leaps_when_it_lands_lets_go_or_dies():
    """Every cell can be followed: none moves further in a step than it can swim or drift."""
    sim = _warm(30, seed=6)
    sim.gfp_expression[:] = np.arange(len(sim.x))           # an inherited name tag
    dt = 0.05
    landed = left = 0
    for _ in range(400):
        tag, at, held = sim.gfp_expression.copy(), sim._nodes.copy(), sim.colony_id >= 0
        sim.step(dt)
        fastest = (1.6 * sim.run_speed * sim._speed_now + sim._perfusion) * dt + 0.25
        swing = 0.5 * (sim._cell_lengths(slice(None)) + 1.0) * 14.0 * dt    # a tumble turns the ends
        before = {t: k for k, t in enumerate(tag)}
        for k, t in enumerate(sim.gfp_expression):
            j = before[t]
            if np.count_nonzero(tag == t) > 1 or np.count_nonzero(sim.gfp_expression == t) > 1:
                continue                                    # sisters share a name
            if not (0 < sim.x[k] < sim.width and 0 < sim.y[k] < sim.height):
                continue                                    # out of sight, may come back elsewhere
            step = sim._nodes[k] - at[j]
            assert np.linalg.norm(step.mean(axis=0)) < fastest
            assert np.linalg.norm(step - step.mean(axis=0), axis=1).max() < swing[k]
            landed += held[j] < (sim.colony_id[k] >= 0)
            left += held[j] > (sim.colony_id[k] >= 0)
    assert landed + left > 0


def test_a_landing_swimmer_is_caught_and_does_not_glide():
    """Held by one pole it stops within a body length or two and only swivels."""
    sim = bacteria.create_sim(n_cells=1, seed=4, attached_fraction=0.0)
    sim.auto_step = False
    sim.state_devices["Temperature"] = {"label": "37.0"}
    sim._lay_out(0, 256.0, 256.0, 0.6, 0.3)
    for _ in range(10):
        sim.step(0.05)
    sim._join_colony(0)
    path = [(sim.x[0], sim.y[0])]
    for _ in range(60):
        sim.step(0.05)
        path.append((sim.x[0], sim.y[0]))
    steps = np.hypot(*np.diff(path, axis=0).T)
    assert steps.sum() < 9.0
    assert np.abs(np.diff(steps)).max() < 0.35              # brakes, does not stop dead
    assert steps[-10:].max() < 0.05


def test_colony_picture_changes_gradually():
    """No blinking, no popping: between frames an attached cell changes by a few grey levels."""
    sim = _colony(growth_steps=60)
    before = cv2.GaussianBlur(_phase_image(sim), (0, 0), 2)
    for _ in range(60):
        sim.step(0.05)
        now = cv2.GaussianBlur(_phase_image(sim), (0, 0), 2)
        change = np.abs(now - before)
        for i in np.flatnonzero(sim.colony_id < 0):         # a cell that swam off may be quick
            c = (int((sim.x[i] - 224) * 8), int((sim.y[i] - 224) * 8))
            cv2.circle(change, c, 60, 0.0, -1)
        assert change.max() < 14.0
        before = now


def test_looking_does_not_change_the_sample():
    sim = _warm(3, seed=9)
    state = sim._nodes.copy(), sim.division_timer.copy(), sim._time
    first = [sim._render_viewport(m) for m in (0, 1, 2)]
    for m in (0, 1, 2):
        assert np.array_equal(first[m], sim._render_viewport(m))
    assert np.array_equal(state[0], sim._nodes) and np.array_equal(state[1], sim.division_timer)
    assert state[2] == sim._time


def test_same_seed_gives_the_same_culture():
    a, b = _warm(5, seed=12), _warm(5, seed=12)
    assert np.array_equal(a._nodes, b._nodes)
    assert np.array_equal(a._render_viewport(0), b._render_viewport(0))


def test_dirt_on_the_glass_follows_the_stage_and_dust_does_not():
    sim = bacteria.create_sim(n_cells=0, seed=4)
    sim.auto_step = False
    sim.current_objectiv = 100
    for part in sim._particles.values():
        part[:] = 0.0
    a = sim._render_viewport(0)
    dust = sim._renderer._dust(a.shape)[0]
    sim.camera_offset = np.asarray(sim.camera_offset, float) + [5.0, 0.0]      # 40 px
    b = sim._render_viewport(0)
    a, b = a / dust, b / dust                               # what is left lies on the sample
    assert np.abs(a[:, 60:440] - b[:, 20:400]).max() < 1.0
    assert a.std() > 0.2


# ── What a student can do with it ──

def test_focus_brings_a_swimmer_in_and_the_colony_out():
    sim = bacteria.create_sim(n_cells=2, seed=4, attached_fraction=0.5)
    sim.auto_step = False
    sim._lay_out([0, 1], [245.0, 267.0], [256.0, 256.0], [0.5, 9.5], [0.3, 1.2])
    sim.current_objectiv = 100

    def sharpness(img):
        g = np.hypot(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))
        return g[:, :250].max(), g[:, 262:].max()

    low = sharpness(sim._render_viewport(1))
    sim.focal_plane = sim.tissue_z + 9.0
    high = sharpness(sim._render_viewport(1))
    assert low[0] > 3 * low[1] and high[1] > 3 * high[0]


def test_threshold_and_ground_truth_agree():
    """Otsu on GFP finds the attached cells where the ground truth says they are."""
    sim = _warm(10, seed=42)
    sim.current_objectiv = 40
    img = np.clip(sim._render_viewport(1), 0, 255).astype(np.uint8)
    level, _ = cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)
    mask = img > 0.5 * level
    i = np.flatnonzero(sim.alive & (sim._grip >= 1.0))
    px, py = ((sim.x[i] - 192) * 4).astype(int), ((sim.y[i] - 192) * 4).astype(int)
    seen = (px > 5) & (px < 507) & (py > 5) & (py < 507)
    assert seen.sum() > 40
    assert mask[py[seen], px[seen]].mean() > 0.95
    far = np.ones(mask.shape, np.uint8)
    for x, y in zip((sim.x - 192) * 4, (sim.y - 192) * 4):
        cv2.circle(far, (int(x), int(y)), 40, 0, -1)
    assert mask[far > 0].mean() < 0.01


def test_nucleoids_in_a_colony_can_be_counted():
    """DAPI at 100x: one or two separate bodies per cell, so a local threshold finds them."""
    sim = _colony(growth_steps=60)
    sim.current_objectiv = 100
    img = cv2.GaussianBlur(sim._render_viewport(2), (0, 0), 1.0)
    local = img - cv2.GaussianBlur(img, (0, 0), 8)          # neighbours are 8 px apart
    n, _, stats, _ = cv2.connectedComponentsWithStats((local > 6).astype(np.uint8))
    bodies = np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] > 15)
    seen = (np.abs(sim.x - 256) < 31) & (np.abs(sim.y - 256) < 31)
    assert 0.7 * seen.sum() < bodies < 2.4 * seen.sum()


def test_antibiotic_bursts_cells_gradually():
    """Under the drug cells stop dividing, blister, burst and leave a pale ghost behind."""
    sim = _warm(5, seed=5)
    sim.place_antibiotic_disk(256, 256, 30, 1.0)
    pale = []
    for _ in range(300):
        old, order = sim._ghost.copy(), (sim._total_divisions, sim._total_washed_out)
        sim.step(0.05)
        if order == (sim._total_divisions, sim._total_washed_out):          # same cells, same order
            pale.append(np.abs(sim._ghost - old).max())
    assert (~sim.alive).sum() > 20
    assert sim._ghost.max() > 0.95
    assert max(pale) < 0.12
