"""Behaviour of the erk_ktr backend.

``TestPreserved`` pins what experiments rely on (written against the original
star-polygon cells and kept since): the signalling step response, local stimulation,
determinism, reset, containment and the C/N readout.

Most tests compare rows of the population over time.  They run with ``turnover=0``, a culture in
which no cell divides, dies or fires on its own; ``TestLifeCycle`` covers the default.
"""
import cv2
import numpy as np
import pytest

from virtual_microscope.backends.erk_ktr import cells as cl
from virtual_microscope.backends.erk_ktr import cn_ratio, create_sim, detect_nuclei, life

DT = 0.05


def make(n_cells=20, seed=5, warm=0.0, **kw):
    sim = create_sim(n_cells=n_cells, well_size=1024.0, n_wells=1, seed=seed, **{"turnover": 0.0, **kw})
    run(sim, warm)
    return sim


def run(sim, seconds, dt=DT):
    for _ in range(int(round(seconds / dt))):
        sim.step(dt)


def snap(sim, mode, **kw):
    sim.mode = mode
    return sim.snap_frame(**kw)


def on_sensor(sim):
    """Cells well inside the current 10x field, and their sensor coordinates."""
    xy = (sim.centers - sim.view_origin) * sim.scale
    return np.all((xy > 45) & (xy < 512 - 45), axis=1), xy


def outlines(sim):
    return np.stack([c.vertices_positions for c in sim._cells])


class TestPreserved:
    def test_single_pulse_step_response(self):
        sim = make()
        assert max(c.activity for c in sim._cells) == 0.0
        sim.stimulate(np.full((512, 512), 255, np.uint8))
        lit = np.array([c.is_stimulated for c in sim._cells])
        assert lit.any() and not lit.all()
        act = []
        for _ in range(25):
            run(sim, 1.0)
            act.append([c.activity for c in sim._cells])
        act = np.array(act)
        assert np.allclose(act[4, lit], 1.0, atol=0.03)      # fully active after 5 s
        assert np.all(np.diff(act[:5, lit], axis=0) > 0)
        assert np.all(np.diff(act[5:20, lit], axis=0) <= 0)
        assert np.allclose(act[19:, lit], 0.0, atol=0.03)    # off again after 20 s
        assert np.all(act[:, ~lit] == 0.0)

    def test_repeated_pulses_hold_full_activity(self):
        sim = make()
        full = np.full((512, 512), 255, np.uint8)
        pulses = np.zeros(sim.n_cells, int)               # in a row; cells may crawl into the light
        for _ in range(12):
            sim.stimulate(full)
            pulses = np.where([c.is_stimulated for c in sim._cells], pulses + 1, 0)
            run(sim, 1.0)
            if pulses.max() >= 5:
                assert min(c.activity for c, k in zip(sim._cells, pulses) if k >= 5) > 0.97

    def test_only_illuminated_cells_respond(self):
        sim = make()
        vis, xy = on_sensor(sim)
        k = int(np.flatnonzero(vis)[0])
        mask = np.zeros((512, 512), np.uint8)
        x, y = xy[k].astype(int)
        mask[y - 18:y + 18, x - 18:x + 18] = 255
        sim.stimulate(mask)
        run(sim, 4.0)
        far = np.hypot(*(sim.centers - sim.centers[k]).T) > 90
        assert sim._cells[k].activity > 0.7 and sim._cells[k].ktr > 0.6
        assert max(c.activity for c, f in zip(sim._cells, far) if f) == 0.0
        assert max(c.ktr for c, f in zip(sim._cells, far) if f) < 0.3

    def test_cells_migrate_towards_light(self):
        """One pulse per second on the right half of each cell drives it ~2 um/s to the right."""
        sim = make(warm=5.0)
        vis, _ = on_sensor(sim)
        start = sim.centers.copy()
        for _ in range(20):
            sim.stimulate(right_sides(sim))        # (boxes would also hit the neighbours in an island)
            run(sim, 1.0)
        dx = (sim.centers - start)[:, 0]
        assert 20.0 < dx[vis].mean() < 65.0
        assert abs(dx[~vis].mean()) < 10.0

    def test_mask_is_gated_on_the_blue_light_path(self):
        sim = make()
        full = np.full((512, 512), 255, np.uint8)
        sim.mode = 0
        sim.snap_frame(mask=full)
        assert not any(c.is_stimulated for c in sim._cells)
        sim.mode = 3
        frame = sim.snap_frame(mask=full)
        assert any(c.is_stimulated for c in sim._cells)
        assert frame.mean() > 120                             # the pattern itself is visible
        sim.stimulate(None)
        assert not any(c.is_stimulated for c in sim._cells)

    def test_slm_affine_moves_the_stimulated_region(self):
        sim = make()
        sim.slm_affine = np.array([[1, 0, 200.0], [0, 1, 0]])
        mask = np.zeros((512, 512), np.uint8)
        mask[:, :100] = 255
        sensor = sim.slm_on_sensor(mask)
        assert sensor[:, 210:290].all() and not sensor[:, :190].any()
        sim.stimulate(mask)
        x = on_sensor(sim)[1][:, 0][[c.is_stimulated for c in sim._cells]]
        assert len(x) and np.all((x > 200 - 60) & (x < 300 + 60))

    @pytest.mark.parametrize("turnover", [0.0, 1.0])
    def test_determinism_and_reset(self, turnover):
        make = lambda: globals()["make"](turnover=turnover)
        a, b = make(), make()
        run(a, 5.0), run(b, 5.0)
        for m in (0, 1, 2, 4):
            assert np.array_equal(snap(a, m), snap(b, m))
        assert np.array_equal(a.centers, b.centers)
        fresh = make()
        a.reset()
        assert a.time == 0.0 and np.array_equal(a.centers, fresh.centers)
        run(a, 2.0), run(fresh, 2.0)
        assert np.array_equal(a.centers, fresh.centers)
        assert np.array_equal(snap(a, 0), snap(fresh, 0))
        a.reset(seed=77)
        assert not np.array_equal(a.centers, make().centers)
        assert len({c.seed for c in a._cells}) > 0.9 * a.n_cells

    def test_rendering_does_not_advance_the_state(self):
        a, b = make(warm=1.0), make(warm=1.0)
        for m in (0, 1, 2, 4, 0):
            snap(a, m)
        run(a, 1.0), run(b, 1.0)
        assert np.array_equal(a.centers, b.centers) and np.array_equal(a.signals, b.signals)

    @pytest.mark.parametrize("corner", [60.0, 149.9])
    def test_cells_stay_inside_the_well(self, corner):
        sim = create_sim(n_cells=60, well_size=300.0, corner_radius=corner, n_wells=2, seed=1)
        for _ in range(12):
            sim.stimulate(np.full((512, 512), 255, np.uint8))
            run(sim, 1.0)
            for poly, w in zip(outlines(sim), sim.cell_well):
                assert max(sim.well_distance(x, y, w) for x, y in poly) < 0.5
        assert np.isfinite(sim.centers).all() and np.isfinite(sim.radii).all()

    def test_cn_ratio_tracks_the_signal(self):
        """The image readout follows the true reporter state, on the published calibration."""
        true, seen = [], []
        for seed in (0, 1):
            sim = make(n_cells=14, seed=seed, warm=3.0)
            sim.stimulate(np.full((512, 512), 255, np.uint8))
            for _ in range(20):
                run(sim, 1.0)
                h2b, ktr = snap(sim, 1), snap(sim, 4)
                nuclei = detect_nuclei(h2b)
                assert len(nuclei) >= 5
                xy = sim.centers - sim.view_origin
                for q, r in zip(nuclei, cn_ratio(ktr, h2b, nuclei)):
                    d = np.hypot(*(xy - q).T)
                    if d.min() < 10 and np.isfinite(r):
                        true.append(sim._cells[int(d.argmin())].ktr)
                        seen.append(r)
        true, seen = np.array(true), np.array(seen)
        assert np.corrcoef(true, seen)[0, 1] > 0.9
        assert 0.22 < np.median(seen[true < 0.12]) < 0.45     # measure_activity: lo = 0.3
        assert 1.1 < np.median(seen[true > 0.95]) < 2.1       # measure_activity: hi = 1.2

    @pytest.mark.parametrize("objective,px", [("4x", 2.5), ("10x", 1.0), ("20x", 0.5), ("40x", 0.25)])
    def test_objectives_and_binning(self, objective, px):
        sim = make()
        sim.current_objective = objective
        assert sim.pixel_size_um == px
        for m in (0, 1, 2, 3, 4):
            assert snap(sim, m).shape == (512, 512)
        assert snap(sim, 4, binning=2).shape == (256, 256)


def right_sides(sim):
    """Light pattern that covers the right-hand part of every cell on the sensor."""

    mask = np.zeros((512, 512), np.uint8)
    for c in sim._cells:
        one = np.zeros_like(mask)
        cv2.fillPoly(one, [np.rint((c.vertices_positions - sim.view_origin) * sim.scale).astype(np.int32)], 255)
        x = (c.center[0] - sim.view_origin[0]) * sim.scale
        one[:, :int(np.clip(x + 4, 0, 512))] = 0
        mask |= one
    return mask


def raster(sim, scale=1.0):
    """Number of cells covering each pixel of the first well."""

    size = int(1100 * scale)
    origin = sim.wells[0] - 550.0
    count = np.zeros((size, size), np.uint8)
    for poly in outlines(sim):
        m = np.zeros_like(count)
        cv2.fillPoly(m, [np.rint((poly - origin) * scale).astype(np.int32)], 1)
        count += m
    return count


class TestCrawling:
    """Cells grip the substrate, push, pull and let go; nothing glides or jumps."""

    def test_feet_stay_where_they_were_put(self):
        sim = make(warm=2.0)
        p = sim.population
        turnover = travelled = 0
        for _ in range(600):
            before = p.adh.copy()
            sim.step(DT)
            held = (before[..., 3] == 1) & (p.adh[..., 3] == 1) & (p.adh[..., 4] > before[..., 4])
            assert np.array_equal(p.adh[held][:, :2], before[held][:, :2])
            turnover += np.sum((before[..., 3] == 1) & (p.adh[..., 3] != 1))
            # the edge cannot slide past a foot that grips
            feet = p.adh[..., :2] - p.centers[:, None]
            grip = (p.adh[..., 3] == 1) & (p.adh[..., 2] > 0.8)
            i, a = np.nonzero(grip)
            phi = np.arctan2(feet[i, a, 1], feet[i, a, 0]) % (2 * np.pi)
            edge = np.array([np.interp(f, sim._cells[k].angles, p.radii[k], period=2 * np.pi)
                             for k, f in zip(i, phi)])
            assert np.max(np.hypot(*feet[i, a].T) - edge) < 0.3
        assert turnover > sim.n_cells            # and they are renewed as the cells move on

    def test_nothing_jumps(self):
        sim = make(warm=2.0)
        p = sim.population
        half = np.zeros((512, 512), np.uint8)
        half[:, 256:] = 255
        for k in range(600):
            if k % 20 == 0 and 200 <= k < 400:
                sim.stimulate(half)
            c, n, r = p.centers.copy(), p.nuc.copy(), p.radii.copy()
            sim.step(DT)
            assert np.hypot(*(p.centers - c).T).max() < 5.0 * DT
            assert np.hypot(*(p.nuc - n).T).max() < 5.0 * DT
            assert np.abs(p.radii - r).max() < 1.5
            assert np.percentile(np.abs(p.radii - r), 99) < 0.25

    def test_path_does_not_depend_on_the_time_step(self):
        def summary(dt):
            net, area, reach = [], [], []
            for seed in range(3):
                sim = make(seed=seed)
                c = sim.centers.copy()
                run(sim, 30.0, dt)
                net.append(np.hypot(*(sim.centers - c).T))
                area.append([cell.area for cell in sim._cells])
                reach.append(sim.radii.max(axis=1))
            return np.array([np.mean(net), np.mean(area), np.mean(reach)])

        fine, coarse = summary(0.05), summary(1.0)
        assert np.allclose(coarse / fine, 1.0, atol=0.15)

    def test_tail_stretches_and_springs_back(self):
        """Behind a moving cell the rear is held, drawn out, and then let go within seconds.

        In an island a neighbour closes up behind the cell, so this looks at a sparse culture.
        """
        half = np.zeros((512, 512), np.uint8)
        half[:, 256:] = 255
        moved = released = 0
        for seed in (5, 1, 2, 3):
            sim = make(n_cells=8, seed=seed, warm=1.0)
            p = sim.population
            rear = []
            for k in range(500):
                if k % 20 == 0:
                    sim.stimulate(half)
                sim.step(DT)
                rear.append(p.radii[:, 36:61].max(axis=1))        # -x side, away from the light
            free = p.cil[:, 36:61].max(axis=1) < 0.1
            alone = [i for i, c in enumerate(sim._cells) if c.is_stimulated and free[i]]
            rear = np.array(rear)[:, alone] / p.traits[alone, 0]
            moved += len(alone)
            for j, k in enumerate(rear.argmax(axis=0)):
                later = rear[k:k + 120, j]
                released += rear[k, j] > 1.25 and later.min() < 0.8 * rear[k, j]
        assert moved >= 15
        assert released >= moved // 3

    def test_tail_lets_go_under_one_sided_light(self):
        """Behind a moving cell the rear is held, drawn out, and then let go within seconds."""
        sim = make(warm=1.0)
        p = sim.population
        rear, pulses, start = [], np.zeros(sim.n_cells, int), sim.centers.copy()
        for k in range(500):
            if k % 20 == 0:                # light on the right side of every cell
                sim.stimulate(right_sides(sim))
                pulses += [c.is_stimulated for c in sim._cells]
            sim.step(DT)
            rear.append(p.radii[:, 36:61].max(axis=1))        # -x side, away from the light
        rear = np.array(rear)
        moved = [i for i, c in enumerate(sim._cells) if pulses[i] >= 20 and not c.is_rounded]
        assert len(moved) >= 15
        assert np.median((sim.centers - start)[moved, 0]) > 30.0
        rear = rear[:, moved] / p.traits[moved, 0]
        peak = rear.argmax(axis=0)
        released = 0
        for j, k in enumerate(peak):
            later = rear[k:k + 120, j]
            released += rear[k, j] > 1.25 and later.min() < 0.8 * rear[k, j]
        assert released >= len(moved) // 3

    def test_uniform_light_spreads_a_cell_evenly(self):
        """Light all over a cell gives a smooth broad margin, not a star."""

        sim = make(warm=1.0)
        ok, _ = on_sensor(sim)
        for _ in range(12):
            sim.stimulate(np.full((512, 512), 255, np.uint8))
            run(sim, 1.0)
        solid = []
        alone = sim.population.cil.mean(axis=1) < 0.15            # borders between cells may be concave
        assert (ok & alone).sum() >= 5
        for i in np.flatnonzero(ok & alone):
            if not sim._cells[i].is_rounded:
                pts = sim._cells[i].vertices_positions.astype(np.float32)
                solid.append(cv2.contourArea(pts) / cv2.contourArea(cv2.convexHull(pts)))
        assert np.percentile(solid, 20) > 0.91

    def test_retraction_fibres_fade_before_they_go(self):
        sim = make(warm=2.0)
        p = sim.population
        seen = 0
        for _ in range(800):
            xy, strength = p.fibre_xy.copy(), p.fibre_strength().copy()
            sim.step(DT)
            now = {tuple(v) for v in p.fibre_xy}
            gone = np.array([tuple(v) not in now for v in xy], dtype=bool)
            seen += gone.sum()
            assert not gone.any() or strength[gone].max() < 0.1
        assert seen > 5

    def test_neighbours_do_not_pile_up(self):
        sim = create_sim(n_cells=90, well_size=600.0, n_wells=1, corner_radius=150.0, seed=4)
        run(sim, 30.0)
        n = raster(sim)
        assert (n > 1).sum() < 0.02 * (n > 0).sum()

    def test_contact_quiets_the_edge(self):
        """Lamellipodia retreat from a neighbour (contact inhibition of locomotion)."""
        sim = create_sim(n_cells=90, well_size=600.0, n_wells=1, corner_radius=150.0, seed=4)
        touching, free = [], []
        for _ in range(20):
            run(sim, 1.0)
            p = sim.population
            spread = np.array([not c.is_rounded for c in sim._cells])
            hit = p.cil[spread] > 0.5
            touching.append(p.lamel[spread][hit].mean())
            free.append(p.lamel[spread][p.cil[spread] < 0.05].mean())
        assert np.mean(touching) < 0.6 * np.mean(free)

    def test_light_on_the_cell_body_activates(self):
        """A small spot in the middle of a cell counts, not only light on its outline."""
        sim = make()
        ok, xy = on_sensor(sim)
        i = np.flatnonzero(ok)[0]
        x, y = np.rint(xy[i]).astype(int)
        spot = np.zeros((512, 512), np.uint8)
        spot[y - 3:y + 4, x - 3:x + 4] = 255
        sim.stimulate(spot)
        assert sim._cells[i].is_stimulated
        assert sum(c.is_stimulated for c in sim._cells) == 1


class TestImage:
    def frame(self, sim, mode=0, objective="20x"):
        """Noise-free channel image."""
        sim.current_objective = objective
        return sim.renderer.render(mode, sim.view_origin, sim.scale, (512, 512), t=self.t)

    t = 0.0

    @pytest.mark.parametrize("mode", [0, 1, 2, 4])
    def test_consecutive_frames_flow(self, mode):
        """Between two camera frames no more changes than between their neighbours."""
        sim = make(seed=3)
        prev, change = None, []
        for k in range(60):
            self.t = k * DT
            f = self.frame(sim, mode)
            if prev is not None:
                change.append(np.abs(f - prev).mean())
            prev = f
            sim.step(DT)
        assert min(change) > 0.0
        assert max(change) < 2.0 * np.median(change)

    def test_organelles_jiggle_in_a_cell_that_rests(self):
        """Time alone moves the cytoplasm, a little at first and more later, without drift."""
        sim = make(seed=3)
        self.t = 0.0
        a = self.frame(sim, objective="40x")
        diff = []
        for self.t in (0.05, 0.5, 5.0):
            sim.renderer._geom = None
            diff.append(np.abs(self.frame(sim, objective="40x") - a).mean())
        assert 0.0 < diff[0] < diff[1] < diff[2]

    def test_lamella_is_thinner_than_the_body(self):
        """In phase contrast a protruding margin is paler than the cell body, but darker than bare glass."""
        sim = make(seed=3, warm=5.0)
        f, p = self.frame(sim), sim.population
        empty = np.median(f[f > np.percentile(f, 60)])
        body, lamella = [], []
        for c in sim._cells:
            flat = (p.sheet[c.index] > 0.6) & (p.cil[c.index] < 0.05)
            at = lambda q: np.rint((c.center + q * (c.vertices_positions - c.center) - sim.view_origin) * sim.scale).astype(int)[flat]
            for q, out in ((0.6, body), (0.92, lamella)):
                xy = at(q)
                xy = xy[np.all((xy >= 0) & (xy < 512), axis=1)]
                out.extend(f[xy[:, 1], xy[:, 0]])
        assert len(lamella) > 100
        assert np.mean(body) < np.mean(lamella) - 3 and np.mean(lamella) < empty

    def test_detached_cells_are_bright(self):
        sim = make(seed=5, n_cells=40, turnover=1.0)
        i = next(k for k, c in enumerate(sim._cells) if c.stage == "mitosis" and sim.population.state[k, cl.SPREAD] < 0.05)
        sim.stage[:] = sim.centers[i] - sim.wells[0]
        f = self.frame(sim)
        x, y = np.rint((sim.centers[i] - sim.view_origin) * sim.scale).astype(int)
        assert f[y - 4:y + 5, x - 4:x + 5].mean() > 1.3 * np.median(f)


def teeth(r, tol=0.15):
    """Longest run of outline vertices of any cell that alternate in and out by more than ``tol`` um."""
    d = r - 0.5 * (np.roll(r, 1, axis=1) + np.roll(r, -1, axis=1))
    e = np.roll(d, -1, axis=1)
    alternate = (d * e < 0) & (np.minimum(np.abs(d), np.abs(e)) > tol)
    longest = run = np.zeros(len(r), int)
    for column in np.concatenate([alternate, alternate], axis=1).T:
        run = np.where(column, run + 1, 0)
        longest = np.maximum(longest, run)
    return longest.max()


def local_change(sim, mode, i, dt=0.02, n=9):
    """Mean change per frame around cell ``i`` over the next ``n`` short steps."""
    origin = sim.centers[i] - 32.0
    show = lambda: sim.renderer.render(mode, origin, 2.0, (128, 128), t=sim.time)
    f, out = show(), []
    for _ in range(n):
        sim.step(dt)
        g = show()
        out.append(np.abs(g - f).mean())
        f = g
    return np.array(out)


class TestLifeCycle:
    """Divisions, deaths and ERK waves: soon, often enough, and without a single jump."""

    def test_something_happens_in_the_first_minute(self):
        for seed in range(3):
            sim = create_sim(seed=seed)
            stages = [c.stage for c in sim._cells]
            assert {"mitosis", "dying"} <= set(stages) and stages.count("interphase") > 0.85 * len(stages)
            n = sim.n_cells
            run(sim, 60.0, 0.5)
            events = [e[1] for e in sim.lineage]
            assert events.count("division") >= 10 and events.count("death") >= 5
            assert 0.9 * n < sim.n_cells < life.CAPACITY * n

    def test_turnover_zero_keeps_every_cell(self):
        sim = make(n_cells=45)
        ids = list(sim.cell_ids)
        run(sim, 60.0, 0.5)
        assert list(sim.cell_ids) == ids and not sim.lineage
        assert sim.signals[:, cl.SIG_KTR].max() < 0.25

    def test_ids_and_lineage(self):
        sim = make(n_cells=45, turnover=3.0)
        known = set(int(i) for i in sim.cell_ids)
        first = {i: sim._cells[k] for k, i in enumerate(sim.cell_ids)}
        run(sim, 40.0, 0.5)
        for _, what, *who in sim.lineage:
            known.remove(who[0])
            if what == "division":
                assert not known & set(who[1:])
                known |= set(who[1:])
            assert who[0] not in first or not first[who[0]].alive
        assert known == set(int(i) for i in sim.cell_ids) and len(known) == sim.n_cells
        for k, c in enumerate(sim._cells):
            assert c.alive and c.index == k

    @pytest.mark.parametrize("mode", [0, 1, 2, 4])
    def test_a_division_is_seamless(self, mode):
        """The picture flows on while a mother is replaced by her daughters."""
        sim = make(seed=2, n_cells=30)
        i = int(np.argmin(np.hypot(*(sim.centers - sim.wells[0]).T)))
        s = sim.population.state
        s[i, cl.STAGE], s[i, cl.CLOCK], s[i, cl.SPINDLE] = life.MITOSIS, 0.0, s[i, cl.AXIS]
        run(sim, life.T_SPLIT - 0.1, 0.1)
        change = local_change(sim, mode, i)
        assert [e[1] for e in sim.lineage] == ["division"]
        assert change.max() < 3.0 * np.median(change) + 0.15

    def test_round_cells_are_not_discs(self):
        """A detached cell has an uneven, moving cortex, before and after it divides."""
        sim = make(seed=2, n_cells=30)
        p = sim.population
        i = int(np.argmin(np.hypot(*(sim.centers - sim.wells[0]).T)))
        p.state[i, cl.STAGE], p.state[i, cl.CLOCK] = life.MITOSIS, 0.0
        for t, rows in ((18.0, lambda: [i]), (31.0, lambda: np.flatnonzero(p.state[:, cl.AGE] < 5.0))):
            run(sim, t - sim.time, 0.1)
            for k in rows():
                show = lambda: sim.renderer._geometry(np.array([k]), sim.time)["r"][0].copy()
                r = show()
                assert 0.015 < r.std() / r.mean() < 0.20
                sim.step(0.5)
                assert 0.05 < np.abs(show() - r).mean() < 1.5
                break

    def test_sisters_peel_apart(self):
        """They are unequal, move off each other and do not stay glued along a line."""
        apart, sizes = [], []
        for seed in range(4):
            sim = make(seed=seed, n_cells=12)
            p = sim.population
            i = int(np.argmin(np.hypot(*(sim.centers - sim.wells[0]).T)))
            p.state[i, cl.STAGE], p.state[i, cl.CLOCK], p.state[i, cl.SPINDLE] = life.MITOSIS, 0.0, p.state[i, cl.AXIS]
            run(sim, life.T_SPLIT + 0.05, 0.1)
            a, b = (p.row_of[k] for k in sim.lineage[-1][3:])
            start = np.hypot(*(p.centers[a] - p.centers[b]))
            sizes.append((p.radii[a] ** 2).sum() / (p.radii[b] ** 2).sum())
            run(sim, 12.0, 0.1)
            apart.append(np.hypot(*(p.centers[a] - p.centers[b])) - start)
        assert min(apart) > 2.0 and np.median(apart) > 8.0
        assert np.abs(np.log(sizes)).max() > 0.08

    def test_a_corpse_is_out_of_sight_before_it_goes(self):
        sim = make(seed=2, n_cells=30)
        i = int(np.argmin(np.hypot(*(sim.centers - sim.wells[0]).T)))
        s = sim.population.state
        s[i, cl.STAGE] = life.DYING
        run(sim, life.T_GONE - 0.1, 0.1)
        for mode in (0, 1, 2, 4):
            twin = make(seed=2, n_cells=30)
            twin.population.state[i, cl.STAGE] = life.DYING
            run(twin, life.T_GONE - 0.1, 0.1)
            change = local_change(twin, mode, i)
            assert [e[1] for e in twin.lineage] == ["death"]
            assert change.max() < 3.0 * np.median(change) + 0.1

    def test_death_sets_off_a_wave(self):
        """Neighbours fire first, their neighbours later, and every reporter moves smoothly."""
        sim = make(seed=2, n_cells=60)
        p = sim.population
        i = int(np.argmin(np.hypot(*(sim.centers - sim.centers.mean(axis=0)).T)))
        p.state[i, cl.STAGE] = life.DYING
        p._alarm(i, life.WAVE_ONSET)
        far = np.hypot(*(sim.centers - sim.centers[i]).T)
        ktr = []
        for _ in range(300):
            sim.step(0.1)
            ktr.append(p.signals[:, cl.SIG_KTR].copy())
        ktr = np.array(ktr)
        assert np.abs(np.diff(ktr, axis=0)).max() < 0.08
        peak, when = ktr.max(axis=0), ktr.argmax(axis=0) * 0.1
        near, ring = (far > 0) & (far < 45), (far > 70) & (far < 140)
        assert np.median(peak[near]) > 0.55
        fired = ring & (peak > 0.5)
        assert fired.sum() >= 3 and np.median(when[fired]) > np.median(when[near]) + 1.0
        assert ktr[-1].mean() < 0.6 * ktr.mean(axis=1).max()      # and it is over after a while

    def test_step_size_does_not_matter(self):
        """Ten short steps are one long step; the clocks of life run at the same pace at any rate."""
        a, b = make(turnover=2.0), make(turnover=2.0)
        run(a, 15.0, 1.0), run(b, 15.0, 0.1)
        assert [e[1:] for e in a.lineage] == [e[1:] for e in b.lineage] and a.lineage
        assert np.allclose(a.centers, b.centers, atol=1e-6)
        events = {}
        for dt in (0.05, 0.1):
            events[dt] = 0
            for seed in range(4):
                sim = create_sim(n_cells=60, n_wells=1, seed=seed)
                run(sim, 40.0, dt)
                events[dt] += len(sim.lineage)
        assert abs(events[0.05] - events[0.1]) < 3.0 * np.sqrt(events[0.05] + events[0.1])

    def test_crowds_press_but_do_not_overlap(self):
        sim = create_sim(n_cells=110, well_size=600.0, n_wells=1, corner_radius=150.0, seed=4)
        run(sim, 30.0, 0.1)
        n = raster(sim)
        assert (n > 1).sum() < 0.03 * (n > 0).sum()

    @pytest.mark.parametrize("dt", [0.1, 0.5])
    def test_outlines_do_not_break_up_into_teeth(self, dt):
        """Neither contact nor the time step may make neighbouring vertices alternate (a comb around the cell)."""
        worst = 0
        for seed in (0, 1):
            sim = create_sim(n_cells=45, well_size=1024.0, n_wells=1, seed=seed)
            for _ in range(20):
                worst = max(worst, teeth(np.asarray(sim.radii)))
                run(sim, 2.0, dt)
        assert worst < 7

    def test_ruffles_do_not_flicker(self):
        """The membrane channel changes little between moments 0.02 s apart, everywhere in the field."""
        sim = make(n_cells=45, seed=0, warm=1.0, turnover=1.0)
        sim.current_objective = "20x"
        change, before = [], None
        for _ in range(60):
            run(sim, 0.02, 0.02)
            now = sim.renderer.render(2, sim.view_origin, sim.scale, (512, 512), t=sim.time)
            now = cv2.GaussianBlur(now, (0, 0), 1.0)
            if before is not None:
                change.append(np.abs(now - before).max())
            before = now
        assert np.median(change) < 14 and max(change) < 45

    def test_nuclei_can_be_segmented(self):
        """Thresholding and splitting the H2B channel finds nearly every cell and little else."""
        found = cells = false = 0
        for seed in range(3):
            sim = make(n_cells=45, seed=seed, warm=2.0, turnover=1.0)
            xy = (sim.population.nuc - sim.view_origin) * sim.scale
            seen = np.array([c.stage == "interphase" for c in sim._cells]) & np.all((xy > 12) & (xy < 500), axis=1)
            hits = np.asarray(detect_nuclei(snap(sim, 1))) * sim.scale
            d = np.hypot(*(hits[:, None] - xy[None]).transpose(2, 0, 1))
            cells += seen.sum()
            found += (d.min(axis=0)[seen] < 6).sum()
            false += (d.min(axis=1) > 14).sum()
        assert cells > 60 and found > 0.92 * cells and false < 0.06 * cells
