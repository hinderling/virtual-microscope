"""Behaviour of the erk_ktr backend.

``TestPreserved`` pins what experiments rely on (written against the original
star-polygon cells, kept unchanged by the crawling rework): the signalling step
response, local stimulation, determinism, reset, containment and the C/N readout.
"""
import numpy as np
import pytest

from virtual_microscope.backends.erk_ktr import cn_ratio, create_sim, detect_nuclei

DT = 0.05


def make(n_cells=20, seed=5, warm=0.0, **kw):
    sim = create_sim(n_cells=n_cells, well_size=1024.0, n_wells=1, seed=seed, **kw)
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
            mask = np.zeros((512, 512), np.uint8)
            for x, y in on_sensor(sim)[1][vis]:
                mask[max(0, int(y) - 45):int(y) + 45, max(0, int(x)):int(x) + 45] = 255
            sim.stimulate(mask)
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

    def test_determinism_and_reset(self):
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
        n = sim.n_cells
        for _ in range(12):
            sim.stimulate(np.full((512, 512), 255, np.uint8))
            run(sim, 1.0)
            for poly, w in zip(outlines(sim), sim.cell_well):
                assert max(sim.well_distance(x, y, w) for x, y in poly) < 0.5
        assert sim.n_cells == n and np.isfinite(sim.centers).all()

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
    import cv2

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
    import cv2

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
        """Behind a moving cell the rear is held, drawn out, and then let go within seconds."""
        sim = make(warm=1.0)
        half = np.zeros((512, 512), np.uint8)
        half[:, 256:] = 255
        p = sim.population
        rear = []
        for k in range(500):
            if k % 20 == 0:
                sim.stimulate(half)
            sim.step(DT)
            rear.append(p.radii[:, 36:61].max(axis=1))        # -x side, away from the light
        rear = np.array(rear)
        moved = [i for i, c in enumerate(sim._cells) if c.is_stimulated and not c.is_rounded]
        assert len(moved) >= 6
        rear = rear[:, moved] / p.traits[moved, 0]
        peak = rear.argmax(axis=0)
        released = 0
        for j, k in enumerate(peak):
            later = rear[k:k + 120, j]
            released += rear[k, j] > 1.25 and later.min() < 0.8 * rear[k, j]
        assert released >= len(moved) // 3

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
        import cv2

        sim = make(warm=1.0)
        ok, _ = on_sensor(sim)
        for _ in range(12):
            sim.stimulate(np.full((512, 512), 255, np.uint8))
            run(sim, 1.0)
        solid = []
        for i in np.flatnonzero(ok):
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
        sim = make(seed=3, warm=5.0)
        f = self.frame(sim)
        empty = np.median(f)
        i = next(k for k in np.argsort(np.hypot(*(sim.centers - sim.view_origin - 256 / sim.scale).T))
                 if not sim._cells[k].is_rounded)
        c = sim._cells[i]
        near = lambda q: np.rint(((c.center + q * (c.vertices_positions - c.center)) - sim.view_origin) * sim.scale).astype(int)
        val = lambda q: np.mean([f[y, x] for x, y in near(q) if 0 <= x < 512 and 0 <= y < 512])
        assert val(0.45) < val(0.9) < empty

    def test_detached_cells_are_bright(self):
        sim = make(seed=5, n_cells=40)
        i = next(k for k, c in enumerate(sim._cells) if c.is_rounded)
        sim.stage[:] = sim.centers[i] - sim.wells[0]
        f = self.frame(sim)
        x, y = np.rint((sim.centers[i] - sim.view_origin) * sim.scale).astype(int)
        assert f[y - 4:y + 5, x - 4:x + 5].mean() > 1.3 * np.median(f)
