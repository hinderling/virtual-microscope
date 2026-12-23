"""Biology of the fibroblast backend: anchored adhesions and fibres, continuous turnover."""

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from virtual_microscope.backends.fibroblast import culture as K
from virtual_microscope.backends.fibroblast.sim import PACE, FibroblastSim


def make(seed=3, n_cells=12):
    sim = FibroblastSim(world_size=512, n_cells=n_cells, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20
    return sim


def _run(sim, steps):
    for _ in range(steps):
        sim.step(1.0)


def spread(sim):
    """Rows of the cells that sit flat on the glass and are in no phase of division or death."""
    c = sim.culture.s.c
    return [m for m in sim.culture.rows() if c[m, K.PHASE] == K.INTERPHASE and c[m, K.ROUND] < 0.02]


def snap(sim, mode):
    sim.mode = mode
    return sim.snap_frame(exposure=50.0).astype(np.float32)


def nematic_along(sim, axis_deg):
    """Fibre order along an axis: +1 parallel, -1 perpendicular."""
    o = sim.get_orientation_order()
    return o["fiber_nematic_order"] * np.cos(2 * np.radians(o["mean_orientation_deg"] - axis_deg))


@pytest.fixture(scope="module")
def track():
    """Everything that happens to adhesions and fibres during 90 min of crawling."""
    sim = make()
    adhesions, fibres, bodies = {}, {}, []
    for t in range(90):
        # Cells come, go and divide: they are known by their id
        bodies.append({cell["id"]: (cell["cx"], cell["cy"]) for cell in sim._cells})
        for cell in sim._cells:
            for a in cell["focal_adhesions"]:
                adhesions.setdefault(a["uid"], []).append((t, cell["id"], a["wx"], a["wy"], a["maturity"], a["releasing"]))
            for f in cell["fibers"]:
                fibres.setdefault(f["uid"], []).append((t, f["maturity"], *f["p0_world"], *f["p1_world"], cell["id"]))
        sim.step(1.0 / PACE)
    return adhesions, fibres, bodies


def test_adhesions_stay_on_the_glass_while_the_cell_moves(track):
    adhesions, _, bodies = track
    slips, travelled = [], []
    for life in adhesions.values():
        held = [q for q in life if not q[5]]
        if len(held) < 15:
            continue
        (t0, m, x0, y0, *_), (t1, _, x1, y1, *_) = held[0], held[-1]
        slips.append(np.hypot(x1 - x0, y1 - y0))
        travelled.append(math.dist(bodies[t1][m], bodies[t0][m]))
    assert len(slips) > 100
    assert max(slips) < 0.05
    assert np.percentile(travelled, 75) > 8.0


def test_adhesions_and_fibres_turn_over(track):
    adhesions, fibres, _ = track
    for tracks, shortest in ((adhesions, 30), (fibres, 100)):
        done = [len(q) for q in tracks.values() if q[0][0] > 0 and q[-1][0] < 89]
        assert len(done) > 100
        # A spread of lifetimes, not a common clock
        assert np.std(done) > 0.2 * np.mean(done)
    # Most adhesions stay small and short-lived, some mature
    peak = np.array([max(a[4] for a in q) for q in adhesions.values()])
    assert 0.02 < np.mean(peak > 0.35) < 0.6


def test_fibres_never_jump_or_glide(track):
    _, fibres, bodies = track
    for life in fibres.values():
        owner = life[-1][-1]
        q = np.array([v[:-1] for v in life])
        assert np.ptp(q[:, 2:], axis=0).max() < 1e-6            # anchors fixed for life
        if q[0, 0] > 0 and owner in bodies[int(q[0, 0]) - 1]:
            assert q[0, 1] < 0.15                               # assembled from nothing
        if q[-1, 0] < 89 and owner in bodies[int(q[-1, 0]) + 1]:
            assert q[-1, 1] < 0.15                              # faded before it went (unless the cell has left)
        if len(q) > 1:
            assert np.abs(np.diff(q[:, 1])).max() < 0.35


def test_ventral_fibre_ends_sit_on_adhesions():
    sim = make(seed=5)
    for _ in range(10):
        sim.step(1.0)
    s, checked = sim.culture.s, 0
    for m in sim.culture.rows():
        for k in np.flatnonzero((s.fib[m, :, K.F_KIND] == K.VENTRAL) & (s.fib[m, :, K.F_OFF] == 0)):
            for end in (0, 1):
                a = s.fa[m, int(s.fib[m, k, K.F_A + end])]
                node = s.fnode[m, k, -end]
                assert np.hypot(node[0] - a[K.A_X], node[1] - a[K.A_Y]) < 0.05
                checked += 1
    assert checked > 100


def test_images_change_smoothly():
    """The change of the picture grows with elapsed time; no frame pops."""
    sim = make(seed=2)
    frames = [snap(sim, 2)]
    for _ in range(40):
        sim.step(0.5)
        frames.append(snap(sim, 2))
    blurred = [cv2.GaussianBlur(f, (0, 0), 2.0) for f in frames]
    change = np.array([np.abs(b - a).mean() for a, b in zip(blurred, blurred[1:])])
    assert change.max() < 2.5 * np.median(change)


@pytest.mark.parametrize("objective", [10, 20, 40, 100])
def test_every_pixel_is_a_number(objective, monkeypatch):
    """No kernel may leave invalid pixels behind, which the camera would show as black patches."""
    from virtual_microscope.backends.fibroblast import render

    painted = []
    for name in ("_actin_patch", "_optical_patch", "_dapi_patch"):
        def checked(*args, make_patch=getattr(render, name), label=name):
            out = make_patch(*args)
            for image in out if isinstance(out, tuple) else (out,):
                assert np.isfinite(image).all(), label
            painted.append(label)
            return out
        monkeypatch.setattr(render, name, checked)
    sim = make(seed=3, n_cells=18)
    sim.current_objectiv = objective
    for _ in range(4):
        _run(sim, 3)
        for mode in range(3):
            snap(sim, mode)
    assert len(set(painted)) == 3


def test_time_step_does_not_change_the_biology():
    def outcome(dt):
        path, fibres, area = [], [], []
        for seed in range(1, 7):
            sim = make(seed)
            start = {c["id"]: (c["cx"], c["cy"]) for c in sim._cells}
            for _ in range(round(20 / dt)):
                sim.step(dt)
            path.append(np.mean([math.dist(start[c["id"]], (c["cx"], c["cy"])) for c in sim._cells if c["id"] in start]))
            fibres.append(np.mean([len(c["fibers"]) for c in sim._cells if c["phase"] == "interphase"]))
            area.append((snap(sim, 2) > 14).mean())
        return np.array([np.mean(path), np.mean(fibres), np.mean(area)])

    coarse, fine = outcome(1.0), outcome(0.25)
    assert np.all(np.abs(coarse / fine - 1.0) < (0.3, 0.2, 0.2))


def test_same_seed_same_culture_and_looking_does_not_disturb_it():
    a, b = make(seed=7), make(seed=7)
    for _ in range(12):
        for mode in (0, 1, 2):
            snap(a, mode)
        a.get_ground_truth()
        a.step(1.0)
        b.step(1.0)
    assert np.array_equal(a.culture.s.p, b.culture.s.p)
    assert np.array_equal(a.culture.s.fib, b.culture.s.fib)


def test_stretch_reorients_fibres_by_turnover():
    sim = make(seed=0, n_cells=20)
    s = sim.culture.s
    first = {}
    start = nematic_along(sim, 90)
    sim.state_devices["Stretch"] = {"label": "10%"}
    curve = []
    for _ in range(70):
        # A fibre is never rotated, neither while it is held nor when it has let go and fades.
        # Only a cell that rounds up gathers in the loose remains
        for m in sim.culture.rows():
            f = s.fib[m][np.isin(s.fib[m, :, K.F_KIND], (K.VENTRAL, K.CAP))]
            for q in f if s.c[m, K.ROUND] < 0.02 else f[f[:, K.F_OFF] == 0.0]:
                angle = math.atan2(q[K.F_Y1] - q[K.F_Y0], q[K.F_X1] - q[K.F_X0])
                turn = angle - first.setdefault(int(q[K.F_UID]), angle)
                assert abs(math.atan(math.tan(turn))) < math.radians(8)
        sim.step(1.0)
        curve.append(nematic_along(sim, 90))
    assert len(first) > 1000
    assert curve[-1] > 0.65 > start
    assert np.abs(np.diff(curve)).max() < 0.15      # gradual


def test_orientation_in_the_image_matches_ground_truth():
    sim = make(seed=0, n_cells=20)
    sim.current_objectiv = 10
    sim.state_devices["Stretch"] = {"label": "10%"}
    for _ in range(90):
        sim.step(1.0)
    f = cv2.GaussianBlur(snap(sim, 2), (0, 0), 1.0)
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1)
    seen = 90 + np.degrees(0.5 * np.arctan2(2 * (gx * gy).sum(), (gx * gx - gy * gy).sum()))
    truth = sim.get_orientation_order()["mean_orientation_deg"]
    assert abs((seen - truth + 90) % 180 - 90) < 12


@pytest.mark.parametrize("drug", ["blebbistatin", "cytochalasin_d"])
def test_actin_drugs_dissolve_fibres_and_washout_restores_them(drug):
    def amount(sim):
        return sim.culture.s.fib[..., K.F_W].sum()

    def solidity(sim):
        out = []
        for m in spread(sim):
            q = sim.culture.s.p[m, :sim.culture.s.n[m]].astype(np.float32)
            out.append(cv2.contourArea(q) / cv2.contourArea(cv2.convexHull(q)))
        return np.mean(out)

    sim = make(seed=1)
    fibres, shape = amount(sim), solidity(sim)
    sim.apply_drug(drug)
    levels = []
    for _ in range(45):
        sim.step(1.0)
        levels.append(amount(sim))
    assert levels[-1] < 0.3 * fibres
    assert np.abs(np.diff([fibres, *levels])).max() < 0.2 * fibres      # dissolves, does not vanish
    if drug == "blebbistatin":
        assert solidity(sim) < shape - 0.03                             # arborised
    sim.remove_drug()
    for _ in range(150):
        sim.step(1.0)
    assert amount(sim) > 0.6 * fibres


def test_cold_stalls_cells_and_depolymerises_fibres_reversibly():
    sim = make(seed=5)
    amount, start = [], np.array(sim.get_cell_positions())
    sim.state_devices["Temperature"] = {"label": "4"}
    for _ in range(40):
        amount.append(sim.culture.s.fib[..., K.F_W].sum())
        sim.step(1.0)
    assert np.hypot(*(np.array(sim.get_cell_positions()) - start).T).mean() < 5.0
    assert amount[-1] < 0.6 * amount[0]
    assert np.abs(np.diff(amount)).max() < 0.1 * amount[0]
    sim.state_devices["Temperature"] = {"label": "37"}
    for _ in range(90):
        sim.step(1.0)
    assert sim.culture.s.fib[..., K.F_W].sum() > 0.7 * amount[0]


def test_branched_cells_never_lose_an_arm_at_once():
    """Thin necks and touching arms must not make the outline cross itself or snap."""
    sim = make(seed=7, n_cells=20)
    sim.apply_drug("blebbistatin")
    s = sim.culture.s

    def state():
        return {int(s.c[m, K.CID]): s.c[m, [K.CX, K.CY, K.AREA, K.AREA0]].copy() for m in spread(sim)}

    before = state()
    for _ in range(260):
        sim.step(0.5 / PACE)                # half a minute
        now = state()
        for cid in now.keys() & before.keys():
            d = np.abs(now[cid] - before[cid])
            assert np.hypot(d[0], d[1]) < 3.0
            assert d[2] / now[cid][3] < 0.07
        before = now
    assert s.n.max() < K.MAX_P - 20


# ── Direction of travel and branched actin ───────────────────────────────────

def _outward(p):
    """Outward normals of a counter-clockwise ring of points."""
    t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    t /= np.hypot(*t.T)[:, None] + 1e-9
    return np.stack([t[:, 1], -t[:, 0]], 1)


def test_fibre_axis_follows_travel():
    """In cells that keep travelling the ventral fibres lie roughly along the way."""
    off = []
    for seed in (5, 42):
        sim = make(seed=seed, n_cells=20)
        s = sim.culture.s
        for _ in range(3):
            start = {int(s.c[m, K.CID]): s.c[m, [K.NX, K.NY]].copy() for m in spread(sim)}
            _run(sim, round(30 / PACE))
            way = {m: s.c[m, [K.NX, K.NY]] - start[int(s.c[m, K.CID])] for m in spread(sim) if int(s.c[m, K.CID]) in start}
            for m in (q for q in way if np.hypot(*way[q]) > 14.0):
                f = s.fib[m]
                f = f[np.isin(f[:, K.F_KIND], (K.VENTRAL, K.CAP)) & (f[:, K.F_W] > 0.03)]
                if len(f) < 5:
                    continue
                ang = np.arctan2(f[:, K.F_Y1] - f[:, K.F_Y0], f[:, K.F_X1] - f[:, K.F_X0])
                axis = 0.5 * np.angle((f[:, K.F_W] * np.exp(2j * ang)).sum())
                d = axis - math.atan2(way[m][1], way[m][0])
                off.append(abs(math.degrees(math.atan(math.tan(d)))))
    assert len(off) > 25
    assert np.median(off) < 18.0            # 45 without any relation
    assert np.mean(np.array(off) < 35.0) > 0.8


def test_fibres_run_along_migrating_cells():
    """Every single ventral fibre against the long axis of its cell and the way the cell takes."""
    def deviation(angle, axis):
        return np.degrees(np.abs(np.arctan(np.tan(angle - axis))))

    rows, cells = [], []
    for seed in (1, 3, 42):
        sim = make(seed=seed, n_cells=18)
        s = sim.culture.s
        for _ in range(4):
            start = {int(s.c[m, K.CID]): s.c[m, [K.NX, K.NY]].copy() for m in spread(sim)}
            _run(sim, 8)
            for m in spread(sim):
                c = s.c[m]
                if int(c[K.CID]) not in start or c[K.GROWN] < 0.9:
                    continue
                way = c[[K.NX, K.NY]] - start[int(c[K.CID])]
                f = s.fib[m]
                f = f[np.isin(f[:, K.F_KIND], (K.VENTRAL, K.CAP)) & (f[:, K.F_W] > 0.03)]
                if np.hypot(*way) < 8.0 or len(f) < 5:
                    continue
                x, y = f[:, K.F_X1] - f[:, K.F_X0], f[:, K.F_Y1] - f[:, K.F_Y0]
                angle, mass = np.arctan2(y, x), f[:, K.F_W] * np.hypot(x, y)
                rows.append(np.stack([deviation(angle, c[K.AXIS]), deviation(angle, math.atan2(way[1], way[0])), mass], 1))
                cells.append(deviation(0.5 * np.angle((mass * np.exp(2j * angle)).sum()), c[K.AXIS]))
    assert len(rows) > 60
    q = np.concatenate(rows)

    def share(column, limit):
        return q[q[:, column] < limit, 2].sum() / q[:, 2].sum()

    assert share(0, 20.0) > 0.70            # most within 20 degrees of the long axis ...
    assert share(0, 35.0) > 0.88
    assert share(0, 60.0) > 0.95            # ... and hardly any across the cell
    assert share(1, 25.0) > 0.68            # (0.28 without any relation)
    assert np.mean(np.array(cells) > 35.0) < 0.065      # cells striped crosswise are the exception


def test_lamellipodium_is_a_band_of_a_few_micrometres():
    """Dense branched actin behind an active edge ends 2-5 um deep; elsewhere there is none."""
    depth, idle = [], []
    for seed in (3, 5):
        sim = make(seed=seed, n_cells=18)
        s = sim.culture.s
        for _ in range(4):
            _run(sim, 6)
            for m in spread(sim):
                n = int(s.n[m])
                net, act = s.net[m, :n, :K.N_NET], s.act[m, :n]
                front = (act > 0.6) & (net[:, 0] > 0.5)
                half = net[front] < 0.5 * net[front].max(1, keepdims=True)
                depth.extend(K.NET_DX * np.where(half.any(1), half.argmax(1), K.N_NET))
                idle.extend(net[act < 0.02].max(1))
    assert len(depth) > 500
    low, mid, high = np.percentile(depth, (10, 50, 90))
    assert low > 1.2 and 2.0 < mid < 5.0 and high < 6.5
    assert np.median(idle) < 0.05


def test_branched_actin_precedes_and_drives_protrusion():
    """The edge advances where the network is dense; where it sets off, the network was there first."""
    def nearest(p, q):
        return np.argmin(((p[:, None] - q[None]) ** 2).sum(-1), axis=1)

    span = 16                               # half-minute frames that an onset is followed for
    density, speed, onsets = [], [], []
    for seed in (5, 6):
        sim = make(seed=seed, n_cells=20)
        s = sim.culture.s
        frames, flat = [], set(spread(sim))
        for _ in range(80):
            frames.append([(s.p[m, :s.n[m]].copy(), s.net[m, :s.n[m], 0].copy()) for m in range(len(s.n))])
            sim.step(0.5 / PACE)
            flat &= set(spread(sim))
        for m in sorted(flat):
            rate = {}
            for k in range(1, 79):
                p = frames[k][m][0]
                a, b = frames[k - 1][m][0], frames[k + 1][m][0]
                rate[k] = ((b[nearest(p, b)] - a[nearest(p, a)]) * _outward(p)).sum(1)
                density.append(frames[k][m][1])
                speed.append(rate[k])
            for k in range(1, 78 - span, 8):
                i, d, v = np.arange(len(rate[k])), [frames[k][m][1]], [rate[k]]
                for q in range(k + 1, k + span + 1):
                    i = nearest(frames[q - 1][m][0], frames[q][m][0])[i]
                    d.append(frames[q][m][1][i])
                    v.append(rate[q][i])
                d, v = np.array(d), np.array(v)
                on = (np.abs(v[0]) < 0.3) & (d[0] < 0.15) & (v[-1] > 0.8)
                onsets.append(np.stack([d[:, on], v[:, on]]))
    density, speed = np.concatenate(density), np.concatenate(speed)
    assert np.corrcoef(density, speed)[0, 1] > 0.6
    assert speed[density > 0.7].mean() > 0.6        # dense: pushed forward
    assert speed[density < 0.1].mean() < 0.0        # bare: drawn in
    onsets = np.concatenate(onsets, axis=2)
    assert onsets.shape[2] > 50
    rise = onsets.mean(axis=2)
    rise = (rise - rise[:, :1]) / (rise[:, -1:] - rise[:, :1])
    half = [0.5 * np.interp(0.5, np.maximum.accumulate(r), np.arange(span + 1)) for r in rise]
    assert half[0] < half[1] - 0.3                  # minutes


@pytest.mark.parametrize("drug, low, high", [("cytochalasin_d", 0.0, 0.10), ("blebbistatin", 0.6, 9.0)])
def test_branched_actin_under_drugs(drug, low, high):
    """Cytochalasin D collapses the branched network; without myosin only the fibres go.

    Cells divide and pause in the meantime, hence the comparison with an untreated twin dish.
    """
    def amounts(sim):                       # per cell that is spread on the glass
        s = sim.culture.s
        rows = spread(sim)
        return np.array([np.mean([s.net[m, :s.n[m], :K.N_NET].sum() for m in rows]), np.mean([s.fib[m, :, K.F_W].sum() for m in rows])])

    treated, control = make(seed=5, n_cells=20), make(seed=5, n_cells=20)
    treated.apply_drug(drug)
    _run(treated, 30)
    _run(control, 30)
    level = np.zeros((2, 2))
    for _ in range(15):
        treated.step(1.0)
        control.step(1.0)
        level += amounts(treated), amounts(control)
    network, fibres = level[0] / level[1]
    assert low <= network <= high
    assert fibres < 0.25
    treated.remove_drug()
    _run(treated, 60)
    assert amounts(treated)[0] > 0.5 * level[1, 0] / 15


def test_cells_are_independent_of_thread_count(monkeypatch):
    out = []
    for workers in ("1", "4"):
        monkeypatch.setenv("VM_NUM_WORKERS", workers)
        sim = make(seed=3)
        _run(sim, 10)
        out.append((sim.culture.s.p.copy(), sim.culture.s.fnode.copy()))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])


# ── Division, death, neighbours ──────────────────────────────────────────────

def _by_id(sim):
    return {c["id"]: c for c in sim._cells}


def test_visitor_sees_a_whole_division_within_a_minute():
    for seed in (3, 42):
        sim = make(seed=seed, n_cells=18)
        seen, children = set(), {}
        for _ in range(120):
            sim.step(0.5)
            for cid, c in _by_id(sim).items():
                seen.add(c["phase"])
                if c["mother"] >= 0:
                    children.setdefault(c["mother"], set()).add(cid)
        assert {"rounding", "metaphase", "cytokinesis", "respreading"} <= seen
        assert any(len(q) == 2 for q in children.values())


def test_division_is_continuous():
    """Mother and daughters share outline, area and DNA at the moment of abscission."""
    sim = make(seed=42, n_cells=18)
    before, checked = _by_id(sim), 0
    before = {k: (c["area"], c["nuclei"]) for k, c in before.items()}
    for _ in range(1600):
        sim.step(0.05)
        now = _by_id(sim)
        for mother in {c["mother"] for k, c in now.items() if k not in before and c["mother"] in before}:
            young = [c for c in now.values() if c["mother"] == mother]
            assert len(young) == 2 and mother not in now
            area, nuclei = before[mother]
            assert abs(sum(c["area"] for c in young) / area - 1.0) < 0.15
            for c in young:
                assert min(math.dist(c["nuclei"][0], q) for q in nuclei) < 1.0
            checked += 1
        before = {k: (c["area"], c["nuclei"]) for k, c in now.items()}
    assert checked >= 1


def test_nuclei_do_not_run_into_each_other():
    """Thin margins of neighbours overlap, the thick bodies around the nuclei do not."""
    sim = make(seed=4, n_cells=24)
    for _ in range(60):
        sim.step(1.0)
        pairs = [(c["id"], q) for c in sim._cells if c["phase"] not in ("detached", "dying") for q in c["nuclei"]]
        who, at = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        d = np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1)) + 1e3 * (who[:, None] == who[None])
        assert d.min() > 9.0


def test_nocodazole_arrests_cells_in_metaphase():
    sim = make(seed=42, n_cells=18)
    sim.apply_drug("nocodazole")
    _run(sim, 90)
    phases = [c["phase"] for c in sim._cells]
    assert phases.count("metaphase") >= 2
    assert "cytokinesis" not in phases


def test_threshold_on_dapi_finds_the_nuclei():
    """A student's segmentation works in spite of debris, and agrees with the ground truth."""
    found = expected = matched = 0
    for seed in (1, 2, 3):
        sim = make(seed=seed, n_cells=18)
        sim.current_objectiv = 10
        f = cv2.GaussianBlur(snap(sim, 1), (0, 0), 1.0).astype(np.uint8)
        _, mask = cv2.threshold(f, 0, 255, cv2.THRESH_OTSU)
        n, _, stats, at = cv2.connectedComponentsWithStats(mask)
        spots = at[1:][stats[1:, cv2.CC_STAT_AREA] > 25]
        nuclei = np.array([q for c in sim._cells for q in c["nuclei"] if 12 < q[0] < 500 and 12 < q[1] < 500])
        d = np.hypot(*(nuclei[:, None] - spots[None]).transpose(2, 0, 1))
        found, expected, matched = found + len(spots), expected + len(nuclei), matched + (d.min(1) < 6.0).sum()
    assert matched >= 0.9 * expected
    assert found <= 1.25 * expected


def test_dirt_on_the_optics_stays_and_dirt_on_the_glass_moves():
    sim = make(seed=1, n_cells=0)
    sim.current_objectiv = 20
    env = sim.surroundings
    sim.camera_offset = np.array([0.0, 0.0])
    a = np.zeros((512, 512), np.float32)
    b = np.zeros((512, 512), np.float32)
    env.draw(a, 0, 100.0, 100.0, 2.0, 0.0)
    env.draw(b, 0, 110.0, 100.0, 2.0, 0.0)
    assert a.max() > 0.05
    assert np.abs(a[30:-30, 50:-50] - b[30:-30, 30:-70]).max() < 0.02 * a.max()
    assert np.array_equal(env.on_camera((512, 512)), env.on_camera((512, 512)))
