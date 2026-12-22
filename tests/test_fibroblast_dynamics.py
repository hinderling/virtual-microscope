"""Biology of the fibroblast backend: anchored adhesions and fibres, continuous turnover."""

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from virtual_microscope.backends.fibroblast import culture as K
from virtual_microscope.backends.fibroblast.sim import FibroblastSim


def make(seed=3, n_cells=12):
    sim = FibroblastSim(world_size=512, n_cells=n_cells, seed=seed)
    sim.auto_step = False
    sim.current_objectiv = 20
    return sim


def _run(sim, minutes):
    for _ in range(minutes):
        sim.step(1.0)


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
        cells = sim.get_ground_truth()["cells"]
        bodies.append(np.array(sim.get_cell_positions()))
        for m, cell in enumerate(sim._cells):
            sites = np.array([(a["wx"], a["wy"]) for a in cell["focal_adhesions"]])
            for a in cell["focal_adhesions"]:
                adhesions.setdefault(a["uid"], []).append((t, m, a["wx"], a["wy"], a["maturity"], a["releasing"]))
            for f in cell["fibers"]:
                fibres.setdefault(f["uid"], []).append((t, f["maturity"], *f["p0_world"], *f["p1_world"]))
        assert len(cells) == 12
        sim.step(1.0)
    return adhesions, fibres, np.array(bodies)


def test_adhesions_stay_on_the_glass_while_the_cell_moves(track):
    adhesions, _, bodies = track
    slips, travelled = [], []
    for life in adhesions.values():
        held = [q for q in life if not q[5]]
        if len(held) < 15:
            continue
        (t0, m, x0, y0, *_), (t1, _, x1, y1, *_) = held[0], held[-1]
        slips.append(np.hypot(x1 - x0, y1 - y0))
        travelled.append(np.hypot(*(bodies[t1, m] - bodies[t0, m])))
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
    _, fibres, _ = track
    for life in fibres.values():
        q = np.array(life)
        assert np.ptp(q[:, 2:], axis=0).max() < 1e-6            # anchors fixed for life
        if q[0, 0] > 0:
            assert q[0, 1] < 0.15                               # assembled from nothing
        if q[-1, 0] < 89:
            assert q[-1, 1] < 0.15                              # faded before it went
        if len(q) > 1:
            assert np.abs(np.diff(q[:, 1])).max() < 0.35


def test_ventral_fibre_ends_sit_on_adhesions():
    sim = make(seed=5)
    for _ in range(10):
        sim.step(1.0)
    s, checked = sim.culture.s, 0
    for m in range(12):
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


def test_time_step_does_not_change_the_biology():
    def outcome(dt):
        path, fibres, area = [], [], []
        for seed in (1, 2, 3):
            sim = make(seed)
            start = np.array(sim.get_cell_positions())
            for _ in range(round(40 / dt)):
                sim.step(dt)
            path.append(np.hypot(*(np.array(sim.get_cell_positions()) - start).T).mean())
            fibres.append(np.mean([len(c["fibers"]) for c in sim._cells]))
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
    before = {f["uid"]: f["orientation_angle"] for c in sim._cells for f in c["fibers"]}
    start = nematic_along(sim, 90)
    sim.state_devices["Stretch"] = {"label": "10%"}
    curve = []
    for _ in range(70):
        sim.step(1.0)
        curve.append(nematic_along(sim, 90))
        for c in sim._cells:
            for f in c["fibers"]:
                # A fibre held at both ends is never rotated; dorsal ones swing with the arcs they join
                if f["uid"] in before and f["type"] != "dorsal":
                    turn = abs((f["orientation_angle"] - before[f["uid"]] + np.pi / 2) % np.pi - np.pi / 2)
                    assert turn < np.radians(12)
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
        for p, n in zip(sim.culture.s.p, sim.culture.s.n):
            q = p[:n].astype(np.float32)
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
    before = s.c[:, [K.CX, K.CY, K.AREA]].copy()
    for _ in range(130):
        sim.step(1.0)
        now = s.c[:, [K.CX, K.CY, K.AREA]].copy()
        assert np.hypot(*(now - before)[:, :2].T).max() < 5.0
        assert (np.abs(now - before)[:, 2] / s.c[:, K.AREA0]).max() < 0.10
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
            start = s.c[:, [K.NX, K.NY]].copy()
            _run(sim, 30)
            way = s.c[:, [K.NX, K.NY]] - start
            for m in np.flatnonzero(np.hypot(*way.T) > 14.0):
                f = s.fib[m]
                f = f[np.isin(f[:, K.F_KIND], (K.VENTRAL, K.CAP)) & (f[:, K.F_W] > 0.03)]
                if len(f) < 5:
                    continue
                ang = np.arctan2(f[:, K.F_Y1] - f[:, K.F_Y0], f[:, K.F_X1] - f[:, K.F_X0])
                axis = 0.5 * np.angle((f[:, K.F_W] * np.exp(2j * ang)).sum())
                d = axis - math.atan2(way[m, 1], way[m, 0])
                off.append(abs(math.degrees(math.atan(math.tan(d)))))
    assert len(off) > 25
    assert np.median(off) < 18.0            # 45 without any relation
    assert np.mean(np.array(off) < 35.0) > 0.8


def test_branched_actin_precedes_and_drives_protrusion():
    """The edge advances where the network is dense; where it sets off, the network was there first."""
    def nearest(p, q):
        return np.argmin(((p[:, None] - q[None]) ** 2).sum(-1), axis=1)

    span = 16                               # half-minute frames that an onset is followed for
    density, speed, onsets = [], [], []
    for seed in (5, 6):
        sim = make(seed=seed, n_cells=20)
        s = sim.culture.s
        frames = []
        for _ in range(80):
            frames.append([(s.p[m, :s.n[m]].copy(), s.net[m, :s.n[m], 0].copy()) for m in range(20)])
            sim.step(0.5)
        for m in range(20):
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
    """Cytochalasin D collapses the branched network; without myosin only the fibres go."""
    sim = make(seed=5, n_cells=20)
    s = sim.culture.s

    def network():
        return sum(s.net[m, :s.n[m], :K.N_NET].sum() for m in range(len(s.n)))

    def fibres():
        return s.fib[..., K.F_W].sum()

    rest, bundles = network(), fibres()
    sim.apply_drug(drug)
    _run(sim, 45)
    assert low <= network() / rest <= high
    assert fibres() < 0.25 * bundles
    sim.remove_drug()
    _run(sim, 60)
    assert network() > 0.5 * rest


def test_cells_are_independent_of_thread_count(monkeypatch):
    out = []
    for workers in ("1", "4"):
        monkeypatch.setenv("VM_NUM_WORKERS", workers)
        sim = make(seed=3)
        _run(sim, 10)
        out.append((sim.culture.s.p.copy(), sim.culture.s.fnode.copy()))
    assert np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1])
