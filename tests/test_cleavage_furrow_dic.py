"""Tests for cleavage_furrow 40x Nomarski DIC rendering & C2-continuous transitions.

Verifies:
  - Silky-smooth frame-to-frame temporal continuity across all 5 cell-cycle
    transitions (INTERPHASE -> ROUNDING -> INGRESSION -> ABSCISSION ->
    FLATTENING -> INTERPHASE) in both Nomarski DIC brightfield and Myosin-II-mRFP.
  - Sculpted 40x Nomarski DIC optics & full OpticalPathField coverage across
    interphase + mitotic cells and all condenser modalities.
  - Sustained asynchronous homeostatic steady state through t=350+, intact
    pharmacology / temperature physics, and laptop-ready frame latency.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends import cleavage_furrow
from virtual_microscope.backends.cleavage_furrow import tissue
from virtual_microscope.pipeline.transmitted_optics import TransmittedOpticsEngine


def _track_single_cell_full_cycle(seed: int = 0):
    """Zoom 40x onto the soonest interphase cell and record clean BF & Myosin frames
    across its entire flat -> rounding -> ingression -> abscission -> flattening -> flat cycle."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=seed)
    sim.auto_step = False
    # Freeze Brownian motion: its flicker would mask a pop in the cell-cycle choreography
    sim._tissue._fluctuate = lambda dt: None
    sim._cytosol.step = lambda dt: None
    inter = np.flatnonzero(sim._phase == sim.PHASE_INTERPHASE)
    assert len(inter) >= 1
    focus = int(inter[np.argmin(sim._interphase_timer[inter])])
    cx, cy = float(sim._mother_cx[focus]), float(sim._mother_cy[focus])

    sim.current_objectiv = 40
    sim.camera_offset = np.array([
        np.clip(cx - sim.viewport_width / 2.0, 64.0 - sim.viewport_width / 2.0, sim.width - 64.0 - sim.viewport_width / 2.0),
        np.clip(cy - sim.viewport_height / 2.0, 64.0 - sim.viewport_height / 2.0, sim.height - 64.0 - sim.viewport_height / 2.0),
    ])

    while sim._phase[focus] == sim.PHASE_INTERPHASE and sim._interphase_timer[focus] > 4.0:
        sim.step(1.0)

    bf_frames: list[np.ndarray] = []
    myo_frames: list[np.ndarray] = []
    phases: list[int] = []
    was_flat = False
    post_flat = 0

    for _ in range(260):
        ox, oy, sc, H, W = sim._fov_transform()
        bf_frames.append(sim._render_bf(ox, oy, sc, H, W))
        myo_frames.append(sim._render_myosin(ox, oy, sc, H, W))
        ph = int(sim._phase[focus])
        phases.append(ph)
        if ph == sim.PHASE_FLATTENING:
            was_flat = True
        if was_flat and ph == sim.PHASE_INTERPHASE:
            post_flat += 1
            if post_flat >= 8:
                break
        sim.step(1.0)

    return sim, focus, bf_frames, myo_frames, phases


def test_full_cycle_temporal_smoothness_dic_and_myosin():
    """Every phase boundary (especially ROUNDING and FLATTENING) must be C1/C2 continuous
    with zero popping, snapping, or abrupt intensity jumps."""
    sim, _focus, bf_frames, myo_frames, phases = _track_single_cell_full_cycle(seed=0)

    # Verify all 5 phases were visited in exact order
    seen_transitions: list[tuple[int, int, int]] = []
    for k in range(1, len(phases)):
        if phases[k] != phases[k - 1]:
            seen_transitions.append((k, phases[k - 1], phases[k]))

    expected_pairs = [
        (sim.PHASE_INTERPHASE, sim.PHASE_ROUNDING),
        (sim.PHASE_ROUNDING, sim.PHASE_INGRESSION),
        (sim.PHASE_INGRESSION, sim.PHASE_ABSCISSION),
        (sim.PHASE_ABSCISSION, sim.PHASE_FLATTENING),
        (sim.PHASE_FLATTENING, sim.PHASE_INTERPHASE),
    ]
    assert [(a, b) for _, a, b in seen_transitions] == expected_pairs

    # Verify rounding & flattening durations are genuinely smooth multi-step ramps
    n_round = sum(1 for p in phases if p == sim.PHASE_ROUNDING)
    n_flat = sum(1 for p in phases if p == sim.PHASE_FLATTENING)
    assert n_round >= 18, f"Expected >=18 rounding steps, got {n_round}"
    assert n_flat >= 20, f"Expected >=20 flattening steps, got {n_flat}"

    # Compute consecutive frame-to-frame MAE across the entire 40x zoomed sequence
    bf_maes = [
        float(np.abs(bf_frames[k].astype(np.float32) - bf_frames[k - 1].astype(np.float32)).mean())
        for k in range(1, len(bf_frames))
    ]
    myo_maes = [
        float(np.abs(myo_frames[k].astype(np.float32) - myo_frames[k - 1].astype(np.float32)).mean())
        for k in range(1, len(myo_frames))
    ]

    # The whole layer moves, so absolute change is bounded loosely ...
    assert max(bf_maes) < 7.0, f"Abrupt DIC jump detected: max MAE={max(bf_maes):.2f}"
    assert max(myo_maes) < 4.5, f"Abrupt Myosin jump detected: max MAE={max(myo_maes):.2f}"

    # ... while a pop would show up as one step sticking out from its neighbours
    for maes, slack in ((bf_maes, 0.8), (myo_maes, 0.3)):
        for k in range(2, len(maes) - 2):
            around = max(maes[k - 2], maes[k - 1], maes[k + 1], maes[k + 2])
            assert maes[k] < 1.25 * around + slack, f"Pop at step {k}: {maes[k]:.2f} vs {around:.2f}"

    # Verify Myosin-II smoothly rises during rounding, peaks mid-ingression, and fades to ~0 by flat post
    myo_means = [float(fr.mean()) for fr in myo_frames]
    ing_peak = max(myo_means[k] for k, p in enumerate(phases) if p == sim.PHASE_INGRESSION)
    assert ing_peak > myo_means[0] + 3.0, "Myosin-II must rise strongly during ingression"
    assert abs(myo_means[-1] - myo_means[0]) < 2.0, "Myosin-II must smoothly fade back to interphase baseline"


def test_dic_monolayer_optical_quality_and_modular_modalities():
    """Verify crisp 40x Nomarski DIC dynamic range, neutral glass baseline,
    and full interphase+mitotic coverage in OpticalPathField across all modalities."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=42)
    sim.auto_step = False
    sim.mode = 0

    bf_10x = sim.snap_frame(exposure=50.0)
    assert bf_10x.shape == (512, 512) and bf_10x.dtype == np.uint8
    med = float(np.median(bf_10x))
    assert 125.0 <= med <= 158.0, f"Unexpected DIC neutral glass median: {med:.1f}"
    assert float(bf_10x.std()) > 16.0, f"DIC contrast too flat: std={bf_10x.std():.1f}"

    # Verify OpticalPathField includes interphase cycling cells (no empty holes!)
    field = sim._render_transmitted_fields()
    assert field.opd.shape == (512, 512)
    inter_idx = np.flatnonzero(sim._phase == sim.PHASE_INTERPHASE)
    assert len(inter_idx) >= 4
    for ci in inter_idx[:4]:
        ix = int(np.clip(round(sim._mother_cx[ci]), 4, 507))
        iy = int(np.clip(round(sim._mother_cy[ci]), 4, 507))
        patch_max = float(field.opd[iy - 4 : iy + 5, ix - 4 : ix + 5].max())
        assert patch_max > 0.25, f"Interphase cycling cell #{ci} missing from OpticalPathField (max opd={patch_max:.3f})"

    engine = TransmittedOpticsEngine(seed=7)
    for mod in ("dic", "phase", "brightfield", "darkfield"):
        out = engine.render(field, modality=mod, bg_level=sim._transmitted_bg_level)
        assert out.shape == (512, 512)
        assert float(out.std()) > 6.0, f"Modality {mod} rendered flat (std={out.std():.2f})"


def test_steady_state_turnover_and_latency_budget():
    """Verify sustained homeostatic turnover through t=350 and fast laptop rendering."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=17)
    sim.auto_step = False
    assert sim.continuous is True

    for _ in range(350):
        sim.step(1.0)
    st = sim.get_ring_state()
    assert st["total_mitoses_started"] >= 7
    assert st["total_scissions"] >= 6
    assert st["total_flattenings"] >= 5
    assert 1 <= st["n_active_mitotic"] <= 7

    # Benchmark 10x and 20x BF/DIC rendering latency
    for obj, max_ms in ((10, 45.0), (20, 65.0)):
        sim.current_objectiv = obj
        sim.mode = 0
        sim.snap_frame()  # warmup
        t0 = time.perf_counter()
        for _ in range(8):
            sim.step(1.0)
            sim.snap_frame()
        ms = (time.perf_counter() - t0) / 8.0 * 1000.0
        assert ms < max_ms, f"{obj}x DIC latency {ms:.1f} ms exceeded {max_ms:.1f} ms"


def _slot_about_to_round(sim) -> int:
    inter = np.flatnonzero(sim._phase == sim.PHASE_INTERPHASE)
    return int(inter[np.argmin(sim._interphase_timer[inter])])


def test_neighbours_creep_in_and_are_pushed_back():
    """Rounding frees space that neighbours take; respreading daughters reclaim it."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    t = sim._tissue
    i = _slot_about_to_round(sim)
    while sim._phase[i] != sim.PHASE_ROUNDING:
        sim.step(1.0)
    cx, cy = float(sim._mother_cx[i]), float(sim._mother_cy[i])
    dist = np.hypot(t.x - cx, t.y - cy)
    ring = np.flatnonzero((t.state == tissue.CELL) & (dist > 1.0) & (dist < 85.0) & (t.extrude == 0.0))
    assert len(ring) >= 4

    def mean_gap() -> float:
        return float(np.hypot(t.x[ring] - sim._mother_cx[i], t.y[ring] - sim._mother_cy[i]).mean())

    spread = mean_gap()
    while sim._phase[i] != sim.PHASE_INGRESSION:
        sim.step(1.0)
    rounded = mean_gap()
    while sim._phase[i] != sim.PHASE_FLATTENING:
        sim.step(1.0)
    split = mean_gap()
    while sim._flatten_prog[i] < 0.94:
        sim.step(1.0)
    respread = mean_gap()
    assert rounded < spread - 1.5, f"Neighbours did not move in: {spread:.1f} -> {rounded:.1f}"
    assert respread > split + 0.5, f"Neighbours not pushed out: {split:.1f} -> {respread:.1f}"


def test_interphase_cells_do_not_pile_up():
    """No two flat cells may sit on top of each other, even after many divisions."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=3)
    sim.auto_step = False
    n0 = sim.get_ring_state()["n_monolayer_cells"]
    for _ in range(400):
        sim.step(1.0)
    t = sim._tissue
    flat = np.flatnonzero((t.state == tissue.CELL) & (t.mh < 0.05) & (t.extrude == 0.0))
    d = np.hypot(t.x[flat, None] - t.x[flat], t.y[flat, None] - t.y[flat])
    rest = t.r[flat, None] + t.r[flat]
    np.fill_diagonal(d, np.inf)
    assert float((d / rest).min()) > 0.6
    st = sim.get_ring_state()
    assert abs(st["n_monolayer_cells"] - n0) <= 12, "Extrusion must balance division"
    assert st["total_extrusions"] >= 5


def test_renderer_handover_is_seamless():
    """Tissue renderer and dividing-cell renderer agree at the instant they swap."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    i = _slot_about_to_round(sim)

    def frame() -> np.ndarray:
        sim._tissue._update_radii()
        sim._pull_positions()
        sim._scene_cache = None
        return sim._render_bf(*view).astype(np.float32)

    def zoom():
        sim.current_objectiv = 40
        sim.camera_offset = np.array([sim._mother_cx[i] - 256.0, sim._mother_cy[i] - 256.0])
        return sim._fov_transform()

    while sim._phase[i] != sim.PHASE_ROUNDING or sim._round_prog[i] < 0.94:
        sim.step(1.0)
    view = zoom()
    sim._round_prog[i] = 1.0
    sim._sync_tissue()
    before = frame()
    sim._phase[i] = sim.PHASE_INGRESSION
    sim._begin_division(i)
    sim._sync_tissue()
    assert float(np.abs(frame() - before).mean()) < 0.5

    while sim._phase[i] != sim.PHASE_ABSCISSION or sim._scission_age[i] < sim._ABSCISSION_DUR - 1.5:
        sim.step(1.0)
    view = zoom()
    sim._scission_age[i] = sim._ABSCISSION_DUR
    sim._sync_tissue()
    before = frame()
    sim._phase[i] = sim.PHASE_FLATTENING
    sim._flatten_prog[i] = 0.0
    sim._split_daughters(i)
    sim._sync_tissue()
    assert float(np.abs(frame() - before).mean()) < 1.2


def test_neighbours_stay_wrapped_around_rounded_cell():
    """Junctions hold: a rounded cell is enclosed by its neighbours, not by bare glass."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    i = _slot_about_to_round(sim)
    while sim._phase[i] != sim.PHASE_ROUNDING or sim._round_prog[i] < 0.94:
        sim.step(1.0)
    sim.current_objectiv = 40
    sim.camera_offset = np.array([sim._mother_cx[i] - 256.0, sim._mother_cy[i] - 256.0])
    ox, oy, scale, H, W = sim._fov_transform()
    own = sim._monolayer_geometry(ox, oy, scale, H, W)["own"]
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot((xx + 0.5) / scale + ox - sim._mother_cx[i], (yy + 0.5) / scale + oy - sim._mother_cy[i])
    R = float(sim._R_equator[i])
    collar = (d > R + 4.0) & (d < R + 8.0)
    assert float((own[collar] < 0).mean()) < 0.10


def test_cytosol_churns_in_place():
    """The texture decorrelates like diffusing matter, with constant contrast."""
    sim = cleavage_furrow.create_sim(n_cells=4, seed=3)
    sim.auto_step = False
    frames = []
    for _ in range(60):
        frames.append(sim._cytosol.at(2.0)[0])
        sim.step(1.0)
    ref = frames[0]
    corr = [float((ref * f).mean() / (ref.std() * f.std())) for f in frames]
    assert corr[1] > 0.8, "neighbouring frames must stay related"
    assert corr[8] < 0.65 and abs(corr[-1]) < 0.15, "texture must not persist"
    assert max(f.std() for f in frames) < 1.25 * min(f.std() for f in frames)
    # Rendering must not advance the noise
    a, b = sim._cytosol.at(2.0)[0], sim._cytosol.at(2.0)[0]
    assert np.array_equal(a, b)


def _nucleoli_map(sim, view, focus: float) -> np.ndarray:
    """Nucleoli as they contribute to the optical path at a given focus offset."""
    sim.focal_plane = sim.tissue_z + focus
    sim._build_full_optical_fields(*view)
    return sim._monolayer_geometry(*view)["nucl"].copy()


def test_nucleoli_move_and_sit_at_different_depths():
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    t = sim._tissue
    cells = np.flatnonzero((t.state == tissue.CELL) & (t.age >= tissue.GROWTH_DUR))[:20]
    before = t.organelles.nucleolus_pose(cells)
    real = before[..., 2] > 0.0
    assert before[..., 3][real].std() > 0.3
    # Fine focusing (inside the depth of field of the layer) changes which ones are crisp
    sim.current_objectiv = 20
    view = sim._fov_transform()
    lower, upper = (_nucleoli_map(sim, view, z) for z in (-1.5, 1.5))
    assert (lower - upper).max() > 0.2 and (upper - lower).max() > 0.2
    for _ in range(30):
        sim.step(1.0)
    moved = np.hypot(*np.moveaxis(t.organelles.nucleolus_pose(cells)[..., :2] - before[..., :2], -1, 0))[real]
    assert 0.02 < np.median(moved) < 0.25


def test_daughters_are_not_perfect_circles():
    """Outline irregularity persists through abscission instead of fading to a sphere."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    i = _slot_about_to_round(sim)
    while sim._phase[i] != sim.PHASE_ABSCISSION or sim._scission_age[i] < 0.9 * sim._ABSCISSION_DUR:
        sim.step(1.0)
    sim.current_objectiv = 40
    sim.camera_offset = np.array([sim._mother_cx[i] - 256.0, sim._mother_cy[i] - 256.0])
    ox, oy, scale, H, W = sim._fov_transform()
    body = next(b for b in sim._monolayer_geometry(ox, oy, scale, H, W)["bodies"] if b["slot"] == i)
    d, _, shift = sim._lobe_geometry(i)
    x0, y0 = body["box"][:2]
    yy, xx = np.nonzero(np.abs(body["sdf"]) < 0.6 / scale)
    wx, wy = ox + (x0 + xx + 0.5) / scale - sim._mother_cx[i], oy + (y0 + yy + 0.5) / scale - sim._mother_cy[i]
    ax, ay = sim._ax_x[i], sim._ax_y[i]
    along, across = wx * ax + wy * ay - shift, wy * ax - wx * ay
    for sgn, r_lobe in zip((-1.0, 1.0), sim._lobe_radii(i)):
        s = along - sgn * d
        r = np.hypot(s, across)[s * sgn > 0.0] / r_lobe
        assert 0.015 < r.std() < 0.12


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sisters_crawl_apart_instead_of_sticking(seed):
    """After abscission the daughters retreat from each other and their contact peels open."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=seed)
    sim.auto_step = False
    central = np.hypot(sim._mother_cx - 256.0, sim._mother_cy - 256.0)
    i = int(np.argmin(np.where(sim._phase == sim.PHASE_INGRESSION, central, 1e9)))
    while sim._phase[i] != sim.PHASE_FLATTENING:
        sim.step(1.0)
    a, b = (int(k) for k in sim._slot_daughters[i])
    t = sim._tissue

    def gap_state():
        dist = float(np.hypot(t.x[a] - t.x[b], t.y[a] - t.y[b]))
        sim.current_objectiv = 40
        sim.camera_offset = np.array([0.5 * (t.x[a] + t.x[b]) - 256.0, 0.5 * (t.y[a] + t.y[b]) - 256.0])
        geo = sim._monolayer_geometry(*sim._fov_transform())
        ids = np.append(geo["view"]["ids"], -1)   # own == -1 (glass) maps to -1
        own = ids[geo["own"]]
        # Contact = pixels of one sister touching the other within 2 px
        A, B = own == a, own == b
        touch = sum(int((A & np.roll(B, s, ax)).sum()) for s in (-2, 2) for ax in (0, 1))
        return dist, touch

    d0, _ = gap_state()
    for _ in range(35):
        sim.step(1.0)
    d1, touching = gap_state()
    assert d1 > d0 + 5.0, f"sisters must move apart: {d0:.1f} -> {d1:.1f}"
    assert touching < 30, "the contact must have peeled open"
    for _ in range(80):
        sim.step(1.0)
    assert float(t.peel()[a]) == 0.0, "an ordinary junction may form again"


def test_nuclei_are_not_ellipses():
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    t = sim._tissue
    form = t.nuclear_outline(np.flatnonzero(t.state == tissue.CELL))
    rms = np.sqrt(0.5 * np.sum(form ** 2, axis=1))
    assert 0.03 < np.median(rms) < 0.08
    assert np.hypot(form[:, ::2], form[:, 1::2]).sum(axis=1).max() < 0.35, "envelope must stay convex-ish"


def test_grid_pair_search_matches_double_loop():
    """The grid finds the same pairs, in the same order, as testing every pair."""
    rng = np.random.default_rng(0)
    for n in (0, 1, 2, 40, 400):
        side = 60.0 * np.sqrt(max(n, 1))
        px, py = rng.uniform(-70.0, side, (2, n))
        pr = rng.uniform(1.0, 41.0, n)
        parent = np.arange(n)
        parent[1::10] = parent[0::10][:len(parent[1::10])]   # linked lobes never interact
        ia, ib = np.empty((2, 24 * n + 16), np.int64)
        m = tissue._neighbour_pairs(px, py, pr, parent, ia, ib)
        expected = [
            (a, b) for a in range(n) for b in range(a + 1, n)
            if parent[a] != parent[b]
            and np.hypot(px[b] - px[a], py[b] - py[a]) < 1.5 * tissue.CONTACT * (pr[a] + pr[b]) + 6.0
        ]
        assert list(zip(ia[:m].tolist(), ib[:m].tolist())) == expected


def test_default_config_can_focus_through_nuclei():
    """The Z stage of the shipped .cfg reaches the per-nucleolus depth rendering."""
    import virtual_microscope.engine.simulation_bridge as bridge_mod
    from virtual_microscope.backends import load_backend

    core, sim = load_backend("cleavage_furrow")
    bridge_mod.GLOBAL_BRIDGE._engine.stop()     # a still sample: only the focus may change
    sim.auto_step = False
    assert core.getFocusDevice() == "ZStage"
    view = sim._fov_transform()
    planes = {}
    for z in (-1.5, 0.0, 1.5):
        core.setPosition(z)
        assert sim.focal_plane == pytest.approx(z)
        sim._build_full_optical_fields(*view)
        planes[z] = sim._monolayer_geometry(*view)["nucl"].copy()
    for a, b in ((-1.5, 0.0), (0.0, 1.5), (-1.5, 1.5)):
        assert np.abs(planes[a] - planes[b]).max() > 0.1
    core.setPosition(0.0)
    sim._build_full_optical_fields(*view)
    assert np.array_equal(sim._monolayer_geometry(*view)["nucl"], planes[0.0])


# ── Layers, motion and dirt ──

def _bodies(sim, view) -> list[dict]:
    return sim._monolayer_geometry(*view)["bodies"]


def test_rendering_does_not_advance_the_sample():
    """Frames of an unchanged sample are identical, whatever was looked at in between."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=2)
    sim.auto_step = False
    view = sim._fov_transform()
    dic, myo = sim._render_bf(*view), sim._render_myosin(*view)
    sim._render_bf(100.0, 90.0, 4.0, 256, 256)
    assert np.array_equal(sim._render_bf(*view), dic)
    assert np.array_equal(sim._render_myosin(*view), myo)


def test_time_step_does_not_change_the_story():
    """The same minute passes in ten small steps or in one large one."""
    sims = {}
    for dt in (1.0, 0.1):
        sim = sims[dt] = cleavage_furrow.create_sim(n_cells=12, seed=4)
        sim.auto_step = False
        for _ in range(int(round(40.0 / dt))):
            sim.step(dt)
    a, b = sims[1.0], sims[0.1]
    assert a._time == pytest.approx(b._time)
    assert np.abs(a._ana_age - b._ana_age).max() < 2.5
    busy = (a._phase == b._phase) & np.isin(a._phase, (a.PHASE_INGRESSION, a.PHASE_ROUNDING))
    assert (a._phase == b._phase).mean() >= 0.75
    assert np.abs(a._ring_radius - b._ring_radius)[busy].max(initial=0.0) < 0.8
    assert np.array_equal(a._cytosol.at(1.0)[0].shape, b._cytosol.at(1.0)[0].shape)
    assert np.abs(a._cytosol.at(1.0)[0] - b._cytosol.at(1.0)[0]).max() < 1e-2


@pytest.mark.parametrize("mode", [0, 1])
def test_nothing_pops_while_cells_divide_bleb_and_leave(mode):
    """With short steps, no spot of the image changes abruptly, whatever event takes place."""
    cv2 = pytest.importorskip("cv2")
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    for _ in range(104):
        sim.step(1.0)
    n0 = sim._tissue.total_extrusions
    render = sim._render_bf if mode == 0 else sim._render_myosin
    view = sim._fov_transform()
    last, peak = render(*view).astype(np.float32), []
    for _ in range(100):
        sim.step(0.25)
        frame = render(*view).astype(np.float32)
        peak.append(float(cv2.blur(np.abs(frame - last), (9, 9)).max()))
        last = frame
    assert sim._tissue.total_extrusions > n0, "an extrusion must be part of the clip"
    assert max(peak) < (42.0 if mode == 0 else 16.0)
    assert max(peak) < 5.0 * np.median(peak)


@pytest.mark.parametrize("mode", [0, 1])
def test_no_isolated_jump_at_high_frame_rate(mode):
    """What moves keeps moving: no spot may change in one single step and rest before and after.

    This is what a flipped chromosome, a texture swapped at a change of phase or an organelle
    population switched on at a threshold looks like, however small it is.
    """
    cv2 = pytest.importorskip("cv2")
    sim = cleavage_furrow.create_sim(n_cells=12, seed=3)
    sim.auto_step = False
    for _ in range(590):
        sim.step(0.1)
    render = sim._render_bf if mode == 0 else sim._render_myosin
    maps, worst = [], 0.0
    last = None
    phases = {tuple(sim._phase)}
    for _ in range(180):
        sim.step(0.1)
        phases.add(tuple(sim._phase))
        frame = render(112.0, 122.0, 2.0, 512, 512).astype(np.float32)
        if last is not None:
            maps.append(cv2.resize(cv2.GaussianBlur(np.abs(frame - last), (0, 0), 2.0), (128, 128), interpolation=cv2.INTER_AREA))
        last = frame
        if len(maps) == 3:
            around = np.maximum(*(cv2.dilate(maps[k], np.ones((5, 5))) for k in (0, 2)))
            worst = max(worst, float(np.where(maps[1] > 7.0, maps[1] / (around + 1.5), 0.0).max()))
            maps.pop(0)
    assert len(phases) > 1, "the clip must contain a change of phase"
    assert worst < 3.5


def test_random_motion_is_smooth_and_independent_of_the_step():
    """Fluctuations have the same spread at any step size, and no kicks from frame to frame."""
    from virtual_microscope.backends.cleavage_furrow.tissue import _sway

    rng = np.random.default_rng(0)
    for dt in (0.1, 1.0, 8.0):
        x, v = rng.standard_normal((2, 4000, 2), dtype=np.float32)
        x0 = x.copy()
        for _ in range(int(round(16.0 / dt))):
            _sway(x, v, (10.0, 40.0), dt, rng)
        lag = 2.0 * 16.0 / np.array([10.0, 40.0])
        assert np.allclose(x.std(0), 1.0, atol=0.06) and np.allclose(v.std(0), 1.0, atol=0.06)
        assert np.allclose((x * x0).mean(0), (1.0 + lag) * np.exp(-lag), atol=0.08)
    # Successive displacements are almost the same: there is a velocity
    a = x.copy()
    _sway(x, v, (10.0, 40.0), 0.1, rng)
    b = x.copy()
    _sway(x, v, (10.0, 40.0), 0.1, rng)
    assert np.corrcoef((b - a).ravel(), (x - b).ravel())[0, 1] > 0.9


def test_raised_cells_press_against_each_other():
    """Two round cells share a contact face instead of showing through one another."""
    from virtual_microscope.backends.cleavage_furrow import bodies

    y, x = np.mgrid[0:80, 0:120].astype(np.float32)
    a, b = np.hypot(x - 45.0, y - 40.0) - 20.0, np.hypot(x - 75.0, y - 40.0) - 20.0
    a, b = a.astype(np.float32), b.astype(np.float32)
    assert ((a < 0) & (b < 0)).sum() > 100
    pa, pb = a.copy(), b.copy()
    bodies.press(pa, pb, 1.0, 1.0)
    assert ((pa < 0) & (pb < 0)).sum() == 0
    assert pa[40, 58] < 0 < pa[40, 62] and pb[40, 62] < 0 < pb[40, 58]
    assert np.allclose(pa[:, :40], a[:, :40]), "the far side keeps its shape"
    # A cell that has almost flattened yields to a round one
    pa, pb = a.copy(), b.copy()
    bodies.press(pa, pb, 0.02, 1.0)
    assert np.abs(pb - b).max() < 0.6 and pa[40, 58] > 0


def test_chromosomes_congress_wobble_and_part():
    """Scattered after envelope breakdown, a restless plate in metaphase, then two sets."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    i = _slot_about_to_round(sim)

    def spread() -> tuple[float, float]:
        s = sim._spindle(i)
        seg, _ = sim._chromosomes.segments(
            i, s["R"], s["axis"], float(sim._division_axis[i]), 10.0, float(sim._nebd_age[i]), sim._time, s["anaphase"], s["dch"], s["compact"])
        along = seg[:, ::2].mean(1) * np.cos(s["axis"]) + seg[:, 1::2].mean(1) * np.sin(s["axis"])
        return float(np.abs(along).mean()), s["axis"]

    while sim._phase[i] != sim.PHASE_ROUNDING or sim._nebd_age[i] <= 0.0:
        sim.step(1.0)
    scattered, _ = spread()
    axes = []
    while sim._phase[i] == sim.PHASE_ROUNDING:
        sim.step(1.0)
        if sim._meta_age[i] > 8.0:
            plate, axis = spread()
            axes.append(axis)
    assert plate < 0.6 * scattered, "chromosomes must congress to a plate"
    assert 0.05 < np.ptp(axes) < 0.7, "the metaphase spindle rocks"
    assert np.abs(np.diff(axes)).max() < 0.12, "but it does so smoothly"
    for _ in range(18):
        sim.step(1.0)
    apart, _ = spread()
    assert apart > 3.0 * plate, "sisters segregate in anaphase"


def test_blebbistatin_stops_the_furrow_but_not_the_chromosomes():
    sim = cleavage_furrow.create_sim(n_cells=12, seed=1)
    sim.auto_step = False
    i = _slot_about_to_round(sim)
    while sim._phase[i] != sim.PHASE_INGRESSION:
        sim.step(1.0)
    sim.state_devices["Perfusion"] = {"label": "Drug"}
    sim.step(1.0)
    ring = float(sim._ring_radius[i])
    for _ in range(25):
        sim.step(1.0)
    assert sim._ring_radius[i] == ring
    s = sim._spindle(i)
    assert s["anaphase"] == 1.0 and s["dch"][0] > 0.4 * s["R"]


def test_dust_stays_with_the_camera_and_debris_with_the_sample():
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    H, W = sim.viewport_height, sim.viewport_width
    light = sim._illumination(0, H, W).copy()
    x = sim._litter.x.copy()
    sim.camera_offset = sim.camera_offset + 40.0
    assert np.array_equal(sim._illumination(0, H, W), light)
    assert np.array_equal(sim._litter.x, x)
    # Dirt and shading never dominate the picture
    assert 0.0 < 1.0 - light.min() < 0.25 and light.std() < 0.08
    # The pump carries floating particles along, not those lying on the cells
    lying = ~sim._litter.adrift
    sim.state_devices["Perfusion"] = {"label": "Fast"}
    for _ in range(8):
        sim.step(1.0)
    moved = sim._litter.x - x
    assert np.median(moved[~lying][moved[~lying] > 0]) > 5.0
    assert np.abs(moved[lying]).max() < 5.0


def test_ground_truth_outlines_match_the_image():
    """Borders of the label map lie on visible edges: students can score a segmentation."""
    sim = cleavage_furrow.create_sim(n_cells=12, seed=0)
    sim.auto_step = False
    sim.current_objectiv = 20
    view = sim._fov_transform()
    myo = sim._render_myosin(*view).astype(np.float32)
    own = sim._monolayer_geometry(*view)["own"]
    border = np.zeros(own.shape, bool)
    border[:, 1:] |= own[:, 1:] != own[:, :-1]
    border[1:] |= own[1:] != own[:-1]
    inside = ~border
    for s in range(1, 7):
        for ax in (0, 1):
            inside &= ~np.roll(border, s, ax) & ~np.roll(border, -s, ax)
    assert myo[border].mean() > 1.3 * np.median(myo[inside])
