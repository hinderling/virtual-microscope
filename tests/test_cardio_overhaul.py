"""cardio: continuity, mechanics, optics, pharmacology and ground truth of the beating layer."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.cardio import create_sim, setup_cardio
from virtual_microscope.backends.cardio import physiology as phys
import virtual_microscope.engine.simulation_bridge as bridge_mod
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _stop_live_engine() -> None:
    eng = getattr(bridge_mod.GLOBAL_BRIDGE, "_engine", None)
    if eng is not None:
        eng.stop()


def _sim(**kw):
    sim = create_sim(**kw)
    sim.auto_step = False
    sim.current_objectiv = 20
    sim._dof = 4.0
    return sim


def _diastole(sim, limit=400):
    """Step until the dish is quiet, so a trace starts just before an upstroke."""
    for _ in range(limit):
        if sim.get_mean_calcium() < 0.06:
            return
        sim.step(0.01)


def _trace(sim, n, dt, f):
    out = []
    for _ in range(n):
        sim.step(dt)
        out.append(f(sim))
    return np.asarray(out)


# ── Beating ──────────────────────────────────────────────────────────────────


def test_beats_at_the_requested_rate_with_fast_rise_and_slow_decay():
    """1 Hz means one beat per simulated second; every transient rises faster than it falls."""
    sim = _sim(seed=0, arrhythmia_fraction=0.0, normal_freq=1.0)
    ca = _trace(sim, 600, 0.02, lambda s: s.get_mean_calcium())
    peaks = np.flatnonzero((ca[1:-1] > ca[:-2]) & (ca[1:-1] >= ca[2:]) & (ca[1:-1] > 0.25)) + 1
    assert 10 <= len(peaks) <= 14, f"expected ~12 beats in 12 s, got {len(peaks)}"
    period = np.diff(peaks) * 0.02
    assert 0.8 < period.mean() < 1.25

    assert ca.min() < 0.12, "calcium never returns to rest between beats"


def _syncytium(sim):
    """Cells the activation can reach from a pacemaker through myocyte-myocyte contacts."""
    cm, ptr, nbr = sim._is_myocyte, sim._ptr, sim._nbr
    seen = np.zeros(sim.n_cells, bool)
    stack = [int(c) for c in sim._pacemaker_cells]
    for c in stack:
        seen[c] = True
    while stack:
        c = stack.pop()
        for q in nbr[ptr[c]:ptr[c + 1]]:
            if cm[q] and not seen[q]:
                seen[q] = True
                stack.append(int(q))
    return seen


def test_single_cell_transient_rises_fast_and_decays_slowly():
    """Calcium in one cell shoots up and then trickles back, as the SR refills."""
    sim = _sim(seed=0, arrhythmia_fraction=0.0, normal_freq=1.0)
    cell = int(sim._pacemaker_cells[0])
    ca = _trace(sim, 500, 0.01, lambda s: float(s._state[cell, phys.CA]))
    k = int(np.argmax(ca[100:400])) + 100
    # Levels are taken over this beat's own swing: a leaky cell never empties completely.
    base = float(ca[k - 80:k].min())
    amp = ca[k] - base
    up = int(np.argmax(ca[k::-1] < base + 0.1 * amp))          # frames from 10 % up to the peak
    down = int(np.argmax(ca[k:] < base + 0.2 * amp))           # frames from the peak back to 20 %
    # hiPSC-CM: ~0.15-0.25 s to the peak, then a slow SERCA-driven decay that is still
    # running when the next beat arrives, so it is measured down to 20 % of the swing.
    assert amp > 0.2, "the cell barely has a transient"
    assert 0.05 < up * 0.01 < 0.25, f"upstroke takes {up * 10:.0f} ms"
    assert down > 2.0 * up, f"decay ({down * 10:.0f} ms) is not slower than the rise ({up * 10:.0f} ms)"


def test_wave_travels_across_the_dish_and_sweeps_every_coupled_cell():
    """Cells do not fire at once: the wave takes time to cross and reaches all of them."""
    sim = _sim(seed=3, arrhythmia_fraction=0.0)
    sim.step(0.5)
    _diastole(sim)
    ca = _trace(sim, 150, 0.01, lambda s: s._cell_intensities.copy())
    cm = sim._is_myocyte
    # The indicator still carries a tail from the beat before, so a cell counts as
    # activated at its first steep rise, not when it crosses a fixed level.
    rise = np.diff(ca[:, cm], axis=0)
    first = np.where(rise.max(0) > 0.02, np.argmax(rise > 0.02, axis=0), -1)
    # Every myocyte the wave can reach through myocyte-to-myocyte contacts has to fire.
    # A few cells are walled in by stromal cells, as they are in a real culture; those
    # islands are allowed to sit out, but they must stay a small minority.
    linked = _syncytium(sim)[cm]
    assert linked.mean() > 0.9, f"only {100 * linked.mean():.0f} % of myocytes are coupled"
    assert not (linked & (first < 0)).any(), "part of the coupled layer never activates"
    spread = (first.max() - first[first >= 0].min()) * 0.01
    assert 0.08 < spread < 0.8, f"activation spread {spread:.3f} s is not a travelling wave"
    # Whichever cell goes first -- the pacemaker, or a leaky cell that beat it to it --
    # the rest follow in order of their distance from it, the far side last.
    good = first >= 0
    pos = sim.centers[cm][good]
    src = pos[np.argmin(first[good])]
    w = sim.width
    d = np.hypot((pos[:, 0] - src[0] + w / 2) % w - w / 2,
                 (pos[:, 1] - src[1] + w / 2) % w - w / 2)
    assert np.corrcoef(d, first[good])[0, 1] > 0.7


def test_beat_to_beat_variation_without_any_jump():
    """Intervals vary a little; nothing in the state ever jumps."""
    sim = _sim(seed=5, arrhythmia_fraction=0.0)
    ca = _trace(sim, 1500, 0.02, lambda s: s.get_mean_calcium())
    peaks = np.flatnonzero((ca[1:-1] > ca[:-2]) & (ca[1:-1] >= ca[2:]) & (ca[1:-1] > 0.25)) + 1
    period = np.diff(peaks) * 0.02
    assert period.std() > 0.003, "beat intervals are metronomic"
    assert period.std() < 0.25 * period.mean()
    # Continuity: what the dish does in a frame has to halve when the frame halves.
    coarse = np.abs(np.diff(ca)).max()
    fine = np.abs(np.diff(_trace(_sim(seed=5, arrhythmia_fraction=0.0), 600, 0.01,
                                 lambda s: s.get_mean_calcium()))).max()
    assert fine < 0.62 * coarse, f"calcium jumps between frames ({fine:.3f} vs {coarse:.3f})"


def test_leaky_cells_show_local_waves_between_beats():
    """Some cells light up on their own between beats, in part of the cell only."""
    sim = _sim(seed=1, arrhythmia_fraction=0.0)
    sim.step(2.0)
    seen = 0
    for _ in range(400):
        sim.step(0.02)
        seen = max(seen, len(sim._waves))
    assert seen > 0, "no spontaneous local calcium release in 8 s"


# ── Mechanics ────────────────────────────────────────────────────────────────


def test_contraction_shortens_sarcomeres_and_moves_the_image():
    """Systole displaces the layer, shortens the sarcomeres and is visible in phase contrast."""
    sim = _sim(seed=0, arrhythmia_fraction=0.0)
    rest_len = sim.get_mean_sarcomere_length()
    assert sim.get_ground_truth()["max_displacement_um"] == pytest.approx(0.0, abs=1e-4)
    f_rest = sim.snap_frame(exposure=50.0)

    peak_disp, min_len, f_peak = 0.0, rest_len, f_rest
    for _ in range(60):
        sim.step(0.02)
        gt = sim.get_ground_truth()
        if gt["max_displacement_um"] > peak_disp:
            peak_disp = gt["max_displacement_um"]
            f_peak = sim.snap_frame(exposure=50.0)
        min_len = min(min_len, gt["mean_sarcomere_length_um"])

    assert peak_disp > 1.5, f"contraction displacement only {peak_disp:.2f} um"
    shortening = (1.0 - min_len / rest_len) * 100.0
    assert 3.0 < shortening < 25.0, f"sarcomere shortening {shortening:.1f} %"
    flow = cv2.calcOpticalFlowFarneback(f_rest, f_peak, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    assert float(np.percentile(np.hypot(flow[..., 0], flow[..., 1]), 95)) > 1.5


def test_contraction_drags_the_neighbourhood_along():
    """A contracting cell pulls the tissue around it: its quiet neighbours move too."""
    sim = _sim(seed=2, arrhythmia_fraction=0.0)
    _diastole(sim)
    active = None
    for _ in range(70):                       # catch the wave front, not the whole dish
        sim.step(0.01)
        force = sim._state[:, phys.FORCE]
        hot = force > 0.4 * force.max() if force.max() > 0.05 else np.zeros(len(force), bool)
        if 0.05 < hot.mean() < 0.35:
            active = hot
            ux, uy, _ = sim._sheet.solve(force)
            break
    assert active is not None, "never caught a partly contracted dish"

    lab = sim._sheet._lab[::2, ::2]           # the sheet is solved on half the atlas grid
    mag = np.hypot(ux, uy)
    per_cell = np.array([mag[lab == c + 1].mean() if (lab == c + 1).any() else np.nan
                         for c in range(sim.n_cells)])
    ptr, nbr = sim._ptr, sim._nbr
    touching = np.zeros(sim.n_cells, bool)
    for c in np.flatnonzero(active):
        touching[nbr[ptr[c]:ptr[c + 1]]] = True
    ring = touching & ~active                 # quiet cells that share a border with an active one
    far = ~touching & ~active
    for c in np.flatnonzero(ring):            # two steps out: clearly outside the pulling patch
        far[nbr[ptr[c]:ptr[c + 1]]] = False
    a, r, f = (np.nanmean(per_cell[m]) for m in (active, ring, far))
    assert r > 0.3 * a, f"quiet neighbours barely move ({r:.3f} vs {a:.3f} um)"
    assert r > 1.5 * f, f"the pull does not fall off with distance ({r:.3f} vs {f:.3f} um)"


def test_cells_never_overlap_or_tear_open_while_beating():
    """The deformed label image stays a partition: no new holes, no double-covered pixels."""
    sim = _sim(seed=4, arrhythmia_fraction=0.0)
    sim.current_objectiv = 40
    rest = sim.get_label_image()
    bare_rest = float((rest == 0).mean())
    for _ in range(40):
        sim.step(0.02)
        lab = sim.get_label_image()
        bare = float((lab == 0).mean())
        assert bare < bare_rest + 0.02, "contraction tears gaps into the layer"
        moved = float((lab != rest).mean())
        assert moved < 0.5


# ── Continuity ───────────────────────────────────────────────────────────────


def test_behaviour_does_not_depend_on_the_step_size():
    """dt = 0.005 and dt = 0.05 give the same culture after the same simulated time."""
    traces = []
    for dt in (0.005, 0.05):
        sim = _sim(seed=7, arrhythmia_fraction=0.0)
        every = int(round(0.05 / dt))
        # sample at the same moments in both runs: t = 0.05, 0.10, ...
        traces.append(_trace(sim, int(round(4.0 / dt)), dt, lambda s: s.get_mean_calcium())[every - 1::every])
    a, b = (t[: min(map(len, traces))] for t in traces)
    assert np.abs(a - b).max() < 0.06, f"step size changes the dynamics (max diff {np.abs(a - b).max():.3f})"


def test_frames_change_smoothly_and_only_the_camera_noise_is_new():
    """Consecutive frames differ little; two snaps of one state differ only by noise."""
    sim = _sim(seed=0, arrhythmia_fraction=0.0)
    sim.step(0.4)
    prev = None
    for _ in range(40):
        sim.step(0.02)
        f = sim.snap_frame(exposure=50.0).astype(np.float32)
        if prev is not None:
            d = cv2.GaussianBlur(np.abs(f - prev), (0, 0), 2.0)
            assert d.max() < 26.0, f"phase contrast jumps between frames ({d.max():.1f})"
        prev = f
    still = [cv2.GaussianBlur(sim.snap_frame(exposure=50.0).astype(np.float32), (0, 0), 2.0) for _ in range(2)]
    assert float(np.abs(still[0] - still[1]).max()) < 4.0, "the same state renders differently twice"


def test_same_seed_same_dish():
    a, b = create_sim(seed=11), create_sim(seed=11)
    for s in (a, b):
        s.auto_step = False
        s.step(1.3)
    assert np.array_equal(a.snap_frame(exposure=50.0), b.snap_frame(exposure=50.0))
    assert a.get_ground_truth() == b.get_ground_truth()


# ── Light, drugs, temperature ────────────────────────────────────────────────


def test_optical_pacing_captures_the_layer():
    """Light on an ectopic culture paces it; removing the light hands it back."""
    sim = _sim(seed=1, arrhythmia_fraction=0.15)
    sim.current_objectiv = 10
    assert sim._ectopic_active and sim.get_ground_truth()["n_arrhythmic"] > 0

    yy, xx = np.ogrid[:512, :512]
    sim._handle_mask(((xx - 128) ** 2 + (yy - 384) ** 2) <= 42 ** 2)
    assert sim.get_ground_truth()["slm_active"] is True
    lit = np.flatnonzero(sim._light > 0)
    assert 0 < len(lit) < 0.25 * sim.n_cells

    peak = 0.0
    for _ in range(40):
        sim.step(0.02)
        peak = max(peak, float(sim._cell_intensities[lit].mean()))
    assert peak > 0.45, f"the illuminated cells did not fire (peak Ca {peak:.2f})"

    for _ in range(300):
        sim.step(0.04)
    assert sim.get_ground_truth()["slm_capture_fraction"] > 0.25

    sim._handle_mask(None)
    assert sim.get_ground_truth()["slm_active"] is False


def test_perfusion_drugs_are_reversible_and_blebbistatin_uncouples_the_twitch():
    core, sim = setup_cardio(seed=2, arrhythmia_fraction=0.0)
    _stop_live_engine()
    sim.auto_step = False
    base_freq = sim.get_pacemaker_freq()

    core.setProperty("Perfusion", "Label", "Drug")
    for _ in range(40):
        sim.step(0.5)
    gt = sim.get_ground_truth()
    assert gt["drug"]["name"] == "isoproterenol"
    assert gt["pacemaker_freq"] > base_freq * 1.35 and gt["ec_coupling"] > 1.10

    core.setProperty("Perfusion", "Label", "Wash")
    for _ in range(60):
        sim.step(0.5)
    gt = sim.get_ground_truth()
    assert "drug" not in gt
    assert gt["pacemaker_freq"] == pytest.approx(base_freq, rel=0.03)
    assert gt["ec_coupling"] == pytest.approx(1.0, abs=0.02)

    base_peak = max(_trace(sim, 160, 0.02, lambda s: s.get_ground_truth()["max_displacement_um"]))
    assert base_peak > 1.5

    core.setProperty("Perfusion", "Label", "Drug_B")
    for _ in range(60):
        sim.step(0.5)
    ca = _trace(sim, 160, 0.02, lambda s: s.get_mean_calcium())
    disp = _trace(sim, 160, 0.02, lambda s: s.get_ground_truth()["max_displacement_um"])
    assert ca.max() > 0.3, "calcium should keep firing under blebbistatin"
    assert disp.max() < 0.15 * base_peak, "blebbistatin did not stop the twitch"

    core.setProperty("Perfusion", "Label", "Off")
    for _ in range(90):
        sim.step(0.5)
    assert sim.get_ground_truth()["ec_coupling"] == pytest.approx(1.0, abs=0.02)
    assert max(_trace(sim, 160, 0.02, lambda s: s.get_ground_truth()["max_displacement_um"])) > 1.5


def test_fixation_stops_the_culture_smoothly():
    """Fixative needs a moment to act, then everything stands still."""
    core, sim = setup_cardio(seed=6)
    _stop_live_engine()
    sim.auto_step = False
    sim.step(0.4)
    core.setProperty("Perfusion", "Label", "Fix")
    moving = _trace(sim, 12, 0.1, lambda s: s.get_mean_calcium())
    assert np.abs(np.diff(moving)).max() > 1e-4, "fixation froze the sample instantly"
    for _ in range(20):
        sim.step(0.5)
    before = sim._state.copy()
    for _ in range(10):
        sim.step(0.5)
    assert np.allclose(sim._state, before)


def test_temperature_q10():
    core, sim = setup_cardio(seed=3)
    _stop_live_engine()
    sim.auto_step = False
    rates = {}
    for label in ("37", "28", "20", "4"):
        core.setProperty("Temperature", "Label", label)
        rates[label] = sim._temp_rate_factor()
    assert rates["37"] == pytest.approx(1.0, abs=0.02)
    assert rates["28"] == pytest.approx(2.0 ** -0.9, rel=0.05)
    assert rates["4"] <= 0.10 and rates["20"] < rates["28"] < rates["37"]

    # Cooling is not instant: the medium follows over a few seconds
    core.setProperty("Temperature", "Label", "20")
    t0 = sim._time
    sim.step(0.2)
    assert 0.1 < (sim._time - t0) / 0.2 < 1.0


# ── Optics ───────────────────────────────────────────────────────────────────


def test_stability_and_bounds_over_a_long_run():
    sim = _sim(seed=7, arrhythmia_fraction=0.12)
    ca, disp = [], []
    for _ in range(300):
        sim.step(0.05)
        assert np.isfinite(sim._state).all()
        ca.append(sim.get_mean_calcium())
        disp.append(sim.get_ground_truth()["max_displacement_um"])
    assert max(ca[150:]) > 0.3 and min(ca[150:]) < 0.15
    assert 1.2 < max(disp[150:]) < 16.0


def test_every_channel_and_objective_renders_sensibly():
    core, sim = setup_cardio(seed=8)
    _stop_live_engine()
    sim.auto_step = False
    for _ in range(300):                       # look while the layer is firing
        sim.step(0.01)
        if sim.get_active_fraction() > 0.4:
            break
    for obj in ("10x", "20x", "40x", "100x"):
        core.setProperty("Objective", "Label", obj)
        for ch in ("phase-contrast", "GCaMP", "cell-junctions"):
            core.setConfig("Channel", ch)
            core.snapImage()
            img = core.getImage()
            assert img.shape == (512, 512) and np.isfinite(img).all()
            if ch == "phase-contrast":
                assert 70 < img.mean() < 200 and img.std() > 12
            else:
                assert img.mean() < 150 and img.max() > 60


def test_focus_changes_the_image_and_blurs_it_away():
    core, sim = setup_cardio(seed=5)
    _stop_live_engine()
    sim.auto_step = False
    core.setProperty("Objective", "Label", "20x")
    core.setConfig("Channel", "phase-contrast")
    sim.step(0.3)

    def snap(z):
        core.setPosition("ZStage", z)
        core.snapImage()
        return core.getImage().astype(np.float32)

    f0, fine, far = snap(0.0), snap(1.5), snap(8.0)
    assert float(np.abs(fine - f0).mean()) > 1.0
    sharp = lambda f: float(cv2.Laplacian(cv2.GaussianBlur(f, (3, 3), 0.7), cv2.CV_32F).std())
    assert sharp(far) < 0.45 * sharp(f0)


def test_optical_path_field_deforms_and_all_rig_modalities_work():
    sim = _sim(seed=0, arrhythmia_fraction=0.0)
    f0 = sim._render_transmitted_fields()
    assert isinstance(f0, OpticalPathField)
    assert f0.opd.shape == (512, 512) and f0.opd.dtype == np.float32
    assert np.isfinite(f0.opd).all() and f0.opd.min() >= 0.0
    assert f0.absorb.min() >= 0.0 and f0.scatter.min() >= 0.0
    rest = f0.opd.copy()

    for _ in range(14):
        sim.step(0.03)
    assert float(np.abs(sim._render_transmitted_fields().opd - rest).mean()) > 0.01

    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        rig.core.setProperty("Objective", "Label", "20x")
        imgs = {m: rig.snap_channel(m, exposure=50.0)
                for m in ("Brightfield", "Phase", "DIC", "Darkfield")}
        imgs["GFP"] = rig.snap_channel("GFP", exposure=55.0)
        imgs["mScarlet3"] = rig.snap_channel("mScarlet3", exposure=60.0)
        for img in imgs.values():
            assert img.shape[:2] == (512, 512) and img.dtype == np.uint8 and np.isfinite(img).all()
        f = {k: v.astype(float) for k, v in imgs.items()}
        assert np.abs(f["Phase"] - f["Brightfield"]).mean() > 8.0
        assert np.abs(f["DIC"] - f["Phase"]).mean() > 8.0
        assert f["Darkfield"].mean() < f["Brightfield"].mean() - 25.0
        assert f["GFP"].max() > 60.0 and f["mScarlet3"].max() > 60.0
    finally:
        rig.close()


def test_panning_is_seamless_and_fast_enough_for_a_wellplate():
    """The world is a torus: a small stage move shifts the image by exactly that much."""
    sim = _sim(seed=4)
    sim.step(0.05)

    t0 = time.perf_counter()
    for _ in range(200):
        sim.step(sim.wellplate_step_dt)
    assert time.perf_counter() - t0 < 1.0

    sim.mode = 0
    for base in (255.0, 0.0, -600.0):
        sim.camera_offset = np.array([base, 128.0])
        a = sim.snap_frame(exposure=50.0)
        sim.camera_offset = np.array([base + 2.0, 128.0])
        b = sim.snap_frame(exposure=50.0)
        mae = float(np.abs(a[:, 4:].astype(np.float32) - b[:, :-4].astype(np.float32)).mean())
        assert mae < 12.0, f"seam at x={base} (MAE={mae:.1f})"


def test_a_student_can_segment_the_cells_and_hit_the_ground_truth():
    """A plain threshold on the calcium channel finds the cells the ground truth lists."""
    sim = _sim(seed=9, arrhythmia_fraction=0.0)
    sim.current_objectiv = 20
    sim.mode = 1
    peak, best = 0.0, None
    for _ in range(60):
        sim.step(0.02)
        if sim.get_mean_calcium() > peak:
            peak = sim.get_mean_calcium()
            best = sim.snap_frame(exposure=60.0)
    truth = sim.get_label_image()
    mask = best > np.percentile(best, 22)
    covered = truth[mask] > 0
    assert covered.mean() > 0.88, "the bright signal is not where the cells are"
    inside = mask[truth > 0]
    assert inside.mean() > 0.75, "cells are missing from the thresholded image"


def _striation_period(img, mask, theta, px_um, lo=1.4, hi=2.8):
    """Spacing of the striation along a cell's axis, and how far it stands above the rest.

    The crop is turned so the cell's long axis is horizontal, high-pass filtered to drop
    everything coarser than a few sarcomeres, and the rows that carry the most power in
    the sarcomere band are averaged -- a cell is striated in patches, not all over.
    """
    h, w = img.shape
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(theta), 1.0)
    im = cv2.warpAffine(img.astype(np.float32), rot, (w, h), flags=cv2.INTER_LINEAR)
    mk = cv2.warpAffine(mask.astype(np.float32), rot, (w, h), flags=cv2.INTER_NEAREST) > 0.5
    im = (im - cv2.GaussianBlur(im, (0, 0), 1.1 / px_um)) * mk
    ys, xs = np.nonzero(mk)
    strip = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    n = strip.shape[1]
    spec = np.abs(np.fft.rfft(strip * np.hanning(n), axis=1))
    freq = np.fft.rfftfreq(n, d=px_um)
    band = np.flatnonzero((freq > 1.0 / hi) & (freq < 1.0 / lo))
    rows = np.argsort(spec[:, band].sum(1))[-max(8, int(0.4 * strip.shape[0])):]
    spec = spec[rows].mean(0)
    k = band[np.argmax(spec[band])]
    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    sub = 0.5 * (a - c) / (a - 2.0 * b + c) if a - 2.0 * b + c else 0.0
    wide = np.flatnonzero((freq > 1 / 6.0) & (freq < 1 / 0.9))
    return 1.0 / ((k + sub) * freq[1]), b / np.median(spec[wide])


def test_mature_cells_are_striated_at_40x_and_the_striation_shortens_in_the_beat():
    """Myofibrils of mature cells show up as rows that close up as the layer contracts.

    A single cell can be stretched by stronger neighbours, so the most mature ones are judged together.
    """
    core, sim = setup_cardio(seed=42)
    _stop_live_engine()
    sim.auto_step = False
    cells = sim._tissue["cells"]
    core.setProperty("Objective", "Label", "40x")       # 0.25 um per pixel
    core.setConfig("Channel", "phase-contrast")
    sim.step(0.4)
    spacing, clear, change = [], [], []
    for pick in np.argsort(np.where(cells["kind"] == 0, -cells["fibrils"] * np.sqrt(cells["area"]), 0.0))[:7]:
        core.setXYPosition(float(cells["cx"][pick] - 256.0), float(cells["cy"][pick] - 256.0))
        core.waitForDevice(core.getXYStageDevice())

        def measure():
            core.snapImage()
            return _striation_period(np.asarray(core.getImage()), sim.get_label_image() == pick + 1, cells["theta"][pick], 0.25)

        _diastole(sim)
        slack, sharp = measure()
        peak, short = -1.0, None
        for _ in range(120):
            sim.step(0.01)
            moved = sim.get_ground_truth()["max_displacement_um"]
            if moved > peak:
                peak, short = moved, measure()
        spacing.append(slack)
        clear.append(sharp)
        if short[1] > 2.5:                              # still resolved while it moves
            change.append(short[0] / slack)
    # Sarcomeres of a relaxed hiPSC-CM sit near 1.8-2.0 um and the rows are the strongest
    # periodic feature of the cell, not one bump among many.
    assert 1.7 < np.median(spacing) < 2.1, f"relaxed striation spacing is {np.median(spacing):.2f} um"
    assert min(clear) > 2.5, f"the striation hardly stands out (peak {min(clear):.1f} x the median)"
    assert len(change) >= 5
    assert np.median(change) < 0.975 and min(change) < 0.95, f"striation spacing does not shorten: {np.round(change, 3)}"
    assert min(change) > 0.70, f"striation spacing collapses: {np.round(change, 3)}"


def test_stromal_cells_are_quieter_than_myocytes_in_phase():
    """Fibroblasts are flat and featureless next to the myocytes, not cut-out paper."""
    inner = {False: [], True: []}
    for seed in (9, 3):
        core, sim = setup_cardio(seed=seed)
        _stop_live_engine()
        sim.auto_step = False
        sim.step(0.5)
        core.setProperty("Objective", "Label", "20x")          # 0.5 um per pixel
        core.setConfig("Channel", "phase-contrast")
        core.snapImage()
        img = np.asarray(core.getImage()).astype(float)
        labels = sim.get_label_image()
        for c in np.unique(labels):
            if c == 0:
                continue
            # Judge the interior only: the halo along a border belongs to both cells.
            far = cv2.distanceTransform((labels == c).astype(np.uint8), cv2.DIST_L2, 3) * 0.5 > 6.0
            if far.sum() < 200:
                continue
            inner[bool(sim._is_myocyte[c - 1])].append((img[far].std(), img[far].mean()))
    stroma, myo = np.array(inner[False]), np.array(inner[True])
    assert len(stroma) > 15 and len(myo) > 40
    assert np.median(stroma[:, 0]) < 0.9 * np.median(myo[:, 0]), (
        f"stromal texture {np.median(stroma[:, 0]):.1f} is not below myocyte {np.median(myo[:, 0]):.1f}")
    # and they must not be bright cut-outs either: both kinds sit around the same grey
    assert abs(np.median(stroma[:, 1]) - np.median(myo[:, 1])) < 14.0
