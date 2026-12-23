"""Tests for FUCCI 3-color continuous mitosis & Far-Red H2B-miRFP670 dynamics."""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np

from virtual_microscope.backends.fucci import create_sim, setup_fucci
from virtual_microscope.backends.fucci.showcase import create_showcase_images
from virtual_microscope._showcase_utils import snap_channel, to_gray


def test_fucci_h2b_channel_config_and_snap():
    """fucci.cfg exposes phase-contrast, mCherry-Cdt1, mVenus-Geminin, and H2B-miRFP670."""
    core, sim = setup_fucci(n_cells=40, seed=42)
    channels = set(core.getAvailableConfigs("Channel"))
    assert {"phase-contrast", "mCherry-Cdt1", "mVenus-Geminin", "H2B-miRFP670"}.issubset(channels)

    # Verify FPbase-accurate filter/LED assignment for Far-Red H2B-miRFP670
    core.setConfig("Channel", "H2B-miRFP670")
    assert core.getProperty("LED", "Label") == "RED"
    assert core.getProperty("Filter Wheel", "Label") == "miRFP670(642/670)"
    h2b_img = core.snap()
    assert h2b_img.dtype == np.uint8
    assert h2b_img.shape == (512, 512)
    assert float(h2b_img.max()) > 80.0

    # Existing FUCCI channels remain intact and non-empty
    for ch in ("phase-contrast", "mCherry-Cdt1", "mVenus-Geminin"):
        core.setConfig("Channel", ch)
        img = core.snap()
        assert img.dtype == np.uint8
        assert img.shape == (512, 512)
        assert float(img.max()) > 40.0


def test_fucci_continuous_mitosis_stages_and_zero_pop_handoff():
    """Chromatin condenses in prophase/metaphase, splits in anaphase, and hands off
    to two G1 daughter nuclei with sub-pixel continuity (< 1.0 px) at division."""
    sim = create_sim(n_cells=60, seed=7)
    sim.enable_fucci_reporter(
        g1_duration=30, s_duration=15, g2_duration=10, m_duration=10, core=None,
    )
    for _ in range(10):
        sim.step(dt=1.0)

    # Pick an interior cell far from boundaries; no other (bright) mitosis or corpse may be in its ROI
    pos = np.asarray(sim.cell_centroids)
    dists = np.where(sim.alive, np.hypot(pos[:, 0].clip(-1e4, 1e4) - 256.0, pos[:, 1].clip(-1e4, 1e4) - 256.0), 1e9)
    for k in np.flatnonzero(sim.alive & ((sim._fucci_phase == 3) | sim._apo_active | (sim._fucci_timer < 5.0))):
        dists[np.hypot(*(pos - pos[k]).clip(-1e4, 1e4).T) < 50.0] = 1e9
    target = int(np.argmin(dists))

    def _roi_peak(img: np.ndarray, cx: float, cy: float, r: int = 24) -> float:
        g = to_gray(img)
        x0, x1 = max(0, int(round(cx)) - r), min(512, int(round(cx)) + r + 1)
        y0, y1 = max(0, int(round(cy)) - r), min(512, int(round(cy)) + r + 1)
        return float(g[y0:y1, x0:x1].max())

    def _pt_mean(img: np.ndarray, x: float, y: float, r: int = 3) -> float:
        g = to_gray(img)
        x0, x1 = max(0, int(round(x)) - r), min(512, int(round(x)) + r + 1)
        y0, y1 = max(0, int(round(y)) - r), min(512, int(round(y)) + r + 1)
        return float(g[y0:y1, x0:x1].mean())

    # 1. Interphase G2 baseline
    sim._fucci_phase[target] = 2
    sim._fucci_timer[target] = 5.0
    sim._apply_fucci_intensities()
    sim._invalidate_fucci_cache()
    cx, cy = float(sim.cell_centroids[target, 0]), float(sim.cell_centroids[target, 1])
    h2b_g2 = snap_channel(sim, mode=sim._h2b_mode_id, exposure=50.0)
    peak_g2 = _roi_peak(h2b_g2, cx, cy)

    # 2. Metaphase (u = 0.44): strong chromatin condensation + cytoplasmic Geminin dispersion
    sim._fucci_phase[target] = 3
    sim._fucci_timer[target] = 4.4
    sim._apply_fucci_intensities()
    sim._invalidate_fucci_cache()
    h2b_meta = snap_channel(sim, mode=sim._h2b_mode_id, exposure=50.0)
    peak_meta = _roi_peak(h2b_meta, cx, cy)
    assert peak_meta > peak_g2 * 1.25, f"Expected metaphase condensation: {peak_meta} vs {peak_g2}"
    assert sim._fucci_mitotic_blend[target] > 0.9
    assert sim._geminin_intensity[target] > 0.9

    # 3. Late Anaphase (u = 0.70): sister chromatids separated toward c_minus & c_plus,
    #    equator midpoint dimmer than poles, and APC/C degrades Geminin
    sim._fucci_timer[target] = 7.0
    sim._apply_fucci_intensities()
    sim._invalidate_fucci_cache()
    (cm, cp), _ = sim.sister_nuclei(target)
    mid = 0.5 * (cm + cp)
    h2b_ana = snap_channel(sim, mode=sim._h2b_mode_id, exposure=50.0)
    pole_sig = 0.5 * (_pt_mean(h2b_ana, cm[0], cm[1], r=5) + _pt_mean(h2b_ana, cp[0], cp[1], r=5))
    mid_sig = _pt_mean(h2b_ana, mid[0], mid[1], r=3)
    assert pole_sig > mid_sig * 1.6, f"Expected separated anaphase poles: poles={pole_sig:.1f}, mid={mid_sig:.1f}"
    assert sim._geminin_intensity[target] < 0.15

    # 4. End of telophase -> division handoff, looked at closely (a jump, not the drift of a whole second)
    sim._fucci_timer[target] = 9.9
    sim._apply_fucci_intensities()
    sim._invalidate_fucci_cache()
    (cm_pre, cp_pre), (rtm_pre, rtp_pre) = sim.sister_nuclei(target)
    born_before = {int(i) for i in sim.cell_ids[sim.alive]}

    sim.step(dt=0.2)
    assert sim._fucci_phase[target] == 0, "Target cell should have entered G1 after completing M"
    newborn = [k for k in np.flatnonzero(sim.alive) if int(sim.cell_ids[k]) not in born_before]
    assert len(newborn) >= 2, "Division should create two daughter cells"

    # Verify sub-pixel zero-popping continuity at division handoff
    pos = sim.nucleus_positions
    child_idx = min((k for k in newborn if k != target), key=lambda k: float(np.linalg.norm(pos[k] - cp_pre)))
    assert sim.mother_ids[child_idx] == sim.mother_ids[target] != 0, "Sisters share their mother"

    err_parent = float(np.linalg.norm(pos[target] - cm_pre))
    err_child = float(np.linalg.norm(pos[child_idx] - cp_pre))
    assert err_parent < 0.6, f"Parent nucleus jumped {err_parent:.2f} px at division handoff"
    assert err_child < 0.6, f"Child nucleus jumped {err_child:.2f} px at division handoff"
    assert abs(float(sim.nucleus_radii[target]) - rtm_pre) < 0.3
    assert abs(float(sim.nucleus_radii[child_idx]) - rtp_pre) < 0.3


def test_fucci_nocodazole_metaphase_arrest_and_showcase():
    """Nocodazole (arrest_phase=3) holds mitotic cells in metaphase with high Geminin."""
    sim = create_sim(n_cells=40, seed=11)
    sim.enable_fucci_reporter(
        g1_duration=10, s_duration=6, g2_duration=4, m_duration=4, core=None,
    )
    sim.set_drug_arrest(arrest_phase=3, arrest_delay=0)
    for _ in range(16):
        sim.step(dt=1.0)

    m_cells = np.where((sim._fucci_phase[:sim.n_cells] == 3) & sim.alive[:sim.n_cells])[0]
    assert len(m_cells) > 0
    # Arrested M-phase cells stay in metaphase (high Geminin & dispersed cytoplasm)
    arrested_m = [i for i in m_cells if sim._fucci_timer[i] >= sim._fucci_durations[3]]
    assert len(arrested_m) > 0
    for idx in arrested_m:
        assert sim._geminin_intensity[idx] > 0.90
        assert sim._fucci_mitotic_blend[idx] > 0.95

    # Showcase returns 4 RGB 512x512 panels (Phase, FUCCI2, H2B-miRFP670, 3-color merge)
    panels = create_showcase_images(seed=2)
    assert len(panels) == 4
    for p in panels:
        assert p.shape == (512, 512, 3)
        assert p.dtype == np.uint8
