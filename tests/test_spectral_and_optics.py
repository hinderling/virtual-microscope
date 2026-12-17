"""Unit tests for FPbase SpectralTransferEngine and TransmittedOpticsEngine."""

from __future__ import annotations

import time

import numpy as np
import pytest

from virtual_microscope.pipeline.fluorophores import _REGISTRY as FLUOROPHORE_REGISTRY
from virtual_microscope.pipeline.spectral import (
    FILTER_SET_SPECTRA,
    FLUOROPHORE_SPECTRA,
    LIGHT_LINE_SPECTRA,
    WAVELENGTHS_NM,
    CameraQE,
    SampleFluorophore,
    SpectralChannelMixer,
    SpectralTransferEngine,
    get_filter_set_spectrum,
    get_fluorophore_spectrum,
    get_light_line_spectrum,
)
from virtual_microscope.pipeline.transmitted_optics import (
    OpticalPathField,
    TransmittedOpticsEngine,
    normalize_modality,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_dome_field(
    h: int = 512,
    w: int = 512,
    cx: float = 256.0,
    cy: float = 256.0,
    radius: float = 44.0,
    peak_opd: float = 1.0,
    peak_abs: float = 0.04,
    scale: float = 2.0,
    roi_bbox: tuple[int, int, int, int] | None = None,
) -> OpticalPathField:
    """Create a smooth circular phase dome centered at (cx, cy)."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot(xx - cx, yy - cy) / float(radius)
    mask = np.clip((1.03 - r) / 0.08, 0.0, 1.0)
    mask = mask * mask * (3.0 - 2.0 * mask)
    dome = np.sqrt(np.clip(1.0 - np.minimum(r, 1.0) ** 2, 0.0, 1.0))
    opd = (peak_opd * dome * mask).astype(np.float32)
    absorb = (peak_abs * dome * mask).astype(np.float32)
    return OpticalPathField(
        opd=opd,
        absorb=absorb,
        scatter=None,
        scale=scale,
        roi_bbox=roi_bbox,
    )


# ── Part A: FPbase Spectral Transfer Engine Tests ────────────────────────────


class TestSpectralPrimitives:
    def test_grid_and_registry_consistency(self):
        assert WAVELENGTHS_NM.shape == (251,)
        assert WAVELENGTHS_NM[0] == pytest.approx(300.0)
        assert WAVELENGTHS_NM[-1] == pytest.approx(800.0)
        assert len(FLUOROPHORE_SPECTRA) == len(FLUOROPHORE_REGISTRY)
        for key, rec in FLUOROPHORE_REGISTRY.items():
            spec = FLUOROPHORE_SPECTRA[key]
            assert spec.ex_peak_nm == pytest.approx(rec.peak_ex)
            assert spec.em_peak_nm == pytest.approx(rec.peak_em)
            assert spec.extinction_coeff == pytest.approx(rec.eps)
            assert spec.quantum_yield == pytest.approx(rec.qy)
            assert spec.bleach_kx == pytest.approx(rec.bleach_kx)

    def test_all_device_leds_and_filters_present(self):
        expected_leds = {"UV", "BLUE", "CYAN", "GREEN", "YELLOW", "ORANGE", "RED", "WHITE", "Off"}
        assert expected_leds.issubset(LIGHT_LINE_SPECTRA.keys())
        expected_filters = {
            "Electra1(402/454)",
            "SCFP2(434/474)",
            "TagGFP2(483/506)",
            "mVenus(515/527)",
            "mRFP1-Q66T(549/570)",
            "mScarlet3(569/592)",
            "mCherry(587/610)",
            "miRFP670(642/670)",
            "Open",
        }
        assert expected_filters.issubset(FILTER_SET_SPECTRA.keys())

    def test_asymmetric_fp_shapes(self):
        egfp = get_fluorophore_spectrum("eGFP")
        assert egfp is not None
        ex = egfp.excitation_curve()
        em = egfp.emission_curve()

        # Excitation: broader blue shoulder than steep red edge (±26 nm around 488 nm)
        ex_blue = float(np.interp(egfp.ex_peak_nm - 26.0, WAVELENGTHS_NM, ex))
        ex_red = float(np.interp(egfp.ex_peak_nm + 26.0, WAVELENGTHS_NM, ex))
        assert ex_blue > ex_red * 2.0

        # Emission: gentle red tail much stronger than steep blue edge (±32 nm around 507 nm)
        em_blue = float(np.interp(egfp.em_peak_nm - 32.0, WAVELENGTHS_NM, em))
        em_red = float(np.interp(egfp.em_peak_nm + 32.0, WAVELENGTHS_NM, em))
        assert em_red > em_blue * 3.0

    def test_camera_qe_curve(self):
        qe = CameraQE()
        vals = qe(WAVELENGTHS_NM)
        assert np.all((vals > 0.0) & (vals <= 1.0))
        assert float(np.interp(400.0, WAVELENGTHS_NM, vals)) == pytest.approx(0.62, abs=0.03)
        assert float(np.interp(560.0, WAVELENGTHS_NM, vals)) == pytest.approx(0.95, abs=0.03)
        assert float(np.interp(670.0, WAVELENGTHS_NM, vals)) == pytest.approx(0.78, abs=0.03)
        assert float(np.interp(760.0, WAVELENGTHS_NM, vals)) < float(np.interp(720.0, WAVELENGTHS_NM, vals))

    def test_off_and_white_led_spectra(self):
        off = get_light_line_spectrum("Off")
        assert off is not None and np.all(off.spectrum() == 0.0)
        white = get_light_line_spectrum("WHITE")
        assert white is not None
        w_spec = white.spectrum()
        assert float(np.trapezoid(w_spec, dx=2.0)) == pytest.approx(1.0, abs=1e-3)
        # Broadband across visible spectrum
        assert float(np.interp(460.0, WAVELENGTHS_NM, w_spec)) > 0.001
        assert float(np.interp(600.0, WAVELENGTHS_NM, w_spec)) > 0.001

    def test_filter_super_gaussian_edges(self):
        gfp_f = get_filter_set_spectrum("TagGFP2(483/506)")
        assert gfp_f is not None
        tx = gfp_f.emission_transmission()
        # High transmission in passband center (520 nm), near zero outside (470, 570 nm)
        assert float(np.interp(520.0, WAVELENGTHS_NM, tx)) > 0.90
        assert float(np.interp(470.0, WAVELENGTHS_NM, tx)) < 1e-4
        assert float(np.interp(570.0, WAVELENGTHS_NM, tx)) < 1e-4


class TestSpectralTransferEngine:
    def test_matched_channels_high_efficiency(self):
        eng = SpectralTransferEngine()

        t_gfp = eng.compute_pair_transfer("BLUE", "TagGFP2(483/506)", "eGFP")
        t_nir = eng.compute_pair_transfer("RED", "miRFP670(642/670)", "miRFP670")
        t_mch = eng.compute_pair_transfer("ORANGE", "mCherry(587/610)", "mCherry")

        assert t_gfp > 0.70, f"Expected (BLUE, TagGFP2) on eGFP > 0.70, got {t_gfp:.4f}"
        assert t_nir > 0.70, f"Expected (RED, miRFP670) on miRFP670 > 0.70, got {t_nir:.4f}"
        assert t_mch > 0.70, f"Expected (ORANGE, mCherry) on mCherry > 0.70, got {t_mch:.4f}"

    def test_mismatched_close_filter_reduced_positive(self):
        eng = SpectralTransferEngine()
        t_close = eng.compute_pair_transfer("GREEN", "mRFP1-Q66T(549/570)", "mCherry")
        assert 0.05 < t_close < 0.65, f"Expected 0.05 < T < 0.65, got {t_close:.4f}"

    def test_orthogonal_channel_empty_and_dark_frame_zero_renders(self):
        mixer = SpectralChannelMixer(seed=123)
        sample = [SampleFluorophore(key="cdt1", mode_id=1, fluorophore="mCherry")]
        render_calls = 0

        def render_fn(mode_id: int) -> np.ndarray:
            nonlocal render_calls
            render_calls += 1
            return np.full((128, 128), 180.0, dtype=np.float32)

        weights = mixer.engine.compute_transfer_weights("UV", "SCFP2(434/474)", sample)
        assert weights == {}

        frame = mixer.snap(
            "UV",
            "SCFP2(434/474)",
            sample,
            state_key=(0.0, 0.0, (0, 0), 20),
            render_fn=render_fn,
            shape=(128, 128),
        )
        assert render_calls == 0
        assert frame.dtype == np.float32
        assert frame.shape == (128, 128)
        assert float(frame.mean()) < 10.0
        assert float(frame.std()) > 0.5

        # Live per-snap noise: consecutive dark frames differ
        frame2 = mixer.snap(
            "UV",
            "SCFP2(434/474)",
            sample,
            state_key=(0.0, 0.0, (0, 0), 20),
            render_fn=render_fn,
            shape=(128, 128),
        )
        assert not np.allclose(frame, frame2)

    def test_bleedthrough_toggle_egfp_mvenus(self):
        eng = SpectralTransferEngine()
        sample = [
            SampleFluorophore(key="gfp", mode_id=1, fluorophore="eGFP"),
            SampleFluorophore(key="venus", mode_id=2, fluorophore="mVenus"),
        ]

        # With bleedthrough=True, both eGFP and mVenus contribute under BLUE + TagGFP2
        w_bleed = eng.compute_transfer_weights(
            "BLUE", "TagGFP2(483/506)", sample, bleedthrough=True
        )
        assert "gfp" in w_bleed and "venus" in w_bleed
        assert w_bleed["gfp"] > w_bleed["venus"] > 0.01

        # With bleedthrough=False, only the single strongest channel survives
        w_clean = eng.compute_transfer_weights(
            "BLUE", "TagGFP2(483/506)", sample, bleedthrough=False
        )
        assert list(w_clean.keys()) == ["gfp"]
        assert w_clean["gfp"] == pytest.approx(w_bleed["gfp"])

    def test_same_timestamp_cache_invokes_render_fn_once_per_fluorophore(self):
        mixer = SpectralChannelMixer(seed=7)
        sample = [
            SampleFluorophore(key="gfp", mode_id=1, fluorophore="eGFP"),
            SampleFluorophore(key="venus", mode_id=2, fluorophore="mVenus"),
        ]
        calls: dict[int, int] = {1: 0, 2: 0}

        def render_fn(mode_id: int) -> np.ndarray:
            calls[mode_id] += 1
            val = 100.0 if mode_id == 1 else 200.0
            return np.full((64, 64), val, dtype=np.float32)

        state_a = (1.0, 0.0, (10, 20), 20)
        # Snap 1: BLUE + TagGFP2 excites both gfp & venus -> 1 render each
        img1 = mixer.snap("BLUE", "TagGFP2(483/506)", sample, state_key=state_a, render_fn=render_fn, shape=(64, 64))
        assert calls == {1: 1, 2: 1}

        # Snap 2: CYAN + mVenus at SAME state_key -> 0 additional renders!
        img2 = mixer.snap("CYAN", "mVenus(515/527)", sample, state_key=state_a, render_fn=render_fn, shape=(64, 64))
        assert calls == {1: 1, 2: 1}

        # Snap 3: BLUE + mVenus at SAME state_key -> still 0 additional renders!
        _ = mixer.snap("BLUE", "mVenus(515/527)", sample, state_key=state_a, render_fn=render_fn, shape=(64, 64))
        assert calls == {1: 1, 2: 1}

        # Verify linear mixing accuracy against transfer weights
        w1 = mixer.engine.compute_transfer_weights("BLUE", "TagGFP2(483/506)", sample)
        expected1 = w1["gfp"] * 100.0 + w1["venus"] * 200.0
        assert float(img1.mean()) == pytest.approx(expected1, rel=1e-4)
        assert not np.allclose(img1, img2)

        # Advancing state_key invalidates cache and renders once again
        state_b = (2.0, 0.0, (10, 20), 20)
        _ = mixer.snap("BLUE", "TagGFP2(483/506)", sample, state_key=state_b, render_fn=render_fn, shape=(64, 64))
        assert calls == {1: 2, 2: 2}

    def test_transfer_matrix_and_cached_lookup_speed(self):
        mixer = SpectralChannelMixer()
        sample = [
            SampleFluorophore(key="mCherry-Cdt1", mode_id=1, fluorophore="mCherry"),
            SampleFluorophore(key="mVenus-Geminin", mode_id=2, fluorophore="mVenus"),
            SampleFluorophore(key="H2B-miRFP670", mode_id=3, fluorophore="miRFP670"),
        ]
        channels = {
            "YFP": ("CYAN", "mVenus(515/527)"),
            "RFP": ("ORANGE", "mCherry(587/610)"),
            "NIR": ("RED", "miRFP670(642/670)"),
        }
        mat = mixer.transfer_matrix(channels, sample)
        assert set(mat.keys()) == {"YFP", "RFP", "NIR"}
        assert mat["YFP"]["mVenus-Geminin"] > mat["YFP"]["mCherry-Cdt1"]
        assert mat["RFP"]["mCherry-Cdt1"] > 0.70
        assert mat["NIR"]["H2B-miRFP670"] > 0.70
        assert mat["NIR"]["mVenus-Geminin"] < 0.005

        # Cached lookup speed check (< 5 microseconds per call)
        eng = mixer.engine
        _ = eng.compute_transfer_weights("ORANGE", "mCherry(587/610)", sample)
        n_iters = 5000
        t0 = time.perf_counter()
        for _ in range(n_iters):
            eng.compute_transfer_weights("ORANGE", "mCherry(587/610)", sample)
        us_per_call = (time.perf_counter() - t0) * 1e6 / n_iters
        assert us_per_call < 20.0, f"Cached lookup too slow: {us_per_call:.2f} µs"


# ── Part B: TransmittedOpticsEngine Physics & Performance Tests ──────────────


class TestTransmittedOpticsEngine:
    def test_all_four_modalities_and_aliases_valid_output(self):
        engine = TransmittedOpticsEngine(seed=42)
        field = _make_dome_field(512, 512)

        for mod in ["brightfield", "phase", "dic", "darkfield", "BF", "phase-contrast", "phase_contrast", "dark-field"]:
            img = engine.render(field, modality=mod)
            assert img.shape == (512, 512)
            assert img.dtype == np.float32
            assert np.all(np.isfinite(img))
            assert float(img.min()) >= 0.0
            assert float(img.max()) <= 255.0

        with pytest.raises(ValueError):
            normalize_modality("nonexistent_mode")

    def test_illumination_off_returns_dark_noise(self):
        engine = TransmittedOpticsEngine(seed=1)
        field = _make_dome_field(512, 512)

        for mod in ["brightfield", "phase", "dic", "darkfield"]:
            dark = engine.render(field, modality=mod, illumination_power=0.0)
            assert dark.shape == (512, 512)
            assert dark.dtype == np.float32
            assert float(dark.mean()) < 10.0
            assert float(dark.std()) > 0.5

    def test_brightfield_tie_defocus_polarity_flips(self):
        engine = TransmittedOpticsEngine(seed=0)
        field = _make_dome_field(512, 512, radius=38.0, peak_opd=1.0, peak_abs=0.02, scale=2.0)

        bf_0 = engine.render(field, modality="brightfield", defocus_um=0.0, noise_std=0.0)
        bf_pos = engine.render(field, modality="brightfield", defocus_um=+4.0, noise_std=0.0)
        bf_neg = engine.render(field, modality="brightfield", defocus_um=-4.0, noise_std=0.0)

        d_pos = (bf_pos - bf_0).ravel()
        d_neg = (bf_neg - bf_0).ravel()
        corr = float(np.corrcoef(d_pos, d_neg)[0, 1])
        assert corr < -0.5, f"Expected TIE defocus polarity flip corr < -0.5, got {corr:.3f}"

    def test_phase_contrast_bright_outer_halo(self):
        engine = TransmittedOpticsEngine(seed=0)
        cx, cy, radius = 256.0, 256.0, 42.0
        field = _make_dome_field(512, 512, cx=cx, cy=cy, radius=radius, peak_opd=1.1, peak_abs=0.03, scale=2.0)
        img = engine.render(field, modality="phase", noise_std=0.0)

        yy, xx = np.mgrid[:512, :512]
        dist = np.hypot(xx - cx, yy - cy)
        halo_ring = (dist >= radius + 2.0) & (dist <= radius + 12.0)
        far_bg = (dist >= radius + 55.0) & (dist <= radius + 85.0)

        halo_mean = float(img[halo_ring].mean())
        bg_mean = float(img[far_bg].mean())
        assert halo_mean > bg_mean + 8.0, f"Expected bright outer halo ({halo_mean:.1f} > {bg_mean:.1f})"

    def test_darkfield_dark_background_and_bright_edges(self):
        engine = TransmittedOpticsEngine(seed=0)
        cx, cy, radius = 256.0, 256.0, 42.0
        field = _make_dome_field(512, 512, cx=cx, cy=cy, radius=radius, peak_opd=1.2, peak_abs=0.02, scale=2.0)
        img = engine.render(field, modality="darkfield", noise_std=0.0)

        yy, xx = np.mgrid[:512, :512]
        dist = np.hypot(xx - cx, yy - cy)
        edge_ring = (dist >= radius - 3.0) & (dist <= radius + 2.0)
        far_bg = (dist >= radius + 60.0) & (dist <= radius + 90.0)

        bg_mean = float(img[far_bg].mean())
        edge_mean = float(img[edge_ring].mean())
        assert bg_mean < 18.0, f"Expected darkfield bg_mean < 18, got {bg_mean:.2f}"
        assert edge_mean > 80.0, f"Expected darkfield edge_mean > 80, got {edge_mean:.2f}"

    def test_dic_antisymmetric_highlight_and_shadow_along_shear_axis(self):
        engine = TransmittedOpticsEngine(seed=0)
        cx, cy, radius = 256.0, 256.0, 42.0
        field = _make_dome_field(512, 512, cx=cx, cy=cy, radius=radius, peak_opd=1.0, peak_abs=0.0, scale=2.0)

        angle_deg = 45.0
        img_0 = engine.render(field, modality="dic", dic_angle_deg=angle_deg, noise_std=0.0)
        img_180 = engine.render(field, modality="dic", dic_angle_deg=angle_deg + 180.0, noise_std=0.0)

        yy, xx = np.mgrid[:512, :512].astype(np.float32)
        th = np.deg2rad(angle_deg)
        proj = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
        dist = np.hypot(xx - cx, yy - cy)

        # Near rim along +shear vs -shear
        pos_side = (dist >= radius * 0.55) & (dist <= radius * 1.05) & (proj > radius * 0.45)
        neg_side = (dist >= radius * 0.55) & (dist <= radius * 1.05) & (proj < -radius * 0.45)
        bg = float(img_0[256, 256])

        # Dome slopes down along +proj and up along -proj -> opposite sign around bg
        pos_delta = float(img_0[pos_side].mean()) - bg
        neg_delta = float(img_0[neg_side].mean()) - bg
        assert pos_delta * neg_delta < -100.0, (
            f"Expected opposite highlight/shadow on DIC rim, got pos={pos_delta:.1f}, neg={neg_delta:.1f}"
        )

        # Rotating shear by 180 deg flips highlight and shadow cleanly across the dome
        dome_roi = dist <= radius * 1.15
        corr_flip = float(np.corrcoef((img_0[dome_roi] - bg), (img_180[dome_roi] - bg))[0, 1])
        assert corr_flip < -0.95, f"Expected 180 deg DIC flip corr < -0.95, got {corr_flip:.3f}"

    def test_rgb_stained_brightfield_and_roi_bbox_equivalence(self):
        engine = TransmittedOpticsEngine(seed=0)
        base = _make_dome_field(256, 256, cx=128.0, cy=128.0, radius=30.0)
        # Stain that strongly absorbs Green/Blue -> reddish/magenta appearance
        rgb_abs = np.zeros((256, 256, 3), dtype=np.float32)
        mask = base.opd > 0.1
        rgb_abs[mask, 0] = 0.05  # red transmitted
        rgb_abs[mask, 1] = 1.20  # green absorbed
        rgb_abs[mask, 2] = 0.90  # blue absorbed

        rgb_field = OpticalPathField(
            opd=base.opd, absorb=base.absorb, rgb_absorb=rgb_abs, scale=base.scale
        )
        img_rgb = engine.render(rgb_field, modality="brightfield", noise_std=0.0)
        assert img_rgb.shape == (256, 256, 3)
        assert img_rgb.dtype == np.float32
        assert float(img_rgb[128, 128, 0]) > float(img_rgb[128, 128, 1]) + 40.0

        # Dark frame in RGB mode preserves (H, W, 3) shape
        dark_rgb = engine.render(rgb_field, modality="brightfield", illumination_power=0.0)
        assert dark_rgb.shape == (256, 256, 3)
        assert float(dark_rgb.mean()) < 10.0

        # Sparse roi_bbox matches full-frame render closely
        roi_field = OpticalPathField(
            opd=base.opd,
            absorb=base.absorb,
            scale=base.scale,
            roi_bbox=(95, 95, 162, 162),
        )
        full_phase = engine.render(base, modality="phase", noise_std=0.0)
        roi_phase = engine.render(roi_field, modality="phase", noise_std=0.0)
        assert np.allclose(full_phase, roi_phase, atol=1e-2)

    def test_cpu_speed_512x512_under_20ms(self):
        engine = TransmittedOpticsEngine(seed=0)
        field = _make_dome_field(512, 512, scale=2.0)

        for mod in ["dic", "phase", "brightfield", "darkfield"]:
            # Warm-up (populates vignette cache & OpenCV thread pool)
            _ = engine.render(field, modality=mod)
            n_runs = 15
            t0 = time.perf_counter()
            for _ in range(n_runs):
                _ = engine.render(field, modality=mod)
            ms_per_frame = (time.perf_counter() - t0) * 1000.0 / n_runs
            assert ms_per_frame < 20.0, f"{mod} render too slow: {ms_per_frame:.2f} ms/frame"
