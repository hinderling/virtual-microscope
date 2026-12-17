"""Unit tests for shared pipeline image_utils, ModularOpticsMixin, SimBase helpers,
and showcase tint_fluorescence."""

from __future__ import annotations

import numpy as np
import pytest

from virtual_microscope import _showcase_utils as su
from virtual_microscope.base import ModularOpticsMixin, SimBase, ViewportBounds
from virtual_microscope.pipeline import optical_pipeline, transmitted_optics
from virtual_microscope.pipeline.image_utils import (
    fast_blur,
    hot_pixels,
    make_periodic_tile,
    rgb_to_beer_lambert_absorb,
    vignette_map,
)
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ── image_utils.py ───────────────────────────────────────────────────────────


class TestFastBlur:
    def test_small_sigma_noop_and_reexports(self):
        img = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
        assert fast_blur(img, 0.0) is img
        assert fast_blur(img, 0.25) is img
        assert transmitted_optics.fast_blur is fast_blur
        assert transmitted_optics._fast_blur is fast_blur

    def test_2d_3d_and_non_power_of_two(self):
        rng = np.random.default_rng(7)
        img2d = rng.random((137, 151), dtype=np.float32)
        for sigma in (1.5, 4.0, 12.0, 28.0):
            out = fast_blur(img2d, sigma)
            assert out.shape == img2d.shape
            assert out.dtype == np.float32
            assert float(out.std()) < float(img2d.std())

        img3d = rng.random((128, 128, 3), dtype=np.float32)
        out3 = fast_blur(img3d, 9.0)
        assert out3.shape == img3d.shape
        assert out3.dtype == np.float32
        assert float(out3.std()) < float(img3d.std())


class TestVignetteMap:
    def test_quadratic_centered_and_cached(self):
        v1 = vignette_map((128, 128), strength=0.10)
        v2 = vignette_map((128, 128), strength=0.10)
        assert v1 is v2
        assert v1.shape == (128, 128)
        assert v1.dtype == np.float32
        assert not v1.flags.writeable
        assert v1[64, 64] == pytest.approx(1.0, abs=1e-5)
        # Corners have r^2 ~ 2 -> 1 - 0.10 * 2 = 0.80
        assert v1[0, 0] == pytest.approx(0.80, abs=0.02)
        assert optical_pipeline.vignette_map is vignette_map

    def test_off_center_clip_and_cos4(self):
        v = vignette_map(
            (64, 64), strength=0.40, center=(0.2, -0.1), clip=(0.55, 1.0)
        )
        assert float(v.min()) >= 0.55 - 1e-6
        assert float(v.max()) <= 1.0 + 1e-6
        # Peak is shifted right (+x) and up (-y)
        py, px = np.unravel_index(int(np.argmax(v)), v.shape)
        assert px > 32
        assert py < 32

        v_cos = vignette_map((64, 64), strength=0.15, mode="cos4")
        assert v_cos[32, 32] == pytest.approx(1.0, abs=1e-5)
        assert v_cos[0, 0] < v_cos[32, 32]

        with pytest.raises(ValueError, match="Unknown vignette mode"):
            vignette_map((32, 32), mode="invalid")


class TestHotPixels:
    def test_fraction_count_scalar_and_cache(self):
        idx1, amp1 = hot_pixels((100, 100), fraction=1.5e-4, seed=1234, intensity=(12.0, 40.0))
        idx2, amp2 = hot_pixels((100, 100), fraction=1.5e-4, seed=1234, intensity=(12.0, 40.0))
        assert idx1 is idx2 and amp1 is amp2
        assert len(idx1) == 1
        assert 12.0 <= float(amp1[0]) <= 40.0
        assert not idx1.flags.writeable
        assert optical_pipeline.hot_pixels is hot_pixels

        idx_c, amp_c = hot_pixels((64, 64), count=12, seed=9999, intensity=20.0)
        assert len(idx_c) == 12
        assert len(np.unique(idx_c)) == 12
        assert np.all(amp_c == 20.0)


class TestMakePeriodicTile:
    def test_seeded_and_rng_modes(self):
        t1 = make_periodic_tile(64, 3.0, seed=42)
        t2 = make_periodic_tile(64, 3.0, 42)
        assert t1 is t2
        assert t1.shape == (64, 64)
        assert t1.dtype == np.float32
        assert not t1.flags.writeable
        assert abs(float(t1.mean())) < 1e-5
        assert float(t1.std()) == pytest.approx(1.0, abs=1e-4)

        rng = np.random.default_rng(77)
        a = make_periodic_tile(64, 2.5, rng)
        b = make_periodic_tile(64, 2.5, rng)
        assert a.shape == (64, 64)
        assert not np.allclose(a, b)


class TestRgbToBeerLambertAbsorb:
    def test_scalar_and_spatial_ref(self):
        rgb = np.full((16, 16, 3), 240.0, dtype=np.float32)
        rgb[4:8, 4:8, :] = [120.0, 60.0, 240.0]
        od = rgb_to_beer_lambert_absorb(rgb, 240.0)
        assert od.dtype == np.float32
        assert od[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
        assert od[5, 5, 0] == pytest.approx(-np.log(0.5) / 0.85, rel=1e-5)
        assert od[5, 5, 1] == pytest.approx(-np.log(0.25) / 0.85, rel=1e-5)
        assert od[5, 5, 2] == pytest.approx(0.0, abs=1e-6)
        assert transmitted_optics.rgb_to_beer_lambert_absorb is rgb_to_beer_lambert_absorb

        # Spatial 2D bg_ref + per-channel floor (pollen_tube pattern)
        denom = np.full((16, 16), 200.0, dtype=np.float32)
        zeros = np.zeros((16, 16, 3), dtype=np.float32)
        od_floor = rgb_to_beer_lambert_absorb(zeros, denom, floor=(0.05, 0.04, 0.03))
        assert od_floor[0, 0, 0] == pytest.approx(-np.log(0.05) / 0.85, rel=1e-5)
        assert od_floor[0, 0, 1] == pytest.approx(-np.log(0.04) / 0.85, rel=1e-5)
        assert od_floor[0, 0, 2] == pytest.approx(-np.log(0.03) / 0.85, rel=1e-5)


# ── ModularOpticsMixin & SimBase helpers ─────────────────────────────────────


class _DummySim(SimBase):
    def _render_for_mode(self, mode: int) -> np.ndarray:
        val = 100 if mode == 1 else 200
        return np.full((self._ih, self._iw), val, dtype=np.uint8)


class _StandaloneModularSim(ModularOpticsMixin):
    """Duck-typed standalone sim (like OptoErkSim) without SimBase inheritance."""

    def __init__(self, binning: int = 2):
        self._seed = 11
        self.sensor_size = 128
        self.binning = binning
        self.focal_plane = 0.0
        self.state_devices = {}
        self._fluo_bg_floor = {1: 10.0}
        self._sample_fluorophores = [
            SampleFluorophore(key="gfp", mode_id=1, fluorophore="eGFP", relative_brightness=1.0),
        ]

    def _get_modular_exposure_scale(self, exposure: float) -> float:
        b = max(1, int(self.binning))
        return (float(exposure) / 50.0) * float(b * b)

    def _render_for_mode(self, mode_id: int) -> np.ndarray:
        h, w = self._get_modular_viewport_shape()
        return np.full((h, w), 60, dtype=np.uint8)

    def _render_transmitted_fields(self) -> OpticalPathField:
        h, w = self._get_modular_viewport_shape()
        return OpticalPathField(
            opd=np.zeros((h, w), dtype=np.float32),
            absorb=np.zeros((h, w), dtype=np.float32),
            scale=1.0,
        )


class TestModularOpticsAndSimBaseHelpers:
    def test_standalone_mixin_duck_typing(self):
        sim = _StandaloneModularSim(binning=2)
        raw = sim._render_raw_fluo_channel(1)
        assert raw.shape == (64, 64)
        # 60 - 10 bg_floor = 50
        assert float(raw.mean()) == pytest.approx(50.0, abs=1e-4)

        # Dual-LED dark frame
        sim.state_devices = {
            "EpiLED": {"label": "Off", "power": 0.0},
            "TransmittedLED": {"label": "Off", "power": 0.0},
            "Filter Wheel": {"label": "Open"},
        }
        dark = sim._try_modular_snap(50.0, 1.0)
        assert dark is not None and dark.shape == (64, 64)
        assert float(dark.mean()) < 15.0

        # EpiLED active
        sim.state_devices["EpiLED"] = {"label": "BLUE", "power": 100.0}
        sim.state_devices["Filter Wheel"] = {"label": "TagGFP2(483/506)"}
        fluo = sim._try_modular_snap(50.0, 1.0)
        assert fluo is not None and fluo.shape == (64, 64)
        assert float(fluo.mean()) > 40.0

        # Transmitted active
        sim.state_devices["EpiLED"] = {"label": "Off", "power": 0.0}
        sim.state_devices["TransmittedLED"] = {"label": "WHITE", "power": 100.0}
        sim.state_devices["Condenser"] = {"label": "Phase"}
        tx = sim._try_modular_snap(50.0, 1.0)
        assert tx is not None and tx.shape == (64, 64)

    def test_simbase_fluo_bg_floor(self):
        sim = _DummySim(width=64, height=64, viewport_width=64, viewport_height=64, internal_scale=1)
        sim._fluo_bg_floor = 12.0
        raw = sim._render_raw_fluo_channel(1)
        assert float(raw.mean()) == pytest.approx(88.0, abs=1e-4)

    def test_temp_q10_factor(self):
        sim = _DummySim(width=64, height=64, viewport_width=64, viewport_height=64, internal_scale=1)
        # Default mammalian at 37°C -> 1.0
        assert sim._temp_q10_factor() == pytest.approx(1.0)
        # Cold arrest
        sim.state_devices["Temperature"] = {"label": "5"}
        assert sim._temp_q10_factor() == pytest.approx(0.05)
        # Heat shock at 45°C: 2^0.8 * max(0.05, 1 - 3*0.3)
        sim.state_devices["Temperature"] = {"label": "45"}
        expected = (2.0 ** 0.8) * 0.1
        assert sim._temp_q10_factor() == pytest.approx(expected)
        # Room temp without heat cutoff + explicit temp override
        assert sim._temp_q10_factor(
            q10=1.5, t_ref=20.0, cold_cutoff=8.0, cold_floor=0.1, heat_cutoff=None, temp=30.0
        ) == pytest.approx(1.5)

    def test_viewport_bounds_and_crop_float_field(self):
        sim = _DummySim(width=512, height=512, viewport_width=512, viewport_height=512, internal_scale=2)
        sim.current_objectiv = 20  # fov_world = 256
        sim.camera_offset = np.array([10.5, -20.5])
        vb = sim._viewport_bounds()
        assert isinstance(vb, ViewportBounds)
        x0, y0, x1, y1 = vb
        assert (x1 - x0) == pytest.approx(256.0)
        assert (y1 - y0) == pytest.approx(256.0)
        assert vb.fov_world == pytest.approx(256.0)
        assert vb.scale == pytest.approx(2.0)
        assert vb.zoom == pytest.approx(2.0)
        assert vb.cx == pytest.approx(0.5 * (x0 + x1))
        assert vb.half_w == pytest.approx(128.0)
        assert (vb.out_w, vb.out_h) == (512, 512)

        # Unclamped vs clamped far pan
        sim.camera_offset = np.array([400.0, 0.0])
        vb_clamped = sim._viewport_bounds(clamp=True)
        vb_free = sim._viewport_bounds(clamp=False)
        assert vb_clamped.x0 == pytest.approx(256.0)
        assert vb_free.x0 > 256.0

        # _crop_float_field with mirror_tile and border_value
        field = np.linspace(0.0, 1.0, 512 * 512, dtype=np.float32).reshape(512, 512)
        sim.camera_offset = np.array([0.0, 0.0])
        cropped = sim._crop_float_field(field)
        assert cropped.shape == (512, 512)
        assert cropped.dtype == np.float32

        cropped_m = sim._crop_float_field(field, scale=1.0, mirror_tile=True)
        assert cropped_m.shape == (512, 512)

        small = np.ones((64, 64), dtype=np.float32)
        sim.current_objectiv = 10
        padded = sim._crop_float_field(small, scale=1.0, mirror_tile=False, border_value=0.5)
        assert padded.shape == (512, 512)
        assert float(padded[0, 0]) == pytest.approx(1.0)
        assert float(padded[-1, -1]) == pytest.approx(0.5)


# ── _showcase_utils.py ───────────────────────────────────────────────────────


class TestShowcaseUtils:
    def test_dead_functions_removed(self):
        for dead in ("apply_fluorescence", "composite_min", "make_montage", "voronoi_showcase"):
            assert not hasattr(su, dead)

    def test_tint_fluorescence_modes(self):
        img = np.zeros((32, 32), dtype=np.uint8)
        img[:] = 4
        img[10:20, 10:20] = 200

        # Default (voronoi-style)
        rgb = su.tint_fluorescence(img, su.GREEN)
        assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
        assert int(rgb[0, 0, 1]) == 0
        assert int(rgb[15, 15, 1]) > 240

        # Gain + [0, 1] LUT (fucci-style)
        lut = np.array([1.0, 0.2, 0.0], dtype=np.float32)
        rgb_gain = su.tint_fluorescence(img, lut, gain=1.08)
        assert rgb_gain[15, 15, 0] > 200
        assert rgb_gain[15, 15, 2] == 0

        # Gamma + highlight_white (stress_granule-style)
        rgb_hot = su.tint_fluorescence(
            img, su.GREEN, plow=0.5, phigh=99.9, lo_cap=2.5, min_span=85.0,
            gamma=0.9, highlight_white=0.4,
        )
        assert int(rgb_hot[15, 15, 0]) > 50  # hot-core white bloom added to R

        # Flat blank image with min_span=0.0 (cardio/fibroblast-style)
        blank = np.full((16, 16), 5, dtype=np.uint8)
        rgb_blank = su.tint_fluorescence(blank, su.CYAN, plow=0.5, phigh=99.95, lo_cap=None, min_span=0.0)
        assert int(rgb_blank.max()) == 0
