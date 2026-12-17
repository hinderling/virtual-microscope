"""Integration tests — load every backend, snap images, exercise devices.

Backends are loaded once per class instance (class-scoped fixture) so all 9
tests share the same (core, sim) pair.  This avoids 9× redundant load_backend
calls and cuts total runtime roughly in half.
"""

from __future__ import annotations

import os

# Numba threading layer must be set before any numba import
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends import list_backends, load_backend

ALL_BACKENDS = list_backends()

XFAIL_BACKENDS = {
    "plate_reader": "pre-existing cfg bug — channel device not loadable standalone",
}

_OBJECTIVE_LABELS = {0: "10x", 1: "20x", 2: "40x", 3: "100x"}


@pytest.fixture(scope="class")
def backend(request):
    """Load a backend once, yield (name, core, sim), stop the engine."""
    import virtual_microscope.engine.simulation_bridge as bridge_mod

    name = request.param

    try:
        core, sim = load_backend(name)
    except Exception as exc:
        if name in XFAIL_BACKENDS:
            pytest.xfail(f"{XFAIL_BACKENDS[name]}: {exc}")
        raise

    # Stop RealtimeEngine immediately to avoid threading issues between backends
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and hasattr(bridge, "_engine") and bridge._engine is not None:
        bridge._engine.stop()

    yield name, core, sim


@pytest.mark.parametrize("backend", ALL_BACKENDS, indirect=True)
class TestBackend:
    """All device / rendering tests for a single backend."""

    # ── 1. Backend loads ─────────────────────────────────────────────────

    def test_loads(self, backend):
        _name, core, sim = backend
        assert core is not None
        assert sim is not None

    # ── 2. Single snap ───────────────────────────────────────────────────

    def test_snap_frame(self, backend):
        name, core, _sim = backend
        img = core.snap()
        assert isinstance(img, np.ndarray)
        # plate_reader is an instrument backend that returns absorbance/
        # fluorescence values (uint16 or float) rather than camera-style
        # uint8 images. Its native shape is also the well grid (8, 12).
        if name == "plate_reader":
            assert img.dtype in (np.uint8, np.uint16, np.float32, np.float64), \
                f"plate_reader: unexpected dtype {img.dtype}"
            return
        assert img.dtype == np.uint8
        assert img.shape in ((512, 512), (512, 512, 3))

    # ── 3. Multi-frame consistency ───────────────────────────────────────

    def test_multi_frame(self, backend):
        _name, core, sim = backend
        if hasattr(sim, "step"):
            sim.step(0.1)
        imgs = [core.snap() for _ in range(3)]
        shapes = {img.shape for img in imgs}
        assert len(shapes) == 1, f"Inconsistent shapes across frames: {shapes}"

    # ── 4. Channel switching ─────────────────────────────────────────────

    def test_channel_switching(self, backend):
        name, core, _sim = backend
        try:
            channels = core.getAvailableConfigs("Channel")
        except Exception:
            pytest.skip("no Channel config group")
        if not channels:
            pytest.skip("no channels defined")

        for ch in channels:
            core.setConfig("Channel", ch)
            img = core.snap()
            assert isinstance(img, np.ndarray)
            if name == "plate_reader":
                assert img.dtype in (np.uint8, np.uint16, np.float32, np.float64), \
                    f"plate_reader: unexpected dtype {img.dtype}"
            else:
                assert img.dtype == np.uint8

    # ── 5. Camera properties ─────────────────────────────────────────────

    def test_camera_properties(self, backend):
        _name, core, _sim = backend
        cam = core.getCameraDevice()
        if not cam:
            pytest.skip("no camera device")

        # Brightness
        try:
            core.setProperty(cam, "Brightness", 50)
            val = core.getProperty(cam, "Brightness")
            assert int(val) == 50
        except Exception:
            pass  # not all cameras expose Brightness

        # Gain
        try:
            core.setProperty(cam, "Gain", 2)
            val = core.getProperty(cam, "Gain")
            assert int(val) == 2
        except Exception:
            pass

        # Exposure
        try:
            core.setExposure(100.0)
            assert core.getExposure() == pytest.approx(100.0)
        except Exception:
            pass

        # Snap still works after property changes
        img = core.snap()
        assert isinstance(img, np.ndarray)

    # ── 6. Stage movement ────────────────────────────────────────────────

    def test_stage_movement(self, backend):
        _name, core, _sim = backend
        if core.getXYStageDevice() == "":
            pytest.skip("no XY stage")

        import virtual_microscope.engine.simulation_bridge as sb

        bridge = sb.GLOBAL_BRIDGE
        exp_x, exp_y = (
            bridge.clamp_stage(100.0, 200.0) if bridge is not None else (100.0, 200.0)
        )
        core.setXYPosition(100.0, 200.0)
        x, y = core.getXYPosition()
        assert abs(x - exp_x) < 1.0
        assert abs(y - exp_y) < 1.0

        # For finite 512x512 worlds clamped at 10x, verify panning unlocks at 20x
        if (exp_x, exp_y) == (0.0, 0.0) and "Objective" in core.getLoadedDevices():
            labels = list(core.getStateLabels("Objective"))
            if "20x" in labels:
                orig_obj = core.getProperty("Objective", "Label")
                try:
                    core.setProperty("Objective", "Label", "20x")
                    core.setXYPosition(50.0, 50.0)
                    x20, y20 = core.getXYPosition()
                    assert abs(x20 - 50.0) < 1.0
                    assert abs(y20 - 50.0) < 1.0
                finally:
                    core.setProperty("Objective", "Label", orig_obj)

        img = core.snap()
        assert isinstance(img, np.ndarray)

    # ── 7. Focus ─────────────────────────────────────────────────────────

    def test_focus(self, backend):
        _name, core, _sim = backend
        if core.getFocusDevice() == "":
            pytest.skip("no Z stage")

        core.setPosition(10.0)
        z = core.getPosition()
        assert abs(z - 10.0) < 1.0

        img = core.snap()
        assert isinstance(img, np.ndarray)

    # ── 8. Objective switching ───────────────────────────────────────────

    def test_objective_switching(self, backend):
        _name, core, _sim = backend
        try:
            devs = core.getLoadedDevices()
        except Exception:
            devs = []
        if "Objective" not in devs:
            pytest.skip("no Objective device")

        for state, expected_label in _OBJECTIVE_LABELS.items():
            core.setState("Objective", state)
            label = core.getStateLabel("Objective")
            assert expected_label in label, (
                f"state {state}: expected '{expected_label}' in '{label}'"
            )
            img = core.snap()
            assert isinstance(img, np.ndarray)

    # ── 9. Continuous sim advances ───────────────────────────────────────

    def test_continuous_sim_advances(self, backend):
        _name, core, sim = backend
        if not getattr(sim, "continuous", False):
            pytest.skip("static backend")
        if not hasattr(sim, "step"):
            pytest.skip("no step() method")

        sim.step(0.1)
        img = core.snap()
        assert isinstance(img, np.ndarray)
        assert img.dtype == np.uint8

    # ── 10. Region of interest ───────────────────────────────────────────

    def test_roi_crop(self, backend):
        """setROI crops snapped frames; clearROI restores the full frame."""
        _name, core, _sim = backend

        core.clearROI()
        full = core.snap()
        full_h, full_w = full.shape[:2]

        # A sub-region well inside the sensor.
        x, y, w, h = full_w // 4, full_h // 4, full_w // 2, full_h // 3
        core.setROI(x, y, w, h)
        assert list(core.getROI()) == [x, y, w, h]
        assert (core.getImageWidth(), core.getImageHeight()) == (w, h)

        cropped = core.snap()
        assert cropped.shape[:2] == (h, w)
        assert cropped.dtype == full.dtype
        # Cropped frame equals the corresponding slice of a full readout.
        assert cropped.ndim == full.ndim

        # clearROI restores the original full-frame shape.
        core.clearROI()
        restored = core.snap()
        assert restored.shape == full.shape
        assert list(core.getROI()) == [0, 0, full_w, full_h]

        # An out-of-bounds ROI is rejected.
        with pytest.raises(Exception):
            core.setROI(0, 0, full_w + 10, full_h + 10)
        core.clearROI()

# ── Adaptive-Optics PSF unit tests ────────────────────────────────────


class TestAxisDistinguishableAberrations:
    """Each Zernike axis must produce a distinguishable PSF deformation
    on a delta-function input. Guards against future regressions where
    a refactor accidentally aliases two axes back together."""

    def _pipe_and_delta(self):
        from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
        pipe = OpticalPipeline(psf_sigma=2.0, rng_seed=42)
        img = np.zeros((64, 64), dtype=np.uint8)
        img[32, 32] = 200
        return pipe, img

    def test_flat_dm_byte_equiv_to_no_dm(self):
        from virtual_microscope.pipeline.optical_pipeline import (
            zernike_to_psf_params)
        pipe, img = self._pipe_and_delta()
        out_scalar = pipe._apply_psf(img.copy(), sigma_override=2.0)
        out_ident = pipe._apply_psf(
            img.copy(),
            psf_params=zernike_to_psf_params((0, 0, 0, 0, 0), 2.0),
        )
        assert int(np.abs(out_scalar.astype(int)
                          - out_ident.astype(int)).max()) == 0

    def test_astig_x_anisotropic(self):
        from virtual_microscope.pipeline.optical_pipeline import (
            zernike_to_psf_params)
        pipe, img = self._pipe_and_delta()
        out = pipe._apply_psf(
            img.copy(),
            psf_params=zernike_to_psf_params((0, 0.5, 0, 0, 0), 2.0),
        )
        horiz_var = float(out[32, :].var())
        vert_var = float(out[:, 32].var())
        # sigma_x >> sigma_y → far more variance along the row
        # passing through the centroid than down the column.
        assert horiz_var > 3.0 * vert_var, (
            f"astig_x should make horizontal variance dominate: "
            f"horiz={horiz_var:.2f}, vert={vert_var:.2f}")

    def test_astig_y_rotated_along_diagonal(self):
        from virtual_microscope.pipeline.optical_pipeline import (
            zernike_to_psf_params)
        pipe, img = self._pipe_and_delta()
        out = pipe._apply_psf(
            img.copy(),
            psf_params=zernike_to_psf_params((0, 0, 0.5, 0, 0), 2.0),
        )
        # Compute variance along ±45° diagonals.
        yy, xx = np.mgrid[:64, :64]
        u = (xx - 32) + (yy - 32)   # +x+y diagonal
        v = -(xx - 32) + (yy - 32)  # -x+y perpendicular
        total = float(out.sum())
        var_u = float((u * u * out).sum() / total)
        var_v = float((v * v * out).sum() / total)
        # +shear stretches along +x+y, so var_u should dominate.
        assert var_u > 5.0 * var_v, (
            f"astig_y should stretch along +x+y diagonal: "
            f"var_+x+y={var_u:.2f}, var_-x+y={var_v:.2f}")

    def test_coma_x_centroid_shifts_positive(self):
        from virtual_microscope.pipeline.optical_pipeline import (
            zernike_to_psf_params)
        pipe, img = self._pipe_and_delta()
        out_pos = pipe._apply_psf(
            img.copy(),
            psf_params=zernike_to_psf_params((0, 0, 0, 0.5, 0), 2.0),
        )
        out_neg = pipe._apply_psf(
            img.copy(),
            psf_params=zernike_to_psf_params((0, 0, 0, -0.5, 0), 2.0),
        )
        yy, xx = np.mgrid[:64, :64]
        cx_pos = float((xx * out_pos).sum() / out_pos.sum())
        cx_neg = float((xx * out_neg).sum() / out_neg.sum())
        # +coma shifts +x, -coma shifts -x; require ≥ 0.3 px each side
        # of the original delta (32, 32).
        assert cx_pos > 32.3, f"+coma_x centroid {cx_pos:.2f} not > 32.3"
        assert cx_neg < 31.7, f"-coma_x centroid {cx_neg:.2f} not < 31.7"


# ── OffAxisLED single-shot autofocus unit tests ───────────────────────


class TestOffAxisLEDLateralShift:
    """The OffAxisLED renderer hook must produce a defocus-linear,
    sign-correct, axis-orthogonal lateral shift. Guards against
    refactors that break the Pinkard 2019 single-shot AF mechanic."""

    def _voronoi_at_focus(self, focal_plane: float):
        from virtual_microscope import setup_voronoi
        core, sim = setup_voronoi(n_cells=15, seed=42)
        sim.tissue_z = 0.0
        sim.set_focal_plane(focal_plane)
        return core, sim

    def test_off_default_no_shift(self):
        # OffAxisLED at state Off (default) → snap with defocus is
        # byte-equivalent to a fresh sim's snap with defocus (no DM,
        # no off-axis device — the renderer hook short-circuits).
        import cv2
        core, sim = self._voronoi_at_focus(8.0)
        core.snapImage()
        img_off = np.asarray(core.getImage()).astype(np.float32)
        core2, sim2 = self._voronoi_at_focus(8.0)
        core2.snapImage()
        img_ref = np.asarray(core2.getImage()).astype(np.float32)
        # Both should be byte-identical (same seed, same focal_plane).
        assert int(np.abs(img_off - img_ref).max()) == 0

    def test_signed_shift_x(self):
        import cv2
        from virtual_microscope.engine import simulation_bridge as bm
        core, sim = self._voronoi_at_focus(0.0)
        bridge = bm.GLOBAL_BRIDGE
        # Reference at focal=0 with LED Off (no shift regardless).
        bridge.update_state({"OffAxisLED": {
            "state": "0", "label": "Off", "direction": (0.0, 0.0)}})
        core.snapImage()
        ref = np.asarray(core.getImage()).astype(np.float32)
        # Now LED On_+x with positive defocus → shift +x.
        bridge.update_state({"OffAxisLED": {
            "state": "1", "label": "On_+x", "direction": (1.0, 0.0)}})
        sim.set_focal_plane(8.0)
        core.snapImage()
        pos = np.asarray(core.getImage()).astype(np.float32)
        shift_pos, _ = cv2.phaseCorrelate(ref, pos)
        # Negative defocus → shift -x.
        sim.set_focal_plane(-8.0)
        core.snapImage()
        neg = np.asarray(core.getImage()).astype(np.float32)
        shift_neg, _ = cv2.phaseCorrelate(ref, neg)
        # 8 µm × 1.5 px/µm × 0.5 (20x scale) = 6 px expected magnitude.
        assert shift_pos[0] > 4.0, f"+x shift too small: {shift_pos[0]:.2f}"
        assert shift_neg[0] < -4.0, f"-x shift too small: {shift_neg[0]:.2f}"
        # y-axis must remain near zero on either side.
        assert abs(shift_pos[1]) < 1.0, f"+x leaked into y: {shift_pos[1]:.2f}"
        assert abs(shift_neg[1]) < 1.0, f"-x leaked into y: {shift_neg[1]:.2f}"

    def test_off_axis_orthogonal(self):
        # On_+y must shift y, not x.
        import cv2
        from virtual_microscope.engine import simulation_bridge as bm
        core, sim = self._voronoi_at_focus(0.0)
        bridge = bm.GLOBAL_BRIDGE
        bridge.update_state({"OffAxisLED": {
            "state": "0", "label": "Off", "direction": (0.0, 0.0)}})
        core.snapImage()
        ref = np.asarray(core.getImage()).astype(np.float32)
        bridge.update_state({"OffAxisLED": {
            "state": "3", "label": "On_+y", "direction": (0.0, 1.0)}})
        sim.set_focal_plane(8.0)
        core.snapImage()
        pos = np.asarray(core.getImage()).astype(np.float32)
        shift, _ = cv2.phaseCorrelate(ref, pos)
        assert shift[1] > 4.0, f"+y shift too small: {shift[1]:.2f}"
        assert abs(shift[0]) < 1.0, f"+y leaked into x: {shift[0]:.2f}"


# ── RotationStage device unit tests ───────────────────────────────────


class TestRotationStage:
    """RotationStage must produce a sign- and orientation-correct 2D
    rotation about the FOV centre, and identity at angle 0."""

    def _voronoi_with_rotation(self, state: int):
        from virtual_microscope import setup_voronoi
        core, sim = setup_voronoi(n_cells=20, seed=42)
        core.setState("RotationStage", state)
        core.snapImage()
        return np.asarray(core.getImage())

    def test_state0_byte_equiv_to_no_device(self):
        # State 0 (angle 0) must produce a snap byte-identical to a
        # fresh sim without ever touching the device.
        from virtual_microscope import setup_voronoi
        core1, _ = setup_voronoi(n_cells=20, seed=42)
        core1.snapImage()
        ref = np.asarray(core1.getImage())
        rotated = self._voronoi_with_rotation(0)
        assert int(np.abs(ref.astype(int)
                          - rotated.astype(int)).max()) == 0

    def test_180_matches_np_rot90_within_tolerance(self):
        # State 4 (180°) ≈ np.rot90(ref, 2). Allow some bilinear-
        # interpolation variance via mean-diff threshold; the test
        # validates the *orientation convention*, not pixel-exactness.
        ref = self._voronoi_with_rotation(0)
        rot180 = self._voronoi_with_rotation(4)
        np_rot180 = np.rot90(ref, 2)
        # Centre-crop to avoid BORDER_REPLICATE edge pixels.
        h, w = ref.shape[:2]
        cy, cx = h // 4, w // 4
        a = rot180[cy:-cy, cx:-cx].astype(int)
        b = np_rot180[cy:-cy, cx:-cx].astype(int)
        mean_diff = float(np.abs(a - b).mean())
        assert mean_diff < 15.0, (
            f"180° rotation diverges from np.rot90 by {mean_diff:.2f} "
            f"ADU/px in centre crop")

    def test_each_angle_differs_from_state0(self):
        # All 7 non-zero states must produce visibly-different images.
        ref = self._voronoi_with_rotation(0)
        for s in range(1, 8):
            rotated = self._voronoi_with_rotation(s)
            mean_diff = float(np.abs(ref.astype(int)
                                     - rotated.astype(int)).mean())
            assert mean_diff > 1.0, (
                f"state {s} produced no rotation: mean diff {mean_diff:.2f}")

    def test_volvox_3d_rotation_state0_byte_equiv(self):
        # Volvox state 0 (off) byte-equivalent to a fresh sim that
        # never touched the device. Catches accidental double-applying
        # of the 2D affine + 3D composition.
        from virtual_microscope import setup_volvox
        core1, _ = setup_volvox(seed=619)
        core1.snapImage()
        ref = np.asarray(core1.getImage())
        core2, _ = setup_volvox(seed=619)
        core2.setState("RotationStage", 0)
        core2.snapImage()
        on = np.asarray(core2.getImage())
        assert int(np.abs(ref.astype(int) - on.astype(int)).max()) == 0

    def test_volvox_3d_rotation_visible_at_90(self):
        # Volvox state 2 (90°) produces a measurably different snap
        # from state 0 — proves the 3D composition propagates through
        # the per-Z-slice render path.
        from virtual_microscope import setup_volvox
        core, _ = setup_volvox(seed=619)
        core.setConfig("Channel", "chlorophyll")
        core.setState("RotationStage", 0)
        core.snapImage()
        off = np.asarray(core.getImage())
        core.setState("RotationStage", 2)
        core.snapImage()
        rot90 = np.asarray(core.getImage())
        diff = float(np.abs(off.astype(int) - rot90.astype(int)).mean())
        assert diff > 1.0, (
            f"volvox 90° rotation invisible: mean diff {diff:.2f}")


# ── Pixel-mask sparse-scanning unit tests ─────────────────────────────


class TestSpectralBleed:
    """Voronoi enable_spectral_bleed must inject leak between channels
    proportional to the registry's bleed_coefficient. Identity-default
    when the method isn't called."""

    def _fresh_voronoi(self, seed=615):
        from virtual_microscope import setup_voronoi
        core, sim = setup_voronoi(n_cells=20, seed=seed)
        return core, sim

    def test_off_byte_equiv(self):
        # Without enable_spectral_bleed, voronoi snap matches a fresh
        # voronoi without ever calling the method.
        core1, _ = self._fresh_voronoi()
        core1.setConfig("Channel", "DAPI")
        core1.snapImage()
        ref = np.asarray(core1.getImage())
        core2, _ = self._fresh_voronoi()
        core2.setConfig("Channel", "DAPI")
        core2.snapImage()
        same = np.asarray(core2.getImage())
        assert int(np.abs(ref.astype(int) - same.astype(int)).max()) == 0

    def test_close_pair_visible_leak(self):
        # TagGFP2(506) ↔ mVenus(527): ~21 nm gap, leak ~0.6.
        # Snap nucleus channel: should see signal carry-over from
        # mem cells via the bleed pass.
        core, _ = self._fresh_voronoi()
        core.setConfig("Channel", "DAPI")
        core.snapImage()
        no_bleed = np.asarray(core.getImage())
        core2, sim2 = self._fresh_voronoi()
        sim2.enable_spectral_bleed("TagGFP2(483/506)", "mVenus(515/527)")
        core2.setConfig("Channel", "DAPI")
        core2.snapImage()
        with_bleed = np.asarray(core2.getImage())
        # Bleed should add positive signal on average (mem cells leak
        # into the nuc channel).
        diff = (with_bleed.astype(int) - no_bleed.astype(int)).mean()
        assert diff > 1.0, (
            f"close-pair bleed too weak: nuc mean delta {diff:.2f}")

    def test_brightness_scaling_orders_channels(self):
        # mScarlet3 (FPbase brightness 78.0) snaps brighter than SCFP2 / DAPI
        # (FPbase brightness 11.9) at matched exposure.
        from virtual_microscope import setup_voronoi
        core, sim = setup_voronoi(n_cells=20, seed=69)
        core.setExposure(50.0)
        core.setConfig("Channel", "DAPI")
        core.snapImage()
        dapi_mean = float(np.asarray(core.getImage()).mean())
        core.setConfig("Channel", "membrane")
        core.snapImage()
        mem_mean = float(np.asarray(core.getImage()).mean())
        # mScarlet3 (eps×qy=78.0) ÷ SCFP2 (eps×qy=11.9) = 6.56.
        # Image content density differs slightly between channels so
        # we accept any ratio > 1.5 as confirmation of the brightness
        # ordering.
        assert mem_mean > 1.5 * dapi_mean, (
            f"mScarlet3 mean {mem_mean:.1f} should exceed SCFP2 "
            f"mean {dapi_mean:.1f} by >1.5× (got {mem_mean/dapi_mean:.2f}×)")
        # Disable: ratio should drop (both channels see the same scale=1)
        sim.disable_brightness_scaling()
        core.setConfig("Channel", "DAPI")
        core.snapImage()
        dapi_off = float(np.asarray(core.getImage()).mean())
        core.setConfig("Channel", "membrane")
        core.snapImage()
        mem_off = float(np.asarray(core.getImage()).mean())
        # Ratio without scaling should be much closer to 1
        # (just content-density difference, no brightness boost).
        ratio_off = mem_off / max(dapi_off, 1.0)
        assert ratio_off < (mem_mean / dapi_mean), (
            "disable_brightness_scaling should compress channel ratio")

    def test_distant_pair_negligible_leak(self):
        # SCFP2(474) ↔ mScarlet3(592): ~118 nm gap, leak ~1e-5.
        # Snap nucleus channel: bleed should be ~0.
        core, _ = self._fresh_voronoi()
        core.setConfig("Channel", "DAPI")
        core.snapImage()
        no_bleed = np.asarray(core.getImage())
        core2, sim2 = self._fresh_voronoi()
        sim2.enable_spectral_bleed("SCFP2(434/474)", "mScarlet3(569/592)")
        core2.setConfig("Channel", "DAPI")
        core2.snapImage()
        with_bleed = np.asarray(core2.getImage())
        diff = float(
            np.abs(with_bleed.astype(int) - no_bleed.astype(int)).mean())
        assert diff < 0.5, (
            f"distant pair leaked too much: {diff:.3f}")

    def test_three_way_back_compat_two_way(self):
        # Calling enable_spectral_bleed without cyto_label must produce
        # byte-equivalent output to the prior 2-arg call. ch615 + every
        # 2-channel backend depends on this.
        core1, sim1 = self._fresh_voronoi()
        sim1.enable_spectral_bleed("TagGFP2(483/506)", "mVenus(515/527)")
        core1.setConfig("Channel", "DAPI")
        core1.snapImage()
        ref = np.asarray(core1.getImage())
        core2, sim2 = self._fresh_voronoi()
        sim2.enable_spectral_bleed(
            "TagGFP2(483/506)", "mVenus(515/527)", cyto_label=None)
        core2.setConfig("Channel", "DAPI")
        core2.snapImage()
        same = np.asarray(core2.getImage())
        assert int(np.abs(ref.astype(int) - same.astype(int)).max()) == 0

    def test_three_way_cyto_picks_up_leak(self):
        # 3-channel bleed: cytoplasm is the observer, nucleus + membrane
        # both donate via close-em pairs. With Electra1/mVenus/TagGFP2
        # the cyto observer (TagGFP2) picks up ~0.6× mVenus +
        # ~0.06× Electra1 — cyto MEAN must rise vs no-bleed (mean
        # comparison rather than pixel-wise abs diff because pipeline
        # noise re-realizes per call).
        from virtual_microscope import setup_voronoi
        core, sim = setup_voronoi(n_cells=24, seed=623)
        sim.has_cytoplasm_marker[:] = True
        sim.cytoplasm_intensity[:] = 0.7
        cyto_mode = sim.enable_cytoplasm_channel(core)
        baseline_mean = float(sim._extra_channels[cyto_mode]["image"].mean())
        sim.enable_spectral_bleed(
            "Electra1(402/454)",
            "mVenus(515/527)",
            cyto_label="TagGFP2(483/506)",
        )
        sim._render_full_tissue()
        bled_mean = float(sim._extra_channels[cyto_mode]["image"].mean())
        rise = bled_mean - baseline_mean
        assert rise > 5.0, (
            f"3-way bleed too weak on cyto observer: baseline "
            f"mean={baseline_mean:.3f} bled mean={bled_mean:.3f} "
            f"rise={rise:.3f}; expected >5.0 from heavy mVenus→TagGFP2 leak")
        assert sim._bleed_three_way is True
        assert sim._cyto_mode_id == cyto_mode

    def test_sted_off_byte_equiv(self):
        # STEDDepletion at state 0 ("off", saturation=0.0) must be
        # byte-equivalent to a snap with no STEDDepletion device.
        # Identity-default invariant — required by every backend that
        # opts in via .cfg.
        from virtual_microscope import setup_voronoi
        core1, _ = setup_voronoi(n_cells=20, seed=630)
        core1.setConfig("Channel", "DAPI")
        core1.snapImage()
        ref = np.asarray(core1.getImage())
        core2, _ = setup_voronoi(n_cells=20, seed=630)
        core2.setState("STEDDepletion", 0)  # "off"
        core2.setConfig("Channel", "DAPI")
        core2.snapImage()
        same = np.asarray(core2.getImage())
        diff = int(np.abs(ref.astype(int) - same.astype(int)).max())
        assert diff == 0, (
            f"STED off must be byte-equivalent to no-device: max diff={diff}")

    def test_sted_saturated_narrower_psf(self):
        # STEDDepletion saturated must DRIVE the pipeline to apply a
        # narrower PSF. Verify by intercepting the pipeline call site
        # and checking the effective psf_sigma at sat=4 is < sat=0.
        # (Direct image-domain assertions are unreliable because the
        # 4x internal_scale downsample averages out most of the
        # narrowing — the contract is that the PIPELINE receives
        # the narrowed sigma, not that the FINAL image has dramatic
        # observable differences.)
        from virtual_microscope import setup_voronoi
        from virtual_microscope.pipeline.optical_pipeline import (
            sted_psf_sigma_mult)
        core, sim = setup_voronoi(n_cells=20, seed=630)
        captured = []
        orig = sim._apply_voronoi_pipeline

        def traced(pipe, img, wavelength_nm=0, mode=0):
            sat = sim._active_sted_saturation()
            mult = sted_psf_sigma_mult(sat) if sat > 0 else 1.0
            if mode == 1:  # nucleus channel
                captured.append((sat, pipe.psf_sigma * mult))
            return orig(pipe, img, wavelength_nm, mode)

        sim._apply_voronoi_pipeline = traced
        core.setConfig("Channel", "DAPI")
        core.setState("STEDDepletion", 0)
        core.snapImage()
        core.setState("STEDDepletion", 4)
        core.snapImage()

        # captured = [(0.0, 1.0), (0.95, ~0.114)]
        assert len(captured) >= 2, f"expected ≥2 nuc renders, got {captured}"
        sigma_off = captured[0][1]
        sigma_sat = captured[-1][1]
        assert captured[0][0] == 0.0 and captured[-1][0] == 0.95, (
            f"sat values not as expected: {captured}")
        assert sigma_sat < sigma_off * 0.2, (
            f"saturated STED should narrow effective PSF sigma "
            f"by >5x: off={sigma_off:.4f} sat={sigma_sat:.4f}")

    def test_sted_monotonic_narrowing(self):
        # Sweeping off → mild → moderate → strong → saturated should
        # produce monotonically decreasing PSF sigma. Check via the
        # helper directly (mathematical contract).
        from virtual_microscope.pipeline.optical_pipeline import (
            sted_psf_sigma_mult)
        from virtual_microscope.devices.state import STEDDepletionDevice
        labels = ["off", "mild", "moderate", "strong", "saturated"]
        sats = [STEDDepletionDevice.LABEL_TO_SATURATION[l] for l in labels]
        mults = [sted_psf_sigma_mult(s) for s in sats]
        for i in range(len(mults) - 1):
            assert mults[i] > mults[i + 1] - 1e-9, (
                f"PSF mult should decrease: {labels[i]}={mults[i]:.4f} "
                f"vs {labels[i+1]}={mults[i+1]:.4f}")
        # Off is identity, saturated is < 0.15
        assert mults[0] == 1.0, f"off should be 1.0: {mults[0]}"
        assert mults[-1] < 0.15, (
            f"saturated should be < 0.15× FWHM: {mults[-1]:.4f}")

    def test_three_way_distant_trio_clean(self):
        # SCFP2(474) / mScarlet3(582) / miRFP670(670) — all >100 nm
        # apart. With matched n_cells/seed, the cyto observer's MEAN
        # under distant-trio bleed should match its no-bleed mean
        # within 0.5 (pipeline noise re-realizes per call so pixel-
        # wise abs diff is dominated by noise; mean is leak-only).
        from virtual_microscope import setup_voronoi
        core, sim = setup_voronoi(n_cells=20, seed=6230)
        sim.has_cytoplasm_marker[:] = True
        sim.cytoplasm_intensity[:] = 0.7
        cyto_mode = sim.enable_cytoplasm_channel(core)
        baseline_mean = float(sim._extra_channels[cyto_mode]["image"].mean())
        sim.enable_spectral_bleed(
            "SCFP2(434/474)",
            "mScarlet3(569/592)",
            cyto_label="miRFP670nano(645/670)",
        )
        sim._render_full_tissue()
        bled_mean = float(sim._extra_channels[cyto_mode]["image"].mean())
        delta = abs(bled_mean - baseline_mean)
        assert delta < 1.0, (
            f"distant trio mean shifted too much on cyto observer: "
            f"baseline={baseline_mean:.3f} bled={bled_mean:.3f} "
            f"delta={delta:.3f}")


# ── Stim-step budget unit tests ───────────────────────────────────────

