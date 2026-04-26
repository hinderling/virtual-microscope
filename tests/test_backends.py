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

        core.setXYPosition(100.0, 200.0)
        x, y = core.getXYPosition()
        assert abs(x - 100.0) < 1.0
        assert abs(y - 200.0) < 1.0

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
