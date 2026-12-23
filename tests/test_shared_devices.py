"""What every backend shares: camera gain, pixel size, projected light and the live engine."""

import importlib
import time

import cv2
import numpy as np
import pytest

from virtual_microscope.engine import simulation_bridge as sb
from virtual_microscope.engine.realtime import RealtimeEngine


def _open(name):
    core, sim = getattr(importlib.import_module(f"virtual_microscope.backends.{name}"), f"setup_{name}")()[:2]
    if sb.GLOBAL_BRIDGE._engine is not None:
        sb.GLOBAL_BRIDGE._engine.stop()
    return core, sim, sb.GLOBAL_BRIDGE


def test_gain_keeps_the_bit_depth_of_the_camera():
    """Plate reader wells hold more than 255 counts, also with gain."""
    core, _, _ = _open("plate_reader")
    core.setConfig("Channel", core.getAvailableConfigs("Channel")[0])
    core.snapImage()
    plain = np.asarray(core.getImage()).astype(float)
    core.setProperty("Camera", "Gain", 1.5)
    core.snapImage()
    bright = np.asarray(core.getImage())
    assert bright.dtype == np.uint16 and plain.max() > 255
    full = plain > 300
    assert np.allclose(bright[full], 1.5 * plain[full], rtol=0.1)


@pytest.mark.parametrize(("name", "channel"), [("mito", "TMRM"), ("blood_smear", None), ("erk_ktr", "miRFP"), ("histology", None)])
def test_pixel_size_agrees_with_the_picture(name, channel):
    """The same structure is found again where stage move and getPixelSizeUm() put it."""
    core, _, _ = _open(name)
    core.setConfig("Channel", channel or core.getAvailableConfigs("Channel")[0])
    for objective in ("20x", "40x"):
        core.setStateLabel("Objective", objective)
        x, y = core.getXYPosition()
        views = []
        for move in (0.0, 60.0 * core.getPixelSizeUm()):
            core.setXYPosition(x + move, y)
            core.waitForSystem()
            core.snapImage()
            img = np.asarray(core.getImage())
            views.append(cv2.GaussianBlur(img.max(-1) if img.ndim == 3 else img, (0, 0), 1.5))
        core.setXYPosition(x, y)
        score = cv2.matchTemplate(views[1], views[0][156:356, 156:356], cv2.TM_CCOEFF_NORMED)
        _, best, _, (col, row) = cv2.minMaxLoc(score)
        assert best > 0.8
        assert abs(156 - col - 60) <= 1 and abs(156 - row) <= 1, f"{name} {objective}"


def _middle(light):
    ys, xs = np.nonzero(np.asarray(light) > 0.3 * np.max(light))
    return np.array([xs.mean() + 0.5, ys.mean() + 0.5])


def _granule_light(sim):
    pattern, x0, y0, fov = sim._light_view
    return np.array([x0, y0]) + _middle(pattern) * fov / pattern.shape[0]


def _heart_light(sim):
    cells = sim._sheet._lab
    return _middle(np.isin(cells, np.flatnonzero(sim._light) + 1)) * sim.width / cells.shape[0]


LIGHT = {       # where the light is on the sample (world px), and how exactly that can be told
    "bacteria": (lambda s: _middle(s._stim_mask), 1.5),
    "cardio": (_heart_light, 30.0),             # whole cells respond
    "dictyostelium": (lambda s: _middle(s._slm_mask), 1.5),
    "neuron": (lambda s: _middle(s._slm_mask), 1.5),
    "optogenetic": (lambda s: _middle(s.pop.light), 1.5),
    "reaction_diffusion": (lambda s: _middle(s._stim_mask), 1.5),
    "stress_granule": (_granule_light, 1.5),
    "volvox": (lambda s: s.pond.light_points[:, :2].mean(0), 3.0),
    "wound_healing": (lambda s: _middle(s._last_slm_ablation_mask), 1.5),
}


@pytest.mark.parametrize("name", LIGHT)
def test_projected_light_lands_where_the_camera_sees_it(name):
    """Off-centre spot, 20x, stage moved: right at once, and unchanged by the next picture."""
    where, tolerance = LIGHT[name]
    core, sim, bridge = _open(name)
    core.setStateLabel("Objective", "20x")
    x, y = core.getXYPosition()
    core.setXYPosition(x + 50.0, y - 30.0)
    core.waitForSystem()
    core.snapImage()
    spot = np.zeros((512, 512), np.uint8)
    spot[330:410, 90:170] = 255
    expected = np.asarray(sim.camera_offset, float)[:2] + 256.0 + (np.array([130.0, 370.0]) - 256.0) * core.getPixelSizeUm()
    bridge.set_slm_mask(spot)
    assert np.abs(where(sim) - expected).max() < tolerance
    core.snapImage()
    assert np.abs(where(sim) - expected).max() < tolerance
    bridge.set_slm_mask(None)


@pytest.mark.parametrize(("step_ms", "lowest", "highest"), [(0.0, 18.0, 31.0), (60.0, 4.0, 10.5)])
def test_live_engine_is_smooth_but_leaves_time_for_the_camera(step_ms, lowest, highest):
    """Cheap simulations move about as often as a live view refreshes, expensive ones less often."""
    class Sample:
        ticks = 0

        def step(self, dt):
            self.ticks += 1
            time.sleep(step_ms / 1000.0)

    sample = Sample()
    engine = RealtimeEngine(sample)
    engine.start()
    time.sleep(1.0)                 # it needs a few ticks to learn what a step costs
    first, start = sample.ticks, time.monotonic()
    time.sleep(1.5)
    rate = (sample.ticks - first) / (time.monotonic() - start)
    engine.stop()
    assert lowest < rate < highest
