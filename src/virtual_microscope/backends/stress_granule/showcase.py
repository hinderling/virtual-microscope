"""Showcase images for the stress_granule backend: one cell before, during and after assembly."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import composite_add, tint_fluorescence

_GFP_GREEN = (40, 255, 70)
_DAPI_BLUE = (40, 95, 255)
_MEMBRANE_MAGENTA = (225, 60, 190)


def brightest_neighbourhood(sim, field: float) -> tuple[float, float]:
    """Stage position whose field of view (``field`` world px) shows the most reporter."""
    p, w = sim.cell_centroids, sim.expression
    d = p[:, None] - p[None]
    d -= np.round(d / (sim.width, sim.height)) * (sim.width, sim.height)
    near = np.exp(-(d ** 2).sum(-1) / (2.0 * (0.4 * field) ** 2))
    best = int(np.argmax(np.einsum("ij,j->i", near, np.minimum(w, 1.5))))
    x, y = p[best] - (sim.width / 2.0, sim.height / 2.0)
    return float(x), float(y)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return four 512x512 RGB images.

    1. unstressed cells: diffuse G3BP1-GFP and nuclei (40x)
    2. the same cells 16 s after arsenite: many small granules
    3. ... and after 55 s: fewer, larger granules in a dimmer cytosol
    4. overview of the stressed culture with membranes and nuclei (20x)
    """
    from virtual_microscope.backends.stress_granule import setup_stress_granule

    core, sim = setup_stress_granule(seed=seed, realtime=False)
    core.setXYPosition(*brightest_neighbourhood(sim, 128.0))

    def panel(membrane: bool = False) -> np.ndarray:
        core.setExposure(50.0)
        layers = []
        for channel, colour, span in (("granule-channel", _GFP_GREEN, 170.0), ("DAPI", _DAPI_BLUE, 190.0),
                                      ("membrane", _MEMBRANE_MAGENTA, 150.0))[:3 if membrane else 2]:
            core.setConfig("Channel", channel)
            layers.append(tint_fluorescence(core.snap(), colour, plow=1.0, phigh=99.95, lo_cap=9.0,
                                            min_span=span, gamma=0.8))
        out = layers[0]
        for layer in layers[1:]:
            out = composite_add(out, layer)
        return out

    core.setProperty("Objective", "Label", "40x")
    images = [panel()]
    core.setState("Perfusion", 4)
    for steps in (32, 78):
        for _ in range(steps):
            sim.step(0.5)
        images.append(panel())
    core.setProperty("Objective", "Label", "20x")
    images.append(panel(membrane=True))
    return images
