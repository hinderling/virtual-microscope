"""Showcase images for the blood_smear backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def center_on(sim, wx: float, wy: float) -> None:
    """Drive the stage so that world coordinate (wx, wy) is centred, and refocus."""
    sim.camera_offset = np.array(
        [wx - sim.viewport_width * 0.5, wy - sim.viewport_height * 0.5], dtype=np.float64
    )
    sim.focal_plane = sim.get_focus_height()


def _panel(sim, objective: int, wx: float, wy: float) -> np.ndarray:
    sim.current_objectiv = objective
    center_on(sim, wx, wy)
    return gray_to_rgb(snap_channel(sim, mode=0, exposure=50.0, intensity=1.0), stretch=False)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Four 512 x 512 RGB Wright-Giemsa panels.

    1. 100x, healthy blood: neutrophil, lymphocyte and monocyte in the monolayer.
    2. 100x, pathology: sickle and target cells, spherocytes, fragments, rouleaux, eosinophil.
    3. 100x, basophil and red cell inclusions (Howell-Jolly, stippling, burr cells).
    4. 40x overview at the feather edge, where the smear runs out in fingers.
    """
    from virtual_microscope.backends.blood_smear.sim import BloodSmearSim

    c = 256.0
    healthy = BloodSmearSim(
        seed=seed + 11, n_platelets=90,
        featured_wbcs=[("neutrophil", c - 24, c - 22), ("lymphocyte", c + 22, c + 1), ("monocyte", c - 16, c + 25)],
    )
    sick = BloodSmearSim(
        seed=seed + 23, n_platelets=90, rouleaux_fraction=0.12,
        abnormal_rbc={"sickle": 0.10, "target": 0.09, "spherocyte": 0.06, "elliptocyte": 0.07,
                      "schistocyte": 0.06, "teardrop": 0.03},
        featured_wbcs=[("eosinophil", c + 20, c - 16)],
    )
    inclusions = BloodSmearSim(
        seed=seed + 37, n_platelets=110,
        abnormal_rbc={"polychromatic": 0.05, "howell_jolly": 0.05, "basophilic_stippling": 0.05,
                      "echinocyte": 0.06, "stomatocyte": 0.03},
        featured_wbcs=[("basophil", c - 21, c - 18), ("neutrophil", c + 24, c + 21), ("lymphocyte", c + 24, c - 26)],
    )
    edge = healthy._smear.edge(c)
    return [
        _panel(healthy, 100, c, c),
        _panel(sick, 100, c, c),
        _panel(inclusions, 100, c, c),
        _panel(healthy, 40, float(edge) - 62.0, c),
    ]
