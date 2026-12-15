"""Showcase images for the blood_smear backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def _center_camera_on(sim, wx: float, wy: float) -> None:
    """Position the stage camera so world coordinate (wx, wy) sits at viewport center."""
    sim.camera_offset = np.array(
        [wx - sim.viewport_width * 0.5, wy - sim.viewport_height * 0.5],
        dtype=np.float64,
    )


def _place_featured_wbcs(
    sim, cx: float, cy: float, specs: list[tuple[str, float, float]], clear_fov_radius: float = 55.0
) -> None:
    """Place featured WBC subtypes cleanly in the showcase FOV without collisions."""
    n_feat = min(len(specs), sim.n_wbc)
    rbc_scale = sim._RBC_WORLD_R / (sim._RBC_UM / 2.0)

    for idx in range(n_feat):
        wtype, dx, dy = specs[idx]
        sim._wbc_types[idx] = wtype
        sim._wbc_x[idx] = cx + dx
        sim._wbc_y[idx] = cy + dy
        sim._wbc_radius[idx] = (sim.WBC_TYPES[wtype]["size_um"] / 2.0) * rbc_scale

    # Move any non-featured WBCs that sit too close to the featured FOV out of collision range
    for j in range(n_feat, sim.n_wbc):
        if np.hypot(sim._wbc_x[j] - cx, sim._wbc_y[j] - cy) < clear_fov_radius:
            ang = float((j * 2.39996) % (2.0 * np.pi))
            dist = clear_fov_radius + 35.0
            sim._wbc_x[j] = float(np.clip(cx + np.cos(ang) * dist, 24.0, sim.width - 24.0))
            sim._wbc_y[j] = float(np.clip(cy + np.sin(ang) * dist, 24.0, sim.height - 24.0))

    # Gently displace nearby non-rouleaux RBCs & platelets around featured WBCs
    for idx in range(n_feat):
        wx, wy, wr = sim._wbc_x[idx], sim._wbc_y[idx], sim._wbc_radius[idx]
        if sim.n_rbc > 0:
            dx = sim._rbc_x - wx
            dy = sim._rbc_y - wy
            dist = np.hypot(dx, dy) + 1e-5
            min_d = wr + sim._rbc_radius * 0.96
            hit = (dist < min_d) & (~sim._rbc_in_rouleaux)
            if np.any(hit):
                push = (min_d[hit] - dist[hit]) / dist[hit]
                sim._rbc_x[hit] = np.clip(sim._rbc_x[hit] + dx[hit] * push, 14.0, sim.width - 14.0)
                sim._rbc_y[hit] = np.clip(sim._rbc_y[hit] + dy[hit] * push, 14.0, sim.height - 14.0)
        if sim.n_platelets > 0:
            dx = sim._plt_x - wx
            dy = sim._plt_y - wy
            dist = np.hypot(dx, dy) + 1e-5
            min_p = wr + 3.5
            hit_p = dist < min_p
            if np.any(hit_p):
                push = (min_p - dist[hit_p]) / dist[hit_p]
                sim._plt_x[hit_p] = np.clip(sim._plt_x[hit_p] + dx[hit_p] * push, 14.0, sim.width - 14.0)
                sim._plt_y[hit_p] = np.clip(sim._plt_y[hit_p] + dy[hit_p] * push, 14.0, sim.height - 14.0)

    sim._invalidate_caches()


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 crisp 512x512 true-RGB Wright-Giemsa hematology atlas panels.

    1. 100x oil-immersion normal peripheral blood smear (biconcave RBCs with
       central pallor, segmented neutrophil, lymphocyte, monocyte, platelets).
    2. 100x oil-immersion hematopathology (sickle cells, target cells,
       microspherocytes, elliptocytes, schistocytes, rouleaux stack, eosinophil).
    3. 100x oil-immersion leukocyte & inclusion detail (basophil, segmented
       neutrophil, lymphocyte, polychromatic / Howell-Jolly / stippled / burr RBCs).
    4. 40x high-dry hematology scan (dense monolayer, multiple WBCs, rouleaux).
    """
    from virtual_microscope.backends.blood_smear.sim import BloodSmearSim

    # 1 — 100x Normal peripheral blood smear (monolayer + neutrophil, lymphocyte, monocyte)
    sim1 = BloodSmearSim(
        world_size=512,
        n_rbc=960,
        n_wbc=24,
        n_platelets=150,
        seed=seed + 11,
        internal_scale=4,
    )
    sim1.current_objectiv = 100
    _place_featured_wbcs(
        sim1,
        256.0,
        256.0,
        [
            ("neutrophil", -21.0, -21.0),
            ("lymphocyte", 20.0, 2.0),
            ("monocyte", -14.0, 23.0),
        ],
        clear_fov_radius=58.0,
    )
    _center_camera_on(sim1, 256.0, 256.0)
    img1 = gray_to_rgb(snap_channel(sim1, mode=0, exposure=50.0, intensity=1.0), stretch=False)

    # 2 — 100x Pathology: sickle, target, spherocyte, elliptocyte, schistocyte, rouleaux, eosinophil
    sim2 = BloodSmearSim(
        world_size=512,
        n_rbc=960,
        n_wbc=20,
        n_platelets=150,
        abnormal_rbc={
            "sickle": 0.09,
            "target": 0.09,
            "spherocyte": 0.08,
            "elliptocyte": 0.08,
            "schistocyte": 0.07,
        },
        rouleaux_fraction=0.14,
        seed=seed + 23,
        internal_scale=4,
    )
    sim2.current_objectiv = 100
    cx2, cy2 = 256.0, 256.0
    if sim2._rouleaux_stacks:
        best_stack = min(
            sim2._rouleaux_stacks,
            key=lambda st: (st["center"][0] - 256.0) ** 2 + (st["center"][1] - 256.0) ** 2,
        )
        cx2 = float(np.clip(best_stack["center"][0], 72.0, 440.0))
        cy2 = float(np.clip(best_stack["center"][1], 72.0, 440.0))
    _place_featured_wbcs(
        sim2, cx2, cy2, [("eosinophil", 22.0, -17.0)], clear_fov_radius=58.0
    )
    _center_camera_on(sim2, cx2, cy2)
    img2 = gray_to_rgb(snap_channel(sim2, mode=0, exposure=50.0, intensity=1.0), stretch=False)

    # 3 — 100x Leukocyte differential & erythrocyte inclusions
    sim3 = BloodSmearSim(
        world_size=512,
        n_rbc=960,
        n_wbc=24,
        n_platelets=170,
        abnormal_rbc={
            "polychromatic": 0.06,
            "howell_jolly": 0.06,
            "basophilic_stippling": 0.06,
            "echinocyte": 0.06,
        },
        seed=seed + 37,
        internal_scale=4,
    )
    sim3.current_objectiv = 100
    _place_featured_wbcs(
        sim3,
        256.0,
        256.0,
        [
            ("basophil", -21.0, -18.0),
            ("neutrophil", 20.0, 19.0),
            ("lymphocyte", 19.0, -22.0),
        ],
        clear_fov_radius=58.0,
    )
    _center_camera_on(sim3, 256.0, 256.0)
    img3 = gray_to_rgb(snap_channel(sim3, mode=0, exposure=50.0, intensity=1.0), stretch=False)

    # 4 — 40x High-dry monolayer overview with multiple WBCs & rouleaux chains
    sim4 = BloodSmearSim(
        world_size=512,
        n_rbc=960,
        n_wbc=28,
        n_platelets=160,
        abnormal_rbc={"target": 0.05, "sickle": 0.04, "spherocyte": 0.04},
        rouleaux_fraction=0.14,
        seed=seed + 53,
        internal_scale=4,
    )
    sim4.current_objectiv = 40
    _place_featured_wbcs(
        sim4,
        256.0,
        256.0,
        [
            ("neutrophil", -42.0, -32.0),
            ("eosinophil", 40.0, -28.0),
            ("monocyte", -34.0, 36.0),
            ("lymphocyte", 44.0, 34.0),
        ],
        clear_fov_radius=95.0,
    )
    _center_camera_on(sim4, 256.0, 256.0)
    img4 = gray_to_rgb(snap_channel(sim4, mode=0, exposure=50.0, intensity=1.0), stretch=False)

    del sim1, sim2, sim3, sim4
    return [img1, img2, img3, img4]
