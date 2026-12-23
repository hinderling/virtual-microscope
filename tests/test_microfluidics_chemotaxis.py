"""Comprehensive physics, chemotaxis, device, and stability tests for the
two-pump Y-junction laminar chemotaxis microfluidics simulator.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

from virtual_microscope.backends.microfluidics import create_sim, setup_microfluidics
import virtual_microscope.engine.simulation_bridge as bridge_mod


def _stop_engine() -> None:
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and getattr(bridge, "_engine", None) is not None:
        bridge._engine.stop()


def _vertical_profile_stats(sim, x_world: float = 340.0) -> tuple[float, float, float, float]:
    """Return (interface_y, c_top_quarter, c_bot_quarter, max_abs_dC_dy) at x_world."""
    ys = np.linspace(sim.geom.y_top + 6.0, sim.geom.y_bot - 6.0, 64)
    cs = np.array([sim.sample_concentration(x_world, float(y)) for y in ys], dtype=np.float64)
    idx_mid = int(np.argmin(np.abs(cs - 0.5)))
    interface_y = float(ys[idx_mid])
    c_top = float(cs[:16].mean())
    c_bot = float(cs[-16:].mean())
    grad = np.abs(np.gradient(cs, float(ys[1] - ys[0])))
    return interface_y, c_top, c_bot, float(grad.max())


# ── 1. UniMMCore two-pump device control ─────────────────────────────────────


def test_two_pump_devices_control_pde_rates():
    """PumpTop and PumpBottom state devices independently drive the PDE flow rates."""
    core, sim = setup_microfluidics(n_cells=24, seed=11)
    _stop_engine()
    try:
        devs = list(core.getLoadedDevices())
        assert "PumpTop" in devs
        assert "PumpBottom" in devs
        assert "Temperature" in devs

        # Default startup is balanced Medium / Medium co-flow
        assert core.getStateLabel("PumpTop") == "Medium"
        assert core.getStateLabel("PumpBottom") == "Medium"
        sim.step(0.1)
        assert sim.pde.q_top == pytest.approx(1.8)
        assert sim.pde.q_bot == pytest.approx(1.8)

        # Asymmetric pump steering via UniMMCore state labels
        core.setStateLabel("PumpTop", "Slow")
        core.setStateLabel("PumpBottom", "Fast")
        sim.step(0.1)
        assert sim.pde.q_top == pytest.approx(0.6)
        assert sim.pde.q_bot == pytest.approx(4.2)

        # Stopping both pumps: the setting is taken at once, the flow runs down with the
        # compliance of tubing and PDMS and then the velocity is identically zero
        core.setStateLabel("PumpTop", "Off")
        core.setStateLabel("PumpBottom", "Off")
        sim.step(0.1)
        assert sim.pde.q_top == pytest.approx(0.0)
        assert sim.pde.q_bot == pytest.approx(0.0)
        for _ in range(15):
            sim.step(1.0)
        assert float(np.abs(sim.pde.u).max()) == 0.0
        assert float(np.abs(sim.pde.v).max()) == 0.0
    finally:
        core.unloadAllDevices()


# ── 2. Laminar flow & pump-ratio interface steering ──────────────────────────


def test_pump_ratio_shifts_laminar_interface_up_and_down():
    """Adjusting PumpTop vs PumpBottom physically steers the C=0.5 interface."""
    sim = create_sim(n_cells=20, channel_width=152, seed=7)

    # Poiseuille parabolic profile check in main channel
    u_mid, _ = sim.sample_velocity(320.0, 256.0)
    u_wall, _ = sim.sample_velocity(320.0, sim.geom.y_top + 10.0)
    assert u_mid > 1.5 * u_wall > 0.0

    # Balanced co-flow: interface near channel midline y=256
    for _ in range(15):
        sim.step(1.0)
    y_bal, c_top_bal, c_bot_bal, _ = _vertical_profile_stats(sim)
    assert abs(y_bal - 256.0) < 8.0, f"Balanced interface off-center: y={y_bal:.1f}"
    assert c_top_bal < 0.15 and c_bot_bal > 0.85

    # Higher PumpBottom than PumpTop -> green chemoattractant stream shifts UPWARD (smaller y)
    sim.set_pump_rates(pump_top="Slow", pump_bottom="Fast")
    for _ in range(35):
        sim.step(1.0)
    y_up, _, _, _ = _vertical_profile_stats(sim)
    assert y_up < y_bal - 28.0, (
        f"High PumpBottom failed to shift interface upward: y_up={y_up:.1f} vs y_bal={y_bal:.1f}"
    )

    # Higher PumpTop than PumpBottom -> green chemoattractant stream shifts DOWNWARD (larger y)
    sim.set_pump_rates(pump_top="Fast", pump_bottom="Slow")
    for _ in range(35):
        sim.step(1.0)
    y_down, _, _, _ = _vertical_profile_stats(sim)
    assert y_down > y_bal + 28.0, (
        f"High PumpTop failed to shift interface downward: y_down={y_down:.1f} vs y_bal={y_bal:.1f}"
    )

    # Symmetric mirror check around y=256
    assert abs((y_up + y_down) * 0.5 - 256.0) < 6.0


def test_peclet_number_controls_interface_sharpness():
    """Fast/Fast flow (high Pe) produces a sharper vertical gradient than Slow/Slow."""
    sim = create_sim(n_cells=16, channel_width=152, seed=13)

    sim.set_pump_rates(pump_top="Fast", pump_bottom="Fast")
    for _ in range(30):
        sim.step(1.0)
    _, _, _, grad_fast = _vertical_profile_stats(sim, x_world=360.0)

    sim.set_pump_rates(pump_top="Slow", pump_bottom="Slow")
    for _ in range(55):
        sim.step(1.0)
    _, _, _, grad_slow = _vertical_profile_stats(sim, x_world=360.0)

    assert grad_fast > 1.5 * grad_slow, (
        f"High-Pe gradient ({grad_fast:.4f}) should be >1.5x sharper than low-Pe ({grad_slow:.4f})"
    )


# ── 3. Stopped flow -> pure Fickian diffusion with mass conservation ─────────


def test_stopped_pumps_trigger_conservative_fickian_diffusion():
    """Stopping both pumps halts advection and diffuses remaining dye flat while conserving mass."""
    sim = create_sim(n_cells=20, channel_width=152, seed=21)
    for _ in range(15):
        sim.step(1.0)

    _, c_top_0, c_bot_0, grad_0 = _vertical_profile_stats(sim, x_world=320.0)
    contrast_0 = c_bot_0 - c_top_0

    # Stop both pumps -> u = 0, pure dC/dt = D lap(C) with Neumann zero-flux walls.
    # Fundamental vertical cosine mode timescale tau_1 = W^2 / (pi^2 D) ~ 97 s,
    # so 100 s reduces top-vs-bottom contrast below 40% while conserving total mass.
    sim.set_pump_rates(pump_top="Off", pump_bottom="Off")
    # While the pressure in the tubing runs down the pulsing pumps still deliver a little
    for _ in range(15):
        sim.step(1.0)
    assert float(np.abs(sim.pde.u).max()) == 0.0
    mass_0 = float(sim.pde.conc[sim.pde.fluid].sum())
    for _ in range(85):
        sim.step(1.0)

    _, c_top_1, c_bot_1, grad_1 = _vertical_profile_stats(sim, x_world=320.0)
    contrast_1 = c_bot_1 - c_top_1
    mass_1 = float(sim.pde.conc[sim.pde.fluid].sum())

    # Exact mass conservation under Neumann PDMS walls
    rel_mass_err = abs(mass_1 - mass_0) / max(mass_0, 1e-6)
    assert rel_mass_err < 1e-4, f"Diffusion mass not conserved: err={rel_mass_err:.6f}"

    # Dramatic gradient & vertical contrast reduction
    assert grad_1 < 0.35 * grad_0, (
        f"Vertical gradient did not diffuse enough: {grad_0:.4f} -> {grad_1:.4f}"
    )
    assert contrast_1 < 0.45 * contrast_0, (
        f"Top/bottom concentration contrast did not flatten: {contrast_0:.3f} -> {contrast_1:.3f}"
    )
    assert c_top_1 > c_top_0 + 0.15, "Dye failed to diffuse upward into former buffer side"


# ── 4. Gradient-sensing chemotactic cell migration ───────────────────────────


def test_cells_chemotactically_migrate_toward_chemoattractant():
    """Chemotactic cells bias migration into the green bottom stream vs non-sensing control."""
    sim_chemo = create_sim(n_cells=36, channel_width=152, chemotaxis_strength=1.2, seed=42)
    sim_ctrl = create_sim(n_cells=36, channel_width=152, chemotaxis_strength=0.0, seed=42)

    # Cells also arrive and leave with the medium; only those on the glass can crawl
    on_chemo, on_ctrl = sim_chemo._cell_attached, sim_ctrl._cell_attached
    y0_chemo = float(sim_chemo._cell_y[on_chemo].mean())
    for _ in range(55):
        sim_chemo.step(1.0)
        sim_ctrl.step(1.0)

    on_chemo, on_ctrl = sim_chemo._cell_attached, sim_ctrl._cell_attached
    y1_chemo = float(sim_chemo._cell_y[on_chemo].mean())
    y1_ctrl = float(sim_ctrl._cell_y[on_ctrl].mean())

    # Bottom stream is at larger y (256..332), so chemotactic cells must shift markedly downward
    assert y1_chemo > y0_chemo + 18.0, (
        f"Chemotactic cells failed to migrate toward bottom stream: {y0_chemo:.1f} -> {y1_chemo:.1f}"
    )
    assert y1_chemo > y1_ctrl + 15.0, (
        f"Chemotactic centroid ({y1_chemo:.1f}) not significantly deeper in attractant than control ({y1_ctrl:.1f})"
    )

    # Cells must occupy higher mean chemoattractant concentration than control
    c_chemo = float(np.mean([
        sim_chemo.sample_concentration(float(x), float(y))
        for x, y in zip(sim_chemo._cell_x[on_chemo], sim_chemo._cell_y[on_chemo])
    ]))
    c_ctrl = float(np.mean([
        sim_ctrl.sample_concentration(float(x), float(y))
        for x, y in zip(sim_ctrl._cell_x[on_ctrl], sim_ctrl._cell_y[on_ctrl])
    ]))
    assert c_chemo > c_ctrl + 0.18, (
        f"Chemotactic cells did not accumulate in attractant: C={c_chemo:.3f} vs ctrl={c_ctrl:.3f}"
    )


def test_pump_flip_steers_cell_population_upward():
    """Raising PumpBottom relative to PumpTop shifts the stream up and shifts cell distribution up."""
    # Some cells have only just landed and have not steered yet: average over three chips
    mean_y, n_upper = {}, {}
    for top, bottom in (("Slow", "Fast"), ("Fast", "Slow")):
        ys = []
        for seed in (99, 1, 2):
            sim = create_sim(n_cells=36, channel_width=152, pump_top=top, pump_bottom=bottom, seed=seed)
            for _ in range(90):
                sim.step(1.0)
            ys.append(sim._cell_y[sim._cell_attached])
        mean_y[top] = float(np.mean([y.mean() for y in ys]))
        n_upper[top] = float(np.mean([np.sum(y < 280.0) for y in ys]))
    mean_y_up, mean_y_dn = mean_y["Slow"], mean_y["Fast"]
    assert mean_y_up < mean_y_dn - 12.0, (
        f"Pump ratio flip did not steer cell population vertically: "
        f"Slow/Fast mean_y={mean_y_up:.1f} vs Fast/Slow mean_y={mean_y_dn:.1f}"
    )
    # Upper/mid chamber occupancy (y < 280) must be markedly higher when PumpBottom expands upward
    n_upper_up, n_upper_dn = n_upper["Slow"], n_upper["Fast"]
    assert n_upper_up >= n_upper_dn + 5, (
        f"Expected markedly more cells at y<280 under Slow/Fast ({n_upper_up}) than Fast/Slow ({n_upper_dn})"
    )


# ── 5. Long-horizon steady-state & steric stability (220+ steps) ─────────────


def test_long_horizon_stability_and_steric_invariants():
    """220-step dynamic pump protocol stays finite, bounded, non-overlapping, and wall-safe."""
    sim = create_sim(n_cells=36, channel_width=152, seed=5)

    schedule = [
        (45, "Medium", "Medium"),
        (45, "Slow", "Fast"),
        (45, "Fast", "Slow"),
        (45, "Off", "Off"),
        (45, "Fast", "Fast"),
    ]
    total_steps = 0
    for n_steps, pt, pb in schedule:
        sim.set_pump_rates(pump_top=pt, pump_bottom=pb)
        for _ in range(n_steps):
            sim.step(1.0)
            total_steps += 1

        # PDE bounds & solid-wall cleanliness
        c = sim.pde.conc
        assert np.isfinite(c).all()
        assert float(c.min()) >= -1e-6 and float(c.max()) <= 1.0 + 1e-6
        assert float(c[~sim.pde.fluid].max()) == 0.0

        # Cell confinement & zero wall clipping
        assert np.isfinite(sim._cell_x).all() and np.isfinite(sim._cell_y).all()
        for i in range(sim.n_cells):
            d_wall = sim.geom.sdf_scalar(float(sim._cell_x[i]), float(sim._cell_y[i]))
            assert d_wall >= float(sim._cell_radius[i]) * 0.85, (
                f"Cell {i} clipped PDMS wall at step {total_steps}: sdf={d_wall:.2f}, r={sim._cell_radius[i]:.2f}"
            )

        # Pairwise non-overlap invariant of the cells on the glass; a floating cell may
        # pass above them
        held = np.flatnonzero(sim._cell_attached)
        assert len(held) > sim.n_cells // 2
        for a, i in enumerate(held):
            for j in held[a + 1:]:
                dist = math.hypot(
                    float(sim._cell_x[j] - sim._cell_x[i]),
                    float(sim._cell_y[j] - sim._cell_y[i]),
                )
                min_allow = 0.92 * float(sim._cell_radius[i] + sim._cell_radius[j])
                assert dist >= min_allow, (
                    f"Cells {i}&{j} overlapped at step {total_steps}: dist={dist:.2f} < {min_allow:.2f}"
                )

    assert total_steps == 225

    # All 3 imaging channels render cleanly after 225 steps
    for mode in (0, 1, 2):
        sim.mode = mode
        frame = sim.snap_frame(exposure=50.0)
        assert frame.shape == (512, 512)
        assert frame.dtype == np.uint8
        assert np.isfinite(frame).all()
        assert float(frame.std()) > 2.0

    # Ground truth telemetry populated cleanly
    gt = sim.get_ground_truth()
    assert gt["n_cells"] == 36
    assert gt["pump_top"] == "Fast" and gt["pump_bottom"] == "Fast"
    assert len(gt["cell_positions"]) == 36
