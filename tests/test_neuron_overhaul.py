"""Comprehensive biophysical, optical, device, and stability tests for the overhauled neuron backend."""

from __future__ import annotations

import time
import cv2
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends.neuron import BACKEND_INFO, create_sim, setup_neuron
import virtual_microscope.engine.simulation_bridge as bridge_mod


def _stop_live_engine():
    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and getattr(bridge, "_engine", None) is not None:
        bridge._engine.stop()


def test_bidirectional_vesicular_transport_and_ttx_persistence():
    """Vesicles traffic bidirectionally with kinesin/dynein run-pause-reversal kinetics
    and continue moving actively under TTX (Na+ channel block)."""
    sim = create_sim(n_neurons=8, world_size=512, seed=7)

    # Silence neuronal firing with TTX via Perfusion=Drug so only vesicular transport moves
    sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
    for _ in range(8):
        sim.step(1.0)

    pos0 = sim.get_vesicle_positions()
    assert len(pos0) >= 48
    sim.mode = 2
    syn_before = sim.snap_frame(exposure=50.0, intensity=1.0).astype(np.float32)

    for _ in range(30):
        sim.step(1.0)

    pos1 = sim.get_vesicle_positions()
    syn_after = sim.snap_frame(exposure=50.0, intensity=1.0).astype(np.float32)

    displacements = [p1["s"] - p0["s"] for p0, p1 in zip(pos0, pos1)]
    antero_movers = [d for d in displacements if d > 3.0]
    retro_movers = [d for d in displacements if d < -3.0]
    assert len(antero_movers) >= 10, f"Expected >=10 anterograde movers, got {len(antero_movers)}"
    assert len(retro_movers) >= 10, f"Expected >=10 retrograde movers, got {len(retro_movers)}"

    vt = sim.get_ground_truth()["vesicle_transport"]
    assert vt["total_pauses"] > 0, "Expected kinesin/dynein stochastic pauses"
    assert vt["total_reversals"] > 0, "Expected tug-of-war / endpoint reversals"

    # Moving synaptophysin vesicle packets should visibly change the mode-2 image under TTX
    diff = float(np.mean(np.abs(syn_after - syn_before)))
    assert diff > 0.5, f"Expected visible vesicle motion in synaptophysin frame, diff={diff:.3f}"


def test_slm_chr2_optogenetic_cascade_and_nuclear_exclusion():
    """Illuminating an excitatory neuron via UniMMCore SLM triggers immediate GCaMP6f firing,
    downstream postsynaptic cascade, and strictly preserves dark ovoid nuclear exclusion."""
    core, sim = setup_neuron(n_neurons=8, world_size=512, seed=0)
    _stop_live_engine()

    # Zero spontaneous background firing so every spike is cleanly attributable to ChR2 + cascade
    sim._ca_frequency = 0.0
    sim._ca_levels[:] = 0.0
    sim._ca_fire_log.clear()
    sim._synaptic_queue.clear()
    sim._v_mem[:] = -65.0

    adj = sim.get_connectivity_ground_truth()["adjacency"]
    target_idx = next(
        i for i, n in enumerate(sim.neurons)
        if not n["inhibitory"] and any(w > 0 for _, w in adj.get(i, []))
    )
    expected_posts = [post for post, w in adj[target_idx] if w > 0]
    assert expected_posts, "Target excitatory neuron should have >=1 excitatory postsynaptic partner"

    tgt = sim.neurons[target_idx]
    mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(mask, (int(round(tgt["soma_x"])), int(round(tgt["soma_y"]))), 24, 255, -1)

    core.setConfig("Channel", "MAP2-GFP")
    resting_map2 = core.snap().astype(np.float32)

    # Deliver ChR2 blue-light pulse via standard UniMMCore SLM API
    core.setSLMImage("SLM", mask)
    core.displaySLMImage("SLM")
    assert sim._ca_levels[target_idx] >= 0.8, "Illuminated neuron must fire immediately"

    firing_map2 = core.snap().astype(np.float32)

    # Verify bright somatic GCaMP6f surge while preserving dark ovoid nuclear exclusion!
    ncx, ncy = int(round(tgt["nuc_x"])), int(round(tgt["nuc_y"]))
    nr = tgt["nuc_r"]
    sr = tgt["soma_r"]
    yy, xx = np.ogrid[:512, :512]
    r_nuc = np.hypot(xx - ncx, yy - ncy)
    nuc_core = r_nuc <= max(2.0, nr * 0.55)
    peri_ring = (r_nuc >= nr * 0.98) & (r_nuc <= sr * 0.98)

    nuc_mean = float(firing_map2[nuc_core].mean())
    peri_mean = float(firing_map2[peri_ring].mean())
    rest_peri = float(resting_map2[peri_ring].mean())
    assert peri_mean > rest_peri + 12.0, (
        f"Expected strong GCaMP6f somatic brightening ({peri_mean:.1f} vs resting {rest_peri:.1f})"
    )
    assert nuc_mean < peri_mean * 0.72, (
        f"Nuclear exclusion lost during peak firing: nuc={nuc_mean:.1f}, peri={peri_mean:.1f}"
    )

    # Clear SLM and advance 2 steps -> downstream connected postsynaptic neuron(s) must fire!
    core.setSLMImage("SLM", np.zeros((512, 512), dtype=np.uint8))
    core.displaySLMImage("SLM")
    sim.step(1.0)
    sim.step(1.0)

    fired_ids = {nid for _, nid in sim._ca_fire_log}
    assert target_idx in fired_ids
    assert any(p in fired_ids for p in expected_posts), (
        f"Expected downstream cascade to {expected_posts}, got fired_ids={fired_ids}"
    )


def test_perfusion_ttx_bicuculline_wash_and_temperature():
    """Verify reversible Perfusion pharmacology (TTX / Bicuculline / Wash / Fix) & Temperature Q10."""
    sim = create_sim(n_neurons=8, world_size=512, seed=11)

    # 1. Baseline spontaneous firing
    for _ in range(35):
        sim.step(1.0)
    base_fires = len(sim._ca_fire_log)
    assert base_fires >= 2, f"Expected spontaneous firing at baseline, got {base_fires}"

    # 2. Perfusion=Drug (TTX): silences firing completely after onset while vesicles keep moving
    sim.state_devices["Perfusion"] = {"state": 4, "label": "Drug"}
    for _ in range(8):
        sim.step(1.0)
    assert sim._drug_name == "ttx"
    fires_before_ttx_window = len(sim._ca_fire_log)
    s_before_ttx = [v["s"] for v in sim._transport_vesicles]
    for _ in range(25):
        sim.step(1.0)
    ttx_new_fires = len(sim._ca_fire_log) - fires_before_ttx_window
    ttx_ves_motion = sum(abs(v["s"] - s0) for v, s0 in zip(sim._transport_vesicles, s_before_ttx))
    assert ttx_new_fires == 0, f"TTX should silence firing, got {ttx_new_fires} spikes"
    assert ttx_ves_motion > 100.0, f"Vesicular transport must continue under TTX (moved {ttx_ves_motion:.1f})"

    # 3. Perfusion=Wash: washes out TTX and restores spontaneous firing
    sim.state_devices["Perfusion"] = {"state": 6, "label": "Wash"}
    for _ in range(8):
        sim.step(1.0)
    assert not sim._drug_active or sim._drug_effect < 0.1
    fires_before_wash = len(sim._ca_fire_log)
    for _ in range(40):
        sim.step(1.0)
    wash_fires = len(sim._ca_fire_log) - fires_before_wash
    assert wash_fires >= 2, f"Expected recovery of spontaneous firing after washout, got {wash_fires}"

    # 4. Perfusion=Drug_B (Bicuculline): GABA_A block drives high-rate synchronized network bursts
    sim.state_devices["Perfusion"] = {"state": 5, "label": "Drug_B"}
    for _ in range(6):
        sim.step(1.0)
    assert sim._drug_name == "bicuculline"
    fires_before_bic = len(sim._ca_fire_log)
    max_simultaneous = 0
    for _ in range(40):
        sim.step(1.0)
        n_act = int(np.sum(sim._ca_levels > 0.35))
        if n_act > max_simultaneous:
            max_simultaneous = n_act
    bic_fires = len(sim._ca_fire_log) - fires_before_bic
    assert bic_fires > wash_fires * 1.5, (
        f"Bicuculline should boost firing ({bic_fires}) well above baseline ({wash_fires})"
    )
    assert max_simultaneous >= 3, (
        f"Bicuculline should trigger synchronized multi-neuron bursts, max active={max_simultaneous}"
    )

    # 5. Perfusion=Fix: freezes spiking and vesicular transport
    sim.state_devices["Perfusion"] = {"state": 8, "label": "Fix"}
    s_fix0 = [v["s"] for v in sim._transport_vesicles]
    f_fix0 = len(sim._ca_fire_log)
    for _ in range(10):
        sim.step(1.0)
    assert len(sim._ca_fire_log) == f_fix0
    assert all(abs(v["s"] - s0) == 0.0 for v, s0 in zip(sim._transport_vesicles, s_fix0))

    # 6. Temperature Q10 scaling: 37 C is strictly faster than 20 C
    sim_cold = create_sim(n_neurons=8, world_size=512, seed=19)
    sim_warm = create_sim(n_neurons=8, world_size=512, seed=19)
    sim_cold.state_devices["Temperature"] = {"label": "20"}
    sim_warm.state_devices["Temperature"] = {"label": "37"}
    s0_c = [v["s"] for v in sim_cold._transport_vesicles]
    s0_w = [v["s"] for v in sim_warm._transport_vesicles]
    for _ in range(20):
        sim_cold.step(1.0)
        sim_warm.step(1.0)
    dist_cold = sum(abs(v["s"] - s0) for v, s0 in zip(sim_cold._transport_vesicles, s0_c))
    dist_warm = sum(abs(v["s"] - s0) for v, s0 in zip(sim_warm._transport_vesicles, s0_w))
    assert dist_warm > dist_cold * 1.6, f"Expected Q10 speedup: warm={dist_warm:.1f} vs cold={dist_cold:.1f}"


def test_200_step_steady_state_stability():
    """200 continuous steps stay completely finite, bounded, and artifact-free."""
    sim = create_sim(n_neurons=8, world_size=512, seed=3)
    for _ in range(200):
        sim.step(1.0)

    assert np.isfinite(sim._ca_levels).all()
    assert np.isfinite(sim._v_mem).all()
    assert (sim._ca_levels >= 0.0).all() and (sim._ca_levels <= 1.5).all()
    assert (sim._v_mem >= -80.0).all() and (sim._v_mem <= -40.0).all()

    for v in sim._transport_vesicles:
        _, _, total_l, _ = sim._transport_tracks[v["track"]]
        assert 0.0 <= v["s"] <= total_l

    for mode in (0, 1, 2):
        sim.mode = mode
        img = sim.snap_frame(exposure=50.0, intensity=1.0)
        assert img.shape == (512, 512)
        assert img.dtype == np.uint8
        assert np.isfinite(img).all()


def test_zstage_focus_response():
    """ZStage sweep modulates 3D axial focus cleanly with peak sharpness at z=0."""
    core, sim = setup_neuron(n_neurons=8, world_size=512, seed=0)
    _stop_live_engine()
    core.setConfig("Channel", "phase-contrast")
    core.setProperty("Objective", "Label", "20x")

    def _sharpness(img: np.ndarray) -> float:
        lap = cv2.Laplacian(img.astype(np.float32), cv2.CV_32F)
        return float(lap.var())

    core.setPosition("ZStage", 0.0)
    img_z0 = core.snap()
    core.setPosition("ZStage", -2.0)
    img_zm2 = core.snap()
    core.setPosition("ZStage", 10.0)
    img_z10 = core.snap()

    s0 = _sharpness(img_z0)
    s10 = _sharpness(img_z10)
    assert s0 > s10 * 1.4, f"In-focus z=0 ({s0:.1f}) must be sharper than z=10 um ({s10:.1f})"
    # Fine axial sectioning between astrocyte plane (-2 um) and neuronal plane (0 um)
    diff_fine = float(np.mean(np.abs(img_z0.astype(np.float32) - img_zm2.astype(np.float32))))
    assert diff_fine > 1.5, f"Expected fine Z-sectioning response between z=0 and z=-2 (diff={diff_fine:.2f})"


def test_modular_optics_and_laptop_latency():
    """Verify MicroscopeRig transmitted/epi modalities and fast <=60 ms/frame laptop performance."""
    sim = create_sim(n_neurons=8, world_size=512, seed=0)

    # Latency check across modes 0, 1, 2 (warm up 1 frame first)
    for mode in (0, 1, 2):
        sim.mode = mode
        _ = sim.snap_frame(exposure=50.0, intensity=1.0)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            img = sim.snap_frame(exposure=50.0, intensity=1.0)
            ts.append((time.perf_counter() - t0) * 1000.0)
            assert img.shape == (512, 512) and img.dtype == np.uint8
        med_ms = float(np.median(ts))
        assert med_ms <= 60.0, f"mode {mode} too slow: {med_ms:.1f} ms/frame"

    # MicroscopeRig full transmitted + FPbase spectral verification
    rig = MicroscopeRig.from_preset("inverted_widefield")
    try:
        rig.mount(sim, realtime=False)
        bf = rig.snap_channel("Brightfield", exposure=50.0)
        ph = rig.snap_channel("Phase", exposure=50.0)
        dic = rig.snap_channel("DIC", exposure=50.0)
        df = rig.snap_channel("Darkfield", exposure=50.0)
        gfp = rig.snap_channel("GFP", exposure=60.0)
        mscar = rig.snap_channel("mScarlet3", exposure=60.0)

        assert float(np.mean(np.abs(bf.astype(np.float32) - ph.astype(np.float32)))) > 6.0
        assert float(np.mean(np.abs(ph.astype(np.float32) - dic.astype(np.float32)))) > 6.0
        assert float(np.mean(np.abs(dic.astype(np.float32) - df.astype(np.float32)))) > 20.0
        assert float(gfp.max()) >= 80.0
        assert float(mscar.max()) >= 80.0
        rig.unmount()
    finally:
        rig.close()

    # Check BACKEND_INFO metadata completeness
    assert "SLM" in BACKEND_INFO["extra_devices"]
    assert "Perfusion" in BACKEND_INFO["extra_devices"]
    assert "SLM" in BACKEND_INFO["device_effects"]
    assert "Perfusion" in BACKEND_INFO["device_effects"]
