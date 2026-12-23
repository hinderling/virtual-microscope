"""Unit and integration tests for modular MicroscopeRig, rig-scoped SimulationBridge,
EpiLEDDevice, TransmittedLEDDevice, CondenserDevice, and standard hardware .cfg presets.
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest
from pymmcore_plus.experimental.unicore import UniMMCore

from virtual_microscope.backends.bacteria import create_sim as create_bacteria
from virtual_microscope.backends.blood_smear import create_sim as create_blood_smear
from virtual_microscope.devices import (
    CondenserDevice,
    EpiLEDDevice,
    FilterWheelDevice,
    LEDDevice,
    TransmittedLEDDevice,
)
from virtual_microscope.engine.rig import (
    MicroscopeRig,
    RigCapabilities,
    get_rig_cfg_path,
    list_rig_presets,
)
import virtual_microscope.engine.simulation_bridge as bridge_module
from virtual_microscope.engine.simulation_bridge import (
    BRIDGE_REGISTRY,
    SimulationBridge,
)


class TestNewStateDevices:
    """Tests for EpiLEDDevice, TransmittedLEDDevice, CondenserDevice, and legacy compat."""

    def test_epi_led_states_power_and_wavelengths(self):
        core = UniMMCore()
        dev = EpiLEDDevice()
        core.loadPyDevice("EpiLED", dev)
        core.initializeAllDevices()

        expected_peaks = {
            "Off": 0,
            "UV": 385,
            "BLUE": 470,
            "CYAN": 505,
            "GREEN": 555,
            "YELLOW": 575,
            "ORANGE": 590,
            "RED": 635,
        }
        assert list(core.getAllowedPropertyValues("EpiLED", "Label")) == list(
            expected_peaks.keys()
        )
        assert float(core.getProperty("EpiLED", "Power")) == pytest.approx(100.0)
        assert core.isPropertyReadOnly("EpiLED", "Wavelength_nm")

        for idx, (label, nm) in enumerate(expected_peaks.items()):
            core.setStateLabel("EpiLED", label)
            assert core.getState("EpiLED") == idx
            assert core.getStateLabel("EpiLED") == label
            assert int(core.getProperty("EpiLED", "Wavelength_nm")) == nm

        core.setProperty("EpiLED", "Power", 42.5)
        assert float(core.getProperty("EpiLED", "Power")) == pytest.approx(42.5)
        core.unloadAllDevices()

    def test_transmitted_led_states_and_power(self):
        core = UniMMCore()
        dev = TransmittedLEDDevice()
        core.loadPyDevice("TransmittedLED", dev)
        core.initializeAllDevices()

        assert tuple(core.getAllowedPropertyValues("TransmittedLED", "Label")) == (
            "Off",
            "WHITE",
        )
        assert core.getStateLabel("TransmittedLED") == "Off"
        assert float(core.getProperty("TransmittedLED", "Power")) == pytest.approx(100.0)

        core.setStateLabel("TransmittedLED", "WHITE")
        assert core.getState("TransmittedLED") == 1
        assert core.getStateLabel("TransmittedLED") == "WHITE"

        core.setProperty("TransmittedLED", "Power", 65.0)
        assert float(core.getProperty("TransmittedLED", "Power")) == pytest.approx(65.0)
        core.unloadAllDevices()

    def test_condenser_modes_configurable_and_dic_angle(self):
        # Full 4-mode condenser
        core_full = UniMMCore()
        core_full.loadPyDevice("Condenser", CondenserDevice())
        core_full.initializeAllDevices()
        assert tuple(core_full.getAllowedPropertyValues("Condenser", "Label")) == (
            "Brightfield",
            "Phase",
            "DIC",
            "Darkfield",
        )
        assert float(core_full.getProperty("Condenser", "DICAngle")) == pytest.approx(45.0)
        core_full.setStateLabel("Condenser", "DIC")
        core_full.setProperty("Condenser", "DICAngle", 135.0)
        assert core_full.getStateLabel("Condenser") == "DIC"
        assert float(core_full.getProperty("Condenser", "DICAngle")) == pytest.approx(135.0)
        core_full.unloadAllDevices()

        # BF-only condenser via pre-init property
        core_bf = UniMMCore()
        core_bf.loadPyDevice("Condenser", CondenserDevice())
        core_bf.setProperty("Condenser", "AvailableModes", "Brightfield")
        core_bf.initializeAllDevices()
        assert tuple(core_bf.getAllowedPropertyValues("Condenser", "Label")) == (
            "Brightfield",
        )
        core_bf.unloadAllDevices()

        # Comma-delimited Python init subset
        core_sub = UniMMCore()
        core_sub.loadPyDevice("Condenser", CondenserDevice("Brightfield,Phase"))
        core_sub.initializeAllDevices()
        assert tuple(core_sub.getAllowedPropertyValues("Condenser", "Label")) == (
            "Brightfield",
            "Phase",
        )
        core_sub.unloadAllDevices()

    def test_legacy_led_and_filter_wheel_unchanged(self):
        core = UniMMCore()
        core.loadPyDevice("LED", LEDDevice())
        core.loadPyDevice("Filter Wheel", FilterWheelDevice())
        core.initializeAllDevices()
        assert "WHITE" in core.getAllowedPropertyValues("LED", "Label")
        assert "Open" in core.getAllowedPropertyValues("Filter Wheel", "Label")
        assert len(core.getAllowedPropertyValues("Filter Wheel", "Label")) == 9
        core.unloadAllDevices()


class TestRigPresetsAndCapabilities:
    """Loading all 3 standard hardware .cfg presets and inspecting capabilities."""

    def test_list_rig_presets(self):
        presets = list_rig_presets()
        assert presets == [
            "inverted_brightfield",
            "inverted_widefield",
            "inverted_widefield_dmd",
        ]
        with pytest.raises(ValueError, match="Unknown microscope rig preset"):
            MicroscopeRig.from_preset("nonexistent_rig")

    def test_inverted_widefield_preset(self):
        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            assert rig.sample is None
            assert rig.name == "inverted_widefield"
            assert rig.cfg_path == get_rig_cfg_path("inverted_widefield")

            caps = rig.capabilities
            assert isinstance(caps, RigCapabilities)
            assert caps.has_epi is True
            assert caps.has_transmitted is True
            assert caps.has_filter_wheel is True
            assert caps.has_slm is False
            assert caps.has_xy is True
            assert caps.has_z is True
            assert caps.has_shutter is True
            assert caps.has_temperature is True
            assert caps.has_perfusion is True
            assert caps.has_fluidics is True
            assert caps.condenser_modes == ("Brightfield", "Phase", "DIC", "Darkfield")
            assert caps.epi_lines == (
                "UV", "BLUE", "CYAN", "GREEN", "YELLOW", "ORANGE", "RED"
            )
            assert len(caps.filters) == 9
            assert caps.objectives == ("10x", "20x", "40x", "100x")

            # Dict-like capability access
            assert caps["has_epi"] is True
            assert "has_slm" in caps
            assert caps.to_dict()["has_slm"] is False

            expected_channels = {
                "Brightfield", "Phase", "DIC", "Darkfield",
                "Calcofluor", "DAPI", "GFP", "mVenus",
                "TRITC", "mScarlet3", "mCherry", "Cy5",
            }
            assert set(rig.channels) == expected_channels

    def test_inverted_widefield_dmd_preset(self):
        with MicroscopeRig.from_preset("inverted_widefield_dmd") as rig:
            caps = rig.capabilities
            assert caps.has_slm is True
            assert caps.has_epi is True
            assert caps.has_transmitted is True
            assert "SLM" in rig.devices
            assert "SLM-Mode" in rig.devices
            assert "CyanStim" in rig.channels

            # Verify SLM accepts 512x512 uint8 mask without error
            mask = np.zeros((512, 512), dtype=np.uint8)
            mask[200:300, 200:300] = 255
            rig.core.setSLMImage("SLM", mask)
            rig.core.displaySLMImage("SLM")
            assert rig.bridge.get_slm_mask().sum() > 0

    def test_inverted_brightfield_preset(self):
        with MicroscopeRig.from_preset("inverted_brightfield") as rig:
            caps = rig.capabilities
            assert caps.has_transmitted is True
            assert caps.has_epi is False
            assert caps.has_filter_wheel is False
            assert caps.has_slm is False
            assert caps.has_temperature is False
            assert caps.has_perfusion is False
            assert caps.has_fluidics is False
            assert caps.has_xy is True
            assert caps.has_z is True
            assert caps.condenser_modes == ("Brightfield", "Phase")
            assert caps.epi_lines == ()
            assert caps.filters == ()
            assert set(rig.channels) == {"Brightfield", "Phase"}

            with pytest.raises(ValueError, match="not defined on rig"):
                rig.snap_channel("GFP")

    def test_direct_load_system_configuration_hardware_only_cfg(self):
        """Hardware .cfg with Backend=none can also be loaded directly via UniMMCore."""
        core = UniMMCore()
        core.loadSystemConfiguration(str(get_rig_cfg_path("inverted_brightfield")))
        core.snapImage()
        img = core.getImage()
        assert img.shape == (512, 512)
        assert img.dtype == np.uint8
        core.unloadAllDevices()


class TestEmptyStageSnap:
    """Snapping with no sample mounted returns realistic blank optical frames."""

    def test_empty_stage_brightfield_vs_epi_vs_darkfield(self):
        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            assert rig.sample is None

            # Brightfield: top white lamp ON -> bright vignetted field
            bf_full = rig.snap_channel("Brightfield", exposure=50.0)
            assert bf_full.shape == (512, 512)
            assert bf_full.dtype == np.uint8
            assert float(bf_full.mean()) > 120.0
            # Center brighter than corner due to Köhler vignetting
            center_mean = float(bf_full[224:288, 224:288].mean())
            corner_mean = float(bf_full[0:64, 0:64].mean())
            assert center_mean > corner_mean + 5.0

            # Dimming TransmittedLED Power lowers blank lamp intensity
            rig.core.setProperty("TransmittedLED", "Power", 30.0)
            rig.core.snapImage()
            bf_dim = rig.core.getImage()
            assert float(bf_dim.mean()) < float(bf_full.mean()) * 0.5
            rig.core.setProperty("TransmittedLED", "Power", 100.0)

            # Epi-only (GFP: TransmittedLED=Off, EpiLED=BLUE) -> dark sCMOS floor
            gfp_empty = rig.snap_channel("GFP", exposure=50.0)
            assert gfp_empty.shape == (512, 512)
            assert float(gfp_empty.mean()) < 25.0
            assert float(gfp_empty.std()) > 0.5  # realistic read noise

            # Darkfield empty stage -> dark floor
            df_empty = rig.snap_channel("Darkfield", exposure=50.0)
            assert float(df_empty.mean()) < 25.0

            # Closed shutter with AutoShutter=False -> dark frame
            rig.core.setConfig("Channel", "Brightfield")
            rig.core.setAutoShutter(False)
            rig.core.setShutterOpen(False)
            rig.core.snapImage()
            dark_shutter = rig.core.getImage()
            assert float(dark_shutter.mean()) < 25.0


class TestMultiRigIsolation:
    """Two MicroscopeRig instances coexist simultaneously with complete isolation."""

    def test_two_independent_rigs_do_not_interfere(self):
        sentinel_global = object()
        prev_global = bridge_module.GLOBAL_BRIDGE
        bridge_module.GLOBAL_BRIDGE = sentinel_global
        try:
            rig_a = MicroscopeRig.from_preset("inverted_widefield")
            rig_b = MicroscopeRig.from_preset("inverted_widefield_dmd")

            # Rig creation must NOT overwrite GLOBAL_BRIDGE
            assert bridge_module.GLOBAL_BRIDGE is sentinel_global
            assert rig_a.bridge is not rig_b.bridge
            assert rig_a._registry_id in BRIDGE_REGISTRY
            assert rig_b._registry_id in BRIDGE_REGISTRY

            sim_a = create_bacteria(n_cells=15, seed=101)
            sim_b = create_bacteria(n_cells=15, seed=202)
            rig_a.mount(sim_a, realtime=False)
            rig_b.mount(sim_b, realtime=False)

            assert sim_a._rig_bridge is rig_a.bridge
            assert sim_b._rig_bridge is rig_b.bridge

            # Move stage, Z, objective, and channel ONLY on rig_a
            rig_a.core.setXYPosition(40.0, -25.0)
            rig_a.core.setPosition(4.5)
            rig_a.core.setStateLabel("Objective", "40x")
            rig_a.core.setConfig("Channel", "GFP")
            rig_a.core.setProperty("EpiLED", "Power", 55.0)

            # Verify rig_a updated sim_a
            assert rig_a.core.getXYPosition() == pytest.approx((40.0, -25.0))
            assert rig_a.core.getPosition() == pytest.approx(4.5)
            assert sim_a.focal_plane == pytest.approx(4.5)
            assert sim_a.state_devices["EpiLED"]["label"] == "BLUE"
            assert sim_a.state_devices["EpiLED"]["power"] == pytest.approx(55.0)
            assert sim_a.state_devices["Objective"]["label"] == "40x"

            # Verify rig_b and sim_b remain completely untouched!
            assert rig_b.core.getXYPosition() == pytest.approx((0.0, 0.0))
            assert rig_b.core.getPosition() == pytest.approx(0.0)
            assert sim_b.focal_plane == pytest.approx(0.0)
            assert sim_b.state_devices["EpiLED"]["label"] == "Off"
            assert sim_b.state_devices["TransmittedLED"]["label"] == "WHITE"
            assert sim_b.state_devices["Objective"]["label"] == "10x"

            # Independent snaps work concurrently without cross-talk
            img_a = rig_a.snap_channel("GFP")
            img_b = rig_b.snap_channel("Brightfield")
            assert img_a.shape == (512, 512)
            assert img_b.shape == (512, 512)
            # GFP fluorescence has dark background; Brightfield has bright background
            assert float(np.median(img_a)) < 40.0
            assert float(np.median(img_b)) > 80.0

            reg_a_id = rig_a._registry_id
            reg_b_id = rig_b._registry_id
            rig_a.close()
            rig_b.close()
            assert reg_a_id not in BRIDGE_REGISTRY
            assert reg_b_id not in BRIDGE_REGISTRY
        finally:
            bridge_module.GLOBAL_BRIDGE = prev_global


class TestSampleHotSwapAndStateSync:
    """Hot-swapping samples preserves rig hardware state and syncs Epi/Transmitted/Condenser."""

    def test_hot_swap_preserves_hardware_state_and_handles_mono_rgb_switch(self):
        events: list[str] = []

        sim_a = create_bacteria(n_cells=20, seed=7)
        sim_a.world_pixel_size_um = 1.0
        sim_a.on_mount = lambda r: events.append(f"mount_a:{r.name}")
        sim_a.on_unmount = lambda r: events.append(f"unmount_a:{r.name}")

        sim_b = create_blood_smear(seed=9)
        sim_b.world_pixel_size_um = 0.5
        sim_b.on_mount = lambda r: events.append(f"mount_b:{r.name}")
        sim_b.on_unmount = lambda r: events.append(f"unmount_b:{r.name}")

        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            # Mount mono sample A
            core = rig.mount(sim_a, realtime=False)
            assert rig.sample is sim_a
            assert sim_a._rig_bridge is rig.bridge
            assert core.getPixelSizeUm() == pytest.approx(1.0)  # 10x

            # Move hardware on rig while sample A is mounted
            core.setXYPosition(22.0, -18.0)
            core.setPosition(2.5)
            core.setStateLabel("Objective", "40x")
            assert core.getPixelSizeUm() == pytest.approx(0.25)  # 1.0 / 4

            # Snap Brightfield and GFP on sample A
            bf_a = rig.snap_channel("Brightfield")
            gfp_a = rig.snap_channel("GFP")
            assert bf_a.shape == (512, 512)
            assert gfp_a.shape == (512, 512)
            assert float(np.median(gfp_a)) < float(np.median(bf_a))

            # Switch condenser to Phase and adjust DIC angle before swapping
            core.setConfig("Channel", "Phase")
            core.setProperty("Condenser", "DICAngle", 90.0)
            core.setProperty("TransmittedLED", "Power", 80.0)

            # Hot-swap to RGB sample B without reloading devices
            rig.mount(sim_b, realtime=False)
            assert rig.sample is sim_b
            assert sim_a._rig_bridge is None
            assert sim_b._rig_bridge is rig.bridge

            # Hardware state persisted across sample swap and synced onto sim_b!
            assert core.getXYPosition() == pytest.approx((22.0, -18.0))
            assert core.getPosition() == pytest.approx(2.5)
            assert sim_b.focal_plane == pytest.approx(2.5)
            expected_offset = np.array([
                sim_b.width / 2.0 + 22.0 - SimulationBridge._BASE_HALF,
                sim_b.height / 2.0 - 18.0 - SimulationBridge._BASE_HALF,
            ])
            np.testing.assert_allclose(sim_b.camera_offset, expected_offset)
            assert sim_b.state_devices["Objective"]["label"] == "40x"
            assert sim_b.state_devices["Condenser"]["label"] == "Phase"
            assert sim_b.state_devices["Condenser"]["dic_angle"] == pytest.approx(90.0)
            assert sim_b.state_devices["TransmittedLED"]["label"] == "WHITE"
            assert sim_b.state_devices["TransmittedLED"]["power"] == pytest.approx(80.0)
            assert sim_b.state_devices["EpiLED"]["label"] == "Off"
            assert sim_b.state_devices["EpiLED"]["wavelength_nm"] == 0

            # Dynamic pixel size updated for sim_b (0.5 / 4 at 40x)
            # The smear shows 180 world px at 40x, not 128 as most samples do
            assert core.getPixelSizeUm() == pytest.approx(0.5 * 180 / 512)

            # RGB frame snaps cleanly on the same Camera device
            rgb_b = rig.snap_channel("Brightfield")
            assert rgb_b.ndim == 3 and rgb_b.shape == (512, 512, 3)

            # Unmount returns sim_b, resets sample to None, and empty snap works
            detached = rig.unmount()
            assert detached is sim_b
            assert rig.sample is None
            assert sim_b._rig_bridge is None

            empty_after = rig.snap_channel("Brightfield")
            assert empty_after.shape == (512, 512)

        assert events == [
            "mount_a:inverted_widefield",
            "unmount_a:inverted_widefield",
            "mount_b:inverted_widefield",
            "unmount_b:inverted_widefield",
        ]

    def test_epi_transmitted_condenser_state_sync_across_channels(self):
        sim = create_bacteria(n_cells=10, seed=42)
        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            rig.mount(sim, realtime=False)

            # DIC channel
            rig.core.setConfig("Channel", "DIC")
            assert sim.state_devices["TransmittedLED"]["label"] == "WHITE"
            assert sim.state_devices["EpiLED"]["label"] == "Off"
            assert sim.state_devices["EpiLED"]["wavelength_nm"] == 0
            assert sim.state_devices["Condenser"]["label"] == "DIC"
            assert sim.state_devices["Filter Wheel"]["label"] == "Open"
            assert sim.state_devices["LED"]["label"] == "WHITE"

            # Cy5 channel
            rig.core.setConfig("Channel", "Cy5")
            assert sim.state_devices["TransmittedLED"]["label"] == "Off"
            assert sim.state_devices["EpiLED"]["label"] == "RED"
            assert sim.state_devices["EpiLED"]["wavelength_nm"] == 635
            assert sim.state_devices["Filter Wheel"]["label"] == "miRFP670(642/670)"
            assert sim.state_devices["LED"]["label"] == "RED"

            # DAPI channel
            rig.core.setConfig("Channel", "DAPI")
            assert sim.state_devices["EpiLED"]["label"] == "UV"
            assert sim.state_devices["EpiLED"]["wavelength_nm"] == 385
            assert sim.state_devices["Filter Wheel"]["label"] == "SCFP2(434/474)"
            assert sim.state_devices["LED"]["label"] == "UV"
