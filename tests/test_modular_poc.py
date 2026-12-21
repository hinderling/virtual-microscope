"""End-to-end integration tests for the modular MicroscopeRig PoC:
- Unified TransmittedOpticsEngine (BF, TIE defocus, Phase, DIC, Darkfield)
- FPbase SpectralTransferEngine / SpectralChannelMixer (exact match, bleed-through, dark sCMOS floor)
- Hot-swapping 3 diverse PoC samples (celegans, fucci, optogenetic) + standalone voronoi
- Mounting the same optogenetic sample across 3 distinct hardware rigs (DMD, widefield, BF-only)
"""

from __future__ import annotations

import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest

import virtual_microscope as vm
from virtual_microscope import (
    MicroscopeRig,
    OpticalPathField,
    SampleFluorophore,
    SpectralChannelMixer,
    SpectralTransferEngine,
    TransmittedOpticsEngine,
    list_rig_presets,
)
from virtual_microscope.backends.celegans import create_sim as create_celegans
from virtual_microscope.backends.fucci import create_sim as create_fucci
from virtual_microscope.backends.optogenetic import create_sim as create_optogenetic
from virtual_microscope.sims.voronoi.voronoi import VoronoiSim


def test_top_level_modular_exports():
    """All modular rig, transmitted optics, and spectral symbols are exported at package root."""
    for name in (
        "MicroscopeRig",
        "list_rig_presets",
        "OpticalPathField",
        "TransmittedOpticsEngine",
        "SampleFluorophore",
        "SpectralTransferEngine",
        "SpectralChannelMixer",
    ):
        assert hasattr(vm, name), f"Missing top-level export: {name}"
        assert name in dir(vm)
    assert set(list_rig_presets()) >= {
        "inverted_brightfield",
        "inverted_widefield",
        "inverted_widefield_dmd",
    }


def _make_celegans_centered():
    sim = create_celegans(world_size=2048, seed=42)
    sim.auto_step = False
    for _ in range(4):
        sim.step(0.25)
    cx, cy = sim.get_body_center()
    return sim, (cx - sim.width / 2.0, cy - sim.height / 2.0)


def _make_fucci():
    sim = create_fucci(n_cells=50, seed=42)
    # Deliberately test auto-enable on rig.mount()!
    return sim


def _make_optogenetic():
    sim = create_optogenetic(n_cells=28, world_size=600, base_radius=20.0, seed=7)
    for _ in range(3):
        sim.step(0.01)
    return sim


class TestUnifiedTransmittedModalitiesAndHotSwap:
    """All 3 PoC samples hot-swapped on one inverted_widefield rig across all 4 transmitted modes."""

    def test_hot_swap_all_three_poc_samples_and_four_transmitted_modalities(self):
        ce_sim, (ce_dx, ce_dy) = _make_celegans_centered()
        fu_sim = _make_fucci()
        op_sim = _make_optogenetic()

        samples = [
            ("celegans", ce_sim, (ce_dx, ce_dy)),
            ("fucci", fu_sim, (0.0, 0.0)),
            ("optogenetic", op_sim, (0.0, 0.0)),
        ]

        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            for name, sim, (sx, sy) in samples:
                core = rig.mount(sim, realtime=False)
                core.setXYPosition(sx, sy)
                core.setStateLabel("Objective", "10x")
                core.setPosition(0.0)

                # Snap all 4 transmitted condenser modalities via standard Micro-Manager Channel configs
                frames = {}
                for ch in ("Brightfield", "Phase", "DIC", "Darkfield"):
                    core.setConfig("Channel", ch)
                    core.setExposure(50.0)
                    core.snapImage()
                    img = core.getImage()
                    assert img.shape == (512, 512), f"{name}/{ch} wrong shape"
                    assert img.dtype == np.uint8, f"{name}/{ch} wrong dtype"
                    frames[ch] = img

                # 1. All 4 modalities are genuinely distinct images
                for a, b in (
                    ("Brightfield", "Phase"),
                    ("Brightfield", "DIC"),
                    ("Brightfield", "Darkfield"),
                    ("Phase", "DIC"),
                    ("Phase", "Darkfield"),
                    ("DIC", "Darkfield"),
                ):
                    mad = float(np.mean(np.abs(frames[a].astype(np.float32) - frames[b].astype(np.float32))))
                    assert mad > 5.0, f"{name}: {a} vs {b} too similar (MAD={mad:.2f})"

                # 2. Physical background hierarchy: BF brighter than Phase/DIC; Darkfield has dark background
                assert float(np.median(frames["Brightfield"])) > float(np.median(frames["Phase"]))
                assert float(np.median(frames["Darkfield"])) < float(np.median(frames["DIC"])) - 35.0
                # Darkfield still has bright diffracted specimen edges
                assert float(np.percentile(frames["Darkfield"], 99.5)) > 80.0

                # 3. DIC Wollaston shear angle rotates directional relief
                core.setConfig("Channel", "DIC")
                core.setProperty("Condenser", "DICAngle", 45.0)
                core.snapImage()
                dic_45 = core.getImage()
                core.setProperty("Condenser", "DICAngle", 225.0)
                core.snapImage()
                dic_225 = core.getImage()
                core.setProperty("Condenser", "DICAngle", 45.0)
                assert float(np.mean(np.abs(dic_45.astype(np.float32) - dic_225.astype(np.float32)))) > 2.5

                # 4. Brightfield TIE defocus flips Becke fringe polarity between z = +4 and z = -4
                core.setConfig("Channel", "Brightfield")
                core.setPosition(0.0)
                core.snapImage()
                bf_0 = core.getImage().astype(np.float32)
                core.setPosition(4.0)
                core.snapImage()
                bf_pos = core.getImage().astype(np.float32)
                core.setPosition(-4.0)
                core.snapImage()
                bf_neg = core.getImage().astype(np.float32)
                core.setPosition(0.0)

                d_pos = bf_pos - bf_0
                d_neg = bf_neg - bf_0
                # Isolate specimen Becke fringes well above live sCMOS noise (~3.5 ADU)
                mask = np.abs(bf_pos - bf_neg) > 16.0
                assert int(mask.sum()) > 100, f"{name}: TIE defocus should create visible Becke fringes"
                corr = float(np.corrcoef(d_pos[mask], d_neg[mask])[0, 1])
                assert corr < -0.5, f"{name}: expected negative TIE polarity corr, got {corr:.3f}"

                # 5. All lights OFF -> dark sCMOS noise floor (NOT brightfield!)
                core.setStateLabel("TransmittedLED", "Off")
                core.setStateLabel("EpiLED", "Off")
                core.snapImage()
                dark_off = core.getImage()
                assert float(dark_off.mean()) < 12.0, f"{name}: lights-off mean too high ({dark_off.mean():.2f})"
                assert float(dark_off.std()) > 0.5, f"{name}: lights-off missing sCMOS noise"


class TestFPbaseSpectralFluorescenceMatching:
    """FPbase spectral matching, bleed-through ordering, and unmatched dark frames."""

    def test_fucci_all_seven_epi_channels_on_inverted_widefield(self):
        fu_sim = _make_fucci()

        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            core = rig.mount(fu_sim, realtime=False)
            # on_mount() must have auto-enabled FUCCI reporters and declared all 4 fluorophores
            assert getattr(fu_sim, "_fucci_enabled", False) is True
            fluors = fu_sim.get_sample_fluorophores()
            assert {f.fluorophore for f in fluors} == {"mCherry", "mVenus", "miRFP670", "SCFP2"}

            # Ensure cells in G1, S/G2, and M exist for strong deterministic signal
            for i in range(0, min(15, fu_sim.n_cells)):
                fu_sim._fucci_phase[i] = 0  # G1 -> mCherry-Cdt1
                fu_sim._fucci_timer[i] = 15.0
            for i in range(15, min(30, fu_sim.n_cells)):
                fu_sim._fucci_phase[i] = 2  # G2 -> mVenus-Geminin
                fu_sim._fucci_timer[i] = 5.0
            fu_sim._apply_fucci_intensities()
            fu_sim._invalidate_fucci_cache()

            epi_imgs = {}
            for ch in ("DAPI", "GFP", "mVenus", "TRITC", "mScarlet3", "mCherry", "Cy5"):
                core.setConfig("Channel", ch)
                core.setExposure(50.0)
                core.snapImage()
                img = core.getImage()
                assert img.shape == (512, 512)
                assert img.dtype == np.uint8
                epi_imgs[ch] = img

            # 1. DAPI (UV/SCFP2) excites only the sparse SYTOX-Blue apoptotic nuclei
            #    over dark sCMOS background (NEVER brightfield!)
            dapi = epi_imgs["DAPI"]
            assert float(np.median(dapi)) < 12.0, f"DAPI background should be dark sCMOS, got median={np.median(dapi):.2f}"
            assert float(dapi.std()) > 0.5, "DAPI frame must have sCMOS read noise / signal"
            assert float(dapi.max()) > 50.0, f"DAPI/UV should excite SYTOX-Blue apoptotic nuclei, got max={dapi.max()}"

            # 2. mVenus (CYAN/mVenus) is much brighter than GFP (BLUE/TagGFP2 bleed-through)
            p99_mvenus = float(np.percentile(epi_imgs["mVenus"], 99.5))
            p99_gfp = float(np.percentile(epi_imgs["GFP"], 99.5))
            assert p99_mvenus > p99_gfp * 1.8, (
                f"Expected mVenus ({p99_mvenus:.1f}) >> GFP bleed-through ({p99_gfp:.1f})"
            )
            assert p99_gfp > 20.0, "GFP channel should exhibit authentic partial mVenus bleed-through"

            # 3. Red series ordering: mCherry > mScarlet3 > TRITC
            p99_mch = float(np.percentile(epi_imgs["mCherry"], 99.5))
            p99_msc = float(np.percentile(epi_imgs["mScarlet3"], 99.5))
            p99_tri = float(np.percentile(epi_imgs["TRITC"], 99.5))
            assert p99_mch > p99_msc > p99_tri, (
                f"Expected mCherry ({p99_mch:.1f}) > mScarlet3 ({p99_msc:.1f}) > TRITC ({p99_tri:.1f})"
            )

            # 4. Cy5 cleanly captures constitutive H2B-miRFP670 chromatin
            cy5 = epi_imgs["Cy5"]
            assert float(np.percentile(cy5, 99.5)) > 120.0
            assert float(np.median(cy5)) < 25.0

            # 5. Same-timestamp spectral caching hit cleanly across sibling channels
            mixer = fu_sim._get_spectral_mixer()
            assert mixer.cache_hits >= 2

    def test_celegans_spectral_matching_and_unmatched_dapi(self):
        ce_sim, (ce_dx, ce_dy) = _make_celegans_centered()

        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            core = rig.mount(ce_sim, realtime=False)
            core.setXYPosition(ce_dx, ce_dy)

            dapi = rig.snap_channel("DAPI", exposure=50.0)
            gfp = rig.snap_channel("GFP", exposure=50.0)
            mch = rig.snap_channel("mCherry", exposure=50.0)
            cy5 = rig.snap_channel("Cy5", exposure=50.0)

            assert float(dapi.mean()) < 12.0
            assert float(dapi.std()) > 0.5
            assert float(dapi.max()) < 35.0
            assert float(cy5.max()) < 45.0

            assert float(gfp.max()) > 100.0
            assert float(mch.max()) > 100.0
            assert float(np.median(gfp)) < 20.0
            assert float(np.median(mch)) < 20.0

    def test_standalone_voronoi_on_rig(self):
        sim = VoronoiSim(width=512, height=512, n_cells=40, seed=11, internal_scale=2)
        with MicroscopeRig.from_preset("inverted_widefield") as rig:
            rig.mount(sim, realtime=False)
            bf = rig.snap_channel("Brightfield")
            dic = rig.snap_channel("DIC")
            dapi = rig.snap_channel("DAPI")
            msc = rig.snap_channel("mScarlet3")
            cy5 = rig.snap_channel("Cy5")

            assert float(np.mean(np.abs(bf.astype(np.float32) - dic.astype(np.float32)))) > 8.0
            assert float(dapi.max()) > 80.0
            assert float(msc.max()) > 80.0
            assert float(cy5.mean()) < 12.0
            assert float(cy5.max()) < 35.0


class TestOptogeneticAcrossThreeRigs:
    """Mounting the exact same optogenetic sample across DMD, widefield, and brightfield-only rigs."""

    def test_optogenetic_on_dmd_vs_widefield_vs_brightfield_rigs(self):
        sim = _make_optogenetic()

        # 1. inverted_widefield_dmd: SLM present and drives optogenetic protrusions
        with MicroscopeRig.from_preset("inverted_widefield_dmd") as rig_dmd:
            assert rig_dmd.capabilities.has_slm is True
            core = rig_dmd.mount(sim, realtime=False)

            r_before = sim.radii.copy()
            # Illuminate entire viewport with SLM pattern to guarantee hitting cells
            mask = np.full((512, 512), 255, dtype=np.uint8)
            core.setSLMImage("SLM", mask)
            core.displaySLMImage("SLM")
            stim_img = rig_dmd.snap_channel("CyanStim", exposure=50.0)
            assert stim_img.shape == (512, 512)
            for _ in range(8):
                sim.step(0.01)
                sim.apply_optogenetic_stimulator(mask)
            r_after = sim.radii.copy()
            assert not np.allclose(r_before, r_after), "SLM stimulation must modify optogenetic cell protrusions"
            rig_dmd.unmount()

        # 2. inverted_widefield: SLM absent, all 4 transmitted modes + DAPI/mScarlet3 work seamlessly
        with MicroscopeRig.from_preset("inverted_widefield") as rig_wf:
            assert rig_wf.capabilities.has_slm is False
            rig_wf.mount(sim, realtime=False)

            for ch in ("Brightfield", "Phase", "DIC", "Darkfield"):
                img = rig_wf.snap_channel(ch, exposure=50.0)
                assert img.shape == (512, 512) and img.dtype == np.uint8

            dapi = rig_wf.snap_channel("DAPI", exposure=50.0)
            actin = rig_wf.snap_channel("mScarlet3", exposure=50.0)
            cy5 = rig_wf.snap_channel("Cy5", exposure=50.0)
            assert float(dapi.max()) > 90.0
            assert float(actin.max()) > 90.0
            assert float(cy5.mean()) < 12.0 and float(cy5.max()) < 35.0
            rig_wf.unmount()

        # 3. inverted_brightfield: Brightfield & Phase work cleanly; no epi / no SLM
        with MicroscopeRig.from_preset("inverted_brightfield") as rig_bf:
            assert rig_bf.capabilities.has_slm is False
            assert rig_bf.capabilities.has_epi is False
            rig_bf.mount(sim, realtime=False)

            bf = rig_bf.snap_channel("Brightfield", exposure=50.0)
            ph = rig_bf.snap_channel("Phase", exposure=50.0)
            assert bf.shape == (512, 512) and ph.shape == (512, 512)
            assert float(np.median(bf)) > float(np.median(ph))
            with pytest.raises(ValueError, match="not defined on rig"):
                rig_bf.snap_channel("DAPI")
