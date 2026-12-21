"""Cross-backend verification of modular MicroscopeRig, unified transmitted optics,
and FPbase spectral fluorescence mixing across all 32 virtual-microscope backends.
"""

from __future__ import annotations

import importlib
import numpy as np
import pytest

from virtual_microscope import MicroscopeRig
from virtual_microscope.backends import list_backends
from virtual_microscope.pipeline.spectral import get_fluorophore_spectrum


MACRO_BACKENDS = {
    "plate_reader": "plate_reader",
    "gel_doc": "gel_doc",
    "colony_counter": "colony_counter",
}

FLUORESCENCE_ONLY_BACKENDS = {"spt", "reaction_diffusion"}

COMPOUND_BACKENDS = sorted(b for b in list_backends() if b not in MACRO_BACKENDS)


def _create_backend_sim(name: str):
    mod = importlib.import_module(f"virtual_microscope.backends.{name}")
    return mod.create_sim(seed=0)


@pytest.mark.parametrize("backend_name,expected_cls", sorted(MACRO_BACKENDS.items()))
def test_macro_backends_declare_instrument_class(backend_name: str, expected_cls: str):
    mod = importlib.import_module(f"virtual_microscope.backends.{backend_name}")
    sim = mod.create_sim(seed=0)
    assert getattr(sim, "instrument_class", None) == expected_cls
    assert getattr(sim, "supports_transmitted", True) is False
    assert mod.BACKEND_INFO.get("instrument_class") == expected_cls


def test_all_29_compound_backends_modular_optics_and_spectral_mixing():
    """Mount every compound-microscope backend onto ONE reusable inverted_widefield rig.

    Verifies:
    - Clean hot-swap mounting across all 29 compound backends without reloading hardware.
    - All declared SampleFluorophore names exist in FPbase FLUOROPHORE_SPECTRA.
    - Transmitted-capable backends render distinct, finite Brightfield/Phase/DIC/Darkfield.
    - Matched epi channels produce bright fluorescence above the sCMOS noise floor.
    - Turning both EpiLED and TransmittedLED off yields realistic dark sCMOS read noise.
    """
    assert len(COMPOUND_BACKENDS) == 29
    rig = MicroscopeRig.from_preset("inverted_widefield")
    core = rig.core

    try:
        for name in COMPOUND_BACKENDS:
            sim = _create_backend_sim(name)
            rig.mount(sim, realtime=False)

            # 1. Valid FPbase fluorophore declarations
            fluorophores = sim.get_sample_fluorophores()
            assert len(fluorophores) >= 1, f"{name}: declared no SampleFluorophore entries"
            for sf in fluorophores:
                spec = get_fluorophore_spectrum(sf.fluorophore)
                assert spec is not None, f"{name}: unknown fluorophore {sf.fluorophore!r}"

            # 2. Transmitted modalities
            if name not in FLUORESCENCE_ONLY_BACKENDS:
                core.setPosition("ZStage", 0.0)
                bf = rig.snap_channel("Brightfield", exposure=50.0)
                ph = rig.snap_channel("Phase", exposure=50.0)
                dic = rig.snap_channel("DIC", exposure=50.0)
                df = rig.snap_channel("Darkfield", exposure=50.0)

                for label, img in [("BF", bf), ("Phase", ph), ("DIC", dic), ("DF", df)]:
                    assert img.shape[:2] == (512, 512), f"{name} {label} bad shape {img.shape}"
                    assert img.dtype == np.uint8, f"{name} {label} bad dtype {img.dtype}"
                    assert np.isfinite(img).all(), f"{name} {label} has non-finite values"

                # Modalities should be genuinely distinct (compare grayscale luminance)
                def _luma(a: np.ndarray) -> np.ndarray:
                    return a.mean(axis=-1).astype(np.float32) if a.ndim == 3 else a.astype(np.float32)

                bf_l, ph_l, dic_l, df_l = _luma(bf), _luma(ph), _luma(dic), _luma(df)
                assert float(np.mean(np.abs(bf_l - ph_l))) > 4.0, f"{name}: BF == Phase"
                assert float(np.mean(np.abs(ph_l - dic_l))) > 3.0, f"{name}: Phase == DIC"
                assert float(np.mean(np.abs(dic_l - df_l))) > 15.0, f"{name}: DIC == Darkfield"
                assert float(df_l.mean()) < float(bf_l.mean()) - 15.0, (
                    f"{name}: Darkfield mean ({df_l.mean():.1f}) not darker than BF ({bf_l.mean():.1f})"
                )

            # 3. Matched epi fluorescence via FPbase transfer weights
            epi_channels = ["Calcofluor", "DAPI", "GFP", "mVenus", "TRITC", "mScarlet3", "mCherry", "Cy5"]
            max_matched = 0.0
            for ch in epi_channels:
                img = rig.snap_channel(ch, exposure=60.0)
                assert img.shape[:2] == (512, 512)
                assert img.dtype == np.uint8
                mx = float(img.max())
                if mx > max_matched:
                    max_matched = mx
            assert max_matched >= 30.0, (
                f"{name}: expected bright signal (>=30) on at least one matched epi channel, got {max_matched}"
            )

            # 4. Both illuminators off -> dark sCMOS read-noise floor
            core.setProperty("TransmittedLED", "Label", "Off")
            core.setProperty("EpiLED", "Label", "Off")
            core.snapImage()
            dark = core.getImage()
            assert float(dark.mean()) < 14.0, (
                f"{name}: lights-off frame too bright (mean={dark.mean():.2f})"
            )
            assert float(dark.std()) > 0.3, (
                f"{name}: lights-off frame missing sCMOS read noise (std={dark.std():.3f})"
            )

            rig.unmount()
    finally:
        rig.close()
