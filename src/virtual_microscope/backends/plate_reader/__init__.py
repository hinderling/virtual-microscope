"""plate_reader backend for virtual-microscope."""

BACKEND_INFO = {
    "description": "Simulates a microplate reader producing well-based absorbance or fluorescence heatmaps. Channels vary by assay preset (viability, ELISA, Bradford, etc.).",
    "channels": ["primary", "reference"],
    "continuous": False,
    "extra_devices": ["Channel"],
    "specimen": "96-well microplate (absorbance / fluorescence)",
    "modality": "Plate reader heatmap",
    "instrument_class": "plate_reader",
    "experiment_guide": (
        "Simulates a microplate reader producing well-based absorbance or "
        "fluorescence readings displayed as a heatmap. Choose from assay presets "
        "(viability, ELISA, Bradford, kinase, etc.) that set appropriate "
        "wavelengths and dose–response curves. Useful for training plate-layout "
        "analysis and hit-calling pipelines."
    ),
    "device_effects": {},
    "key_parameters": {
        "assay_type": "Assay preset: 'viability', 'elisa', 'bradford', etc. (default 'viability')",
    },
}

from virtual_microscope.backends.plate_reader.sim import PlateReaderSim


def create_sim(assay_type="viability", seed=42, experiment: dict = None, **kwargs) -> PlateReaderSim:
    """Create a plate reader simulation.

    Optional ``experiment`` dict overrides the default Staurosporine +
    Doxorubicin layout — see ``DEFAULT_EXPERIMENT`` in sim.py for the
    schema (compounds list with rows/ic50/hill/max_effect, plus
    concentrations / pos_ctrl_cols / neg_ctrl_cols / drug_cols).
    """
    return PlateReaderSim(assay_type=assay_type, seed=seed, experiment=experiment, **kwargs)


def setup_plate_reader(assay_type="viability", seed=42, experiment: dict = None):
    """Programmatic setup — .cfg is single source of truth for devices/channels.

    Channel configs are added dynamically after loading the .cfg because
    the available wavelengths depend on the assay preset. Pass an
    ``experiment`` dict to override the default 2-compound layout.
    """
    from pathlib import Path
    from virtual_microscope._init_standard import load_cfg
    from virtual_microscope.backends.plate_reader.sim import ASSAY_PRESETS

    sim = create_sim(assay_type=assay_type, seed=seed, experiment=experiment)
    core = load_cfg(sim, Path(__file__).parent / "plate_reader.cfg")

    # Replace default primary/reference channel configs with assay-specific wavelengths
    preset = ASSAY_PRESETS.get(assay_type, ASSAY_PRESETS["viability"])
    wl_pri = preset["wavelength_primary"]
    wl_ref = preset.get("wavelength_reference")

    if "Channel" in core.getAvailableConfigGroups():
        core.deleteConfigGroup("Channel")
    core.defineConfigGroup("Channel")
    pri_label = f"{wl_pri}nm" if wl_pri else "luminescence"
    # Channel.Label only accepts {"primary", "reference"}; use those as the
    # device-level state and the wavelength string as the preset *name*.
    core.defineConfig("Channel", pri_label, "Channel", "Label", "primary")
    if wl_ref:
        ref_label = f"{wl_ref}nm-ref"
        core.defineConfig("Channel", ref_label, "Channel", "Label", "reference")
    core.setChannelGroup("Channel")
    core.setConfig("Channel", pri_label)

    return core, sim
