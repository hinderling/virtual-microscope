"""plate_reader backend for virtual-microscope."""

BACKEND_INFO = {
    "description": (
        "Simulates a microplate reader with a camera. Two channels give one absorbance or "
        "fluorescence value per well; the photo channel shows the 96-well plate itself while the "
        "assay runs: reagent is dispensed column by column, colour streaks through the wells and "
        "develops to the endpoint. Channels vary by assay preset (viability, ELISA, Bradford, etc.)."
    ),
    "channels": ["primary", "reference", "photo"],
    "continuous": True,
    "extra_devices": ["Channel", "Assay"],
    "specimen": "96-well microplate (absorbance / fluorescence)",
    "modality": "Plate reader heatmap + plate photography",
    "instrument_class": "plate_reader",
    "experiment_guide": (
        "Choose an assay preset (viability, ELISA, Bradford, kinase, luminescence). It sets the "
        "wavelengths, the dyes and the dose-response curves. Watch the photo channel: the assay "
        "runs by itself and is finished after about 45 s. Then:\n"
        "  - take a reading (primary minus reference) and fit IC50 and Z' from the 8x12 image;\n"
        "  - find the 96 wells in the photo, measure their colour and compare it with the reading;\n"
        "  - take readings while the colour develops and see when the curve is good enough;\n"
        "  - look for outliers: the photo shows why a well is off (missed by the pipette, too "
        "little volume, lint and bubbles)."
    ),
    "device_effects": {
        "Assay": (
            "Run: normal speed; Fast-forward: 8 times faster; Restart: play the assay again from "
            "the first drop; Endpoint: skip to the finished plate"
        ),
    },
    "key_parameters": {
        "assay_type": (
            "Assay preset: 'viability', 'elisa', 'bradford', 'kinase', 'fluorescence' "
            "(CellTiter-Glo luminescence) (default 'viability')"
        ),
        "kinetic": (
            "True: the assay develops after opening (default in setup_plate_reader); False: the "
            "plate is finished and readings are the endpoint (default in create_sim)"
        ),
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


def setup_plate_reader(assay_type="viability", seed=42, experiment: dict = None, kinetic=True):
    """Programmatic setup — .cfg is single source of truth for devices/channels.

    Channel configs are added dynamically after loading the .cfg because
    the available wavelengths depend on the assay preset. Pass an
    ``experiment`` dict to override the default 2-compound layout.

    The assay starts when the simulator opens and reaches its endpoint after about 45 s.
    ``kinetic=False`` opens the finished plate instead (readings are the endpoint at once).
    """
    from pathlib import Path
    from virtual_microscope._init_standard import load_cfg
    from virtual_microscope.backends.plate_reader.sim import ASSAY_PRESETS

    sim = create_sim(assay_type=assay_type, seed=seed, experiment=experiment, kinetic=kinetic)
    core = load_cfg(sim, Path(__file__).parent / "plate_reader.cfg")

    # Replace default primary/reference channel configs with assay-specific wavelengths
    preset = ASSAY_PRESETS.get(assay_type, ASSAY_PRESETS["viability"])
    wl_pri = preset["wavelength_primary"]
    wl_ref = preset.get("wavelength_reference")

    if "Channel" in core.getAvailableConfigGroups():
        core.deleteConfigGroup("Channel")
    core.defineConfigGroup("Channel")
    pri_label = f"{wl_pri}nm" if wl_pri else "luminescence"
    # Channel.Label only accepts {"primary", "reference", "photo"}; use those as
    # the device-level state and the wavelength string as the preset *name*.
    core.defineConfig("Channel", pri_label, "Channel", "Label", "primary")
    if wl_ref:
        ref_label = f"{wl_ref}nm-ref"
        core.defineConfig("Channel", ref_label, "Channel", "Label", "reference")
    core.defineConfig("Channel", "photo", "Channel", "Label", "photo")
    core.setChannelGroup("Channel")
    core.setConfig("Channel", pri_label)

    return core, sim
