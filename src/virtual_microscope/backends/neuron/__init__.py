"""neuron backend for virtual-microscope (hippocampal culture, about two weeks in vitro)."""

BACKEND_INFO = {
    "description": (
        "Living hippocampal neurons, about two weeks in vitro, on a carpet of astrocytes. "
        "Dendrites, spines, axons with boutons and growth cones are elastic, moving "
        "structures drawn afresh in every frame. Membrane potential, spikes and calcium are "
        "computed for every neuron, dendrite and spine. Phase contrast (DIC, brightfield and "
        "darkfield on a MicroscopeRig), a MAP2-GFP/GCaMP6f channel and synaptophysin-mScarlet3 "
        "show the same cells. Microglia crawl through the network and clear debris."
    ),
    "channels": ["phase-contrast", "MAP2-GFP", "synaptophysin"],
    "continuous": True,
    "extra_devices": [
        "Temperature",
        "Perfusion",
        "SLM",
        "Modality",
        "DeformableMirror",
        "SIMPattern",
    ],
    "specimen": "Primary hippocampal neurons (DIV 14) on an astrocyte layer",
    "modality": "Phase-contrast / DIC + 2-channel epifluorescence + SLM ChR2 optogenetics",
    "instrument_class": "compound_microscope",
    "experiment_guide": (
        "MAP2-GFP: watch single neurons fire and, every few seconds, the whole network burst "
        "together; the signal rises fast and fades slowly, and runs from the soma into the "
        "dendrites. At 40x and 100x look for spines and for single synapses that light up on "
        "their own. Synaptophysin: boutons sit along axons where they touch dendrites, vesicle "
        "packets travel both ways, pause at boutons and turn round. Phase contrast: find growth "
        "cones with moving filopodia, crawling microglia that push neurites aside, glial "
        "nuclei and mitochondria, debris and gaps in the glial layer; focus through soma, "
        "neurites and glia with the Z stage. Aim the SLM at one soma (core.setSLMImage + "
        "core.displaySLMImage): it fires, and its postsynaptic partners follow some "
        "tenths of a second later. Perfusion 'Drug' (TTX) stops all spikes while single synapses and "
        "transport go on; 'Drug_B' (bicuculline) turns the activity into large synchronous "
        "bursts; 'Wash' restores it. sim.get_label_image('soma' | 'nucleus' | 'neuron') "
        "returns the true segmentation of the present view."
    ),
    "device_effects": {
        "SLM": (
            "ChR2: blue light on a soma depolarises the neuron for as long as it is lit; it "
            "fires, calcium rises within a few tenths of a second and spreads into the "
            "dendrites, and connected neurons follow"
        ),
        "Perfusion": (
            "'Drug' washes in TTX (Na+ channels blocked: no action potentials, miniature "
            "synaptic events and transport continue); 'Drug_B' washes in bicuculline (GABA_A "
            "blocked: large synchronous bursts); 'Wash' or 'Off' removes the drug; 'Fix' stops "
            "everything"
        ),
        "Temperature": "Q10 of about 2.4 for firing, calcium decay, motility and vesicle transport",
        "Modality": "Switches optical PSF and bleaching profile (widefield_scout, confocal, sted_burst)",
        "DeformableMirror": "Adds or corrects wavefront aberrations; boutons and spines are good test objects",
        "SIMPattern": "Structured illumination for super-resolution of spines and boutons",
    },
    "key_parameters": {
        "n_neurons": "Number of neurons in the field (default 8)",
        "world_size": "World size in pixels (default 512; 1 px is about 0.5 um)",
        "seed": "Deterministic random seed (default 42)",
    },
}

from pathlib import Path

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.backends.neuron.sim import NeuronSim


def create_sim(n_neurons=8, world_size=512, seed=42, internal_scale=4) -> NeuronSim:
    """Create a living hippocampal culture."""
    return NeuronSim(
        n_neurons=n_neurons,
        world_size=world_size,
        seed=seed,
        internal_scale=internal_scale,
    )


def setup_neuron(n_neurons=8, world_size=512, seed=42, internal_scale=4):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_neurons=n_neurons,
        world_size=world_size,
        seed=seed,
        internal_scale=internal_scale,
    )
    core = load_cfg(sim, Path(__file__).parent / "neuron.cfg")
    return core, sim
