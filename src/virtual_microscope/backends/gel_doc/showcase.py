"""Showcase images for the gel_doc backend."""

from __future__ import annotations

import numpy as np

from virtual_microscope._showcase_utils import gray_to_rgb, snap_channel


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Four raw camera frames (512x512 RGB):

    1. DNA digests and PCR products beside a 1 kb Plus ladder, end of the run
    2. Colony PCR, still running
    3. Chemiluminescent Western blot (apoptosis cleavage panel)
    4. Coomassie SDS-PAGE of an IPTG induction, destaining
    """
    from virtual_microscope.backends.gel_doc import create_sim

    samples = [
        dict(n_lanes=10, experiment="dna_default", seed=seed + 1, migration_progress=1.0),
        dict(n_lanes=8, experiment="cloning", seed=seed + 3, migration_progress=0.7),
        dict(n_lanes=8, gel_type="western", experiment="apoptosis", seed=seed),
        dict(n_lanes=8, gel_type="coomassie", experiment="expression", seed=seed + 2),
    ]
    return [
        gray_to_rgb(snap_channel(create_sim(**kw), mode=0, exposure=52.0, intensity=1.0), stretch=False)
        for kw in samples
    ]
