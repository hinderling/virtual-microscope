"""Showcase images for the fish (FISH probes) backend."""

from __future__ import annotations

import numpy as np
from virtual_microscope._showcase_utils import (
    apply_color, composite_max, snap_channel, CYAN, ORANGE,
)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 visually compelling 512x512 RGB images of the fish backend.

    Shows actual FISH probes (mode 3) instead of generic nucleus/membrane.
    1. DAPI nuclei (cyan)
    2. FISH probes (orange dots inside nuclei)
    3. Composite DAPI + FISH showing copy number variation
    4. Different gene config (higher amplification)
    """
    from virtual_microscope.backends.fish import (
        create_sim, _cluster_amplified_spots, _make_realistic_fish_renderer,
    )

    def _build(n_cells, sim_seed, locus_copies, amp_frac, del_frac, amp_range=(3, 6)):
        s = create_sim(n_cells=n_cells, seed=sim_seed)
        s.enable_fish_probes(
            locus_copies=locus_copies,
            amplified_fraction=amp_frac,
            deleted_fraction=del_frac,
            amplified_copies_range=amp_range,
            probe_intensity=235.0,
            probe_intensity_std=14.0,
            fwhm_world_px=1.6,
        )
        # Realism v2: cluster amplified copies + add Cy3 background haze + nuc rim
        _cluster_amplified_spots(s, locus_copies=locus_copies)
        original = s._render_fish_full
        s._render_hooks[s._fish_mode_id] = _make_realistic_fish_renderer(s, original)
        s._extra_channels[s._fish_mode_id]["image"] = s._render_hooks[s._fish_mode_id]()
        return s

    sim = _build(40, seed, locus_copies=2, amp_frac=0.15, del_frac=0.10)

    # 1 — DAPI nuclei (cyan)
    nuc = snap_channel(sim, mode=1, exposure=60.0)
    img1 = apply_color(nuc, CYAN)

    # 2 — FISH probes (orange) — mode 3 is the registered FISH channel
    fish_ch = snap_channel(sim, mode=3, exposure=60.0)
    img2 = apply_color(fish_ch, ORANGE)

    # 3 — Composite DAPI + FISH
    img3 = composite_max(img1, img2)

    # 4 — Different gene config: more amplification, more copies (clustered)
    sim2 = _build(40, seed + 5, locus_copies=3, amp_frac=0.25, del_frac=0.05,
                  amp_range=(4, 8))
    nuc2 = snap_channel(sim2, mode=1, exposure=60.0)
    fish2 = snap_channel(sim2, mode=3, exposure=60.0)
    img4 = composite_max(apply_color(nuc2, CYAN), apply_color(fish2, ORANGE))

    del sim2
    return [img1, img2, img3, img4]
