"""wound_healing backend for virtual-microscope (DynamicVoronoiSim with wound).

v1 realism (2026-04-25):
  - Bright bare-substrate stripe in BF inside the wound zone (Liang 2007
    Nat Protoc; Jonkman 2014 Cell Adh Migr) — real phase-contrast scratches
    show ~+50 grey-level brighter substrate vs cellular zone, not the
    current ~+7 (was effectively invisible at 10x).
  - Macro debris pass at internal scale (visible at 10x) — small dark
    organelle shadows + dim membrane vesicles + occasional bright
    "bubble" refraction artefacts (Becke ring around membrane fragments).
  - Jagged tear band along the wound edges (irregular finger-of-death
    cytoplasm strands trailing into the gap) so the ragged-edge signature
    of a real torn monolayer is visible at 10x without breaking the
    bounded Voronoi tessellation.
"""

BACKEND_INFO = {
    "description": "Simulates a scratch-wound healing assay with migrating epithelial cells. Supports SLM, temperature, perfusion, and electrode for wound closure studies.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Electrode"],
    "specimen": "Epithelial monolayer (scratch-wound assay)",
    "modality": "Phase-contrast + epifluorescence",
    "experiment_guide": (
        "Simulates a classic scratch-wound healing assay. Cells are seeded as a "
        "confluent monolayer, then a vertical scratch wound is created. Track "
        "wound closure over time with phase-contrast time-lapse. Use the "
        "Electrode device to apply an electric field for galvanotaxis. "
        "Temperature and perfusion control cell migration speed."
    ),
    "device_effects": {
        "SLM": "Optogenetic stimulation increases migration speed of illuminated cells",
        "Temperature": "Higher temperature increases migration speed",
        "Perfusion": "Drug mode can inhibit migration",
        "Electrode": "Applies directional electric field for galvanotaxis — cells migrate toward cathode",
    },
    "key_parameters": {
        "n_cells": "Cell count (default 100)",
        "wound_width": "Scratch width in pixels (default 120)",
        "migration_speed": "Base migration speed (default 2.0)",
    },
}

from pathlib import Path

import numpy as np
import cv2

from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope._init_standard import load_cfg


def create_sim(n_cells=100, seed=42, wound_width=120, migration_speed=2.0, width=512, height=512, internal_scale=4) -> DynamicVoronoiSim:
    """Create a DynamicVoronoiSim for wound healing assay."""
    sim = DynamicVoronoiSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.3,
        internal_scale=internal_scale,
    )
    sim.migration_speed = migration_speed
    return sim


def _wound_realism_overlay(sim, base_img, mode):
    """Apply wound-zone realism to a freshly-rendered full-resolution image.

    Operates at internal scale (``sim._iw × sim._ih``) before FOV cropping
    so the overlay survives the down-sample. Channel-specific:

      mode 0 (BF / phase-contrast)
        - Brighten the wound substrate stripe so the bare-glass region
          stands out as a clearly-visible bright band (Liang 2007 Nat
          Protoc Fig 1; Jonkman 2014 Cell Adh Migr Fig 2; CytoSMART
          time-lapse galleries). Pre-fix the wound stripe was +7 grey
          levels above cytoplasm — ~3% dynamic range, invisible. Real
          scratch substrate is ~+50 brighter, 20% range, diagnostic.
        - Add macro debris (large enough to survive at 10x) plus a
          jagged tear band along each wound edge — irregular dark
          strands of stretched cytoplasm trailing into the gap.
        - A wide gradient lightens the wound boundary so cells appear
          to be sitting on a lifted edge of substrate, matching the
          phase-contrast halo around a bare-glass / cell-monolayer
          interface.

      mode 1 (DAPI) — leave the existing dark-stripe rendering intact;
      the substrate is non-fluorescent, so the existing "no nuclei
      inside the wound" already reads correctly.

      mode 2 (membrane) — also no overlay; the alive↔ghost ridge
      brightening already gives a leading-edge band.
    """
    if mode != 0:
        return base_img
    wound_mask = getattr(sim, "_wound_mask", None)
    if wound_mask is None:
        return base_img
    region = getattr(sim, "wound_region", None)
    if region is None:
        return base_img

    s = sim.internal_scale
    h_i, w_i = base_img.shape[:2]

    # ---- 1. Bright substrate stripe inside the wound ----
    # Real scratch wounds: bare glass / PDMS scatters far less light than
    # cells, so the stripe is markedly brighter than the cell-covered
    # zone. We boost pixels inside the wound mask toward 175.
    # Resize the wound mask to internal scale.
    wm_internal = cv2.resize(
        wound_mask.astype(np.uint8), (w_i, h_i),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    if base_img.ndim == 3:
        cur = base_img[:, :, 0].astype(np.int16)
    else:
        cur = base_img.astype(np.int16)
    # Substrate base brightness — bright enough that the stripe is clearly
    # visible against the cytoplasm grey (cell_gray ~100-155, base bg=128)
    # without saturating to pure white. Real bare-substrate phase-contrast
    # is in the 155-175 range with subtle texture from coverslip dust /
    # PDMS roughness.
    target = 158
    boosted = np.where(wm_internal, np.maximum(cur, target), cur)
    # Add subtle textural noise inside the wound (substrate dust /
    # micro-scratches / non-uniform illumination shading) so the stripe
    # is not a flat dead-grey.
    noise_rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 5151)
    sub_noise = noise_rng.normal(0, 6, boosted.shape).astype(np.int16)
    boosted = np.where(wm_internal, boosted + sub_noise, boosted)
    boosted = np.clip(boosted, 0, 255).astype(np.uint8)
    if base_img.ndim == 3:
        out = np.stack([boosted, boosted, boosted], axis=-1)
    else:
        out = boosted

    # ---- 2. Bright Becke-line halo at the wound boundary ----
    # Phase-contrast at any refractive-index discontinuity creates a
    # bright halo. The cell-monolayer edge against bare substrate is a
    # massive RI step → very pronounced halo. Use morphological gradient
    # on the wound mask to extract the boundary, dilate slightly, then
    # brighten.
    wm_u8 = wm_internal.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3 * s, 3 * s))
    eroded = cv2.erode(wm_u8, kernel, iterations=1)
    dilated = cv2.dilate(wm_u8, kernel, iterations=1)
    boundary = (dilated > 0) & (eroded == 0)  # halo band
    out_int = out.astype(np.int16) if out.ndim == 2 else out[:, :, 0].astype(np.int16)
    # Halo brighter than substrate stripe but not pure white — preserves
    # readable contrast with both substrate (158) and saturated camera
    # range so the boundary line stays diagnostic, not blown.
    halo_val = 200
    out_int = np.where(boundary, np.maximum(out_int, halo_val), out_int)
    out_int = np.clip(out_int, 0, 255).astype(np.uint8)
    if out.ndim == 3:
        out = np.stack([out_int, out_int, out_int], axis=-1)
    else:
        out = out_int

    # ---- 3. Jagged tear band — irregular dark strands trailing into wound ----
    # Real torn-monolayer edges are not smooth Voronoi polygons. The
    # bounded tessellation gives us a straight-ish wound edge; we paint
    # short dark strands and finger-projections sticking into the gap
    # along each edge. Seeded RNG keeps the appearance stable across
    # render passes within one sim instance.
    shape, center, size = region
    if shape == "rectangle":
        cx, cy = center
        ww, hh = size
        x_left = (cx - ww / 2) * s
        x_right = (cx + ww / 2) * s
        y_lo = max(0, int((cy - hh / 2) * s))
        y_hi = min(h_i, int((cy + hh / 2) * s))

        tear_rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 8181)
        # Density: ~1 strand per 3-wpx of edge → ~170 strands per 512wpx
        # edge per side. That's the per-side density of "fingers of dead
        # cytoplasm" trailing into the wound that makes a real scratch
        # edge look ragged at 10x. With internal_scale=4 each strand is
        # 4-20 internal-px long, surviving the bilinear down-sample.
        n_strands = int((y_hi - y_lo) / (3 * s))
        for _ in range(n_strands):
            y = tear_rng.integers(y_lo, y_hi)
            for x_anchor, sgn in ((x_left, +1), (x_right, -1)):
                # Finger length: 1-8 world px → 4-32 internal px.
                length = tear_rng.uniform(1.5, 8.0) * s
                # Tilt heavily off horizontal so strands branch into the
                # gap at random angles, not parallel to the edge.
                tilt = tear_rng.normal(0, 0.55)
                dx = sgn * length * np.cos(tilt)
                dy = length * np.sin(tilt)
                x_end = int(x_anchor + dx)
                y_end = int(y + dy)
                # Dark strand — must be dark enough to read against the
                # bright substrate (158). Real torn cytoplasm shows up
                # as ~50-90 grey-level streaks against bright glass.
                gray = int(tear_rng.integers(50, 95))
                thick = max(1, int(s * tear_rng.uniform(0.4, 1.1)))
                cv2.line(out, (int(x_anchor), int(y)), (x_end, y_end),
                         (gray, gray, gray), thick, cv2.LINE_AA)
                # Optional small bulge at the strand tip — torn membrane
                # often retracts into a small bead at the free end.
                if tear_rng.random() < 0.35:
                    cv2.circle(out, (x_end, y_end),
                               max(1, int(s * tear_rng.uniform(0.5, 1.0))),
                               (gray, gray, gray), -1, cv2.LINE_AA)

    # ---- 4. Macro debris — visible at 10x ----
    # The existing _wound_debris fragments are 0.8-2.2 wpx; at 10x that's
    # below the contrast threshold. Add a parallel population at world-
    # scale 2-5 wpx (8-20 internal px) that survives down-sample:
    #   - dim dark organelle shadows (gray 70-100) — most of population
    #   - bright "membrane vesicle" highlights (gray 200-235, with
    #     dark ring) — diagnostic of phase-contrast on lipid debris
    if shape == "rectangle":
        debris_rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 9292)
        # Density: dense enough to read as "wound is full of debris" at
        # 10x but not so dense it occludes the bright substrate stripe.
        # ~1 fragment per 80 wpx² of wound area gives ~80 fragments in a
        # 120×512 wound — visible but not over-stamped.
        wound_area_wpx = ww * hh
        n_macro = int(wound_area_wpx / 80)
        for _ in range(n_macro):
            ox = debris_rng.uniform(cx - ww / 2 + 2, cx + ww / 2 - 2)
            oy = debris_rng.uniform(max(0, cy - hh / 2 + 2),
                                     min(sim.height, cy + hh / 2 - 2))
            ix, iy = int(ox * s), int(oy * s)
            kind = debris_rng.random()
            if kind < 0.85:
                # Dim dark organelle shadow — small, scattered
                r_world = debris_rng.uniform(0.8, 2.5)
                ir = max(2, int(r_world * s))
                gray = int(debris_rng.integers(70, 110))
                cv2.circle(out, (ix, iy), ir, (gray, gray, gray),
                           -1, cv2.LINE_AA)
            else:
                # Membrane vesicle — bright core + dark Becke ring.
                # Keep these small (1.0-2.5 wpx); larger bubbles look
                # like beads-on-paper artefacts at 40x and dominate the
                # frame. Real membrane vesicles in scratch wounds are
                # 1-5µm = 0.5-2.5 wpx at 1µm/wpx.
                r_world = debris_rng.uniform(1.0, 2.5)
                ir = max(2, int(r_world * s))
                bright = int(debris_rng.integers(210, 240))
                ring = int(debris_rng.integers(55, 85))
                cv2.circle(out, (ix, iy), ir + max(1, s // 3),
                           (ring, ring, ring), max(1, s // 3), cv2.LINE_AA)
                cv2.circle(out, (ix, iy), max(1, ir - s // 3),
                           (bright, bright, bright), -1, cv2.LINE_AA)

    return out


def _patch_render_for_wound(sim):
    """Wrap sim._render_for_mode so it post-processes BF inside wound zone."""
    if getattr(sim, "_wound_render_patched", False):
        return
    base_render = sim._render_for_mode

    def patched(mode):
        img = base_render(mode)
        # Cache invalidation: the base path returns the cached _bf_full
        # which has already been overlay-stamped on previous calls. Use a
        # frame-count guard so we only stamp once per (re)render.
        cache_key = (mode, sim.frame_count, id(img))
        if getattr(sim, "_wound_overlay_key", None) == cache_key:
            return img
        if mode == 0:
            new_img = _wound_realism_overlay(sim, img, mode)
            # Replace the cache so subsequent calls see the stamped
            # version (avoids re-stamping & accumulating).
            sim._bf_full = new_img
            sim._wound_overlay_key = (mode, sim.frame_count, id(new_img))
            return new_img
        return img

    sim._render_for_mode = patched
    sim._wound_render_patched = True


def setup_wound_healing(n_cells=100, seed=42, wound_width=120, migration_speed=2.0, **kwargs):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(n_cells=n_cells, seed=seed, wound_width=wound_width, migration_speed=migration_speed)
    core = load_cfg(sim, Path(__file__).parent / "wound_healing.cfg")

    # Capture init params on the sim so reset_sample() can rebuild
    # the same starting state when triggered by the Reset device.
    sim._wound_init_params = {
        "n_cells": n_cells, "seed": seed,
        "wound_width": wound_width, "migration_speed": migration_speed,
    }

    sim.migration_speed = migration_speed
    # Pre-equilibrate tissue (without wound)
    for _ in range(5):
        sim.step(dt=1.0)
    # Snapshot the post-equilibration / pre-wound state so reset_sample
    # can restore it before re-cutting the same wound.
    sim._wound_init_state = {
        "centers": sim.centers.copy(),
        "alive": sim.alive.copy(),
    }
    # Now cut the initial wound
    sim.create_wound(
        shape="rectangle",
        center=(512 // 2, 512 // 2),
        size=(wound_width, 512),
        jagged=0.5,
    )
    sim._bf_full = None
    sim._nuc_full = None
    sim._mem_full = None

    # Bind a reset_sample() bound method so the Reset state device can
    # call sim.reset_sample() to rebuild the scratch from the snapshot —
    # analogous to moving to a new region of the well plate.  We
    # restore the saved (post-equilibration, pre-step) cell positions
    # and revivify every cell, then re-cut the wound.
    def reset_sample(seed_override=None):
        snap = sim._wound_init_state
        sim.centers[:] = snap["centers"]
        sim.alive[:] = snap["alive"]
        if hasattr(sim, "_renderable"):
            sim._renderable[:] = True
        if hasattr(sim, "apoptosis_stage"):
            sim.apoptosis_stage[:] = 0
        sim._wound_mask = None
        sim.create_wound(
            shape="rectangle",
            center=(512 // 2, 512 // 2),
            size=(wound_width, 512),
            jagged=0.5,
        )
        sim._bf_full = None
        sim._nuc_full = None
        sim._mem_full = None
    sim.reset_sample = reset_sample

    # Install the wound-zone realism overlay (BF substrate stripe, Becke
    # halo, jagged tear band, macro debris) — wraps _render_for_mode so
    # any subsequent re-render also gets the overlay.
    _patch_render_for_wound(sim)
    return core, sim
