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

v2 realism (2026-04-28):
  - Leading-edge lamellipodia: per-edge-cell broad fan-shaped dark
    protrusions extending 4-12 wpx into the gap (Tks5/BEAS-2B figure;
    Jonkman 2014 Fig 2; clyte.tech protocol). Fans rendered in BF at
    ~120 grey (darker than 158 substrate, lighter than ~95 cell-body)
    so the dim-protrusion-against-bright-glass phase-contrast signal
    reads at 10× and 40×.
  - Leader cells: 15-25% of edge cells displaced 10-20 wpx into the
    gap, drawn as elongated dark ellipses with their own nucleus
    (DAPI) and membrane outline (membrane channel) so the multi-
    channel story is consistent — these are the "outrunner" cells the
    real scratch-assay literature highlights as detached migration
    leaders ahead of the collective front.
  - Edge-cell elongation: short dark stress-fibre striations drawn
    inside the cytoplasm of edge cells, oriented along the migration
    axis (perpendicular to the wound edge). Real phase-contrast shows
    cells aligned toward the wound centre with prominent F-actin
    bundles running edge-to-rear (clyte.tech; Jonkman 2014). Without
    this, every edge cell is a perfect Voronoi hexagon with no major
    axis — the bulk-monolayer "lattice-regular spacing" cheap-fakes
    signal that the v1 substrate stripe didn't address.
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


def _select_edge_cells(sim, region, max_dist=40.0):
    """Return per-side lists of (idx, x, y) for cells within ``max_dist``
    world-px outside the wound mask, sorted along the wound's long axis.

    Used for leading-edge protrusion drawing. Only alive cells are returned.
    """
    shape, center, size = region
    if shape != "rectangle":
        return [], []
    cx, cy = center
    ww, hh = size
    xL = cx - ww / 2.0
    xR = cx + ww / 2.0
    xs = sim.centers[:, 0]
    ys = sim.centers[:, 1]
    alive = sim.alive
    left = []
    right = []
    for i in range(sim.n_cells):
        if not alive[i]:
            continue
        x, y = xs[i], ys[i]
        if abs(y - cy) > hh / 2.0:
            continue
        if (x < xL) and (x > xL - max_dist):
            left.append((i, float(x), float(y)))
        elif (x > xR) and (x < xR + max_dist):
            right.append((i, float(x), float(y)))
    left.sort(key=lambda t: t[2])
    right.sort(key=lambda t: t[2])
    return left, right


def _draw_lamellipodia_bf(out, sim, region, edge_left, edge_right):
    """Draw fan-shaped lamellipodial protrusions extending into the wound.

    Real scratch-assay phase-contrast at the leading edge shows broad,
    actin-rich, dark fan-shapes pointing into the gap (Tks5/BEAS-2B
    high-mag figure; Jonkman 2014 Cell Adh Migr Fig 2). Lamellipodia
    are darker than the bare substrate but lighter than the cell body
    (~120 grey on a 158 substrate / 90 cell-body scale).
    """
    s = sim.internal_scale
    rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 4747)
    h_i, w_i = out.shape[:2]
    shape, (cx, cy), (ww, hh) = region
    xL = cx - ww / 2.0
    xR = cx + ww / 2.0

    for edge_list, sgn, x_anchor in (
        (edge_left, +1, xL),
        (edge_right, -1, xR),
    ):
        for (idx, x, y) in edge_list:
            # Skip ~20% of edge cells to avoid the "every cell extends
            # a fan" overdrawn look — real fronts have lamellipodia on
            # most but not all leading cells (Jonkman 2014 Fig 2).
            if rng.random() < 0.20:
                continue
            # Fan length 7-18 wpx into wound; width 14-26 wpx perpendicular.
            # Real lamellipodia at the wound edge are 20-50 µm long and
            # ~30-80 µm wide (Burnette 2011 JCB; Tks5/BEAS-2B figure);
            # at our ~1 µm/wpx scale that is ~20 wpx so we sit at the
            # lower end of literature to leave room for the
            # leader-cell fans without occluding the substrate stripe.
            length_w = rng.uniform(7.0, 18.0)
            width_w = rng.uniform(14.0, 26.0)
            # Anchor at the wound edge directly in line with the cell
            # centre, slightly offset by ±1-3 wpx to avoid a perfect
            # row-of-fans.
            ax = x_anchor + sgn * rng.uniform(-1.5, 0.0)
            ay = y + rng.uniform(-3.0, 3.0)
            # Tip of the fan (centre of the leading lobe).
            tip_x = ax + sgn * length_w
            tip_y = ay + rng.uniform(-1.0, 1.0)
            # Convert to internal-scale ints.
            ax_i = int(ax * s); ay_i = int(ay * s)
            tip_x_i = int(tip_x * s); tip_y_i = int(tip_y * s)
            # Lamellipodium colour — darker than 158 substrate (~+50
            # below) but lighter than ~80 cell-body so it reads as
            # protrusion, not cell. Real phase-contrast lamellipodia
            # show up as ~30-50 grey-level dimmer than substrate
            # (Tks5/BEAS-2B figure; Jonkman 2014 Fig 2 inset).
            lam_gray = int(rng.integers(95, 125))
            # Draw fan as a filled ellipse oriented along the migration
            # axis. cv2.ellipse takes (center, axes, angle, startAngle,
            # endAngle). Use a shallow tapered ellipse to mimic the
            # fan profile, then a darker leading edge line to define
            # the outer boundary.
            ellipse_cx = int((ax + sgn * length_w * 0.5) * s)
            ellipse_cy = int(ay * s)
            axes_a = max(2, int(length_w * 0.55 * s))  # along migration axis
            axes_b = max(2, int(width_w * 0.5 * s))    # perpendicular
            cv2.ellipse(
                out,
                (ellipse_cx, ellipse_cy),
                (axes_a, axes_b),
                0, 0, 360,
                (lam_gray, lam_gray, lam_gray) if out.ndim == 3 else lam_gray,
                -1, cv2.LINE_AA,
            )
            # Rim — the leading edge of a phase-contrast lamellipodium
            # is slightly darker (Becke-ring effect on the membrane).
            rim_gray = max(60, lam_gray - 35)
            cv2.ellipse(
                out,
                (ellipse_cx, ellipse_cy),
                (axes_a, axes_b),
                0,
                # Draw only the gap-facing half of the rim arc so the
                # rear (cell-body side) blends into the cytoplasm.
                90 if sgn > 0 else -90,
                270 if sgn > 0 else 90,
                (rim_gray, rim_gray, rim_gray) if out.ndim == 3 else rim_gray,
                max(1, s // 2), cv2.LINE_AA,
            )
            # Sub-resolution actin-bundle striations within the fan,
            # radiating from the cell-body anchor toward the leading
            # edge — mimics the parallel-bundle texture visible on
            # high-mag phase-contrast lamellipodia.
            n_striae = int(rng.integers(2, 5))
            stria_gray = max(80, lam_gray - 25)
            for _ in range(n_striae):
                ox = ax + rng.uniform(0.5, length_w - 0.5) * sgn
                oy = ay + rng.uniform(-width_w * 0.4, width_w * 0.4)
                ex = ox + sgn * rng.uniform(1.0, 3.0)
                ey = oy + rng.uniform(-0.6, 0.6)
                cv2.line(
                    out,
                    (int(ox * s), int(oy * s)),
                    (int(ex * s), int(ey * s)),
                    (stria_gray, stria_gray, stria_gray)
                    if out.ndim == 3 else stria_gray,
                    max(1, s // 3), cv2.LINE_AA,
                )


def _draw_leader_cells_bf(out, sim, region, edge_left, edge_right):
    """Draw a small sub-population of cells displaced into the wound gap.

    Real scratch assays show occasional "leader cells" several cell
    diameters ahead of the collective front (clyte.tech protocol;
    PMC10514857 sector analysis). These are NOT lamellipodia — they
    are full elongated cell bodies with a nucleus that pulled away
    from the monolayer. Drawing 1-2 per side at ~12-22 wpx into the
    wound on a 140-wpx wound gives the diagnostic "outrunner" cue
    without occluding the bright substrate stripe.
    """
    s = sim.internal_scale
    rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 1313)
    leader_records = []
    shape, (cx, cy), (ww, hh) = region
    xL = cx - ww / 2.0
    xR = cx + ww / 2.0

    for edge_list, sgn, x_anchor in (
        (edge_left, +1, xL),
        (edge_right, -1, xR),
    ):
        if not edge_list:
            continue
        n_leaders = max(1, int(round(len(edge_list) * 0.18)))
        chosen = rng.choice(len(edge_list), size=min(n_leaders, len(edge_list)),
                            replace=False)
        for k in chosen:
            idx, x, y = edge_list[int(k)]
            forward = rng.uniform(10.0, 22.0)
            lcx = x_anchor + sgn * forward
            lcy = y + rng.uniform(-3.0, 3.0)
            # Long axis ~10-16 wpx (elongated migrating cell), short
            # axis ~5-8 wpx — major axis aligned with migration.
            major = rng.uniform(10.0, 16.0)
            minor = rng.uniform(4.5, 7.0)
            tilt = rng.normal(0, 8.0)  # degrees off horizontal
            angle = 0.0 + tilt  # major axis aligned with x (migration dir)
            cell_gray = int(rng.integers(85, 115))
            # Body
            cv2.ellipse(
                out,
                (int(lcx * s), int(lcy * s)),
                (max(3, int(major * 0.5 * s)),
                 max(2, int(minor * 0.5 * s))),
                angle, 0, 360,
                (cell_gray, cell_gray, cell_gray) if out.ndim == 3 else cell_gray,
                -1, cv2.LINE_AA,
            )
            # Brighter membrane rim (phase-contrast cell outline ~+25)
            rim_gray = min(225, cell_gray + 60)
            cv2.ellipse(
                out,
                (int(lcx * s), int(lcy * s)),
                (max(3, int(major * 0.5 * s)),
                 max(2, int(minor * 0.5 * s))),
                angle, 0, 360,
                (rim_gray, rim_gray, rim_gray) if out.ndim == 3 else rim_gray,
                max(1, s // 2), cv2.LINE_AA,
            )
            # Nucleus — small dark disc near the trailing pole.
            nuc_off_x = -sgn * major * 0.18  # toward the rear (monolayer side)
            nuc_x = int((lcx + nuc_off_x) * s)
            nuc_y = int(lcy * s)
            nuc_r = max(2, int(minor * 0.35 * s))
            nuc_gray = max(30, cell_gray - 50)
            cv2.circle(out, (nuc_x, nuc_y), nuc_r,
                       (nuc_gray, nuc_gray, nuc_gray) if out.ndim == 3 else nuc_gray,
                       -1, cv2.LINE_AA)
            # Front-of-cell lamellipodium (already moving forward, so
            # the leader has a fan on its leading pole).
            fan_x = lcx + sgn * major * 0.55
            fan_gray = int(rng.integers(120, 145))
            cv2.ellipse(
                out,
                (int(fan_x * s), int(lcy * s)),
                (max(2, int(major * 0.32 * s)),
                 max(2, int(minor * 0.65 * s))),
                angle, 0, 360,
                (fan_gray, fan_gray, fan_gray) if out.ndim == 3 else fan_gray,
                -1, cv2.LINE_AA,
            )
            leader_records.append({
                "x": float(lcx),
                "y": float(lcy),
                "major_w": float(major),
                "minor_w": float(minor),
                "angle_deg": float(angle),
                "cell_gray": cell_gray,
                "side": "L" if sgn > 0 else "R",
            })
    return leader_records


def _draw_edge_cell_striations_bf(out, sim, region, edge_left, edge_right):
    """Stress-fibre striations across the rear edge cells, perpendicular
    to the wound — gives the elongation/alignment cue the literature
    highlights (clyte.tech) without rebuilding the Voronoi tessellation.
    """
    s = sim.internal_scale
    rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 6262)
    shape, (cx, cy), (ww, hh) = region

    for edge_list, sgn in ((edge_left, +1), (edge_right, -1)):
        for (idx, x, y) in edge_list:
            # 2-4 short dark striations inside each edge cell, oriented
            # along the migration axis. Length 4-9 wpx, internal-scale
            # thickness so they survive PSF + downsample.
            n_str = int(rng.integers(2, 5))
            for _ in range(n_str):
                # Anchor inside the cell body — rear-facing offset (away
                # from wound) by 4-10 wpx, ±5 wpx perpendicular.
                ox = x + (-sgn) * rng.uniform(4.0, 11.0)
                oy = y + rng.uniform(-5.0, 5.0)
                length = rng.uniform(4.0, 9.0)
                # Mostly aligned with migration axis (small tilt).
                tilt = rng.normal(0, 0.18)
                dx = sgn * length * np.cos(tilt)
                dy = length * np.sin(tilt)
                gray = int(rng.integers(55, 90))
                cv2.line(
                    out,
                    (int(ox * s), int(oy * s)),
                    (int((ox + dx) * s), int((oy + dy) * s)),
                    (gray, gray, gray) if out.ndim == 3 else gray,
                    max(1, s // 3), cv2.LINE_AA,
                )


def _stamp_leaders_dapi(base_img, sim, leaders):
    """Paint leader-cell nuclei onto the DAPI channel so the multi-channel
    story is consistent: a leader cell visible in BF must also show as
    a faint nucleus in DAPI at the same x,y.
    """
    if not leaders:
        return base_img
    s = sim.internal_scale
    out = base_img.copy()
    for L in leaders:
        nuc_off_x = (-1.0 if L["side"] == "L" else 1.0) * L["major_w"] * 0.18
        nx = int((L["x"] + nuc_off_x) * s)
        ny = int(L["y"] * s)
        nr = max(2, int(L["minor_w"] * 0.35 * s))
        # DAPI is a fluorescence channel — on this DV-wrapper the BF
        # cache is colour BGR but DAPI _nuc_full is also RGB-ish stack;
        # paint a dim red-channel-zero blue-ish nucleus value (DAPI tint
        # is applied downstream). Use a moderate intensity so the
        # leader nucleus is visible but doesn't dominate the panel.
        if out.ndim == 3:
            cv2.circle(out, (nx, ny), nr, (45, 75, 165), -1, cv2.LINE_AA)
        else:
            cv2.circle(out, (nx, ny), nr, 110, -1, cv2.LINE_AA)
    return out


def _stamp_leaders_membrane(base_img, sim, leaders):
    """Paint leader-cell membrane outlines onto the membrane channel."""
    if not leaders:
        return base_img
    s = sim.internal_scale
    out = base_img.copy()
    for L in leaders:
        cx = int(L["x"] * s)
        cy = int(L["y"] * s)
        a = max(3, int(L["major_w"] * 0.5 * s))
        b = max(2, int(L["minor_w"] * 0.5 * s))
        ang = L["angle_deg"]
        # Membrane channel uses tint applied later; use a moderate
        # white value here so the post-tint result reads as a clear
        # ellipse outline at the leader-cell location.
        col = (200, 200, 200) if out.ndim == 3 else 200
        cv2.ellipse(out, (cx, cy), (a, b), ang, 0, 360, col,
                    max(1, s // 2), cv2.LINE_AA)
    return out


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
        - Lamellipodial fans on edge cells extending into the gap
          (v2). Each fan is a darker-than-substrate ellipse with a
          dim leading rim and 2-4 sub-resolution actin striae.
        - Leader cells: 15-25% of edge cells displaced 10-22 wpx into
          the wound, drawn as elongated dark ellipses with their own
          nucleus (also painted into DAPI) and membrane outline (also
          into membrane channel) so the multi-channel story is
          consistent across panels.
        - Edge-cell stress-fibre striations along the migration axis
          (v2) — gives the elongation/alignment cue without
          rebuilding the underlying Voronoi tessellation.
        - Macro debris (large enough to survive at 10x) plus a jagged
          tear band along each wound edge — irregular dark strands
          of stretched cytoplasm trailing into the gap.
        - A wide gradient lightens the wound boundary so cells appear
          to be sitting on a lifted edge of substrate, matching the
          phase-contrast halo around a bare-glass / cell-monolayer
          interface.

      mode 1 (DAPI) — leader-cell nuclei stamped at the same x,y as
      mode 0 leaders so the agent sees a consistent picture across
      channels (v2).

      mode 2 (membrane) — leader-cell membrane outlines stamped at
      the same x,y as mode 0 leaders (v2).
    """
    region = getattr(sim, "wound_region", None)
    wound_mask = getattr(sim, "_wound_mask", None)
    if wound_mask is None or region is None:
        return base_img

    # Cache the leader-cell list & edge-cell selection per (frame, region)
    # so DAPI / membrane stamps see the same leaders as BF.
    cache_key = (sim.frame_count, id(wound_mask))
    leader_cache = getattr(sim, "_wound_leader_cache", None)
    if leader_cache is None or leader_cache.get("key") != cache_key:
        edge_left, edge_right = _select_edge_cells(sim, region, max_dist=40.0)
        leader_cache = {
            "key": cache_key,
            "edge_left": edge_left,
            "edge_right": edge_right,
            "leaders": None,  # populated when BF renders
        }
        sim._wound_leader_cache = leader_cache

    if mode == 1:
        # DAPI — stamp leader nuclei if BF has rendered the leaders
        # this frame; otherwise skip (BF is rendered first by the
        # scenarios we care about).
        leaders = leader_cache.get("leaders") or []
        return _stamp_leaders_dapi(base_img, sim, leaders)

    if mode == 2:
        leaders = leader_cache.get("leaders") or []
        return _stamp_leaders_membrane(base_img, sim, leaders)

    if mode != 0:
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

    # ---- 2b. Leading-edge realism (v2) ----
    # Order matters: striations first (drawn inside cell-body region),
    # then lamellipodia (drawn into the wound just past the edge), then
    # leader cells (drawn well into the wound). Tear band + macro
    # debris layer on top of all of these.
    edge_left = leader_cache["edge_left"]
    edge_right = leader_cache["edge_right"]
    _draw_edge_cell_striations_bf(out, sim, region, edge_left, edge_right)
    _draw_lamellipodia_bf(out, sim, region, edge_left, edge_right)
    leaders = _draw_leader_cells_bf(out, sim, region, edge_left, edge_right)
    leader_cache["leaders"] = leaders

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
        # Per-mode cache key — stamp once per (mode, frame, underlying-cache-id)
        # so subsequent snaps return the already-stamped image.
        keys = getattr(sim, "_wound_overlay_keys", None)
        if keys is None:
            keys = {}
            sim._wound_overlay_keys = keys
        ck = (sim.frame_count, id(img))
        if keys.get(mode) == ck:
            return img

        # BF must be rendered first per frame so leader_cache["leaders"]
        # is populated before DAPI / membrane try to read it.
        if mode in (1, 2):
            cache = getattr(sim, "_wound_leader_cache", None)
            if cache is None or cache.get("leaders") is None:
                # Force a BF stamp pass to populate the cache, then
                # re-render the requested fluo channel underneath.
                bf = base_render(0)
                _ = _wound_realism_overlay(sim, bf, 0)
                # Restore the BF cache (we discard the stamped BF here
                # since the next mode==0 call will re-stamp anyway —
                # cheap to recompute and avoids stale-cache bugs).

        new_img = _wound_realism_overlay(sim, img, mode)
        if mode == 0:
            sim._bf_full = new_img
        elif mode == 1:
            sim._nuc_full = new_img
        elif mode == 2:
            sim._mem_full = new_img
        keys[mode] = (sim.frame_count, id(new_img))
        return new_img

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
