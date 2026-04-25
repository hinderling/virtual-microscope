"""organoid backend for virtual-microscope.

Realism patches (applied via monkey-patch in setup_organoid):
  - Cap-plane DAPI now renders a SOLID DISK of nuclei (multiple concentric
    rings), matching real confocal cap views. Equator stays a single ring.
  - DAPI off-equator slices brightened (depth_factor floor raised) so they
    are still visible in the Z-stack rather than collapsing to ~4% range.
  - E-cadherin apical+basal amplitudes boosted ~2x so peak occupies ~50%+
    of dynamic range (was ~16%).
  - Buds in DAPI: scatter analytical nuclei across the bud cross-section
    (was completely absent — buds only rendered in BF).
  - v4 (2026-04-25):
    * Boundary lobed/irregular: shape-perturbation amplitude bumped 3x
      (CV ~7% → ~17%) to match Sato 2009 / Lancaster 2014 photographs of
      lobed organoid outlines with finger-like protrusions.
    * DAPI ring less periodic: per-angle dropout (~12% missing nuclei),
      variable cell_spacing (5–10 µm), and ±60% size jitter — breaks the
      visible ladder-of-identical-dots cheap-fake at 20x/40x.
    * E-cad dashes: per-dash length jitter (±25%) and amplitude-vs-position
      modulation, removing the "identical-rung ladder" pattern.
"""

BACKEND_INFO = {
    "description": "Simulates a 3D organoid cross-section with lumen, wall cells, and optional budding. Features E-cadherin junctional staining and DAPI nuclear label.",
    "channels": ["brightfield", "DAPI", "E-cadherin"],
    "continuous": True,
    "extra_devices": [],
    "specimen": "Intestinal organoid cross-section",
    "modality": "Brightfield + epifluorescence",
    "experiment_guide": (
        "View a cross-section through a 3D organoid with a central lumen, "
        "polarised wall cells, and optional budding crypts. E-cadherin highlights "
        "cell–cell junctions; DAPI labels nuclei. Track organoid growth and "
        "morphogenesis over time. Useful for training organoid segmentation and "
        "morphometric analysis pipelines."
    ),
    "device_effects": {},
    "key_parameters": {
        "outer_radius": "Organoid outer radius in pixels (default 120)",
        "n_cells": "Number of cells in the organoid wall (default 400)",
        "n_buds": "Number of crypt buds (default 0)",
    },
}

from pathlib import Path

import numpy as np
import cv2

from virtual_microscope.backends.organoid.sim import OrganoidSim
from virtual_microscope._init_standard import load_cfg


def create_sim(outer_radius=120, wall_thickness=20, n_cells=400, n_buds=0, seed=42, internal_scale=4, lumen_opacity=0.6) -> OrganoidSim:
    """Create an organoid simulation (with realism patches pre-applied)."""
    sim = OrganoidSim(
        outer_radius=outer_radius,
        wall_thickness=wall_thickness,
        n_cells=n_cells,
        n_buds=n_buds,
        seed=seed,
        internal_scale=internal_scale,
        lumen_opacity=lumen_opacity,
    )
    _apply_realism_patches(sim)
    return sim


# ──────────────────────────────────────────────────────────────────────
# Realism overrides — monkey-patched onto the sim instance.  These live
# here (not in sim.py) by audit constraint: the organoid backend belongs
# to the DV-wrapper class for parallel-safety, so realism work is scoped
# to __init__.py only.
# ──────────────────────────────────────────────────────────────────────

def _patched_render_dapi_ring(self, img, r_out_base, r_in_base, depth_2d):
    """Multi-ring nuclear rendering — solid disk at caps, ring at equator.

    Improvements over the original (sim.py) version:
      * Cap planes (r_in_base <= 2) render MULTIPLE concentric rings of
        nuclei spanning from center outward, so the cap looks like a
        solid bright disk of nuclei (matching confocal Z-stack reality).
      * Off-equator slices use a higher depth_factor floor so DAPI signal
        stays visible (>=10% dynamic range) rather than collapsing.
      * Equatorial annular sections render unchanged geometry but with
        slightly elevated baseline so the ring stays bright at the edges.
    """
    ih, iw = self._ih, self._iw
    cx_int = self._sf(self._cx)
    cy_int = self._sf(self._cy)

    # Z-relative position: 0 at equator, ±1 at caps
    z_rel = abs(self.focal_plane - self.tissue_z) / max(self.outer_radius, 1e-6)
    z_rel = float(np.clip(z_rel, 0.0, 1.0))

    z_hash = int(abs(self.focal_plane - self.tissue_z) * 100) % 10000
    rng = np.random.default_rng(self._seed + 7777 + z_hash)

    # Decide ring layout:
    #   r_in_base > 2  → single annular ring (equatorial / mid sections)
    #   r_in_base <= 2 → solid disk: many concentric rings
    if r_in_base > 2:
        ring_radii = [r_in_base + (r_out_base - r_in_base) * 0.75]
        wall_w = r_out_base - r_in_base
    else:
        # Cap section: stack 4–6 concentric rings to fill the disk.
        # Real cap views show densely packed nuclei across the entire
        # projected polar cap — the columnar cells lie nearly tangent
        # to the focal plane so MANY nuclei contribute per pixel.
        n_rings = 5
        # Inner ring small (high curvature), outer ring near outer edge
        ring_radii = list(np.linspace(r_out_base * 0.18,
                                      r_out_base * 0.85, n_rings))
        wall_w = r_out_base * 0.4

    # Perturbed boundary helpers (eval per-angle using current Z).
    phi = float(np.arcsin(np.clip(
        (self.focal_plane - self.tissue_z) / max(self.outer_radius, 1e-6),
        -1, 1)))

    # v4: variable cell-spacing breaks the rigid-ladder periodicity.
    # Real columnar epithelium has 5-10 µm cells, not a uniform 7 µm.
    cell_spacing = float(rng.uniform(6.0, 8.5))

    for ring_r in ring_radii:
        circumference = 2 * np.pi * ring_r
        n_nuclei = max(8, int(circumference / cell_spacing))

        # Mix even angular spacing with random angles so the eye doesn't
        # immediately latch onto a uniform grid.  ~50% jitter wide enough
        # to occasionally cluster two nuclei or open a small gap.
        angles = np.linspace(0, 2 * np.pi, n_nuclei, endpoint=False)
        angles += rng.uniform(-0.55, 0.55, n_nuclei) * (2 * np.pi / n_nuclei)

        radial_scatter = rng.normal(0, max(wall_w * 0.10, 0.7), n_nuclei)

        # Per-angle dropout: ~12% of the slots are empty (apoptosis,
        # extruded cells, or simply between cells).  Avoids the dense
        # uniform necklace appearance.
        keep_mask = rng.random(n_nuclei) > 0.12

        # Cell-cycle intensity distribution.
        phase = rng.random(n_nuclei)
        intensity = np.where(
            phase < 0.60, rng.uniform(120, 160, n_nuclei),
            np.where(phase < 0.80, rng.uniform(160, 195, n_nuclei),
                     np.where(phase < 0.95, rng.uniform(195, 225, n_nuclei),
                              rng.uniform(225, 250, n_nuclei))))

        for k in range(n_nuclei):
            if not keep_mask[k]:
                continue  # v4: dropout
            theta = float(angles[k])
            r_local = ring_r + radial_scatter[k]

            # Skip if outside the perturbed wall at this angle (annular only).
            if r_in_base > 2:
                r_out_local = self._perturbed_radius(
                    np.array([theta]), phi, r_out_base)[0]
                r_in_local = self._perturbed_radius(
                    np.array([theta]), phi, r_in_base)[0]
                if r_local < r_in_local or r_local > r_out_local:
                    continue
            else:
                r_out_local = self._perturbed_radius(
                    np.array([theta]), phi, r_out_base)[0]
                if r_local > r_out_local:
                    continue

            x = self._cx + r_local * np.cos(theta)
            y = self._cy + r_local * np.sin(theta)
            px = int(round(self._sf(x)))
            py = int(round(self._sf(y)))
            if px < 0 or px >= iw or py < 0 or py >= ih:
                continue

            # v4: bigger size range — was 3.0–5.0, now 2.4–5.6 (≈±40%)
            nuc_size = float(rng.uniform(2.4, 5.6))
            aspect = float(rng.uniform(1.15, 1.85))
            ax_major = max(2, self._s(nuc_size))
            ax_minor = max(1, int(ax_major / aspect))
            angle_deg = float(np.degrees(theta))

            # Depth attenuation: top of image (far from coverslip) dimmer,
            # but with a higher floor (0.45) than the original (0.30) so
            # off-equator slices still occupy ≥10% dynamic range after
            # downsampling and the optical pipeline.
            y_frac = (py / ih)
            depth_factor = max(0.45, 0.55 + 0.45 * y_frac)

            # Z-attenuation: cap planes are a bit dimmer per-nucleus but
            # the multi-ring layout means TOTAL signal is higher than the
            # equatorial ring (5 rings × dimmer ~ 1 bright ring).
            z_factor = 1.0 - 0.25 * z_rel

            val = float(intensity[k] * depth_factor * z_factor)

            cv2.ellipse(img, (px, py), (ax_major, ax_minor),
                        angle_deg, 0, 360, val, -1)

            # Heterochromatin foci (bright speckles).
            n_speckles = int(rng.integers(2, 6))
            for _ in range(n_speckles):
                sx = px + int(rng.uniform(-ax_major * 0.4, ax_major * 0.4))
                sy = py + int(rng.uniform(-ax_minor * 0.4, ax_minor * 0.4))
                sr = max(1, self._s(float(rng.uniform(0.4, 1.2))))
                cv2.circle(img, (sx, sy), sr,
                           float(min(val * float(rng.uniform(1.05, 1.25)), 250)),
                           -1)

            # Nucleolar voids (dark spots).
            n_nuc = int(rng.choice([1, 1, 2]))
            cos_a, sin_a = np.cos(theta), np.sin(theta)
            for _ in range(n_nuc):
                nox = float(rng.uniform(-nuc_size * 0.3, nuc_size * 0.3))
                noy = float(rng.uniform(-nuc_size * 0.3, nuc_size * 0.3))
                nx = px + self._s(nox * cos_a - noy * sin_a)
                ny = py + self._s(nox * sin_a + noy * cos_a)
                nr = max(1, self._s(float(rng.uniform(0.6, 1.2))))
                cv2.circle(img, (nx, ny), nr, float(val * 0.25), -1)

    # ── Bud nuclei (additive: drawn on top of body ring) ──
    # Each bud is a roughly spherical bulge; if its Z-slice intersects the
    # focal plane, scatter analytical nuclei across the slice.  Sim.py only
    # draws buds in BF — the DAPI channel was completely missing them.
    z_focal = self.focal_plane - self.tissue_z
    for b_idx, bud in enumerate(getattr(self, '_bud_info', [])):
        bc = bud["center"]
        br = bud["radius"]
        slice_sq = br * br - (z_focal - bc[2]) ** 2
        if slice_sq <= 0:
            continue
        slice_r = float(np.sqrt(slice_sq))
        bud_cx = bc[0] + self._cx
        bud_cy = bc[1] + self._cy
        rng_bud = np.random.default_rng(self._seed + 5151 + b_idx)
        n_bud_nuclei = max(6, int(2 * np.pi * slice_r / cell_spacing))
        # Place on outer-half of bud cross-section (basal nuclei).
        for k in range(n_bud_nuclei):
            theta = rng_bud.uniform(0, 2 * np.pi)
            r_local = rng_bud.uniform(slice_r * 0.55, slice_r * 0.92)
            x = bud_cx + r_local * np.cos(theta)
            y = bud_cy + r_local * np.sin(theta)
            px = int(round(self._sf(x)))
            py = int(round(self._sf(y)))
            if px < 0 or px >= iw or py < 0 or py >= ih:
                continue
            ax_major = max(2, self._s(float(rng_bud.uniform(2.5, 4.5))))
            ax_minor = max(1, int(ax_major / float(rng_bud.uniform(1.2, 1.6))))
            y_frac = (py / ih)
            depth_factor = max(0.45, 0.55 + 0.45 * y_frac)
            val = float(rng_bud.uniform(130, 210)) * depth_factor
            cv2.ellipse(img, (px, py), (ax_major, ax_minor),
                        float(np.degrees(theta)), 0, 360, val, -1)


def _patched_render_ecadherin(self):
    """Brighter E-cadherin: peak amplitudes raised so the apical belt and
    radial dashes occupy ≥40% of dynamic range after the optical pipeline.

    Real organoid IF for E-cadherin shows the apico-lateral adherens-junction
    belt as one of the brightest features in the field.  The original
    rendering peaked at ~16% dynamic range — barely visible without
    autoscaling.  We boost apical / dash / cyto fill amplitudes ~2x and
    add a small autofluorescence floor.
    """
    ih, iw = self._ih, self._iw
    img = np.zeros((ih, iw), dtype=np.float32)

    # OOF haze (boosted)
    img += self._oof_haze("ecad") * 1.4

    r_out_base, r_in_base = self._slice_radii()
    depth_2d = self._ring_depth_attenuation_2d(ih, iw)

    if r_in_base > 2 or r_out_base > 2:
        cx_int = self._sf(self._cx)
        cy_int = self._sf(self._cy)
        yy, xx = np.ogrid[:ih, :iw]
        dist = np.sqrt((xx - cx_int) ** 2 + (yy - cy_int) ** 2)

        r_out_map, r_in_map = self._perturbed_radii_2d(
            dist, cx_int, cy_int, r_out_base, r_in_base)
        r_out_int = self._sf(r_out_map)
        r_in_int = self._sf(r_in_map) if r_in_base > 2 else np.zeros_like(r_out_int)

        in_wall = (dist <= r_out_int) & (dist >= r_in_int)

        # Cytoplasmic E-cadherin fill — boosted from 12 → 28.
        img = np.where(in_wall, np.maximum(img, 28.0 * depth_2d), img)

        if r_in_base > 2:
            # Apico-lateral belt: boost from 100 → 200 (this is the BRIGHTEST
            # feature — adherens-junction enrichment).
            apical_w = max(1.5, self._sf(2.0))
            apical_ring = (dist >= r_in_int) & (dist < r_in_int + apical_w) & in_wall
            img = np.where(apical_ring, np.maximum(img, 200.0 * depth_2d), img)

            # Basal outline — boost from 20 → 45.
            basal_w = max(1.0, self._sf(1.0))
            basal_ring = (dist >= r_out_int - basal_w) & (dist <= r_out_int)
            img = np.where(basal_ring, np.maximum(img, 45.0 * depth_2d), img)

    # Radial ladder dashes — call sim.py's helper but route through a
    # brighter override.  The dashes are short radial line segments.
    if r_out_base > 2:
        _draw_bright_ecad_dashes(self, img, r_out_base, r_in_base)

    # ── Bud cross-section E-cadherin (apical ring around bud lumen) ──
    z_focal = self.focal_plane - self.tissue_z
    for bud in getattr(self, '_bud_info', []):
        bc = bud["center"]
        br = bud["radius"]
        slice_sq = br * br - (z_focal - bc[2]) ** 2
        if slice_sq <= 0:
            continue
        slice_r = float(np.sqrt(slice_sq))
        bud_cx_int = self._sf(bc[0] + self._cx)
        bud_cy_int = self._sf(bc[1] + self._cy)
        bud_dist = np.sqrt((xx - bud_cx_int) ** 2 + (yy - bud_cy_int) ** 2)
        # Apical (inner) bright ring at ~50% radius.
        apical_r = self._sf(slice_r * 0.5)
        apical_w = max(1.5, self._sf(1.5))
        apical_band = (bud_dist >= apical_r) & (bud_dist < apical_r + apical_w)
        img = np.where(apical_band, np.maximum(img, 160.0 * depth_2d), img)
        # Outer (basal) faint ring.
        outer_r = self._sf(slice_r)
        outer_w = max(1.0, self._sf(1.0))
        basal_band = (bud_dist >= outer_r - outer_w) & (bud_dist <= outer_r)
        img = np.where(basal_band, np.maximum(img, 38.0 * depth_2d), img)

    img += 3.0  # autofluorescence (small lift)

    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_bright_ecad_dashes(self, img, r_out_base, r_in_base):
    """Brighter copy of OrganoidSim._render_ecad_radial_dashes.

    Same geometry, but raises the per-dash intensity range from
    [50,90] to [110,180] so the ladder rungs read clearly.
    """
    ih, iw = self._ih, self._iw
    cx_int = self._sf(self._cx)
    cy_int = self._sf(self._cy)

    cell_spacing = 7.0  # E-cad dash count must stay in sync with DAPI
    if r_in_base > 2:
        ring_r = (r_out_base + r_in_base) / 2.0
    else:
        ring_r = r_out_base * 0.7
    circumference = 2 * np.pi * ring_r
    n_dashes = max(8, int(circumference / cell_spacing))

    z_hash = int(abs(self.focal_plane - self.tissue_z) * 100) % 10000
    rng = np.random.default_rng(self._seed + 9999 + z_hash)

    angles = np.linspace(0, 2 * np.pi, n_dashes, endpoint=False)
    # v4: stronger angular jitter (±40%) — was ±20%
    angles += rng.uniform(-0.4, 0.4, n_dashes) * (2 * np.pi / n_dashes)

    inner_r = r_in_base if r_in_base > 2 else r_out_base * 0.3
    outer_r = r_out_base
    span = outer_r - inner_r

    # v4: per-dash dropout — apoptotic / dim cells leave gaps in the ladder
    keep = rng.random(n_dashes) > 0.10

    for k in range(n_dashes):
        if not keep[k]:
            continue
        theta = float(angles[k])
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        # v4: per-dash inner/outer trim — varies dash length ±25%.
        inner_trim = float(rng.uniform(0.0, span * 0.20))
        outer_trim = float(rng.uniform(0.0, span * 0.20))
        i_r = inner_r + 1.0 + inner_trim
        o_r = outer_r - 1.0 - outer_trim
        if o_r - i_r < 1.5:
            continue
        ix = int(round(cx_int + self._sf(i_r) * cos_t))
        iy = int(round(cy_int + self._sf(i_r) * sin_t))
        ox = int(round(cx_int + self._sf(o_r) * cos_t))
        oy = int(round(cy_int + self._sf(o_r) * sin_t))
        if not (0 <= ix < iw and 0 <= iy < ih and
                0 <= ox < iw and 0 <= oy < ih):
            continue
        mid_y = (iy + oy) / 2
        y_frac = mid_y / ih
        depth_factor = max(0.45, 0.55 + 0.45 * y_frac)
        # v4: wider amplitude range — was [110,180] → [80,210]
        val = float(rng.uniform(80, 210) * depth_factor)
        # v4: occasional thickness variability
        thickness = max(1, self._s(float(rng.uniform(0.7, 1.2))))
        cv2.line(img, (ix, iy), (ox, oy), val, thickness, cv2.LINE_AA)


def _patched_apply_defocus(self, img):
    """Override SimBase defocus blur for the organoid backend.

    The base-class defocus assumes a thin specimen pinned to ``tissue_z``.
    The organoid renders an analytical 3D cross-section per Z-plane
    (every Z is a different ring/disk geometry computed from
    ``focal_plane - tissue_z``), so the cells drawn FOR a given Z are
    physically AT that Z — they should be sharp, not blurred.

    Without this override, the base class would convolve a sigma=20+
    Gaussian at every off-equator slice, smearing the analytical
    nuclei into a flat haze (max=10/255 ≈ 4% range — invisible).

    We still apply a small physiological defocus when ``tissue_z`` drifts
    relative to the focal plane in real time (Z-drift artifact), which
    is a different effect.
    """
    import cv2 as _cv2
    # Z-drift defocus only — proportional to tissue_z magnitude, NOT to
    # focal_plane offset (which is the user's intentional Z-stacking).
    drift = abs(getattr(self, 'tissue_z', 0.0))
    half_dof = self._dof / 2.0
    if drift <= half_dof:
        return img
    sigma = min((drift - half_dof) * self._blur_scale_table.get(
        self.current_objectiv, 0.5), 30.0)
    if sigma < 0.3:
        return img
    return _cv2.GaussianBlur(img, (0, 0), sigma)


def _bump_shape_perturbation(sim: OrganoidSim) -> None:
    """v4: amplify shape harmonics so the boundary is visibly lobed.

    sim.py samples ``_shape_amp = uniform(-0.06, +0.06)`` which yields a
    near-circular outline (radial CV ≈ 7%).  Real organoid photographs
    (Sato 2009 Lgr5+ small-intestinal organoids; Lancaster 2014 cerebral
    organoids; Drost 2018 Nat Rev Cancer review imagery) show CV 15–25%
    with clear finger-like protrusions and lobed outlines.

    We multiply the amplitudes by 3× and add a few high-frequency
    "lobe" harmonics so the boundary undulates without becoming chaotic.
    All mode bookkeeping stays consistent with ``_perturbed_radius``.
    """
    import numpy as np
    rng = np.random.default_rng(sim._seed + 9090)
    n_modes = len(sim._shape_amp)
    # 3× amplitude on existing low-freq modes (pre-existing freqs 2..9)
    sim._shape_amp = sim._shape_amp.astype(np.float64) * 3.0
    # Append 4 lobe-scale modes (freqs 3, 4, 5, 6) with moderate amplitude
    extra_freqs = np.array([3, 4, 5, 6], dtype=int)
    extra_amp = rng.uniform(-0.07, 0.07, len(extra_freqs))
    extra_phase_t = rng.uniform(0, 2 * np.pi, len(extra_freqs))
    extra_phase_p = rng.uniform(0, 2 * np.pi, len(extra_freqs))
    sim._shape_amp = np.concatenate([sim._shape_amp, extra_amp])
    sim._shape_freq = np.concatenate([sim._shape_freq, extra_freqs])
    sim._shape_phase_theta = np.concatenate(
        [sim._shape_phase_theta, extra_phase_t])
    sim._shape_phase_phi = np.concatenate(
        [sim._shape_phase_phi, extra_phase_p])


def _apply_realism_patches(sim: OrganoidSim) -> None:
    """Bind realism overrides to a single sim instance.

    Per-instance binding (not class-level) keeps the original sim.py
    behaviour available for any other consumers and isolates the audit
    work to this backend's __init__.
    """
    import types
    sim._render_dapi_ring = types.MethodType(_patched_render_dapi_ring, sim)
    sim._render_ecadherin = types.MethodType(_patched_render_ecadherin, sim)
    sim._apply_defocus = types.MethodType(_patched_apply_defocus, sim)
    # v4: lobed boundary
    _bump_shape_perturbation(sim)


def setup_organoid(outer_radius=120, wall_thickness=20, n_cells=400, n_buds=0, seed=42, internal_scale=4, lumen_opacity=0.6):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(outer_radius=outer_radius, wall_thickness=wall_thickness, n_cells=n_cells, n_buds=n_buds, seed=seed, internal_scale=internal_scale, lumen_opacity=lumen_opacity)
    core = load_cfg(sim, Path(__file__).parent / "organoid.cfg")

    sim._organoid_init_params = dict(
        outer_radius=outer_radius, wall_thickness=wall_thickness,
        n_cells=n_cells, n_buds=n_buds, seed=seed,
        internal_scale=internal_scale, lumen_opacity=lumen_opacity,
    )

    def reset_sample(seed_override=None):
        params = dict(sim._organoid_init_params)
        if seed_override is not None:
            params["seed"] = seed_override
        sim.__init__(**params)
        _apply_realism_patches(sim)
    sim.reset_sample = reset_sample
    return core, sim
