"""
VoronoiSim — Confluent tissue simulation.

Implements the SimBase interface so it works with SimulationBridge and
all existing pymmcore devices without any changes.

Usage via SimulationBridge:
    sim = VoronoiSim(width=1024, height=1024, n_cells=200, seed=42)
    bridge = SimulationBridge(sim)
"""

import time
import numpy as np
import cv2
from scipy.spatial import Voronoi
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.nuclear_texture import render_textured_nuclei


class VoronoiSim(SimBase):
    """Confluent tissue simulation compatible with SimulationBridge.

    Generates a static Voronoi-tessellated tissue that supports:
    - Stage position (camera_offset) for viewport panning
    - Objective switching (10x/20x/40x with crop and rescale)
    - Channel switching (brightfield / nucleus / membrane)
    - Exposure and intensity scaling
    """

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        n_cells: int = 200,
        cell_type: str = "voronoi",
        viewport_width: int = 512,
        viewport_height: int = 512,
        base_radius: float = 20.0,
        seed: int = 42,
        jitter: float = 0.7,
        nucleus_fraction: float = 0.3,
        textured_nuclei: bool = True,
        membrane_ruffle: float = 0.0,
        internal_scale: int = 4,
        twin_stain_mode: bool = False,
        **kwargs,
    ):
        super().__init__(
            width=width, height=height,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("mScarlet3(569/582)", "ORANGE"): 2,   # membrane
            },
        )

        self.n_cells = n_cells
        self.cell_type = cell_type
        self.base_radius = base_radius
        self.seed = seed
        self.textured_nuclei = textured_nuclei
        self.membrane_ruffle = membrane_ruffle
        # Twin-stain mode: when True, the membrane channel renders the
        # SAME nucleus content as the nucleus channel, just routed through
        # the membrane filter (mScarlet3 instead of SCFP2). Both channels
        # show identical features at identical underlying world positions
        # so any shift the agent measures between them is pure chromatic
        # aberration (LCA + axial), not biology. Used by ch605 colocali-
        # zation challenge to test chromatic-aware registration.
        self.twin_stain_mode = twin_stain_mode
        self._last_time = time.perf_counter()

        # VoronoiSim uses different blur scales (higher mag = more defocus)
        self._blur_scale_table = {10: 0.5, 20: 1.0, 40: 2.5, 100: 5.0}

        # Generate tissue
        self.nucleus_fraction = nucleus_fraction

        self.centers = self._generate_centers(jitter)
        self._compute_voronoi()
        self._compute_cell_properties()
        self._compute_ruffled_polygons()

        # Per-cell marker flags
        self.has_nucleus_marker = np.ones(self.n_cells, dtype=bool)
        self.has_membrane_marker = np.ones(self.n_cells, dtype=bool)
        self.has_cytoplasm_marker = np.zeros(self.n_cells, dtype=bool)
        self.nucleus_intensity = self.rng.uniform(0.7, 1.0, self.n_cells)
        self.membrane_intensity = self.rng.uniform(0.6, 0.9, self.n_cells)
        self.cytoplasm_intensity = np.zeros(self.n_cells, dtype=float)
        self.cell_gray = self.rng.uniform(100, 155, self.n_cells).astype(np.uint8)

        # Per-cell nucleus morphology (stable across recomputes)
        # Offset: fraction of nucleus_radii in random direction
        self._nuc_offset_frac = self.rng.uniform(0.0, 0.3, self.n_cells)
        self._nuc_offset_angle = self.rng.uniform(0, 2 * np.pi, self.n_cells)
        # Ellipticity: axis ratio and orientation
        self._nuc_aspect = self.rng.uniform(1.0, 1.3, self.n_cells)
        self._nuc_orient = self.rng.uniform(0, np.pi, self.n_cells)

        # Per-cell render visibility (False = ghost cell, skipped in all channels)
        self._renderable = np.ones(self.n_cells, dtype=bool)

        # Optical pipelines per channel (standalone degradation).
        # Fluorescence channels (1=nuc, 2=mem) get a fluorite-grade
        # chromatic config — DAPI / SCFP2 (~474 nm) and mScarlet3
        # (~582 nm) sit on opposite sides of the 550 nm reference, so
        # multi-channel coloc tasks pick up a sub-pixel-to-1px LCA
        # offset at high magnification. BF stays broadband.
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._bf_pipeline = OpticalPipeline(
            psf_sigma=0, noise={"photon_scale": 5.0, "read_std": 3.0},
            vignette=0.10, rng_seed=seed + 1000,
        )
        self._nuc_pipeline = OpticalPipeline(
            psf_sigma=1.0, noise={"photon_scale": 3.0, "read_std": 2.5},
            chromatic=chromatic_fl, rng_seed=seed + 2000,
        )
        # Membrane PSF needs to be visible after the internal_scale (~4×)
        # downsample. Pure thin-line render + sigma=0.8 reads as a crisp
        # Voronoi diagram. Bumping sigma alone dims everything; the right
        # combo is moderate sigma + thicker base ridges (handled in
        # _render_mem_full).
        self._mem_pipeline = OpticalPipeline(
            psf_sigma=2.5, noise={"photon_scale": 3.0, "read_std": 2.5},
            chromatic=chromatic_fl, rng_seed=seed + 3000,
        )

        # Live pipeline mode: re-apply pipeline on each snap (for photobleaching)
        self.live_pipeline = False
        self._skip_pipeline = False
        self._bf_clean = None
        self._nuc_clean = None
        self._mem_clean = None
        # 3-way spectral bleed (cytoplasm as first-class fluorescence
        # channel): allocated lazily by enable_cytoplasm_channel +
        # enable_spectral_bleed. _cyto_mode_id tracks the extra-channel
        # mode so _render_full_tissue can refresh _extra_channels[mode]
        # post-bleed.
        self._cyto_clean = None
        self._cyto_mode_id = None
        self._cyto_wavelength = 0

        # Spectral crosstalk between fluorescence channels
        self.crosstalk = None

        # Channel wavelengths (nm) for chromatic aberration
        self.nuc_wavelength = 0
        self.mem_wavelength = 0

        # Extra channels (beyond BF/nucleus/membrane)
        self._next_mode = 3  # modes 0,1,2 are BF/nuc/mem

        # Pre-render full tissue images for each mode (cache for performance)
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._render_full_tissue()

        # Per-cell Z-stack support (None = all at tissue_z, no Z-stack)
        self.nucleus_z = None
        self._nuc_z_layers = None
        self._z_layer_positions = None

        # Stage drift angle (VoronoiSim adds directional drift)
        self.stage_drift_angle = 0.0
        self._drift_rng = np.random.default_rng(seed + 7777)

        # Dummy _cells list (empty — no particle cells)
        self._cells = []

    def _nuc_center(self, i: int) -> tuple:
        """Nucleus center in world coords (offset from cell centroid)."""
        cx, cy = self.cell_centroids[i]
        r = self.nucleus_radii[i]
        off = self._nuc_offset_frac[i] * r
        ang = self._nuc_offset_angle[i]
        return cx + off * np.cos(ang), cy + off * np.sin(ang)

    def _draw_nucleus(self, img, i: int, color, thickness=-1):
        """Draw nucleus as ellipse with per-cell offset, aspect, orientation."""
        s = self.internal_scale
        ncx, ncy = self._nuc_center(i)
        ix, iy = self._s(ncx), self._s(ncy)
        r = max(3 * s, self._s(self.nucleus_radii[i]))
        asp = self._nuc_aspect[i]
        angle_deg = np.degrees(self._nuc_orient[i])
        axes = (int(round(r * asp)), r)
        if isinstance(color, tuple):
            cv2.ellipse(img, (ix, iy), axes, angle_deg, 0, 360,
                        color, thickness, cv2.LINE_AA)
        else:
            cv2.ellipse(img, (ix, iy), axes, angle_deg, 0, 360,
                        (color, color, color), thickness, cv2.LINE_AA)

    # ---- Cell center generation ----

    def _generate_centers(self, jitter: float) -> np.ndarray:
        """Generate cell centers using jittered hex grid."""
        area_per_cell = (self.width * self.height) / self.n_cells
        spacing = np.sqrt(area_per_cell / 0.866)

        centers = []
        ny = int(self.height / (spacing * 0.866)) + 2
        nx = int(self.width / spacing) + 2
        for row in range(ny):
            for col in range(nx):
                x = col * spacing + (0.5 * spacing if row % 2 else 0)
                y = row * spacing * 0.866
                x -= spacing * 0.5
                y -= spacing * 0.5
                centers.append([x, y])

        centers = np.array(centers)

        if jitter > 0:
            noise = self.rng.normal(0, spacing * 0.25 * jitter, centers.shape)
            centers += noise

        # Keep centers within bounds so Voronoi polygons aren't degenerate
        margin = max(5, spacing * 0.1)
        mask = (
            (centers[:, 0] >= margin)
            & (centers[:, 0] <= self.width - margin)
            & (centers[:, 1] >= margin)
            & (centers[:, 1] <= self.height - margin)
        )
        centers = centers[mask]

        if len(centers) > self.n_cells:
            idx = self.rng.choice(len(centers), self.n_cells, replace=False)
            centers = centers[idx]
        elif len(centers) < self.n_cells:
            extra = self.n_cells - len(centers)
            new_pts = self.rng.uniform(
                [10, 10], [self.width - 10, self.height - 10], (extra, 2)
            )
            centers = np.vstack([centers, new_pts])

        return centers[: self.n_cells]

    def _compute_voronoi(self):
        """Compute Voronoi with mirrored boundary for clean edges.

        Subclasses can populate ``self._phantom_seeds`` with extra (x, y)
        points (e.g. inside a wound gap) that act as Voronoi-only seeds:
        they bound the tessellation but are not rendered or counted as
        cells. ``cell_polygons`` only iterates over the original cells.
        """
        pts = self.centers.copy()
        n = len(pts)

        mirror = [
            np.column_stack([-pts[:, 0], pts[:, 1]]),
            np.column_stack([2 * self.width - pts[:, 0], pts[:, 1]]),
            np.column_stack([pts[:, 0], -pts[:, 1]]),
            np.column_stack([pts[:, 0], 2 * self.height - pts[:, 1]]),
        ]

        extras = list(mirror)
        phantoms = getattr(self, "_phantom_seeds", None)
        if phantoms is not None and len(phantoms) > 0:
            extras.append(np.asarray(phantoms, dtype=float))

        all_pts = np.vstack([pts] + extras)
        self.vor = Voronoi(all_pts)

        self.cell_regions = []
        self.cell_polygons = []
        for i in range(n):
            region_idx = self.vor.point_region[i]
            region = self.vor.regions[region_idx]
            if -1 not in region and len(region) > 0:
                verts = self.vor.vertices[region].copy()
                verts[:, 0] = np.clip(verts[:, 0], 0, self.width - 1)
                verts[:, 1] = np.clip(verts[:, 1], 0, self.height - 1)
                self.cell_polygons.append(verts)
            else:
                # Fallback: small hexagon at center
                cx, cy = self.centers[i]
                r = 10
                angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
                poly = np.column_stack(
                    [cx + r * np.cos(angles), cy + r * np.sin(angles)]
                )
                self.cell_polygons.append(poly)

        # Pad if fewer valid regions than cells
        while len(self.cell_polygons) < self.n_cells:
            idx = len(self.cell_polygons)
            cx, cy = self.centers[idx]
            r = 10
            angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
            poly = np.column_stack(
                [cx + r * np.cos(angles), cy + r * np.sin(angles)]
            )
            self.cell_polygons.append(poly)

    def get_neighbor_graph(self):
        """Return cell adjacency from Voronoi ridges.

        Returns:
            dict mapping cell index to set of neighbor indices.
            Only includes original cells (not mirror copies).
        """
        n = self.n_cells
        neighbors = {i: set() for i in range(n)}
        for p1, p2 in self.vor.ridge_points:
            if p1 < n and p2 < n:
                neighbors[p1].add(p2)
                neighbors[p2].add(p1)
        return neighbors

    def get_contact_lengths(self):
        """Return shared boundary lengths between adjacent cells.

        Returns:
            list of (cell_i, cell_j, length_px) tuples for each Voronoi ridge
            between original (non-mirror) cells.
        """
        n = self.n_cells
        contacts = []
        for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
            if p1 >= n or p2 >= n:
                continue
            verts = self.vor.ridge_vertices[ridge_idx]
            if -1 in verts:
                continue
            v1 = self.vor.vertices[verts[0]]
            v2 = self.vor.vertices[verts[1]]
            length = float(np.hypot(v2[0] - v1[0], v2[1] - v1[1]))
            contacts.append((int(p1), int(p2), round(length, 1)))
        return contacts

    def _compute_cell_properties(self):
        """Compute areas, centroids, nucleus radii."""
        self.cell_areas = np.zeros(self.n_cells)
        self.cell_centroids = np.zeros((self.n_cells, 2))
        self.nucleus_radii = np.zeros(self.n_cells)

        for i, poly in enumerate(self.cell_polygons[: self.n_cells]):
            # Area (shoelace)
            n = len(poly)
            if n < 3:
                self.cell_areas[i] = 100.0
                self.cell_centroids[i] = self.centers[i]
                self.nucleus_radii[i] = 5.0
                continue
            x, y = poly[:, 0], poly[:, 1]
            area = 0.5 * abs(
                np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
                + x[-1] * y[0]
                - x[0] * y[-1]
            )
            self.cell_areas[i] = max(area, 1.0)
            self.cell_centroids[i] = poly.mean(axis=0)
            self.nucleus_radii[i] = np.sqrt(area / np.pi) * self.nucleus_fraction

    def _compute_ruffled_polygons(self):
        """Create ruffled versions of cell polygons for realistic rendering.

        Subdivides each edge and adds perpendicular noise to create wavy,
        organic-looking cell boundaries. The original cell_polygons are
        kept for GT calculations; render_polygons are used for drawing.
        """
        if self.membrane_ruffle <= 0:
            self.render_polygons = self.cell_polygons
            return

        self.render_polygons = []
        for i, poly in enumerate(self.cell_polygons[:self.n_cells]):
            if len(poly) < 3:
                self.render_polygons.append(poly)
                continue
            rng = np.random.default_rng(self.seed + i * 1000 + 7777)
            ruffled = []
            n_verts = len(poly)
            subdivisions = 4  # each edge gets 4 sub-segments
            for j in range(n_verts):
                v1 = poly[j]
                v2 = poly[(j + 1) % n_verts]
                edge = v2 - v1
                edge_len = np.linalg.norm(edge)
                if edge_len < 2:
                    ruffled.append(v1)
                    continue
                perp = np.array([-edge[1], edge[0]])
                perp /= edge_len  # unit perpendicular
                ruffled.append(v1)
                for k in range(1, subdivisions):
                    t = k / subdivisions
                    mid = v1 + t * edge
                    offset = rng.normal(0, self.membrane_ruffle) * perp
                    mid = mid + offset
                    # Clip to image bounds
                    mid[0] = np.clip(mid[0], 0, self.width - 1)
                    mid[1] = np.clip(mid[1], 0, self.height - 1)
                    ruffled.append(mid)
            self.render_polygons.append(np.array(ruffled))

        # Pad if needed
        while len(self.render_polygons) < self.n_cells:
            idx = len(self.render_polygons)
            if idx < len(self.cell_polygons):
                self.render_polygons.append(self.cell_polygons[idx])
            else:
                self.render_polygons.append(self.cell_polygons[-1])

    def _make_scaled_proxy(self):
        """Create a proxy object with scaled coordinates for external renderers."""
        s = self.internal_scale

        class Proxy:
            pass

        p = Proxy()
        p.n_cells = self.n_cells
        p.width = self._iw
        p.height = self._ih
        p.cell_polygons = [(poly * s) for poly in self.cell_polygons[:self.n_cells]]
        p.cell_centroids = self.cell_centroids * s
        p.nucleus_radii = self.nucleus_radii * s
        p.has_nucleus_marker = self.has_nucleus_marker
        p.nucleus_intensity = self.nucleus_intensity
        # Pass nucleus morphology for textured rendering
        p._nuc_offset_frac = self._nuc_offset_frac
        p._nuc_offset_angle = self._nuc_offset_angle
        p._nuc_aspect = self._nuc_aspect
        p._nuc_orient = self._nuc_orient
        return p

    # ---- Full tissue rendering ----

    def _invalidate_render_cache(self) -> None:
        """Null the cached per-channel renders so the next snap rebuilds.

        Called by ``SimulationBridge.update_state`` when the Modality
        device label changes — voronoi-family backends pre-render at
        sim init / step time, so a modality switch needs to discard the
        cache or the agent sees a stale frame from the prior modality.
        """
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._bf_clean = None
        self._nuc_clean = None
        self._mem_clean = None

    def _apply_voronoi_pipeline(self, pipe, img, wavelength_nm: float = 0,
                                 mode: int = 0):
        """Apply ``pipe.apply()`` with the active modality profile knobs
        baked in. Mirrors ``SimBase._apply_pipeline`` but for the
        cached-render call sites in ``_render_full_tissue`` /
        ``_render_*_full``. Returns a possibly-modified image; if the
        active modality's ``channels_allowed`` excludes this mode's
        Filter Wheel label, returns a zero array (channel lockout)."""
        modality = self._active_modality_profile()
        # Channel lockout
        if modality.get("channels_allowed") is not None:
            fw = (self.state_devices.get("Filter Wheel")
                  if hasattr(self, "state_devices") else None)
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                import numpy as np
                return np.zeros_like(img)
        # AO: build axis-distinguishable per-axis PSF parameters.
        # Identity (flat / no DM) yields psf_params=None → unchanged.
        zernike = self._active_zernike_coeffs()
        modality_mult = modality.get("psf_sigma_mult", 1.0)
        # STED depletion narrowing — composes with modality multiplier.
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import (
                sted_psf_sigma_mult)
            modality_mult = modality_mult * sted_psf_sigma_mult(sted_sat)
        base_sigma = pipe.psf_sigma * modality_mult
        psf_params = None
        if any(abs(c) > 1e-9 for c in zernike):
            from virtual_microscope.pipeline.optical_pipeline import (
                zernike_to_psf_params)
            psf_params = zernike_to_psf_params(zernike, base_sigma)

        saved_psf = pipe.psf_sigma
        saved_bleach = pipe.photobleach_rate
        try:
            pipe.psf_sigma = base_sigma
            pipe.photobleach_rate = saved_bleach * modality.get(
                "bleach_rate_mult", 1.0)
            return pipe.apply(img, wavelength_nm=wavelength_nm,
                              psf_params=psf_params)
        finally:
            pipe.psf_sigma = saved_psf
            pipe.photobleach_rate = saved_bleach

    def _render_full_tissue(self):
        """Pre-render full tissue images for all 3 modes.

        In live_pipeline mode, stores clean (pre-pipeline) versions and applies
        pipeline dynamically during snap_frame() for photobleaching support.
        """
        if self.live_pipeline:
            # Render without pipeline, store clean versions
            self._skip_pipeline = True
            self._bf_clean = self._render_bf_full()
            self._nuc_clean = self._render_nuc_full()
            self._mem_clean = self._render_mem_full()
            self._skip_pipeline = False
            # Apply spectral crosstalk to clean images
            self._apply_crosstalk_clean()
            # Apply static pipeline for initial display
            self._bf_full = self._apply_voronoi_pipeline(
                self._bf_pipeline, self._bf_clean.copy(), wavelength_nm=0, mode=0)
            self._nuc_full = self._apply_voronoi_pipeline(
                self._nuc_pipeline, self._nuc_clean.copy(),
                wavelength_nm=self.nuc_wavelength, mode=1)
            self._mem_full = self._apply_voronoi_pipeline(
                self._mem_pipeline, self._mem_clean.copy(),
                wavelength_nm=self.mem_wavelength, mode=2)
        else:
            # BF renders with its pipeline (no crosstalk applies to BF)
            self._bf_full = self._render_bf_full()
            bleed_on = getattr(self, "_spectral_bleed_enabled", False)
            three_way = (
                bleed_on
                and getattr(self, "_bleed_three_way", False)
                and self._cyto_mode_id is not None
            )
            if self.crosstalk or bleed_on:
                # Render clean, apply crosstalk/bleed, then pipeline.
                self._skip_pipeline = True
                nuc_clean = self._render_nuc_full()
                mem_clean = self._render_mem_full()
                cyto_clean = self._render_cyto_full() if three_way else None
                self._skip_pipeline = False
                if bleed_on:
                    from virtual_microscope.pipeline.optical_pipeline import (
                        apply_spectral_bleed)
                    nuc_label = getattr(self, "_nuc_filter_label", None)
                    mem_label = getattr(self, "_mem_filter_label", None)
                    cyto_label = getattr(self, "_cyto_filter_label", None)
                    if three_way and nuc_label and mem_label and cyto_label:
                        nuc_orig = nuc_clean
                        mem_orig = mem_clean
                        cyto_orig = cyto_clean
                        nuc_clean = apply_spectral_bleed(
                            nuc_orig,
                            [(mem_orig, mem_label),
                             (cyto_orig, cyto_label)],
                            nuc_label)
                        mem_clean = apply_spectral_bleed(
                            mem_orig,
                            [(nuc_orig, nuc_label),
                             (cyto_orig, cyto_label)],
                            mem_label)
                        cyto_clean = apply_spectral_bleed(
                            cyto_orig,
                            [(nuc_orig, nuc_label),
                             (mem_orig, mem_label)],
                            cyto_label)
                    elif nuc_label and mem_label:
                        nuc_orig = nuc_clean
                        mem_orig = mem_clean
                        nuc_clean = apply_spectral_bleed(
                            nuc_orig, [(mem_orig, mem_label)], nuc_label)
                        mem_clean = apply_spectral_bleed(
                            mem_orig, [(nuc_orig, nuc_label)], mem_label)
                if self.crosstalk and not bleed_on:
                    nuc_clean, mem_clean = self._mix_crosstalk(
                        nuc_clean, mem_clean, self.crosstalk)
                self._nuc_full = self._apply_voronoi_pipeline(
                    self._nuc_pipeline, nuc_clean,
                    wavelength_nm=self.nuc_wavelength, mode=1)
                self._mem_full = self._apply_voronoi_pipeline(
                    self._mem_pipeline, mem_clean,
                    wavelength_nm=self.mem_wavelength, mode=2)
                if three_way and cyto_clean is not None:
                    # Match _render_cyto_full's default — no
                    # wavelength_nm — so the bleed-path output stays
                    # byte-equivalent to the standard render path
                    # when leak is ~0.
                    cyto_full = self._nuc_pipeline.apply(cyto_clean)
                    self._extra_channels[self._cyto_mode_id]["image"] = (
                        cyto_full)
                    self._cyto_clean = cyto_clean
                self._nuc_clean = nuc_clean
                self._mem_clean = mem_clean
            else:
                # Standard path: render with pipeline baked in
                self._nuc_full = self._render_nuc_full()
                self._mem_full = self._render_mem_full()

    def _apply_crosstalk_clean(self):
        """Apply spectral crosstalk to clean (pre-pipeline) images.

        Two paths:
          1. Registry-derived (Lambert 2019 / Jameson 2017) — fires
             when ``enable_spectral_bleed(nuc_label, mem_label)`` was
             called. Computes leak coefficients via
             ``bleed_coefficient`` from the Fluorophore registry and
             uses ``apply_spectral_bleed`` to compose the mixed
             clean images.
          2. Legacy hand-keyed — fires when the registry path is OFF
             but ``self.crosstalk`` dict is set. Preserves the
             original ``_mix_crosstalk(nuc_to_mem, mem_to_nuc)``
             behavior for back-compat.

        Both paths write to ``self._nuc_clean`` / ``self._mem_clean``
        so downstream pipeline application sees the mixed signal.
        """
        if self._nuc_clean is None or self._mem_clean is None:
            return
        if getattr(self, "_spectral_bleed_enabled", False):
            from virtual_microscope.pipeline.optical_pipeline import (
                apply_spectral_bleed)
            nuc_label = getattr(self, "_nuc_filter_label", None)
            mem_label = getattr(self, "_mem_filter_label", None)
            if nuc_label and mem_label:
                # Save originals — apply_spectral_bleed needs the
                # CLEAN donor (not the post-mix observer) for both
                # composition passes.
                nuc_orig = self._nuc_clean
                mem_orig = self._mem_clean
                self._nuc_clean = apply_spectral_bleed(
                    nuc_orig, [(mem_orig, mem_label)], nuc_label)
                self._mem_clean = apply_spectral_bleed(
                    mem_orig, [(nuc_orig, nuc_label)], mem_label)
                return
        if self.crosstalk:
            self._nuc_clean, self._mem_clean = self._mix_crosstalk(
                self._nuc_clean, self._mem_clean, self.crosstalk)

    def enable_spectral_bleed(self, nuc_label: str, mem_label: str,
                              cyto_label: str | None = None) -> None:
        """Enable registry-derived spectral bleed-through between nuc + mem
        (and optionally cytoplasm as a 3rd fluorescence channel).

        Replaces the hand-keyed ``self.crosstalk`` dict with leak
        coefficients computed from the Fluorophore registry (Lambert
        2019 / Jameson 2017 spectral overlap). Backends opt in by
        passing the canonical Filter Wheel labels for nuc and mem
        (e.g. "TagGFP2(483/506)" + "mScarlet3(569/582)") — close
        em-pairs (TagGFP2 ↔ obeYFP) leak ~0.6, distant pairs
        (mScarlet3 ↔ SCFP2) leak ~3e-5.

        ``cyto_label`` (optional) promotes the cytoplasm channel
        (registered via ``enable_cytoplasm_channel``) to a first-class
        bleed donor/observer. Each of the three channels then receives
        leak from the OTHER TWO, producing a 3×3 leak matrix the agent
        can invert for unmixing. Order doesn't matter: call
        enable_cytoplasm_channel before OR after this method.

        Identity-default at the backend level: backends that don't
        call this method see no behaviour change. The legacy
        ``self.crosstalk`` dict path is preserved for back-compat.
        """
        self._nuc_filter_label = nuc_label
        self._mem_filter_label = mem_label
        self._cyto_filter_label = cyto_label
        self._bleed_three_way = bool(cyto_label)
        self._spectral_bleed_enabled = True
        # Force render-cache + clean-cache rebuild on next snap so the
        # bleed pass takes effect immediately. Clean caches are mixed
        # in-place by _apply_crosstalk_clean, so re-mixing on top of
        # already-mixed cleans would compound — invalidating both
        # forces _render_full_tissue to re-render fresh cleans first,
        # then apply the bleed pass once.
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._bf_clean = None
        self._nuc_clean = None
        self._mem_clean = None
        self._cyto_clean = None

    @staticmethod
    def _mix_crosstalk(nuc_img: np.ndarray, mem_img: np.ndarray,
                       crosstalk: dict = None) -> tuple:
        """Mix spectral crosstalk between nucleus and membrane channels.

        Args:
            nuc_img: Clean nucleus channel image
            mem_img: Clean membrane channel image
            crosstalk: Dict with keys nuc_to_mem, mem_to_nuc (fractions 0-1)

        Returns:
            (nuc_with_crosstalk, mem_with_crosstalk)
        """
        if crosstalk is None:
            return nuc_img, mem_img

        nuc_f = nuc_img.astype(np.float32)
        mem_f = mem_img.astype(np.float32)

        nuc_leak = crosstalk.get("nuc_to_mem", 0)
        mem_leak = crosstalk.get("mem_to_nuc", 0)

        # Apply crosstalk: each channel gets a fraction of the other
        new_nuc = nuc_f + mem_f * mem_leak
        new_mem = mem_f + nuc_f * nuc_leak

        return (np.clip(new_nuc, 0, 255).astype(np.uint8),
                np.clip(new_mem, 0, 255).astype(np.uint8))

    def _get_apoptosis_stage(self, i: int) -> int:
        """Get apoptosis stage for cell i (0 if no apoptosis tracking)."""
        apo = getattr(self, 'apoptosis_stage', None)
        if apo is not None and i < len(apo):
            return int(apo[i])
        return 0

    def _render_bf_full(self) -> np.ndarray:
        """Render full brightfield/phase-contrast image at internal resolution."""
        s = self.internal_scale
        lt = max(1, s // 2)
        img = np.full((self._ih, self._iw, 3), 128, dtype=np.uint8)
        renderable = getattr(self, '_renderable', None)

        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            stage = self._get_apoptosis_stage(i)
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            gray = int(self.cell_gray[i])
            if stage >= 2:
                gray = min(128, gray + 15 * stage)
            cv2.fillPoly(img, [pts], (gray, gray, gray))

            if stage >= 3:
                cx, cy = self._s(self.cell_centroids[i][0]), self._s(self.cell_centroids[i][1])
                cell_r = max(8 * s, self._s(self.nucleus_radii[i] * 2.5))
                cv2.fillPoly(img, [pts], (128, 128, 128))
                cv2.circle(img, (cx, cy), cell_r,
                           (gray, gray, gray), -1, cv2.LINE_AA)

        # Phase-contrast halo on cell periphery (Becke line). Real phase
        # contrast images show pronounced bright rings — bumped from
        # halo_val=155 to 195 so the contrast against the 128 background
        # is genuinely visible.
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            stage = self._get_apoptosis_stage(i)
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            halo_val = 195 + min(30, 10 * stage)
            if stage >= 3:
                cx, cy = self._s(self.cell_centroids[i][0]), self._s(self.cell_centroids[i][1])
                cell_r = max(8 * s, self._s(self.nucleus_radii[i] * 2.5))
                cv2.circle(img, (cx, cy), cell_r + 2 * s,
                           (halo_val, halo_val, halo_val), max(4, 4 * lt), cv2.LINE_AA)
            else:
                cv2.polylines(img, [pts], True, (halo_val, halo_val, halo_val),
                              thickness=max(4, 4 * lt), lineType=cv2.LINE_AA)

        # Junctions
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            stage = self._get_apoptosis_stage(i)
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            if stage >= 3:
                cx, cy = self._s(self.cell_centroids[i][0]), self._s(self.cell_centroids[i][1])
                cell_r = max(8 * s, self._s(self.nucleus_radii[i] * 2.5))
                cv2.circle(img, (cx, cy), cell_r,
                           (40, 40, 40), max(2, lt), cv2.LINE_AA)
            else:
                cv2.polylines(img, [pts], True, (40, 40, 40), thickness=max(2, lt),
                              lineType=cv2.LINE_AA)

        # Nuclei (ellipsoidal, offset from centroid)
        for i in range(self.n_cells):
            if renderable is not None and not renderable[i]:
                continue
            ncx, ncy = self._nuc_center(i)
            if 0 <= ncx < self.width and 0 <= ncy < self.height:
                # Bright phase-contrast ring around the dense nucleus
                # (Becke line — characteristic of phase optics).
                r = max(3 * s, self._s(self.nucleus_radii[i]))
                ix, iy = self._s(ncx), self._s(ncy)
                cv2.circle(img, (ix, iy), int(r + 1.5 * s),
                           (185, 185, 185), max(2, lt), cv2.LINE_AA)
                self._draw_nucleus(img, i, (60, 60, 60), -1)
                # Brighter inner region
                inner_r = max(1, r // 2)
                cv2.circle(img, (ix, iy), inner_r, (50, 50, 50), -1, cv2.LINE_AA)

        # Wound debris (BF: small dark fragments)
        self._draw_wound_debris(img, channel="bf")

        if not self._skip_pipeline:
            img = self._apply_voronoi_pipeline(
                self._bf_pipeline, img, wavelength_nm=0, mode=0)
        return img

    def _draw_wound_debris(self, img, channel: str):
        """Draw shed cellular fragments inside the wound mask.

        Real scratch wounds leave membrane bits / nuclear chromatin /
        organelle debris in the gap. ``_wound_debris`` is populated by
        ``create_wound``; rendered as small dim spots whose appearance
        depends on the channel:
          - "bf"        — dark spots against the cytoplasm grey
          - "nuc"       — faint signal (nuclear material leaks)
          - "mem"       — small membrane fragments
        """
        debris = getattr(self, "_wound_debris", None)
        if not debris:
            return
        s = self.internal_scale
        for ox, oy, r_world, bright in debris:
            ix, iy = self._s(ox), self._s(oy)
            ir = max(1, int(r_world * s))
            if 0 <= ix < self._iw and 0 <= iy < self._ih:
                if channel == "bf":
                    val = int(60 + 40 * (1 - bright))   # dark, 60–100
                elif channel == "nuc":
                    val = int(bright * 90)              # dim ~20–50
                else:  # mem
                    val = int(bright * 110)             # dim ~25–60
                cv2.circle(img, (ix, iy), ir,
                           (val, val, val), -1, cv2.LINE_AA)

    def _render_nuc_full(self) -> np.ndarray:
        """Render full nuclear fluorescence image at internal resolution."""
        s = self.internal_scale
        img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)

        renderable = getattr(self, '_renderable', None)

        if self.textured_nuclei:
            # Textured nuclei renders into img using sim coordinates
            # Pass scaled coordinates via a proxy
            render_textured_nuclei(
                img, self._make_scaled_proxy(),
                positive=self.has_nucleus_marker,
                intensities=self.nucleus_intensity,
                rng=np.random.default_rng(self.seed + 5000),
                renderable=renderable,
            )
        else:
            for i, poly in enumerate(self.render_polygons[: self.n_cells]):
                if len(poly) < 3 or (renderable is not None and not renderable[i]):
                    continue
                pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
                auto_level = int(self.rng.uniform(5, 12))
                cv2.fillPoly(img, [pts], (auto_level, auto_level, auto_level))

            for i in range(self.n_cells):
                if renderable is not None and not renderable[i]:
                    continue
                if not self.has_nucleus_marker[i]:
                    continue
                ncx, ncy = self._nuc_center(i)
                if 0 <= ncx < self.width and 0 <= ncy < self.height:
                    intensity = int(self.nucleus_intensity[i] * 200)
                    self._draw_nucleus(img, i, (intensity, intensity, intensity), -1)
                    # Brighter inner region
                    r = max(3 * s, self._s(self.nucleus_radii[i]))
                    ix, iy = self._s(ncx), self._s(ncy)
                    bright = min(255, int(intensity * 1.2))
                    cv2.circle(img, (ix, iy), max(1, r // 2),
                               (bright, bright, bright), -1, cv2.LINE_AA)

        self._draw_wound_debris(img, channel="nuc")

        if not self._skip_pipeline:
            img = self._apply_voronoi_pipeline(
                self._nuc_pipeline, img,
                wavelength_nm=self.nuc_wavelength, mode=1)
        return img

    def _render_mem_full(self) -> np.ndarray:
        """Render full membrane fluorescence image at internal resolution.

        Membrane ridges are drawn as a thick base band (so the channel
        looks like CellMask / WGA fluorescence rather than a Voronoi
        vector diagram) and modest PSF blur from the optical pipeline
        rounds them off into a glow.

        Twin-stain mode override: render the SAME content as the nucleus
        channel, just routed through the membrane pipeline (mScarlet3
        wavelength). The two channels then show identical underlying
        positions and any apparent shift between them is pure chromatic
        aberration — the test substrate for ch605 colocalization.
        """
        if getattr(self, "twin_stain_mode", False):
            # Render nucleus content through the membrane pipeline so
            # the wavelength-dependent chromatic shift is the only
            # difference between the two channels' rendered positions.
            saved = self._skip_pipeline
            self._skip_pipeline = True
            base = self._render_nuc_full()
            self._skip_pipeline = saved
            if not self._skip_pipeline:
                base = self._mem_pipeline.apply(
                    base, wavelength_nm=self.mem_wavelength)
            return base

        s = self.internal_scale
        # Thicker than the original ``s // 2``: the prior thin lines made
        # the channel read as a vector polygon mesh.
        lt = max(2, s)
        img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)
        renderable = getattr(self, '_renderable', None)

        # Autofluorescence + cytoplasmic E-cadherin (ER/Golgi pool)
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            # Cells with membrane marker have faint cytoplasmic E-cadherin
            if self.has_membrane_marker[i]:
                auto_level = int(self.rng.uniform(10, 20))
            else:
                auto_level = int(self.rng.uniform(3, 8))
            cv2.fillPoly(img, [pts], (auto_level, auto_level, auto_level))

        # Base membrane signal
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or not self.has_membrane_marker[i]:
                continue
            if renderable is not None and not renderable[i]:
                continue
            stage = self._get_apoptosis_stage(i)
            intensity = int(self.membrane_intensity[i] * 140)
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)

            if stage >= 3:
                cx, cy = self.cell_centroids[i]
                bleb_r = max(8 * s, self._s(self.nucleus_radii[i] * 2.0))
                n_blebs = 5 + stage * 2
                bleb_intensity = max(30, intensity // 2)
                rng = np.random.default_rng(self.seed + i * 1000 + stage)
                for _ in range(n_blebs):
                    angle = rng.uniform(0, 2 * np.pi)
                    dist = rng.uniform(bleb_r * 0.5, bleb_r * 1.3)
                    bx = int(self._sf(cx) + np.cos(angle) * dist)
                    by = int(self._sf(cy) + np.sin(angle) * dist)
                    br = rng.integers(2, 5) * s
                    if 0 <= bx < self._iw and 0 <= by < self._ih:
                        cv2.circle(img, (bx, by), br,
                                   (bleb_intensity, bleb_intensity, bleb_intensity),
                                   lt, cv2.LINE_AA)
            elif stage >= 2:
                dim_intensity = max(20, intensity // 2)
                cv2.polylines(img, [pts], True,
                              (dim_intensity, dim_intensity, dim_intensity),
                              thickness=max(2, lt), lineType=cv2.LINE_AA)
            else:
                cv2.polylines(img, [pts], True,
                              (intensity, intensity, intensity),
                              thickness=max(2, lt), lineType=cv2.LINE_AA)

        # Tricellular junction vertices
        tricell_vertices = set()
        junction_gap = getattr(self, 'junction_gap_radius', 0)
        if junction_gap > 0:
            vert_degree = {}
            n = self.n_cells
            for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
                if p1 >= n or p2 >= n:
                    continue
                vert_indices = self.vor.ridge_vertices[ridge_idx]
                if -1 in vert_indices:
                    continue
                for vi in vert_indices:
                    vert_degree[vi] = vert_degree.get(vi, 0) + 1
            tricell_vertices = {vi for vi, deg in vert_degree.items() if deg >= 3}

        # Shared-boundary brightness with per-ridge width variability
        ridge_rng = np.random.default_rng(self.seed + 7777)
        n = self.n_cells
        for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
            if p1 >= n or p2 >= n:
                continue
            if not (self.has_membrane_marker[p1] and self.has_membrane_marker[p2]):
                continue
            p1_ok = renderable is None or renderable[p1]
            p2_ok = renderable is None or renderable[p2]
            if not p1_ok and not p2_ok:
                continue  # Both ghost: skip
            # wound_edge = exactly one side is a ghost (alive↔ghost boundary)
            wound_edge = p1_ok != p2_ok
            alive_idx = p1 if p1_ok else p2
            if self._get_apoptosis_stage(alive_idx) >= 2:
                continue
            vert_indices = self.vor.ridge_vertices[ridge_idx]
            if -1 in vert_indices:
                continue
            v1 = self.vor.vertices[vert_indices[0]].copy()
            v2 = self.vor.vertices[vert_indices[1]].copy()
            v1 = np.clip(v1, [0, 0], [self.width - 1, self.height - 1])
            v2 = np.clip(v2, [0, 0], [self.width - 1, self.height - 1])

            if not wound_edge and junction_gap > 0:
                direction = v2 - v1
                length = np.linalg.norm(direction)
                if length > 0:
                    unit = direction / length
                    if vert_indices[0] in tricell_vertices:
                        v1 = v1 + unit * min(junction_gap, length * 0.4)
                    if vert_indices[1] in tricell_vertices:
                        v2 = v2 - unit * min(junction_gap, length * 0.4)

            avg_int = self.membrane_intensity[alive_idx] if wound_edge else \
                (self.membrane_intensity[p1] + self.membrane_intensity[p2]) / 2
            # Per-ridge intensity variation (mechanical heterogeneity)
            int_var = ridge_rng.uniform(0.8, 1.2)
            bright = min(255, int(avg_int * 220 * int_var))
            if wound_edge:
                # Wound edge: bright lamellipodia-like leading edge (60% intensity,
                # thicker than normal junctions to be visible in wound zone)
                bright = int(bright * 0.60)
                ridge_thick = max(3, int(lt * 1.5))
            else:
                # Per-ridge thickness variation
                ridge_thick = max(2, int(lt * ridge_rng.uniform(0.7, 1.5)))
            pt1 = (self._s(v1[0]), self._s(v1[1]))
            pt2 = (self._s(v2[0]), self._s(v2[1]))
            cv2.line(img, pt1, pt2, (bright, bright, bright),
                     thickness=ridge_thick, lineType=cv2.LINE_AA)

        # Erase at tricellular junctions (gap mode)
        if junction_gap > 0 and tricell_vertices:
            gap_s = junction_gap * s
            for vi in tricell_vertices:
                vx, vy = self.vor.vertices[vi]
                vx_i = self._s(np.clip(vx, 0, self.width - 1))
                vy_i = self._s(np.clip(vy, 0, self.height - 1))
                cv2.circle(img, (vx_i, vy_i), int(gap_s),
                           (5, 5, 5), -1, cv2.LINE_AA)

        # Tricellular vertex brightening — cadherin clusters are larger
        # at 3-way junctions, creating bright spots (real E-cadherin feature)
        if junction_gap <= 0:
            # Identify tricellular vertices if not already done
            if not tricell_vertices:
                vert_degree = {}
                nn = self.n_cells
                for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
                    if p1 >= nn or p2 >= nn:
                        continue
                    vert_indices = self.vor.ridge_vertices[ridge_idx]
                    if -1 in vert_indices:
                        continue
                    for vi in vert_indices:
                        vert_degree[vi] = vert_degree.get(vi, 0) + 1
                tricell_vertices = {vi for vi, deg in vert_degree.items()
                                    if deg >= 3}
            # Draw modest bright spots at vertices. Real cadherin/ZO-1
            # clustering at tricellular junctions runs ~1.3-1.5x the
            # lateral-membrane intensity, NOT the 2-3x readout the old
            # 220 produced (LUT max with lateral~80-150 was reading
            # as discrete dots rather than gradients along the
            # membrane). 160 sits in the right ratio relative to a
            # typical lateral-membrane brightness while still drawing
            # the eye to junctions.
            vertex_r = max(2, int(lt * 1.5))
            for vi in tricell_vertices:
                vx, vy = self.vor.vertices[vi]
                if 0 <= vx < self.width and 0 <= vy < self.height:
                    vx_i = self._s(vx)
                    vy_i = self._s(vy)
                    cv2.circle(img, (vx_i, vy_i), vertex_r,
                               (160, 160, 160), -1, cv2.LINE_AA)

        self._draw_wound_debris(img, channel="mem")

        if not self._skip_pipeline:
            img = self._apply_voronoi_pipeline(
                self._mem_pipeline, img,
                wavelength_nm=self.mem_wavelength, mode=2)
        return img

    def _render_cyto_full(self) -> np.ndarray:
        """Render cytoplasm fluorescence channel at internal resolution."""
        s = self.internal_scale
        img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)

        renderable = getattr(self, '_renderable', None)
        for i, poly in enumerate(self.render_polygons[:self.n_cells]):
            if len(poly) < 3 or not self.has_cytoplasm_marker[i]:
                continue
            if renderable is not None and not renderable[i]:
                continue
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            intensity = int(self.cytoplasm_intensity[i] * 180)
            cv2.fillPoly(img, [pts], (intensity, intensity, intensity))
            ncx, ncy = self._nuc_center(i)
            if 0 <= ncx < self.width and 0 <= ncy < self.height:
                nuc_val = max(0, int(intensity * 0.15))
                self._draw_nucleus(img, i, (nuc_val, nuc_val, nuc_val), -1)

        if not self._skip_pipeline:
            img = self._nuc_pipeline.apply(img)
        return img

    def _render_dic_full(self, shear_angle: float = 0.785) -> np.ndarray:
        """Render DIC image at internal resolution."""
        s = self.internal_scale
        opl = np.full((self._ih, self._iw), 0.0, dtype=np.float32)
        renderable = getattr(self, '_renderable', None)
        for i, poly in enumerate(self.render_polygons[:self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            cell_opl = float(self.cell_gray[i]) / 255.0 * 0.5 + 0.3
            mask = np.zeros((self._ih, self._iw), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            opl[mask > 0] = cell_opl

        for i in range(self.n_cells):
            if renderable is not None and not renderable[i]:
                continue
            ncx, ncy = self._nuc_center(i)
            r = max(3 * s, self._s(self.nucleus_radii[i]))
            ix, iy = self._s(ncx), self._s(ncy)
            if 0 <= ncx < self.width and 0 <= ncy < self.height:
                mask = np.zeros((self._ih, self._iw), dtype=np.uint8)
                asp = self._nuc_aspect[i]
                angle_deg = np.degrees(self._nuc_orient[i])
                axes = (int(round(r * asp)), r)
                cv2.ellipse(mask, (ix, iy), axes, angle_deg, 0, 360, 255, -1)
                opl[mask > 0] = 0.8

        k = max(3, 5 * s) | 1  # ensure odd kernel
        opl = cv2.GaussianBlur(opl, (k, k), 1.0 * s)

        dx = cv2.Sobel(opl, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(opl, cv2.CV_32F, 0, 1, ksize=3)
        dic = dx * np.cos(shear_angle) + dy * np.sin(shear_angle)

        dic_img = (128 + dic * 350).clip(0, 255).astype(np.uint8)
        dic_bgr = cv2.merge([dic_img, dic_img, dic_img])

        if not self._skip_pipeline:
            dic_bgr = self._bf_pipeline.apply(dic_bgr)
        return dic_bgr

    def enable_dic_channel(self, core=None, shear_angle: float = 0.785):
        """Render and register DIC as an extra channel.

        Returns the mode_id assigned to this channel.
        """
        dic_img = self._render_dic_full(shear_angle)
        mode_id = self.add_channel(
            "dic", dic_img,
            filter_label="Electra1(402/454)", led_label="BLUE",
        )
        if core is not None:
            core.defineConfig("Channel", "dic-channel",
                              "LED", "Label", "BLUE")
            core.defineConfig("Channel", "dic-channel",
                              "Filter Wheel", "Label", "Electra1(402/454)")
        return mode_id

    def enable_cytoplasm_channel(self, core=None,
                                 filter_label: str = "TagGFP2(483/506)",
                                 led_label: str = "GREEN",
                                 wavelength_nm: int = 488):
        """Render and register cytoplasm as an extra channel.

        Call after setting has_cytoplasm_marker and cytoplasm_intensity.
        Optionally pass a core object to register the Channel config.

        ``filter_label`` is the canonical Filter Wheel label used both
        for the Channel config AND as the cytoplasm donor/observer
        label when 3-way spectral bleed is enabled (see
        ``enable_spectral_bleed(cyto_label=...)``).

        Returns the mode_id assigned to this channel.
        """
        cyto_img = self._render_cyto_full()
        mode_id = self.add_channel(
            "cytoplasm", cyto_img,
            filter_label=filter_label, led_label=led_label,
        )
        self._cyto_mode_id = mode_id
        self._cyto_wavelength = wavelength_nm
        if core is not None:
            core.defineConfig("Channel", "cytoplasm-channel",
                              "LED", "Label", led_label)
            core.defineConfig("Channel", "cytoplasm-channel",
                              "Filter Wheel", "Label", filter_label)
        # If 3-way bleed was enabled BEFORE the cytoplasm channel was
        # registered, invalidate caches so the next snap composes the
        # cytoplasm donor into the leak pass.
        if (getattr(self, "_bleed_three_way", False)
                and getattr(self, "_spectral_bleed_enabled", False)):
            self._nuc_full = None
            self._mem_full = None
            self._nuc_clean = None
            self._mem_clean = None
            self._cyto_clean = None
        return mode_id

    def _render_translocation_full(self) -> np.ndarray:
        """Render GFP translocation reporter at internal resolution.

        Shows a protein (e.g. NF-kB-GFP) distributed between nucleus and
        cytoplasm. Nuclear fraction is controlled by _transloc_nuc_fraction.
        """
        s = self.internal_scale
        img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)
        renderable = getattr(self, '_renderable', None)
        nuc_frac = getattr(self, '_transloc_nuc_fraction', None)
        total = getattr(self, '_transloc_total_reporter', None)
        if nuc_frac is None or total is None:
            return img

        # Cytoplasmic GFP: fill cell polygon with (1 - nuc_fraction) * total
        for i, poly in enumerate(self.render_polygons[:self.n_cells]):
            if len(poly) < 3:
                continue
            if renderable is not None and not renderable[i]:
                continue
            cyto_signal = (1.0 - nuc_frac[i]) * total[i]
            intensity = int(cyto_signal * 120)
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(img, [pts], (intensity, intensity, intensity))

        # Nuclear GFP: bright nuclei where nuc_fraction is high
        for i in range(self.n_cells):
            if renderable is not None and not renderable[i]:
                continue
            ncx, ncy = self._nuc_center(i)
            if not (0 <= ncx < self.width and 0 <= ncy < self.height):
                continue
            nuc_signal = nuc_frac[i] * total[i]
            intensity = int(nuc_signal * 200)
            self._draw_nucleus(img, i, (intensity, intensity, intensity), -1)

        if not self._skip_pipeline:
            img = self._nuc_pipeline.apply(img, wavelength_nm=488)
        return img

    # ---- SimulationBridge-compatible interface ----

    def _render_for_mode(self, mode):
        """Render full-resolution image for the given channel mode.

        Handles both live_pipeline mode (re-apply per-channel pipeline with
        bleaching on clean images) and static mode (return pre-rendered images,
        with Z-layer compositing for nucleus channel when enabled).
        """
        exposure = getattr(self, '_current_exposure', 50.0)
        if self.live_pipeline and self._bf_clean is not None:
            # Live pipeline: re-apply per-channel pipeline with bleaching
            pipelines = {0: self._bf_pipeline, 1: self._nuc_pipeline, 2: self._mem_pipeline}
            cleans = {0: self._bf_clean, 1: self._nuc_clean, 2: self._mem_clean}
            wavelengths = {0: 0, 1: self.nuc_wavelength, 2: self.mem_wavelength}
            if mode in pipelines and mode in cleans:
                return pipelines[mode].apply_with_bleach(
                    cleans[mode].copy(), exposure_ms=exposure,
                    wavelength_nm=wavelengths.get(mode, 0))
            elif mode in self._extra_channels:
                return self._extra_channels[mode]["image"]
            return self._bf_pipeline.apply_with_bleach(
                self._bf_clean.copy(), exposure_ms=exposure)
        else:
            # Static mode (default): use pre-rendered images.
            # Lazy rebuild on cache miss — invalidations from
            # _invalidate_render_cache (Modality switch) leave the
            # caches None; rebuild here on the next snap.
            if self._bf_full is None or self._nuc_full is None or self._mem_full is None:
                self._render_full_tissue()
            if mode == 0:
                return self._bf_full
            elif mode == 1:
                if self._nuc_z_layers is not None:
                    return self._composite_z_nuc()
                return self._nuc_full
            elif mode == 2:
                return self._mem_full
            elif mode in self._extra_channels:
                return self._extra_channels[mode]["image"]
            return self._bf_full

    def _crop_fov(self, full):
        """Apply stage drift before cropping FOV."""
        if self.stage_drift_rate > 0 or self.stage_drift_noise > 0:
            self._apply_stage_drift()
        return super()._crop_fov(full)

    def _apply_stage_drift(self):
        """Accumulate stage drift — called once per snap_frame().

        Combines linear drift (constant direction) with random walk noise.
        The drift is applied to the viewport extraction, not to camera_offset
        itself, so the agent can still read the "commanded" position correctly.
        """
        # Linear drift component
        if self.stage_drift_rate > 0:
            dx = self.stage_drift_rate * np.cos(self.stage_drift_angle)
            dy = self.stage_drift_rate * np.sin(self.stage_drift_angle)
            self._drift_accumulator[0] += dx
            self._drift_accumulator[1] += dy

        # Random walk component
        if self.stage_drift_noise > 0:
            self._drift_accumulator += self._drift_rng.normal(
                0, self.stage_drift_noise, 2)

    def get_stage_drift(self) -> tuple:
        """Return current accumulated stage drift (dx, dy) in pixels."""
        return (round(float(self._drift_accumulator[0]), 2),
                round(float(self._drift_accumulator[1]), 2))

    def reset_stage_drift(self):
        """Reset accumulated drift to zero."""
        self._drift_accumulator[:] = 0.0

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply defocus blur based on distance from focal plane to tissue."""
        # Skip for nucleus channel when Z-stack layers handle defocus
        if self.mode == 1 and self._nuc_z_layers is not None:
            return img
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof / 2.0
        if dz <= half_dof:
            return img  # within depth of field — sharp
        # Defocus amount in µm beyond DOF boundary
        defocus_um = dz - half_dof
        blur_scale = self._blur_scale_table.get(self.current_objectiv, 0.5)
        sigma = defocus_um * blur_scale
        if sigma < 0.3:
            return img
        # Cap sigma to avoid extreme blur (max ~30px)
        sigma = min(sigma, 30.0)
        blurred = cv2.GaussianBlur(img, (0, 0), sigma)
        # Fade toward background as defocus increases (opacity drop)
        # At 3x DOF defocus, opacity → ~0.3
        opacity = max(0.2, 1.0 / (1.0 + 0.3 * (defocus_um / max(0.5, self._dof))))
        if opacity < 0.99:
            bg_val = 20 if self.mode == 0 else 0
            bg = np.full_like(blurred, bg_val)
            blurred = cv2.addWeighted(blurred, opacity, bg, 1.0 - opacity, 0)
        return blurred

    # ---- Z-stack rendering ----

    def enable_z_stack(self, z_range: float = 6.0, n_layers: int = 7):
        """Enable per-cell Z-depth for nucleus channel.

        Assigns each cell nucleus a random Z position spanning ±z_range/2
        around tissue_z.  Nuclei are binned into *n_layers* discrete Z-layers
        and pre-rendered separately.  At snap time the layers are composited
        with per-layer defocus, so scanning through Z shows different nuclei
        coming in and out of focus.

        Args:
            z_range: Total depth range in µm (e.g. 6.0 means ±3 µm).
            n_layers: Number of discrete Z-layers (odd recommended).
        """
        z_lo = self.tissue_z - z_range / 2.0
        z_hi = self.tissue_z + z_range / 2.0
        self.nucleus_z = self.rng.uniform(z_lo, z_hi, self.n_cells)
        self._z_layer_positions = np.linspace(z_lo, z_hi, n_layers)
        # Assign each cell to its nearest layer
        self._cell_z_layer = np.argmin(
            np.abs(self.nucleus_z[:, None] - self._z_layer_positions[None, :]),
            axis=1,
        )
        self._render_z_layers()

    def _render_z_layers(self):
        """Pre-render nucleus images per Z-layer at internal resolution."""
        s = self.internal_scale
        self._nuc_z_layers = {}
        renderable = getattr(self, "_renderable", None)
        for layer_idx in range(len(self._z_layer_positions)):
            cells = np.where(self._cell_z_layer == layer_idx)[0]
            img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)
            for i in cells:
                if renderable is not None and not renderable[i]:
                    continue
                if not self.has_nucleus_marker[i]:
                    continue
                ncx, ncy = self._nuc_center(i)
                if 0 <= ncx < self.width and 0 <= ncy < self.height:
                    val = int(self.nucleus_intensity[i] * 200)
                    self._draw_nucleus(img, i, (val, val, val), -1)
                    r = max(3 * s, self._s(self.nucleus_radii[i]))
                    ix, iy = self._s(ncx), self._s(ncy)
                    bright = min(255, int(val * 1.2))
                    cv2.circle(img, (ix, iy), max(1, r // 2),
                               (bright, bright, bright), -1, cv2.LINE_AA)
            self._nuc_z_layers[layer_idx] = img

    def _composite_z_nuc(self) -> np.ndarray:
        """Composite pre-rendered nucleus Z-layers with per-layer defocus."""
        h, w = self._ih, self._iw
        composite = np.zeros((h, w, 3), dtype=np.float32)
        half_dof = self._dof / 2.0
        blur_scale = self._blur_scale_table.get(self.current_objectiv, 0.5)

        for layer_idx, z in enumerate(self._z_layer_positions):
            layer = self._nuc_z_layers[layer_idx]
            if layer.max() == 0:
                continue  # empty layer
            dz = abs(self.focal_plane - z)
            if dz <= half_dof:
                # In focus
                composite += layer.astype(np.float32)
            else:
                defocus_um = dz - half_dof
                sigma = min(defocus_um * blur_scale, 30.0)
                opacity = max(0.15, 1.0 / (1.0 + 0.3 * (defocus_um / max(0.5, self._dof))))
                if sigma >= 0.3:
                    blurred = cv2.GaussianBlur(layer, (0, 0), sigma)
                else:
                    blurred = layer
                composite += blurred.astype(np.float32) * opacity

        return np.clip(composite, 0, 255).astype(np.uint8)

    def _get_pad_bg(self) -> int:
        """VoronoiSim uses darker BF background for padding."""
        return 20 if self.mode == 0 else 0

    def _init_numpy_arrays(self):
        """Initialize numpy arrays (compatibility stub)."""
        pass

    # ---- Renderer stub for set_objective calls ----

    class _RendererStub:
        def set_objective(self, obj, dof):
            pass

    @property
    def renderer(self):
        return self._RendererStub()

    # ---- Extra channel registration ----

    def add_channel(self, name: str, image: np.ndarray,
                    filter_label: str, led_label: str) -> int:
        """Register an extra fluorescence channel beyond BF/nucleus/membrane.

        Args:
            name: Channel name (e.g., "Ki67", "phalloidin")
            image: Pre-rendered full-tissue image (HxWx3, uint8)
            filter_label: Filter Wheel label for this channel
            led_label: LED label for this channel

        Returns:
            Mode ID assigned to this channel
        """
        mode_id = self._next_mode
        self._extra_channels[mode_id] = {
            "name": name,
            "image": image,
            "filter": filter_label,
            "led": led_label,
        }
        self._next_mode += 1
        return mode_id

    # ---- Marker configuration ----

    def set_marker_pattern(
        self,
        nucleus_positive_indices: list | None = None,
        membrane_positive_indices: list | None = None,
    ):
        """Configure which cells express each marker, then re-render."""
        if nucleus_positive_indices is not None:
            self.has_nucleus_marker[:] = False
            self.has_nucleus_marker[nucleus_positive_indices] = True
        if membrane_positive_indices is not None:
            self.has_membrane_marker[:] = False
            self.has_membrane_marker[membrane_positive_indices] = True
        self._render_full_tissue()

    def apply_marker_config(self, config: dict, rng=None):
        """Apply data-driven marker configuration.

        Config format:
            {
                "nucleus": {
                    "fraction": 0.5,       # fraction of cells that are positive
                    "pattern": "random",   # "random", "left", "right", "gradient_x"
                    "intensity": {
                        "mode": "uniform", # "uniform", "bimodal", "gradient_x"
                        "range": [0.7, 1.0],          # for uniform
                        "bright_range": [0.85, 1.0],  # for bimodal
                        "dim_range": [0.4, 0.6],      # for bimodal
                        "bright_fraction": 0.5,        # for bimodal
                    }
                },
                "membrane": {
                    "fraction": 1.0,
                    "pattern": "all",
                    "intensity": {"mode": "uniform", "range": [0.6, 0.9]}
                }
            }
        """
        if rng is None:
            rng = self.rng

        for channel, key, marker_arr, intensity_arr in [
            ("nucleus", "nucleus", self.has_nucleus_marker, self.nucleus_intensity),
            ("membrane", "membrane", self.has_membrane_marker, self.membrane_intensity),
            ("cytoplasm", "cytoplasm", self.has_cytoplasm_marker, self.cytoplasm_intensity),
        ]:
            cfg = config.get(key)
            if cfg is None:
                continue

            frac = cfg.get("fraction", 1.0)
            pattern = cfg.get("pattern", "random")
            n_pos = int(self.n_cells * frac)

            # Handle zero-fraction case
            if n_pos <= 0:
                marker_arr[:] = False
                continue

            # Select positive cells based on pattern
            if pattern == "all" or frac >= 1.0:
                indices = list(range(self.n_cells))
            elif pattern == "random":
                indices = sorted(rng.choice(self.n_cells, n_pos, replace=False).tolist())
            elif pattern == "left":
                left = [i for i in range(self.n_cells)
                        if self.cell_centroids[i][0] < self.width / 2]
                indices = sorted(rng.choice(left, min(n_pos, len(left)), replace=False).tolist())
            elif pattern == "right":
                right = [i for i in range(self.n_cells)
                         if self.cell_centroids[i][0] >= self.width / 2]
                indices = sorted(rng.choice(right, min(n_pos, len(right)), replace=False).tolist())
            elif pattern == "gradient_x":
                # Probability increases left to right
                probs = np.array([self.cell_centroids[i][0] / self.width
                                  for i in range(self.n_cells)])
                probs /= probs.sum()
                indices = sorted(rng.choice(self.n_cells, n_pos, replace=False, p=probs).tolist())
            else:
                indices = sorted(rng.choice(self.n_cells, n_pos, replace=False).tolist())

            marker_arr[:] = False
            marker_arr[indices] = True

            # Set intensities
            icfg = cfg.get("intensity")
            if icfg is not None:
                mode = icfg.get("mode", "uniform")
                if mode == "uniform":
                    lo, hi = icfg.get("range", [0.6, 1.0])
                    intensity_arr[:] = rng.uniform(lo, hi, self.n_cells)
                elif mode == "bimodal":
                    bright_r = icfg.get("bright_range", [0.85, 1.0])
                    dim_r = icfg.get("dim_range", [0.4, 0.6])
                    bf = icfg.get("bright_fraction", 0.5)
                    n_bright = int(len(indices) * bf)
                    for j, idx in enumerate(indices):
                        if j < n_bright:
                            intensity_arr[idx] = rng.uniform(*bright_r)
                        else:
                            intensity_arr[idx] = rng.uniform(*dim_r)
                elif mode == "gradient_x":
                    lo, hi = icfg.get("range", [0.4, 1.0])
                    for idx in indices:
                        frac_x = self.cell_centroids[idx][0] / self.width
                        intensity_arr[idx] = lo + (hi - lo) * frac_x

        self._render_full_tissue()

    # ---- Metrics ----

    def get_confluency(self, region=None):
        """Compute fraction of area covered by renderable cells.

        Args:
            region: Optional (x1, y1, x2, y2) to measure within a sub-region.
                    Default: full world.

        Returns:
            float in [0, 1] — fraction of region covered by cells.
        """
        if region is None:
            x1, y1, x2, y2 = 0, 0, self.width, self.height
        else:
            x1, y1, x2, y2 = region

        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        renderable = getattr(self, '_renderable', None)
        for i, poly in enumerate(self.cell_polygons[:self.n_cells]):
            if len(poly) < 3:
                continue
            if renderable is not None and not renderable[i]:
                continue
            pts = poly.astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255)

        roi = mask[y1:y2, x1:x2]
        total_pixels = roi.size
        covered_pixels = (roi > 0).sum()
        return round(float(covered_pixels / max(1, total_pixels)), 4)

    # ---- Ground truth ----

    def get_ground_truth(self):
        """Return ground truth data including shape descriptors."""
        cells = []
        for i in range(self.n_cells):
            cx, cy = self.cell_centroids[i]
            poly = self.cell_polygons[i] if i < len(self.cell_polygons) else np.array([])

            # Shape descriptors
            perimeter = 0.0
            circularity = 0.0
            elongation = 1.0
            if len(poly) >= 3:
                # Perimeter
                diffs = np.diff(np.vstack([poly, poly[:1]]), axis=0)
                perimeter = float(np.sum(np.sqrt((diffs ** 2).sum(axis=1))))
                # Circularity = 4π·area / perimeter²
                area = self.cell_areas[i]
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                # Elongation from fitted ellipse (if enough points)
                if len(poly) >= 5:
                    pts_i32 = poly.astype(np.float32).reshape(-1, 1, 2)
                    (_, _), (w, h), _ = cv2.fitEllipse(pts_i32)
                    if min(w, h) > 0:
                        elongation = max(w, h) / min(w, h)

            cells.append({
                "idx": i,
                "centroid_x": round(float(cx), 1),
                "centroid_y": round(float(cy), 1),
                "area": round(float(self.cell_areas[i]), 1),
                "perimeter": round(perimeter, 1),
                "circularity": round(circularity, 3),
                "elongation": round(elongation, 2),
                "nucleus_radius": round(float(self.nucleus_radii[i]), 1),
                "has_nucleus_marker": bool(self.has_nucleus_marker[i]),
                "has_membrane_marker": bool(self.has_membrane_marker[i]),
            })

        return {
            "n_cells": self.n_cells,
            "cells": cells,
            "mean_area": round(float(self.cell_areas.mean()), 1),
            "n_nucleus_positive": int(self.has_nucleus_marker.sum()),
            "n_membrane_positive": int(self.has_membrane_marker.sum()),
        }
