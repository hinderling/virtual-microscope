"""
SpheroidSim — 3D tumor spheroid simulation backend.

Simulates a multicellular spheroid (tumor organoid) with concentric layers:
  - Proliferating rim (outer): high viability, bright calcein, GFP+
  - Quiescent mantle (middle): moderate viability, dimmer calcein, some GFP
  - Necrotic core (inner): dead cells, PI+ (propidium iodide), no GFP

The spheroid sits in a well/dish. The agent must navigate Z-planes to
understand the 3D structure, measure diameter, quantify viability gradients,
and determine the necrotic core size.

Channels:
  - mode 0 (brightfield): Phase contrast of spheroid cross-section
  - mode 1 (nucleus): Calcein-AM (live cells, green fluorescence)
  - mode 2 (membrane): Propidium iodide (dead cells, red fluorescence)

Z-stack capability:
  - Different Z-planes show different cross-sections of the sphere
  - Equatorial plane shows maximum diameter
  - Top/bottom planes show small cross-sections
  - Necrotic core only visible in equatorial slices

Usage:
    sim = SpheroidSim(radius=80, n_cells=2000, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class SpheroidSim(SimBase):
    """3D spheroid simulation with Z-stack support."""

    continuous = True

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(self, radius=80, n_cells=2000, necrotic_fraction=0.45,
                 quiescent_fraction=0.20, world_size=512, seed=42,
                 viewport_width=512, viewport_height=512,
                 internal_scale: int = 1):
        """
        Parameters:
            radius: spheroid radius in pixels (at 10x)
            n_cells: total number of cells in the spheroid
            necrotic_fraction: fraction of radius that is necrotic core
            quiescent_fraction: fraction of radius for quiescent mantle
            world_size: full image size
            seed: random seed
            internal_scale: render at NxN world resolution (4 = high-res)
        """
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,
                ("mRFP1-Q667(549/570)", "ORANGE"): 2,
            },
        )

        self.radius = radius
        self.n_cells = n_cells
        self.necrotic_fraction = necrotic_fraction
        self.quiescent_fraction = quiescent_fraction
        self._seed = seed

        # Override DOF table entry for 20x
        self._dof_table[20] = 3.0

        # Radii for layers
        self._necrotic_r = radius * necrotic_fraction
        self._quiescent_r = radius * (necrotic_fraction + quiescent_fraction)
        # Proliferating: quiescent_r to radius

        # ── Optical pipelines per channel ──
        # Fluorescence channels (1, 2) get a fluorite-grade chromatic
        # config — DAPI/blue (~470 nm) and red emission (~580 nm) sit on
        # opposite sides of the 550 nm reference, so multi-channel coloc
        # tasks pick up a sub-pixel-to-1px LCA offset at high mag.
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.4, noise={"photon_scale": 8.0, "read_std": 2.0},
                vignette=0.08, rng_seed=seed + 500),
            1: OpticalPipeline(
                psf_sigma=0.7, noise={"photon_scale": 4.0, "read_std": 2.5},
                vignette=0.12, chromatic=chromatic_fl, rng_seed=seed + 501),
            2: OpticalPipeline(
                psf_sigma=0.7, noise={"photon_scale": 4.0, "read_std": 2.5},
                vignette=0.12, chromatic=chromatic_fl, rng_seed=seed + 502),
        }

        # ── Growth dynamics (off by default) ──
        self._growth_enabled = False
        self._growth_rate = 0.0         # radius px/step
        self._rim_thickness = 0.0       # proliferating rim thickness (constant)
        self._initial_radius = radius

        # ── Drug response ──
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_killed = 0  # cumulative drug-killed count

        self._drug_profiles = {
            "cisplatin": {
                "prolif_kill_rate": 0.08,   # kills 8% of proliferating cells/step at full effect
                "quiesc_kill_rate": 0.01,   # minimal quiescent killing
                "growth_inhibit": 0.95,     # 95% growth suppression
                "onset_rate": 0.12,
                "washout_rate": 0.06,
                "penetration_depth": 80.0,  # µm — limited penetration
            },
            "doxorubicin": {
                "prolif_kill_rate": 0.10,
                "quiesc_kill_rate": 0.04,   # also kills some quiescent cells
                "growth_inhibit": 0.90,
                "onset_rate": 0.15,
                "washout_rate": 0.08,
                "penetration_depth": 50.0,  # µm — poor penetration
            },
            "staurosporine": {
                "prolif_kill_rate": 0.15,   # broad apoptosis inducer
                "quiesc_kill_rate": 0.10,
                "growth_inhibit": 1.0,      # complete growth arrest
                "onset_rate": 0.20,
                "washout_rate": 0.04,
                "penetration_depth": 120.0,  # µm — small molecule, good penetration
            },
        }

        self._rng = np.random.default_rng(seed)

        # ── Dye penetration depths (µm-equivalent in pixel space) ──
        # Calcein-AM is a polar AM-ester; in published MCTS work it stains
        # only the outer ~80–120 µm rim ("Calcein-AM staining remains
        # restricted to the periphery", Nexcelom MCTS protocol).
        # PI is even more restricted in viable tissue (membrane-impermeant)
        # but freely diffuses through dead cells, so its effective
        # penetration in the necrotic core is much larger.
        self._calcein_penetration = 22.0   # px-depth where signal falls to 1/e (~110 µm at 10x)
        self._pi_viable_penetration = 14.0  # PI barely penetrates live tissue
        self._pi_necrotic_diffusion = 70.0  # PI diffuses freely once inside necrotic mass

        # Surface-perimeter modulation: real spheroids have lobed/bumpy
        # outlines from individual cells protruding at the surface. Stored
        # as low-frequency angular harmonics + noise.
        rng_edge = np.random.default_rng(seed + 9999)
        n_modes = 24
        self._edge_phases = rng_edge.uniform(0, 2 * np.pi, n_modes)
        self._edge_amps = rng_edge.normal(0, 1.0, n_modes) / (1 + np.arange(n_modes))
        self._edge_freqs = np.arange(1, n_modes + 1)

        self._generate_cells()

    def _generate_cells(self):
        """Generate cell positions within the spheroid (3D)."""
        rng = self._rng

        # Center of spheroid in world coordinates
        self._cx = self.width / 2
        self._cy = self.height / 2
        self._cz = 0.0  # Z center

        # Generate cells uniformly distributed in sphere (rejection sampling)
        cells = []
        while len(cells) < self.n_cells:
            batch = rng.uniform(-self.radius, self.radius,
                                size=(self.n_cells * 3, 3))
            dists = np.linalg.norm(batch, axis=1)
            valid = batch[dists < self.radius]
            cells.extend(valid[:self.n_cells - len(cells)])

        cells = np.array(cells[:self.n_cells])
        self._cell_x = cells[:, 0] + self._cx  # world x
        self._cell_y = cells[:, 1] + self._cy  # world y
        self._cell_z = cells[:, 2]  # Z relative to spheroid center

        # Cell radii (distance from spheroid center)
        self._cell_dist = np.sqrt(
            (self._cell_x - self._cx)**2 +
            (self._cell_y - self._cy)**2 +
            self._cell_z**2
        )

        # Classify cells
        self._is_necrotic = self._cell_dist < self._necrotic_r
        self._is_quiescent = (
            (self._cell_dist >= self._necrotic_r) &
            (self._cell_dist < self._quiescent_r)
        )
        self._is_proliferating = self._cell_dist >= self._quiescent_r

        # Cell properties
        self._cell_radius = rng.uniform(3, 6, self.n_cells)  # pixel radius at 10x

        # Calcein intensity (live cells): bright for proliferating, dim for quiescent
        self._calcein = np.zeros(self.n_cells, dtype=np.float32)
        self._calcein[self._is_proliferating] = rng.uniform(
            160, 220, self._is_proliferating.sum())
        self._calcein[self._is_quiescent] = rng.uniform(
            60, 120, self._is_quiescent.sum())
        # Dead cells: no calcein
        self._calcein[self._is_necrotic] = rng.uniform(0, 10, self._is_necrotic.sum())

        # PI intensity (dead cells): bright in necrotic core
        self._pi = np.zeros(self.n_cells, dtype=np.float32)
        self._pi[self._is_necrotic] = rng.uniform(140, 220, self._is_necrotic.sum())
        # Some quiescent cells are dying
        dying_quiescent = self._is_quiescent & (rng.random(self.n_cells) < 0.15)
        self._pi[dying_quiescent] = rng.uniform(60, 120, dying_quiescent.sum())

        # GFP expression (hypoxia gradient — brighter near surface)
        self._gfp = np.zeros(self.n_cells, dtype=np.float32)
        norm_dist = self._cell_dist / self.radius
        gfp_base = 200 * np.clip(norm_dist, 0, 1)  # brighter at rim
        self._gfp = (gfp_base + rng.normal(0, 15, self.n_cells)).clip(0, 255)
        self._gfp[self._is_necrotic] = rng.uniform(0, 15, self._is_necrotic.sum())

    # ── Depth & OOF helpers ──

    def _surface_distortion(self, theta):
        """Angular modulation of the spheroid surface in pixels.

        Sums low-frequency harmonics so the boundary is lobed rather than
        a perfect circle. Returns a delta-radius (px, pre-internal-scale).
        """
        theta_arr = np.asarray(theta, dtype=np.float32)
        flat = theta_arr.reshape(-1)
        # Outer product over modes -> (n_modes, n_theta)
        phase_matrix = np.outer(self._edge_freqs, flat) + self._edge_phases[:, None]
        delta = (self._edge_amps[:, None] * np.cos(phase_matrix)).sum(axis=0)
        delta = delta.reshape(theta_arr.shape)
        # Total amplitude scaled to ~3% of radius (≈2-3 px at r=80)
        return 0.03 * self.radius * delta

    def _build_cell_field(self, seed_offset, n_spots, spot_radius_world,
                          amp_range=(0.5, 1.0)):
        """Build a cached cell-body texture at internal resolution.

        Returns a float32 image (ih, iw) with bright disc-shaped spots
        at random positions across the spheroid silhouette. Used by
        Calcein/PI rim and core renderers in place of smooth Gaussian
        noise — gives resolvable cell bodies at high mag instead of a
        soft-mottled glow that reads as sensor noise.
        """
        ih, iw = self._ih, self._iw
        cx_int = self._sf(self._cx)
        cy_int = self._sf(self._cy)
        R_int = self._sf(self.radius)
        rng = np.random.default_rng(self._seed + seed_offset)

        field = np.zeros((ih, iw), dtype=np.float32)
        # Sample uniformly inside a disc of radius R_int at internal scale
        # (rejection sample). Each spot is a small filled circle whose
        # value is randomly modulated.
        n = int(n_spots)
        if n <= 0:
            return field
        spot_r = max(1, int(self._sf(spot_radius_world)))
        # Generate 4× extras and reject outside disc
        u = rng.uniform(-1.0, 1.0, size=(n * 3, 2))
        keep = (u ** 2).sum(axis=1) < 1.0
        pts = u[keep][:n] * R_int
        amps = rng.uniform(amp_range[0], amp_range[1], size=len(pts))
        for (px, py), amp in zip(pts, amps):
            cx = int(cx_int + px)
            cy = int(cy_int + py)
            if cx < 0 or cy < 0 or cx >= iw or cy >= ih:
                continue
            cv2.circle(field, (cx, cy), spot_r, float(amp), -1)
        # Mild blur so the spots have a slight halo (out of pure rim
        # cells), not a hard binary disc.
        field = cv2.GaussianBlur(field, (0, 0), sigmaX=max(0.6, spot_r * 0.4))
        return field

    def _calcein_penetration_factor(self):
        """Per-cell calcein signal attenuation from poor AM-ester diffusion.

        Cells deep in the spheroid don't load calcein-AM well — this is
        the dominant reason real MCTS Calcein images show a bright rim
        annulus rather than a uniform disk. Exponential decay with depth
        from the spheroid surface.
        """
        depth = np.clip(self.radius - self._cell_dist, 0.0, None)
        return np.exp(-depth / self._calcein_penetration).astype(np.float32)

    def _pi_loading(self):
        """Per-cell PI loading (fluorescence intensity multiplier).

        Necrotic cells: PI freely diffuses; loading is bright but still
        decays with depth from the surface (just much slower than calcein).
        Quiescent/proliferating cells (early-apoptotic): PI loading limited
        to surface layers because intact membranes still partially exclude.
        """
        depth = np.clip(self.radius - self._cell_dist, 0.0, None)
        # Necrotic cells use the long penetration scale
        nec = np.exp(-depth / self._pi_necrotic_diffusion)
        # Viable (membrane-intact) cells use the short scale
        viable = np.exp(-depth / self._pi_viable_penetration)
        load = np.where(self._is_necrotic, nec, viable).astype(np.float32)
        return load

    def _depth_attenuation(self):
        """Per-cell depth attenuation (coverslip at z=-R, far side dim).

        Confocal signal decays exponentially with depth into tissue.
        Spheroid interior has additional scattering from overlying cells.
        """
        z = self._cell_z
        R = self.radius
        # Coverslip at bottom: z=-R is closest, z=+R is furthest
        depth_frac = (z + R) / (2 * R)  # 0 at bottom, 1 at top
        atten = 1.0 - 0.55 * depth_frac
        return atten.clip(0.2, 1.0).astype(np.float32)

    def _oof_haze(self, channel="calcein"):
        """Out-of-focus haze from the 3D sphere.

        Creates the characteristic "bowl" pattern in confocal fluorescence:
        bright signal at the outer edge of the equatorial slice, dimmer
        toward center where out-of-focus planes contribute diffuse glow.

        v4: tightened to the spheroid silhouette. v3 blurred the haze with
        sigma 24 (= sf(6)) which spread bright fog ~1.5R beyond the actual
        spheroid edge, polluting any Z-stack where the user navigates above
        or below the spheroid. The haze must always have hard support inside
        the spheroid silhouette projection so off-equator panels go
        cleanly dark outside the cell mass instead of showing a low-level
        smudge across the whole FOV.
        """
        ih, iw = self._ih, self._iw
        haze = np.zeros((ih, iw), dtype=np.float32)

        z = self.focal_plane - self.tissue_z
        R = self.radius
        cx_int = self._sf(self._cx)
        cy_int = self._sf(self._cy)
        yy, xx = np.ogrid[:ih, :iw]
        dist = np.sqrt((xx - cx_int)**2 + (yy - cy_int)**2)

        # Hard silhouette mask = projection of the whole sphere onto the
        # focal-plane (the spheroid's apparent disc, not just the slice).
        # We will mask the final haze with this so it doesn't bleed past
        # the spheroid outline regardless of the GaussianBlur sigma.
        silhouette_r_int = self._sf(R)
        silhouette_mask = dist <= silhouette_r_int

        n_slices = 8
        for dz_frac in np.linspace(-1.0, 1.0, n_slices):
            z_oof = z + dz_frac * R * 0.8
            if abs(dz_frac) < 0.15:
                continue
            r_sq = R * R - z_oof * z_oof
            if r_sq <= 0:
                continue
            r_oof = np.sqrt(r_sq)
            r_int = self._sf(r_oof)

            inside = dist <= r_int
            defocus_dist = abs(dz_frac) * R * 0.8
            atten = 1.0 / (1.0 + (defocus_dist / 8.0)**2)

            # Real widefield: massive OOF haze from thick 3D tissue.
            # Every focal plane captures fluorescence from the entire volume,
            # creating a "fuzzy glowing ball" effect. Tuned-down here
            # because the analytic rim/core glows already carry most of
            # the diagnostic structure.
            base = 5.0 if channel == "calcein" else 4.0
            haze += np.where(inside, base * atten, 0.0)

        blur_sigma = max(3.0, self._sf(3.0))  # was sf(6) — overspilled
        haze = cv2.GaussianBlur(haze, (0, 0), sigmaX=blur_sigma)
        # Hard-clip to spheroid silhouette so haze can't bleed into
        # regions of the field that, in a real widefield image, would be
        # clean medium background.
        haze = np.where(silhouette_mask, haze, 0.0)
        return haze

    # ── Defocus override ──
    # See organoid backend's `_patched_apply_defocus` for the same lesson:
    # SimBase._apply_defocus blurs by `|focal_plane - tissue_z|`, but for
    # spheroid every channel renders an analytical 3D *cross-section* at
    # the user-selected `focal_plane` (Z-stack). Cells/glow drawn for that
    # focal_plane are physically AT that Z and should be sharp. The base
    # blur destroys off-equator Z-stack signal: at z=±60 the renderer
    # computes a smaller chord (correct), then the base class smears it
    # with sigma~28 px → fuzzy cloud, max channel value drops 153→47.
    # We blur only against tissue_z drift (mechanical defocus), never
    # against intentional Z-stepping.
    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        drift = abs(getattr(self, "tissue_z", 0.0))
        half_dof = self._dof / 2.0
        if drift <= half_dof:
            return img
        sigma = min((drift - half_dof) * self._blur_scale_table.get(
            self.current_objectiv, 0.5), 30.0)
        if sigma < 0.3:
            return img
        return cv2.GaussianBlur(img, (0, 0), sigma)

    # ── Rendering ──

    def _render_for_mode(self, mode):
        """Return full-resolution BGR image for the active channel."""
        if mode == 0:
            gray = self._render_brightfield()
        elif mode == 1:
            gray = self._render_calcein()
        elif mode == 2:
            gray = self._render_pi()
        elif mode in self._extra_channels:
            gray = self._extra_channels[mode].get("image",
                                                   self._render_brightfield())
        else:
            gray = self._render_brightfield()
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _visible_cells(self):
        """Get indices of cells visible at the current focal plane."""
        # Z distance from focal plane
        dz = np.abs(self._cell_z - (self.focal_plane - self.tissue_z))
        half_dof = self._dof / 2.0

        # In-focus cells
        in_focus = dz <= half_dof

        # Near-focus cells (visible but blurred)
        near_focus = (dz > half_dof) & (dz < half_dof * 4)

        # Compute opacity and blur for each cell
        opacity = np.zeros(self.n_cells, dtype=np.float32)
        blur = np.zeros(self.n_cells, dtype=np.float32)

        opacity[in_focus] = 1.0
        blur[in_focus] = 0.0

        if near_focus.any():
            defocus = dz[near_focus] - half_dof
            opacity[near_focus] = np.clip(1.0 - defocus / (half_dof * 3), 0.05, 0.8)
            blur[near_focus] = np.clip(defocus * 0.5, 0, 8)

        return opacity, blur

    def _render_brightfield(self):
        """Render brightfield: phase contrast of spheroid cross-section.

        Real spheroids are extremely dark in phase contrast because
        the accumulated OPD (~19 wavelengths for a 300µm spheroid) vastly
        exceeds the quarter-wave design assumption.  The interior is an
        opaque mass; individual cells are only resolvable in the outermost
        2-3 layers at ≥40x.
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        bg_val = 175.0
        img = np.full((ih, iw), bg_val, dtype=np.float32)

        z_from_center = self.focal_plane - self.tissue_z
        slice_r_sq = self.radius**2 - z_from_center**2
        if slice_r_sq > 0:
            slice_r = np.sqrt(slice_r_sq)
            slice_r_int = self._sf(slice_r)
            cx_int = self._sf(self._cx)
            cy_int = self._sf(self._cy)

            yy, xx = np.ogrid[:ih, :iw]
            dx = xx - cx_int
            dy = yy - cy_int
            dist_from_center = np.sqrt(dx ** 2 + dy ** 2)
            # Lobed boundary — modulate the slice radius by angle
            theta = np.arctan2(dy, dx)
            edge_delta = self._sf(self._surface_distortion(theta))
            local_slice_r = slice_r_int + edge_delta
            inside = dist_from_center < local_slice_r
            # For downstream calculations that previously used scalar
            # slice_r_int, override with the per-pixel value.
            slice_r_int = local_slice_r

            # ── Optical thickness profile ──
            # Spheroid cross-section is a circle; thickness = 2*sqrt(R²-d²)
            norm_dist = dist_from_center / np.maximum(slice_r_int, 1)
            thickness = np.where(inside,
                                 np.sqrt(np.clip(1.0 - norm_dist**2, 0, 1)),
                                 0)

            # Shade-off: thick centre trends back toward background
            # but real spheroids are SO thick that it barely recovers
            shade_off = 1.0 - 0.15 * thickness

            # Interior: dark.  Viable tissue ~60-80, centre ~40-55.
            interior_val = bg_val - thickness * 130.0 * shade_off
            img = np.where(inside, interior_val, img)

            # ── Necrotic core: darker + granular debris ──
            nec_slice_r_sq = self._necrotic_r**2 - z_from_center**2
            if nec_slice_r_sq > 0:
                nec_r_int = self._sf(np.sqrt(nec_slice_r_sq))
                nec_inside = dist_from_center < nec_r_int
                # Necrotic core is markedly darker than viable tissue —
                # real necrotic cores appear ~30-50 gray, not just slightly dimmer.
                # Gradient: darkest at center, less dark at transition zone.
                nec_norm = dist_from_center / max(nec_r_int, 1)
                nec_gradient = np.where(nec_inside,
                                        1.0 - 0.4 * nec_norm, 0)
                img = np.where(nec_inside, img - 30 * nec_gradient, img)

                # Coarse granular texture (cellular debris)
                if not hasattr(self, '_nec_texture'):
                    rng_tex = np.random.default_rng(self._seed + 7777)
                    tex_w = rng_tex.normal(0, 8,
                                           (self.height, self.width)).astype(np.float32)
                    if s > 1:
                        self._nec_texture = cv2.resize(
                            tex_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
                    else:
                        self._nec_texture = tex_w
                img = np.where(nec_inside, img + self._nec_texture, img)

            # ── Dark rim at spheroid-medium boundary ──
            # Steepest OPD gradient → darkest ring, just inside the edge
            dark_rim_w = max(1.0, 2.0 * s)
            dark_rim = (inside &
                        (dist_from_center >= slice_r_int - dark_rim_w))
            img = np.where(dark_rim, np.minimum(img, 35.0), img)

            # ── Phase contrast halo: gradient bright fringe ──
            # Build a narrow band outside the spheroid edge and let it
            # fade with distance (distance transform style).
            outside = ~inside
            # Distance from the spheroid boundary for exterior pixels
            dist_outside = dist_from_center - slice_r_int
            halo_width = 4.0 * s
            halo_mask = outside & (dist_outside < halo_width)
            halo_falloff = np.where(
                halo_mask,
                np.clip(1.0 - dist_outside / halo_width, 0, 1),
                0)
            halo_val = bg_val + halo_falloff ** 1.3 * 60.0
            img = np.where(halo_mask, halo_val, img)

            # ── Subtle tissue texture inside viable region ──
            if not hasattr(self, '_tissue_texture'):
                rng_t = np.random.default_rng(self._seed + 8888)
                tex = rng_t.normal(0, 2.0,
                                   (self.height, self.width)).astype(np.float32)
                if s > 1:
                    self._tissue_texture = cv2.resize(
                        tex, (iw, ih), interpolation=cv2.INTER_LINEAR)
                else:
                    self._tissue_texture = tex
            img = np.where(inside & ~dark_rim, img + self._tissue_texture, img)

        # ── Per-cell phase features (peripheral cells only) ──
        # In a real spheroid only the outermost 2-3 cell layers are
        # individually resolvable.  Interior is an opaque mass.
        opacity, blur = self._visible_cells()
        for i in range(self.n_cells):
            if opacity[i] < 0.05:
                continue
            # Only draw cells near the spheroid surface
            depth_into_surface = self.radius - self._cell_dist[i]
            if depth_into_surface > 12:  # more than ~2 cell diameters deep
                continue
            cx_i = self._s(self._cell_x[i])
            cy_i = self._s(self._cell_y[i])
            r = max(1, self._s(self._cell_radius[i]))
            # Deeper cells are less visible
            surf_alpha = opacity[i] * np.clip(1.0 - depth_into_surface / 12.0,
                                              0.15, 1.0)

            # Dark cell body with bright halo (phase contrast)
            body_val = 50 if self._is_necrotic[i] else 65
            halo_r = r + max(1, self._s(1.5))

            y0 = max(0, cy_i - halo_r - 1)
            y1 = min(ih, cy_i + halo_r + 2)
            x0 = max(0, cx_i - halo_r - 1)
            x1 = min(iw, cx_i + halo_r + 2)
            if y1 <= y0 or x1 <= x0:
                continue

            region = img[y0:y1, x0:x1]
            lx, ly = cx_i - x0, cy_i - y0

            # Bright halo ring
            halo_mask = np.zeros_like(region)
            cv2.circle(halo_mask, (lx, ly), halo_r, 1.0, -1)
            body_mask = np.zeros_like(region)
            cv2.circle(body_mask, (lx, ly), r, 1.0, -1)
            ring = halo_mask - body_mask
            img[y0:y1, x0:x1] = np.where(
                ring > 0.5,
                region * (1 - ring * surf_alpha * 0.5) + 200 * ring * surf_alpha * 0.5,
                region)

            # Dark cell body
            region = img[y0:y1, x0:x1]
            img[y0:y1, x0:x1] = np.where(
                body_mask > 0.5,
                region * (1 - body_mask * surf_alpha * 0.4) + body_val * body_mask * surf_alpha * 0.4,
                region)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_calcein(self):
        """Render calcein-AM fluorescence (live cells: green).

        Real MCTS show a bright **annular rim** in calcein because the
        AM-ester only loads cells in the outer ~80–120 µm. Deep cells —
        even if metabolically alive — fluoresce weakly. We apply per-cell
        exponential penetration attenuation, plus a 3-D OOF haze that
        contributes a soft glow centred on the rim of the equatorial slice.

        v2 amplitude push: the v1 rim_glow shell was only ~5 internal-px wide
        (1-2 viewport-px) with peak 95; PSF blur + 4× downsample averaging
        shaved that down to a barely-visible ring. v2 uses a thicker shell
        with a saturation-strength rim, a wider penumbra, brighter per-cell
        speckle in the loaded outer shell, and thinner inward shrinkage of
        the slice silhouette so off-equator Z planes read as visibly smaller.
        """
        img = np.zeros((self._ih, self._iw), dtype=np.float32)

        # OOF haze from entire 3D sphere (re-uses the bowl approximation)
        img += self._oof_haze("calcein")

        # Bowl-pattern rim glow: integrate AM-loaded shell along the line
        # of sight at every pixel. For a sphere of radius R with shell
        # thickness L, line-of-sight integral through the shell peaks at
        # the rim of the slice and is small at the centre. We model this
        # as a thick annular bright ring fading inward.
        z_from_center = self.focal_plane - self.tissue_z
        slice_r_sq = self.radius ** 2 - z_from_center ** 2
        if slice_r_sq > 0:
            slice_r = np.sqrt(slice_r_sq)
            ih, iw = self._ih, self._iw
            cx_int = self._sf(self._cx)
            cy_int = self._sf(self._cy)
            yy, xx = np.ogrid[:ih, :iw]
            d = np.sqrt((xx - cx_int) ** 2 + (yy - cy_int) ** 2)
            slice_r_int = self._sf(slice_r)
            # Apply lobed boundary so calcein rim follows the BF outline
            theta = np.arctan2(yy - cy_int, xx - cx_int)
            edge_delta = self._sf(self._surface_distortion(theta))
            local_slice_r = slice_r_int + edge_delta
            # Distance from the rim, inward
            d_from_rim = local_slice_r - d
            shell_px = max(2.0, self._sf(self._calcein_penetration))
            # Z-fade: rim brightness drops as we move off the equator
            # (smaller line-of-sight chord through the loaded shell).
            z_frac = abs(z_from_center) / max(self.radius, 1)
            z_fade = np.clip(1.0 - z_frac**1.5, 0.15, 1.0)
            # v5: tighten the smooth rim glow so it stays inside the
            # AM-loaded shell. Real spheroid calcein is a sharp annular
            # ring with the necrotic core dark. Previous (v2) used
            # exp(-d / shell_px*1.4) extending 5×shell_px inward = 110
            # world-px, which leaked smooth glow 2.5× past the quiescent
            # boundary into the necrotic core. Use a steeper exponential
            # falloff with a hard cutoff at the quiescent boundary —
            # depth-from-surface must be < (radius - necrotic_r) for
            # the analytic glow to contribute.
            viable_depth_world = max(8.0, self.radius - self._necrotic_r)
            viable_depth_int = self._sf(viable_depth_world)
            tau = max(2.0, shell_px * 0.7)  # tighter falloff than v2's 1.4
            rim_glow = np.where(
                (d_from_rim >= 0) & (d_from_rim < viable_depth_int),
                (210.0 * z_fade) * np.exp(-d_from_rim / tau),
                0.0,
            ).astype(np.float32)
            img += rim_glow

            # Outer-shell speckle: real MCTS calcein shows resolvable
            # bright cell bodies in the bright rim, not a smooth glow.
            # v5: replace the smooth Gaussian-noise speckle (which
            # rendered as soft mottled texture) with a Poisson-disc
            # spot field at cell-radius scale. Cached per-Z so off-equator
            # slices stay coherent. Each spot is ~4-5 world-px (matches
            # cell radius), drawn at internal scale so 40x viewport
            # shows resolvable bright cell bodies inside the rim.
            shell_mask = (d_from_rim >= 0) & (d_from_rim < viable_depth_int)
            if shell_mask.any():
                if not hasattr(self, "_calcein_cellfield"):
                    self._calcein_cellfield = self._build_cell_field(
                        seed_offset=6363,
                        n_spots=int(8 * np.pi * self.radius),
                        spot_radius_world=2.5,
                        amp_range=(0.55, 1.0),
                    )
                speck_falloff = np.where(
                    shell_mask,
                    np.exp(-d_from_rim / max(2.0, shell_px * 0.9)),
                    0.0,
                ).astype(np.float32)
                # The cell-field is a [-0.2, 1.0]-ish texture; multiply
                # by falloff so cell bodies dim further from the rim,
                # matching the AM-loading gradient.
                img += 110.0 * z_fade * speck_falloff * self._calcein_cellfield

        opacity, blur = self._visible_cells()
        depth_atten = self._depth_attenuation()
        pen = self._calcein_penetration_factor()

        # Render per-cell calcein into a separate buffer that ADDS to the
        # analytic rim glow (same v1 bug as PI: dim deep cells stamping
        # zeros over the bright rim glow with cv2.circle).
        cell_buf = np.zeros_like(img)
        for i in range(self.n_cells):
            if opacity[i] < 0.05 or self._calcein[i] < 5:
                continue
            # Skip cells with negligible AM loading
            if pen[i] < 0.05:
                continue
            cx = self._s(self._cell_x[i])
            cy = self._s(self._cell_y[i])
            r = max(1, self._s(self._cell_radius[i]))
            val = self._calcein[i] * opacity[i] * depth_atten[i] * pen[i]

            if blur[i] > 0.5:
                blur_r = max(r + 1, int(r + self._s(blur[i])))
                tmp = np.zeros_like(cell_buf)
                cv2.circle(tmp, (cx, cy), blur_r, float(val * 0.3), -1)
                np.maximum(cell_buf, tmp, out=cell_buf)
            else:
                tmp = np.zeros_like(cell_buf)
                cv2.circle(tmp, (cx, cy), r, float(val), -1)
                np.maximum(cell_buf, tmp, out=cell_buf)
        img += cell_buf

        # Camera offset + medium autofluorescence baseline
        img += 6.0

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_pi(self):
        """Render propidium iodide fluorescence (dead cells: red).

        Real PI images of MCTS show a clearly visible necrotic core in
        the equatorial slice, plus (under drug) a brighter rim ring of
        newly-dying surface cells. PI is membrane-impermeant, so signal
        in viable cells is heavily attenuated; in necrotic cells it
        diffuses much further into the spheroid.

        v2 amplitude push: v1 chord-glow saturated to ~210 internal-px but
        mostly in the centre of a small core; PSF + downsample dropped
        viewport peak to ~70. v2 widens the core glow with a softer falloff,
        tightens the analytic glow on the cisplatin-killed rim ring under
        drug treatment, and adds a per-Z scattered necrotic-cell speckle so
        the core has texture instead of being a smooth disc.
        """
        img = np.zeros((self._ih, self._iw), dtype=np.float32)

        # OOF haze from dead cells throughout the sphere
        img += self._oof_haze("pi")

        # Necrotic-core "glow" — bright disc centred on the equatorial slice,
        # representing line-of-sight integral through the dead cell mass.
        z_from_center = self.focal_plane - self.tissue_z
        nec_slice_r_sq = self._necrotic_r ** 2 - z_from_center ** 2
        if nec_slice_r_sq > 0:
            nec_slice_r = np.sqrt(nec_slice_r_sq)
            ih, iw = self._ih, self._iw
            cx_int = self._sf(self._cx)
            cy_int = self._sf(self._cy)
            yy, xx = np.ogrid[:ih, :iw]
            d = np.sqrt((xx - cx_int) ** 2 + (yy - cy_int) ** 2)
            nec_r_int = self._sf(nec_slice_r)
            # Brightness scales with chord length through the necrotic
            # sphere — but normalised so peak is amplified to a saturating
            # value (~230) rather than scaling by raw radius. Real PI cores
            # are the brightest object in the field.
            inside_core = d < nec_r_int
            chord = np.where(
                inside_core,
                np.sqrt(np.clip(nec_r_int ** 2 - d ** 2, 0, None)),
                0.0,
            )
            # Normalise chord to its peak (2 * nec_r_int) and amplify to
            # near-saturation. A 0.6 power keeps the centre saturating but
            # the rim of the core still bright (real PI cores are not
            # sharply Gaussian — they have a broad glowing plateau).
            chord_norm = chord / max(2 * nec_r_int, 1)
            img += (235.0 * np.clip(chord_norm, 0, 1) ** 0.55).astype(np.float32)

            # Necrotic-core speckle: real PI signal in the core is
            # punctate (individual condensed nuclei) rather than smooth.
            # v5: build a cell-field texture (Poisson-disc-like spots
            # with cell-sized radius) instead of Gaussian noise so the
            # core reads as resolvable condensed nuclei at 40-100x.
            if not hasattr(self, "_pi_core_cellfield"):
                # Density: ~4× per-area of the rim because the necrotic
                # core is densely populated by dying cells.
                self._pi_core_cellfield = self._build_cell_field(
                    seed_offset=4242,
                    n_spots=int(6 * np.pi * self.radius),
                    spot_radius_world=2.0,
                    amp_range=(0.45, 1.0),
                )
            speck_mask = chord_norm.astype(np.float32)
            img += 70.0 * speck_mask * self._pi_core_cellfield

        # ── Drug-killed rim ring ──
        # When chemotherapy killed cells in the outer rim, those cells
        # are now PI+ but lie in a thin shell, not the core. Real
        # cisplatin-treated MCTS show a distinct rim-ring of PI+ nuclei.
        # We render this as a second analytic shell glow scaled by the
        # number of newly-killed cells.
        #
        # v4: multiply the analytic ring glow by a punctate speckle so
        # the ring reads as resolvable dying nuclei rather than a smooth
        # halo. Without this the ring at 10x is a clean Gaussian fringe
        # with no visible cell-level structure — agents segmenting it
        # see "ring" not "n PI+ nuclei in band". Also widen the falloff
        # window slightly so the speckle has room to express.
        if (self._drug_active or self._drug_washing_out) and self._drug_killed > 0:
            slice_r_sq = self.radius ** 2 - z_from_center ** 2
            if slice_r_sq > 0:
                slice_r = np.sqrt(slice_r_sq)
                ih, iw = self._ih, self._iw
                cx_int = self._sf(self._cx)
                cy_int = self._sf(self._cy)
                yy, xx = np.ogrid[:ih, :iw]
                d = np.sqrt((xx - cx_int) ** 2 + (yy - cy_int) ** 2)
                slice_r_int = self._sf(slice_r)
                d_from_rim = slice_r_int - d
                # Penetration depth controls ring thickness
                profile = self._drug_profiles.get(self._drug_name, {})
                pen_um = profile.get("penetration_depth", 80.0)
                # Convert µm → world-px (10x: ~5 µm/px). Cap at half-radius.
                ring_thick_px = min(self.radius * 0.6, pen_um / 5.0)
                ring_thick = max(2.0, self._sf(ring_thick_px))
                # Brightness saturates with kill count
                kill_frac = min(1.0, self._drug_killed / 200.0)
                ring_amp = 130.0 * kill_frac * self._drug_effect
                ring_envelope = np.where(
                    (d_from_rim >= 0) & (d_from_rim < ring_thick * 2.5),
                    ring_amp * np.exp(-d_from_rim / ring_thick),
                    0.0,
                ).astype(np.float32)
                # Punctate texture from the cached PI core cell-field
                # (sized for ~1 cell). Reuse the cache so off-equator
                # slices stay consistent. If the core never rendered (no
                # equatorial PI), build the cell-field on demand.
                if not hasattr(self, "_pi_core_cellfield"):
                    self._pi_core_cellfield = self._build_cell_field(
                        seed_offset=4242,
                        n_spots=int(6 * np.pi * self.radius),
                        spot_radius_world=2.0,
                        amp_range=(0.45, 1.0),
                    )
                # Modulate the ring envelope by the cell-field:
                # bright nuclei (~1.6×envelope), dim gaps (~0.3×envelope).
                modulator = 0.3 + 1.3 * np.clip(
                    self._pi_core_cellfield, 0.0, 1.0)
                img += ring_envelope * modulator

        opacity, blur = self._visible_cells()
        depth_atten = self._depth_attenuation()
        pi_load = self._pi_loading()

        # Render per-cell PI nuclei into a separate buffer so they ADD to
        # the analytic core/ring glow instead of overwriting it (v1 bug:
        # dim per-cell circles from deep cells stamped over the bright
        # chord glow at the centre, knocking the viewport peak down).
        cell_buf = np.zeros_like(img)
        for i in range(self.n_cells):
            if opacity[i] < 0.05 or self._pi[i] < 5:
                continue
            if pi_load[i] < 0.04:
                continue
            cx = self._s(self._cell_x[i])
            cy = self._s(self._cell_y[i])
            r = max(1, self._s(self._cell_radius[i] * 0.7))
            val = self._pi[i] * opacity[i] * depth_atten[i] * pi_load[i]

            if blur[i] > 0.5:
                blur_r = max(r + 1, int(r + self._s(blur[i])))
                # Use np.maximum semantics: bright cell wins over neighbour
                tmp = np.zeros_like(cell_buf)
                cv2.circle(tmp, (cx, cy), blur_r, float(val * 0.3), -1)
                np.maximum(cell_buf, tmp, out=cell_buf)
            else:
                tmp = np.zeros_like(cell_buf)
                cv2.circle(tmp, (cx, cy), r, float(val), -1)
                np.maximum(cell_buf, tmp, out=cell_buf)
        img += cell_buf

        # Camera offset baseline (PI has very low autofluorescence)
        img += 4.0

        return np.clip(img, 0, 255).astype(np.uint8)

    def enable_growth(self, growth_rate=1.5, rim_thickness=None):
        """Enable spheroid growth dynamics.

        Args:
            growth_rate: radius increase per step (px). Default 1.5 px/step.
            rim_thickness: proliferating rim thickness (px). If None,
                uses current proliferating layer width.
        """
        self._growth_enabled = True
        self._growth_rate = growth_rate
        self._rim_thickness = rim_thickness or (
            self.radius - self._quiescent_r
        )

    def _temp_growth_factor(self) -> float:
        """Temperature-dependent growth factor for mammalian spheroid.

        Q10 ~ 2.0. Optimal at 37°C. Cold arrest below 10°C.
        """
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.0 ** ((temp - 37) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42) * 0.3)
        return factor

    def step(self, dt: float = 1.0):
        """Advance spheroid growth by one timestep.

        Growth model:
        - Radius increases linearly (proliferating rim adds mass)
        - Necrotic core expands to maintain constant rim+mantle thickness
          (oxygen diffusion limit keeps outer viable layer ~constant)
        - New cells added at the expanding rim
        - Inner cells reclassified as layers shift outward
        - Drug kills proliferating/quiescent cells if active
        """
        # Z-drift accumulation (mechanical — not temperature-dependent)
        self._accumulate_z_drift(dt)

        # Temperature scaling for growth
        temp_factor = self._temp_growth_factor()

        # Update drug effect
        self._update_drug_effect(dt)

        if not self._growth_enabled:
            if self._drug_active or self._drug_washing_out:
                self._apply_drug_killing(dt)
            self._time += dt
            return

        old_radius = self.radius

        # Grow radius (inhibited by drug, scaled by temperature)
        effective_rate = self._growth_rate * temp_factor
        if self._drug_effect > 0:
            profile = self._drug_profiles.get(self._drug_name, {})
            inhibit = profile.get("growth_inhibit", 0.0)
            effective_rate *= (1.0 - inhibit * self._drug_effect)
        self.radius += max(0, effective_rate) * dt

        # Maintain constant viable layer thickness:
        # viable_thickness = rim + quiescent mantle ≈ constant
        viable_thickness = old_radius - self._necrotic_r
        self._necrotic_r = max(0, self.radius - viable_thickness)
        self._quiescent_r = max(
            self._necrotic_r,
            self.radius - self._rim_thickness,
        )

        # ── Add new cells at the proliferating rim ──
        # Number proportional to volume increase
        old_vol = (4/3) * np.pi * old_radius**3
        new_vol = (4/3) * np.pi * self.radius**3
        vol_increase = new_vol - old_vol
        rim_vol = new_vol - (4/3) * np.pi * self._quiescent_r**3
        # New cells: proportion of volume increase in rim
        n_new = max(0, int(vol_increase / rim_vol * self._is_proliferating.sum() * 0.3))
        n_new = min(n_new, 100)  # cap per step

        if n_new > 0:
            self._add_rim_cells(n_new)

        # ── Reclassify existing cells ──
        self._reclassify_cells()

        # ── Drug killing ──
        if self._drug_effect > 0:
            self._apply_drug_killing(dt)

        self._time += dt

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step (no SLM effects)."""
        self.step(dt)

    def _add_rim_cells(self, n_new):
        """Add new cells in the proliferating rim (outer shell)."""
        rng = self._rng

        # Sample points uniformly in a spherical shell
        new_cells = []
        inner_r = self._quiescent_r
        outer_r = self.radius
        while len(new_cells) < n_new:
            batch = rng.uniform(-outer_r, outer_r, size=(n_new * 4, 3))
            dists = np.linalg.norm(batch, axis=1)
            valid = batch[(dists >= inner_r) & (dists < outer_r)]
            new_cells.extend(valid[:n_new - len(new_cells)])

        new_cells = np.array(new_cells[:n_new])

        # Append to existing arrays
        self._cell_x = np.append(self._cell_x, new_cells[:, 0] + self._cx)
        self._cell_y = np.append(self._cell_y, new_cells[:, 1] + self._cy)
        self._cell_z = np.append(self._cell_z, new_cells[:, 2])
        self._cell_radius = np.append(
            self._cell_radius, rng.uniform(3, 6, n_new)
        )
        self._cell_dist = np.append(
            self._cell_dist, np.linalg.norm(new_cells, axis=1)
        )

        # New cells are proliferating with bright calcein
        self._is_necrotic = np.append(self._is_necrotic, np.zeros(n_new, dtype=bool))
        self._is_quiescent = np.append(self._is_quiescent, np.zeros(n_new, dtype=bool))
        self._is_proliferating = np.append(self._is_proliferating, np.ones(n_new, dtype=bool))
        self._calcein = np.append(self._calcein, rng.uniform(160, 220, n_new).astype(np.float32))
        self._pi = np.append(self._pi, np.zeros(n_new, dtype=np.float32))
        self._gfp = np.append(self._gfp, rng.uniform(150, 220, n_new).astype(np.float32))

        self.n_cells += n_new

    def _reclassify_cells(self):
        """Reclassify cells based on current layer boundaries."""
        # Recompute distances
        self._cell_dist = np.sqrt(
            (self._cell_x - self._cx)**2 +
            (self._cell_y - self._cy)**2 +
            self._cell_z**2
        )

        old_necrotic = self._is_necrotic.copy()

        self._is_necrotic = self._cell_dist < self._necrotic_r
        self._is_quiescent = (
            (self._cell_dist >= self._necrotic_r) &
            (self._cell_dist < self._quiescent_r)
        )
        self._is_proliferating = self._cell_dist >= self._quiescent_r

        # Cells that just became necrotic: fade calcein, add PI
        newly_dead = self._is_necrotic & ~old_necrotic
        if newly_dead.any():
            n_new_dead = newly_dead.sum()
            self._calcein[newly_dead] = self._rng.uniform(0, 10, n_new_dead).astype(np.float32)
            self._pi[newly_dead] = self._rng.uniform(140, 220, n_new_dead).astype(np.float32)
            self._gfp[newly_dead] = self._rng.uniform(0, 15, n_new_dead).astype(np.float32)

        # Cells that became quiescent: dim calcein
        newly_quiescent = self._is_quiescent & ~old_necrotic & ~self._is_necrotic
        # Only update cells that were previously proliferating
        became_q = newly_quiescent & (self._calcein > 120)
        if became_q.any():
            n_q = became_q.sum()
            self._calcein[became_q] = self._rng.uniform(60, 120, n_q).astype(np.float32)

    # ── Drug response ──

    def apply_drug(self, name):
        """Apply a chemotherapy drug.

        Available drugs:
          - 'cisplatin': DNA crosslinker, kills proliferating cells
          - 'doxorubicin': topoisomerase inhibitor, kills proliferating + some quiescent
          - 'staurosporine': broad kinase inhibitor, rapid apoptosis
        """
        name = name.lower()
        if name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {name}. Available: {list(self._drug_profiles)}")
        self._drug_active = True
        self._drug_name = name
        self._drug_effect = 0.0
        self._drug_washing_out = False

    def remove_drug(self):
        """Remove drug — begins washout phase."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def _update_drug_effect(self, dt: float = 1.0):
        """Update drug effect level (gradual onset/washout, dt-scaled)."""
        if not self._drug_active and not self._drug_washing_out:
            return
        profile = self._drug_profiles.get(self._drug_name, {})
        if self._drug_washing_out:
            rate = profile.get("washout_rate", 0.05) * dt
            self._drug_effect = max(0.0, self._drug_effect - rate)
            if self._drug_effect <= 0.01:
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self._drug_name = None
        else:
            rate = profile.get("onset_rate", 0.10) * dt
            self._drug_effect = min(1.0, self._drug_effect + rate)

    def _apply_drug_killing(self, dt: float = 1.0):
        """Kill cells based on drug effect, cell state, and penetration depth.

        Drug concentration decreases with depth from the spheroid surface:
        local_conc = drug_effect * max(0, 1 - depth / penetration_depth)
        where depth = radius - cell_dist_from_center.
        """
        if self._drug_effect <= 0:
            return
        profile = self._drug_profiles.get(self._drug_name, {})
        rng = self._rng
        eff = self._drug_effect

        # Per-cell drug concentration (penetration gradient)
        pen_depth = profile.get("penetration_depth", 1e6)  # default: uniform
        depth_from_surface = self.radius - self._cell_dist
        local_conc = eff * np.clip(1.0 - depth_from_surface / pen_depth, 0, 1)

        # Kill proliferating cells (probability scaled by local concentration)
        base_prolif_rate = profile.get("prolif_kill_rate", 0.0) * dt
        if base_prolif_rate > 0:
            prolif_mask = self._is_proliferating & ~self._is_necrotic
            n_prolif = prolif_mask.sum()
            if n_prolif > 0:
                kill_prob = base_prolif_rate * local_conc
                kill_roll = rng.random(self.n_cells)
                killed = prolif_mask & (kill_roll < kill_prob)
                n_killed = killed.sum()
                if n_killed > 0:
                    self._is_necrotic[killed] = True
                    self._is_proliferating[killed] = False
                    self._calcein[killed] = rng.uniform(0, 10, n_killed).astype(np.float32)
                    self._pi[killed] = rng.uniform(140, 220, n_killed).astype(np.float32)
                    self._gfp[killed] = rng.uniform(0, 15, n_killed).astype(np.float32)
                    self._drug_killed += n_killed

        # Kill quiescent cells (probability scaled by local concentration)
        base_quiesc_rate = profile.get("quiesc_kill_rate", 0.0) * dt
        if base_quiesc_rate > 0:
            quiesc_mask = self._is_quiescent & ~self._is_necrotic
            n_quiesc = quiesc_mask.sum()
            if n_quiesc > 0:
                kill_prob = base_quiesc_rate * local_conc
                kill_roll = rng.random(self.n_cells)
                killed = quiesc_mask & (kill_roll < kill_prob)
                n_killed = killed.sum()
                if n_killed > 0:
                    self._is_necrotic[killed] = True
                    self._is_quiescent[killed] = False
                    self._calcein[killed] = rng.uniform(0, 10, n_killed).astype(np.float32)
                    self._pi[killed] = rng.uniform(140, 220, n_killed).astype(np.float32)
                    self._gfp[killed] = rng.uniform(0, 15, n_killed).astype(np.float32)
                    self._drug_killed += n_killed

    # ── Extra channels ──

    def add_channel(self, mode_id, name, led, filt, render_fn):
        """Register an extra fluorescence channel."""
        self._extra_channels[mode_id] = {
            "name": name, "led": led, "filter": filt,
            "render_fn": render_fn, "image": None,
        }

    # ── Ground truth ──

    def get_ground_truth(self):
        """Return ground truth for grading."""
        z_from_center = self.focal_plane - self.tissue_z

        # Slice radius at current Z
        slice_r_sq = self.radius**2 - z_from_center**2
        slice_radius = np.sqrt(max(0, slice_r_sq))

        # Necrotic core visible?
        nec_slice_r_sq = self._necrotic_r**2 - z_from_center**2
        nec_slice_radius = np.sqrt(max(0, nec_slice_r_sq))

        # Count cells visible at current Z
        dz = np.abs(self._cell_z - z_from_center)
        visible = dz <= self._dof / 2.0

        n_visible = visible.sum()
        n_live = (visible & ~self._is_necrotic).sum()
        n_dead = (visible & self._is_necrotic).sum()

        viability = n_live / max(1, n_visible)

        gt = {
            "spheroid_radius": round(self.radius, 1),
            "spheroid_diameter": round(self.radius * 2, 1),
            "necrotic_core_radius": round(self._necrotic_r, 1),
            "necrotic_core_diameter": round(self._necrotic_r * 2, 1),
            "quiescent_outer_radius": round(self._quiescent_r, 1),
            "n_cells_total": self.n_cells,
            "n_necrotic": int(self._is_necrotic.sum()),
            "n_quiescent": int(self._is_quiescent.sum()),
            "n_proliferating": int(self._is_proliferating.sum()),
            "overall_viability": round(1.0 - self._is_necrotic.sum() / self.n_cells, 3),
            # At current Z-plane
            "current_z": round(z_from_center, 1),
            "slice_radius": round(slice_radius, 1),
            "necrotic_slice_radius": round(nec_slice_radius, 1),
            "n_visible": int(n_visible),
            "n_visible_live": int(n_live),
            "n_visible_dead": int(n_dead),
            "slice_viability": round(viability, 3),
        }
        if self._growth_enabled:
            gt["time"] = round(self._time, 1)
            gt["initial_radius"] = round(self._initial_radius, 1)
            gt["growth_rate"] = round(self._growth_rate, 2)

        if self._drug_active or self._drug_washing_out:
            profile = self._drug_profiles.get(self._drug_name, {})
            pen = profile.get("penetration_depth", 1e6)
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
                "total_killed": self._drug_killed,
                "penetration_depth": round(pen, 1),
            }

        return gt

    def get_z_profile(self, n_slices=20):
        """Get viability profile across Z slices."""
        z_values = np.linspace(-self.radius, self.radius, n_slices)
        profile = []
        for z in z_values:
            dz = np.abs(self._cell_z - z)
            visible = dz <= self._dof / 2.0
            n_vis = visible.sum()
            n_live = (visible & ~self._is_necrotic).sum()
            profile.append({
                "z": round(float(z), 1),
                "n_visible": int(n_vis),
                "viability": round(n_live / max(1, n_vis), 3),
            })
        return profile
