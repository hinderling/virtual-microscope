"""
PlantCellSim — Onion epidermis (iodine-stained) for virtual microscopy.

Simulates an onion epidermal peel:
  - Elongated hexagonal cells in a staggered pattern (150-250µm × 30-50µm)
  - Thick cell walls (~7µm) with middle lamella double-line effect
  - Large central vacuole (80-90% of cell volume)
  - Peripheral nucleus (pushed to cell wall by vacuole)
  - Iodine staining: amber walls, yellow-brown nuclei

Channels:
  - mode 0: Brightfield (iodine-stained)
  - mode 1: "nucleus-channel" — DAPI nuclear stain (bright nuclei)
  - mode 2: "membrane-channel" — Calcofluor White cell wall stain

This is the classic introductory microscopy sample. The agent must learn
to work with rectangular cells, measure cell dimensions, and locate
peripheral nuclei — a fundamentally different morphology from Voronoi tissue.

Usage via SimulationBridge:
    sim = PlantCellSim(seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class PlantCellSim(SimBase):
    """Onion epidermis simulation — elongated hexagonal plant cells with thick walls."""

    continuous = True

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        cell_length_range: tuple = (150, 250),
        cell_width_range: tuple = (30, 50),
        wall_thickness: float = 7.0,
        staining: str = "iodine",      # "iodine", "unstained", "toluidine"
        seed: int = 42,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=0.0,
            auto_step=False, snaps_per_step=2,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,
                ("Electra1(402/454)", "BLUE"): 2,
            },
        )

        self._noise_rng = np.random.default_rng(seed + 5555)

        # Iodine BF needs the characteristic amber/yellow-brown tint;
        # rgb_mode=True makes the camera report a 3-channel buffer and
        # _finalize_output preserves BGR throughout the pipeline.
        self.rgb_mode = True

        # Cell parameters
        self.cell_length_range = cell_length_range
        self.cell_width_range = cell_width_range
        self.wall_thickness = wall_thickness
        self.staining = staining

        # Plasmolysis state (0.0 = turgid, 1.0 = fully plasmolyzed)
        self._plasmolysis_level = 0.0
        self._plasmolysis_target = 0.0
        self._plasmolysis_rate = 0.05  # per step

        # Optical pipeline (shared across all channels)
        _pipe = OpticalPipeline()
        _pipe.noise = {"photon_scale": 600, "read_noise": 1.2}
        _pipe.vignette = 0.06
        self._pipeline = {0: _pipe, 1: _pipe, 2: _pipe}

        # Generate cells and render
        self._generate_cells()
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._render_full()

    def _wavy_rect_contour(self, half_l, half_w, cell_idx, level=0,
                           amplitude_world=1.5):
        """Generate wavy elongated-hexagonal polygon in local coords.

        Real onion epidermis cells have tapered/pointed short ends
        (elongated hexagonal shape), not rectangular.  The taper ratio
        is deterministic per cell_idx so outer/inner/vacuole contours
        all share the same hex shape at different insets.

        Returns np.float32 array of shape (N, 2).
        """
        # Taper ratio — deterministic per cell, consistent across levels
        taper_rng = np.random.default_rng(cell_idx * 1237 + 99991)
        taper_ratio = float(taper_rng.uniform(0.4, 0.65))
        taper = half_w * taper_ratio
        taper = min(taper, half_l * 0.4)  # safety cap

        rng = np.random.default_rng(cell_idx * 7919 + level * 3571 + 31337)
        amp = self._sf(amplitude_world)

        straight_len = 2 * (half_l - taper)
        spacing = self._sf(25)
        n_long = max(6, min(14, int(straight_len / spacing) + 1))
        diag_len = np.sqrt(taper ** 2 + half_w ** 2)
        n_diag = max(3, min(6, int(diag_len / spacing) + 1))

        def _smooth(n):
            n_ctrl = max(3, n // 2)
            ctrl = rng.normal(0, amp * 0.6, n_ctrl)
            ctrl[0] = ctrl[-1] = 0.0
            return np.interp(np.linspace(0, 1, n),
                             np.linspace(0, 1, n_ctrl), ctrl)

        pts = []

        # Top straight edge: TL(-hl+t, -hw) → TR(hl-t, -hw)
        dy = _smooth(n_long)
        for i in range(n_long):
            t = i / max(1, n_long - 1)
            pts.append([(-half_l + taper) + t * straight_len,
                        -half_w + dy[i]])

        # Upper-right diagonal: TR → R(hl, 0)
        d = _smooth(n_diag)
        x0, y0 = half_l - taper, -half_w
        x1, y1 = half_l, 0.0
        for i in range(1, n_diag):
            t = i / max(1, n_diag - 1)
            pts.append([x0 + t * (x1 - x0) + d[i] * 0.4,
                        y0 + t * (y1 - y0) + d[i] * 0.4])

        # Lower-right diagonal: R(hl, 0) → BR(hl-t, hw)
        d = _smooth(n_diag)
        x0, y0 = half_l, 0.0
        x1, y1 = half_l - taper, half_w
        for i in range(1, n_diag):
            t = i / max(1, n_diag - 1)
            pts.append([x0 + t * (x1 - x0) + d[i] * 0.4,
                        y0 + t * (y1 - y0) + d[i] * 0.4])

        # Bottom straight edge: BR(hl-t, hw) → BL(-hl+t, hw)
        dy = _smooth(n_long)
        for i in range(1, n_long):
            t = i / max(1, n_long - 1)
            pts.append([(half_l - taper) - t * straight_len,
                        half_w + dy[i]])

        # Lower-left diagonal: BL(-hl+t, hw) → L(-hl, 0)
        d = _smooth(n_diag)
        x0, y0 = -half_l + taper, half_w
        x1, y1 = -half_l, 0.0
        for i in range(1, n_diag):
            t = i / max(1, n_diag - 1)
            pts.append([x0 + t * (x1 - x0) - d[i] * 0.4,
                        y0 + t * (y1 - y0) + d[i] * 0.4])

        # Upper-left diagonal: L(-hl, 0) → TL(-hl+t, -hw)
        d = _smooth(n_diag)
        x0, y0 = -half_l, 0.0
        x1, y1 = -half_l + taper, -half_w
        for i in range(1, n_diag):
            t = i / max(1, n_diag - 1)
            pts.append([x0 + t * (x1 - x0) - d[i] * 0.4,
                        y0 + t * (y1 - y0) - d[i] * 0.4])

        return np.array(pts, dtype=np.float32)

    def _transform_contour(self, local_pts, cx, cy, angle):
        """Rotate and translate a local contour to global coordinates."""
        cos_a = np.cos(np.radians(angle))
        sin_a = np.sin(np.radians(angle))
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        return (local_pts @ R.T + np.array([cx, cy])).astype(np.int32)

    def _generate_cells(self):
        """Generate rectangular cells in a staggered brick pattern."""
        rng = self.rng
        margin = 10
        cells = []

        # Global tissue angle: slight rotation (±8°) for realism
        tissue_angle = rng.uniform(-8, 8)
        self._tissue_angle = tissue_angle
        cos_ta = np.cos(np.radians(tissue_angle))
        sin_ta = np.sin(np.radians(tissue_angle))

        # Generate rows of cells (staggered brick pattern).
        # Cells share a common periclinal-division ancestry so widths
        # in a row are correlated, but not identical (Esau 1965 §6).
        # Per-cell width jitter (±10%) breaks the artificial barcode
        # look while preserving the row structure.
        y_pos = -margin
        row_idx = 0
        while y_pos < self.height + margin + 300:
            row_width_base = rng.uniform(*self.cell_width_range)

            # Stagger offset for alternating rows
            x_offset = rng.uniform(0, 80) if row_idx % 2 else 0

            x_pos = -margin - x_offset
            while x_pos < self.width + margin + 300:
                cell_len = rng.uniform(*self.cell_length_range)
                # Per-cell width jitter — small, preserves row identity
                row_width = row_width_base * rng.uniform(0.88, 1.12)
                # Per-cell angle jitter (±3°)
                cell_angle = tissue_angle + rng.uniform(-3, 3)

                # Cell center in unrotated coords
                cx_raw = x_pos + cell_len / 2
                cy_raw = y_pos + row_width_base / 2

                # Rotate around world center
                wc = self.width / 2
                hc = self.height / 2
                dx, dy = cx_raw - wc, cy_raw - hc
                cx = wc + dx * cos_ta - dy * sin_ta
                cy = hc + dx * sin_ta + dy * cos_ta

                # Nucleus: peripheral position (pushed to wall by vacuole)
                # Real onion cells: nucleus pressed against a long wall (~75%)
                nuc_side = rng.choice(["top", "bottom", "top", "bottom",
                                       "top", "bottom", "left", "right"])
                # Real onion epidermal nuclei are 10–20 µm diameter
                # (Esau 1965 §6; Wayne 2009 Fig.3.1) → r ≈ 5–10 µm.
                # Previous 4–6 wpx underrepresented this; with internal
                # scale damping, DAPI peaked at 127/255 (≈50%) — way
                # below biological fluorescence brightness. Bump to 6–9
                # wpx so DAPI nuclei become unambiguously visible.
                nuc_r = rng.uniform(6, 9)
                if nuc_side == "top":
                    nuc_dx = rng.uniform(-cell_len * 0.3, cell_len * 0.3)
                    nuc_dy = -(row_width / 2 - self.wall_thickness - nuc_r - 1)
                elif nuc_side == "bottom":
                    nuc_dx = rng.uniform(-cell_len * 0.3, cell_len * 0.3)
                    nuc_dy = row_width / 2 - self.wall_thickness - nuc_r - 1
                elif nuc_side == "left":
                    nuc_dx = -(cell_len / 2 - self.wall_thickness - nuc_r - 1)
                    nuc_dy = rng.uniform(-row_width * 0.2, row_width * 0.2)
                else:
                    nuc_dx = cell_len / 2 - self.wall_thickness - nuc_r - 1
                    nuc_dy = rng.uniform(-row_width * 0.2, row_width * 0.2)

                # Rotate nucleus offset by cell angle
                ca = np.radians(cell_angle)
                cos_ca, sin_ca = np.cos(ca), np.sin(ca)
                nuc_rx = nuc_dx * cos_ca - nuc_dy * sin_ca
                nuc_ry = nuc_dx * sin_ca + nuc_dy * cos_ca

                # Cytoplasmic strands (0-2 per cell, sparse)
                n_strands = int(rng.choice([0, 0, 0, 1, 1, 2]))
                cell_data = {
                    "cx": cx, "cy": cy,
                    "length": cell_len,
                    "width": row_width,
                    "angle": cell_angle,
                    "nuc_x": cx + nuc_rx,
                    "nuc_y": cy + nuc_ry,
                    "nuc_r": nuc_r,
                    "nuc_aspect": rng.uniform(1.2, 1.8),  # lens-shaped
                    "vacuole_clarity": rng.uniform(0.85, 0.95),
                    "n_strands": n_strands,
                }
                for s in range(n_strands):
                    cell_data[f"strand_angle_{s}"] = float(rng.uniform(0, 2 * np.pi))
                cells.append(cell_data)

                x_pos += cell_len + self.wall_thickness
            y_pos += row_width_base + self.wall_thickness
            row_idx += 1

        self._cells = cells
        self.n_cells = len(cells)

    def _render_full(self):
        """Pre-render all channels at full resolution."""
        self._bf_full = self._render_bf()
        self._nuc_full = self._render_nuc()
        self._mem_full = self._render_mem()

    def _render_bf(self) -> np.ndarray:
        """Render brightfield image at internal resolution."""
        # Compressed palette — subtle contrast like real tissue.
        # Real iodine-on-onion (e.g. Esau 1965 Pl.II, Wayne 2009 Fig.3.1)
        # shows the vacuole interior as a near-clear pale-yellow wash,
        # cell walls as thin tan lines, and the nucleus as a deep amber
        # spot — not the dark brown we previously rendered.  Brighten
        # vacuoles substantially so vacuole pixels actually show up
        # when the BGR LUT is applied (tint_R=0.95 keeps highlights).
        if self.staining == "iodine":
            wall_color = 165
            vacuole_color = 225  # bright clear vacuole
            cyto_color = 200
            # nuc_color 110 was too dark — pre-LUT 110 → post-LUT
            # B≈86, G≈101, R≈112: read as near-black blob in 40x BF.
            # Real iodine-stained onion nucleus (Esau Pl.II): warm
            # amber, brightness ~140 grey, distinctly visible against
            # cytoplasm but not jet-black.
            nuc_color = 140
            tissue_bg = 200
        elif self.staining == "toluidine":
            wall_color = 145
            vacuole_color = 215
            cyto_color = 195
            nuc_color = 105
            tissue_bg = 195
        else:  # unstained — nearly transparent, very low contrast
            wall_color = 195
            vacuole_color = 225
            cyto_color = 215
            nuc_color = 205
            tissue_bg = 218

        self._tissue_bg = tissue_bg

        # Start with tissue base (middle lamella) — no glass-slide gaps
        img = np.full((self._ih, self._iw), float(tissue_bg), dtype=np.float32)

        # Subtle background texture
        bg_noise = self._noise_rng.normal(0, 1.5, (self.height, self.width)).astype(np.float32)
        if self.internal_scale > 1:
            bg_noise = cv2.resize(bg_noise, (self._iw, self._ih),
                                  interpolation=cv2.INTER_LINEAR)
        img += bg_noise

        # Draw each cell with per-cell intensity jitter
        cell_rng = np.random.default_rng(12345)
        for ci, cell in enumerate(self._cells):
            jitter = int(cell_rng.integers(-3, 4))
            self._render_cell_bf(img, cell, ci,
                                 wall_color + jitter,
                                 vacuole_color + jitter,
                                 cyto_color + jitter,
                                 nuc_color + jitter)

        # Junction thickening at wall meeting points
        self._add_junctions(img, wall_color)

        # Staining gradient artifact — darker near one edge (common real artifact)
        if self.staining != "unstained":
            grad_rng = np.random.default_rng(77771)
            grad_angle = grad_rng.uniform(0, 2 * np.pi)
            grad_strength = grad_rng.uniform(4.0, 10.0)
            # Linear gradient across the image
            yy, xx = np.mgrid[:self._ih, :self._iw]
            cx_mid, cy_mid = self._iw / 2, self._ih / 2
            grad = ((xx - cx_mid) * np.cos(grad_angle) +
                    (yy - cy_mid) * np.sin(grad_angle))
            grad = grad / max(self._iw, self._ih)  # normalize to [-0.5, 0.5]
            img -= (grad * grad_strength).astype(np.float32)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_cell_bf(self, img, cell, cell_idx, wall_color, vacuole_color,
                         cyto_color, nuc_color):
        """Render a single cell on the BF image with wavy walls.

        During plasmolysis, the protoplast shrinks inside the rigid cell wall,
        creating a visible gap filled with external solution (lighter than cyto).
        """
        s = self.internal_scale
        cx, cy = self._sf(cell["cx"]), self._sf(cell["cy"])
        half_l = self._sf(cell["length"] / 2)
        half_w = self._sf(cell["width"] / 2)
        angle = cell["angle"]
        wt = self._sf(self.wall_thickness)
        plasm = self._plasmolysis_level

        # Wavy outer wall contour
        outer_local = self._wavy_rect_contour(half_l, half_w, cell_idx, level=0)
        outer_pts = self._transform_contour(outer_local, cx, cy, angle)
        cv2.fillPoly(img, [outer_pts], wall_color)

        # Inner cell area — wall_thickness inset
        inner_half_l = half_l - wt
        inner_half_w = half_w - wt
        if inner_half_l <= 0 or inner_half_w <= 0:
            return

        inner_local = self._wavy_rect_contour(inner_half_l, inner_half_w,
                                               cell_idx, level=1)
        inner_pts = self._transform_contour(inner_local, cx, cy, angle)

        # Middle lamella — thin lighter line through wall center
        # creates the characteristic double-line effect at higher mag
        mid_half_l = (half_l + inner_half_l) / 2
        mid_half_w = (half_w + inner_half_w) / 2
        mid_local = self._wavy_rect_contour(mid_half_l, mid_half_w,
                                             cell_idx, level=3,
                                             amplitude_world=0.8)
        mid_pts = self._transform_contour(mid_local, cx, cy, angle)
        cv2.polylines(img, [mid_pts], True, float(wall_color + 12),
                      max(1, s // 2), cv2.LINE_AA)

        # Wall fibril lines (drawn before filling inner cell so they
        # appear only in the wall region)
        self._add_wall_fibrils(img, cell_idx, cx, cy,
                               half_l, half_w, inner_half_l, inner_half_w,
                               angle, wall_color)

        if plasm > 0.01:
            # Plasmolysis: periplasmic space (between wall and shrunken
            # protoplast) is filled with external salt solution.  In real
            # iodine-stained brightfield this space appears DARKER than
            # the cytoplasm because iodine doesn't accumulate there and
            # the index mismatch produces shadowing — NOT lighter as v1
            # rendered (lit. ref: plasmolysis BF micrographs, JXB 2017).
            periplasm_color = max(0, int(cyto_color) - 35)  # dark gap
            cv2.fillPoly(img, [inner_pts], periplasm_color)

            # Shrunken protoplast (elliptical)
            shrink = 1.0 - plasm * 0.4
            proto_half_l = inner_half_l * shrink
            proto_half_w = inner_half_w * shrink

            proto_center = (int(cx), int(cy))
            proto_axes = (max(2, int(proto_half_l)), max(2, int(proto_half_w)))

            # Bright refractile rim around protoplast (Becke line from
            # the cytoplasm/periplasmic-space refractive-index step).
            # ≥10% of dynamic range above the cyto baseline so it reads.
            rim_axes = (proto_axes[0] + max(2, s // 2),
                        proto_axes[1] + max(2, s // 2))
            rim_color = min(255, int(cyto_color) + 35)
            cv2.ellipse(img, proto_center, rim_axes,
                         angle, 0, 360, rim_color,
                         max(2, s // 2), cv2.LINE_AA)

            # Protoplast body (cytoplasm tone)
            cv2.ellipse(img, proto_center, proto_axes,
                         angle, 0, 360, cyto_color, -1, cv2.LINE_AA)
            cyto_thick_int = max(2, s)
            vac_axes = (max(1, int(proto_half_l - cyto_thick_int)),
                        max(1, int(proto_half_w - cyto_thick_int)))
            cv2.ellipse(img, proto_center, vac_axes,
                         angle, 0, 360, vacuole_color, -1, cv2.LINE_AA)

            # Hechtian strands: thin membrane tubules connecting the
            # retracted protoplast to the cell wall. Real BF shows 3–8
            # *faint* dark threads at the resolution limit — barely
            # visible (Oparka 1994, Plant Cell Environ.; Lang 2014).
            # v2 drew them as bold dark arrows (~2 px thick, contrast
            # ~25 below cyto). v3: thinner (1 px even at internal_scale
            # ≥ 4), lower contrast (~12 below cyto), random-length so
            # most don't reach the wall.
            strand_rng = np.random.default_rng(cell_idx * 8753 + 6661)
            n_strands_h = max(3, int(plasm * 8))
            strand_color = max(0, int(cyto_color) - 12)
            for hi in range(n_strands_h):
                a = strand_rng.uniform(0, 2 * np.pi)
                ca_h, sa_h = np.cos(a), np.sin(a)
                # Start on protoplast surface
                p0x = cx + proto_axes[0] * ca_h
                p0y = cy + proto_axes[1] * sa_h
                # End on inner-wall surface (use inner half dims rotated)
                ang_rad = np.radians(angle)
                cos_w, sin_w = np.cos(ang_rad), np.sin(ang_rad)
                # Approximate inner-wall radius along this direction
                local_dx = ca_h * cos_w + sa_h * sin_w
                local_dy = -ca_h * sin_w + sa_h * cos_w
                # Project to inner-rectangle boundary
                if abs(local_dx) > 1e-6:
                    tx = inner_half_l / abs(local_dx)
                else:
                    tx = 1e9
                if abs(local_dy) > 1e-6:
                    ty = inner_half_w / abs(local_dy)
                else:
                    ty = 1e9
                t_wall = min(tx, ty)
                p1x = cx + t_wall * (ca_h * cos_w * cos_w + sa_h * sin_w * cos_w
                                     - sa_h * cos_w * sin_w + ca_h * sin_w * sin_w)
                p1y = cy + t_wall * (ca_h * cos_w * sin_w + sa_h * sin_w * sin_w
                                     + sa_h * cos_w * cos_w - ca_h * sin_w * cos_w)
                # Fallback simpler projection (safer): march along ca/sa.
                # Truncate length: only a fraction of strands fully
                # bridge to the wall (random uniform 0.55–1.0 of full).
                length_frac = float(strand_rng.uniform(0.55, 1.0))
                p1x = cx + ca_h * t_wall * length_frac
                p1y = cy + sa_h * t_wall * length_frac
                # Width 1 px regardless of internal_scale: real Hechtian
                # strands are sub-resolution.
                cv2.line(img, (int(p0x), int(p0y)), (int(p1x), int(p1y)),
                         float(strand_color), 1, cv2.LINE_AA)
        else:
            # Normal turgid state
            cv2.fillPoly(img, [inner_pts], cyto_color)

            # Vacuole (inset further — thin cytoplasmic layer)
            cyto_thickness = self._sf(2.0)
            vac_half_l = inner_half_l - cyto_thickness
            vac_half_w = inner_half_w - cyto_thickness
            if vac_half_l > 0 and vac_half_w > 0:
                vac_local = self._wavy_rect_contour(vac_half_l, vac_half_w,
                                                     cell_idx, level=2)
                vac_pts = self._transform_contour(vac_local, cx, cy, angle)
                cv2.fillPoly(img, [vac_pts], vacuole_color)

                # Vacuole texture: low-frequency noise + inclusions
                self._add_vacuole_texture(img, vac_pts, cell_idx,
                                          vacuole_color)

            # Cytoplasmic strands crossing vacuole
            n_strands = cell.get("n_strands", 0)
            if n_strands > 0 and vac_half_l > 5 * s:
                nuc_ix = self._s(cell["nuc_x"])
                nuc_iy = self._s(cell["nuc_y"])
                for si in range(n_strands):
                    sa = cell.get(f"strand_angle_{si}", 0)
                    length = max(vac_half_l, vac_half_w) * 0.9
                    p0 = (nuc_ix, nuc_iy)
                    p1 = (int(nuc_ix + length * np.cos(sa)),
                           int(nuc_iy + length * np.sin(sa)))
                    cv2.line(img, p0, p1, cyto_color, max(1, s // 2),
                             cv2.LINE_AA)

        # Nucleus (lens-shaped ellipse at peripheral position).
        # Add a starch-granule cluster (leucoplasts) around the nucleus —
        # a defining feature of iodine-stained onion epidermis: dark
        # amber dots concentrated near the nuclear envelope (Esau 1965
        # Pl.II; Wayne 2009 Fig.3.1).  Then chromatin texture on the
        # nucleus body so it reads as biological tissue, not flat fill.
        nuc_x_raw, nuc_y_raw = cell["nuc_x"], cell["nuc_y"]
        if plasm > 0.01:
            nuc_x_raw = cell["cx"] + (nuc_x_raw - cell["cx"]) * (1.0 - plasm * 0.3)
            nuc_y_raw = cell["cy"] + (nuc_y_raw - cell["cy"]) * (1.0 - plasm * 0.3)
        nuc_x = self._s(nuc_x_raw)
        nuc_y = self._s(nuc_y_raw)
        nuc_r = self._s(cell["nuc_r"])
        nuc_r2 = max(2, int(nuc_r / cell["nuc_aspect"]))

        # Leucoplasts (starch-bearing plastids).  Real iodine-stained
        # onion epidermis at 40x BF shows 0–3 *very faint* sub-resolution
        # amber spots scattered in the cytoplasm — not a halo of dots
        # tightly packed around the nucleus.  v3 drew 4–10 dots within
        # 2× nucleus radius, contrast +25 above nucleus colour, which
        # read as a perinuclear "ant trail" — an artificial-looking
        # signature that doesn't exist in real micrographs (Esau 1965
        # Pl.II; Wayne 2009 Fig.3.1; Microscopy-UK April 2011 onion
        # plate).  v4: 0–3 leucoplasts, scattered anywhere in the
        # cytoplasm (not anchored to nucleus), 1 internal-px each,
        # contrast +12 above nucleus colour so they read as faint
        # dots not hard discs.
        if self.staining == "iodine" and plasm < 0.5:
            leuco_rng = np.random.default_rng(cell_idx * 5279 + 13337)
            n_leuco = int(leuco_rng.integers(0, 4))
            # Pick scatter positions across the cell interior, not
            # around the nucleus.
            inner_l_int = inner_half_l * 0.85
            inner_w_int = inner_half_w * 0.85
            for _ in range(n_leuco):
                # Local cytoplasm coords, then rotate into world.
                lx_loc = leuco_rng.uniform(-inner_l_int, inner_l_int)
                ly_loc = leuco_rng.uniform(-inner_w_int, inner_w_int)
                ang_l = np.radians(angle)
                lx = int(cx + lx_loc * np.cos(ang_l) - ly_loc * np.sin(ang_l))
                ly = int(cy + lx_loc * np.sin(ang_l) + ly_loc * np.cos(ang_l))
                lr = max(1, int(self._sf(leuco_rng.uniform(0.4, 0.9))))
                if 0 <= lx < img.shape[1] and 0 <= ly < img.shape[0]:
                    cv2.circle(img, (lx, ly), lr,
                               float(max(0, int(nuc_color) + 12)),
                               -1, cv2.LINE_AA)

        cv2.ellipse(img, (nuc_x, nuc_y), (nuc_r, nuc_r2),
                     angle, 0, 360, nuc_color, -1, cv2.LINE_AA)

        # Chromatin texture: 3–6 condensed patches inside the nucleus
        # break the smooth-disk look that read as "drawn ellipse".
        chrom_rng = np.random.default_rng(cell_idx * 9421 + 21341)
        n_chrom = int(chrom_rng.integers(3, 7))
        for _ in range(n_chrom):
            cdx = chrom_rng.uniform(-0.6, 0.6) * nuc_r
            cdy = chrom_rng.uniform(-0.6, 0.6) * nuc_r2
            cr = max(1, int(self._sf(chrom_rng.uniform(0.6, 1.3))))
            ang_local = np.radians(angle)
            cx_local = int(nuc_x + cdx * np.cos(ang_local) - cdy * np.sin(ang_local))
            cy_local = int(nuc_y + cdx * np.sin(ang_local) + cdy * np.cos(ang_local))
            if 0 <= cx_local < img.shape[1] and 0 <= cy_local < img.shape[0]:
                cv2.circle(img, (cx_local, cy_local), cr,
                           float(max(0, int(nuc_color) - 15)),
                           -1, cv2.LINE_AA)

        # Nucleolus (denser darker spot, ~1/3 nucleus radius)
        cv2.circle(img, (nuc_x, nuc_y), max(1, nuc_r // 3),
                   max(0, nuc_color - 25), -1)

    def _add_vacuole_texture(self, img, vac_pts, cell_idx, vacuole_color):
        """Add low-frequency noise and small tonoplast inclusions to vacuole."""
        bx0, by0 = vac_pts.min(axis=0)
        bx1, by1 = vac_pts.max(axis=0)
        bw, bh = int(bx1 - bx0), int(by1 - by0)
        if bw < 8 or bh < 8:
            return
        # Unstained vacuoles are completely clear — skip texture
        if self.staining == "unstained":
            return

        bx0i, by0i = int(bx0), int(by0)
        rng = np.random.default_rng(cell_idx * 4217 + 9973)

        # Low-frequency noise (small image upscaled with bicubic)
        nw = max(2, bw // 20)
        nh = max(2, bh // 20)
        noise_small = rng.normal(0, 3.0, (nh, nw)).astype(np.float32)
        noise_up = cv2.resize(noise_small, (bw, bh),
                              interpolation=cv2.INTER_CUBIC)

        # Mask to vacuole polygon
        mask = np.zeros((bh, bw), dtype=np.uint8)
        shifted = (vac_pts - np.array([bx0i, by0i])).astype(np.int32)
        cv2.fillPoly(mask, [shifted], 255)

        # Clip to image bounds
        iy0 = max(0, by0i)
        ix0 = max(0, bx0i)
        iy1 = min(img.shape[0], by0i + bh)
        ix1 = min(img.shape[1], bx0i + bw)
        if iy1 <= iy0 or ix1 <= ix0:
            return
        ny0, nx0 = iy0 - by0i, ix0 - bx0i
        ny1 = ny0 + (iy1 - iy0)
        nx1 = nx0 + (ix1 - ix0)

        roi = img[iy0:iy1, ix0:ix1]
        m = mask[ny0:ny1, nx0:nx1] > 0
        roi[m] += noise_up[ny0:ny1, nx0:nx1][m]

        # 1-3 sparse inclusions (tonoplast vesicles)
        n_incl = rng.integers(1, 4)
        for _ in range(n_incl):
            ix = int(rng.integers(bx0i + bw // 4, max(bx0i + bw // 4 + 1,
                                                       bx0i + 3 * bw // 4)))
            iy = int(rng.integers(by0i + bh // 4, max(by0i + bh // 4 + 1,
                                                       by0i + 3 * bh // 4)))
            r = int(rng.integers(2, 5))
            if 0 <= iy < img.shape[0] and 0 <= ix < img.shape[1]:
                cv2.circle(img, (ix, iy), r,
                           float(vacuole_color - 12), -1, cv2.LINE_AA)

    def _add_wall_fibrils(self, img, cell_idx, cx, cy,
                          half_l, half_w, inner_half_l, inner_half_w,
                          angle, wall_color):
        """Draw short diagonal fibril segments in wall (crossed-polylamellate).

        Real onion cell walls have cellulose microfibrils at ~±45° to
        the cell long axis, creating a herringbone/cross-hatch pattern.
        """
        rng = np.random.default_rng(cell_idx * 6131 + 8887)
        n_fibrils = int(rng.integers(6, 14))
        wall_band = half_w - inner_half_w  # wall thickness in internal px

        for _ in range(n_fibrils):
            # Random position within wall region
            side = rng.choice([-1, 1])
            wall_mid = (half_w + inner_half_w) / 2 * side
            wall_range = wall_band * 0.35
            offset_y = wall_mid + rng.uniform(-wall_range, wall_range)
            offset_x = rng.uniform(-half_l * 0.85, half_l * 0.85)

            # Short diagonal segment at ±45° (crossed-polylamellate)
            fibril_angle = rng.choice([-1, 1]) * np.radians(rng.uniform(35, 55))
            seg_len = wall_band * rng.uniform(0.6, 1.2)
            dx = seg_len * np.cos(fibril_angle)
            dy = seg_len * np.sin(fibril_angle)

            endpoints = np.array([
                [offset_x - dx / 2, offset_y - dy / 2],
                [offset_x + dx / 2, offset_y + dy / 2],
            ], dtype=np.float32)
            pts = self._transform_contour(endpoints, cx, cy, angle)

            intensity = float(wall_color + int(rng.integers(-8, 9)))
            cv2.line(img, tuple(pts[0]), tuple(pts[1]),
                     intensity, 1, cv2.LINE_AA)

    def _add_junctions(self, img, wall_color):
        """Subtle wall thickening at three-cell junctions.

        v3 drew dark discs of radius ~0.6× wall_thickness at every
        hexagonal vertex with `wall_color - 15` contrast — at 40x
        these read as 3D balls glued to wall corners (ball-and-stick
        cartoon look).  Real iodine-stained onion epidermis (Esau
        1965 Pl.II; Wayne 2009 Fig.3.1) shows the middle lamella as
        a continuous thin tan line; three-cell junctions have a
        small extra darkening because three anticlinal walls sum
        in the optical path, not a discrete circle.

        v4: shrink radius to ~0.25× wall_thickness (sub-resolution
        at viewport scale) and drop contrast to wall_color - 5 so
        the spot blends into the wall texture rather than reading
        as a separate object.
        """
        r = max(1, int(self._sf(self.wall_thickness) * 0.25))
        junc_color = float(wall_color - 5)

        for ci, cell in enumerate(self._cells):
            cx, cy = self._sf(cell["cx"]), self._sf(cell["cy"])
            half_l = self._sf(cell["length"] / 2)
            half_w = self._sf(cell["width"] / 2)
            angle = cell["angle"]

            # Compute taper (same seed as contour function)
            taper_rng = np.random.default_rng(ci * 1237 + 99991)
            taper = half_w * float(taper_rng.uniform(0.4, 0.65))
            taper = min(taper, half_l * 0.4)

            # 6 hexagonal vertices
            corners = np.array([
                [-half_l + taper, -half_w],   # TL
                [half_l - taper, -half_w],    # TR
                [half_l, 0],                   # R tip
                [half_l - taper, half_w],     # BR
                [-half_l + taper, half_w],    # BL
                [-half_l, 0],                  # L tip
            ], dtype=np.float32)
            pts = self._transform_contour(corners, cx, cy, angle)

            for px, py in pts:
                if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]:
                    cv2.circle(img, (int(px), int(py)), r, junc_color, -1)

    def _render_nuc(self) -> np.ndarray:
        """Render DAPI nuclear stain at internal resolution.

        Plant nuclei under DAPI show clear ovoid bodies (10–20 µm)
        with prominent nucleolus and visible chromatin patches.
        Previous render: tiny smooth ellipses, peak channel
        intensity 127/255 (half saturated) — read as faint dots.
        v3: bumped baseline intensity, added chromatin condensation
        patches (heterochromatin) and noisier nuclear periphery.
        """
        img = np.zeros((self._ih, self._iw), dtype=np.float32)
        s = self.internal_scale

        for ci, cell in enumerate(self._cells):
            nuc_x = self._s(cell["nuc_x"])
            nuc_y = self._s(cell["nuc_y"])
            nuc_r = self._s(cell["nuc_r"])
            nuc_r2 = max(2, int(nuc_r / cell["nuc_aspect"]))
            angle = cell["angle"]

            # Bright nuclear body — saturated DAPI signal
            intensity = self.rng.uniform(220, 252)
            cv2.ellipse(img, (nuc_x, nuc_y), (nuc_r, nuc_r2),
                         angle, 0, 360, intensity, -1, cv2.LINE_AA)

            # Brighter nucleolus
            cv2.circle(img, (nuc_x, nuc_y), max(1, nuc_r // 3),
                       min(255, intensity + 8), -1)

            # Heterochromatin patches: 4–8 brighter spots inside the
            # nucleus break the smooth-disc look (DAPI has 2–3x signal
            # from condensed chromatin vs euchromatin).
            chrom_rng = np.random.default_rng(ci * 6473 + 19381)
            n_patch = int(chrom_rng.integers(4, 9))
            for _ in range(n_patch):
                pdx = chrom_rng.uniform(-0.7, 0.7) * nuc_r
                pdy = chrom_rng.uniform(-0.7, 0.7) * nuc_r2
                pr = max(1, int(self._sf(chrom_rng.uniform(0.4, 1.1))))
                ang_l = np.radians(angle)
                px = int(nuc_x + pdx * np.cos(ang_l) - pdy * np.sin(ang_l))
                py = int(nuc_y + pdx * np.sin(ang_l) + pdy * np.cos(ang_l))
                if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]:
                    cv2.circle(img, (px, py), pr,
                               float(min(255, intensity + 6)),
                               -1, cv2.LINE_AA)

        img += 4.0
        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_mem(self) -> np.ndarray:
        """Render Calcofluor White cell walls at internal resolution.

        Real Calcofluor-White on plant walls (Hughes & McCully 1975)
        shows a bright continuous wall outline with brighter
        accumulation at three-cell junctions and a pronounced
        gradient through the wall (brighter at the middle lamella,
        dimmer at the protoplast face). v2 painted walls as flat
        uniform polygons → segmented "barcode" look at low mag and
        knife-edge polygons at high mag. v3 paints two concentric
        bands so the wall has a brighter midline + dimmer borders,
        and the per-cell intensity variation is reduced so adjacent
        cells share a wall lamella rather than alternating brightness.
        """
        s = self.internal_scale
        # Dim base for faint middle lamella fluorescence
        img = np.full((self._ih, self._iw), 18.0, dtype=np.float32)
        # Tiny background autofluorescence noise so empty regions don't
        # read as pure black under any brightness slider.
        bg_noise = self._noise_rng.normal(0, 1.5, (self.height, self.width)).astype(np.float32)
        if self.internal_scale > 1:
            bg_noise = cv2.resize(bg_noise, (self._iw, self._ih),
                                  interpolation=cv2.INTER_LINEAR)
        img += bg_noise

        cell_rng = np.random.default_rng(54321)
        for ci, cell in enumerate(self._cells):
            cx, cy = self._sf(cell["cx"]), self._sf(cell["cy"])
            half_l = self._sf(cell["length"] / 2)
            half_w = self._sf(cell["width"] / 2)
            wt = self._sf(self.wall_thickness)
            angle = cell["angle"]

            # Wavy contours (same level seeds as BF for consistency)
            outer_local = self._wavy_rect_contour(half_l, half_w, ci, level=0)
            outer_pts = self._transform_contour(outer_local, cx, cy, angle)

            inner_half_l = half_l - wt
            inner_half_w = half_w - wt
            if inner_half_l <= 0 or inner_half_w <= 0:
                cv2.fillPoly(img, [outer_pts], 200)
                continue

            inner_local = self._wavy_rect_contour(inner_half_l, inner_half_w,
                                                   ci, level=1)
            inner_pts = self._transform_contour(inner_local, cx, cy, angle)

            # Outer wall band (dimmer)
            outer_intensity = float(140 + cell_rng.normal(0, 8))
            cv2.fillPoly(img, [outer_pts], np.clip(outer_intensity, 110, 180))

            # Middle lamella band (brighter — Calcofluor binds cellulose
            # densest here). Thin inset between outer and inner.
            mid_in_half_l = half_l - wt * 0.35
            mid_in_half_w = half_w - wt * 0.35
            mid_in_local = self._wavy_rect_contour(mid_in_half_l, mid_in_half_w,
                                                     ci, level=4,
                                                     amplitude_world=1.0)
            mid_in_pts = self._transform_contour(mid_in_local, cx, cy, angle)
            mid_intensity = float(195 + cell_rng.normal(0, 5))
            cv2.fillPoly(img, [mid_in_pts], np.clip(mid_intensity, 175, 215))

            # Inner wall band — gradient back down to inner cell boundary.
            mid_inset = (mid_in_half_l + inner_half_l) / 2
            mid_inset_w = (mid_in_half_w + inner_half_w) / 2
            mid_inner_local = self._wavy_rect_contour(mid_inset, mid_inset_w,
                                                       ci, level=5,
                                                       amplitude_world=1.0)
            mid_inner_pts = self._transform_contour(mid_inner_local, cx, cy, angle)
            cv2.fillPoly(img, [mid_inner_pts],
                         float(np.clip(150 + cell_rng.normal(0, 6), 125, 175)))

            # Cell interior (vacuole) — empty/dark
            cv2.fillPoly(img, [inner_pts], 0)

        # Bright junction spots (3-way wall meeting points)
        self._add_calcofluor_junctions(img)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _add_calcofluor_junctions(self, img):
        """Subtle wall-thickening at tricellular vertices.

        Real Calcofluor on onion epidermis stains the wall *evenly*
        (Zhang et al. 2016 PMC9678952; Hughes & McCully 1975) — there
        is no discrete bright spot at three-cell junctions, only a
        slight extra thickness because three anticlinal walls converge
        in the optical path. v3 painted ~LUT-max (235/255) discs of
        radius ~0.55× wall_thickness, which read as a ball-and-stick
        molecular cartoon: each cell rendered as a hexagon outlined
        by white snowballs at every vertex.

        v4: drop the brightness to ~1.05× the mid-lamella mean (so
        junctions blend into the wall) and shrink the radius to
        ~0.25× wall_thickness so the spot stays sub-resolution at
        viewport scale. With internal_scale=4 and wall_thickness=7,
        r drops from 15 internal-px → 7 internal-px = <2 viewport-px.
        Same junction-LUT-max pattern flagged in REALISM_LESSONS.md
        and previously fixed for voronoi (standalone commit 9d37266).
        """
        r = max(2, int(self._sf(self.wall_thickness) * 0.25))
        # 1.05× the mid-lamella band (195) → 205, well below the
        # outer-wall band's brightest excursion (~215). Subtle.
        junc_color = 205.0
        for ci, cell in enumerate(self._cells):
            cx, cy = self._sf(cell["cx"]), self._sf(cell["cy"])
            half_l = self._sf(cell["length"] / 2)
            half_w = self._sf(cell["width"] / 2)
            angle = cell["angle"]
            taper_rng = np.random.default_rng(ci * 1237 + 99991)
            taper = half_w * float(taper_rng.uniform(0.4, 0.65))
            taper = min(taper, half_l * 0.4)
            corners = np.array([
                [-half_l + taper, -half_w], [half_l - taper, -half_w],
                [half_l, 0], [half_l - taper, half_w],
                [-half_l + taper, half_w], [-half_l, 0],
            ], dtype=np.float32)
            pts = self._transform_contour(corners, cx, cy, angle)
            for px, py in pts:
                if 0 <= px < img.shape[1] and 0 <= py < img.shape[0]:
                    cv2.circle(img, (int(px), int(py)), r, junc_color,
                               -1, cv2.LINE_AA)

    # ── Snap frame ──

    def _render_for_mode(self, mode):
        """Return full-resolution BGR image for the active channel.

        BF iodine renders with the characteristic amber/yellow-brown tint
        of iodine-stained onion epidermis (deep brown nucleus, golden
        walls). BF toluidine renders with a violet-blue tint. Unstained
        and fluorescence channels stay neutral grey / single-band BGR.
        """
        if mode == 0:
            gray = self._bf_full
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
            if self.staining == "iodine":
                # Amber-brown LUT in BGR (B, G, R) multipliers.
                # v3: previous (0.50, 0.78, 1.05) gave R/B ≈ 2.1 — vivid
                # tangerine.  Real Lugol's-on-onion at 40x BF measured
                # R/B ≈ 1.25–1.4 (Wayne 2009 Pl.3.1; Esau 1965 Pl.II;
                # PlantingScience #onion-iodine reference photos).
                # Pull B up + R down so the pale vacuole reads as cream,
                # not orange, while the nucleus still reads warm amber.
                tint = np.array([0.78, 0.92, 1.02], dtype=np.float32)
            elif self.staining == "toluidine":
                # Toluidine blue: pH-dependent metachromasia. Soften v2
                # "neon purple" toward biological violet-blue.
                tint = np.array([1.05, 0.78, 0.95], dtype=np.float32)
            else:
                tint = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            return np.clip(bgr * tint, 0, 255).astype(np.uint8)

        if mode == 1:
            gray = self._nuc_full
        elif mode == 2:
            gray = self._mem_full
        elif mode in self._extra_channels:
            gray = self._extra_channels[mode].get("image", self._bf_full)
        else:
            gray = self._bf_full
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def apply_salt(self, concentration: float = 0.5):
        """Apply hypertonic salt solution to induce plasmolysis.

        Args:
            concentration: NaCl concentration (0.0 = water, 1.0 = saturated).
                          Plasmolysis onset at ~0.3, full at ~0.8.
        """
        self._plasmolysis_target = min(1.0, max(0.0, (concentration - 0.2) / 0.6))

    def apply_water(self):
        """Wash with distilled water to reverse plasmolysis (deplasmolysis)."""
        self._plasmolysis_target = 0.0

    def step(self, dt: float = 1.0):
        """Advance plasmolysis/deplasmolysis toward target level."""
        # Z-drift
        self._accumulate_z_drift(dt)

        if abs(self._plasmolysis_level - self._plasmolysis_target) > 0.001:
            if self._plasmolysis_level < self._plasmolysis_target:
                self._plasmolysis_level = min(
                    self._plasmolysis_target,
                    self._plasmolysis_level + self._plasmolysis_rate * dt,
                )
            else:
                self._plasmolysis_level = max(
                    self._plasmolysis_target,
                    self._plasmolysis_level - self._plasmolysis_rate * 0.7 * dt,
                )
            # Re-render to show plasmolysis changes
            self._render_full()

    def update(self, dt: float = 0.016):
        pass

    def reset(self, seed: int = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._noise_rng = np.random.default_rng(seed + 5555)
            self._generate_cells()
            self._render_full()

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        # Count cells visible in current FOV
        obj = self.current_objectiv
        if obj == 100:
            fov = 64
        elif obj == 40:
            fov = 128
        elif obj == 20:
            fov = 256
        else:
            fov = self.width

        cx = int(self.camera_offset[0]) + self.viewport_width // 2
        cy = int(self.camera_offset[1]) + self.viewport_height // 2
        half = fov // 2
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(self.width, x0 + fov)
        y1 = min(self.height, y0 + fov)

        visible_cells = []
        for i, cell in enumerate(self._cells):
            if x0 <= cell["cx"] <= x1 and y0 <= cell["cy"] <= y1:
                visible_cells.append(i)

        # Cell dimensions
        lengths = [self._cells[i]["length"] for i in visible_cells]
        widths = [self._cells[i]["width"] for i in visible_cells]

        return {
            "n_cells_total": self.n_cells,
            "n_cells_visible": len(visible_cells),
            "mean_cell_length": float(np.mean(lengths)) if lengths else 0,
            "mean_cell_width": float(np.mean(widths)) if widths else 0,
            "wall_thickness": self.wall_thickness,
            "staining": self.staining,
            "tissue_angle": self._tissue_angle,
            "plasmolysis_level": round(self._plasmolysis_level, 3),
            "cell_positions": [
                {"x": self._cells[i]["cx"], "y": self._cells[i]["cy"],
                 "nuc_x": self._cells[i]["nuc_x"], "nuc_y": self._cells[i]["nuc_y"],
                 "length": self._cells[i]["length"], "width": self._cells[i]["width"]}
                for i in visible_cells
            ],
        }

    def _finalize_output(self, viewport):
        """Preserve BGR so iodine amber tint survives the pipeline."""
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    def add_channel(self, channel_id, name, filter_label, led_label, image=None):
        self._extra_channels[channel_id] = {
            "name": name, "filter": filter_label,
            "led": led_label, "image": image,
        }
