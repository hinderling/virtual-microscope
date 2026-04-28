"""
Hemocytometer Simulator — Neubauer counting chamber.

Simulates a hemocytometer (cell counting chamber) for cell concentration
measurement. Renders a top-down view of the Neubauer improved grid with
cells scattered randomly.

Key concepts:
  - 3×3 mm total ruled area, viewed through microscope
  - Center 1×1 mm square divided into 25 groups (5×5 grid of group squares)
  - 4 corner squares (each 1×1 mm) used for counting (at 10x, these are
    the large L-shaped squares; here we use the 4 corner group squares
    of the center area)
  - Standard protocol: count cells in 4 corner squares of center grid
  - Concentration = (total count / 4) × dilution_factor × 10^4 cells/mL

Grid rendering:
  - World = 512×512 pixels representing ~3mm × 3mm field
  - Thick border lines around 1mm squares
  - Medium lines for 0.25mm subdivisions
  - Fine lines for 0.05mm subdivisions (in center)
  - Triple-ruled lines (characteristic of Neubauer chamber)

Channels:
  - BF (mode 0): phase contrast — grid lines dark, cells as bright/dark circles
  - Trypan blue (mode 1): dead cells bright (absorbed dye), live cells dim

Devices: Camera + Objective + Channel
"""

import numpy as np
import cv2
from typing import Optional


# ── Grid constants ──────────────────────────────────────────────────────
# Pixels per mm at our scale: 512px / 3mm ≈ 170.7 px/mm
PX_PER_MM = 512 / 3.0
GRID_ORIGIN = int(PX_PER_MM)  # 1mm from edge = start of center 1mm square
GRID_SIZE = int(PX_PER_MM)    # 1mm = ~171 pixels

# Line colors / intensities (grayscale; broadcast to BGR at render time)
# v4 Bright-Line tuning: real Marshall AHC Bright-Line chambers (Marshall
# Bright-Line manual, Hausser Scientific) have FINE reflective etched lines
# that read as a soft mid-grey on illuminated backgrounds — the heavy black
# bars in v3 were a cartoon. We push the heavy borders lighter (50→105),
# halve their thickness, and lighten the medium/fine grids correspondingly
# so cells aren't drowned by the lattice.
LINE_THICK = 105     # Heavy border lines (1mm) — soft grey, was 50 (too dark)
LINE_MEDIUM = 145    # Medium subdivision lines (0.25mm / 0.2mm)
LINE_FINE = 175      # Fine subdivision lines (0.05mm in centre)
CHAMBER_BG = 215     # Bright illuminated background (Köhler-lit chamber)
CELL_LIVE = 235      # Live cell (bright, refractile)
CELL_DEAD_BF = 130   # Dead cell in plain BF (darker grey, no dye)

# Trypan-blue dye colors (BGR — OpenCV convention).  Real trypan-blue under
# brightfield: live cells are clear/bright; dead cells appear as dark
# navy-blue filled disks (typical hex ~#1f2a78 → BGR ~ (120, 42, 31)).
TB_DEAD_BODY = np.array([135, 55, 30], dtype=np.float32)   # mid-blue body
TB_DEAD_CORE = np.array([105, 35, 18], dtype=np.float32)   # darker core (chromatin)
TB_DEAD_RIM  = np.array([85, 25, 12], dtype=np.float32)    # darkest rim


class HemocytometerSim:
    """Simulates a hemocytometer counting chamber.

    Parameters
    ----------
    n_cells : int
        Total number of cells in the chamber.
    viability : float
        Fraction of live cells (0.0-1.0).
    cell_radius_range : tuple
        (min, max) cell radius in pixels.
    dilution_factor : int
        Dilution factor used (e.g., 2 for 1:2 dilution).
    clump_fraction : float
        Fraction of cells that form clumps (0.0-1.0). When > 0, some
        cells are placed in tight clusters of 2-4 touching cells.
        Common artifact in real counting (under-trypsinized cultures).
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_cells: int = 700,
        viability: float = 0.85,
        cell_radius_range: tuple = (3, 7),
        dilution_factor: int = 2,
        clump_fraction: float = 0.0,
        seed: int = 42,
    ):
        # v4 default density: was n_cells=150 (≈17 cells per 1×1 mm corner
        # square — well below the standard countable range of 25-250
        # cells/sq, equivalent to 1.7×10⁵ cells/mL pre-dilution). Real
        # cultures count at the ~10⁶ cells/mL recommendation (Marshall
        # AHC Bright-Line manual; Strober 2001 Curr Protoc Immunol Trypan
        # Blue exclusion), giving ~80-100 cells/sq. n_cells=700 yields
        # ~78/sq (typical), which reads as a properly loaded chamber.
        self.rng = np.random.RandomState(seed)
        self.seed = seed
        self.n_cells = n_cells
        self.viability = viability
        self.cell_radius_range = cell_radius_range
        self.dilution_factor = dilution_factor
        self.clump_fraction = clump_fraction

        # World dimensions
        self.width = 512
        self.height = 512
        self.viewport_width = 512
        self.viewport_height = 512

        # Camera / bridge attributes
        self.pixel_dtype = np.uint8
        self.camera_offset = [0, 0]
        self.objective_state = 0
        self.state_devices = {}
        self.mode = 0
        # RGB mode — both channels return (H, W, 3) BGR.  Trypan-blue is a
        # brightfield method (dye-stained cells appear navy on a bright
        # background), so colour is essential to read it correctly.
        self.rgb_mode = True

        # Grid geometry: 3×3 grid of 1mm squares
        # The 4 corner 1mm squares are the standard counting areas
        # Center 1mm square has finer subdivisions (for platelet/RBC counting)
        self._mm_size = PX_PER_MM  # pixels per 1mm square

        # The 4 corner counting squares (each 1mm × 1mm = ~171 × 171 px)
        mm = self._mm_size
        self._corner_squares = [
            (0, 0, mm, mm),                        # top-left
            (2*mm, 0, 3*mm, mm),                   # top-right
            (0, 2*mm, mm, 3*mm),                   # bottom-left
            (2*mm, 2*mm, 3*mm, 3*mm),              # bottom-right
        ]

        # Generate cells
        self._cells = []
        self._generate_cells()

        # Pre-render
        self._bf_image = None
        self._tb_image = None  # trypan blue channel
        self._render_all()

    def _generate_cells(self):
        """Generate cell positions within the full ruled area."""
        self._cells = []
        min_r, max_r = self.cell_radius_range
        margin = 10

        # Determine how many cells go into clumps
        n_clumped = int(self.n_cells * self.clump_fraction)
        n_single = self.n_cells - n_clumped

        placed = 0

        def _place_cell(x, y, radius, is_clumped=False):
            nonlocal placed
            is_live = self.rng.random() < self.viability
            # v4: per-cell radius jitter on top of the requested radius.
            # Real suspensions show ~20-30% size scatter from the median
            # (cell-cycle stage, daughter vs parent, occasional doublets).
            # We also throw in occasional outliers (small debris, large
            # leukocytes) at low probability so the FOV doesn't read as a
            # monodisperse bead suspension.
            r_jitter = self.rng.normal(1.0, 0.18)  # σ=18% radius scatter
            r_jitter = float(np.clip(r_jitter, 0.55, 1.55))
            radius = max(2.0, radius * r_jitter)
            # 4% of cells are large outliers (e.g. WBCs in a blood mix, or
            # large viable cells); 4% are small (apoptotic shrinkage, debris).
            roll = self.rng.random()
            if roll < 0.04:
                radius *= self.rng.uniform(1.4, 1.8)
            elif roll < 0.08:
                radius *= self.rng.uniform(0.45, 0.7)
            # Ellipse axes: cells in suspension are mostly round but show
            # 5-15% aspect-ratio scatter (and dead cells often more so as
            # the membrane crenates).  Scale axes around `radius`.
            ecc = self.rng.uniform(0.85, 1.0) if is_live else self.rng.uniform(0.75, 1.0)
            if self.rng.random() < 0.5:
                ax_a, ax_b = radius, radius * ecc
            else:
                ax_a, ax_b = radius * ecc, radius
            self._cells.append({
                "x": float(x), "y": float(y),
                "radius": float(radius),
                "axes": (float(ax_a), float(ax_b)),
                "angle": float(self.rng.uniform(0, 180)),
                "is_live": is_live,
                "idx": placed,
                # Tightened spread (was [0.85, 1.0]): live-cell body
                # brightness near-uniform helps Hough/segmentation lock
                # on; dead cells still vary via dye_intensity.
                "brightness": self.rng.uniform(0.95, 1.0) if is_live
                              else self.rng.uniform(0.85, 1.0),
                # Per-cell dye uptake (dead cells): real cultures show a
                # WIDE spread from pale lavender (recently permeabilised,
                # low Trypan accumulation) through mid-blue to deep navy
                # (long dead, full intracellular Trypan binding).  v3
                # used (0.7, 1.1) which clustered near deep navy; v4
                # used Beta(2,1.4) over [0.35, 1.20] which produced a
                # ~15% pale tail.  v5 lifts the lower bound to 0.55:
                # the very-pale tail at k≤0.5 produced cells with
                # luminance ~130 against background ~190 — an analyst
                # would call those "ambiguous" and exclude rather than
                # call dead, so they shouldn't be a meaningful fraction
                # of dead-classified cells in graded image data.
                "dye_intensity": float(0.55 + 0.65 * self.rng.beta(2.0, 1.4)),
                "is_clumped": is_clumped,
            })
            placed += 1

        def _check_overlap(x, y, radius, min_gap=0.0):
            # v5: min_gap default reduced from 1.5 to 0.0. The 1.5-px
            # buffer pushed cells apart enough to flatten the
            # nearest-neighbour distribution (CV~0.20 — Matérn-III-ish
            # uniformity). Real cell suspensions sediment as a clustered
            # Poisson process (Cox/Thomas), with NN CV >0.5. Allowing
            # tangent-touching singles + the loose-cluster pool below
            # restores multi-scale heterogeneity.
            for c in self._cells:
                dist = np.sqrt((x - c["x"])**2 + (y - c["y"])**2)
                if dist < radius + c["radius"] + min_gap:
                    return True
            return False

        # Place single cells. v5: a fraction of "singles" sediment as
        # loose clusters around a few centres (real suspensions show
        # convective-current pooling that's tighter than uniformly
        # random placement but looser than the touching `is_clumped`
        # cells above). The remainder go down as Poisson-random
        # (no min_gap).
        loose_frac = 0.35
        n_loose = int(n_single * loose_frac)
        n_random = n_single - n_loose

        # Loose-cluster centres: one centre per ~12-20 loose cells
        n_centres = max(1, n_loose // self.rng.randint(12, 20))
        centres = []
        for _ in range(n_centres):
            cx = self.rng.uniform(margin + 30, self.width - margin - 30)
            cy = self.rng.uniform(margin + 30, self.height - margin - 30)
            centres.append((cx, cy))

        # Place loose-cluster cells (Gaussian around a centre, σ ~30 px)
        for _ in range(n_loose * 30):
            if placed >= n_loose:
                break
            cx, cy = centres[self.rng.randint(0, len(centres))]
            x = cx + self.rng.normal(0, 30)
            y = cy + self.rng.normal(0, 30)
            if not (margin <= x <= self.width - margin and
                    margin <= y <= self.height - margin):
                continue
            radius = self.rng.uniform(min_r, max_r)
            if _check_overlap(x, y, radius):
                continue
            _place_cell(x, y, radius)

        # Place purely random singles (no clustering, no min_gap)
        target = placed + n_random
        for _ in range(n_random * 30):
            if placed >= target:
                break
            x = self.rng.uniform(margin, self.width - margin)
            y = self.rng.uniform(margin, self.height - margin)
            radius = self.rng.uniform(min_r, max_r)
            if _check_overlap(x, y, radius):
                continue
            _place_cell(x, y, radius)

        # Place clumps (groups of 2-4 touching cells)
        clumped_so_far = 0
        for _ in range(n_clumped * 30):
            if clumped_so_far >= n_clumped:
                break
            # Place clump anchor
            x0 = self.rng.uniform(margin + 15, self.width - margin - 15)
            y0 = self.rng.uniform(margin + 15, self.height - margin - 15)
            r0 = self.rng.uniform(min_r, max_r)
            if _check_overlap(x0, y0, r0, min_gap=0.5):
                continue

            clump_size = self.rng.randint(2, 5)  # 2-4 cells per clump
            clump_size = min(clump_size, n_clumped - clumped_so_far)
            _place_cell(x0, y0, r0, is_clumped=True)
            clumped_so_far += 1

            # Add touching neighbors
            for _ in range(clump_size - 1):
                angle = self.rng.uniform(0, 2 * np.pi)
                ri = self.rng.uniform(min_r, max_r)
                # Place touching (gap = 0-1 px)
                gap = self.rng.uniform(0, 1.0)
                dist = r0 + ri + gap
                xi = x0 + dist * np.cos(angle)
                yi = y0 + dist * np.sin(angle)
                if (xi < margin or xi > self.width - margin or
                        yi < margin or yi > self.height - margin):
                    continue
                _place_cell(xi, yi, ri, is_clumped=True)
                clumped_so_far += 1

        self.n_cells = len(self._cells)

    def _render_all(self):
        """Pre-render both channels."""
        self._bf_image = self._render_bf()
        self._tb_image = self._render_trypan_blue()

    def _make_background(self, seed_offset, base=CHAMBER_BG, vignette_strength=0.22):
        """Build a 3-channel BGR background with illumination falloff,
        scratches, dust, and a few debris specks (lint, bubbles).

        Real Köhler-illuminated chambers show a noticeable Gaussian
        intensity falloff toward the corners (~15-25% drop) plus visible
        scratches and dust on the cover-glass.
        """
        rng_tex = np.random.RandomState(self.seed + seed_offset)
        gray = np.full((self.height, self.width), float(base), dtype=np.float32)

        # Köhler-style Gaussian vignette: bright centre, darker corners.
        Y, X = np.ogrid[:self.height, :self.width]
        cx = self.width / 2 + rng_tex.uniform(-30, 30)
        cy = self.height / 2 + rng_tex.uniform(-30, 30)
        r2 = (X - cx) ** 2 + (Y - cy) ** 2
        # v5: sigma tightened from 0.55→0.38 max(H,W). At 0.55 the
        # falloff was so broad it produced ~6% corner darkening despite
        # vignette_strength=0.12; real Köhler-illuminated chambers show
        # 15-20%. With sigma=0.38 + strength=0.22, corners drop ~14-18%.
        sigma = max(self.width, self.height) * 0.38
        falloff = np.exp(-r2 / (2 * sigma ** 2)).astype(np.float32)
        gray = gray * (1.0 - vignette_strength) + gray * vignette_strength * falloff

        # Low-frequency intensity ripple (fluid meniscus, dust shadows).
        ox, oy = rng_tex.uniform(-0.2, 0.2, 2)
        ripple = 4.0 * np.sin(np.pi * (X / self.width + ox)) * \
                 np.cos(np.pi * (Y / self.height + oy))
        gray = gray + ripple.astype(np.float32)

        # Micro-scratches: faint dark lines.
        n_scratches = rng_tex.randint(3, 8)
        for _ in range(n_scratches):
            sx = rng_tex.randint(0, self.width)
            sy = rng_tex.randint(0, self.height)
            angle = rng_tex.uniform(0, np.pi)
            length = rng_tex.randint(40, 200)
            ex = int(sx + length * np.cos(angle))
            ey = int(sy + length * np.sin(angle))
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            cv2.line(mask, (sx, sy), (ex, ey), 255, 1)
            gray -= mask.astype(np.float32) / 255.0 * rng_tex.uniform(2, 5)

        # Dust specks (tiny dark dots).
        n_dust = rng_tex.randint(8, 18)
        for _ in range(n_dust):
            dx = rng_tex.randint(0, self.width)
            dy = rng_tex.randint(0, self.height)
            dr = rng_tex.randint(1, 3)
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            cv2.circle(mask, (dx, dy), dr, 255, -1)
            gray -= mask.astype(np.float32) / 255.0 * rng_tex.uniform(4, 12)

        # Larger debris: lint fibres, occasional bubble (thin ring).
        n_debris = rng_tex.randint(1, 4)
        for _ in range(n_debris):
            dx = rng_tex.randint(20, self.width - 20)
            dy = rng_tex.randint(20, self.height - 20)
            kind = rng_tex.random()
            if kind < 0.5:
                # Lint fibre — short curved dark line
                length = rng_tex.randint(8, 25)
                angle = rng_tex.uniform(0, 2 * np.pi)
                ex = int(dx + length * np.cos(angle))
                ey = int(dy + length * np.sin(angle))
                mask = np.zeros((self.height, self.width), dtype=np.uint8)
                cv2.line(mask, (dx, dy), (ex, ey), 255, 1)
                gray -= mask.astype(np.float32) / 255.0 * rng_tex.uniform(8, 18)
            else:
                # Bubble — thin ring (refractive index difference)
                br = rng_tex.randint(4, 12)
                mask = np.zeros((self.height, self.width), dtype=np.uint8)
                cv2.circle(mask, (dx, dy), br, 255, 1)
                gray -= mask.astype(np.float32) / 255.0 * rng_tex.uniform(6, 14)
                # Faint bright centre highlight
                cv2.circle(gray.astype(np.uint8), (dx, dy), max(1, br // 2),
                           int(base + 8), -1)

        gray = np.clip(gray, 0, 255)
        bgr = np.stack([gray, gray, gray], axis=-1).astype(np.uint8)
        return bgr

    def _sample_local_bg(self, img, x, y, half=12):
        """Sample mean BGR of an annular region around (x,y), avoiding the
        cell itself.  Returns the local background colour seen by a Hough
        detector trying to lock on this cell.

        We use a 25×25 patch but explicitly skip a central 6×6 region so
        we don't measure cells we just drew (this is called BEFORE the
        cell is placed for the live-cell branch)."""
        h, w = img.shape[:2]
        x0 = max(0, x - half); x1 = min(w, x + half + 1)
        y0 = max(0, y - half); y1 = min(h, y + half + 1)
        patch = img[y0:y1, x0:x1]
        if patch.size == 0:
            return np.array([CHAMBER_BG, CHAMBER_BG, CHAMBER_BG], dtype=np.float32)
        # 50th percentile is a robust BG estimate (escapes scratches/dust).
        return np.median(patch.reshape(-1, patch.shape[-1]), axis=0).astype(np.float32)

    def _draw_live_cell_refractile(self, bgr, c, rng_render, *, body_target=None):
        """Render a live (dye-excluding) refractile cell with a rim that's
        guaranteed to be at least ~30 DN darker than the local background.

        Hough Circle detection needs a consistent gradient on the perimeter.
        Anchoring rim brightness on local BG (rather than a fixed value)
        keeps the edge contrast roughly constant across the vignette
        (centre vs corner) and ensures cells in dimmer zones don't dissolve
        into the background.

        Body brightness is tuned to sit a few DN above local BG (refractile
        cells DO look brighter than BG under condenser BF) but never wash
        out the rim.
        """
        x, y = int(round(c["x"])), int(round(c["y"]))
        ax_a, ax_b = c["axes"]
        ax_a = max(2, int(round(ax_a)))
        ax_b = max(2, int(round(ax_b)))
        angle = c["angle"]
        r = max(2, int(round(c["radius"])))

        # Local BG (per-channel, BGR) sampled before drawing this cell.
        bg = self._sample_local_bg(bgr, x, y, half=max(10, r + 6))
        bg_lum = float(bg.mean())

        # Rim trough: at least 30 DN darker than local luminance, but not
        # darker than 80 (avoid black holes).  Real refractile rims show
        # ~30-50 DN drop in our intensity range.
        trough_lum = max(80.0, bg_lum - 60.0)
        # Slight blue tint preserved (chamber is dye-tinted in TB ch).
        trough_col = bg * (trough_lum / max(1.0, bg_lum))

        # Bright halo: just above BG (refractile rim catches light).
        halo_lum = min(250.0, bg_lum + 12.0)
        halo_col = bg * (halo_lum / max(1.0, bg_lum))

        # Body: slightly brighter than local BG (~bg + 8 DN), not the
        # fixed 235 used previously.  This keeps the rim → body contrast
        # consistent regardless of where in the chamber the cell sits.
        if body_target is None:
            body_target = bg_lum + 8.0 * c["brightness"]
        body_target = float(np.clip(body_target, 0, 255))
        body_col = bg * (body_target / max(1.0, bg_lum))

        # 1) Outer halo ring (bright, thin).
        cv2.ellipse(bgr, (x, y), (ax_a + 2, ax_b + 2), angle, 0, 360,
                    tuple(int(v) for v in halo_col), 1)

        # 2) Solid filled body.
        cv2.ellipse(bgr, (x, y), (ax_a, ax_b), angle, 0, 360,
                    tuple(int(v) for v in body_col), -1)

        # 3) Subtle nucleus dot (slightly darker than body).
        if r >= 4:
            nx = x + rng_render.randint(-1, 2)
            ny = y + rng_render.randint(-1, 2)
            nuc_col = np.clip(body_col * 0.88, 0, 255)
            cv2.circle(bgr, (nx, ny), max(1, r // 3),
                       tuple(int(v) for v in nuc_col), -1)

        # 4) Dark rim trough (CRITICAL for Hough): thickness=2 so the
        #    perimeter has solid pixel coverage even at small radii.
        #    Drawn LAST so it overwrites body/halo on the actual edge.
        cv2.ellipse(bgr, (x, y), (ax_a, ax_b), angle, 0, 360,
                    tuple(int(v) for v in trough_col), 2)

    def _render_bf(self):
        """Render plain brightfield (no dye) — RGB.

        Cells are refractile circles/ellipses with dark rims and faint
        haloes.  Live and dead cells both appear gray (you can't tell
        them apart without a viability dye), but dead cells are slightly
        darker / more granular due to membrane disruption.
        """
        bgr = self._make_background(seed_offset=4000)
        # Draw grid as dark lines on all 3 channels.
        self._draw_grid_rgb(bgr)

        rng_render = np.random.RandomState(self.seed + 5000)
        for c in self._cells:
            x, y = int(round(c["x"])), int(round(c["y"]))
            ax_a, ax_b = c["axes"]
            ax_a = max(2, int(round(ax_a)))
            ax_b = max(2, int(round(ax_b)))
            angle = c["angle"]
            r = max(2, int(round(c["radius"])))

            if c["is_live"]:
                # Refractile live cell — local-BG-anchored rim contrast.
                # See _draw_live_cell_refractile for rationale (Hough-friendly
                # rim that doesn't dissolve in vignette-darker regions).
                self._draw_live_cell_refractile(bgr, c, rng_render)
            else:
                # Dead cell — darker, granular, no dye visible in plain BF.
                base_v = int(CELL_DEAD_BF * c["brightness"])
                cv2.ellipse(bgr, (x, y), (ax_a, ax_b), angle, 0, 360,
                            (base_v, base_v, base_v), -1)
                if r >= 3:
                    n_g = rng_render.randint(3, 8)
                    for _ in range(n_g):
                        gx = x + rng_render.randint(-r + 1, r)
                        gy = y + rng_render.randint(-r + 1, r)
                        if (gx - x) ** 2 + (gy - y) ** 2 < r ** 2:
                            gv = max(0, min(255,
                                            base_v + rng_render.randint(-20, 10)))
                            cv2.circle(bgr, (gx, gy), 1, (gv, gv, gv), -1)
                if r >= 4:
                    nv = max(0, base_v - 35)
                    cv2.circle(bgr, (x, y), max(1, r // 3), (nv, nv, nv), -1)
                rim_v = int(CELL_DEAD_BF * 0.65)
                cv2.ellipse(bgr, (x, y), (ax_a, ax_b), angle, 0, 360,
                            (rim_v, rim_v, rim_v), 1)

        # Sensor noise.
        noise = rng_render.normal(0, 2.5, bgr.shape)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return bgr

    def _render_trypan_blue(self):
        """Render brightfield-with-trypan-blue (dye-exclusion) view — RGB.

        This is BRIGHTFIELD, not fluorescence.  The chamber is illuminated
        through-condenser; dye in the medium gives the background a
        very faint cool tint.

        Live cells (intact membrane) exclude the dye → appear as clear /
        bright refractile circles, indistinguishable from plain BF.

        Dead cells (compromised membrane) accumulate dye → appear as
        DARK NAVY-BLUE filled disks, often with a darker condensed
        nucleus and a slight halo from the dye-soaked cytoplasm.

        Reference colour: #1f2a78 (deep navy) → BGR ≈ (120, 42, 31).
        Light staining (recently dead) shows a paler ~#5566aa.
        """
        # Background: bright, very faint cool tint from dye in medium.
        bgr = self._make_background(seed_offset=6000, base=CHAMBER_BG)
        # Push background slightly cyan/blue-tinted (~5 DN B over R).
        bgr_f = bgr.astype(np.float32)
        bgr_f[..., 0] = np.clip(bgr_f[..., 0] + 6, 0, 255)   # B
        bgr_f[..., 2] = np.clip(bgr_f[..., 2] - 3, 0, 255)   # R
        bgr = bgr_f.astype(np.uint8)

        # Grid lines visible (BF — same etched grid, full contrast).
        self._draw_grid_rgb(bgr)

        rng_tb = np.random.RandomState(self.seed + 6000)
        for c in self._cells:
            x, y = int(round(c["x"])), int(round(c["y"]))
            ax_a, ax_b = c["axes"]
            ax_a = max(2, int(round(ax_a)))
            ax_b = max(2, int(round(ax_b)))
            angle = c["angle"]
            r = max(2, int(round(c["radius"])))

            if c["is_live"]:
                # Refractile live cell — same helper as BF; rim contrast
                # is anchored on local-BG (which here carries the faint
                # cool dye tint from the medium).  Hough-friendly: rim
                # always ~60 DN below local luminance.
                self._draw_live_cell_refractile(bgr, c, rng_tb)
            else:
                # Dead cell — dye-stained: NAVY BLUE filled disk.
                # v4: continuous gradient from pale lavender (k=0.35) to
                # deep navy (k=1.20), no sharp 0.85 threshold.  We linearly
                # interpolate between a dilute-stain "lavender" colour and
                # the saturated TB_DEAD_BODY.  The pale endpoint sits near
                # background luminance (~170 BGR) but with the same hue
                # angle, matching the gradual blue → background fadeout
                # that real Trypan blue shows in fresh-killed cells.
                k = float(np.clip(c["dye_intensity"], 0.55, 1.20))
                # Map k linearly to interpolation weight w ∈ [0.0, 1.0]
                # (k=0.55 → w=0; k=1.20 → w=1).
                w = (k - 0.55) / 0.65
                # v5: pale endpoint darkened from [170,110,90]
                # (luminance ~125, near background 192) to [125,75,55]
                # (luminance ~85). Real lightly-stained TB-positive
                # cells are still distinctly darker than background;
                # the previous endpoint produced cells indistinguishable
                # from live cells at low dye_intensity, which an agent
                # would fail to count as dead.
                pale = np.array([125, 75, 55], dtype=np.float32)  # BGR mid steel-blue
                body_col = pale * (1.0 - w) + TB_DEAD_BODY * w
                # Slight extra darkening when fully stained.
                if w > 0.7:
                    body_col = body_col * (1.0 - 0.10 * (w - 0.7) / 0.3)
                body_col = np.clip(body_col * c["brightness"], 0, 255)
                # Filled body
                cv2.ellipse(bgr, (x, y), (ax_a, ax_b), angle, 0, 360,
                            tuple(int(v) for v in body_col), -1)
                # Darker rim (membrane edge — dye accumulates at periphery).
                rim_col = np.clip(body_col * 0.65, 0, 255)
                cv2.ellipse(bgr, (x, y), (ax_a, ax_b), angle, 0, 360,
                            tuple(int(v) for v in rim_col), 1)
                # Darker condensed nucleus (chromatin binds more dye).
                if r >= 4:
                    nuc_col = np.clip(TB_DEAD_RIM * c["brightness"], 0, 255)
                    nx = x + rng_tb.randint(-1, 2)
                    ny = y + rng_tb.randint(-1, 2)
                    cv2.circle(bgr, (nx, ny), max(1, r // 3),
                               tuple(int(v) for v in nuc_col), -1)
                # Faint granular dye texture inside (apoptotic blebs / debris).
                if r >= 3:
                    n_g = rng_tb.randint(2, 6)
                    for _ in range(n_g):
                        gx = x + rng_tb.randint(-r + 1, r)
                        gy = y + rng_tb.randint(-r + 1, r)
                        if (gx - x) ** 2 + (gy - y) ** 2 < r ** 2:
                            jit = rng_tb.randint(-15, 10)
                            gcol = np.clip(body_col + jit, 0, 255)
                            cv2.circle(bgr, (gx, gy), 1,
                                       tuple(int(v) for v in gcol), -1)

        # Sensor noise (uncorrelated across channels).
        noise = rng_tb.normal(0, 2.5, bgr.shape)
        bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return bgr

    def _draw_grid_rgb(self, img):
        """Draw the Neubauer grid on a BGR image.

        Adds two realism touches over the original:
          - small per-line intensity jitter (etch-depth variation),
          - occasional 1-2 px positional jitter on the heaviest borders,
        so the grid no longer reads as a perfectly mathematical lattice.
        """
        rng = np.random.RandomState(self.seed + 7000)

        def _line(img, pt1, pt2, color, thickness):
            # Intensity jitter — etched grids have non-uniform dark depth.
            jc = int(np.clip(color + rng.randint(-15, 16), 0, 255))
            cv2.line(img, pt1, pt2, (jc, jc, jc), thickness)
        self._draw_grid_lines(img, _line, rng_pos=rng)

    def _draw_grid(self, img, intensity_scale=1.0):
        """Draw the Neubauer grid on a grayscale image (legacy)."""
        rng = np.random.RandomState(self.seed + 7000)

        def _line(img, pt1, pt2, color, thickness):
            c = int(np.clip(color * intensity_scale + (1 - intensity_scale) * 20,
                            0, 255))
            cv2.line(img, pt1, pt2, c, thickness)
        self._draw_grid_lines(img, _line, rng_pos=rng)

    def _draw_grid_lines(self, img, _line, rng_pos):
        """Shared grid-geometry routine.

        Grid structure:
          - 3×3 mm ruled area = 3 large squares across
          - Heavy lines at 1mm boundaries
          - Corner squares: subdivided into 4×4 = 16 medium squares (0.25mm each)
          - Center square: subdivided into 5×5 = 25 group squares (0.2mm each),
            each further divided into 4×4 = 16 fine squares
          - Triple-ruled lines on 1mm boundaries (Neubauer feature)
        """
        mm = self._mm_size

        # ── Heavy border lines: 3×3 mm grid ──
        for i in range(4):
            pos = int(i * mm)
            _line(img, (pos, 0), (pos, 511), LINE_THICK, 2)
            _line(img, (0, pos), (511, pos), LINE_THICK, 2)

        # Triple-ruled lines on 1mm boundaries
        for i in range(1, 3):
            pos = int(i * mm)
            for offset in [-2, 2]:
                _line(img, (pos + offset, 0), (pos + offset, 511), LINE_MEDIUM, 1)
                _line(img, (0, pos + offset), (511, pos + offset), LINE_MEDIUM, 1)

        # ── Corner squares: 4×4 subdivision (0.25mm each) ──
        sub_corner = mm / 4.0
        corners = [(0, 0), (2, 0), (0, 2), (2, 2)]  # grid positions
        for (gi, gj) in corners:
            ox = int(gi * mm)
            oy = int(gj * mm)
            for k in range(1, 4):
                sx = int(ox + k * sub_corner)
                sy = int(oy + k * sub_corner)
                _line(img, (sx, oy), (sx, int(oy + mm)), LINE_MEDIUM, 1)
                _line(img, (ox, sy), (int(ox + mm), sy), LINE_MEDIUM, 1)

        # ── Center square: 5×5 group squares (0.2mm each) ──
        cx0 = int(mm)
        cy0 = int(mm)
        group = mm / 5.0
        for i in range(1, 5):
            gx = int(cx0 + i * group)
            gy = int(cy0 + i * group)
            _line(img, (gx, cy0), (gx, int(cy0 + mm)), LINE_MEDIUM, 1)
            _line(img, (cx0, gy), (int(cx0 + mm), gy), LINE_MEDIUM, 1)
            # Triple-ruled on group boundaries
            for offset in [-1, 1]:
                _line(img, (gx + offset, cy0), (gx + offset, int(cy0 + mm)),
                      LINE_FINE, 1)
                _line(img, (cx0, gy + offset), (int(cx0 + mm), gy + offset),
                      LINE_FINE, 1)

        # ── Fine lines in center: each group → 4×4 ──
        small = group / 4.0
        for gi in range(5):
            for gj in range(5):
                gx0 = cx0 + gi * group
                gy0 = cy0 + gj * group
                for k in range(1, 4):
                    sx = int(gx0 + k * small)
                    sy = int(gy0 + k * small)
                    _line(img, (sx, int(gy0)), (sx, int(gy0 + group)),
                          LINE_FINE, 1)
                    _line(img, (int(gx0), sy), (int(gx0 + group), sy),
                          LINE_FINE, 1)

    def set_focal_plane(self, z):
        """No-op: hemocytometer is flat."""
        pass

    def _update_mode(self):
        """Update rendering mode from device state."""
        if "Channel" not in self.state_devices:
            return  # keep current mode when no devices are registered
        channel = self.state_devices["Channel"]
        label = channel.get("label", channel.get("Label", "brightfield"))
        if "trypan" in label.lower() or "blue" in label.lower():
            self.mode = 1
        else:
            self.mode = 0

    def snap_frame(self, **kwargs):
        """Return current frame based on mode."""
        self._update_mode()
        if self.mode == 1:
            return self._tb_image.copy()
        return self._bf_image.copy()

    def _cell_touches_line(self, cell, line_pos, axis):
        """Check if a cell's body overlaps a grid line.

        Parameters
        ----------
        cell : dict with x, y, radius
        line_pos : float — position of the grid line
        axis : 'x' or 'y' — which axis the line runs along

        Returns True if cell overlaps the line.
        """
        coord = cell["x"] if axis == "x" else cell["y"]
        return abs(coord - line_pos) < cell["radius"]

    def _count_in_square(self, sq, edge_rule=False):
        """Count cells within a counting square.

        Parameters
        ----------
        sq : tuple (x0, y0, x1, y1) — bounds of the square.
        edge_rule : bool
            If True, apply the hemocytometer edge exclusion rule:
            cells touching the TOP or LEFT boundary are included,
            cells touching the BOTTOM or RIGHT boundary are excluded.
            Cells fully inside are always counted.
        """
        x0, y0, x1, y1 = sq
        count = 0
        live = 0
        dead = 0
        for c in self._cells:
            cx, cy, r = c["x"], c["y"], c["radius"]

            # Check if cell center is within or near the square
            if edge_rule:
                # Cell must be within square or overlapping its edges
                if cx + r < x0 or cx - r > x1 or cy + r < y0 or cy - r > y1:
                    continue  # completely outside

                # Cell fully inside — always count
                inside = (cx - r >= x0 and cx + r <= x1 and
                          cy - r >= y0 and cy + r <= y1)
                if inside:
                    pass  # count it
                else:
                    # Cell overlaps a boundary — apply rule
                    touches_right = (cx + r > x1 and cx < x1)
                    touches_bottom = (cy + r > y1 and cy < y1)
                    touches_left = (cx - r < x0 and cx > x0)
                    touches_top = (cy - r < y0 and cy > y0)

                    # Exclude if touching bottom or right (and not rescued by top/left)
                    if touches_right or touches_bottom:
                        # Only exclude if NOT also touching top or left
                        if not (touches_top or touches_left):
                            continue
                    # Cell touching only top or left — include
                    # Cell completely outside on left/top side — skip
                    if cx < x0 - r or cy < y0 - r:
                        continue
            else:
                # Simple center-based counting
                if not (x0 <= cx < x1 and y0 <= cy < y1):
                    continue

            count += 1
            if c["is_live"]:
                live += 1
            else:
                dead += 1
        return count, live, dead

    def get_ground_truth(self):
        """Return cell counting data for grading.

        Includes both simple center-based counts and edge-rule counts.
        The edge exclusion rule is the standard hemocytometer protocol:
        cells touching the top or left boundary of a square are counted,
        cells touching the bottom or right boundary are excluded.
        """
        # Count cells in each corner square — both methods
        corner_counts = []
        corner_live = []
        corner_dead = []
        edge_rule_counts = []
        edge_rule_live = []
        edge_rule_dead = []

        for sq in self._corner_squares:
            total, live, dead = self._count_in_square(sq, edge_rule=False)
            corner_counts.append(total)
            corner_live.append(live)
            corner_dead.append(dead)

            total_e, live_e, dead_e = self._count_in_square(sq, edge_rule=True)
            edge_rule_counts.append(total_e)
            edge_rule_live.append(live_e)
            edge_rule_dead.append(dead_e)

        total_in_corners = sum(corner_counts)
        live_in_corners = sum(corner_live)
        dead_in_corners = sum(corner_dead)

        total_edge_rule = sum(edge_rule_counts)
        live_edge_rule = sum(edge_rule_live)
        dead_edge_rule = sum(edge_rule_dead)

        # Concentration calculation:
        # cells/mL = (total count / n_squares) × dilution × 10^4
        avg_per_square = total_in_corners / 4.0
        concentration = avg_per_square * self.dilution_factor * 1e4

        avg_edge = total_edge_rule / 4.0
        concentration_edge_rule = avg_edge * self.dilution_factor * 1e4

        # Viability from corner squares
        measured_viability = (live_in_corners / total_in_corners
                             if total_in_corners > 0 else 0)
        viability_edge = (live_edge_rule / total_edge_rule
                          if total_edge_rule > 0 else 0)

        n_clumped = sum(1 for c in self._cells if c.get("is_clumped"))

        # Identify cells on boundary lines for each square
        boundary_cells = []
        for sq in self._corner_squares:
            x0, y0, x1, y1 = sq
            for c in self._cells:
                cx, cy, r = c["x"], c["y"], c["radius"]
                touches = []
                if cx - r < x0 < cx + r:
                    touches.append("left")
                if cx - r < x1 < cx + r:
                    touches.append("right")
                if cy - r < y0 < cy + r:
                    touches.append("top")
                if cy - r < y1 < cy + r:
                    touches.append("bottom")
                if touches:
                    boundary_cells.append({
                        "idx": c["idx"], "x": round(c["x"], 1),
                        "y": round(c["y"], 1), "touches": touches,
                    })

        return {
            # Simple center-based counts (cell center in square)
            "corner_counts": corner_counts,
            "total_in_corners": total_in_corners,
            "live_in_corners": live_in_corners,
            "dead_in_corners": dead_in_corners,
            "concentration": round(concentration),
            "measured_viability": round(measured_viability, 3),
            # Edge-rule counts (standard hemocytometer protocol)
            "edge_rule_counts": edge_rule_counts,
            "total_edge_rule": total_edge_rule,
            "live_edge_rule": live_edge_rule,
            "dead_edge_rule": dead_edge_rule,
            "concentration_edge_rule": round(concentration_edge_rule),
            "viability_edge_rule": round(viability_edge, 3),
            # Metadata
            "dilution_factor": self.dilution_factor,
            "n_cells_total": self.n_cells,
            "n_clumped": n_clumped,
            "n_boundary_cells": len(boundary_cells),
            "boundary_cells": boundary_cells,
            "cell_positions": [
                {"x": round(c["x"], 1), "y": round(c["y"], 1),
                 "radius": round(c["radius"], 1), "is_live": c["is_live"],
                 "is_clumped": c.get("is_clumped", False)}
                for c in self._cells
            ],
            "corner_square_bounds": [
                {"x0": round(s[0], 1), "y0": round(s[1], 1),
                 "x1": round(s[2], 1), "y1": round(s[3], 1)}
                for s in self._corner_squares
            ],
        }
