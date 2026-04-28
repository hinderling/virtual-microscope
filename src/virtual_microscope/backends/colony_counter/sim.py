"""
Colony Counter Simulator — Bacterial colonies on agar plates.

Renders a top-down view of a petri dish with bacterial colonies.
Fundamentally different from microscopy backends: macroscopic imaging,
no stage movement, colony-level features instead of cell-level.

Applications:
  - Colony counting (transformation efficiency)
  - Blue/white screening (X-gal, β-galactosidase)
  - Antibiotic susceptibility (Kirby-Bauer disk diffusion)
  - Colony morphology classification

Devices: Camera + Channel. Single zoom level, whole-plate view.
World: 512×512 pixel camera image of a circular petri dish.

Plate types:
  - "spread": isolated colonies (dilution plating / transformation)
  - "streak": quadrant streak (isolation from mixed culture)
  - "lawn": confluent bacterial lawn (for disk diffusion / susceptibility)
"""

import numpy as np
import cv2
from typing import Optional


# ── Agar plate color constants ──────────────────────────────────────────
AGAR_LB = 200           # LB agar: pale beige (grayscale)
AGAR_XGAL = 195         # X-gal agar: slightly bluer
COLONY_WHITE = 240       # White colony (E. coli on LB)
COLONY_CREAM = 225       # Cream colony (slightly off-white)
COLONY_BLUE = 140        # Blue colony (β-gal+ on X-gal)
# Confluent lawn: heavily turbid/opaque off-white. Real Kirby-Bauer
# plates show ~30-50 gray-level contrast between confluent growth and
# clear agar in inhibition zones; previous LAWN_COLOR=215 (only +15 vs
# agar) was barely visible.
LAWN_COLOR = 235         # Bacterial lawn: opaque off-white
LAWN_CLEAR = 175         # Clear agar in inhibition zone (darker than untouched agar)
PETRI_EDGE_GRAY = 160    # Plastic rim of petri dish
DISC_COLOR = 245         # Antibiotic paper disc — bright white paper
DISC_BORDER = 175        # Disc edge — slight shadow from disc thickness


class ColonySim:
    """Simulates a bacterial colony plate for top-down imaging.

    Parameters
    ----------
    n_colonies : int
        Number of colonies on the plate.
    plate_diameter : int
        Diameter of the petri dish in pixels (default 460 out of 512).
    colony_size_range : tuple
        (min_radius, max_radius) in pixels.
    plate_type : str
        "spread" (isolated colonies), "streak" (quadrant streak),
        "lawn" (confluent bacterial lawn for disk diffusion testing).
    staining : str or None
        None (plain LB), "xgal" (blue/white screening), "gfp" (GFP expression).
    blue_fraction : float
        Fraction of colonies that are blue (for X-gal). 0.0-1.0.
    zone_discs : list or None
        List of dicts with {x, y, radius, antibiotic, disc_radius} for
        zones of inhibition. radius = zone of inhibition radius in pixels.
    satellite_fraction : float
        Fraction of colonies that spawn 1-3 tiny satellite colonies nearby.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        n_colonies: int = 200,
        plate_diameter: int = 460,
        colony_size_range: tuple = (3, 15),
        plate_type: str = "spread",
        distribution: str = "random",
        staining: Optional[str] = None,
        blue_fraction: float = 0.3,
        zone_discs: Optional[list] = None,
        satellite_fraction: float = 0.03,
        dynamic: bool = False,
        growth_rate: float = 0.1,
        max_colony_radius: float = 20.0,
        seed: int = 42,
    ):
        self.rng = np.random.RandomState(seed)
        self.seed = seed
        self.n_colonies = n_colonies
        self.plate_diameter = plate_diameter
        self.plate_radius = plate_diameter // 2
        self.colony_size_range = colony_size_range
        self.plate_type = plate_type
        self.distribution = distribution  # "random", "clustered", "regular"
        self.staining = staining
        self.blue_fraction = blue_fraction
        self.zone_discs = zone_discs or []
        self.satellite_fraction = satellite_fraction

        # Dynamic growth settings
        self.dynamic = dynamic
        self.growth_rate = growth_rate  # base growth rate (px per step)
        self.max_colony_radius = max_colony_radius  # carrying capacity
        self._time_step = 0

        # World dimensions
        self.width = 512
        self.height = 512
        self.viewport_width = 512
        self.viewport_height = 512
        self.cx = self.width // 2
        self.cy = self.height // 2

        # Mode: 0=BF, 1=blue channel (X-gal), 2=GFP fluorescence
        self.mode = 0

        # Camera properties (match other backends)
        self.pixel_dtype = np.uint8
        self.camera_offset = [0, 0]
        self.objective_state = 0  # single zoom
        self.state_devices = {}   # populated by bridge.update_state()

        # Colony data
        self._colonies = []  # list of dicts
        self._streak_paths = []  # populated by _generate_streak_colonies
        self._generate_colonies()
        if self.satellite_fraction > 0:
            self._add_satellite_colonies()

        # Store initial radii for growth tracking
        if self.dynamic:
            for c in self._colonies:
                c["initial_radius"] = c["radius"]
                # Per-colony growth rate variation (±30%)
                c["growth_rate"] = self.growth_rate * self.rng.uniform(0.7, 1.3)
                # v5: maturity-modulated brightness applies from t=0,
                # not just after the first step(). Without this, the
                # pre-step render shows colonies at their full
                # uniform-random brightness while post-step applies
                # the scaling — a visible "first-frame brighter than
                # second-frame" artefact. _base_brightness is the
                # mature reference; apparent brightness at any time
                # is base * (0.60 + 0.40 * mature_frac).
                c["_base_brightness"] = c["brightness"]
                mf = float(np.clip(c["radius"] / self.max_colony_radius, 0.0, 1.0))
                c["brightness"] = c["_base_brightness"] * (0.60 + 0.40 * mf)


        # Pre-render plates
        self._bf_image = None
        self._blue_image = None
        self._gfp_image = None
        self._dirty = True
        self._render_all()

    def _generate_colonies(self):
        """Generate colony positions, sizes, and properties."""
        self._colonies = []

        if self.plate_type == "streak":
            self._generate_streak_colonies()
            return

        if self.plate_type == "lawn":
            self._generate_lawn_edge_colonies()
            return

        if self.distribution == "clustered":
            self._generate_clustered_colonies()
        elif self.distribution == "regular":
            self._generate_regular_colonies()
        else:
            self._generate_random_colonies()

    def _place_colony(self, x, y, idx):
        """Create a colony dict at (x, y) with random properties."""
        min_r, max_r = self.colony_size_range
        radius = min_r + self.rng.lognormal(0.5, 0.6)
        radius = np.clip(radius, min_r, max_r)
        is_blue = self.staining == "xgal" and self.rng.random() < self.blue_fraction
        has_gfp = self.staining == "gfp" and self.rng.random() < 0.5
        morphology = self._assign_morphology(radius)
        # v5: widen brightness range to 0.70–1.05 (was 0.85–1.0). Real
        # plates show substantial colony-to-colony variation in apparent
        # brightness due to differences in age, inoculum size, and
        # opacity (Wikipedia colonial morphology, Hudson 2024 colony-
        # morphology guide). The previous narrow band rendered all
        # similar-radius colonies as nearly-identical bright disks.
        brightness = self.rng.uniform(0.70, 1.05)
        return {
            "x": float(x), "y": float(y), "radius": float(radius),
            "is_blue": is_blue, "has_gfp": has_gfp,
            "morphology": morphology, "brightness": brightness, "idx": idx,
        }

    def _check_overlap(self, x, y, radius):
        """Return True if (x, y, radius) overlaps existing colonies or zones.

        v5: removed the +2 px forced gap between colonies. The buffer
        produced Matérn-III-style uniformity (NN-CV ~0.2) which an
        agent reads as "synthetic". Real spread plates show 5-10% of
        colonies touching or fused at the rim from random CFU
        placement; allowing tangent contact restores the clustered-
        Poisson appearance.
        """
        for c in self._colonies:
            dist = np.sqrt((x - c["x"]) ** 2 + (y - c["y"]) ** 2)
            if dist < radius + c["radius"]:
                return True
        for disc in self.zone_discs:
            dist = np.sqrt((x - disc["x"]) ** 2 + (y - disc["y"]) ** 2)
            if dist < disc["radius"]:
                return True
        return False

    def _in_plate(self, x, y, margin=5):
        """Return True if (x, y) is within the plate boundary."""
        return np.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2) < self.plate_radius - margin

    def _generate_random_colonies(self):
        """Random (Poisson-like) placement with rejection sampling."""
        min_r, max_r = self.colony_size_range
        max_attempts = self.n_colonies * 50
        placed = 0

        for _ in range(max_attempts):
            if placed >= self.n_colonies:
                break
            angle = self.rng.uniform(0, 2 * np.pi)
            r_frac = self.rng.beta(1.5, 1.5)
            r_pos = r_frac * (self.plate_radius - max_r - 5)
            x = self.cx + r_pos * np.cos(angle)
            y = self.cy + r_pos * np.sin(angle)

            col = self._place_colony(x, y, placed)
            if not self._check_overlap(x, y, col["radius"]):
                self._colonies.append(col)
                placed += 1

        self.n_colonies = len(self._colonies)

    def _generate_clustered_colonies(self):
        """Clustered placement — colonies near a few parent positions.

        Models nutrient hotspots or localized contamination.  Produces a
        Thomas cluster process: Poisson parent points, each surrounded by
        a Gaussian daughter scatter.
        """
        min_r, max_r = self.colony_size_range
        n_clusters = max(3, self.n_colonies // 15)
        cluster_sigma = 30.0  # px spread around each parent

        # Place cluster parents within plate
        parents = []
        for _ in range(n_clusters):
            angle = self.rng.uniform(0, 2 * np.pi)
            r_frac = self.rng.beta(2.0, 2.0)
            r_pos = r_frac * (self.plate_radius - 50)
            px = self.cx + r_pos * np.cos(angle)
            py = self.cy + r_pos * np.sin(angle)
            parents.append((px, py))

        placed = 0
        max_attempts = self.n_colonies * 80
        for _ in range(max_attempts):
            if placed >= self.n_colonies:
                break
            # Pick a random parent
            px, py = parents[self.rng.randint(0, len(parents))]
            x = px + self.rng.normal(0, cluster_sigma)
            y = py + self.rng.normal(0, cluster_sigma)

            if not self._in_plate(x, y, margin=max_r + 5):
                continue
            col = self._place_colony(x, y, placed)
            if not self._check_overlap(x, y, col["radius"]):
                self._colonies.append(col)
                placed += 1

        self.n_colonies = len(self._colonies)

    def _generate_regular_colonies(self):
        """Regular (inhibitory) placement — quasi-hexagonal spacing.

        Models competitive exclusion where colonies suppress neighbours
        via nutrient depletion.  Uses a jittered hexagonal grid, then
        prunes to fit the target count and plate boundary.
        """
        min_r, max_r = self.colony_size_range
        # Compute grid spacing from target count and plate area
        plate_area = np.pi * self.plate_radius ** 2
        area_per_colony = plate_area / max(1, self.n_colonies)
        spacing = np.sqrt(area_per_colony / 0.9)  # hex packing factor

        # Generate hex grid positions
        candidates = []
        row = 0
        y = self.cy - self.plate_radius + spacing * 0.5
        while y < self.cy + self.plate_radius:
            offset = (spacing * 0.5) if row % 2 else 0
            x = self.cx - self.plate_radius + offset + spacing * 0.5
            while x < self.cx + self.plate_radius:
                if self._in_plate(x, y, margin=max_r + 5):
                    # Small jitter for realism (±15% of spacing)
                    jx = x + self.rng.uniform(-0.15, 0.15) * spacing
                    jy = y + self.rng.uniform(-0.15, 0.15) * spacing
                    if self._in_plate(jx, jy, margin=max_r + 5):
                        candidates.append((jx, jy))
                x += spacing
            y += spacing * 0.866  # hex row height = spacing * sqrt(3)/2
            row += 1

        # Randomly subsample to target count
        self.rng.shuffle(candidates)
        candidates = candidates[:self.n_colonies]

        for idx, (x, y) in enumerate(candidates):
            col = self._place_colony(x, y, idx)
            # Override: regular plates tend to have more uniform sizes
            col["radius"] = float(np.clip(
                self.rng.normal((min_r + max_r) / 2, (max_r - min_r) * 0.15),
                min_r, max_r))
            self._colonies.append(col)

        self.n_colonies = len(self._colonies)

    def _generate_streak_colonies(self):
        """Generate colonies + streak loop trajectories in quadrant pattern.

        A real quadrant-streak plate shows continuous bacterial mats along
        the path of the inoculation loop, not just scattered points.
        Density falls dramatically across quadrants because each quadrant
        is inoculated by 1-3 strokes that *cross back* into the previous
        quadrant before moving on.

        Stores streak path polylines in self._streak_paths for rendering
        in _render_bf(); also generates isolated colonies that grew along
        the loop trajectory + a few that drifted off (true single-clone
        isolates, dominant in Q3-Q4).
        """
        min_r, max_r = self.colony_size_range

        # 4 quadrants with decreasing density
        quadrant_angles = [
            (0, np.pi / 2),
            (np.pi / 2, np.pi),
            (np.pi, 3 * np.pi / 2),
            (3 * np.pi / 2, 2 * np.pi),
        ]
        densities = [0.6, 0.3, 0.15, 0.05]  # colonies per attempt

        # ── Build streak paths (polylines) ───────────────────────────────
        # Each quadrant has 2-4 sweep strokes traced by the loop. Real
        # streaks are smooth, gently curved arcs (a thin metal loop
        # rotated about a wrist pivot), not zig-zag lines. Each stroke
        # picks up inoculum from the previous quadrant and sweeps inward
        # then outward in a Z-shape.
        self._streak_paths = []
        # Per-quadrant turbidity: Q1 confluent → Q4 invisible mat
        path_intensities = [222, 215, 208, 0]  # 0 = no visible mat
        path_widths      = [10, 6, 3, 0]       # px

        for qi, (a_start, a_end) in enumerate(quadrant_angles):
            if path_widths[qi] <= 0:
                continue
            n_strokes = self.rng.randint(3, 5)
            prev_a_mid = (quadrant_angles[(qi - 1) % 4][0]
                          + quadrant_angles[(qi - 1) % 4][1]) / 2
            for s in range(n_strokes):
                # Each stroke is a smooth arc from a pickup point in the
                # previous quadrant, sweeping across the current quadrant.
                pickup_a = prev_a_mid + self.rng.uniform(-0.25, 0.25)
                pickup_r = self.rng.uniform(0.55, 0.85) * (self.plate_radius - 20)
                end_a = self.rng.uniform(a_start + 0.1, a_end - 0.1)
                end_r = self.rng.uniform(0.55, 0.88) * (self.plate_radius - 20)
                # Curvature: arc bends through a control point at ~mid-radius
                ctrl_a = (pickup_a + end_a) / 2 + self.rng.uniform(-0.15, 0.15)
                ctrl_r = self.rng.uniform(0.30, 0.55) * (self.plate_radius - 20)
                # Sample a quadratic Bezier in polar coords (smoother than
                # raw angular sweep) → returns smooth arc, not zig-zag.
                n_pts = 18
                pts = []
                for k in range(n_pts + 1):
                    t = k / n_pts
                    one_t = 1 - t
                    aa = (one_t * one_t * pickup_a
                          + 2 * one_t * t * ctrl_a
                          + t * t * end_a)
                    rr = (one_t * one_t * pickup_r
                          + 2 * one_t * t * ctrl_r
                          + t * t * end_r)
                    # Tiny per-point jitter to break perfect Bezier
                    aa += self.rng.normal(0, 0.012)
                    rr += self.rng.normal(0, 1.5)
                    pts.append((self.cx + rr * np.cos(aa),
                                self.cy + rr * np.sin(aa)))
                self._streak_paths.append({
                    "pts": np.array(pts, dtype=np.int32),
                    "intensity": path_intensities[qi],
                    "width": path_widths[qi],
                })

        # ── Isolated / on-path colonies ─────────────────────────────────
        # In Q1-Q2 most colonies are buried in the mat; in Q3-Q4 they're
        # the dominant feature. Place colonies along the streak paths
        # plus some scattered drift.
        for qi, (a_start, a_end) in enumerate(quadrant_angles):
            n_target = max(3, int(self.n_colonies * densities[qi]))
            placed = 0
            for _ in range(n_target * 20):
                if placed >= n_target:
                    break

                # 70% along a path, 30% scattered drift
                if self._streak_paths and self.rng.random() < 0.7:
                    # Pick a path in this quadrant if any
                    qpaths = [p for p in self._streak_paths
                              if p["intensity"] > 0
                              and self._point_in_quadrant(p["pts"][-1],
                                                          a_start, a_end)]
                    if qpaths:
                        path = qpaths[self.rng.randint(0, len(qpaths))]
                        idx = self.rng.randint(0, len(path["pts"]))
                        bx, by = path["pts"][idx]
                        # Jitter perpendicular to path
                        x = bx + self.rng.normal(0, path["width"] * 0.7)
                        y = by + self.rng.normal(0, path["width"] * 0.7)
                    else:
                        angle = self.rng.uniform(a_start, a_end)
                        r_frac = self.rng.uniform(0.2, 0.9)
                        r_pos = r_frac * (self.plate_radius - max_r - 5)
                        x = self.cx + r_pos * np.cos(angle)
                        y = self.cy + r_pos * np.sin(angle)
                else:
                    angle = self.rng.uniform(a_start, a_end)
                    r_frac = self.rng.uniform(0.2, 0.9)
                    r_pos = r_frac * (self.plate_radius - max_r - 5)
                    x = self.cx + r_pos * np.cos(angle)
                    y = self.cy + r_pos * np.sin(angle)

                radius = min_r + self.rng.exponential(1.5)
                radius = np.clip(radius, min_r, max_r * (1.0 - qi * 0.15))

                # Check overlap
                ok = True
                for c in self._colonies:
                    dist = np.sqrt((x - c["x"]) ** 2 + (y - c["y"]) ** 2)
                    if dist < radius + c["radius"] + 2:
                        ok = False
                        break
                if not ok:
                    continue

                # Must stay inside dish
                if not self._in_plate(x, y, margin=max_r + 5):
                    continue

                is_blue = self.staining == "xgal" and self.rng.random() < self.blue_fraction
                has_gfp = self.staining == "gfp" and self.rng.random() < 0.5

                self._colonies.append({
                    "x": float(x),
                    "y": float(y),
                    "radius": float(radius),
                    "is_blue": is_blue,
                    "has_gfp": has_gfp,
                    "morphology": self._assign_morphology(radius),
                    "brightness": self.rng.uniform(0.85, 1.0),
                    "idx": len(self._colonies),
                })
                placed += 1

        self.n_colonies = len(self._colonies)

    @staticmethod
    def _point_in_quadrant(pt, a_start, a_end):
        """Return True if pt = (x, y) lies inside the angular wedge."""
        # Plate centered at (256, 256) by construction
        dx = pt[0] - 256
        dy = pt[1] - 256
        a = np.arctan2(dy, dx) % (2 * np.pi)
        return a_start <= a <= a_end

    def _generate_lawn_edge_colonies(self):
        """Generate visible individual colonies at zone boundaries.

        On lawn plates, the confluent growth is rendered as texture.
        At the edge of inhibition zones, individual colonies may be visible
        where growth is just barely possible (resistant mutants or MIC boundary).
        These are sparse, small colonies that help define the zone edge.
        """
        for disc in self.zone_discs:
            zone_r = disc["radius"]
            dx, dy = disc["x"], disc["y"]
            # Place 5-15 small colonies at the zone boundary
            n_edge = self.rng.randint(5, 16)
            for _ in range(n_edge * 5):
                if len([c for c in self._colonies
                        if np.sqrt((c["x"]-dx)**2 + (c["y"]-dy)**2) > zone_r - 5]) >= n_edge:
                    break
                angle = self.rng.uniform(0, 2 * np.pi)
                # Place just outside the zone radius (within 5px of boundary)
                r_pos = zone_r + self.rng.uniform(-3, 8)
                x = dx + r_pos * np.cos(angle)
                y = dy + r_pos * np.sin(angle)

                # Must be within dish
                if np.sqrt((x - self.cx)**2 + (y - self.cy)**2) > self.plate_radius - 5:
                    continue

                # Must not be inside another zone
                in_other_zone = False
                for other in self.zone_discs:
                    if other is disc:
                        continue
                    d = np.sqrt((x - other["x"])**2 + (y - other["y"])**2)
                    if d < other["radius"] - 3:
                        in_other_zone = True
                        break
                if in_other_zone:
                    continue

                radius = self.rng.uniform(1.5, 4.0)
                self._colonies.append({
                    "x": float(x), "y": float(y),
                    "radius": float(radius),
                    "is_blue": False, "has_gfp": False,
                    "morphology": "punctiform",
                    "brightness": self.rng.uniform(0.85, 1.0),
                    "idx": len(self._colonies),
                })
        self.n_colonies = len(self._colonies)

    def _add_satellite_colonies(self):
        """Add tiny satellite colonies near some existing colonies.

        Satellites are very small (1-2px) and appear 2-6px from parent.
        Common in some species (e.g., Proteus, Clostridium).
        """
        parents = [c for c in self._colonies
                   if self.rng.random() < self.satellite_fraction and c["radius"] > 4]
        for parent in parents:
            n_sat = self.rng.randint(1, 4)  # 1-3 satellites
            for _ in range(n_sat):
                angle = self.rng.uniform(0, 2 * np.pi)
                gap = parent["radius"] + self.rng.uniform(2, 6)
                sx = parent["x"] + gap * np.cos(angle)
                sy = parent["y"] + gap * np.sin(angle)

                # Check within dish
                dist_center = np.sqrt((sx - self.cx)**2 + (sy - self.cy)**2)
                if dist_center > self.plate_radius - 5:
                    continue

                # Check not in zone
                in_zone = False
                for disc in self.zone_discs:
                    d = np.sqrt((sx - disc["x"])**2 + (sy - disc["y"])**2)
                    if d < disc["radius"]:
                        in_zone = True
                        break
                if in_zone:
                    continue

                self._colonies.append({
                    "x": float(sx), "y": float(sy),
                    "radius": float(self.rng.uniform(1, 2.5)),
                    "is_blue": parent["is_blue"],
                    "has_gfp": parent["has_gfp"],
                    "morphology": "punctiform",
                    "brightness": parent["brightness"] * self.rng.uniform(0.8, 1.0),
                    "idx": len(self._colonies),
                    "is_satellite": True,
                })
        self.n_colonies = len(self._colonies)

    def _assign_morphology(self, radius):
        """Assign colony morphology based on size."""
        if radius < 5:
            return "punctiform"
        elif radius < 10:
            return "circular" if self.rng.random() < 0.7 else "irregular"
        else:
            choices = ["circular", "irregular", "spreading"]
            return self.rng.choice(choices, p=[0.3, 0.4, 0.3])

    def _render_all(self):
        """Pre-render all channels."""
        self._bf_image = self._render_bf()
        if self.staining == "xgal":
            self._blue_image = self._render_xgal()
        if self.staining == "gfp":
            self._gfp_image = self._render_gfp()

    def _render_bf(self):
        """Render brightfield (transmitted light) view of plate."""
        img = np.full((self.height, self.width), AGAR_LB, dtype=np.uint8)

        # Petri dish mask
        dish_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.circle(dish_mask, (self.cx, self.cy), self.plate_radius, 255, -1)

        # Agar texture: grain + radial gradient (uneven pour)
        rng_tex = np.random.RandomState(self.seed + 9000)
        texture = rng_tex.normal(0, 2.5, (self.height, self.width))
        # Slight radial gradient — agar slightly thicker in center (brighter)
        Y, X = np.ogrid[:self.height, :self.width]
        rdist = np.sqrt((X - self.cx) ** 2 + (Y - self.cy) ** 2).astype(np.float32)
        rdist /= max(1, self.plate_radius)
        # Off-center pour: gradient shifted by a random offset
        ox = rng_tex.uniform(-0.15, 0.15)
        oy = rng_tex.uniform(-0.15, 0.15)
        pour_dist = np.sqrt(((X / self.width - 0.5 - ox)) ** 2 +
                            ((Y / self.height - 0.5 - oy)) ** 2)
        pour_gradient = -5.0 * pour_dist  # center brighter by ~3-5 gray levels
        texture += pour_gradient
        img = np.clip(img.astype(np.float32) + texture, 0, 255).astype(np.uint8)

        # Bacterial lawn for "lawn" plate type (Kirby-Bauer background)
        if self.plate_type == "lawn":
            self._render_lawn(img, dish_mask)

        # Petri dish edge (plastic rim)
        cv2.circle(img, (self.cx, self.cy), self.plate_radius + 4, PETRI_EDGE_GRAY, 8)

        # Outside dish = dark (bench surface)
        outside = dish_mask == 0
        img[outside] = 40

        # Zone of inhibition discs (antibiotic paper)
        for disc in self.zone_discs:
            self._draw_disc(img, disc)

        # Streak loop trajectories (rendered under colonies)
        if self._streak_paths:
            self._draw_streak_paths(img)

        # Draw individual colonies (for spread/streak plates)
        for c in self._colonies:
            self._draw_colony_bf(img, c)

        # Soft optical blur — real plate photography is captured at low NA
        # with imperfect focus across a curved meniscus. A small gaussian
        # softens the cv2.circle pixel staircase and turns the bright
        # halos into realistic refraction glow.
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.7, sigmaY=0.7)

        # Light vignetting
        Y, X = np.ogrid[:self.height, :self.width]
        dist = np.sqrt((X - self.cx) ** 2 + (Y - self.cy) ** 2) / self.plate_radius
        vignette = 1.0 - 0.08 * dist ** 2
        img = np.clip(img.astype(np.float32) * vignette, 0, 255).astype(np.uint8)

        return img

    def _render_lawn(self, img, dish_mask):
        """Render a confluent bacterial lawn over the agar.

        Real Kirby-Bauer plates have a turbid, opaque off-white lawn with
        ~30-50 gray-level contrast against clear (zone-of-inhibition)
        agar.  The lawn is patchy at 1-3 mm scales (uneven swab pressure
        and wrist motion when spreading) and stippled at sub-mm scales
        (individual confluent microcolonies).  Zone edges are not sharp:
        antibiotic concentration falls off log-linearly with distance,
        producing a 10-25 px gradient where growth thins out.
        """
        rng_lawn = np.random.RandomState(self.seed + 9500)

        # Base lawn — heavily opaque
        lawn = np.full_like(img, LAWN_COLOR, dtype=np.float32)

        # Sub-mm stipple — individual microcolonies in the confluent mat
        stipple = rng_lawn.normal(0, 5.0, img.shape)
        lawn += stipple

        # Mid-scale patchiness — uneven swab spreading (3-10 mm patches)
        mid = rng_lawn.normal(0, 1.0, (32, 32))
        mid = cv2.resize(mid, (self.width, self.height),
                         interpolation=cv2.INTER_CUBIC)
        lawn += mid * 6.0

        # Streak marks from the cotton swab — long faint linear features
        # crossing the dish at random angles. These are characteristic of
        # spread-and-rotate swabbing technique.
        for _ in range(rng_lawn.randint(3, 7)):
            angle = rng_lawn.uniform(0, 2 * np.pi)
            offset = rng_lawn.uniform(-self.plate_radius * 0.6,
                                       self.plate_radius * 0.6)
            # Line equation: x*cos + y*sin = c
            Y, X = np.ogrid[:self.height, :self.width]
            d = (X - self.cx) * np.cos(angle) + (Y - self.cy) * np.sin(angle) - offset
            # Soft band ±3 px wide, +4 to +8 brightness
            streak = np.exp(-(d / 4.0) ** 2) * rng_lawn.uniform(4, 8)
            lawn += streak

        # Build zone mask: 0 inside inhibition zone (clear agar), 1 in
        # full lawn. Antibiotic diffusion gives a 15-25 px transition.
        zone_mask = np.ones((self.height, self.width), dtype=np.float32)
        Y, X = np.ogrid[:self.height, :self.width]
        for disc in self.zone_discs:
            dx, dy = int(disc["x"]), int(disc["y"])
            zone_r = float(disc["radius"])
            transition_w = max(8.0, zone_r * 0.3)  # wider transition for big zones
            dist = np.sqrt((X - dx)**2 + (Y - dy)**2).astype(np.float32)
            # Smooth sigmoid at zone boundary
            transition = np.clip(
                (dist - zone_r + transition_w) / transition_w, 0, 1
            )
            zone_mask = np.minimum(zone_mask, transition)

        # Build clear-zone agar layer (darker than ambient agar — clear
        # regions back-scatter less light from the bench surface).
        agar_layer = img.astype(np.float32)
        clear_layer = agar_layer + (LAWN_CLEAR - AGAR_LB)  # shift darker

        # Three-way blend: outside dish → unchanged, inside dish + lawn
        # area → bright lawn, inside dish + zone center → clear/dark agar.
        dish_f = (dish_mask / 255.0).astype(np.float32)
        lawn_layer = np.clip(lawn, 0, 255)

        # First substitute the agar inside the dish with the darker clear
        # version where the zone is fully clear (zone_mask=0); fade back
        # to the original agar away from any zone.
        agar_in_dish = agar_layer * (1 - dish_f) + (
            clear_layer * (1 - zone_mask) + agar_layer * zone_mask
        ) * dish_f

        blended = agar_in_dish * (1 - zone_mask * dish_f) + lawn_layer * (zone_mask * dish_f)
        np.copyto(img, np.clip(blended, 0, 255).astype(np.uint8))

    def _draw_streak_paths(self, img):
        """Draw inoculation-loop trajectories as bacterial mats.

        Each path is a polyline traced by the loop; bacterial growth
        along the path produces a visible turbid streak (Q1 confluent,
        Q2 thinner, Q3 faint, Q4 invisible).
        """
        for path in self._streak_paths:
            pts = path["pts"]
            intensity = path["intensity"]
            width = path["width"]
            if intensity <= 0 or len(pts) < 2:
                continue
            # Slightly jittered intensity per stroke
            jitter = self.rng.randint(-6, 7)
            v = int(np.clip(intensity + jitter, 0, 255))
            # Draw thick polyline = bacterial mat. Anti-alias for smooth edge.
            for i in range(len(pts) - 1):
                cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]),
                         v, width, lineType=cv2.LINE_AA)
            # Brighter inner core (the densest growth along the loop)
            if width >= 5:
                for i in range(len(pts) - 1):
                    cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]),
                             min(255, v + 8), max(1, width // 2),
                             lineType=cv2.LINE_AA)

    def _draw_disc(self, img, disc):
        """Draw an antibiotic paper disc with realistic appearance."""
        dx, dy = int(disc["x"]), int(disc["y"])
        dr = int(disc.get("disc_radius", 6))
        # White paper disc with slight texture
        cv2.circle(img, (dx, dy), dr, DISC_COLOR, -1)
        cv2.circle(img, (dx, dy), dr, DISC_BORDER, 1)
        # Subtle center mark (where antibiotic was applied)
        cv2.circle(img, (dx, dy), max(1, dr // 3), DISC_COLOR - 10, -1)

    def _draw_colony_bf(self, img, colony):
        """Draw a single colony on the brightfield image.

        v5 — punctiform colonies now use the same analytical dome ramp
        as circular colonies, plus an opacity scale that increases with
        radius (real pinpoint colonies are translucent; mature colonies
        opaque per Wikipedia colonial morphology / Hudson 101 / ASM
        gallery). Halo amplitude scales with sqrt(r) so small colonies
        don't get a disproportionately bright rim ring (the v4 bug:
        flat-disk punctiform body + r-independent halo glow rendered
        as visible donuts at the most common colony size).
        """
        x, y = int(colony["x"]), int(colony["y"])
        r = max(1, int(colony["radius"]))
        brightness = colony["brightness"]
        morphology = colony["morphology"]

        # Opacity scales with size — pinpoint colonies (≤0.5 mm ≈ 2.5 px)
        # are translucent (only ~5 above agar); mature colonies (>3 mm
        # ≈ 15 px) are fully opaque. References: Wikipedia colonial
        # morphology; Hudson "Bacterial Colony Morphology 101"; ASM
        # image gallery.
        opacity = float(np.clip((r - 2.0) / 8.0, 0.0, 1.0))  # 0 at r=2, 1 at r=10
        opacity = 0.35 + 0.65 * opacity  # never fully translucent — visible at r=2

        if colony["is_blue"]:
            base_val = int(COLONY_BLUE * brightness)
            halo_amp = 8.0 * np.sqrt(min(1.0, r / 8.0))  # gentler on dark colonies
        else:
            target = AGAR_LB + (COLONY_WHITE - AGAR_LB) * opacity * brightness
            base_val = int(max(AGAR_LB + 4, target))
            # Halo amplitude scales with sqrt(r): r=3 → 0.61×, r=6 → 0.87×,
            # r=10+ → 1.0×. Eliminates the bright-rim-around-dim-body
            # donut artifact that dominated the most common colony size.
            halo_amp = (12.0 + 6.0 * brightness) * np.sqrt(min(1.0, r / 8.0))

        # Smooth refractive halo — Gaussian glow centered on the colony
        # extending 2-3 px outside. v5: peak shifted INWARD by 0.5 px so
        # the brightest point of the halo overlaps the colony rim rather
        # than sitting just outside, eliminating the visible bright-ring
        # gap between dim body and agar.
        self._draw_halo_glow(img, x, y, r, halo_amp)

        if morphology == "punctiform":
            # v5: small dome instead of flat disk. Without this, low-
            # opacity punctiform bodies + bright halo glow rendered as
            # donut rings (centers ~5 above agar, rims ~25 above).
            self._draw_dome_colony(img, x, y, r, base_val)
        elif morphology == "circular":
            self._draw_dome_colony(img, x, y, r, base_val)
        elif morphology == "irregular":
            self._draw_irregular_colony(img, x, y, r, base_val, colony["idx"])
        elif morphology == "spreading":
            self._draw_spreading_colony(img, x, y, r, base_val, colony["idx"])

    def _draw_halo_glow(self, img, x, y, r, amplitude):
        """Smooth refractive-halo glow as additive Gaussian, peaking just
        outside the colony rim and decaying both inward and outward.

        v5: peak position is offset OUTWARD by ~1 px (was AT the rim);
        glow extends both directions so it lifts the rim of the dome
        AND fades smoothly into the surrounding agar, with no
        discontinuity at dist == r. Real plate photographs show a soft
        brightness halo from agar meniscus refraction that has no sharp
        edge at the colony boundary — it's a continuous gradient.
        """
        glow_r = r + max(3, int(r * 0.55))
        pad = glow_r + 1
        x0, x1 = max(0, x - pad), min(img.shape[1], x + pad + 1)
        y0, y1 = max(0, y - pad), min(img.shape[0], y + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
        dist = np.sqrt(xx * xx + yy * yy).astype(np.float32)
        # Peak ~1 px outside rim; sigma scales with r. The glow lifts both
        # the colony's outer rim (dist < r) and the surrounding agar
        # (r < dist < glow_r), giving a continuous bell rather than a
        # hard step at the colony boundary.
        peak_offset = 1.0
        sigma = max(1.8, float(r) * 0.35)
        outer = np.exp(-((dist - (r + peak_offset)) / sigma) ** 2) * amplitude
        # Damp inside the colony body so the dome shading dominates the
        # interior, but allow the rim to receive lift up to ~r-2 inward.
        inner_damp = np.clip((dist - (r - 2.5)) / 2.5, 0.0, 1.0)
        outer = outer * inner_damp
        # Clip well outside — beyond glow_r the gaussian is essentially 0.
        outer = np.where(dist <= glow_r + 2, outer, 0.0)
        roi = img[y0:y1, x0:x1].astype(np.float32)
        roi += outer
        img[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

    def _draw_dome_colony(self, img, x, y, r, base_val):
        """Draw a circular colony with smooth dome shading + surface texture.

        v3 fix — replace 3 concentric cv2.circle fills (which produced a
        bullseye-target artifact: 3 visible discrete rings on every colony)
        with an analytical radial dome ramp blended into the image, plus
        per-colony stipple texture. Real E. coli colonies under reflected
        light show a smooth gradient dome (Lambertian shading off a
        spherical cap) with a single bright apex catchlight, *not* three
        step-edge rings. References: ASM colony morphology image gallery
        (asm.org/image-gallery/colony-morphology); LibreTexts microbiology
        lab manuals — colonies are convex domes with smooth shading.
        """
        if r < 2:
            cv2.circle(img, (x, y), r, int(np.clip(base_val * 0.95, 0, 255)), -1)
            return

        # Bounding box around the colony
        pad = r + 1
        x0, x1 = max(0, x - pad), min(img.shape[1], x + pad + 1)
        y0, y1 = max(0, y - pad), min(img.shape[0], y + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
        dist = np.sqrt(xx * xx + yy * yy).astype(np.float32)
        mask = dist <= r
        if not mask.any():
            return

        # Spherical-cap shading: brightness peaks at center, falls smoothly
        # toward the rim. Single smooth ramp, no concentric rings.
        # h(d) = sqrt(1 - (d/r)^2) is the height of a hemisphere; raise to
        # 0.6 to flatten (real colony domes are flatter than a hemisphere).
        d_norm = np.clip(dist / max(1.0, float(r)), 0.0, 1.0)
        height = np.where(d_norm < 1.0,
                          np.sqrt(np.clip(1.0 - d_norm * d_norm, 0.0, 1.0)) ** 0.6,
                          0.0)
        # v4: brightness range [0.94, 1.05] of base_val — much shallower
        # dome gradient (~11%, well above visibility threshold but no
        # longer creating a visible "dark rim" against the bright halo
        # glow). Real top-down colonies on LB have a subtle dome, not a
        # strong center hot-spot.
        dome = base_val * (0.94 + 0.11 * height)

        # Per-colony surface stipple — real colony bodies are not flat
        # fills; they have polysaccharide micro-texture / sub-pixel
        # roughness. Use a per-colony RNG keyed on integer position so
        # the same colony renders identically on re-snap.
        col_rng = np.random.default_rng(seed=int(x * 7919 + y * 31 + r))
        stipple_amp = 4.0 if r >= 6 else 2.5
        stipple = col_rng.normal(0.0, stipple_amp, dist.shape).astype(np.float32)
        # Damp stipple near the rim so it doesn't break the dome contour.
        stipple *= np.clip(1.0 - d_norm, 0.0, 1.0)

        # Off-center apex catchlight (light source upper-left in plate photos)
        cx_off, cy_off = -r * 0.18, -r * 0.18
        catch_dist = np.sqrt((xx - cx_off) ** 2 + (yy - cy_off) ** 2)
        catch_sigma = max(1.5, r * 0.25)
        catch = np.exp(-(catch_dist / catch_sigma) ** 2) * (base_val * 0.06)

        new_vals = dome + stipple + catch
        # Composite only inside the colony footprint
        roi = img[y0:y1, x0:x1].astype(np.float32)
        roi[mask] = np.clip(new_vals[mask], 0, 255)
        img[y0:y1, x0:x1] = roi.astype(np.uint8)

    def _draw_irregular_colony(self, img, x, y, r, base_val, seed):
        """Draw a colony with irregular edges + smooth dome shading.

        v3 fix — fillPoly produces a flat fill which then got a single
        bright concentric circle slapped on top (visible bullseye). Now:
        fillPoly to a temp mask, then composite the same smooth analytical
        dome shading used in _draw_dome_colony.
        """
        rng = np.random.RandomState(seed + 70000)
        n_pts = 24
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        radii = r * (1.0 + rng.normal(0, 0.18, n_pts))
        radii = np.clip(radii, r * 0.65, r * 1.35)

        pts = np.array([
            [int(x + ri * np.cos(a)), int(y + ri * np.sin(a))]
            for a, ri in zip(angles, radii)
        ], dtype=np.int32)

        # Bounding box (slightly padded for the irregular rim)
        pad = int(r * 1.4) + 1
        x0, x1 = max(0, x - pad), min(img.shape[1], x + pad + 1)
        y0, y1 = max(0, y - pad), min(img.shape[0], y + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        # Build a mask of the irregular footprint
        mask_full = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_full, [pts], 255)
        mask = mask_full[y0:y1, x0:x1] > 0
        if not mask.any():
            return

        yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
        dist = np.sqrt(xx * xx + yy * yy).astype(np.float32)
        d_norm = np.clip(dist / max(1.0, float(r)), 0.0, 1.0)
        height = np.where(d_norm < 1.0,
                          np.sqrt(np.clip(1.0 - d_norm * d_norm, 0.0, 1.0)) ** 0.55,
                          0.0)
        dome = base_val * (0.92 + 0.13 * height)  # v4: shallower gradient, no bright center pop

        col_rng = np.random.default_rng(seed=int(x * 7919 + y * 31 + r + 17))
        stipple = col_rng.normal(0.0, 4.5, dist.shape).astype(np.float32)
        stipple *= np.clip(1.0 - d_norm, 0.0, 1.0)

        cx_off, cy_off = -r * 0.18, -r * 0.18
        catch_dist = np.sqrt((xx - cx_off) ** 2 + (yy - cy_off) ** 2)
        catch_sigma = max(1.5, r * 0.28)
        catch = np.exp(-(catch_dist / catch_sigma) ** 2) * (base_val * 0.07)

        new_vals = dome + stipple + catch
        roi = img[y0:y1, x0:x1].astype(np.float32)
        roi[mask] = np.clip(new_vals[mask], 0, 255)
        img[y0:y1, x0:x1] = roi.astype(np.uint8)

    def _draw_spreading_colony(self, img, x, y, r, base_val, seed):
        """Draw a spreading colony with rhizoid edge + smooth dome center.

        v3 fix — was: hard cv2.circle + 5-12 straight cv2.line tendrils
        (tendrils read as printed dashes radiating from a clean disk). Now:
        smooth dome at the dense center + a noisy edge mask via thresholded
        gaussian-blurred random field, giving the rhizoid/fuzzy outline of
        real Bacillus/Proteus spreading colonies. References: ASM colony
        morphology gallery (rhizoid form).
        """
        rng = np.random.RandomState(seed + 80000)

        pad = int(r * 1.5) + 2
        x0, x1 = max(0, x - pad), min(img.shape[1], x + pad + 1)
        y0, y1 = max(0, y - pad), min(img.shape[0], y + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.ogrid[y0 - y:y1 - y, x0 - x:x1 - x]
        dist = np.sqrt(xx * xx + yy * yy).astype(np.float32)

        # Spreading edge: random-field-thresholded mask gives a noisy,
        # filamentous outline rather than a smooth circle. Real rhizoid
        # colonies have ragged ~r/4-wide spreading frontiers.
        noise_field = rng.normal(0, 1.0, dist.shape).astype(np.float32)
        noise_field = cv2.GaussianBlur(noise_field, (0, 0), sigmaX=2.0, sigmaY=2.0)
        # Effective radius = r + noise * (r * 0.20)
        local_r = float(r) + noise_field * (float(r) * 0.22)
        mask = dist <= local_r
        if not mask.any():
            return

        # Smooth dome shading on the central dense region
        d_norm = np.clip(dist / max(1.0, float(r)), 0.0, 1.0)
        height = np.where(d_norm < 1.0,
                          np.sqrt(np.clip(1.0 - d_norm * d_norm, 0.0, 1.0)) ** 0.5,
                          0.0)
        dome = base_val * (0.90 + 0.13 * height)  # v4: gentler dome

        # Thinner, more transparent at the edge (sparse spreading mat)
        edge_alpha = np.clip(1.0 - np.clip((dist - r * 0.6) / max(1.0, r * 0.55), 0.0, 1.0), 0.0, 1.0)

        col_rng = np.random.default_rng(seed=int(x * 7919 + y * 31 + r + 41))
        stipple = col_rng.normal(0.0, 5.5, dist.shape).astype(np.float32)
        # Stipple fades near rim alongside the dome
        stipple *= edge_alpha

        roi = img[y0:y1, x0:x1].astype(np.float32)
        composed = dome * edge_alpha + roi * (1.0 - edge_alpha) + stipple
        roi[mask] = np.clip(composed[mask], 0, 255)
        img[y0:y1, x0:x1] = roi.astype(np.uint8)

    def _render_xgal(self):
        """Render X-gal blue/white screening channel.

        Returns image where blue colonies are bright, white colonies are dim.
        This is the "blue channel" — useful for distinguishing insert+ from insert-.
        """
        img = np.zeros((self.height, self.width), dtype=np.uint8)

        for c in self._colonies:
            x, y = int(c["x"]), int(c["y"])
            r = max(1, int(c["radius"]))
            if c["is_blue"]:
                # Blue colony: bright in blue channel
                intensity = int(200 * c["brightness"])
                cv2.circle(img, (x, y), r, intensity, -1)
            else:
                # White colony: dim in blue channel
                intensity = int(40 * c["brightness"])
                cv2.circle(img, (x, y), r, intensity, -1)

        return img

    def _render_gfp(self):
        """Render GFP fluorescence channel.

        Returns image where GFP+ colonies are bright.
        """
        img = np.zeros((self.height, self.width), dtype=np.uint8)

        for c in self._colonies:
            if not c["has_gfp"]:
                continue
            x, y = int(c["x"]), int(c["y"])
            r = max(1, int(c["radius"]))
            intensity = int(180 * c["brightness"])
            # Bright center, dimmer edge (simple two-circle approach)
            cv2.circle(img, (x, y), r + 1, max(0, intensity // 3), -1)
            cv2.circle(img, (x, y), r, intensity, -1)
            cv2.circle(img, (x, y), max(1, r // 2), min(255, int(intensity * 1.1)), -1)

        # Slight Gaussian blur for natural falloff
        img = cv2.GaussianBlur(img, (3, 3), 0.8)

        # Add faint read noise
        noise = self.rng.normal(0, 3, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img

    def step(self, dt: float = 1.0):
        """Advance colony growth by one time step.

        Uses logistic growth: dr/dt = rate * r * (1 - r/r_max)
        Each colony grows independently toward max_colony_radius.
        After reaching max radius, colony edges fluctuate (morphology jitter).
        Only has effect when dynamic=True.
        """
        if not self.dynamic:
            return

        self._time_step += 1
        for c in self._colonies:
            r = c["radius"]
            r_max = self.max_colony_radius
            rate = c.get("growth_rate", self.growth_rate)

            if r < r_max * 0.98:
                # Active growth: logistic model
                dr = rate * r * (1.0 - r / r_max) * dt
                dr += self.rng.normal(0, abs(dr) * 0.05)
                c["radius"] = max(c.get("initial_radius", 1.0),
                                  min(r_max, r + dr))
            else:
                # Post-plateau: edge jitter (irregular growth front)
                jitter = self.rng.normal(0, 0.3) * dt
                c["radius"] = np.clip(r + jitter, r_max * 0.95, r_max * 1.05)

            # v5: maturity-modulated apparent brightness. Real plates
            # show pinpoint colonies (just emerged from inoculum) as
            # translucent / pale-yellow, with full opaque white only
            # at maturity. Without this scaling, every colony renders
            # at its initial uniform-random brightness regardless of
            # growth phase — an agent counting at early time-points
            # would treat just-emerged 1-px-radius dots as if they
            # were mature ones.
            if "_base_brightness" not in c:
                c["_base_brightness"] = c["brightness"]
            mature_frac = float(np.clip(c["radius"] / r_max, 0.0, 1.0))
            # 60% of base brightness when just emerged, 100% at plateau.
            c["brightness"] = c["_base_brightness"] * (0.60 + 0.40 * mature_frac)

        self._dirty = True  # lazy re-render on next snap_frame()

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step (no SLM effects)."""
        self.step(dt)

    def get_growth_data(self):
        """Return colony size data for growth tracking.

        Returns dict with per-colony radii and time step.
        """
        return {
            "time_step": self._time_step,
            "radii": [round(c["radius"], 2) for c in self._colonies],
            "initial_radii": [round(c.get("initial_radius", c["radius"]), 2)
                              for c in self._colonies],
            "growth_rates": [round(c.get("growth_rate", self.growth_rate), 4)
                             for c in self._colonies],
        }

    def set_focal_plane(self, z):
        """No-op: colony counter has fixed focus."""
        pass

    def _update_mode(self):
        """Update rendering mode from device state (Channel device)."""
        if "Channel" not in self.state_devices:
            return  # keep current mode when no devices are registered
        channel = self.state_devices["Channel"]
        label = channel.get("label", channel.get("Label", "transmitted"))
        if "transmitted" in label:
            self.mode = 0
        elif "blue" in label:
            self.mode = 1
        elif "GFP" in label:
            self.mode = 2

    def snap_frame(self, **kwargs):
        """Return current frame based on mode."""
        # Lazy re-render if dirty (dynamics changed state)
        if self._dirty:
            self._render_all()
            self._dirty = False

        self._update_mode()
        if self.mode == 0:
            return self._bf_image.copy()
        elif self.mode == 1:
            if self._blue_image is not None:
                return self._blue_image.copy()
            return np.zeros((self.height, self.width), dtype=np.uint8)
        elif self.mode == 2:
            if self._gfp_image is not None:
                return self._gfp_image.copy()
            return np.zeros((self.height, self.width), dtype=np.uint8)
        return self._bf_image.copy()

    def get_ground_truth(self):
        """Return colony data for grading."""
        n_total = len(self._colonies)
        n_blue = sum(1 for c in self._colonies if c["is_blue"])
        n_white = n_total - n_blue
        n_gfp = sum(1 for c in self._colonies if c["has_gfp"])

        morphology_counts = {}
        for c in self._colonies:
            m = c["morphology"]
            morphology_counts[m] = morphology_counts.get(m, 0) + 1

        mean_radius = np.mean([c["radius"] for c in self._colonies]) if self._colonies else 0
        size_std = np.std([c["radius"] for c in self._colonies]) if self._colonies else 0

        # Zone data
        zone_data = []
        for disc in self.zone_discs:
            zone_data.append({
                "x": disc["x"],
                "y": disc["y"],
                "zone_diameter": disc["radius"] * 2,
                "antibiotic": disc.get("antibiotic", "unknown"),
            })

        return {
            "n_colonies": n_total,
            "n_blue": n_blue,
            "n_white": n_white,
            "n_gfp": n_gfp,
            "blue_fraction": round(n_blue / n_total, 3) if n_total > 0 else 0,
            "morphology_counts": morphology_counts,
            "mean_colony_radius": round(float(mean_radius), 1),
            "size_std": round(float(size_std), 1),
            "plate_type": self.plate_type,
            "distribution": getattr(self, "distribution", "random"),
            "staining": self.staining,
            "zones_of_inhibition": zone_data,
            "colony_positions": [
                {"x": round(c["x"], 1), "y": round(c["y"], 1),
                 "radius": round(c["radius"], 1), "is_blue": c["is_blue"],
                 "morphology": c["morphology"]}
                for c in self._colonies
            ],
        }
