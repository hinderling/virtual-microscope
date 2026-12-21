"""
Colony Counter Simulator — Photorealistic bacterial colonies on agar plates.

Renders a top-down laboratory macro / GelDoc photograph of a polystyrene Petri
dish with bacterial colonies on translucent agar.

Applications:
  - Colony counting (transformation efficiency)
  - Blue/white screening (X-gal, β-galactosidase / lacZ)
  - GFP fluorescence colony screening (blue-LED / UV transilluminator)
  - Antibiotic susceptibility (Kirby-Bauer disk diffusion)
  - Colony morphology classification

Devices: Camera (RGB) + Channel + Shutter. Single zoom level, whole-plate view.
World: 512×512×3 RGB camera image of a circular Petri dish.

Plate types:
  - "spread": isolated colonies (dilution plating / transformation)
  - "streak": quadrant streak (isolation from mixed culture)
  - "lawn": confluent bacterial lawn (for disk diffusion / susceptibility)
"""

from __future__ import annotations

from typing import Optional
import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import fast_blur


# ── Legacy grayscale constants (kept for API backwards compatibility) ───
AGAR_LB = 200
AGAR_XGAL = 195
COLONY_WHITE = 240
COLONY_CREAM = 225
COLONY_BLUE = 140
LAWN_COLOR = 235
LAWN_CLEAR = 175
PETRI_EDGE_GRAY = 160
DISC_COLOR = 245
DISC_BORDER = 175


# ── Photometric RGB color palettes (empirically matched to lab macro photos) ──
# Luminous warm honey-champagne translucent backlit LB agar on matte dark bench
_LB_AGAR_RGB = np.array([228.0, 205.0, 158.0], dtype=np.float32)
_LB_AGAR_EDGE_RGB = np.array([186.0, 163.0, 118.0], dtype=np.float32)
_LB_COLONY_CORE_RGB = np.array([248.0, 236.0, 206.0], dtype=np.float32)
_LB_COLONY_RIM_RGB = np.array([228.0, 211.0, 174.0], dtype=np.float32)
_LB_LAWN_RGB = np.array([234.0, 222.0, 190.0], dtype=np.float32)
_LB_CLEAR_RGB = np.array([178.0, 158.0, 118.0], dtype=np.float32)

# X-gal blue-white screening agar (luminous translucent pale champagne-ivory LB+X-gal gel,
# matching real backlit blue-white screening plates with deep Prussian-teal LacZ+ domes)
_XGAL_AGAR_RGB = np.array([214.0, 204.0, 174.0], dtype=np.float32)
_XGAL_AGAR_EDGE_RGB = np.array([178.0, 169.0, 142.0], dtype=np.float32)
_XGAL_WHITE_CORE_RGB = np.array([249.0, 243.0, 224.0], dtype=np.float32)
_XGAL_WHITE_RIM_RGB = np.array([224.0, 216.0, 194.0], dtype=np.float32)
_XGAL_BLUE_CORE_RGB = np.array([8.0, 68.0, 110.0], dtype=np.float32)
_XGAL_BLUE_MID_RGB = np.array([42.0, 126.0, 152.0], dtype=np.float32)
_XGAL_BLUE_RIM_RGB = np.array([204.0, 218.0, 210.0], dtype=np.float32)

# Mode 1: Blue-white screening filter / cool backlit lightbox
_BLUE_CH_AGAR_RGB = np.array([174.0, 184.0, 178.0], dtype=np.float32)
_BLUE_CH_AGAR_EDGE_RGB = np.array([144.0, 154.0, 148.0], dtype=np.float32)
_BLUE_CH_WHITE_CORE_RGB = np.array([244.0, 242.0, 230.0], dtype=np.float32)
_BLUE_CH_WHITE_RIM_RGB = np.array([210.0, 216.0, 208.0], dtype=np.float32)
_BLUE_CH_BLUE_CORE_RGB = np.array([10.0, 82.0, 134.0], dtype=np.float32)
_BLUE_CH_BLUE_MID_RGB = np.array([46.0, 132.0, 166.0], dtype=np.float32)
_BLUE_CH_BLUE_RIM_RGB = np.array([194.0, 216.0, 214.0], dtype=np.float32)

# Mode 2: GFP fluorescence (GelDoc blue-LED transilluminator + emerald-green emission)
_GFP_BENCH_RGB = np.array([4.0, 5.2, 4.4], dtype=np.float32)
_GFP_AGAR_RGB = np.array([20.0, 42.0, 22.0], dtype=np.float32)
_GFP_AGAR_EDGE_RGB = np.array([13.0, 28.0, 15.0], dtype=np.float32)
_GFP_DIM_COLONY_RGB = np.array([34.0, 64.0, 34.0], dtype=np.float32)
_GFP_POS_CORE_RGB = np.array([134.0, 255.0, 138.0], dtype=np.float32)
_GFP_POS_APEX_RGB = np.array([210.0, 255.0, 176.0], dtype=np.float32)
_GFP_POS_RIM_RGB = np.array([26.0, 172.0, 48.0], dtype=np.float32)

# Directional key light (upper-left overhead studio/lightbox illumination)
_LIGHT_DIR = np.array([-0.50, -0.56, 0.66], dtype=np.float32)
_LIGHT_DIR /= np.linalg.norm(_LIGHT_DIR)
_HALF_DIR = _LIGHT_DIR + np.array([0.0, 0.0, 1.0], dtype=np.float32)
_HALF_DIR /= np.linalg.norm(_HALF_DIR)


class ColonySim:
    """Simulates a bacterial colony plate for top-down RGB imaging.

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
        None (plain LB), "xgal" or "blue-white" (blue/white lacZ screening),
        "gfp" (GFP fluorescence expression).
    blue_fraction : float
        Fraction of colonies that are blue (for X-gal / blue-white). 0.0-1.0.
    zone_discs : list or None
        List of dicts with {x, y, radius, antibiotic, disc_radius} for
        zones of inhibition. radius = zone of inhibition radius in pixels.
    satellite_fraction : float
        Fraction of colonies that spawn 1-3 tiny satellite colonies nearby.
    seed : int
        Random seed for reproducibility.
    """

    instrument_class: str = "colony_counter"
    supports_transmitted: bool = False
    continuous: bool = False
    wellplate_supported: bool = False
    sample_capabilities: dict = {
        "instrument_class": "colony_counter",
        "supports_transmitted": False,
        "supports_epi": False,
    }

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
        self._is_xgal = staining in ("xgal", "blue-white")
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

        # Mode: 0=BF/plate-image, 1=blue-channel (X-gal), 2=GFP fluorescence
        self.mode = 0

        # Camera properties (true RGB camera sensor)
        self.rgb_mode = True
        self.pixel_dtype = np.uint8
        self.camera_offset = [0, 0]
        self.objective_state = 0  # single zoom
        self.focal_plane = 0.0    # Z-focus defocus offset (0.0 = sharp focus)
        self.state_devices = {}   # populated by bridge.update_state()

        # Sensor noise RNG (deterministic per seed, fresh noise each snap)
        self._sensor_rng = np.random.default_rng(seed + 104729)

        # Colony data (preserve exact RNG draw order for ground-truth parity)
        self._colonies = []
        self._streak_paths = []
        self._generate_colonies()
        if self.satellite_fraction > 0:
            self._add_satellite_colonies()

        # Store initial radii for growth tracking
        if self.dynamic:
            for c in self._colonies:
                c["initial_radius"] = c["radius"]
                c["growth_rate"] = self.growth_rate * self.rng.uniform(0.7, 1.3)
                c["_base_brightness"] = c["brightness"]
                mf = float(np.clip(c["radius"] / self.max_colony_radius, 0.0, 1.0))
                c["brightness"] = c["_base_brightness"] * (0.60 + 0.40 * mf)

        # Precompute shared polar coordinate grids & static caches
        self._init_geometry_grids()
        self._shape_param_cache: dict[int, tuple] = {}
        self._static_bg_cache: dict[int, np.ndarray] = {}
        self._clean_frame_cache: dict[int, np.ndarray] = {}

        # Legacy image attributes populated lazily / for mode 0
        self._bf_image: Optional[np.ndarray] = None
        self._blue_image: Optional[np.ndarray] = None
        self._gfp_image: Optional[np.ndarray] = None
        self._dirty = False

        # Pre-warm mode 0 so first snap is instant
        self._get_clean_frame(0)

    # ── Geometry grids & static plate caching ───────────────────────────

    def _init_geometry_grids(self) -> None:
        """Precompute 512×512 polar & lighting maps once per sim instance."""
        yy, xx = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
        dx = xx - float(self.cx)
        dy = yy - float(self.cy)
        self._dx = dx
        self._dy = dy
        self._r_px = np.hypot(dx, dy)
        self._theta = np.arctan2(dy, dx)
        self._r_norm = self._r_px / max(1.0, float(self.plate_radius))

        # Subtle uneven lightbox / overhead illumination map (fixed per plate)
        rng_illum = np.random.RandomState(self.seed + 51001)
        ox = float(rng_illum.uniform(-0.14, 0.14))
        oy = float(rng_illum.uniform(-0.14, 0.14))
        nx = dx / max(1.0, float(self.plate_radius))
        ny = dy / max(1.0, float(self.plate_radius))
        # Soft vignette + slight off-center illumination hotspot
        d2 = (nx - ox) ** 2 + (ny - oy) ** 2
        self._illum_map = np.clip(1.04 - 0.11 * d2, 0.78, 1.06).astype(np.float32)
        # Subtle directional overhead gradient (upper-left slightly brighter)
        self._dir_grad = np.clip(
            1.0 - 0.055 * (nx * 0.7 + ny * 0.7), 0.90, 1.08
        ).astype(np.float32)

        # Shared organic agar micro-texture & gentle pour ripples (cached once)
        rng_tex = np.random.RandomState(self.seed + 9000)
        low_var = rng_tex.normal(0.0, 1.0, (12, 12)).astype(np.float32)
        low_var = cv2.resize(
            low_var, (self.width, self.height), interpolation=cv2.INTER_CUBIC
        )
        mid_var = rng_tex.normal(0.0, 1.0, (64, 64)).astype(np.float32)
        mid_var = cv2.resize(
            mid_var, (self.width, self.height), interpolation=cv2.INTER_LINEAR
        )
        fine_var = rng_tex.normal(0.0, 1.0, (self.height, self.width)).astype(np.float32)
        fine_var = cv2.GaussianBlur(fine_var, (0, 0), 0.70)
        self._agar_texture = (
            low_var * 1.4 + mid_var * 0.75 + fine_var * 0.95
        ).astype(np.float32)

        # Delicate organic condensation micro-droplets clustered along an arc near the rim
        # (authentic laboratory incubator condensation on Petri dish lid/agar perimeter)
        self._condensation_hi = np.zeros((self.height, self.width), dtype=np.float32)
        self._condensation_lo = np.zeros((self.height, self.width), dtype=np.float32)
        arc_center = float(rng_tex.uniform(-2.6, -1.6))  # upper-left rim arc
        n_arc_drops = int(rng_tex.randint(45, 78))
        for _ in range(n_arc_drops):
            ang = arc_center + float(rng_tex.normal(0.0, 0.36))
            rr = float(rng_tex.uniform(0.84, 0.965)) * self.plate_radius
            sx = self.cx + rr * np.cos(ang)
            sy = self.cy + rr * np.sin(ang)
            dr_b = float(rng_tex.uniform(0.7, 1.7))
            ix, iy = int(round(sx)), int(round(sy))
            if 3 <= ix < self.width - 3 and 3 <= iy < self.height - 3:
                amp = float(rng_tex.uniform(7.0, 18.0))
                cv2.circle(self._condensation_hi, (ix, iy), max(1, int(round(dr_b))), amp, -1, cv2.LINE_AA)
                cv2.circle(self._condensation_lo, (ix + 1, iy + 1), max(1, int(round(dr_b))), amp * 0.55, -1, cv2.LINE_AA)
        # Scattered ultra-faint micro-bubbles across the plate interior
        n_specks = int(rng_tex.randint(18, 34))
        for _ in range(n_specks):
            ang = rng_tex.uniform(0.0, 2.0 * np.pi)
            rr = rng_tex.uniform(0.10, 0.92) * self.plate_radius
            sx = int(self.cx + rr * np.cos(ang))
            sy = int(self.cy + rr * np.sin(ang))
            if 2 <= sx < self.width - 2 and 2 <= sy < self.height - 2:
                amp = float(rng_tex.uniform(3.0, 9.0))
                cv2.circle(self._condensation_hi, (sx, sy), 1, amp, -1)
        self._condensation_hi = cv2.GaussianBlur(self._condensation_hi, (0, 0), 0.70)
        self._condensation_lo = cv2.GaussianBlur(self._condensation_lo, (0, 0), 0.85)
        self._condensation = self._condensation_hi

        # Ultra-delicate L-spreader / inoculation loop micro-scratches on agar surface
        self._spreader_marks = np.zeros((self.height, self.width), dtype=np.float32)
        if self.plate_type == "spread":
            n_arcs = int(rng_tex.randint(5, 9))
            for _ in range(n_arcs):
                acx = int(self.cx + rng_tex.uniform(-55, 55))
                acy = int(self.cy + rng_tex.uniform(-55, 55))
                ar = int(rng_tex.uniform(55, 165))
                a0 = float(rng_tex.uniform(0, 360))
                da = float(rng_tex.uniform(35, 95))
                val = float(rng_tex.uniform(1.8, 3.8))
                cv2.ellipse(
                    self._spreader_marks, (acx, acy), (ar, int(ar * rng_tex.uniform(0.75, 1.0))),
                    float(rng_tex.uniform(0, 180)), a0, a0 + da, val, 1, cv2.LINE_AA,
                )
            self._spreader_marks = cv2.GaussianBlur(self._spreader_marks, (0, 0), 0.85)
            self._spreader_marks *= np.clip((self.plate_radius - 6.0 - self._r_px) * 0.25, 0.0, 1.0)

        # Reusable smooth colony biofilm micro-grain field (avoids per-colony RNG!)
        col_g = rng_tex.normal(0.0, 1.0, (128, 128)).astype(np.float32)
        self._colony_microtex = cv2.resize(
            col_g, (self.width, self.height), interpolation=cv2.INTER_CUBIC
        )

        # Bench matte micro-grain
        bench_grain = rng_tex.normal(0.0, 1.6, (self.height, self.width)).astype(np.float32)
        self._bench_grain = cv2.GaussianBlur(bench_grain, (0, 0), 0.55)

        # Dish molding lug phase
        self._lug_phase = float(rng_tex.uniform(0.0, 2.0 * np.pi / 3.0))

    # ── Colony generation (exact ground-truth & RNG contract preserved) ─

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
        is_blue = self._is_xgal and self.rng.random() < self.blue_fraction
        has_gfp = self.staining == "gfp" and self.rng.random() < 0.5
        morphology = self._assign_morphology(radius)
        brightness = self.rng.uniform(0.70, 1.05)
        return {
            "x": float(x), "y": float(y), "radius": float(radius),
            "is_blue": is_blue, "has_gfp": has_gfp,
            "morphology": morphology, "brightness": brightness, "idx": idx,
        }

    def _check_overlap(self, x, y, radius):
        """Return True if (x, y, radius) overlaps existing colonies or zones."""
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
        """Clustered placement — Thomas cluster process."""
        min_r, max_r = self.colony_size_range
        n_clusters = max(3, self.n_colonies // 15)
        cluster_sigma = 30.0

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
        """Regular (inhibitory) placement — quasi-hexagonal spacing."""
        min_r, max_r = self.colony_size_range
        plate_area = np.pi * self.plate_radius ** 2
        area_per_colony = plate_area / max(1, self.n_colonies)
        spacing = np.sqrt(area_per_colony / 0.9)

        candidates = []
        row = 0
        y = self.cy - self.plate_radius + spacing * 0.5
        while y < self.cy + self.plate_radius:
            offset = (spacing * 0.5) if row % 2 else 0
            x = self.cx - self.plate_radius + offset + spacing * 0.5
            while x < self.cx + self.plate_radius:
                if self._in_plate(x, y, margin=max_r + 5):
                    jx = x + self.rng.uniform(-0.15, 0.15) * spacing
                    jy = y + self.rng.uniform(-0.15, 0.15) * spacing
                    if self._in_plate(jx, jy, margin=max_r + 5):
                        candidates.append((jx, jy))
                x += spacing
            y += spacing * 0.866
            row += 1

        self.rng.shuffle(candidates)
        candidates = candidates[:self.n_colonies]

        for idx, (x, y) in enumerate(candidates):
            col = self._place_colony(x, y, idx)
            col["radius"] = float(np.clip(
                self.rng.normal((min_r + max_r) / 2, (max_r - min_r) * 0.15),
                min_r, max_r))
            self._colonies.append(col)

        self.n_colonies = len(self._colonies)

    def _generate_streak_colonies(self):
        """Generate colonies + streak loop trajectories in quadrant pattern."""
        min_r, max_r = self.colony_size_range

        quadrant_angles = [
            (0, np.pi / 2),
            (np.pi / 2, np.pi),
            (np.pi, 3 * np.pi / 2),
            (3 * np.pi / 2, 2 * np.pi),
        ]
        densities = [0.6, 0.3, 0.15, 0.05]

        self._streak_paths = []
        path_intensities = [222, 215, 208, 0]
        path_widths = [10, 6, 3, 0]

        for qi, (a_start, a_end) in enumerate(quadrant_angles):
            if path_widths[qi] <= 0:
                continue
            n_strokes = self.rng.randint(3, 5)
            prev_a_mid = (quadrant_angles[(qi - 1) % 4][0]
                          + quadrant_angles[(qi - 1) % 4][1]) / 2
            for _ in range(n_strokes):
                pickup_a = prev_a_mid + self.rng.uniform(-0.25, 0.25)
                pickup_r = self.rng.uniform(0.55, 0.85) * (self.plate_radius - 20)
                end_a = self.rng.uniform(a_start + 0.1, a_end - 0.1)
                end_r = self.rng.uniform(0.55, 0.88) * (self.plate_radius - 20)
                ctrl_a = (pickup_a + end_a) / 2 + self.rng.uniform(-0.15, 0.15)
                ctrl_r = self.rng.uniform(0.30, 0.55) * (self.plate_radius - 20)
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
                    aa += self.rng.normal(0, 0.012)
                    rr += self.rng.normal(0, 1.5)
                    pts.append((self.cx + rr * np.cos(aa),
                                self.cy + rr * np.sin(aa)))
                self._streak_paths.append({
                    "pts": np.array(pts, dtype=np.int32),
                    "intensity": path_intensities[qi],
                    "width": path_widths[qi],
                    "quadrant": qi,
                })

        for qi, (a_start, a_end) in enumerate(quadrant_angles):
            n_target = max(3, int(self.n_colonies * densities[qi]))
            placed = 0
            for _ in range(n_target * 20):
                if placed >= n_target:
                    break

                if self._streak_paths and self.rng.random() < 0.7:
                    qpaths = [p for p in self._streak_paths
                              if p["intensity"] > 0
                              and self._point_in_quadrant(p["pts"][-1],
                                                          a_start, a_end)]
                    if qpaths:
                        path = qpaths[self.rng.randint(0, len(qpaths))]
                        idx = self.rng.randint(0, len(path["pts"]))
                        bx, by = path["pts"][idx]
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

                ok = True
                for c in self._colonies:
                    dist = np.sqrt((x - c["x"]) ** 2 + (y - c["y"]) ** 2)
                    if dist < radius + c["radius"] + 2:
                        ok = False
                        break
                if not ok:
                    continue

                if not self._in_plate(x, y, margin=max_r + 5):
                    continue

                is_blue = self._is_xgal and self.rng.random() < self.blue_fraction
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
        dx = pt[0] - 256
        dy = pt[1] - 256
        a = np.arctan2(dy, dx) % (2 * np.pi)
        return a_start <= a <= a_end

    def _generate_lawn_edge_colonies(self):
        """Generate visible individual colonies at zone boundaries."""
        for disc in self.zone_discs:
            zone_r = disc["radius"]
            dx, dy = disc["x"], disc["y"]
            n_edge = self.rng.randint(5, 16)
            for _ in range(n_edge * 5):
                if len([c for c in self._colonies
                        if np.sqrt((c["x"] - dx) ** 2 + (c["y"] - dy) ** 2) > zone_r - 5]) >= n_edge:
                    break
                angle = self.rng.uniform(0, 2 * np.pi)
                r_pos = zone_r + self.rng.uniform(-3, 8)
                x = dx + r_pos * np.cos(angle)
                y = dy + r_pos * np.sin(angle)

                if np.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2) > self.plate_radius - 5:
                    continue

                in_other_zone = False
                for other in self.zone_discs:
                    if other is disc:
                        continue
                    d = np.sqrt((x - other["x"]) ** 2 + (y - other["y"]) ** 2)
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
        """Add tiny satellite colonies near some existing colonies."""
        parents = [c for c in self._colonies
                   if self.rng.random() < self.satellite_fraction and c["radius"] > 4]
        for parent in parents:
            n_sat = self.rng.randint(1, 4)
            for _ in range(n_sat):
                angle = self.rng.uniform(0, 2 * np.pi)
                gap = parent["radius"] + self.rng.uniform(2, 6)
                sx = parent["x"] + gap * np.cos(angle)
                sy = parent["y"] + gap * np.sin(angle)

                dist_center = np.sqrt((sx - self.cx) ** 2 + (sy - self.cy) ** 2)
                if dist_center > self.plate_radius - 5:
                    continue

                in_zone = False
                for disc in self.zone_discs:
                    d = np.sqrt((sx - disc["x"]) ** 2 + (sy - disc["y"]) ** 2)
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

    # ── Static Petri Dish + Agar Background Rendering (cached per mode) ──

    def _get_static_bg(self, mode: int) -> np.ndarray:
        """Build (or return cached) static bench + Petri dish rim + agar base."""
        if mode in self._static_bg_cache:
            return self._static_bg_cache[mode]

        if mode == 2:
            bg = self._build_static_gfp_bg()
        else:
            bg = self._build_static_plate_bg(mode)

        self._static_bg_cache[mode] = bg
        return bg

    def _build_static_plate_bg(self, mode: int) -> np.ndarray:
        """Render photorealistic dark bench, double-walled polystyrene Petri
        dish rim, curved agar meniscus, translucent agar, optional lawn & discs.
        """
        h, w = self.height, self.width
        r_px = self._r_px
        theta = self._theta
        R = float(self.plate_radius)
        dr = r_px - R  # 0 at agar inner edge; +16 at outer lid wall

        # Select agar palette
        if mode == 1:
            agar_center = _BLUE_CH_AGAR_RGB
            agar_edge = _BLUE_CH_AGAR_EDGE_RGB
            bench_tl = np.array([46.0, 50.0, 56.0], dtype=np.float32)
            bench_br = np.array([14.0, 15.0, 18.0], dtype=np.float32)
        elif self._is_xgal:
            agar_center = _XGAL_AGAR_RGB
            agar_edge = _XGAL_AGAR_EDGE_RGB
            bench_tl = np.array([44.0, 47.0, 52.0], dtype=np.float32)
            bench_br = np.array([12.0, 13.0, 16.0], dtype=np.float32)
        else:
            agar_center = _LB_AGAR_RGB
            agar_edge = _LB_AGAR_EDGE_RGB
            bench_tl = np.array([48.0, 51.0, 55.0], dtype=np.float32)
            bench_br = np.array([13.0, 14.0, 16.0], dtype=np.float32)

        # 1. Matte dark laboratory bench / lightbox surround
        diag = np.clip(0.5 - 0.55 * (self._dx + self._dy) / float(w), 0.0, 1.0)
        bench = bench_br[None, None, :] + diag[:, :, None] * (bench_tl - bench_br)[None, None, :]
        bench += self._bench_grain[:, :, None]

        # Soft cast shadow of the Petri dish on the lower-right bench
        sh_dist = np.hypot(self._dx - 6.0, self._dy - 7.0)
        R_outer = R + 16.5
        dish_shadow = 1.0 - 0.58 * np.exp(-np.maximum(0.0, sh_dist - (R_outer - 2.0)) ** 2 / 48.0)
        dish_shadow = np.where(r_px > R_outer - 1.0, dish_shadow, 1.0)
        bench *= dish_shadow[:, :, None]

        # 2. Translucent agar interior (r <= R + 3)
        r_frac = np.clip(self._r_norm, 0.0, 1.0)
        # Smooth radial depth shading (slightly brighter warm center, cooler/darker near wall)
        edge_t = r_frac ** 2.2
        agar = (
            agar_center[None, None, :] * (1.0 - edge_t[:, :, None])
            + agar_edge[None, None, :] * edge_t[:, :, None]
        )
        # Apply subtle uneven illumination + overhead directional gradient + pour texture
        agar *= (self._illum_map * self._dir_grad)[:, :, None]
        agar += self._agar_texture[:, :, None]
        # Delicate L-spreader micro-grooves & backlit condensation micro-droplets
        agar += self._spreader_marks[:, :, None] * np.array([0.95, 0.92, 0.84], dtype=np.float32)
        agar -= self._condensation_lo[:, :, None] * np.array([0.85, 0.82, 0.74], dtype=np.float32)
        agar += self._condensation_hi[:, :, None] * np.array([1.05, 1.03, 0.96], dtype=np.float32)

        # Warm backlit translucent agar meniscus glow near the inner Petri wall (dr in [-14, +3])
        light_ang = np.arctan2(-0.56, -0.50)  # upper-left key light angle
        ang_cos = np.cos(theta - light_ang)
        ang_caustic = 0.48 + 0.34 * ang_cos + 0.24 * np.cos(2.0 * (theta - light_ang))
        ang_caustic_pos = np.clip(ang_caustic, 0.0, 1.40)
        # Soft backlit amber translucency band just inside the meniscus
        amber_halo = np.exp(-((dr + 10.5) / 8.0) ** 2) * (9.0 + 12.0 * ang_caustic_pos)
        meniscus_dark = np.exp(-((dr + 5.2) / 3.4) ** 2) * 11.5
        meniscus_glow = np.exp(-((dr + 0.3) / 2.4) ** 2) * (20.0 + 36.0 * ang_caustic_pos)
        agar += amber_halo[:, :, None] * np.array([1.12, 0.98, 0.72], dtype=np.float32)
        agar -= meniscus_dark[:, :, None]
        agar += meniscus_glow[:, :, None] * np.array([1.10, 1.02, 0.86], dtype=np.float32)

        # Optional confluent bacterial lawn (Kirby-Bauer disk diffusion)
        if self.plate_type == "lawn":
            agar = self._apply_lawn_rgb(agar, mode)

        # 3. Composite agar inside dish over dark bench
        inside_alpha = np.clip((R + 3.0 - r_px) * 0.65, 0.0, 1.0)
        img = bench * (1.0 - inside_alpha[:, :, None]) + agar * inside_alpha[:, :, None]

        # 4. Refracting translucent double-walled clear polystyrene Petri dish rim
        # Inner wall transmits warm agar glow; outer lid skirt transmits darker bench
        wall_band = np.clip((dr - 0.5) / 1.8, 0.0, 1.0) * np.clip((17.2 - dr) / 1.4, 0.0, 1.0)
        inner_wall_w = np.clip((8.5 - dr) / 6.5, 0.0, 1.0)
        # Subtle 3-point molding/stacking lugs on outer lid wall
        lug = np.exp(-((np.sin(1.5 * (theta - self._lug_phase))) ** 2) / 0.0022)
        lug_band = np.exp(-((dr - 12.0) / 2.2) ** 2) * lug

        if mode == 1:
            plastic_inner = np.array([134.0, 144.0, 138.0], dtype=np.float32)
            plastic_outer = np.array([88.0, 93.0, 94.0], dtype=np.float32)
            spec_tint = np.array([0.97, 1.01, 1.04], dtype=np.float32)
        elif self._is_xgal:
            plastic_inner = np.array([180.0, 172.0, 146.0], dtype=np.float32)
            plastic_outer = np.array([108.0, 106.0, 99.0], dtype=np.float32)
            spec_tint = np.array([1.02, 1.01, 0.97], dtype=np.float32)
        else:
            plastic_inner = np.array([196.0, 178.0, 136.0], dtype=np.float32)
            plastic_outer = np.array([116.0, 112.0, 100.0], dtype=np.float32)
            spec_tint = np.array([1.04, 1.01, 0.95], dtype=np.float32)

        plastic_col = (
            plastic_outer[None, None, :] * (1.0 - inner_wall_w[:, :, None])
            + plastic_inner[None, None, :] * inner_wall_w[:, :, None]
        ) * (0.72 + 0.34 * ang_caustic_pos[:, :, None])
        wall_alpha = wall_band * 0.62
        img = img * (1.0 - wall_alpha[:, :, None]) + plastic_col * wall_alpha[:, :, None]

        # Soft glassy optical refraction bands (asymmetric, natural clear plastic):
        # (a) Gentle refraction crease at agar-wall junction (dr ≈ 3.2)
        groove_in = np.exp(-((dr - 3.2) / 1.3) ** 2) * 0.22
        img *= (1.0 - groove_in[:, :, None])

        # (b) Inner base-dish wall glassy reflection arc (dr ≈ 5.6)
        spec_inner = np.exp(-((dr - 5.6) / 1.45) ** 2) * (18.0 + 48.0 * ang_caustic_pos)
        # (c) Air gap shadow between base wall & lid skirt (dr ≈ 8.8)
        groove_mid = np.exp(-((dr - 8.8) / 1.35) ** 2) * 0.28
        img *= (1.0 - groove_mid[:, :, None])

        # (d) Outer lid inner-wall reflection (dr ≈ 11.8)
        ang_lid = np.clip(0.32 + 0.42 * np.cos(theta - light_ang) + 0.32 * np.cos(2.0 * (theta - light_ang)), 0.0, 1.3)
        spec_mid = np.exp(-((dr - 11.8) / 1.4) ** 2) * (14.0 + 42.0 * ang_lid)
        # (e) Soft dark bevel just inside outer lip (dr ≈ 14.0)
        groove_out = np.exp(-((dr - 14.0) / 1.0) ** 2) * 0.20
        img *= (1.0 - groove_out[:, :, None])

        # (f) Crisp outer lid lip highlight (dr ≈ 15.8) — bright on light-facing & caustic arcs
        ang_outer = np.clip(0.28 + 0.50 * np.cos(theta - light_ang) + 0.32 * np.cos(2.0 * (theta - light_ang)), 0.0, 1.4)
        spec_outer = np.exp(-((dr - 15.8) / 1.1) ** 2) * (26.0 + 78.0 * ang_outer)

        # (g) Subtle specular catch on the 3 tiny stacking lugs
        spec_lug = lug_band * (18.0 + 22.0 * ang_caustic_pos)

        total_rim_spec = spec_inner + spec_mid + spec_outer + spec_lug
        img += total_rim_spec[:, :, None] * spec_tint[None, None, :]

        # 5. Antibiotic paper discs (if any)
        for disc in self.zone_discs:
            self._draw_disc_rgb(img, disc)

        return np.clip(img, 0.0, 255.0).astype(np.float32)

    def _build_static_gfp_bg(self) -> np.ndarray:
        """Render dark GelDoc fluorescence transilluminator cabinet, faintly
        autofluorescent dark olive agar, and subtle scattered-light Petri rim.
        """
        r_px = self._r_px
        theta = self._theta
        R = float(self.plate_radius)
        dr = r_px - R

        # Very dark GelDoc cabinet interior
        img = np.broadcast_to(_GFP_BENCH_RGB, (self.height, self.width, 3)).copy()

        # Subtle olive-green agar autofluorescence inside dish
        r_frac = np.clip(self._r_norm, 0.0, 1.0)
        edge_t = r_frac ** 1.8
        agar = (
            _GFP_AGAR_RGB[None, None, :] * (1.0 - edge_t[:, :, None])
            + _GFP_AGAR_EDGE_RGB[None, None, :] * edge_t[:, :, None]
        )
        agar *= self._illum_map[:, :, None]
        agar += self._agar_texture[:, :, None] * np.array([0.18, 0.35, 0.18], dtype=np.float32)

        # Very faint dark meniscus scatter
        meniscus = np.exp(-((dr + 1.0) / 2.5) ** 2) * 8.0
        agar += meniscus[:, :, None] * np.array([0.65, 1.0, 0.60], dtype=np.float32)

        inside_alpha = np.clip((R + 1.5 - r_px) * 0.8, 0.0, 1.0)
        img = img * (1.0 - inside_alpha[:, :, None]) + agar * inside_alpha[:, :, None]

        # Faint circular polystyrene rim catching green scattered excitation/emission
        ang_var = 0.68 + 0.32 * np.cos(2.0 * (theta + 0.65))
        rim_r1 = np.exp(-((dr - 4.5) / 1.35) ** 2) * 26.0
        rim_r2 = np.exp(-((dr - 9.8) / 1.55) ** 2) * 20.0
        rim_r3 = np.exp(-((dr - 15.4) / 1.15) ** 2) * 32.0
        rim_glow = (rim_r1 + rim_r2 + rim_r3) * ang_var
        img += rim_glow[:, :, None] * np.array([0.62, 0.94, 0.60], dtype=np.float32)

        # Antibiotic paper discs slightly autofluoresce dimly under blue/UV light
        for disc in self.zone_discs:
            dx, dy = int(disc["x"]), int(disc["y"])
            dr_disc = int(disc.get("disc_radius", 6))
            cv2.circle(img, (dx, dy), dr_disc, (28.0, 48.0, 30.0), -1, lineType=cv2.LINE_AA)

        return np.clip(img, 0.0, 255.0).astype(np.float32)

    def _apply_lawn_rgb(self, agar: np.ndarray, mode: int) -> np.ndarray:
        """Render a realistic turbid off-white bacterial lawn with Kirby-Bauer
        zones of inhibition over the agar base.
        """
        rng_lawn = np.random.RandomState(self.seed + 9500)
        h, w = self.height, self.width

        # Turbid creamy-buff lawn with sub-mm stipple and cotton-swab streaks
        lawn_base = _LB_LAWN_RGB.copy()
        if self._is_xgal or mode == 1:
            lawn_base = np.array([206.0, 208.0, 198.0], dtype=np.float32)

        lawn = np.broadcast_to(lawn_base, (h, w, 3)).copy()
        stipple = rng_lawn.normal(0.0, 3.8, (h, w)).astype(np.float32)
        mid = rng_lawn.normal(0.0, 1.0, (32, 32)).astype(np.float32)
        mid = cv2.resize(mid, (w, h), interpolation=cv2.INTER_CUBIC) * 5.0
        tex = stipple + mid

        # Subtle swab streaks
        for _ in range(rng_lawn.randint(4, 8)):
            angle = rng_lawn.uniform(0.0, 2.0 * np.pi)
            offset = rng_lawn.uniform(-self.plate_radius * 0.6, self.plate_radius * 0.6)
            d = self._dx * np.cos(angle) + self._dy * np.sin(angle) - offset
            tex += np.exp(-(d / 4.5) ** 2) * float(rng_lawn.uniform(3.5, 7.5))

        lawn += tex[:, :, None]
        lawn *= (self._illum_map * self._dir_grad)[:, :, None]

        # Inhibition zone mask: 0 = clear agar inside zone, 1 = confluent lawn
        zone_mask = np.ones((h, w), dtype=np.float32)
        for disc in self.zone_discs:
            dx = float(disc["x"]) - float(self.cx)
            dy = float(disc["y"]) - float(self.cy)
            zone_r = float(disc["radius"])
            tw = max(8.0, zone_r * 0.28)
            dist = np.hypot(self._dx - dx, self._dy - dy)
            t = np.clip((dist - (zone_r - tw * 0.5)) / tw, 0.0, 1.0)
            # Smooth Hermite S-curve for realistic antibiotic diffusion gradient
            t = t * t * (3.0 - 2.0 * t)
            zone_mask = np.minimum(zone_mask, t)

        clear_agar = agar * 0.84
        blended = clear_agar * (1.0 - zone_mask[:, :, None]) + lawn * zone_mask[:, :, None]
        return blended

    def _draw_disc_rgb(self, img: np.ndarray, disc: dict) -> None:
        """Draw a realistic matte filter-paper antibiotic disc with cast shadow."""
        cx_d = float(disc["x"])
        cy_d = float(disc["y"])
        dr = float(disc.get("disc_radius", 6))
        pad = int(dr) + 6
        x0, x1 = max(0, int(cx_d) - pad), min(self.width, int(cx_d) + pad + 1)
        y0, y1 = max(0, int(cy_d) - pad), min(self.height, int(cy_d) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ux = xx - cx_d
        uy = yy - cy_d
        dist = np.hypot(ux, uy)

        # Soft cast shadow shifted lower-right
        sdist = np.hypot(ux - 1.6, uy - 1.8)
        sh = 1.0 - 0.30 * np.exp(-np.maximum(0.0, sdist - (dr - 0.5)) ** 2 / 4.5)
        roi = img[y0:y1, x0:x1]
        roi *= sh[:, :, None]

        # Anti-aliased paper disc body
        alpha = np.clip(dr + 0.5 - dist, 0.0, 1.0)
        if not np.any(alpha > 0.0):
            return
        rng_d = np.random.default_rng(int(cx_d * 131 + cy_d * 17))
        paper_tex = rng_d.normal(0.0, 2.5, dist.shape).astype(np.float32)
        # Subtle bevel shading
        bevel = 1.0 - 0.06 * np.clip(dist / max(1.0, dr), 0.0, 1.0) ** 3
        paper = (
            np.array([242.0, 240.0, 232.0], dtype=np.float32)[None, None, :] * bevel[:, :, None]
            + paper_tex[:, :, None]
        )
        # Subtle beveled edge ring
        edge = np.exp(-((dist - (dr - 0.6)) / 0.7) ** 2)
        paper -= edge[:, :, None] * 14.0

        roi[:] = roi * (1.0 - alpha[:, :, None]) + paper * alpha[:, :, None]

    # ── Streak Path Rendering ───────────────────────────────────────────

    def _draw_streak_paths_rgb(self, img: np.ndarray, mode: int) -> None:
        """Render inoculation-loop bacterial mats as smooth translucent creamy
        (or X-gal / GFP tinted) biofilms along curved streak arcs.
        """
        if not self._streak_paths:
            return

        density = np.zeros((self.height, self.width), dtype=np.float32)
        rng_st = np.random.RandomState(self.seed + 77100)

        for path in self._streak_paths:
            pts = path["pts"]
            intensity = path["intensity"]
            width = path["width"]
            if intensity <= 0 or len(pts) < 2:
                continue
            # Relative opacity by quadrant: Q1 heavy mat, Q2 moderate, Q3 light wisp
            strength = np.clip((intensity - 202.0) / 24.0, 0.18, 0.88)
            strength *= float(rng_st.uniform(0.85, 1.12))

            stroke = np.zeros((self.height, self.width), dtype=np.float32)
            for i in range(len(pts) - 1):
                # Taper density slightly along each sweep
                t = 1.0 - 0.35 * (i / max(1, len(pts) - 1))
                cv2.line(
                    stroke, tuple(pts[i]), tuple(pts[i + 1]),
                    float(strength * t), max(1, int(width)), lineType=cv2.LINE_AA
                )
                if width >= 5:
                    cv2.line(
                        stroke, tuple(pts[i]), tuple(pts[i + 1]),
                        float(min(1.0, strength * t * 1.25)),
                        max(1, int(width // 2)), lineType=cv2.LINE_AA
                    )
            density = np.maximum(density, stroke)

        # Soften edges & add organic biofilm stipple
        density = cv2.GaussianBlur(density, (0, 0), 1.6)
        bio_noise = rng_st.normal(1.0, 0.14, (self.height, self.width)).astype(np.float32)
        bio_noise = cv2.GaussianBlur(bio_noise, (0, 0), 1.0)
        density = np.clip(density * bio_noise, 0.0, 0.82)
        # Keep inside dish
        density *= np.clip((self.plate_radius - 3.0 - self._r_px) * 0.5, 0.0, 1.0)

        if mode == 2:
            if self.staining == "gfp":
                mat_col = _GFP_POS_RIM_RGB * 0.72
            else:
                mat_col = _GFP_DIM_COLONY_RGB
            img[:] = np.clip(img + density[:, :, None] * mat_col[None, None, :], 0.0, 255.0)
        else:
            if mode == 1:
                mat_col = _BLUE_CH_WHITE_RIM_RGB
            elif self._is_xgal:
                mat_col = _XGAL_WHITE_RIM_RGB
            else:
                mat_col = _LB_COLONY_RIM_RGB
            mat_col = mat_col * 1.03
            a = (density * 0.72)[:, :, None]
            img[:] = img * (1.0 - a) + mat_col[None, None, :] * a

    # ── Photorealistic 3D Colony Rendering ──────────────────────────────

    def _colony_shape_params(self, colony: dict):
        """Deterministic smooth low-frequency harmonic outline parameters (cached).

        Produces subtle authentic biological irregularity (slightly wavy non-circular
        margins) on every colony without scalloped or gear-tooth artifacts.
        """
        idx = int(colony["idx"])
        cached = self._shape_param_cache.get(idx)
        if cached is not None:
            return cached

        morph = colony["morphology"]
        rng_c = np.random.default_rng(self.seed * 100003 + idx * 7919 + 13)
        p2 = float(rng_c.uniform(0.0, 2.0 * np.pi))
        p3 = float(rng_c.uniform(0.0, 2.0 * np.pi))
        p4 = float(rng_c.uniform(0.0, 2.0 * np.pi))
        p5 = float(rng_c.uniform(0.0, 2.0 * np.pi))
        # Natural biological tint variation along cream/warmth & luminance axes (never pink/magenta)
        lum_shift = float(rng_c.normal(0.0, 4.0))
        warm_shift = float(rng_c.normal(0.0, 2.8))
        tint = np.array(
            [lum_shift + warm_shift, lum_shift + 0.45 * warm_shift, lum_shift - 1.1 * warm_shift],
            dtype=np.float32,
        )

        if morph == "punctiform":
            a2 = float(rng_c.uniform(0.015, 0.045))
            a3 = float(rng_c.uniform(0.008, 0.028))
            a4 = 0.0
            a5 = 0.0
        elif morph == "circular":
            a2 = float(rng_c.uniform(0.022, 0.058))
            a3 = float(rng_c.uniform(0.012, 0.036))
            a4 = float(rng_c.uniform(0.005, 0.018))
            a5 = float(rng_c.uniform(0.0, 0.010))
        elif morph == "irregular":
            a2 = float(rng_c.uniform(0.042, 0.088))
            a3 = float(rng_c.uniform(0.028, 0.064))
            a4 = float(rng_c.uniform(0.012, 0.036))
            a5 = float(rng_c.uniform(0.006, 0.022))
        else:  # "spreading"
            a2 = float(rng_c.uniform(0.052, 0.105))
            a3 = float(rng_c.uniform(0.035, 0.075))
            a4 = float(rng_c.uniform(0.016, 0.042))
            a5 = float(rng_c.uniform(0.008, 0.026))

        res = (a2, a3, a4, a5, p2, p3, p4, p5, tint)
        self._shape_param_cache[idx] = res
        return res

    @staticmethod
    def _smooth_max(a: np.ndarray, b: np.ndarray, k: float = 0.24) -> np.ndarray:
        """Polynomial smooth-maximum creating realistic liquid-wet meniscus bridges."""
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
        return a * (1.0 - h) + b * h + k * h * (1.0 - h)

    def _render_colonies_bf(self, img: np.ndarray, mode: int) -> None:
        """Render all colonies in brightfield (mode 0) or blue-channel (mode 1)
        using a unified smooth-meniscus heightfield for photographic realism:
          Pass 1: Subtle soft directional cast shadows onto translucent agar.
          Pass 2: Accumulate smooth-max 3D dome heightfield (forming natural
                  merging menisci where adjacent colonies touch), translucent
                  thin spreading outer halo rims, and weighted biofilm albedo.
          Pass 3: Compute continuous unified surface normals from the heightfield
                  for glossy wet-dome specular highlights and subsurface shading.
        """
        if not self._colonies:
            return

        h, w = self.height, self.width

        if mode == 1:
            w_core = _BLUE_CH_WHITE_CORE_RGB
            w_rim = _BLUE_CH_WHITE_RIM_RGB
            b_core = _BLUE_CH_BLUE_CORE_RGB
            b_mid = _BLUE_CH_BLUE_MID_RGB
            b_rim = _BLUE_CH_BLUE_RIM_RGB
        elif self._is_xgal:
            w_core = _XGAL_WHITE_CORE_RGB
            w_rim = _XGAL_WHITE_RIM_RGB
            b_core = _XGAL_BLUE_CORE_RGB
            b_mid = _XGAL_BLUE_MID_RGB
            b_rim = _XGAL_BLUE_RIM_RGB
        else:
            w_core = _LB_COLONY_CORE_RGB
            w_rim = _LB_COLONY_RIM_RGB
            b_core = _XGAL_BLUE_CORE_RGB
            b_mid = _XGAL_BLUE_MID_RGB
            b_rim = _XGAL_BLUE_RIM_RGB

        lx, ly, lz = float(_LIGHT_DIR[0]), float(_LIGHT_DIR[1]), float(_LIGHT_DIR[2])
        hx, hy, hz = float(_HALF_DIR[0]), float(_HALF_DIR[1]), float(_HALF_DIR[2])

        # Pass 1: Subtle soft directional cast shadows (low convex wet domes)
        shadow_map = np.ones((h, w), dtype=np.float32)
        for c in self._colonies:
            cx_c = float(c["x"])
            cy_c = float(c["y"])
            r = max(1.0, float(c["radius"]))
            sh_ox = 0.14 * r + 0.45
            sh_oy = 0.17 * r + 0.50
            sh_r = r * 1.06
            pad = int(np.ceil(sh_r + 3.5))
            sx_i, sy_i = int(round(cx_c + sh_ox)), int(round(cy_c + sh_oy))
            x0, x1 = max(0, sx_i - pad), min(w, sx_i + pad + 1)
            y0, y1 = max(0, sy_i - pad), min(h, sy_i + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.ogrid[y0:y1, x0:x1]
            ux = (xx - (cx_c + sh_ox)).astype(np.float32)
            uy = (yy - (cy_c + sh_oy)).astype(np.float32)
            sdist = np.sqrt(ux * ux + uy * uy)
            sigma = max(1.35, 0.32 * r)
            depth = 0.075 + 0.095 * np.clip((r - 1.5) / 9.0, 0.0, 1.0)
            falloff = np.exp(-np.maximum(0.0, sdist - sh_r * 0.72) ** 2 / (2.0 * sigma * sigma))
            shadow_map[y0:y1, x0:x1] *= (1.0 - depth * falloff)

        img *= np.clip(shadow_map, 0.76, 1.0)[:, :, None]

        # Pass 2: Unified smooth-meniscus heightfield + translucent outer halo + weighted albedo
        height_map = np.zeros((h, w), dtype=np.float32)
        alpha_map = np.zeros((h, w), dtype=np.float32)
        spec_mask = np.zeros((h, w), dtype=np.float32)
        blue_mask = np.zeros((h, w), dtype=np.float32)
        col_num = np.zeros((h, w, 3), dtype=np.float32)
        col_den = np.zeros((h, w), dtype=np.float32)

        for c in self._colonies:
            cx_c = float(c["x"])
            cy_c = float(c["y"])
            r = max(1.0, float(c["radius"]))
            brightness = float(c["brightness"])
            morph = c["morphology"]
            is_blue = bool(c["is_blue"])
            has_gfp = bool(c["has_gfp"])

            a2, a3, a4, a5, p2, p3, p4, p5, tint = self._colony_shape_params(c)
            is_spread = (morph == "spreading")
            # Extend bounding box to include delicate translucent spreading outer halo rim
            halo_mult = 1.36 if is_spread else 1.20
            reach = r * (halo_mult + 0.14) + 3.0
            pad = int(np.ceil(reach))
            x0, x1 = max(0, int(cx_c) - pad), min(w, int(cx_c) + pad + 1)
            y0, y1 = max(0, int(cy_c) - pad), min(h, int(cy_c) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.ogrid[y0:y1, x0:x1]
            ux = (xx - cx_c).astype(np.float32)
            uy = (yy - cy_c).astype(np.float32)
            dist = np.sqrt(ux * ux + uy * uy)

            ang = np.arctan2(uy, ux)
            wobble = (
                a2 * np.cos(2.0 * ang + p2)
                + a3 * np.cos(3.0 * ang + p3)
                + a4 * np.cos(4.0 * ang + p4)
                + a5 * np.cos(5.0 * ang + p5)
            )
            r_eff = np.maximum(0.8, r * (1.0 + wobble))
            r_halo = r_eff * halo_mult
            d_norm = dist / r_eff
            d_halo = dist / r_halo

            # Crisp wet outer coverage including translucent thin growing outer rim halo
            edge_soft = max(0.88, 0.13 * r) if is_spread else max(0.72, 0.095 * r)
            cov_halo = np.clip((r_halo + 0.5 * edge_soft - dist) / edge_soft, 0.0, 1.0)
            cov_halo = cov_halo * cov_halo * (3.0 - 2.0 * cov_halo)
            if not np.any(cov_halo > 0.004):
                continue

            dome_soft = max(0.68, 0.085 * r)
            cov_dome = np.clip((r_eff + 0.5 * dome_soft - dist) / dome_soft, 0.0, 1.0)
            cov_dome = cov_dome * cov_dome * (3.0 - 2.0 * cov_dome)

            d_clamped = np.clip(d_norm, 0.0, 1.0)
            # Authentic umbonate wet dome profile (slightly fuller raised center button + smooth apron)
            dome_h = np.power(np.maximum(0.0, 1.0 - d_clamped * d_clamped), 0.52)
            umbo_bump = 0.20 * np.exp(-(d_clamped / 0.44) ** 2) * np.clip((r - 3.5) / 6.0, 0.0, 1.0)
            dome_h = np.clip(dome_h + umbo_bump, 0.0, 1.15)

            # Physical dome height in pixels (for continuous unified normal & merging meniscus!)
            peak_h = (0.52 + 0.26 * np.clip((r - 2.0) / 8.0, 0.0, 1.0)) * r
            # Gentle skirt tail so adjacent touching colonies form a realistic liquid meniscus bridge
            meniscus_skirt = np.exp(-np.maximum(0.0, d_norm - 0.85) ** 2 / 0.10) * (0.16 * peak_h)
            h_local = np.maximum(dome_h * peak_h, meniscus_skirt) * cov_halo

            # Size-dependent opacity: semi-translucent backlit thinning outer apron + denser umbonate core
            size_op = 0.50 + 0.44 * np.clip((r - 1.2) / 5.5, 0.0, 1.0)
            halo_apron = np.clip(1.0 - d_halo, 0.0, 1.0) ** 0.78 * (0.36 if is_spread else 0.26)
            # Translucent taper near rim (d_norm 0.68..1.0) letting warm honey agar show through
            dome_op = size_op * (0.28 + 0.72 * np.clip((1.0 - d_clamped) / 0.42, 0.0, 1.0) ** 0.62)
            alpha_local = np.clip(np.maximum(cov_dome * dome_op, cov_halo * halo_apron), 0.0, 0.94)

            # Subtle internal organic biofilm texture + gentle concentric umbonate ring on larger colonies
            mtex = self._colony_microtex[y0:y1, x0:x1]
            umbonate = (
                np.exp(-((d_clamped - 0.52) / 0.16) ** 2) * np.clip((r - 5.5) / 8.0, 0.0, 1.0)
            )

            if is_blue:
                # Authentic X-gal LacZ+ colony:
                # Deep intense Prussian-indigo-teal precipitate concentrated in the central ~52%
                # core with crisp translucent pale cyan-white outer growing margin!
                d_mod = np.clip(d_clamped + 0.032 * mtex, 0.0, 1.0)
                core_w = np.clip((0.54 - d_mod) / 0.34, 0.0, 1.0) ** 1.25
                mid_w = np.clip((0.80 - d_mod) / 0.30, 0.0, 1.0) ** 0.90
                col_rgb = (
                    b_rim[None, None, :] * (1.0 - mid_w[:, :, None])
                    + b_mid[None, None, :] * mid_w[:, :, None]
                )
                col_rgb = (
                    col_rgb * (1.0 - core_w[:, :, None])
                    + b_core[None, None, :] * core_w[:, :, None]
                )
                b_scale = 0.86 + 0.18 * np.clip(brightness, 0.65, 1.1)
                col_rgb = col_rgb * b_scale + tint[None, None, :] * 0.40 + mtex[:, :, None] * 2.8
                blue_local = cov_dome * (0.35 + 0.65 * mid_w)
            else:
                # Creamy translucent honey-ivory umbonate E. coli dome:
                # Denser warm-cream raised central umbo fading to a glossy translucent outer rim
                core_w = np.clip(dome_h + 0.12 * umbonate, 0.0, 1.0) ** 0.78
                col_rgb = (
                    w_rim[None, None, :] * (1.0 - core_w[:, :, None])
                    + w_core[None, None, :] * core_w[:, :, None]
                )
                # Subtle warm central umbo density (slightly richer honey-cream center like real LB colonies)
                umbo_tint = np.exp(-(d_clamped / 0.38) ** 2) * cov_dome * 0.14
                col_rgb *= (1.0 - umbo_tint[:, :, None] * np.array([0.04, 0.11, 0.24], dtype=np.float32)[None, None, :])
                # Subtle warm backlit rim transmission near perimeter
                rim_glow = np.exp(-((d_clamped - 0.86) / 0.12) ** 2) * cov_dome * 0.20
                col_rgb = col_rgb * (1.0 - rim_glow[:, :, None]) + (w_rim * np.array([1.05, 0.98, 0.85], dtype=np.float32))[None, None, :] * rim_glow[:, :, None]
                if has_gfp and mode == 0:
                    col_rgb = col_rgb * np.array([0.97, 1.02, 0.90], dtype=np.float32)
                b_scale = 0.89 + 0.15 * np.clip(brightness, 0.65, 1.1)
                col_rgb = col_rgb * b_scale + tint[None, None, :] + mtex[:, :, None] * 2.5 - umbonate[:, :, None] * 4.0
                blue_local = np.zeros_like(cov_dome)

            # Smooth-max union into unified heightfield (creates continuous merging menisci!)
            h_roi = height_map[y0:y1, x0:x1]
            k_merge = max(0.32, 0.14 * peak_h)
            height_map[y0:y1, x0:x1] = self._smooth_max(h_roi, h_local, k=k_merge)

            # Smooth alpha union (overlapping translucent halos brighten/coalesce gently)
            a_roi = alpha_map[y0:y1, x0:x1]
            alpha_map[y0:y1, x0:x1] = np.clip(a_roi + alpha_local * (1.0 - a_roi * 0.85), 0.0, 0.96)

            # Weighted biofilm color accumulation (smooth blending across touching meniscus!)
            w_col = (alpha_local * (0.20 + dome_h * 1.4)) ** 2 + 1e-6 * cov_halo
            col_num[y0:y1, x0:x1] += col_rgb * w_col[:, :, None]
            col_den[y0:y1, x0:x1] += w_col

            s_loc = cov_dome * np.clip((r - 1.8) / 4.8, 0.0, 1.0) * (0.68 if is_spread else 1.0)
            spec_mask[y0:y1, x0:x1] = np.maximum(spec_mask[y0:y1, x0:x1], s_loc)
            blue_mask[y0:y1, x0:x1] = np.maximum(blue_mask[y0:y1, x0:x1], blue_local)

        # Pass 3: Continuous unified 3D wet-dome lighting & specular from smooth heightfield
        active = alpha_map > 0.004
        if not np.any(active):
            return

        # Mild smoothing on height_map yields silky wet-glossy biofilm normals across menisci
        h_smooth = cv2.GaussianBlur(height_map, (0, 0), 0.42)
        gx = cv2.Sobel(h_smooth, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(h_smooth, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        # Surface normal n = normalize(-gx, -gy, 1) with physically-calibrated dome slope
        slope_gain = 1.32
        nx = -gx * slope_gain
        ny = -gy * slope_gain
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        nx *= inv_len
        ny *= inv_len
        nz = inv_len

        ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        # Soft subsurface-scattered creamy dome illumination + subtle lower-right contact shadow rim
        grad_mag = np.sqrt(gx * gx + gy * gy)
        # Delicate refractive contact rim darkening along steep outer colony base (strongest away from light)
        rim_ao = np.clip(grad_mag * 0.58, 0.0, 0.26) * (0.42 + 0.58 * np.clip(-ndotl + 0.65, 0.0, 1.0))
        shade = (0.78 + 0.26 * ndotl) * (1.0 - rim_ao)

        # Razor-crisp wet-glossy mucoid pinpoint specular glint + subtle secondary sheen
        ndoth = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
        spec_pin = (ndoth ** 110.0) * (0.94 * spec_mask)
        spec_tight = (ndoth ** 36.0) * (0.26 * spec_mask)
        spec_broad = (ndoth ** 9.0) * (0.08 * spec_mask)

        albedo = col_num / np.maximum(col_den[:, :, None], 1e-5)
        shaded = albedo * shade[:, :, None]

        spec_white = np.array([255.0, 254.0, 249.0], dtype=np.float32)[None, None, :]
        spec_blue = np.array([236.0, 250.0, 255.0], dtype=np.float32)[None, None, :]
        spec_rgb = spec_white * (1.0 - blue_mask[:, :, None]) + spec_blue * blue_mask[:, :, None]

        spec_blend = np.clip(spec_pin + spec_tight, 0.0, 0.88)
        shaded = shaded * (1.0 - spec_blend[:, :, None]) + spec_rgb * spec_blend[:, :, None]
        shaded += spec_broad[:, :, None] * 24.0

        a3d = alpha_map[:, :, None]
        img[:] = np.clip(img * (1.0 - a3d) + shaded * a3d, 0.0, 255.0)

    def _render_colonies_gfp(self, img: np.ndarray) -> None:
        """Render GFP fluorescence colonies + dim autofluorescent non-GFP colonies
        with organic margins, soft merging menisci, and multi-scale optical bloom.
        """
        if not self._colonies:
            return

        h, w = self.height, self.width
        emit_layer = np.zeros((h, w, 3), dtype=np.float32)

        for c in self._colonies:
            cx_c = float(c["x"])
            cy_c = float(c["y"])
            r = max(1.0, float(c["radius"]))
            brightness = float(c["brightness"])
            has_gfp = bool(c["has_gfp"])

            a2, a3, a4, a5, p2, p3, p4, p5, _ = self._colony_shape_params(c)
            pad = int(np.ceil(r * 1.32 + 2.5))
            x0, x1 = max(0, int(cx_c) - pad), min(w, int(cx_c) + pad + 1)
            y0, y1 = max(0, int(cy_c) - pad), min(h, int(cy_c) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.ogrid[y0:y1, x0:x1]
            ux = (xx - cx_c).astype(np.float32)
            uy = (yy - cy_c).astype(np.float32)
            dist = np.sqrt(ux * ux + uy * uy)

            ang = np.arctan2(uy, ux)
            r_eff = np.maximum(
                0.8,
                r * (
                    1.0
                    + a2 * np.cos(2.0 * ang + p2)
                    + a3 * np.cos(3.0 * ang + p3)
                    + a4 * np.cos(4.0 * ang + p4)
                    + a5 * np.cos(5.0 * ang + p5)
                ),
            )

            d_norm = dist / r_eff
            edge_soft = max(0.95, 0.16 * r)
            cov = np.clip((r_eff + 0.5 * edge_soft - dist) / edge_soft, 0.0, 1.0)
            cov = cov * cov * (3.0 - 2.0 * cov)
            if not np.any(cov > 0.005):
                continue

            d_clamped = np.clip(d_norm, 0.0, 1.0)
            dome_h = np.power(np.maximum(0.0, 1.0 - d_clamped * d_clamped), 0.55)
            mtex = self._colony_microtex[y0:y1, x0:x1]

            if has_gfp:
                # Glowing 3D emerald/lime-green GFP colony: bright dome core + warm yellow-green hot apex
                core_w = dome_h ** 0.72
                apex_w = np.clip((dome_h - 0.62) / 0.38, 0.0, 1.0) ** 1.6 * np.clip((r - 3.5) / 6.0, 0.0, 1.0)
                col_rgb = (
                    _GFP_POS_RIM_RGB[None, None, :] * (1.0 - core_w[:, :, None])
                    + _GFP_POS_CORE_RGB[None, None, :] * core_w[:, :, None]
                )
                col_rgb = col_rgb * (1.0 - apex_w[:, :, None] * 0.65) + _GFP_POS_APEX_RGB[None, None, :] * (apex_w[:, :, None] * 0.65)
                size_gain = 0.62 + 0.44 * np.clip((r - 1.5) / 7.0, 0.0, 1.0)
                amp = np.clip(brightness * size_gain, 0.45, 1.18) * (1.0 + 0.05 * mtex)
                sig = col_rgb * (amp * cov * (0.34 + 0.66 * dome_h))[:, :, None]
                emit_layer[y0:y1, x0:x1] = np.maximum(emit_layer[y0:y1, x0:x1], sig)
            else:
                # Faint dim endogenous flavin autofluorescence (realistic dark ghost colonies)
                dim_alpha = cov * (0.28 + 0.45 * dome_h) * np.clip(brightness, 0.7, 1.0)
                roi = img[y0:y1, x0:x1]
                a3d = dim_alpha[:, :, None]
                roi[:] = roi * (1.0 - a3d * 0.45) + _GFP_DIM_COLONY_RGB[None, None, :] * a3d * 0.55

        # Multi-scale optical bloom from bright GFP colonies (fast pyramid blur)
        bloom_tight = fast_blur(emit_layer, 4.2) * 0.34
        bloom_wide = fast_blur(emit_layer, 12.5) * 0.16
        # Slightly tint wide scatter halo emerald-green
        bloom_wide *= np.array([0.68, 1.06, 0.70], dtype=np.float32)

        # Keep bloom mostly inside dish with faint rim spill
        dish_spill = np.clip((self.plate_radius + 14.0 - self._r_px) / 14.0, 0.0, 1.0)
        total_gfp = emit_layer + (bloom_tight + bloom_wide) * dish_spill[:, :, None]

        # Subtle soft optical PSF on emission layer so colony boundaries look photographic
        img[:] = np.clip(img + total_gfp, 0.0, 255.0)

    # ── Clean Scene Rendering & Cache Management ────────────────────────

    def _render_mode_clean(self, mode: int) -> np.ndarray:
        """Render clean nominal (exposure=50, intensity=1) float32 RGB scene."""
        img = self._get_static_bg(mode).copy()

        # Streak loop mats under isolated colonies
        if self._streak_paths:
            self._draw_streak_paths_rgb(img, mode)

        # Colonies
        if mode == 2:
            self._render_colonies_gfp(img)
        else:
            self._render_colonies_bf(img, mode)

        # Subtle camera lens PSF (0.30 px) preserves crisp wet specular pinpoints even at 2x zoom
        img = cv2.GaussianBlur(img, (0, 0), 0.30)
        return np.clip(img, 0.0, 255.0).astype(np.float32)

    def _get_clean_frame(self, mode: int) -> np.ndarray:
        """Return cached clean float32 RGB scene for `mode`, rebuilding if dirty."""
        if self._dirty:
            self._clean_frame_cache.clear()
            self._dirty = False

        if mode not in self._clean_frame_cache:
            clean = self._render_mode_clean(mode)
            self._clean_frame_cache[mode] = clean
            # Keep legacy attributes up-to-date
            u8 = np.clip(clean, 0, 255).astype(np.uint8)
            if mode == 0:
                self._bf_image = u8
            elif mode == 1:
                self._blue_image = u8
            elif mode == 2:
                self._gfp_image = u8
        return self._clean_frame_cache[mode]

    def _render_all(self):
        """Pre-render active channels (backwards-compatible helper)."""
        self._clean_frame_cache.clear()
        self._dirty = False
        self._get_clean_frame(0)
        if self._is_xgal:
            self._get_clean_frame(1)
        if self.staining == "gfp":
            self._get_clean_frame(2)

    # ── Growth Dynamics ─────────────────────────────────────────────────

    def step(self, dt: float = 1.0):
        """Advance colony growth by one time step (logistic growth)."""
        if not self.dynamic:
            return

        self._time_step += 1
        for c in self._colonies:
            r = c["radius"]
            r_max = self.max_colony_radius
            rate = c.get("growth_rate", self.growth_rate)

            if r < r_max * 0.995:
                dr = rate * r * max(0.0, 1.0 - r / r_max) * dt
                dr += self.rng.normal(0, abs(dr) * 0.025)
                c["radius"] = max(c.get("initial_radius", 1.0),
                                  min(r_max, r + max(0.0, dr)))
            else:
                # Smooth asymptotic carrying-capacity plateau (zero jitter in videos)
                c["radius"] = float(min(r_max, r + 0.002 * (r_max - r) * dt))

            if "_base_brightness" not in c:
                c["_base_brightness"] = c["brightness"]
            mature_frac = float(np.clip(c["radius"] / r_max, 0.0, 1.0))
            c["brightness"] = c["_base_brightness"] * (0.60 + 0.40 * mature_frac)

        self._dirty = True

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step."""
        self.step(dt)

    def get_growth_data(self):
        """Return colony size data for growth tracking."""
        return {
            "time_step": self._time_step,
            "radii": [round(c["radius"], 2) for c in self._colonies],
            "initial_radii": [round(c.get("initial_radius", c["radius"]), 2)
                              for c in self._colonies],
            "growth_rates": [round(c.get("growth_rate", self.growth_rate), 4)
                             for c in self._colonies],
        }

    # ── Focus, Channel & Camera Readout ─────────────────────────────────

    def set_focal_plane(self, z: float):
        """Set lens focus offset (0.0 = sharp focus; nonzero adds Z defocus)."""
        self.focal_plane = float(z)

    def _update_mode(self):
        """Update rendering mode from device state (Channel device)."""
        if "Channel" not in self.state_devices:
            return
        channel = self.state_devices["Channel"]
        label = channel.get("label", channel.get("Label", "transmitted"))
        if "transmitted" in label:
            self.mode = 0
        elif "blue" in label:
            self.mode = 1
        elif "GFP" in label:
            self.mode = 2

    def snap_frame(
        self,
        mask=None,
        exposure: float = 50.0,
        intensity: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Capture a 512×512×3 uint8 RGB camera frame with realistic exposure,
        illumination scaling, Z-focus defocus, and sensor shot+read noise.
        """
        self._update_mode()
        mode = self.mode if self.mode in (0, 1, 2) else 0
        clean = self._get_clean_frame(mode)

        # Optional Z-focus defocus blur
        defocus_sigma = abs(float(self.focal_plane)) * 0.45
        if defocus_sigma > 0.08:
            f = fast_blur(clean, defocus_sigma)
        else:
            f = clean.copy()

        # Linear exposure & illumination scaling: (exposure / 50.0) * intensity
        scale = max(0.0, float(exposure) / 50.0) * max(0.0, float(intensity))
        f *= scale

        # Camera baseline offset + realistic sensor read + photon shot noise
        if mode == 2:
            # Low-light GelDoc fluorescence sensor: slightly more read & shot grain
            offset = 1.2 if scale > 0.0 else 0.5
            read_std = 1.6 if scale > 0.0 else 0.7
            photon_k = 0.24
        else:
            # Macro lightbox CMOS sensor
            offset = 0.8 if scale > 0.0 else 0.4
            read_std = 0.9 if scale > 0.0 else 0.5
            photon_k = 0.14

        f += offset
        noise = self._sensor_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))

        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    # ── Ground Truth ────────────────────────────────────────────────────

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
