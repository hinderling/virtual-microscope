"""
VolvoxSim — 3D colonial green alga (Volvox carteri) simulation.

A Volvox carteri spheroid consists of ~200-500 biflagellate somatic cells
embedded around the periphery of a translucent hollow gelatinous extracellular
matrix (ECM) sphere, plus 4-8 large reproductive gonidia / daughter colonies
suspended inside the hollow interior at distinct 3D Z depths.

The colony rolls continuously in 3D around its swimming axis as it swims
through the aqueous medium, and exhibits phototaxis toward SLM illumination
with temperature-dependent flagellar beat kinetics (Q10 ~ 1.5, optimal ~25 C).

Channels:
  - mode 0 (brightfield): Transmitted-light brightfield / DIC with luminous
      aqueous background, glassy hollow gelatinous ECM sphere, razor-sharp
      equatorial somatic cells (with delicate cytoplasmic bridges & flagella),
      defocused front/back hemisphere cells, and dense stippled internal
      daughter colonies with true per-depth 3D Z-defocus.
  - mode 1 (chlorophyll): Widefield chlorophyll autofluorescence showing
      individual cup-shaped somatic chloroplasts arrayed in 3D around the
      sphere + intensely glowing, granularly stippled daughter colonies and
      authentic widefield bloom.
  - mode 2 (pherophorin): Extracellular-matrix glycoprotein (PhII:YFP)
      fluorescence showing the limb-brightened outer ECM boundary shell,
      3D spherical Voronoi honeycomb compartment lattice, and nested
      daughter-colony ECM envelopes.

Usage:
    sim = VolvoxSim(n_somatic=300, n_gonidia=6, colony_radius=60, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import SphericalVoronoi, cKDTree

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.volvox.render import VolvoxRenderer


def _fibonacci_sphere(n: int, radius: float) -> np.ndarray:
    """Generate n points uniformly distributed on a sphere surface."""
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    theta = np.arccos(np.clip(1.0 - 2.0 * (idx + 0.5) / n, -1.0, 1.0))
    phi = 2.0 * np.pi * idx / golden
    sin_t = np.sin(theta)
    return np.column_stack([
        radius * sin_t * np.cos(phi),
        radius * sin_t * np.sin(phi),
        radius * np.cos(theta),
    ])


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for axis-angle rotation."""
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    u = np.asarray(axis, dtype=np.float64) / norm
    K = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


class VolvoxSim(SimBase):
    """Volvox carteri 3D colony simulation compatible with SimulationBridge."""

    continuous = True
    _default_temperature = 25.0
    wellplate_step_dt: float = 0.1

    def __init__(
        self,
        n_somatic: int = 300,
        n_gonidia: int = 6,
        colony_radius: float = 60.0,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        swim_speed: float = 3.0,
        rotation_speed: float = 0.15,
        fixed_dt: float = 1.0,
        internal_scale: int = 1,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=fixed_dt,
            auto_step=False,
            snaps_per_step=1,
            mode_map={
                ("miRFP670(642/670)", "RED"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )

        self.n_somatic = int(n_somatic)
        self.n_gonidia = int(n_gonidia)
        self.colony_radius = float(colony_radius)
        self.seed = int(seed)
        self._ivw = viewport_width * internal_scale
        self._ivh = viewport_height * internal_scale

        # ── Colony 3D kinematic state ────────────────────────────────────
        self.colony_pos = np.array([
            world_size / 2.0,
            world_size / 2.0,
            0.0,  # Z position (um)
        ], dtype=np.float64)
        # Initial swimming heading (slightly oblique for dynamic motion)
        init_heading = float(self.rng.uniform(0.35, 1.15))
        self.swim_dir = np.array([
            np.cos(init_heading),
            np.sin(init_heading),
            0.0,
        ], dtype=np.float64)
        self.colony_axis = self.swim_dir.copy()
        self.rotation_angle = 0.0
        # Full 3D SO(3) orientation matrix (subtle natural tilt at t=0)
        self._rot_mat = (
            _rotation_matrix(np.array([0.0, 1.0, 0.0]), 0.18)
            @ _rotation_matrix(np.array([1.0, 0.0, 0.0]), -0.14)
        )
        self._orthonorm_counter = 0

        # Dynamics parameters
        self.swim_speed = float(swim_speed)
        self.rotation_speed = float(rotation_speed)
        self.brownian_noise = 0.25
        self._heading_noise = 0.045

        # ── 1. Outer 3D somatic cell lattice ─────────────────────────────
        base_pts = _fibonacci_sphere(self.n_somatic, self.colony_radius)
        nn_spacing = 2.0 * self.colony_radius / np.sqrt(max(1, self.n_somatic))
        jitter_sigma = nn_spacing * 0.15
        if self.n_somatic > 0:
            jit = self.rng.normal(0.0, jitter_sigma, base_pts.shape)
            perturbed = base_pts + jit
            norms = np.linalg.norm(perturbed, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            unit_pts = perturbed / norms
            radial_var = self.rng.normal(1.0, 0.014, (self.n_somatic, 1))
            self._somatic_local = unit_pts * self.colony_radius * radial_var
        else:
            unit_pts = np.zeros((0, 3), dtype=np.float64)
            self._somatic_local = np.zeros((0, 3), dtype=np.float64)

        # Per-cell biological properties
        self.somatic_brightness = np.clip(
            self.rng.lognormal(mean=0.0, sigma=0.22, size=self.n_somatic),
            0.58,
            1.45,
        ).astype(np.float32)
        self._somatic_size = self.rng.uniform(0.84, 1.16, self.n_somatic).astype(np.float32)
        self.somatic_radius_px = 2.2
        self.gonidia_radius_px = 12.5

        # Cup-shaped chloroplast local tangent direction (eccentric cup)
        if self.n_somatic > 0:
            chloro_raw = self.rng.normal(0.0, 1.0, (self.n_somatic, 3))
            proj = np.sum(chloro_raw * unit_pts, axis=1, keepdims=True)
            chloro_tang = chloro_raw - proj * unit_pts
            cn = np.linalg.norm(chloro_tang, axis=1, keepdims=True)
            cn[cn < 1e-12] = 1.0
            self._chloro_offset_local = chloro_tang / cn
        else:
            self._chloro_offset_local = np.zeros((0, 3), dtype=np.float64)

        # Eyespot pigment tangent vectors (independent RNG)
        eye_rng = np.random.default_rng(self.seed + 4242)
        self._has_eyespot = eye_rng.random(self.n_somatic) < 0.75
        if self.n_somatic > 0:
            eye_tang = eye_rng.normal(0.0, 1.0, (self.n_somatic, 3))
            proj_e = np.sum(eye_tang * unit_pts, axis=1, keepdims=True)
            eye_tang -= proj_e * unit_pts
            en = np.linalg.norm(eye_tang, axis=1, keepdims=True)
            en[en < 1e-12] = 1.0
            self._eyespot_offset_local = eye_tang / en
        else:
            self._eyespot_offset_local = np.zeros((0, 3), dtype=np.float64)

        # Precompute cytoplasmic bridge neighbor edges on the 3D sphere
        self._bridge_edges = self._build_cytoplasmic_bridges(
            self._somatic_local, nn_spacing * 1.36
        )

        # Precompute 3D Spherical Voronoi ECM honeycomb compartment walls
        self._voronoi_verts_local, self._voronoi_edges, self._voronoi_edge_mid_local = (
            self._build_voronoi_honeycomb(unit_pts, self.colony_radius * 1.015)
        )
        v_rng = np.random.default_rng(self.seed + 6131)
        self._voronoi_edge_var = v_rng.uniform(
            0.82, 1.18, len(self._voronoi_edges)
        ).astype(np.float32)

        # ── 2. Internal daughter colonies / gonidia (3D packed spheroids) ──
        self._init_daughter_colonies()
        # Keep backwards-compatible aliases
        self.n_juvenile = self.n_gonidia
        self._juvenile_local = self._gonidia_local
        self._juvenile_radius = self._gonidia_radius
        self._juvenile_brightness = self.gonidia_brightness

        # ── 3. Sparse, subtle aqueous micro-debris in culture medium ─────
        deb_rng = np.random.default_rng(self.seed + 9911)
        n_floaters = 14
        self._floater_xy = deb_rng.uniform(16.0, world_size - 16.0, (n_floaters, 2))
        self._floater_z = deb_rng.uniform(-24.0, 24.0, n_floaters)
        self._floater_r = deb_rng.uniform(0.9, 2.3, n_floaters)
        self._floater_dark = deb_rng.uniform(0.28, 0.72, n_floaters)

        # ── 4. SLM phototaxis ────────────────────────────────────────────
        self._current_slm_mask = None
        self.phototaxis_strength = 0.16

        # ── 5. Optical pipelines & viewport-space 3D renderer ────────────
        # Clean PSF + subtle vignette per channel; sCMOS read+shot noise is
        # applied after linear exposure scaling in _finalize_output.
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.52, vignette=0.06, rng_seed=self.seed + 1000),
            1: OpticalPipeline(psf_sigma=0.62, vignette=0.06, rng_seed=self.seed + 1001),
            2: OpticalPipeline(psf_sigma=0.62, vignette=0.06, rng_seed=self.seed + 1002),
        }
        self._renderer = VolvoxRenderer(seed=self.seed)
        self._noise_rng = np.random.default_rng(self.seed + 8888)
        self._current_intensity = 1.0

        # Modular rig optics declarations (3D Volvox transmitted optics + FPbase Chlorophyll/mScarlet3)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 158.0
        self._sample_fluorophores = [
            SampleFluorophore("chlorophyll", 1, "Chlorophyll"),
            SampleFluorophore("ecm", 2, "mScarlet3"),
        ]

        # Compatibility attributes
        self._cells = []
        self._chloro_dir_world = self._chloro_offset_local.copy()
        self._eyespot_dir_world = self._eyespot_offset_local.copy()
        self._juvenile_world = self._gonidia_local + self.colony_pos
        self._daughter_emb_world: list[np.ndarray] = []
        self._voronoi_verts_world = self._voronoi_verts_local + self.colony_pos
        self._voronoi_mid_world = self._voronoi_edge_mid_local + self.colony_pos

    # ── Geometry precomputation helpers ──────────────────────────────────

    @staticmethod
    def _build_cytoplasmic_bridges(pts: np.ndarray, max_dist: float) -> np.ndarray:
        """Build unique undirected nearest-neighbor somatic cell bridge edges."""
        if len(pts) < 2:
            return np.zeros((0, 2), dtype=np.int32)
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=max_dist, output_type="ndarray")
        return pairs.astype(np.int32)

    @staticmethod
    def _build_voronoi_honeycomb(
        unit_pts: np.ndarray, radius: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact 3D spherical Voronoi polygonal honeycomb walls."""
        if len(unit_pts) < 4:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 2), dtype=np.int32),
                np.zeros((0, 3), dtype=np.float64),
            )
        sv = SphericalVoronoi(unit_pts, radius=1.0)
        sv.sort_vertices_of_regions()
        verts = sv.vertices * float(radius)

        edge_set: set[tuple[int, int]] = set()
        for region in sv.regions:
            m = len(region)
            for k in range(m):
                a = int(region[k])
                b = int(region[(k + 1) % m])
                if a > b:
                    a, b = b, a
                edge_set.add((a, b))

        edges = np.array(sorted(edge_set), dtype=np.int32)
        mids = 0.5 * (verts[edges[:, 0]] + verts[edges[:, 1]])
        return verts, edges, mids

    def _init_daughter_colonies(self) -> None:
        """Place n_gonidia large stippled daughter colonies inside the hollow sphere.

        Daughter colonies are arranged asymmetrically at distinct 3D Z depths
        (roughly half near the equatorial focal band so default Z=0 immediately
        reveals crisp embryonic stippling, and half offset axially so Z-focus
        sweeps bring front and back daughter colonies cleanly into focus).
        """
        n = self.n_gonidia
        R = self.colony_radius
        if n <= 0:
            self._gonidia_local = np.zeros((0, 3), dtype=np.float64)
            self._gonidia_radius = np.zeros(0, dtype=np.float32)
            self.gonidia_brightness = np.zeros(0, dtype=np.float32)
            self._daughter_emb_local: list[np.ndarray] = []
            self._daughter_emb_bright: list[np.ndarray] = []
            return

        drng = np.random.default_rng(self.seed + 31337)
        # Radii: ~19% to 25% of parent colony radius (authentic mature V. carteri)
        radii = drng.uniform(0.195, 0.248, n).astype(np.float32) * R
        # Sort largest first for clean non-overlapping packing
        radii = np.sort(radii)[::-1]

        positions = np.zeros((n, 3), dtype=np.float64)
        # Target Z bands: ~60% near equator (|z| <= 0.10 R), ~40% clearly off-equator
        # (|z| in [0.24 R, 0.38 R]) so default Z=0 shows vivid depth contrast AND
        # Z-sweeping brings anterior & posterior daughters into crisp focus.
        n_eq = max(1, int(np.ceil(n * 0.60)))
        z_targets = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i < n_eq:
                z_targets[i] = drng.uniform(-0.08, 0.08) * R
            else:
                sign = 1.0 if ((i - n_eq) % 2 == 0) else -1.0
                z_targets[i] = sign * drng.uniform(0.24, 0.36) * R

        # Base angular spacing around the equatorial ring + well-separated off-equator
        # daughters so all 6 daughters read cleanly without stacking in XY at t=0.
        base_az = drng.uniform(0.0, 2.0 * np.pi)
        for i in range(n):
            ri = float(radii[i])
            max_radial = R * 0.84 - ri
            placed = False
            best_cand = None
            best_clearance = -1e9
            for attempt in range(180):
                if i < n_eq:
                    ang = base_az + (2.0 * np.pi * i / max(1, n_eq)) + drng.uniform(-0.34, 0.34)
                    r_xy = drng.uniform(0.44, 0.56) * R
                else:
                    ang = base_az + (2.0 * np.pi * (i - n_eq + 0.5) / max(1, n - n_eq)) + drng.uniform(-0.45, 0.45)
                    r_xy = drng.uniform(0.24, 0.46) * R
                z_val = z_targets[i] + (0.0 if attempt < 60 else drng.uniform(-0.07, 0.07) * R)
                cand = np.array([r_xy * np.cos(ang), r_xy * np.sin(ang), z_val], dtype=np.float64)
                cnorm = float(np.linalg.norm(cand))
                if cnorm > max_radial:
                    cand *= max_radial / (cnorm + 1e-12)
                # Enforce BOTH 3D non-overlap and clean 2D projected XY separation
                ok = True
                min_3d = 1e9
                min_xy = 1e9
                min_gap = 0.07 * R if attempt < 90 else 0.02 * R
                xy_factor = 0.82 if attempt < 90 else 0.65
                for k in range(i):
                    d3 = float(np.linalg.norm(cand - positions[k])) - (ri + float(radii[k]))
                    d2 = float(np.hypot(cand[0] - positions[k, 0], cand[1] - positions[k, 1])) - xy_factor * (ri + float(radii[k]))
                    min_3d = min(min_3d, d3)
                    min_xy = min(min_xy, d2)
                    if d3 < min_gap or d2 < 0.0:
                        ok = False
                        break
                score = min(min_3d, min_xy)
                if score > best_clearance:
                    best_clearance = score
                    best_cand = cand
                if ok:
                    positions[i] = cand
                    placed = True
                    break
            if not placed:
                positions[i] = best_cand if best_cand is not None else cand

        self._gonidia_local = positions
        self._gonidia_radius = radii
        self.gonidia_brightness = drng.uniform(0.92, 1.12, n).astype(np.float32)

        # Dense miniature 3D embryonic somatic-cell lattices inside each daughter sphere
        self._daughter_emb_local = []
        self._daughter_emb_bright = []
        for i in range(n):
            ri = float(radii[i])
            n_emb = int(np.clip(round(170 * (ri / (0.22 * R)) ** 1.35), 125, 210))
            emb_pts = _fibonacci_sphere(n_emb, ri * 0.91)
            emb_nn = 2.0 * ri * 0.91 / np.sqrt(max(1, n_emb))
            emb_jit = drng.normal(0.0, emb_nn * 0.14, emb_pts.shape)
            emb_p = emb_pts + emb_jit
            en = np.linalg.norm(emb_p, axis=1, keepdims=True)
            en[en < 1e-12] = 1.0
            emb_local = emb_p / en * (ri * 0.91)
            self._daughter_emb_local.append(emb_local)
            self._daughter_emb_bright.append(
                drng.uniform(0.75, 1.25, n_emb).astype(np.float32)
            )

    # ── Physics & Dynamics ───────────────────────────────────────────────

    def _temp_speed_factor(self) -> float:
        """Temperature-dependent speed factor for Volvox (green alga).

        Optimal at ~25 C. Q10 ~ 1.5 for flagellar beating.
        Cold slows, heat above 35 C causes stress.
        """
        temp = self._get_temperature()
        if temp < 8.0:
            return 0.05
        if temp <= 25.0:
            return 1.5 ** ((temp - 25.0) / 10.0)
        if temp <= 35.0:
            return 1.0 - 0.04 * (temp - 25.0)
        return max(0.05, 0.6 - 0.15 * (temp - 35.0))

    def step(self, dt: float = 1.0):
        """Advance colony 3D rolling and swimming dynamics smoothly by dt."""
        self._accumulate_z_drift(dt)

        dt = float(dt)
        sqrt_dt = float(np.sqrt(max(dt, 1e-9)))
        temp_factor = self._temp_speed_factor()

        # 1) Smooth persistent angular wander on swimming heading
        d_theta = float(self.rng.normal(0.0, self._heading_noise * sqrt_dt))
        R_yaw = _rotation_matrix(np.array([0.0, 0.0, 1.0]), d_theta)
        self.swim_dir = R_yaw @ self.swim_dir
        self.swim_dir[2] = 0.0
        sn = float(np.linalg.norm(self.swim_dir))
        if sn > 1e-12:
            self.swim_dir /= sn

        # 2) True 3D spherical rolling around anterior-posterior axis (aligned
        # with swim_dir plus subtle oblique helical tilt so cells tumble in 3D!)
        d_angle = self.rotation_speed * dt * temp_factor
        self.rotation_angle = (self.rotation_angle + d_angle) % (2.0 * np.pi)
        roll_axis = np.array([
            self.swim_dir[0] * 0.88 - self.swim_dir[1] * 0.25,
            self.swim_dir[1] * 0.88 + self.swim_dir[0] * 0.25,
            0.35,
        ], dtype=np.float64)
        roll_axis /= float(np.linalg.norm(roll_axis)) + 1e-12
        self.colony_axis = roll_axis
        self._rot_mat = _rotation_matrix(roll_axis, d_angle) @ self._rot_mat

        # Periodic re-orthonormalization to prevent floating-point drift
        self._orthonorm_counter += 1
        if self._orthonorm_counter >= 40:
            u, _, vt = np.linalg.svd(self._rot_mat)
            self._rot_mat = u @ vt
            self._orthonorm_counter = 0

        # 3) Smooth forward propulsion + gentle Brownian drift (scales with sqrt(dt))
        self.colony_pos[:2] += self.swim_dir[:2] * self.swim_speed * dt * temp_factor
        self.colony_pos[:2] += self.rng.normal(0.0, self.brownian_noise * sqrt_dt, 2)

        # 4) Soft reflection at physical well boundary (or world box)
        r = self.colony_radius
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            px, py, hit, nx, ny = wb.confine_points(
                self.colony_pos[0], self.colony_pos[1], margin=r + 4.0
            )
            if hit:
                self.colony_pos[0] = float(px)
                self.colony_pos[1] = float(py)
                vn = float(self.swim_dir[0]) * float(nx) + float(self.swim_dir[1]) * float(ny)
                if vn > 0.0:
                    self.swim_dir[0] -= 2.0 * vn * float(nx)
                    self.swim_dir[1] -= 2.0 * vn * float(ny)
                jitter = float(self.rng.uniform(-0.24, 0.24))
                self.swim_dir = _rotation_matrix(np.array([0.0, 0.0, 1.0]), jitter) @ self.swim_dir
                self.swim_dir[2] = 0.0
                self.swim_dir /= float(np.linalg.norm(self.swim_dir)) + 1e-12
        for axis in (0, 1):
            lim = self.width if axis == 0 else self.height
            if self.colony_pos[axis] < r:
                self.colony_pos[axis] = r
                self.swim_dir[axis] = abs(self.swim_dir[axis])
                jitter = float(self.rng.uniform(-0.24, 0.24))
                self.swim_dir = _rotation_matrix(np.array([0.0, 0.0, 1.0]), jitter) @ self.swim_dir
                self.swim_dir /= float(np.linalg.norm(self.swim_dir)) + 1e-12
            elif self.colony_pos[axis] > lim - r:
                self.colony_pos[axis] = lim - r
                self.swim_dir[axis] = -abs(self.swim_dir[axis])
                jitter = float(self.rng.uniform(-0.24, 0.24))
                self.swim_dir = _rotation_matrix(np.array([0.0, 0.0, 1.0]), jitter) @ self.swim_dir
                self.swim_dir /= float(np.linalg.norm(self.swim_dir)) + 1e-12

        self._time += dt

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine colony position."""
        self._well_boundary = boundary
        if boundary is None:
            return
        px, py, _, _, _ = boundary.confine_points(
            self.colony_pos[0], self.colony_pos[1], margin=self.colony_radius + 4.0
        )
        self.colony_pos[0] = float(px)
        self.colony_pos[1] = float(py)

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — applies cached SLM phototaxis then steps."""
        if self._current_slm_mask is not None and np.any(self._current_slm_mask):
            self._apply_phototaxis(scale=float(dt))
        self.step(dt)

    def _viewport_geometry(self) -> tuple[tuple[float, float], float, tuple[int, int]]:
        """Return ((center_x, center_y), px_per_world, (out_h, out_w))."""
        out_w, out_h = self.viewport_width, self.viewport_height
        fov_world = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        scale = out_w / fov_world
        center_x = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w * 0.5
        center_y = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h * 0.5
        return (center_x, center_y), scale, (out_h, out_w)

    def _apply_phototaxis(self, scale: float = 1.0):
        """Steer colony smoothly toward the centroid of SLM illumination."""
        mask = self._current_slm_mask
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return

        (center_x, center_y), px_per_world, (vh, vw) = self._viewport_geometry()
        light_cx = center_x + (float(np.mean(xs)) - vw * 0.5) / px_per_world
        light_cy = center_y + (float(np.mean(ys)) - vh * 0.5) / px_per_world

        dx = light_cx - self.colony_pos[0]
        dy = light_cy - self.colony_pos[1]
        dist = float(np.hypot(dx, dy))
        if dist < 1.0:
            return

        target_dir = np.array([dx / dist, dy / dist, 0.0], dtype=np.float64)
        cross = np.cross(self.swim_dir, target_dir)
        sin_angle = float(np.linalg.norm(cross))
        if sin_angle > 0.005:
            max_steer = self.phototaxis_strength * float(scale)
            dot = float(np.clip(np.dot(self.swim_dir, target_dir), -1.0, 1.0))
            full_angle = float(np.arccos(dot))
            steer_angle = min(max_steer, full_angle)
            steer_axis = cross / sin_angle
            self.swim_dir = _rotation_matrix(steer_axis, steer_angle) @ self.swim_dir
            self.swim_dir[2] = 0.0
            self.swim_dir /= float(np.linalg.norm(self.swim_dir)) + 1e-12

    # ── 3D World Projection (with RotationStage composition) ─────────────

    def _get_world_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute current 3D world positions of all cells, daughters, and ECM lattice.

        Composes the active RotationStage device angle (about world Y) with
        the colony's 3D orientation so a stage twist genuinely re-projects
        which somatic cells and daughter colonies sit front vs back.
        Identity at stage_angle == 0 short-circuits for exact byte-equivalence.
        """
        stage_angle = self._active_rotation_angle_rad()
        if abs(stage_angle) > 1e-6:
            R_stage = _rotation_matrix(np.array([0.0, 1.0, 0.0]), stage_angle)
            R = R_stage @ self._rot_mat
        else:
            R = self._rot_mat

        RT = R.T
        pos = self.colony_pos

        somatic_world = self._somatic_local @ RT + pos
        gonidia_world = self._gonidia_local @ RT + pos
        self._juvenile_world = gonidia_world

        # Co-rotate chloroplast cup & eyespot directions
        self._chloro_dir_world = self._chloro_offset_local @ RT
        self._eyespot_dir_world = self._eyespot_offset_local @ RT

        # Co-rotate embryonic somatic lattices inside each daughter colony
        self._daughter_emb_world = [
            emb_local @ RT + gonidia_world[i]
            for i, emb_local in enumerate(self._daughter_emb_local)
        ]

        # Co-rotate 3D Voronoi ECM honeycomb vertices & edge midpoints
        if len(self._voronoi_verts_local) > 0:
            self._voronoi_verts_world = self._voronoi_verts_local @ RT + pos
            self._voronoi_mid_world = self._voronoi_edge_mid_local @ RT + pos

        return somatic_world, gonidia_world

    # ── SimBase rendering & optics hooks ─────────────────────────────────

    def _apply_sample_rotation(self, img: np.ndarray) -> np.ndarray:
        """No-op — RotationStage is composed directly in 3D _get_world_positions."""
        return img

    def _render_transmitted_fields(self):
        """Return viewport-space 3D physical OpticalPathField for unified condenser optics."""
        somatic_world, gonidia_world = self._get_world_positions()
        center_xy, scale, shape = self._viewport_geometry()
        return self._renderer.render_transmitted_fields(
            self, somatic_world, gonidia_world, self._daughter_emb_world,
            center_xy, scale, shape,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS noise or pedestal."""
        somatic_world, gonidia_world = self._get_world_positions()
        center_xy, scale, shape = self._viewport_geometry()
        if mode_id == 2:
            raw = self._renderer.render_pherophorin(
                self, somatic_world, gonidia_world,
                self._voronoi_verts_world, self._voronoi_mid_world,
                center_xy, scale, shape,
            )
        else:
            raw = self._renderer.render_chlorophyll(
                self, somatic_world, gonidia_world, self._daughter_emb_world,
                center_xy, scale, shape,
            )
        return raw.astype(np.float32, copy=False)

    def _spectral_state_key(self) -> tuple:
        return (
            round(float(getattr(self, "_time", 0.0)), 6),
            round(float(self.focal_plane - self.tissue_z), 4),
            round(float(self.rotation_angle), 5),
            round(float(self._active_rotation_angle_rad()), 5),
            tuple(np.round(self.camera_offset, 3)),
            int(self.current_objectiv),
        )

    def _apply_spectral_optics(
        self,
        raw_mixed: np.ndarray,
        exposure: float,
        intensity: float,
        *,
        is_dark: bool = False,
    ) -> np.ndarray:
        """3D-aware spectral optics: Volvox handles per-cell 3D Z-defocus natively."""
        saved_fp = self.focal_plane
        saved_tz = self.tissue_z
        try:
            self.focal_plane = 0.0
            self.tissue_z = 0.0
            return super()._apply_spectral_optics(
                raw_mixed, exposure, intensity, is_dark=is_dark
            )
        finally:
            self.focal_plane = saved_fp
            self.tissue_z = saved_tz

    def _try_modular_snap(
        self,
        exposure: float,
        intensity: float,
    ) -> np.ndarray | None:
        """3D-aware modular snap: Volvox renders full per-cell 3D Z-defocus internally."""
        sd = self.state_devices
        has_tx_dev = "TransmittedLED" in sd
        has_epi_dev = "EpiLED" in sd
        has_cond_dev = "Condenser" in sd
        use_tx = bool(self._use_unified_transmitted or has_cond_dev or has_tx_dev)
        if use_tx:
            epi = sd.get("EpiLED") or {}
            epi_label = epi.get("label") or epi.get("Label") or "Off"
            epi_power = float(epi.get("power", 100.0)) / 100.0
            epi_on = (epi_label not in ("Off", "", None)) and (epi_power > 0.0)
            if has_tx_dev:
                tx = sd.get("TransmittedLED") or {}
                tx_label = tx.get("label") or tx.get("Label") or "Off"
                tx_power = float(tx.get("power", 100.0)) / 100.0
                tx_on = (tx_label not in ("Off", "", None)) and (tx_power > 0.0)
            elif not has_epi_dev:
                tx_power = 1.0
                tx_on = (self.mode == 0)
            else:
                tx_power = 0.0
                tx_on = False
            if tx_on and not epi_on:
                fields = self._render_transmitted_fields()
                cond = sd.get("Condenser") or {}
                modality = (
                    cond.get("label")
                    or cond.get("Label")
                    or getattr(self, "_default_transmitted_modality", "brightfield")
                )
                dic_angle = float(cond.get("dic_angle", 45.0))
                engine = self._get_transmitted_engine()
                frame = engine.render(
                    fields,
                    modality=modality,
                    defocus_um=0.0,
                    dic_angle_deg=dic_angle,
                    bg_level=float(getattr(self, "_transmitted_bg_level", 158.0)),
                    illumination_power=tx_power * float(intensity),
                    exposure_scale=float(exposure) / 50.0,
                )
                frame = self._apply_off_axis_lateral_shift(frame)
                frame = self._apply_sample_rotation(frame)
                return np.clip(frame, 0.0, 255.0).astype(np.uint8)
        return super()._try_modular_snap(exposure, intensity)

    def _render_frame(self) -> np.ndarray:
        """Render current channel directly at viewport resolution (H, W) uint8."""
        somatic_world, gonidia_world = self._get_world_positions()
        center_xy, scale, shape = self._viewport_geometry()

        if self.mode == 0:
            return self._renderer.render_brightfield(
                self, somatic_world, gonidia_world, self._daughter_emb_world,
                center_xy, scale, shape,
            )
        if self.mode == 2:
            return self._renderer.render_pherophorin(
                self, somatic_world, gonidia_world,
                self._voronoi_verts_world, self._voronoi_mid_world,
                center_xy, scale, shape,
            )
        return self._renderer.render_chlorophyll(
            self, somatic_world, gonidia_world, self._daughter_emb_world,
            center_xy, scale, shape,
        )

    def _render_for_mode(self, mode: int) -> np.ndarray:
        return self._render_frame()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Pass viewport-sized renders through without redundant crop/resize."""
        if full.shape[0] == self.viewport_height and full.shape[1] == self.viewport_width:
            return full
        return cv2.resize(full, (self.viewport_width, self.viewport_height))

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """No-op — Volvox handles per-cell & per-daughter 3D Z-defocus internally."""
        return img

    def _apply_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """True linear camera exposure & illumination scaling: (exposure/50) * intensity."""
        self._current_intensity = float(intensity)
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Apply realistic sCMOS read+shot noise & subtle hot pixels -> grayscale uint8."""
        gray = viewport if viewport.ndim == 2 else cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        f = gray.astype(np.float32)
        exp_ratio = float(getattr(self, "_current_exposure", 50.0)) / 50.0
        illum = float(getattr(self, "_current_intensity", 1.0))

        if self.mode == 0:
            # Clean transmitted-light sCMOS noise (no harsh static grain)
            read_std = 0.85
            photon_k = 0.09
        else:
            # Scientific fluorescence sCMOS readout with clean dark read-noise floor
            read_std = 1.45
            photon_k = 0.28
            if illum > 0.0:
                idx, amp = self._renderer.get_hot_pixels(f.shape)
                f.reshape(-1)[idx] += amp * max(exp_ratio, 0.05)
                f += 4.2  # authentic sCMOS black-level pedestal (zero clipped voids)
            else:
                f += 1.5  # dark-frame camera baseline when illumination is off

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def _handle_mask(self, mask: np.ndarray):
        """Cache SLM mask for phototaxis steering."""
        self._current_slm_mask = mask

    def _auto_step_tick(self):
        """Apply phototaxis response before the physics step."""
        if self._current_slm_mask is not None and np.any(self._current_slm_mask):
            self._apply_phototaxis(scale=1.0)
        super()._auto_step_tick()

    def get_ground_truth(self) -> dict:
        """Return current colony state for grading."""
        self._get_world_positions()
        return {
            "colony_x": round(float(self.colony_pos[0]), 1),
            "colony_y": round(float(self.colony_pos[1]), 1),
            "colony_z": round(float(self.colony_pos[2]), 1),
            "colony_radius": self.colony_radius,
            "n_somatic": self.n_somatic,
            "n_gonidia": self.n_gonidia,
            "rotation_angle": round(float(self.rotation_angle), 3),
            "swim_direction": [
                round(float(self.swim_dir[0]), 3),
                round(float(self.swim_dir[1]), 3),
            ],
            "time": round(float(self._time), 1),
        }
