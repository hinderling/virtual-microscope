"""
VolvoxSim — 3D colonial green alga simulation.

A Volvox colony consists of ~200-500 somatic cells arranged on the surface
of a hollow sphere, plus a few large reproductive cells (gonidia) inside.
The colony rotates around its anterior-posterior axis and swims through
the medium. It exhibits phototaxis — the colony turns toward light.

Compatible with SimulationBridge via snap_frame() interface.

Physics:
  - Cells distributed on sphere surface (Fibonacci lattice)
  - Colony rotates around its axis (~0.5-2 rev/sec)
  - Swimming: constant forward velocity along axis + Brownian noise
  - Phototaxis: SLM light mask → colony steers toward illuminated side

Rendering:
  - Project 3D cell positions to 2D at the current focal_plane
  - Cells near focal plane: bright dots; far cells: dim/blurred
  - Gonidia: larger, brighter dots inside the sphere
  - Brightfield: colony outline + internal structure
  - Chlorophyll: green autofluorescence from all cells

Usage:
    sim = VolvoxSim(n_somatic=300, colony_radius=60, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


def _fibonacci_sphere(n: int, radius: float) -> np.ndarray:
    """Generate n points uniformly distributed on a sphere surface."""
    points = np.zeros((n, 3))
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    for i in range(n):
        theta = np.arccos(1.0 - 2.0 * (i + 0.5) / n)
        phi = 2.0 * np.pi * i / golden
        points[i] = [
            radius * np.sin(theta) * np.cos(phi),
            radius * np.sin(theta) * np.sin(phi),
            radius * np.cos(theta),
        ]
    return points


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for axis-angle rotation."""
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


class VolvoxSim(SimBase):
    """Volvox colony simulation compatible with SimulationBridge."""

    continuous = True
    _default_temperature = 25.0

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
        n_somatic: int = 300,
        n_gonidia: int = 4,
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
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,
                ("mScarlet3(569/582)", "ORANGE"): 2,
            },
        )

        self.n_somatic = n_somatic
        self.n_gonidia = n_gonidia
        self.colony_radius = colony_radius
        # Daughter-colony count: real mature V. carteri carries 8-16 nested
        # juveniles (Hoops 2006 Curr Top Dev Biol; Kirk 1998 monograph fig 1.3).
        # The legacy `n_gonidia` parameter is kept for backwards compatibility
        # of the API but the rendered juvenile count is what biologists see in
        # 10x BF. Render a separate juvenile population whose count is decoupled
        # from `n_gonidia` and lives between 8 and 16.
        n_juvenile = int(np.clip(self.rng.integers(8, 17), 8, 16))
        self._ivw = viewport_width * internal_scale   # internal viewport width
        self._ivh = viewport_height * internal_scale   # internal viewport height
        self.seed = seed

        # Colony state
        self.colony_pos = np.array([
            world_size / 2.0,
            world_size / 2.0,
            0.0,  # Z position (µm)
        ])
        # Colony orientation: axis of rotation (initially pointing up in Z)
        self.colony_axis = np.array([0.0, 0.0, 1.0])
        # Forward direction (initially along +Y in world)
        self.swim_dir = np.array([0.0, 1.0, 0.0])
        self.rotation_angle = 0.0  # current rotation phase

        # Dynamics
        self.swim_speed = swim_speed       # px per step
        self.rotation_speed = rotation_speed  # radians per step
        self.brownian_noise = 0.5          # px per step

        # Generate cell positions on sphere (local coordinates)
        # Fibonacci lattice gives near-uniform spacing → real Volvox is
        # pseudo-regular with substantial cell-to-cell jitter. Add tangential
        # jitter (along the sphere surface) to break the perfect lattice.
        base_pts = _fibonacci_sphere(n_somatic, colony_radius)
        # Mean nearest-neighbour distance ≈ 2R / sqrt(N) for Fibonacci lattice
        nn_spacing = 2.0 * colony_radius / np.sqrt(max(1, n_somatic))
        jitter_sigma = nn_spacing * 0.18  # ~18% of NN spacing → visible scatter
        # Add isotropic 3D jitter then re-project to sphere surface
        jit = self.rng.normal(0, jitter_sigma, base_pts.shape)
        perturbed = base_pts + jit
        norms = np.linalg.norm(perturbed, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        # Slight radial heterogeneity (cells aren't all on a perfect sphere
        # — ECM thickness varies a few percent per cell)
        radial_var = self.rng.normal(1.0, 0.02, (n_somatic, 1))
        self._somatic_local = perturbed / norms * colony_radius * radial_var
        # Gonidia: inside the sphere (randomly placed at ~60% radius)
        self._gonidia_local = self.rng.normal(
            0, colony_radius * 0.3, (n_gonidia, 3)
        )
        # Clamp gonidia to be inside sphere
        for i in range(n_gonidia):
            r = np.linalg.norm(self._gonidia_local[i])
            if r > colony_radius * 0.6:
                self._gonidia_local[i] *= colony_radius * 0.5 / r

        # Per-cell properties — chloroplasts vary in size + content,
        # producing log-normal-ish autofluorescence intensity per cell.
        # In real V. carteri/aureus, chlorophyll signal is among the
        # brightest channels; bump per-cell brightness range accordingly.
        self.somatic_brightness = np.clip(
            self.rng.lognormal(mean=0.0, sigma=0.35, size=n_somatic), 0.4, 2.0
        )
        self.gonidia_brightness = self.rng.uniform(0.8, 1.0, n_gonidia)
        self.somatic_radius_px = 2.5  # rendered dot size at 40x
        self.gonidia_radius_px = 6.0  # larger reproductive cells

        # ── Juvenile (daughter) colonies — the visually defining feature
        # of mature V. carteri at 10x. Each juvenile is a small hollow
        # sphere of its own (radius ~ 0.18-0.28 R parent), positioned
        # in the parent's interior, distributed roughly uniformly through
        # the volume but not overlapping the outer surface. Rendered as
        # nested spheres with their own thin shell + bright chlorophyll.
        # Refs: Solari et al. 2006 PNAS (germ-soma division); Kirk 1998
        # Volvox: Molecular-Genetic Origins fig 1.3.
        self.n_juvenile = n_juvenile
        # Sample positions on a ring within the parent (avoids overlap)
        jr_local = np.zeros((n_juvenile, 3))
        for i in range(n_juvenile):
            for _attempt in range(20):
                # Random direction, radius 0.30-0.55 R parent
                dr = self.rng.normal(0, 1, 3)
                dr /= np.linalg.norm(dr) + 1e-12
                rad = self.rng.uniform(0.30, 0.55) * colony_radius
                cand = dr * rad
                # Reject if too close to existing juveniles
                if i == 0 or all(
                    np.linalg.norm(cand - jr_local[k]) >
                    colony_radius * 0.30 for k in range(i)
                ):
                    jr_local[i] = cand
                    break
            else:
                jr_local[i] = cand  # accept last candidate after 20 tries
        self._juvenile_local = jr_local
        # Per-juvenile radius — V. carteri juveniles range from very small
        # gonidia (~5µm) to nearly-mature pre-release juveniles (~25% parent)
        self._juvenile_radius = self.rng.uniform(
            0.10, 0.26, n_juvenile
        ) * colony_radius
        # Per-juvenile somatic-cell density (~50 cells per medium juvenile)
        self._juvenile_brightness = self.rng.uniform(0.85, 1.15, n_juvenile)

        # Chloroplast eccentric offset — real Chlamydomonas/Volvox somatic
        # cells have a single cup-shaped chloroplast displaced toward the
        # outside (away from basal body / flagella). Per-cell unit-vector
        # tangent in the local sphere frame; gives the chloroplast cup a
        # consistent biased position so 40x autofluorescence shows the
        # characteristic asymmetric chloroplast rather than a centered blob.
        self._chloro_offset_local = self.rng.normal(0, 1.0, (n_somatic, 3))
        # Project to local tangent plane (perpendicular to radial direction)
        radial = self._somatic_local / (
            np.linalg.norm(self._somatic_local, axis=1, keepdims=True) + 1e-12
        )
        proj = np.sum(self._chloro_offset_local * radial, axis=1, keepdims=True)
        self._chloro_offset_local -= proj * radial
        norms = np.linalg.norm(self._chloro_offset_local, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._chloro_offset_local /= norms

        # Eyespot pigment — each somatic cell has one orange eyespot on the
        # anterior side of the cell. ~70% of cells have detectable eyespots
        # at our resolution (some are oriented away from the focal plane).
        # Independent rng so adding eyespots doesn't perturb other randoms.
        eye_rng = np.random.default_rng(seed + 4242)
        self._has_eyespot = eye_rng.random(n_somatic) < 0.75
        # Eyespot tangent direction (unit vector in local tangent plane)
        eye_tang = eye_rng.normal(0, 1.0, (n_somatic, 3))
        proj_e = np.sum(eye_tang * radial, axis=1, keepdims=True)
        eye_tang -= proj_e * radial
        en = np.linalg.norm(eye_tang, axis=1, keepdims=True)
        en[en == 0] = 1.0
        self._eyespot_offset_local = eye_tang / en

        # Background floaters / debris colonies — varied population: some
        # tiny specks (single cells, dust), some medium debris (small
        # daughter clusters), and a handful of small *colonies* (faint
        # nested rings) drifting in the field. Pure dark dots all at the
        # same brightness reads as digital noise; varied shapes look like
        # a real Volvox culture.
        # Refs: Kirk 1998 monograph chapter 1 (Volvox cultures always
        # contain mixed-stage population).
        n_floaters = 38
        self._floater_xy = self.rng.uniform(
            5.0, world_size - 5.0, (n_floaters, 2)
        )
        self._floater_r = self.rng.uniform(0.6, 4.5, n_floaters)
        self._floater_dark = self.rng.uniform(0.12, 0.70, n_floaters)
        # Floater types: 0=speck/dust, 1=cell-cluster, 2=small-colony
        # ~60% specks, ~30% clusters, ~10% small colonies
        ft_rng = np.random.default_rng(seed + 9911)
        self._floater_kind = ft_rng.choice(
            [0, 1, 2], size=n_floaters, p=[0.60, 0.30, 0.10]
        )
        # Per-floater elongation (specks aren't all spherical — debris is
        # often oblong)
        self._floater_aspect = ft_rng.uniform(1.0, 2.4, n_floaters)
        self._floater_angle = ft_rng.uniform(0, 2 * np.pi, n_floaters)

        # SLM phototaxis
        self._current_slm_mask = None
        self.phototaxis_strength = 0.15  # radians per step toward light

        # Optical pipeline — same pipeline for all channels
        pipe = OpticalPipeline(
            psf_sigma=0.8,
            noise={"photon_scale": 3.0, "read_std": 2.0},
            rng_seed=seed + 1000,
        )
        self._pipeline = {0: pipe, 1: pipe, 2: pipe}

        # For compatibility
        self._cells = []

    def _temp_speed_factor(self) -> float:
        """Temperature-dependent speed factor for Volvox (green alga).

        Optimal at ~25°C. Q10 ~ 1.5 for flagellar beating.
        Cold slows, heat above 35°C causes stress.
        """
        temp = self._get_temperature()
        if temp < 8:
            return 0.05
        if temp <= 25:
            return 1.5 ** ((temp - 25) / 10.0)
        if temp <= 35:
            return 1.0 - 0.04 * (temp - 25)  # 35°C → 0.6
        return max(0.05, 0.6 - 0.15 * (temp - 35))

    def step(self, dt: float = 1.0):
        """Advance colony dynamics by one timestep."""
        # Z-drift
        self._accumulate_z_drift(dt)

        temp_factor = self._temp_speed_factor()

        # Rotate around colony axis
        self.rotation_angle += self.rotation_speed * dt * temp_factor
        if self.rotation_angle > 2 * np.pi:
            self.rotation_angle -= 2 * np.pi

        # Swimming: move along swim direction
        self.colony_pos[:2] += self.swim_dir[:2] * self.swim_speed * dt * temp_factor
        self.colony_pos[:2] += self.rng.normal(0, self.brownian_noise, 2) * dt

        # Soft reflection at world boundaries
        r = self.colony_radius
        for axis in [0, 1]:
            if self.colony_pos[axis] < r:
                self.colony_pos[axis] = r
                # Reverse swim direction component + angular jitter
                self.swim_dir[axis] = abs(self.swim_dir[axis])
                jitter = self.rng.uniform(-0.26, 0.26)  # ±15°
                R = _rotation_matrix(np.array([0, 0, 1.0]), jitter)
                self.swim_dir = R @ self.swim_dir
                self.swim_dir /= np.linalg.norm(self.swim_dir) + 1e-12
            elif self.colony_pos[axis] > self.width - r:
                self.colony_pos[axis] = self.width - r
                self.swim_dir[axis] = -abs(self.swim_dir[axis])
                jitter = self.rng.uniform(-0.26, 0.26)
                R = _rotation_matrix(np.array([0, 0, 1.0]), jitter)
                self.swim_dir = R @ self.swim_dir
                self.swim_dir /= np.linalg.norm(self.swim_dir) + 1e-12

        self._time += dt

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — applies cached SLM phototaxis then steps."""
        if self._current_slm_mask is not None and np.any(self._current_slm_mask):
            self._apply_phototaxis(scale=1.0)
        self.step(dt)

    def _apply_phototaxis(self, scale=1.0):
        """Steer colony toward the centroid of SLM illumination."""
        mask = self._current_slm_mask
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return

        # Light centroid in viewport coords
        light_cx = np.mean(xs) + self.camera_offset[0]
        light_cy = np.mean(ys) + self.camera_offset[1]

        # Direction from colony to light (XY plane)
        dx = light_cx - self.colony_pos[0]
        dy = light_cy - self.colony_pos[1]
        dist = np.hypot(dx, dy)
        if dist < 1.0:
            return

        # Target direction
        target_dir = np.array([dx / dist, dy / dist, 0.0])

        # Rotate swim_dir toward target (limited by phototaxis_strength)
        cross = np.cross(self.swim_dir, target_dir)
        sin_angle = np.linalg.norm(cross)
        if sin_angle > 0.01:
            max_steer = self.phototaxis_strength * scale
            steer_angle = min(max_steer, np.arcsin(min(1.0, sin_angle)))
            steer_axis = cross / sin_angle
            R = _rotation_matrix(steer_axis, steer_angle)
            self.swim_dir = R @ self.swim_dir
            self.swim_dir /= np.linalg.norm(self.swim_dir) + 1e-12

    def _get_world_positions(self):
        """Get current 3D world positions of all cells.

        Returns:
            somatic_world: (n_somatic, 3) positions in world coords
            gonidia_world: (n_gonidia, 3) positions in world coords

        Composes the active RotationStage device angle into the
        colony-axis rotation so a stage twist re-projects which
        somatic cells sit "front" vs "back" — the geometrically
        correct mapping for a 3D backend (vs voronoi's 2D affine).
        Identity at angle 0 short-circuits, preserving byte-equiv
        for legacy snaps.
        """
        # Compose stage angle (about world-Y axis) with colony axis.
        stage_angle = self._active_rotation_angle_rad()
        R_colony = _rotation_matrix(self.colony_axis, self.rotation_angle)
        if abs(stage_angle) > 1e-6:
            R_stage = _rotation_matrix(np.array([0.0, 1.0, 0.0]), stage_angle)
            R = R_stage @ R_colony
        else:
            R = R_colony
        somatic_rotated = (R @ self._somatic_local.T).T
        gonidia_rotated = (R @ self._gonidia_local.T).T
        juvenile_rotated = (R @ self._juvenile_local.T).T

        # Also rotate chloroplast / eyespot tangent vectors so they
        # co-rotate with the cells. Cached on self for renderers.
        self._chloro_dir_world = (R @ self._chloro_offset_local.T).T
        self._eyespot_dir_world = (R @ self._eyespot_offset_local.T).T

        # Translate to colony position
        somatic_world = somatic_rotated + self.colony_pos
        gonidia_world = gonidia_rotated + self.colony_pos
        self._juvenile_world = juvenile_rotated + self.colony_pos

        return somatic_world, gonidia_world

    def _apply_sample_rotation(self, img):
        """Override SimBase 2D affine rotation — volvox composes the
        RotationStage angle into the 3D world projection in
        ``_get_world_positions``, so the screen-space affine would
        double-apply (and incorrectly rotate the chloro haze).
        """
        return img

    def _render_frame(self) -> np.ndarray:
        """Render the current scene at the current focal plane.

        Returns a (viewport_h, viewport_w, 3) uint8 image.
        """
        somatic_world, gonidia_world = self._get_world_positions()

        if self.mode == 0:
            internal = self._render_brightfield(somatic_world, gonidia_world)
        elif self.mode == 2:
            internal = self._render_gonidia(somatic_world, gonidia_world)
        else:
            internal = self._render_chlorophyll(somatic_world, gonidia_world)

        # Downscale from internal resolution to viewport
        if self.internal_scale > 1:
            vw, vh = self.viewport_width, self.viewport_height
            internal = cv2.resize(internal, (vw, vh), interpolation=cv2.INTER_AREA)
        return internal

    def _cell_visibility(self, cell_z: float) -> tuple:
        """Compute visibility (opacity, blur_sigma) for a cell at given Z.

        Returns:
            opacity: float [0, 1] — how bright the cell appears
            sigma: float — gaussian blur sigma in pixels
        """
        dz = abs(cell_z - (self.focal_plane - self.tissue_z))
        half_dof = self._dof / 2.0

        if dz <= half_dof:
            return 1.0, 0.0  # In focus

        defocus = dz - half_dof
        # Blur increases with defocus and magnification
        blur_scale = {10: 0.3, 20: 0.6, 40: 1.5}.get(self.current_objectiv, 1.0)
        sigma = defocus * blur_scale

        # Opacity falls off with defocus
        opacity = max(0.05, 1.0 / (1.0 + 0.5 * defocus / max(0.5, self._dof)))

        return opacity, min(sigma, 15.0)

    def _world_to_internal(self, world_xy: np.ndarray) -> np.ndarray:
        """Convert world XY coordinates to internal-resolution pixel coords.

        Accounts for camera_offset, objective magnification, and internal_scale.
        """
        ox, oy = self.camera_offset
        vw, vh = self.viewport_width, self.viewport_height
        s = self.internal_scale
        mag = self.current_objectiv / 10.0

        center_x = ox + vw / 2.0  # stage_x (center of FOV in world)
        center_y = oy + vh / 2.0

        # Convert to internal-resolution coords
        internal_xy = np.zeros_like(world_xy[:, :2])
        internal_xy[:, 0] = (world_xy[:, 0] - center_x) * mag * s + self._ivw / 2.0
        internal_xy[:, 1] = (world_xy[:, 1] - center_y) * mag * s + self._ivh / 2.0

        return internal_xy

    def _render_chlorophyll(self, somatic_world, gonidia_world) -> np.ndarray:
        """Render chlorophyll autofluorescence channel (additive blending).

        Real Volvox chloroplasts are cup-shaped, eccentrically positioned in
        the somatic cell (opposite the basal body). In epifluorescence, every
        cell across the focal depth contributes integrated signal — front cells
        sharp/bright, back cells contribute a strong out-of-focus haze. Each
        in-focus cell shows a bright crescent (chloroplast cup) rather than a
        symmetric blob.
        """
        ih, iw = self._ivh, self._ivw
        s = self.internal_scale
        acc = np.zeros((ih, iw), dtype=np.float32)
        mag = self.current_objectiv / 10.0

        # Stronger colony-wide haze: out-of-focus chlorophyll integrated over
        # the whole hollow sphere. Real epifluorescence on a 60µm sphere shows
        # a substantial integrated signal (rim AND center get stacked Z).
        colony_vp = self._world_to_internal(self.colony_pos.reshape(1, 3))
        ccx, ccy = int(colony_vp[0, 0]), int(colony_vp[0, 1])
        r_colony = max(4, int(self.colony_radius * mag * s))
        x0 = max(0, ccx - r_colony - 4 * s)
        x1 = min(iw, ccx + r_colony + 4 * s)
        y0 = max(0, ccy - r_colony - 4 * s)
        y1 = min(ih, ccy + r_colony + 4 * s)
        if x1 > x0 and y1 > y0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d2 = (xx - ccx) ** 2 + (yy - ccy) ** 2
            haze_mask = d2 < r_colony ** 2
            # Radial profile: bright at center (front+back caps stacked) and
            # bright at rim (longest tangential path through shell). Sum two
            # gaussians: one centered on the colony, one on the rim.
            d = np.sqrt(d2.astype(np.float32))
            haze = (28.0 * np.exp(-d2.astype(np.float32) / (r_colony ** 2 * 0.55))
                    + 22.0 * np.exp(-((d - r_colony * 0.92) ** 2)
                                    / (max(1.0, r_colony * 0.18) ** 2)))
            acc[y0:y1, x0:x1][haze_mask] += haze[haze_mask]

        # Cytoplasmic-bridge subequatorial girdle: faint banded brightness
        # at z ≈ ±0.45 R (Green & Kirk: bridges form 2 bands per cell layer).
        # Render as two thin annular highlights in the integrated projection.
        if x1 > x0 and y1 > y0 and r_colony > 6:
            for r_band in (r_colony * 0.55, r_colony * 0.78):
                band_sigma = max(1.0, r_colony * 0.04)
                band = 8.0 * np.exp(-((d - r_band) ** 2)
                                    / (2 * band_sigma ** 2))
                acc[y0:y1, x0:x1][haze_mask] += band[haze_mask]

        vp_pos = self._world_to_internal(somatic_world)
        for i in range(self.n_somatic):
            x, y = int(vp_pos[i, 0]), int(vp_pos[i, 1])
            if x < -20 * s or x > iw + 20 * s or y < -20 * s or y > ih + 20 * s:
                continue

            opacity, sigma = self._cell_visibility(somatic_world[i, 2])
            # Lower threshold — real epifluorescence sees deeper than DOF
            # because chloroplast is bright; this restores visible cells
            # across the whole sphere surface.
            if opacity < 0.04:
                continue

            # Boost intensity — chloroplasts are very bright in epifluorescence
            brightness = self.somatic_brightness[i] * 260.0 * opacity
            r = max(1, int(self.somatic_radius_px * mag * s))

            # Eccentric cup-shape (chloroplast on outside of somatic cell;
            # Hoops 2006 Curr Top Dev Biol fig 2). Subpixel offset is
            # accumulated in float so it survives at 20x/40x where the
            # offset is a fraction of an internal-scale pixel.
            offset_px = max(0.6, self.somatic_radius_px * mag * s * 0.55)
            cdx = self._chloro_dir_world[i, 0]
            cdy = self._chloro_dir_world[i, 1]
            ox_cup_f = cdx * offset_px
            oy_cup_f = cdy * offset_px

            if sigma < 0.5:
                # Render as anti-aliased gaussian-radial cup at sub-pixel
                # offset using the float accumulator. The cup is brighter
                # on the offset side (lobe) and dimmer on the centre side.
                cx_lobe = x + ox_cup_f
                cy_lobe = y + oy_cup_f
                # Render extent: ~1.6 r so the crescent + body halo overlap
                rr = max(2, int(r * 1.8))
                yy0 = max(0, int(y - rr)); yy1 = min(ih, int(y + rr + 1))
                xx0 = max(0, int(x - rr)); xx1 = min(iw, int(x + rr + 1))
                if yy0 < yy1 and xx0 < xx1:
                    yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
                    # Distance from lobe centre (chloroplast cup bright pole)
                    d_lobe = np.sqrt(
                        (xx - cx_lobe) ** 2 + (yy - cy_lobe) ** 2
                    ).astype(np.float32)
                    # Distance from cell centre (basal pole — dim, no chl)
                    d_cell = np.sqrt(
                        (xx - x) ** 2 + (yy - y) ** 2
                    ).astype(np.float32)
                    # Lobe brightness: gaussian peaked at lobe centre,
                    # σ ~ 0.6 r so the crescent has visible width
                    sig_lobe = max(0.8, 0.6 * r)
                    lobe = brightness * 1.20 * np.exp(
                        -d_lobe ** 2 / (2 * sig_lobe ** 2)
                    )
                    # Cup masking: suppress signal on the basal-pole side
                    # by multiplying with a sigmoid that's bright on the
                    # lobe side and dim on the centre→opposite side.
                    # Project (xx-x, yy-y) onto unit lobe direction.
                    if cdx * cdx + cdy * cdy > 1e-6:
                        ux, uy = cdx, cdy
                        ulen = np.sqrt(ux * ux + uy * uy)
                        ux, uy = ux / ulen, uy / ulen
                        proj = ((xx - x) * ux + (yy - y) * uy) / max(1.0, r)
                        cup_mask = 0.40 + 0.60 / (1 + np.exp(-2.5 * proj))
                        lobe = lobe * cup_mask
                    # Cell-body soft halo (dim, symmetric — represents
                    # weak cytoplasm autofluorescence)
                    halo = brightness * 0.20 * np.exp(
                        -d_cell ** 2 / (2 * (r * 1.1) ** 2)
                    )
                    in_cell = d_cell < rr
                    acc[yy0:yy1, xx0:xx1][in_cell] += (lobe + halo)[in_cell]
            else:
                # Out of focus: smooth blur, lose the cup geometry
                blur_r = max(r + 1, int(r + sigma * mag * s * 0.6))
                self._add_circle(acc, x + int(ox_cup_f), y + int(oy_cup_f),
                                 blur_r, brightness * 0.55)

        vp_gon = self._world_to_internal(gonidia_world)
        for i in range(self.n_gonidia):
            x, y = int(vp_gon[i, 0]), int(vp_gon[i, 1])
            if x < -20 * s or x > iw + 20 * s or y < -20 * s or y > ih + 20 * s:
                continue

            opacity, sigma = self._cell_visibility(gonidia_world[i, 2])
            if opacity < 0.05:
                continue

            brightness = self.gonidia_brightness[i] * 250.0 * opacity
            r = max(2, int(self.gonidia_radius_px * mag * s))

            if sigma < 0.5:
                # Gonidia have larger chloroplast volume — render bright
                # core + soft halo
                self._add_circle(acc, x, y, r, brightness)
                self._add_circle(acc, x, y, max(r + 1, int(r * 1.4)),
                                 brightness * 0.4)
            else:
                blur_r = max(r + 1, int(r + sigma * mag * s * 0.5))
                self._add_circle(acc, x, y, blur_r, brightness * 0.5)

        # ── Juvenile colonies — each glows as its own chlorophyll-rich
        # nested sphere. Renders the diagnostic V. carteri "inner spheres"
        # signature visible at 10x.
        vp_juv = self._world_to_internal(self._juvenile_world)
        for i in range(self.n_juvenile):
            jx, jy = int(vp_juv[i, 0]), int(vp_juv[i, 1])
            jr_world = self._juvenile_radius[i]
            jr = max(2, int(jr_world * mag * s))
            if jx < -jr - 5 or jx >= iw + jr + 5 or \
               jy < -jr - 5 or jy >= ih + jr + 5:
                continue
            opacity, sigma = self._cell_visibility(self._juvenile_world[i, 2])
            if opacity < 0.05:
                continue

            yy0 = max(0, jy - jr - 2)
            yy1 = min(ih, jy + jr + 3)
            xx0 = max(0, jx - jr - 2)
            xx1 = min(iw, jx + jr + 3)
            if yy0 >= yy1 or xx0 >= xx1:
                continue
            yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
            dd = np.sqrt((xx - jx) ** 2 + (yy - jy) ** 2).astype(np.float32)
            j_in = dd < jr
            # Hollow-sphere chlorophyll integration: bright at rim
            # (longest tangential path through juvenile shell) + softer
            # centre (front+back caps stack)
            j_haze = self._juvenile_brightness[i] * 90.0 * opacity * (
                np.exp(-((dd - jr * 0.92) ** 2) / (2 * (max(1.0, jr * 0.18)) ** 2))
                + 0.45 * np.exp(-(dd ** 2) / (2 * (max(1.0, jr * 0.55)) ** 2))
            )
            acc[yy0:yy1, xx0:xx1][j_in] += j_haze[j_in]

        g = np.clip(acc, 0, 255).astype(np.uint8)
        img = np.zeros((ih, iw, 3), dtype=np.uint8)
        img[:, :, 1] = g
        return img

    def _render_gonidia(self, somatic_world, gonidia_world) -> np.ndarray:
        """Render ECM/pherophorin channel.

        Volvox carteri PhII:YFP labels:
          1) the boundaries of the ECM compartment surrounding each somatic
             cell (honeycomb pattern across the colony surface), AND
          2) the outer surface envelope of the entire organism (a bright
             ring around the whole colony).
        Reference: Heyde et al. 2020/2024 (PhII:YFP confocal microscopy).

        Float-accumulator + Gaussian-style blur to keep the channel bright
        and additive — the previous cv2-uint8-clamping path lost most of the
        signal at default exposure.
        """
        ih, iw = self._ivh, self._ivw
        s = self.internal_scale
        acc = np.zeros((ih, iw), dtype=np.float32)
        mag = self.current_objectiv / 10.0

        # ECM compartment radius — must be ~half the nearest-neighbour
        # spacing so adjacent compartments meet at a shared edge (true
        # honeycomb), not overlap into a smear. Previous code used the full
        # cell-area-equivalent radius which was identical to the NN spacing.
        nn_spacing = 2.0 * self.colony_radius / np.sqrt(max(1, self.n_somatic))
        compartment_r_world = nn_spacing * 0.55  # tiny overlap — soft seams

        # 1) Bright outer ECM envelope — thin ring at the colony surface.
        colony_vp = self._world_to_internal(self.colony_pos.reshape(1, 3))
        ccx, ccy = int(colony_vp[0, 0]), int(colony_vp[0, 1])
        r_colony = max(4, int(self.colony_radius * mag * s))
        env_t = max(2, int(2.0 * mag * s))  # envelope thickness in viewport px
        x0 = max(0, ccx - r_colony - env_t - 2)
        x1 = min(iw, ccx + r_colony + env_t + 2)
        y0 = max(0, ccy - r_colony - env_t - 2)
        y1 = min(ih, ccy + r_colony + env_t + 2)
        if x1 > x0 and y1 > y0:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d = np.sqrt((xx - ccx) ** 2 + (yy - ccy) ** 2).astype(np.float32)
            # Soft Gaussian-radial profile centered on r_colony for the
            # outer envelope (smooth ring instead of a hard annulus)
            env_sigma = max(1.5, env_t * 0.7)
            env_profile = np.exp(-((d - r_colony) ** 2) / (2 * env_sigma ** 2))
            acc[y0:y1, x0:x1] += 130.0 * env_profile

        # 2) Per-cell compartment honeycomb — annular ring drawn into the
        # float accumulator (bright at boundary, dim at center). Uses a
        # ring profile peaked at r_outer (the shared compartment edge)
        # so adjacent cells reinforce each other into a true polygonal
        # mesh instead of overlapping into a smear.
        vp_pos = self._world_to_internal(somatic_world)
        for i in range(self.n_somatic):
            x, y = int(vp_pos[i, 0]), int(vp_pos[i, 1])
            r_outer = max(2, int(compartment_r_world * mag * s))
            pad = r_outer + 2
            if x < -pad or x > iw + pad or y < -pad or y > ih + pad:
                continue
            opacity, sigma = self._cell_visibility(somatic_world[i, 2])
            if opacity < 0.05:
                continue

            base_val = 220.0 * opacity * self.somatic_brightness[i]

            # Bounding box on accumulator
            yy0 = max(0, y - r_outer); yy1 = min(ih, y + r_outer + 1)
            xx0 = max(0, x - r_outer); xx1 = min(iw, x + r_outer + 1)
            if yy0 >= yy1 or xx0 >= xx1:
                continue
            yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
            dd = np.sqrt((xx - x) ** 2 + (yy - y) ** 2).astype(np.float32)

            # Edge ring peaked AT r_outer (compartment boundary). Adjacent
            # cells share the same boundary radius, so two neighbours add
            # constructively at their shared edge → bright honeycomb seam.
            ring_sigma = max(0.7, r_outer * 0.18)
            edge = base_val * np.exp(-((dd - r_outer) ** 2)
                                     / (2 * ring_sigma ** 2))

            if sigma > 1.0:
                # Out of focus → broaden + dim
                edge = base_val * 0.45 * np.exp(
                    -((dd - r_outer) ** 2)
                    / (2 * (ring_sigma + sigma * mag * s * 0.4) ** 2)
                )
            acc[yy0:yy1, xx0:xx1] += edge

        # 3) Gonidia: ECM around each gonidium is also pherophorin-positive.
        # Render as a soft bright disk (developing ECM compartment).
        vp_gon = self._world_to_internal(gonidia_world)
        for i in range(self.n_gonidia):
            x, y = int(vp_gon[i, 0]), int(vp_gon[i, 1])
            if x < -20 * s or x > iw + 20 * s or y < -20 * s or y > ih + 20 * s:
                continue
            opacity, sigma = self._cell_visibility(gonidia_world[i, 2])
            if opacity < 0.05:
                continue
            r = max(2, int(self.gonidia_radius_px * mag * s))
            base_val = self.gonidia_brightness[i] * 200.0 * opacity
            yy0 = max(0, y - r); yy1 = min(ih, y + r + 1)
            xx0 = max(0, x - r); xx1 = min(iw, x + r + 1)
            if yy0 >= yy1 or xx0 >= xx1:
                continue
            yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
            dd = np.sqrt((xx - x) ** 2 + (yy - y) ** 2).astype(np.float32)
            disk = np.exp(-(dd ** 2) / (2 * (r * 0.55) ** 2))
            if sigma > 1.0:
                acc[yy0:yy1, xx0:xx1] += base_val * 0.45 * disk
            else:
                acc[yy0:yy1, xx0:xx1] += base_val * disk

        # 4) Juvenile colonies — each has its own pherophorin envelope
        # (developing daughter colony's ECM). Renders as bright nested
        # rings inside the parent: this is the key V. carteri PhII:YFP
        # signal pattern (Heyde et al. 2020 confocal microscopy).
        vp_juv = self._world_to_internal(self._juvenile_world)
        for i in range(self.n_juvenile):
            jx, jy = int(vp_juv[i, 0]), int(vp_juv[i, 1])
            jr_world = self._juvenile_radius[i]
            jr = max(2, int(jr_world * mag * s))
            if jx < -jr - 5 or jx >= iw + jr + 5 or \
               jy < -jr - 5 or jy >= ih + jr + 5:
                continue
            opacity, sigma = self._cell_visibility(self._juvenile_world[i, 2])
            if opacity < 0.05:
                continue

            yy0 = max(0, jy - jr - 2); yy1 = min(ih, jy + jr + 3)
            xx0 = max(0, jx - jr - 2); xx1 = min(iw, jx + jr + 3)
            if yy0 >= yy1 or xx0 >= xx1:
                continue
            yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
            dd = np.sqrt((xx - jx) ** 2 + (yy - jy) ** 2).astype(np.float32)
            ring_sigma = max(1.0, jr * 0.12)
            ring = (
                self._juvenile_brightness[i] * 110.0 * opacity *
                np.exp(-((dd - jr) ** 2) / (2 * ring_sigma ** 2))
            )
            acc[yy0:yy1, xx0:xx1] += ring

        g = np.clip(acc, 0, 255).astype(np.uint8)
        img = np.zeros((ih, iw, 3), dtype=np.uint8)
        img[:, :, 1] = g
        return img

    @staticmethod
    def _add_circle(acc: np.ndarray, cx: int, cy: int, r: int, val: float):
        """Add a filled circle to the float accumulator (additive)."""
        h, w = acc.shape
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        if y0 >= y1 or x0 >= x1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        acc[y0:y1, x0:x1][mask] += val

    def _render_brightfield(self, somatic_world, gonidia_world) -> np.ndarray:
        """Render brightfield with hollow-sphere optics.

        Volvox is a hollow sphere — optical thickness varies radially:
          - Rim (d ≈ R): tangential path through shell → DARKEST
          - Center (d ≈ 0): straight through front+back caps → lighter
        This creates the characteristic dark ring appearance.
        """
        ih, iw = self._ivh, self._ivw
        s = self.internal_scale
        bg_val = 200
        img = np.full((ih, iw, 3), bg_val, dtype=np.uint8)
        mag = self.current_objectiv / 10.0

        # --- Background floaters / debris (small dark out-of-focus specks
        # in the medium — every Volvox culture has stray cells, dust, and
        # daughter colonies adrift in the background).
        ox, oy = self.camera_offset
        vw, vh = self.viewport_width, self.viewport_height
        center_x = ox + vw / 2.0
        center_y = oy + vh / 2.0
        for idx, (fx, fy, fr, fdark) in enumerate(zip(
            self._floater_xy[:, 0], self._floater_xy[:, 1],
            self._floater_r, self._floater_dark,
        )):
            ix = int((fx - center_x) * mag * s + self._ivw / 2.0)
            iy = int((fy - center_y) * mag * s + self._ivh / 2.0)
            if ix < -10 or ix >= iw + 10 or iy < -10 or iy >= ih + 10:
                continue
            kind = int(self._floater_kind[idx])
            r_px = max(1, int(fr * mag * s))
            dark_val = int(bg_val * (1.0 - 0.25 * fdark))
            halo_val = int(bg_val + 15 * fdark)

            if kind == 0:
                # Speck / dust — anisotropic ellipse (debris isn't round)
                aspect = float(self._floater_aspect[idx])
                angle_deg = float(np.degrees(self._floater_angle[idx]))
                axes = (max(1, r_px), max(1, int(r_px / aspect)))
                cv2.ellipse(img, (ix, iy), axes, angle_deg, 0, 360,
                            (halo_val, halo_val, halo_val),
                            max(1, s), cv2.LINE_AA)
                cv2.ellipse(img, (ix, iy), axes, angle_deg, 0, 360,
                            (dark_val, dark_val, dark_val), -1, cv2.LINE_AA)
            elif kind == 1:
                # Small cluster of dust grains — multiple touching dots
                cluster_rng = np.random.default_rng(self.seed + 5000 + idx)
                for _ in range(4):
                    dx = int(cluster_rng.normal(0, max(1, r_px * 0.6)))
                    dy = int(cluster_rng.normal(0, max(1, r_px * 0.6)))
                    sub_r = max(1, int(r_px * cluster_rng.uniform(0.45, 0.85)))
                    sub_dark = int(bg_val * (1.0 - 0.25 *
                                              fdark * cluster_rng.uniform(0.7, 1.0)))
                    cv2.circle(img, (ix + dx, iy + dy), sub_r,
                               (sub_dark, sub_dark, sub_dark),
                               -1, cv2.LINE_AA)
            else:
                # Small drifting colony — out-of-focus thin ring
                # (heavy halo, faint dark interior)
                ring_r = max(2, r_px)
                ring_color = int(bg_val * (1.0 - 0.15 * fdark))
                cv2.circle(img, (ix, iy), ring_r + max(1, s),
                           (halo_val, halo_val, halo_val),
                           max(1, s), cv2.LINE_AA)
                cv2.circle(img, (ix, iy), ring_r,
                           (ring_color, ring_color, ring_color),
                           max(1, int(s * 0.5)), cv2.LINE_AA)
                # Faint internal speckle (juvenile somatic cells)
                colony_rng = np.random.default_rng(self.seed + 7000 + idx)
                for _ in range(5):
                    a = colony_rng.uniform(0, 2 * np.pi)
                    rr = colony_rng.uniform(0, ring_r * 0.85)
                    dx = int(rr * np.cos(a)); dy = int(rr * np.sin(a))
                    cv2.circle(img, (ix + dx, iy + dy), max(1, int(s * 0.5)),
                               (dark_val, dark_val, dark_val),
                               -1, cv2.LINE_AA)

        colony_vp = self._world_to_internal(self.colony_pos.reshape(1, 3))
        cx, cy = int(colony_vp[0, 0]), int(colony_vp[0, 1])
        r_colony = max(4, int(self.colony_radius * mag * s))

        # Shell thickness: ~8 world px (1 cell diameter + ECM)
        shell_t = max(3, int(8 * mag * s))
        r_inner = max(0, r_colony - shell_t)

        # Compute radial distance from colony center (clipped ROI for speed)
        x0 = max(0, cx - r_colony - 6 * s)
        x1 = min(iw, cx + r_colony + 6 * s)
        y0 = max(0, cy - r_colony - 6 * s)
        y1 = min(ih, cy + r_colony + 6 * s)
        if x1 <= x0 or y1 <= y0:
            return img

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.float32)

        # Optical path through hollow sphere shell
        R2 = float(r_colony ** 2)
        r2 = float(r_inner ** 2)
        thickness = np.zeros_like(dist)

        # Region: r_inner <= d < r_colony → shell intersection
        mask_shell = (dist < r_colony) & (dist >= r_inner)
        d2 = dist[mask_shell] ** 2
        thickness[mask_shell] = 2.0 * np.sqrt(np.maximum(0.0, R2 - d2))

        # Region: d < r_inner → two thin caps (front + back)
        mask_inner = dist < r_inner
        d2i = dist[mask_inner] ** 2
        thickness[mask_inner] = 2.0 * (
            np.sqrt(np.maximum(0.0, R2 - d2i))
            - np.sqrt(np.maximum(0.0, r2 - d2i))
        )

        # Normalize → 0-1 darkness
        t_max = thickness.max() if thickness.max() > 0 else 1.0
        darkness = thickness / t_max

        # Colony body: bg minus optical thickness, slight green tint
        colony_mask = dist < r_colony
        gray_base = bg_val - 50.0 * darkness  # 150-200 range
        roi = img[y0:y1, x0:x1]
        for c, tint in enumerate([-2, 3, -2]):  # slight green tint (R↓ G↑ B↓)
            ch = roi[:, :, c].astype(np.float32)
            ch[colony_mask] = gray_base[colony_mask] + tint
            roi[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)

        # ECM gel texture: faint noise inside colony
        tex_rng = np.random.default_rng(self.seed + 7777)
        tex = tex_rng.normal(0, 1.5, (y1 - y0, x1 - x0)).astype(np.float32)
        for c in range(3):
            ch = roi[:, :, c].astype(np.float32)
            ch[colony_mask] += tex[colony_mask]
            roi[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)

        # Phase contrast bright halo outside colony boundary
        halo_w = max(2, 3 * s)
        halo_mask = (dist >= r_colony) & (dist < r_colony + halo_w)
        for c in range(3):
            roi[:, :, c][halo_mask] = np.minimum(
                255, roi[:, :, c][halo_mask].astype(np.int16) + 40
            ).astype(np.uint8)

        # Dark boundary edge (matrix/medium interface)
        edge_mask = (dist >= r_colony - max(1, 2 * s)) & (dist < r_colony)
        for c in range(3):
            roi[:, :, c][edge_mask] = np.maximum(
                0, roi[:, :, c][edge_mask].astype(np.int16) - 25
            ).astype(np.uint8)

        # --- Individual somatic cells ---
        vp_pos = self._world_to_internal(somatic_world)
        # Eyespot offset world-px (tangent to local sphere). ~1µm in real
        # V. carteri = ~0.5× somatic cell radius offset from the cell's
        # geometric centre (Kreimer 2009 Photochem Photobiol Sci on
        # Chlamydomonas eyespot; Hoops 2006 Curr Top Dev Biol on Volvox).
        eyespot_world_off = self.somatic_radius_px * 0.5
        for i in range(self.n_somatic):
            x, y = int(vp_pos[i, 0]), int(vp_pos[i, 1])
            if x < -20 * s or x > iw + 20 * s or y < -20 * s or y > ih + 20 * s:
                continue
            opacity, sigma = self._cell_visibility(somatic_world[i, 2])
            if opacity < 0.1:
                continue

            r = max(1, int(self.somatic_radius_px * mag * s * 0.8))
            gray = max(70, int(150 - 80 * opacity))
            # Cell body (dark phase object)
            cv2.circle(img, (x, y), r, (gray, gray + 5, gray), -1, cv2.LINE_AA)
            # Phase halo around in-focus cells
            if opacity > 0.4 and r >= 2:
                halo_gray = min(235, gray + 55)
                cv2.circle(img, (x, y), r + max(1, s),
                           (halo_gray, halo_gray + 3, halo_gray),
                           max(1, s), cv2.LINE_AA)

            # Eyespot pigment — orange/red carotenoid speck on the anterior
            # side of the somatic cell. Closes a long-standing dead-code
            # path: `_has_eyespot` and `_eyespot_dir_world` were generated
            # and rotated per step but never rendered. Visible only on
            # cells whose eyespot tangent has a +Z component (eyespot
            # facing the camera; otherwise hidden behind the cell). The
            # carotenoid layer reads in BF as a small dark/coloured speck
            # offset from the cell body centre. Sub-cellular feature so
            # gated to ≥40× and resolvable cell radius.
            if (self._has_eyespot[i] and opacity > 0.55
                    and self._eyespot_dir_world[i, 2] >= -0.25
                    and r >= 2 and mag >= 2.0):
                edx = self._eyespot_dir_world[i, 0] * eyespot_world_off
                edy = self._eyespot_dir_world[i, 1] * eyespot_world_off
                ex = x + int(edx * mag * s)
                ey = y + int(edy * mag * s)
                # Eyespot radius ≈ 0.3-0.4× somatic cell radius
                er = max(1, int(self.somatic_radius_px * mag * s * 0.35))
                # Carotenoid pigment in BGR (cv2 order): low B/G with
                # moderate R, and dark overall — real phase-contrast
                # Volvox eyespots are distinctly darker than the
                # surrounding cell body because the carotenoid layer
                # is optically dense (Kreimer 2009 fig 3). Underlying
                # _finalize_output runs BGR→GRAY so the eyespot reads
                # as a darker speck on the anterior side of the cell;
                # variants that keep RGB output see the orange-red
                # tint preserved in the buffer.
                eye_dark = max(40, int(gray * 0.55))
                if 0 <= ex < iw and 0 <= ey < ih:
                    cv2.circle(img, (ex, ey), er,
                               (eye_dark - 10, eye_dark, eye_dark + 60),
                               -1, cv2.LINE_AA)

        # --- Gonidia (large reproductive cells) ---
        vp_gon = self._world_to_internal(gonidia_world)
        for i in range(self.n_gonidia):
            x, y = int(vp_gon[i, 0]), int(vp_gon[i, 1])
            if x < -20 * s or x > iw + 20 * s or y < -20 * s or y > ih + 20 * s:
                continue
            opacity, sigma = self._cell_visibility(gonidia_world[i, 2])
            if opacity < 0.1:
                continue

            r = max(2, int(self.gonidia_radius_px * mag * s * 0.8))
            gray = max(55, int(130 - 75 * opacity))
            # Gonidia body (larger, darker than somatic)
            cv2.circle(img, (x, y), r, (gray, gray + 4, gray), -1, cv2.LINE_AA)
            # Dark edge ring (thick cell wall)
            edge_gray = max(40, gray - 25)
            cv2.circle(img, (x, y), r,
                       (edge_gray, edge_gray + 2, edge_gray),
                       max(1, s), cv2.LINE_AA)
            # Lighter interior (shade-off)
            inner_r = max(1, r - max(2, 2 * s))
            inner_gray = min(180, gray + 20)
            cv2.circle(img, (x, y), inner_r,
                       (inner_gray, inner_gray + 4, inner_gray),
                       -1, cv2.LINE_AA)

        # --- Juvenile colonies (nested daughter spheres) ---
        # Mature V. carteri carries 8-16 juveniles inside, each a small
        # hollow sphere of its own. They appear as distinct nested rings
        # at 10x and are the diagnostic visual feature of the species.
        # Render as: bright phase halo + dark thin shell + speckled interior
        # (own somatic cells) + slightly darker centre.
        vp_juv = self._world_to_internal(self._juvenile_world)
        # Sort by Z so back juveniles render before front
        zorder = np.argsort(self._juvenile_world[:, 2])[::-1]
        for i in zorder:
            jx, jy = int(vp_juv[i, 0]), int(vp_juv[i, 1])
            jr_world = self._juvenile_radius[i]
            jr = max(2, int(jr_world * mag * s))
            if jx < -jr - 10 or jx >= iw + jr + 10 or \
               jy < -jr - 10 or jy >= ih + jr + 10:
                continue
            opacity, sigma = self._cell_visibility(self._juvenile_world[i, 2])
            if opacity < 0.08:
                continue

            # Hollow-sphere shading: dark rim + light interior
            yy0 = max(0, jy - jr - 2)
            yy1 = min(ih, jy + jr + 3)
            xx0 = max(0, jx - jr - 2)
            xx1 = min(iw, jx + jr + 3)
            if yy0 >= yy1 or xx0 >= xx1:
                continue
            yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
            dd = np.sqrt((xx - jx) ** 2 + (yy - jy) ** 2).astype(np.float32)
            j_in = dd < jr
            roi = img[yy0:yy1, xx0:xx1]
            # Subtract a darkening proportional to optical thickness through
            # juvenile shell so the rim is darker than centre — same hollow-
            # sphere optics as parent
            j_thick = np.zeros_like(dd)
            j_in_thick = dd < jr
            r2 = (jr * 0.85) ** 2
            in_shell = (dd < jr) & (dd >= jr * 0.85)
            j_thick[in_shell] = 2.0 * np.sqrt(np.maximum(0.0, jr ** 2 - dd[in_shell] ** 2))
            inner = dd < jr * 0.85
            j_thick[inner] = 2.0 * (
                np.sqrt(np.maximum(0.0, jr ** 2 - dd[inner] ** 2))
                - np.sqrt(np.maximum(0.0, r2 - dd[inner] ** 2))
            )
            t_max_j = j_thick.max() if j_thick.max() > 0 else 1.0
            j_dark = (j_thick / t_max_j) * (24.0 * opacity)
            for c in range(3):
                ch = roi[:, :, c].astype(np.float32)
                ch[j_in_thick] -= j_dark[j_in_thick]
                roi[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)

            # Sprinkle a few small dark dots inside (juvenile somatic cells)
            jrng = np.random.default_rng(self.seed + 1000 + int(i))
            n_inner = max(6, int(20 * (jr_world / self.colony_radius) * 6))
            for _ in range(n_inner):
                # Pick random position on juvenile surface, projected
                phi = jrng.uniform(0, 2 * np.pi)
                cos_t = jrng.uniform(-1, 1)
                sin_t = np.sqrt(max(0.0, 1.0 - cos_t * cos_t))
                px = jx + int(jr * 0.92 * sin_t * np.cos(phi))
                py = jy + int(jr * 0.92 * sin_t * np.sin(phi))
                if 0 <= px < iw and 0 <= py < ih:
                    pr = max(1, int(0.6 * mag * s))
                    pg = max(60, int(115 - 50 * opacity))
                    cv2.circle(img, (px, py), pr, (pg, pg + 3, pg),
                               -1, cv2.LINE_AA)

            # Bright phase halo just outside the juvenile (interface at
            # juvenile ECM / parent ECM)
            halo_w = max(1, int(s))
            j_halo = (dd >= jr) & (dd < jr + halo_w + 1)
            for c in range(3):
                ch = roi[:, :, c].astype(np.int16)
                ch[j_halo] = np.minimum(255, ch[j_halo] + int(18 * opacity))
                roi[:, :, c] = ch.astype(np.uint8)

        return img

    def _render_for_mode(self, mode):
        return self._render_frame()

    # ── SimBase template-method overrides ─────────────────────

    def _handle_mask(self, mask):
        """Cache SLM mask for phototaxis steering."""
        self._current_slm_mask = mask

    def _auto_step_tick(self):
        """Apply phototaxis response before the physics step."""
        if self._current_slm_mask is not None and np.any(self._current_slm_mask):
            self._apply_phototaxis(scale=1.0)
        super()._auto_step_tick()

    def _crop_fov(self, full):
        """No-op crop — Volvox renders directly at viewport resolution."""
        return cv2.resize(full, (self.viewport_width, self.viewport_height))

    def _apply_defocus(self, img):
        """No-op — Volvox handles per-cell depth visibility internally."""
        return img

    def get_ground_truth(self) -> dict:
        """Return current colony state for grading."""
        somatic_world, gonidia_world = self._get_world_positions()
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
