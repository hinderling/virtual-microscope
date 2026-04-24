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

        # Background floaters / debris colonies — small out-of-focus
        # specks scattered in the medium so the background isn't a
        # uniform grey card. Real Volvox cultures always have stray
        # cells, dust, and small daughter colonies adrift.
        n_floaters = 18
        self._floater_xy = self.rng.uniform(
            5.0, world_size - 5.0, (n_floaters, 2)
        )
        self._floater_r = self.rng.uniform(0.8, 2.6, n_floaters)
        self._floater_dark = self.rng.uniform(0.20, 0.65, n_floaters)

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
        """
        # Apply rotation around colony axis
        R = _rotation_matrix(self.colony_axis, self.rotation_angle)
        somatic_rotated = (R @ self._somatic_local.T).T
        gonidia_rotated = (R @ self._gonidia_local.T).T

        # Also rotate chloroplast / eyespot tangent vectors so they
        # co-rotate with the cells. Cached on self for renderers.
        self._chloro_dir_world = (R @ self._chloro_offset_local.T).T
        self._eyespot_dir_world = (R @ self._eyespot_offset_local.T).T

        # Translate to colony position
        somatic_world = somatic_rotated + self.colony_pos
        gonidia_world = gonidia_rotated + self.colony_pos

        return somatic_world, gonidia_world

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

            # Eccentric cup-shape: shift the bright lobe in the chloroplast
            # tangent direction. At low mag the offset collapses to subpixel
            # so cells still look like dots; at 40x/100x the cup asymmetry
            # becomes visible.
            offset_px = max(0.6, self.somatic_radius_px * mag * s * 0.55)
            cdx = self._chloro_dir_world[i, 0]
            cdy = self._chloro_dir_world[i, 1]
            ox_cup = int(cdx * offset_px)
            oy_cup = int(cdy * offset_px)

            if sigma < 0.5:
                # In-focus: bright crescent at the chloroplast lobe + dim
                # halo over the cell body
                self._add_circle(acc, x + ox_cup, y + oy_cup, r,
                                 brightness * 1.05)
                self._add_circle(acc, x, y, max(r + 1, int(r * 1.6)),
                                 brightness * 0.30)
            else:
                blur_r = max(r + 1, int(r + sigma * mag * s * 0.6))
                self._add_circle(acc, x + ox_cup, y + oy_cup, blur_r,
                                 brightness * 0.55)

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
        # float accumulator (bright at boundary, dim at center).
        vp_pos = self._world_to_internal(somatic_world)
        ring_inner_factor = 0.62
        for i in range(self.n_somatic):
            x, y = int(vp_pos[i, 0]), int(vp_pos[i, 1])
            r_outer = max(2, int(compartment_r_world * mag * s))
            pad = r_outer + 2
            if x < -pad or x > iw + pad or y < -pad or y > ih + pad:
                continue
            opacity, sigma = self._cell_visibility(somatic_world[i, 2])
            if opacity < 0.05:
                continue

            base_val = 165.0 * opacity * self.somatic_brightness[i]

            # Bounding box on accumulator
            yy0 = max(0, y - r_outer); yy1 = min(ih, y + r_outer + 1)
            xx0 = max(0, x - r_outer); xx1 = min(iw, x + r_outer + 1)
            if yy0 >= yy1 or xx0 >= xx1:
                continue
            yy, xx = np.ogrid[yy0:yy1, xx0:xx1]
            dd = np.sqrt((xx - x) ** 2 + (yy - y) ** 2).astype(np.float32)

            r_inner = r_outer * ring_inner_factor
            # Annular profile peaked at (r_inner+r_outer)/2 — like a soft
            # ring. Falls off with defocus blur.
            ring_sigma = max(1.0, (r_outer - r_inner) * 0.45)
            ring_center = 0.5 * (r_inner + r_outer)
            profile = np.exp(-((dd - ring_center) ** 2) / (2 * ring_sigma ** 2))

            if sigma > 1.0:
                # Out of focus → broaden + dim
                profile = np.exp(-((dd - ring_center) ** 2)
                                 / (2 * (ring_sigma + sigma * mag * s * 0.4) ** 2))
                acc[yy0:yy1, xx0:xx1] += base_val * 0.35 * profile
            else:
                acc[yy0:yy1, xx0:xx1] += base_val * profile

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
        for fx, fy, fr, fdark in zip(
            self._floater_xy[:, 0], self._floater_xy[:, 1],
            self._floater_r, self._floater_dark,
        ):
            ix = int((fx - center_x) * mag * s + self._ivw / 2.0)
            iy = int((fy - center_y) * mag * s + self._ivh / 2.0)
            if ix < -10 or ix >= iw + 10 or iy < -10 or iy >= ih + 10:
                continue
            r_px = max(1, int(fr * mag * s))
            # Defocus-haze: dark blob with soft edge (drawn as darker
            # filled circle on the bg, with a subtle halo)
            dark_val = int(bg_val * (1.0 - 0.25 * fdark))
            halo_val = int(bg_val + 15 * fdark)
            cv2.circle(img, (ix, iy), r_px + max(1, s),
                       (halo_val, halo_val, halo_val), max(1, s), cv2.LINE_AA)
            cv2.circle(img, (ix, iy), r_px,
                       (dark_val, dark_val, dark_val), -1, cv2.LINE_AA)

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
