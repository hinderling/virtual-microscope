"""
SpheroidSim — Photorealistic 3D multicellular tumor spheroid (MTS) backend.

Simulates a tightly packed 3D multicellular tumor spheroid with realistic
layered tumor physiology:
  - Proliferating outer shell: tightly packed cobblestone live cells, bright
    Calcein-AM esterase fluorescence, translucent in brightfield
  - Quiescent hypoxic mantle: metabolically dimmer live cells with occasional
    spontaneous apoptotic PI+ nuclei
  - Necrotic core: densely packed, optically opaque granular dark core in
    brightfield; crisp condensed punctate Propidium Iodide (PI+) dead nuclei
    with soft 3D widefield scatter glow

Channels (pure monochrome sCMOS sensor readout):
  - mode 0 (brightfield): Transmitted-light / phase-enhanced brightfield with
    Beer-Lambert radial optical thickness, 3D cobblestone peripheral cells,
    soft Becke rim halo, granular dark necrotic core, off-center Köhler
    vignetting, and tiny detached shed cells
  - mode 1 (Calcein-AM): Live-cell esterase fluorescence with individual
    3D-domed cobblestone cells, intercellular clefts, esterase heterogeneity,
    AM-ester diffusion gradient, and widefield 3D out-of-focus haze
  - mode 2 (propidium-iodide): Dead-cell nuclear fluorescence with individual
    crisp condensed punctate PI+ nuclei densely clustered in the necrotic core,
    soft core scatter glow, and sparse apoptotic PI+ puncta in the viable rim

Z-stack capability:
  - Genuine 3D optical sectioning as focal_plane sweeps from pole (-R) through
    the equatorial cross-section (0, maximum diameter + necrotic core) to the
    opposite pole (+R).
"""

from __future__ import annotations

import math
import numpy as np
import cv2

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast pyramid Gaussian blur of a float32 image; O(N) for any sigma."""
    if sigma <= 0.25:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << max(1, int(math.log2(sigma / 2.0)))
    while k > 1 and (w // k < 16 or h // k < 16):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    sw, sh = max(1, w // k), max(1, h // k)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class SpheroidSim(SimBase):
    """Photorealistic 3D multicellular tumor spheroid simulation with Z-stack."""

    continuous = True

    def __init__(
        self,
        radius: float = 80,
        n_cells: int = 2000,
        necrotic_fraction: float = 0.45,
        quiescent_fraction: float = 0.20,
        world_size: int = 512,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
        internal_scale: int = 1,
    ):
        """
        Parameters:
            radius: spheroid radius in world pixels (at 10x)
            n_cells: total number of 3D packed cells in the spheroid
            necrotic_fraction: fraction of radius that is necrotic core
            quiescent_fraction: fraction of radius for quiescent mantle
            world_size: full world size in pixels
            seed: random seed
            viewport_width: camera sensor width in pixels
            viewport_height: camera sensor height in pixels
            internal_scale: compatibility scaling factor
        """
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=1.0,
            auto_step=False,
            snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mCherry(587/610)", "GREEN"): 2,
            },
        )

        self._init_params = dict(
            radius=radius,
            n_cells=n_cells,
            necrotic_fraction=necrotic_fraction,
            quiescent_fraction=quiescent_fraction,
            world_size=world_size,
            seed=seed,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            internal_scale=internal_scale,
        )

        self.radius = float(radius)
        self.n_cells = int(n_cells)
        self.necrotic_fraction = float(necrotic_fraction)
        self.quiescent_fraction = float(quiescent_fraction)
        self._seed = int(seed)

        # Depth-of-field table per objective (µm / world-z units)
        self._dof_table = {10: 6.5, 20: 3.5, 40: 1.8, 100: 0.9}
        self._dof = self._dof_table[10]

        # Layer nominal radii
        self._necrotic_r = self.radius * self.necrotic_fraction
        self._quiescent_r = self.radius * (self.necrotic_fraction + self.quiescent_fraction)

        # Optical pipelines retained for SimBase photobleaching / AO / chromatic API compatibility
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.35,
                noise={"photon_scale": 8.0, "read_std": 1.6},
                vignette=0.09,
                rng_seed=self._seed + 500,
            ),
            1: OpticalPipeline(
                psf_sigma=0.6,
                noise={"photon_scale": 4.0, "read_std": 1.8},
                vignette=0.08,
                chromatic=chromatic_fl,
                rng_seed=self._seed + 501,
            ),
            2: OpticalPipeline(
                psf_sigma=0.55,
                noise={"photon_scale": 4.0, "read_std": 1.8},
                vignette=0.08,
                chromatic=chromatic_fl,
                rng_seed=self._seed + 502,
            ),
        }

        # Modular rig optics declarations (3D transmitted optics + FPbase Calcein/PI)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 156.0
        self._sample_fluorophores = [
            SampleFluorophore("calcein", 1, "Calcein"),
            SampleFluorophore("pi", 2, "PI"),
        ]

        # Growth dynamics (off by default)
        self._growth_enabled = False
        self._growth_rate = 0.0
        self._rim_thickness = 0.0
        self._initial_radius = self.radius
        self._new_cell_accum = 0.0

        # Drug response
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_killed = 0
        self._last_perfusion_label = None

        self._drug_profiles = {
            "cisplatin": {
                "prolif_kill_rate": 0.08,
                "quiesc_kill_rate": 0.01,
                "growth_inhibit": 0.95,
                "onset_rate": 0.12,
                "washout_rate": 0.06,
                "penetration_depth": 80.0,
            },
            "doxorubicin": {
                "prolif_kill_rate": 0.10,
                "quiesc_kill_rate": 0.04,
                "growth_inhibit": 0.90,
                "onset_rate": 0.15,
                "washout_rate": 0.08,
                "penetration_depth": 50.0,
            },
            "staurosporine": {
                "prolif_kill_rate": 0.15,
                "quiesc_kill_rate": 0.10,
                "growth_inhibit": 1.0,
                "onset_rate": 0.20,
                "washout_rate": 0.04,
                "penetration_depth": 120.0,
            },
        }

        # Dye penetration depths (world px)
        self._calcein_penetration = 28.0
        self._pi_viable_penetration = 16.0
        self._pi_necrotic_diffusion = 85.0

        self._rng = np.random.default_rng(self._seed)
        self._noise_rng = np.random.default_rng(self._seed + 13371)

        # 3D organic shape harmonics (lumpy outer surface & irregular necrotic core)
        rng_shape = np.random.default_rng(self._seed + 9999)
        self._surf_dirs = self._random_unit_vectors(rng_shape, 10)
        self._surf_freqs = rng_shape.uniform(1.6, 3.4, 10).astype(np.float32)
        self._surf_phases = rng_shape.uniform(0.0, 2.0 * np.pi, 10).astype(np.float32)
        raw_w = rng_shape.normal(0.0, 1.0, 10).astype(np.float32)
        self._surf_weights = (0.064 * raw_w / (np.linalg.norm(raw_w) + 1e-6)).astype(np.float32)

        self._core_dirs = self._random_unit_vectors(rng_shape, 8)
        self._core_freqs = rng_shape.uniform(1.4, 2.9, 8).astype(np.float32)
        self._core_phases = rng_shape.uniform(0.0, 2.0 * np.pi, 8).astype(np.float32)
        raw_cw = rng_shape.normal(0.0, 1.0, 8).astype(np.float32)
        self._core_weights = (0.155 * raw_cw / (np.linalg.norm(raw_cw) + 1e-6)).astype(np.float32)

        # 3D specimen orientation (SO(3) rotation in radians) & volumetric 3D mode
        self._rot_yaw = 0.0
        self._rot_pitch = 0.0
        self._rot_roll = 0.0
        self._volumetric_3d = False
        self._rot_cache_key = None
        self._rot_cache = None
        self._vol_geom_cache: dict[tuple, dict] = {}

        # Legacy 2D angular edge attributes (kept for any external inspection)
        n_modes = 24
        self._edge_phases = rng_shape.uniform(0, 2 * np.pi, n_modes)
        self._edge_amps = rng_shape.normal(0, 1.0, n_modes) / (1 + np.arange(n_modes))
        self._edge_freqs = np.arange(1, n_modes + 1)

        # Preallocated noise pool, world-locked texture tiles, caches
        self._init_textures_and_caches()
        self._geom_version = 0

        # Build packed 3D multicellular spheroid + shed cells
        self._generate_cells()
        self._max_radius = float(min(self.width, self.height) * 0.42)
        self._max_cells = max(4000, int(len(self._cell_x) * 2.5))

    # ── Static helper generators & caches ────────────────────────────────

    @staticmethod
    def _random_unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
        v = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.maximum(norms, 1e-6)

    def _init_textures_and_caches(self):
        """Build cached seamless cellular/debris textures and sCMOS noise pool."""
        tex_rng = np.random.default_rng(self._seed + 7777)

        # Seamless 512x512 fine cytoplasmic organelle texture (mean 0, std ~1)
        from scipy.ndimage import gaussian_filter

        raw_fine = tex_rng.standard_normal((512, 512)).astype(np.float32)
        fine = gaussian_filter(raw_fine, sigma=0.95, mode="wrap")
        fine /= max(float(fine.std()), 1e-4)
        self._fine_tex = fine

        # Seamless 512x512 multi-scale granular necrotic debris texture (mean 0, std ~1)
        raw_c1 = tex_rng.standard_normal((512, 512)).astype(np.float32)
        c1 = gaussian_filter(raw_c1, sigma=2.4, mode="wrap")
        c1 /= max(float(c1.std()), 1e-4)
        raw_c2 = tex_rng.standard_normal((512, 512)).astype(np.float32)
        c2 = gaussian_filter(raw_c2, sigma=0.85, mode="wrap")
        c2 /= max(float(c2.std()), 1e-4)
        coarse = 0.65 * c1 + 0.35 * c2
        coarse /= max(float(coarse.std()), 1e-4)
        self._coarse_tex = coarse

        # Fast stochastic noise pool (640x640 standard normal)
        self._noise_pool = self._noise_rng.standard_normal((640, 640)).astype(np.float32)

        # Fixed camera hot pixels cache & vignette cache
        self._hot_pixel_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._vignette_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._cobble_cache: dict[tuple, dict] = {}
        self._vol_geom_cache = {}
        self._rot_cache_key = None
        self._rot_cache = None
        self._coord_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    # ── 3D SO(3) Orientation & Volumetric 3D View API ────────────────────

    @property
    def rot_yaw(self) -> float:
        """3D specimen yaw rotation around the vertical Y axis (radians)."""
        return self._rot_yaw

    @rot_yaw.setter
    def rot_yaw(self, value: float):
        val = float(value)
        if val != self._rot_yaw:
            self._rot_yaw = val
            self._invalidate_rotation_cache()

    @property
    def rot_pitch(self) -> float:
        """3D specimen pitch rotation around the horizontal X axis (radians)."""
        return self._rot_pitch

    @rot_pitch.setter
    def rot_pitch(self, value: float):
        val = float(value)
        if val != self._rot_pitch:
            self._rot_pitch = val
            self._invalidate_rotation_cache()

    @property
    def rot_roll(self) -> float:
        """3D specimen roll rotation around the optical Z axis (radians)."""
        return self._rot_roll

    @rot_roll.setter
    def rot_roll(self, value: float):
        val = float(value)
        if val != self._rot_roll:
            self._rot_roll = val
            self._invalidate_rotation_cache()

    @property
    def volumetric_3d(self) -> bool:
        """If True, render extended-depth 3D volumetric view instead of thin Z-slice."""
        return self._volumetric_3d

    @volumetric_3d.setter
    def volumetric_3d(self, enabled: bool):
        self._volumetric_3d = bool(enabled)

    def _invalidate_rotation_cache(self):
        self._rot_cache_key = None
        self._rot_cache = None

    def set_rotation(
        self,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        degrees: bool = False,
    ) -> None:
        """Set 3D specimen orientation in SO(3) (yaw around Y, pitch around X, roll around Z)."""
        if degrees:
            yaw = math.radians(float(yaw))
            pitch = math.radians(float(pitch))
            roll = math.radians(float(roll))
        else:
            yaw = float(yaw)
            pitch = float(pitch)
            roll = float(roll)
        if yaw != self._rot_yaw or pitch != self._rot_pitch or roll != self._rot_roll:
            self._rot_yaw = yaw
            self._rot_pitch = pitch
            self._rot_roll = roll
            self._invalidate_rotation_cache()

    def rotate(
        self,
        dyaw: float = 0.0,
        dpitch: float = 0.0,
        droll: float = 0.0,
        degrees: bool = False,
    ) -> None:
        """Increment 3D specimen orientation smoothly."""
        if degrees:
            dyaw = math.radians(float(dyaw))
            dpitch = math.radians(float(dpitch))
            droll = math.radians(float(droll))
        self.set_rotation(
            self._rot_yaw + float(dyaw),
            self._rot_pitch + float(dpitch),
            self._rot_roll + float(droll),
            degrees=False,
        )

    def set_volumetric_3d(self, enabled: bool = True) -> None:
        """Enable or disable full-3D volumetric rendering mode."""
        self._volumetric_3d = bool(enabled)

    def _rotation_matrix(self) -> np.ndarray | None:
        """Return 3x3 float32 SO(3) rotation matrix R = Rz(roll) @ Rx(pitch) @ Ry(yaw),
        or None when at the canonical zero-rotation orientation."""
        yaw, pitch, roll = self._rot_yaw, self._rot_pitch, self._rot_roll
        if abs(yaw) < 1e-7 and abs(pitch) < 1e-7 and abs(roll) < 1e-7:
            return None
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        return (rz @ rx @ ry).astype(np.float32)

    def _get_view_coords(self) -> tuple:
        """Return (cell_x, cell_y, cell_z, nuc_dx, nuc_dy, nuc_dz, shed_x, shed_y, shed_z, R_mat)
        in the current rotated 3D specimen view frame (cached; zero-copy at canonical angle)."""
        R = self._rotation_matrix()
        if R is None:
            return (
                self._cell_x,
                self._cell_y,
                self._cell_z,
                self._nuc_dx,
                self._nuc_dy,
                self._nuc_dz,
                self._shed_x,
                self._shed_y,
                self._shed_z,
                None,
            )

        key = (
            self._geom_version,
            round(self._rot_yaw, 6),
            round(self._rot_pitch, 6),
            round(self._rot_roll, 6),
        )
        if self._rot_cache_key == key and self._rot_cache is not None:
            return self._rot_cache

        rt = R.T
        cx0 = np.float32(self._cx)
        cy0 = np.float32(self._cy)

        # Rotate cell coordinates around spheroid center (_cx, _cy, 0)
        dx = self._cell_x - cx0
        dy = self._cell_y - cy0
        dz = self._cell_z
        rx = dx * rt[0, 0] + dy * rt[1, 0] + dz * rt[2, 0] + cx0
        ry = dx * rt[0, 1] + dy * rt[1, 1] + dz * rt[2, 1] + cy0
        rz = dx * rt[0, 2] + dy * rt[1, 2] + dz * rt[2, 2]

        # Rotate nuclear offsets
        ndx = self._nuc_dx * rt[0, 0] + self._nuc_dy * rt[1, 0] + self._nuc_dz * rt[2, 0]
        ndy = self._nuc_dx * rt[0, 1] + self._nuc_dy * rt[1, 1] + self._nuc_dz * rt[2, 1]
        ndz = self._nuc_dx * rt[0, 2] + self._nuc_dy * rt[1, 2] + self._nuc_dz * rt[2, 2]

        # Rotate detached shed cells so they orbit around the spheroid in 3D
        sdx = self._shed_x - cx0
        sdy = self._shed_y - cy0
        sdz = self._shed_z
        sx = sdx * rt[0, 0] + sdy * rt[1, 0] + sdz * rt[2, 0] + cx0
        sy = sdx * rt[0, 1] + sdy * rt[1, 1] + sdz * rt[2, 1] + cy0
        sz = sdx * rt[0, 2] + sdy * rt[1, 2] + sdz * rt[2, 2]

        res = (rx, ry, rz, ndx, ndy, ndz, sx, sy, sz, R)
        self._rot_cache_key = key
        self._rot_cache = res
        return res

    def _shape_mod_3d(
        self,
        ux: np.ndarray,
        uy: np.ndarray,
        uz: np.ndarray,
        is_core: bool = False,
        rot_mat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Smooth 3D directional harmonic perturbation around a unit sphere."""
        dirs = self._core_dirs if is_core else self._surf_dirs
        if rot_mat is not None:
            dirs = dirs @ rot_mat.T
        freqs = self._core_freqs if is_core else self._surf_freqs
        phases = self._core_phases if is_core else self._surf_phases
        weights = self._core_weights if is_core else self._surf_weights

        out = np.zeros_like(ux, dtype=np.float32)
        for k in range(len(weights)):
            proj = ux * dirs[k, 0] + uy * dirs[k, 1] + uz * dirs[k, 2]
            out += weights[k] * np.cos(freqs[k] * proj + phases[k])
        return out

    def _surface_distortion(self, theta):
        """Legacy 2D angular surface modulation helper."""
        theta_arr = np.asarray(theta, dtype=np.float32)
        flat = theta_arr.reshape(-1)
        phase_matrix = np.outer(self._edge_freqs, flat) + self._edge_phases[:, None]
        delta = (self._edge_amps[:, None] * np.cos(phase_matrix)).sum(axis=0)
        return 0.03 * self.radius * delta.reshape(theta_arr.shape)

    # ── 3D Packed Multicellular Spheroid Generation ──────────────────────

    def _generate_cells(self):
        """Generate a jittered 3D close-packed (HCP) multicellular spheroid."""
        rng = self._rng

        self._cx = self.width * 0.5
        self._cy = self.height * 0.5
        self._cz = 0.0

        # Compute HCP lattice spacing `a` so the perturbed sphere holds ~n_cells.
        # HCP site volume = a^3 / sqrt(2).
        sphere_vol = (4.0 / 3.0) * math.pi * (self.radius ** 3)
        target_n = max(16, int(self.n_cells))
        base_a = (sphere_vol * math.sqrt(2.0) / (target_n * 1.06)) ** (1.0 / 3.0)
        self._cell_spacing = float(base_a)

        # Build HCP lattice covering [-1.15*R, +1.15*R]^3
        a = base_a
        dy_step = a * math.sqrt(3.0) * 0.5
        dz_step = a * math.sqrt(2.0 / 3.0)
        bound = self.radius * 1.14

        nx = int(math.ceil(bound / a)) + 1
        ny = int(math.ceil(bound / dy_step)) + 1
        nz = int(math.ceil(bound / dz_step)) + 1

        ix = np.arange(-nx, nx + 1, dtype=np.float32)
        iy = np.arange(-ny, ny + 1, dtype=np.float32)
        iz = np.arange(-nz, nz + 1, dtype=np.float32)

        gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
        # HCP layer offsets
        layer_odd = (np.abs(gz.astype(np.int32)) % 2).astype(np.float32)
        row_odd = (np.abs(gy.astype(np.int32)) % 2).astype(np.float32)

        px = (gx + 0.5 * row_odd + 0.5 * layer_odd) * a
        py = (gy + (1.0 / 3.0) * layer_odd) * dy_step
        pz = gz * dz_step

        # Random 3D rotation of the lattice so no axis aligns with screen X/Y/Z
        rot_m = rng.normal(0.0, 1.0, size=(3, 3))
        q, _ = np.linalg.qr(rot_m)
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        q = q.astype(np.float32)

        pts = np.stack([px.ravel(), py.ravel(), pz.ravel()], axis=1)
        pts = pts @ q.T

        # Organic positional jitter (breaks crystal symmetry, preserves packing)
        jitter = rng.normal(0.0, 0.175 * a, size=pts.shape).astype(np.float32)
        j_norm = np.linalg.norm(jitter, axis=1, keepdims=True)
        jitter *= np.minimum(1.0, (0.31 * a) / np.maximum(j_norm, 1e-6))
        pts += jitter

        # Filter to organically perturbed 3D spheroid volume
        r_raw = np.linalg.norm(pts, axis=1)
        inv_r = 1.0 / np.maximum(r_raw, 1e-5)
        ux = pts[:, 0] * inv_r
        uy = pts[:, 1] * inv_r
        uz = pts[:, 2] * inv_r
        r_surf = self.radius * (1.0 + self._shape_mod_3d(ux, uy, uz, is_core=False))
        # Pull outer-layer centers slightly inside so rounded cell domes form the rim
        cell_margin = 0.25 * a
        norm_r = r_raw / np.maximum(r_surf - cell_margin, 1.0)
        inside = norm_r <= 1.0
        pts = pts[inside]
        r_raw = r_raw[inside]
        norm_r = norm_r[inside]

        # Adjust cleanly to exact requested n_cells (preferring to keep outer surface intact)
        if len(pts) > target_n:
            n_drop = len(pts) - target_n
            # Drop slightly preferentially from interior so the cobblestone surface stays tight
            weights = np.where(norm_r < 0.86, 1.0, 0.12)
            probs = weights / weights.sum()
            drop_idx = rng.choice(len(pts), size=n_drop, replace=False, p=probs)
            keep_mask = np.ones(len(pts), dtype=bool)
            keep_mask[drop_idx] = False
            pts = pts[keep_mask]
        elif len(pts) < target_n:
            need = target_n - len(pts)
            extras = []
            while len(extras) < need:
                batch = rng.uniform(-self.radius, self.radius, size=(need * 4, 3)).astype(np.float32)
                br = np.linalg.norm(batch, axis=1)
                binv = 1.0 / np.maximum(br, 1e-5)
                bsurf = self.radius * (
                    1.0 + self._shape_mod_3d(batch[:, 0] * binv, batch[:, 1] * binv, batch[:, 2] * binv)
                )
                valid = batch[br < bsurf - cell_margin]
                extras.extend(valid[: need - len(extras)])
            pts = np.vstack([pts, np.asarray(extras[:need], dtype=np.float32)])

        self.n_cells = len(pts)
        self._cell_x = (pts[:, 0] + self._cx).astype(np.float32)
        self._cell_y = (pts[:, 1] + self._cy).astype(np.float32)
        self._cell_z = pts[:, 2].astype(np.float32)

        self._cell_dist = np.sqrt(
            (self._cell_x - self._cx) ** 2
            + (self._cell_y - self._cy) ** 2
            + self._cell_z ** 2
        ).astype(np.float32)

        # Organic per-cell morphology
        # Cell radius ~0.58 * spacing; cobblestone splatting expands smoothly to fill 100% of tissue
        self._cell_radius = (
            a * rng.uniform(0.54, 0.66, self.n_cells)
        ).astype(np.float32)
        self._cell_aspect = rng.uniform(0.84, 1.0, self.n_cells).astype(np.float32)
        self._cell_angle = rng.uniform(0.0, np.pi, self.n_cells).astype(np.float32)
        self._cell_cos = np.cos(-self._cell_angle).astype(np.float32)
        self._cell_sin = np.sin(-self._cell_angle).astype(np.float32)
        self._cell_gain = np.clip(
            rng.lognormal(0.0, 0.23, self.n_cells), 0.52, 1.55
        ).astype(np.float32)
        self._cell_bf_tone = rng.uniform(0.86, 1.14, self.n_cells).astype(np.float32)
        self._cell_maturation = np.ones(self.n_cells, dtype=np.float32)

        # Condensed nuclear geometry inside each cell (compact crisp PI+ puncta)
        nuc_off = self._cell_radius * 0.22
        self._nuc_dx = (rng.uniform(-1.0, 1.0, self.n_cells) * nuc_off).astype(np.float32)
        self._nuc_dy = (rng.uniform(-1.0, 1.0, self.n_cells) * nuc_off).astype(np.float32)
        self._nuc_dz = (rng.uniform(-0.6, 0.6, self.n_cells) * nuc_off).astype(np.float32)
        self._nuc_radius = np.clip(
            self._cell_radius * rng.uniform(0.34, 0.48, self.n_cells), 1.65, 3.35
        ).astype(np.float32)
        self._nuc_aspect = rng.uniform(0.76, 1.0, self.n_cells).astype(np.float32)
        self._nuc_angle = rng.uniform(0.0, np.pi, self.n_cells).astype(np.float32)
        self._nuc_cos = np.cos(-self._nuc_angle).astype(np.float32)
        self._nuc_sin = np.sin(-self._nuc_angle).astype(np.float32)

        # Organic perturbed necrotic/quiescent classification
        inv_d = 1.0 / np.maximum(self._cell_dist, 1e-5)
        c_ux = (self._cell_x - self._cx) * inv_d
        c_uy = (self._cell_y - self._cy) * inv_d
        c_uz = self._cell_z * inv_d
        core_mod = self._shape_mod_3d(c_ux, c_uy, c_uz, is_core=True)
        surf_mod = self._shape_mod_3d(c_ux, c_uy, c_uz, is_core=False)
        # Cell-level stochastic border jitter so the necrotic edge is biologically jagged
        self._cell_core_jitter = rng.normal(0.0, 0.095, self.n_cells).astype(np.float32)
        self._cell_core_scale = (1.0 + core_mod + self._cell_core_jitter).astype(np.float32)
        self._cell_surf_scale = (1.0 + surf_mod).astype(np.float32)

        local_nec_r = np.maximum(0.0, self._necrotic_r * self._cell_core_scale)
        local_qui_r = np.maximum(local_nec_r, self._quiescent_r * (1.0 + 0.55 * core_mod))

        self._is_necrotic = self._cell_dist < local_nec_r
        self._is_quiescent = (self._cell_dist >= local_nec_r) & (self._cell_dist < local_qui_r)
        self._is_proliferating = self._cell_dist >= local_qui_r

        # Spontaneous apoptosis in viable layers (sparse crisp PI+ nuclei in outer shell)
        self._is_apoptotic = (
            (self._is_quiescent & (rng.random(self.n_cells) < 0.055))
            | (self._is_proliferating & (rng.random(self.n_cells) < 0.022))
        )

        # Target & live fluorescence intensities (smoothly interpolated during dynamics)
        self._calcein = np.zeros(self.n_cells, dtype=np.float32)
        self._pi = np.zeros(self.n_cells, dtype=np.float32)
        self._gfp = np.zeros(self.n_cells, dtype=np.float32)

        # Calcein-AM: bright proliferating rim, dimmer hypoxic quiescent mantle, off in dead/apoptotic
        live_prolif = self._is_proliferating & ~self._is_apoptotic
        live_quiesc = self._is_quiescent & ~self._is_apoptotic

        rel_viable = np.clip(
            (self._cell_dist - local_nec_r) / np.maximum(self.radius * self._cell_surf_scale - local_nec_r, 1.0),
            0.0,
            1.0,
        )
        self._calcein[live_prolif] = (
            (172.0 + 62.0 * rel_viable[live_prolif]) * self._cell_gain[live_prolif]
        ).clip(90.0, 255.0)
        self._calcein[live_quiesc] = (
            (72.0 + 102.0 * rel_viable[live_quiesc]) * self._cell_gain[live_quiesc]
        ).clip(35.0, 205.0)
        # Apoptotic cells retain faint residual calcein or go dark; necrotic cells are dark
        self._calcein[self._is_necrotic] = 0.0
        if self._is_apoptotic.any():
            self._calcein[self._is_apoptotic] = rng.uniform(0.0, 32.0, int(self._is_apoptotic.sum())).astype(np.float32)

        # PI: bright crisp condensed nuclei in necrotic core + sparse bright apoptotic nuclei in shell
        self._pi[self._is_necrotic] = rng.uniform(165.0, 255.0, int(self._is_necrotic.sum())).astype(np.float32)
        if self._is_apoptotic.any():
            self._pi[self._is_apoptotic] = rng.uniform(
                185.0, 255.0, int(self._is_apoptotic.sum())
            ).astype(np.float32)

        # Target arrays for smooth high-FPS state transitions
        self._calcein_target = self._calcein.copy()
        self._pi_target = self._pi.copy()

        # GFP expression (retained for API compatibility)
        norm_dist = np.clip(self._cell_dist / max(self.radius, 1.0), 0.0, 1.0)
        self._gfp = (200.0 * norm_dist + rng.normal(0.0, 15.0, self.n_cells)).clip(0.0, 255.0).astype(np.float32)
        self._gfp[self._is_necrotic] = rng.uniform(0.0, 15.0, int(self._is_necrotic.sum())).astype(np.float32)

        # Generate 4 tiny detached/shed single rounded cells drifting outside the spheroid rim
        n_shed = int(rng.integers(3, 6))
        shed_angles = rng.uniform(0.0, 2.0 * np.pi, n_shed)
        # Spread shed cells around distinct angles
        shed_angles = np.sort(shed_angles)
        for k in range(1, n_shed):
            if shed_angles[k] - shed_angles[k - 1] < 0.7:
                shed_angles[k] = shed_angles[k - 1] + 0.7
        shed_dists = self.radius * rng.uniform(1.09, 1.36, n_shed)
        self._shed_x = (self._cx + shed_dists * np.cos(shed_angles)).astype(np.float32)
        self._shed_y = (self._cy + shed_dists * np.sin(shed_angles)).astype(np.float32)
        # Put 2-3 close to equator (crisp in focus), 1-2 mildly out of focus
        shed_z = rng.uniform(-0.18, 0.18, n_shed) * self.radius
        if n_shed >= 2:
            shed_z[0] = rng.uniform(-2.5, 2.5)
            shed_z[1] = rng.uniform(-3.5, 3.5)
        self._shed_z = shed_z.astype(np.float32)
        self._shed_r = rng.uniform(3.2, 4.7, n_shed).astype(np.float32)
        self._shed_pi = np.where(rng.random(n_shed) < 0.55, rng.uniform(110.0, 185.0, n_shed), 0.0).astype(np.float32)
        self._shed_drift_vx = rng.uniform(-0.12, 0.12, n_shed).astype(np.float32)
        self._shed_drift_vy = rng.uniform(-0.12, 0.12, n_shed).astype(np.float32)

        self._geom_version += 1
        self._cobble_cache.clear()

    # ── Viewport & world-coordinate helpers ──────────────────────────────

    def _viewport_world_bounds(self) -> tuple[float, float, float, float]:
        """Return (x0, y0, fov_world, scale_px_per_world) with exact XY pan."""
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        out_w = float(self.viewport_width)
        scale = out_w / fov_world
        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height * 0.5
        half = fov_world * 0.5
        return cx_world - half, cy_world - half, fov_world, scale

    def _world_grid_xy(self, x0: float, y0: float, scale: float, out_h: int, out_w: int):
        """Return 1D world coordinate vectors (wx, wy) for viewport pixels."""
        key = (out_h, out_w)
        base = self._coord_cache.get(key)
        if base is None:
            px = np.arange(out_w, dtype=np.float32)
            py = np.arange(out_h, dtype=np.float32)
            self._coord_cache[key] = (px, py)
            base = (px, py)
        px, py = base
        inv_s = np.float32(1.0 / scale)
        wx = np.float32(x0) + px * inv_s
        wy = np.float32(y0) + py * inv_s
        return wx, wy

    def _sample_world_texture(self, tile: np.ndarray, x0: float, y0: float,
                              scale: float, out_h: int, out_w: int,
                              tex_scale: float = 1.0) -> np.ndarray:
        """World-locked seamless texture sampling via fast affine warp (~0.25 ms)."""
        s = float(tex_scale) / float(scale)
        tx = (x0 * float(tex_scale)) % tile.shape[1]
        ty = (y0 * float(tex_scale)) % tile.shape[0]
        # warpAffine with WARP_INVERSE_MAP maps dst(u, v) -> src(s*u + tx, s*v + ty)
        M = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
        return cv2.warpAffine(
            tile,
            M,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_WRAP,
        )

    # ── Physical penetration & depth attenuation helpers ─────────────────

    def _calcein_penetration_factor(self) -> np.ndarray:
        """Per-cell Calcein-AM loading attenuation from outer surface inward."""
        local_r = self.radius * self._cell_surf_scale
        depth = np.clip(local_r - self._cell_dist, 0.0, None)
        return np.exp(-depth / self._calcein_penetration).astype(np.float32)

    def _pi_loading(self) -> np.ndarray:
        """Per-cell PI penetration weighting."""
        local_r = self.radius * self._cell_surf_scale
        depth = np.clip(local_r - self._cell_dist, 0.0, None)
        nec = np.exp(-depth / self._pi_necrotic_diffusion)
        viable = np.exp(-depth / self._pi_viable_penetration)
        return np.where(self._is_necrotic, nec, np.maximum(0.55, viable)).astype(np.float32)

    def _depth_attenuation(self, cell_z: np.ndarray | None = None) -> np.ndarray:
        """Gentle optical depth attenuation from coverslip (-R) to far side (+R)."""
        R = max(self.radius, 1.0)
        cz = self._cell_z if cell_z is None else cell_z
        depth_frac = np.clip((cz + R) / (2.0 * R), 0.0, 1.0)
        return (1.0 - 0.32 * depth_frac).astype(np.float32)

    # ── Fast 3D Cobblestone Dome-Elevation Splatting (shared BF + Calcein) ─

    def _get_cobblestone_geometry(
        self,
        x0: float,
        y0: float,
        fov_world: float,
        scale: float,
        out_h: int,
        out_w: int,
        z0: float,
    ) -> dict:
        """Compute (or fetch cached) 3D cobblestone dome-elevation buffers.

        Returns a dict containing:
            h1:      highest cell dome height at each pixel (float32, 0..1)
            h2:      second-highest dome height (float32, 0..1); h1 - h2 gives exact intercellular clefts!
            cid:     winning cell index per pixel (int32, -1 outside cells)
            nuc_d2:  normalized distance^2 to winning cell's nucleus center (float32)
            sub_h:   soft blurred sub-surface cell layer for 3D depth perception (float32)
        """
        key = (
            round(x0, 2),
            round(y0, 2),
            round(fov_world, 2),
            round(z0, 2),
            out_w,
            out_h,
            self._geom_version,
            round(self._rot_yaw, 5),
            round(self._rot_pitch, 5),
            round(self._rot_roll, 5),
        )
        cached = self._cobble_cache.get(key)
        if cached is not None:
            return cached

        cell_x, cell_y, cell_z, nuc_dx, nuc_dy, _, _, _, _, _ = self._get_view_coords()

        h1 = np.zeros((out_h, out_w), dtype=np.float32)
        h2 = np.zeros((out_h, out_w), dtype=np.float32)
        cid = np.full((out_h, out_w), -1, dtype=np.int32)
        nuc_d2 = np.full((out_h, out_w), 4.0, dtype=np.float32)
        sub_h = np.zeros((out_h, out_w), dtype=np.float32)

        half_dof = float(self._dof) * 0.5
        # Smooth continuous Gaussian Z-axial PSF weighting eliminates all discrete Z-popping
        dz = np.abs(cell_z - np.float32(z0))
        r_cell = self._cell_radius * self._cell_maturation
        r_fill = r_cell * np.float32(1.24)
        z_psf = np.maximum(r_cell * np.float32(0.95) + np.float32(half_dof * 0.65), np.float32(3.5))
        z_gauss_all = np.exp(-np.float32(0.5) * (dz / z_psf) ** 2)

        margin = float(r_fill.max() if len(r_fill) else 10.0) * 1.2 + 2.0
        in_xy = (
            (cell_x >= x0 - margin)
            & (cell_x <= x0 + fov_world + margin)
            & (cell_y >= y0 - margin)
            & (cell_y <= y0 + fov_world + margin)
        )

        # 1) Smoothly weighted cobblestone cells intersecting the axial PSF
        #    Remap (z_gauss - 0.06) / 0.94 so weight hits EXACT 0.0 at cull boundary -> zero popping & faster!
        z_cut = np.float32(0.06)
        in_z = z_gauss_all > z_cut
        cand = np.flatnonzero(in_xy & in_z)

        # Soft focus weight map (tracks smooth z_gauss of winning cell so Z-transitions never pop)
        z_wt_map = np.zeros((out_h, out_w), dtype=np.float32)

        if len(cand) > 0:
            order = np.argsort(-dz[cand])
            cand = cand[order]

            cx_all = (cell_x[cand] - np.float32(x0)) * np.float32(scale)
            cy_all = (cell_y[cand] - np.float32(y0)) * np.float32(scale)
            rf_all = r_fill[cand]
            zg_all = np.clip((z_gauss_all[cand] - z_cut) / (np.float32(1.0) - z_cut), 0.0, 1.0)
            asp_all = self._cell_aspect[cand]
            cos_all = self._cell_cos[cand]
            sin_all = self._cell_sin[cand]
            ndx_all = nuc_dx[cand] * np.float32(scale)
            ndy_all = nuc_dy[cand] * np.float32(scale)

            # Smooth continuous cross-section radius & dome height driven by Gaussian axial PSF
            r_slice_px = rf_all * (np.float32(0.55) + np.float32(0.45) * np.sqrt(zg_all)) * np.float32(scale)
            z_weight = zg_all

            for k in range(len(cand)):
                idx = int(cand[k])
                r_px = float(r_slice_px[k])
                if r_px < 1.5:
                    continue
                uc = float(cx_all[k])
                vc = float(cy_all[k])
                pad = int(math.ceil(r_px * 1.08)) + 1
                ix0 = max(0, int(math.floor(uc)) - pad)
                ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
                iy0 = max(0, int(math.floor(vc)) - pad)
                iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue

                dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
                dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
                ca = float(cos_all[k])
                sa = float(sin_all[k])
                xr = dx_v[None, :] * ca - dy_v[:, None] * sa
                yr = dx_v[None, :] * sa + dy_v[:, None] * ca

                inv_a = np.float32(1.0 / r_px)
                inv_b = np.float32(1.0 / max(1.0, r_px * float(asp_all[k])))
                d2 = (xr * inv_a) ** 2 + (yr * inv_b) ** 2

                zw_k = z_weight[k]
                h = (np.float32(1.0) - d2) * zw_k
                pos = h > 0.0
                if not np.any(pos):
                    continue

                h1_sub = h1[iy0:iy1, ix0:ix1]
                h2_sub = h2[iy0:iy1, ix0:ix1]
                cid_sub = cid[iy0:iy1, ix0:ix1]
                nd2_sub = nuc_d2[iy0:iy1, ix0:ix1]
                zw_sub = z_wt_map[iy0:iy1, ix0:ix1]

                win1 = pos & (h > h1_sub)
                win2 = pos & (~win1) & (h > h2_sub)

                if np.any(win1):
                    h2_sub[win1] = h1_sub[win1]
                    h1_sub[win1] = h[win1]
                    cid_sub[win1] = idx
                    zw_sub[win1] = zw_k
                    nx_d = (dx_v[None, :] - ndx_all[k]) * inv_a
                    ny_d = (dy_v[:, None] - ndy_all[k]) * inv_a
                    nd2_sub[win1] = (nx_d * nx_d + ny_d * ny_d)[win1]
                if np.any(win2):
                    h2_sub[win2] = h[win2]

        # 2) Smoothly Gaussian-weighted out-of-focus sub-surface cobblestone scattering layer
        #    (continuous Gaussian envelope hitting exact 0 at cutoff -> zero discrete pop-in!)
        z_oof_sigma = np.maximum(r_cell * np.float32(2.2) + np.float32(half_dof), np.float32(8.0))
        oof_wt_all = np.exp(-np.float32(0.5) * (dz / z_oof_sigma) ** 2) * (np.float32(1.0) - np.float32(0.55) * z_gauss_all)
        oof_cut = np.float32(0.12)
        sub_idx = np.flatnonzero(in_xy & (oof_wt_all > oof_cut))
        if len(sub_idx) > 0:
            sh, sw = max(16, out_h // 2), max(16, out_w // 2)
            sub_small = np.zeros((sh, sw), dtype=np.float32)
            sc2 = scale * 0.5
            inv_oof_span = 1.0 / (1.0 - float(oof_cut))
            for idx in sub_idx:
                uc = int(round((float(cell_x[idx]) - x0) * sc2))
                vc = int(round((float(cell_y[idx]) - y0) * sc2))
                rp = max(2, int(round(float(r_cell[idx]) * sc2 * 1.08)))
                if -rp <= uc < sw + rp and -rp <= vc < sh + rp:
                    atten = (float(oof_wt_all[idx]) - float(oof_cut)) * inv_oof_span
                    cv2.circle(sub_small, (uc, vc), rp, float(0.30 * atten), -1)
                    cv2.circle(sub_small, (uc, vc), rp, float(0.58 * atten), max(1, int(round(sc2))))
            sub_small = _fast_blur(sub_small, max(1.8, 2.0 * scale * 0.5))
            sub_h = cv2.resize(sub_small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        entry = {
            "h1": h1,
            "h2": h2,
            "cid": cid,
            "nuc_d2": nuc_d2,
            "sub_h": sub_h,
            "z_wt": z_wt_map,
        }
        if len(self._cobble_cache) >= 8:
            self._cobble_cache.clear()
        self._cobble_cache[key] = entry
        return entry

    # ── Channel 0: Brightfield Renderer ──────────────────────────────────

    def _render_bf_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Render photorealistic transmitted-light brightfield of the 3D spheroid."""
        z0 = float(self.focal_plane - self.tissue_z)
        R = max(self.radius, 1.0)
        bg_val = np.float32(224.0)
        _, _, _, _, _, _, shed_x, shed_y, shed_z, R_mat = self._get_view_coords()

        # 1) Fast low-res (128x128) physical Beer-Lambert 3D optical thickness field (~1.5 ms!)
        lh, lw = max(32, out_h // 4), max(32, out_w // 4)
        l_scale = scale * (lw / float(out_w))
        wx_l = np.float32(x0) + (np.arange(lw, dtype=np.float32) + np.float32(0.5)) * np.float32(1.0 / l_scale)
        wy_l = np.float32(y0) + (np.arange(lh, dtype=np.float32) + np.float32(0.5)) * np.float32(1.0 / l_scale)
        dx = wx_l[None, :] - np.float32(self._cx)
        dy = wy_l[:, None] - np.float32(self._cy)
        r_perp2 = dx * dx + dy * dy
        r_perp = np.sqrt(r_perp2)

        inv_rp = np.float32(1.0) / np.maximum(r_perp, np.float32(1e-4))
        ux_eq = dx * inv_rp
        uy_eq = dy * inv_rp
        uz_zero = np.zeros_like(ux_eq)
        surf_mod_eq = self._shape_mod_3d(ux_eq, uy_eq, uz_zero, is_core=False, rot_mat=R_mat)
        core_mod_eq = self._shape_mod_3d(ux_eq, uy_eq, uz_zero, is_core=True, rot_mat=R_mat)

        R_proj = np.float32(R) * (np.float32(1.0) + surf_mod_eq)
        R_nec_proj = np.float32(self._necrotic_r) * (np.float32(1.0) + core_mod_eq)

        chord_total = np.sqrt(np.maximum(0.0, R_proj * R_proj - r_perp2)) / np.maximum(R_proj, np.float32(1.0))
        chord_nec = np.sqrt(np.maximum(0.0, R_nec_proj * R_nec_proj - r_perp2)) / np.maximum(
            R_nec_proj, np.float32(1.0)
        )

        nec_ratio = np.float32(self._necrotic_r / R)
        norm_r_core = r_perp / np.maximum(R_nec_proj, np.float32(1.0))
        # Broad organic radial falloff of necrotic scattering center into translucent outer rim
        core_soft = np.exp(-np.float32(0.52) * (norm_r_core ** np.float32(2.0))) * (chord_total > 0.0)

        z_frac = abs(z0) / R
        core_z_sharp = float(np.clip(1.0 - (abs(z0) / max(self._necrotic_r * 1.45, 1.0)) ** 2, 0.0, 1.0))

        # Smooth Beer-Lambert optical density matching real transmitted-light tumor spheroids:
        # Lighter translucent proliferative outer rim (T ~ 0.76..0.90) transitioning organically
        # into a dense optically opaque brownish-gray necrotic center (T ~ 0.28..0.38, never pitch black!)
        tau_viable = np.float32(0.40) * (chord_total ** np.float32(1.45))
        tau_core = np.float32(0.86 * (0.45 + 0.55 * core_z_sharp) * np.clip(nec_ratio / 0.45, 0.35, 1.35)) * (
            np.float32(0.18) * chord_nec + np.float32(0.82) * core_soft
        )
        bulk_T_l = np.exp(-(tau_viable + tau_core)).astype(np.float32)

        # Smooth continuous DOF blur vs focal plane z0 (zero threshold jumps!)
        body_blur_l = min(9.0, (1.25 + 3.2 * (z_frac ** 1.35)) * scale)
        bulk_T_l = cv2.GaussianBlur(bulk_T_l, (0, 0), max(0.9, body_blur_l))
        if z_frac > 0.85:
            fade = max(0.18, math.exp(-((z_frac - 0.85) ** 1.5) * 2.0))
            bulk_T_l = np.float32(1.0) - (np.float32(1.0) - bulk_T_l) * np.float32(fade)

        bulk_T = cv2.resize(bulk_T_l, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        # Smooth spherical outer-rim roll-off mask for cohesive 3D spheroid silhouette
        chord_full = cv2.resize(chord_total, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        sphere_env = np.clip(chord_full / np.float32(0.16), 0.0, 1.0)
        sphere_env = sphere_env * sphere_env * (np.float32(3.0) - np.float32(2.0) * sphere_env)

        # World-locked cytoplasmic & necrotic debris textures
        fine_tex = self._sample_world_texture(self._fine_tex, x0, y0, scale, out_h, out_w, tex_scale=1.25)
        coarse_tex = self._sample_world_texture(self._coarse_tex, x0, y0, scale, out_h, out_w, tex_scale=0.92)

        # 2) Smoothly Gaussian-weighted 3D cobblestone cellular layer + soft scattering sub-layers
        geom = self._get_cobblestone_geometry(x0, y0, fov_world, scale, out_h, out_w, z0)
        h1 = geom["h1"]
        h2 = geom["h2"]
        cid = geom["cid"]
        nuc_d2 = geom["nuc_d2"]
        sub_h = geom["sub_h"]
        z_wt = geom.get("z_wt", np.where(cid >= 0, np.float32(1.0), np.float32(0.0)))

        in_cell = cid >= 0
        # Continuous soft cell coverage & dome profile (eliminates harsh polygonal edges & Z-popping)
        soft_cov = np.clip(h1 / np.float32(0.24), 0.0, 1.0)
        soft_cov = soft_cov * soft_cov * (np.float32(3.0) - np.float32(2.0) * soft_cov)
        dome = np.sqrt(np.clip(h1 / np.maximum(z_wt, np.float32(0.12)), 0.0, 1.0))
        cleft_margin = np.maximum(0.0, h1 - h2) / np.maximum(z_wt, np.float32(0.15))

        # Delicate translucent intercellular membranes (soft gray creases ~0.76..0.82, NOT hard black cages!)
        cleft_t = np.clip(cleft_margin / np.float32(0.32), 0.0, 1.0)
        cleft_smooth = cleft_t * cleft_t * (np.float32(3.0) - np.float32(2.0) * cleft_t)

        rim_t = np.clip(h1 / np.maximum(z_wt * np.float32(0.28), np.float32(0.04)), 0.0, 1.0)
        rim_smooth = rim_t * rim_t * (np.float32(3.0) - np.float32(2.0) * rim_t)

        # Soft 3D cobblestone dome shading: translucent cell interior (~0.94) with gentle curved rim (~0.76)
        wall_T = np.float32(0.76) + np.float32(0.22) * (cleft_smooth * rim_smooth)
        # Subtle refractive translucent lens highlight in cell dome + gentle intracellular granularity
        dome_lens = np.float32(0.90) + np.float32(0.17) * dome
        nuc_shadow = np.float32(1.0) - np.float32(0.08) * np.exp(-nuc_d2 * np.float32(3.6))
        cyto_grain = np.float32(1.0) + np.float32(0.065) * fine_tex

        tone_map = np.ones((out_h, out_w), dtype=np.float32)
        if np.any(in_cell):
            # Subtle natural cell-to-cell tone variation without checkerboard contrast
            tone_map[in_cell] = np.float32(0.50) + np.float32(0.50) * self._cell_bf_tone[cid[in_cell]]

        raw_cell_T = np.float32(0.96) * wall_T * dome_lens * nuc_shadow * cyto_grain * tone_map
        # Smoothly blend cell transmittance & softly round outer protruding rim into cohesive sphere
        rim_taper = np.float32(0.30) + np.float32(0.70) * sphere_env
        focus_blend = soft_cov * np.clip(z_wt * np.float32(1.15), 0.0, 1.0) * rim_taper
        cell_T = np.float32(1.0) * (np.float32(1.0) - focus_blend) + raw_cell_T * focus_blend

        # Soft overlapping out-of-focus cobblestone scattering layers beneath/above focal plane
        sub_relief = np.float32(1.0) - np.float32(0.11) * np.clip(sub_h, 0.0, 1.1) * (np.float32(0.25) + np.float32(0.75) * sphere_env)

        # Smooth transition from translucent outer proliferative rim to optically opaque scattering necrotic core:
        opacity_depth = np.clip(np.float32(1.0) - bulk_T, 0.0, 1.0)
        core_obscure = np.clip((opacity_depth - np.float32(0.32)) / np.float32(0.36), 0.0, 1.0) * np.float32(
            0.45 + 0.55 * core_z_sharp
        )
        obscure_s = core_obscure * core_obscure * (np.float32(3.0) - np.float32(2.0) * core_obscure)

        effective_cell_T = cell_T * (np.float32(1.0) - np.float32(0.76) * obscure_s) + np.float32(0.86) * (
            np.float32(0.76) * obscure_s
        )
        debris_mod = np.float32(1.0) + (np.float32(0.14) * obscure_s + np.float32(0.05) * opacity_depth) * coarse_tex

        # Cohesive curved 3D refractive meniscus rim along outer spheroid perimeter (dark outer edge + soft inner phase)
        limb_dark = np.exp(-((chord_full - np.float32(0.14)) / np.float32(0.09)) ** 2) * (chord_full > 0.005)
        limb_bright = np.exp(-((chord_full - np.float32(0.28)) / np.float32(0.10)) ** 2) * (chord_full > 0.005)
        limb_atten = np.float32(1.0) - np.float32(0.15) * limb_dark + np.float32(0.05) * limb_bright

        total_T = np.clip(bulk_T * effective_cell_T * sub_relief * debris_mod * limb_atten, 0.25, 1.05)
        img = bg_val * total_T

        # 3) Soft bright Becke / phase-contrast rim halo hugging the curved translucent spheroid boundary
        if float(soft_cov.max()) > 0.05:
            halo_outer = _fast_blur(soft_cov, max(2.4, 3.6 * scale))
            halo_inner = _fast_blur(soft_cov, max(0.9, 1.1 * scale))
            becke = np.clip(halo_outer - halo_inner * np.float32(0.86), 0.0, 1.0)
            becke *= (np.float32(1.0) - np.float32(0.88) * soft_cov)
            img += becke * np.float32(30.0)

        # 4) Sparse floating single-cell debris in medium
        self._render_shed_cells_bf(img, x0, y0, scale, out_h, out_w, z0, bg_val, fine_tex)

        # Realistic brightfield objective PSF (smoothly integrates subtle cobblestone optics)
        psf = 0.68 * (scale ** 0.38)
        if psf > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf)

        return np.clip(img, 0.0, 255.0)

    def _render_shed_cells_bf(
        self,
        img: np.ndarray,
        x0: float,
        y0: float,
        scale: float,
        out_h: int,
        out_w: int,
        z0: float,
        bg_val: np.float32,
        fine_tex: np.ndarray,
        max_dz: float = 28.0,
    ):
        """Draw tiny detached rounded shed cells outside the spheroid in BF."""
        _, _, _, _, _, _, shed_x, shed_y, shed_z, _ = self._get_view_coords()
        half_dof = float(self._dof) * 0.5
        for k in range(len(shed_x)):
            dz = abs(float(shed_z[k]) - z0)
            if dz > max_dz:
                continue
            uc = (float(shed_x[k]) - x0) * scale
            vc = (float(shed_y[k]) - y0) * scale
            r_px = float(self._shed_r[k]) * scale
            defocus = max(0.0, dz - half_dof)
            blur_px = defocus * (0.35 if max_dz <= 30.0 else 0.08) * scale
            pad = int(math.ceil(r_px * 1.9 + blur_px * 2.5)) + 2
            ix0 = max(0, int(math.floor(uc)) - pad)
            ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
            iy0 = max(0, int(math.floor(vc)) - pad)
            iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
            dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
            dist = np.hypot(dx_v[None, :], dy_v[:, None])
            rn = dist / max(r_px, 1.0)

            # Dark crisp membrane ring + pale translucent refractile interior + tiny bright Becke halo
            atten_scale = 6.5 if max_dz <= 30.0 else max(28.0, self.radius * 0.65)
            atten = 1.0 / (1.0 + (defocus / atten_scale) ** 2)
            body = np.clip((1.0 - rn) / 0.25, 0.0, 1.0)
            ring = np.exp(-((rn - 0.94) / 0.16) ** 2)
            halo = np.exp(-((rn - 1.28) / 0.26) ** 2) * (rn > 0.95)
            tex_sub = fine_tex[iy0:iy1, ix0:ix1]

            delta = (
                -np.float32(28.0) * body * (np.float32(1.0) - np.float32(0.35) * np.exp(-rn * rn * np.float32(2.5)))
                - np.float32(72.0) * ring
                + np.float32(14.0) * halo
                + np.float32(6.0) * body * tex_sub
            ) * np.float32(atten)

            if blur_px > 0.4:
                delta = cv2.GaussianBlur(delta, (0, 0), min(blur_px, 8.0))
            img[iy0:iy1, ix0:ix1] += delta

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space smooth Gaussian Z-weighted 3D spheroid OpticalPathField
        (opd, absorb, scatter) with zero Z-popping."""
        x0, y0, fov_world, scale = self._viewport_world_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height
        z0 = float(self.focal_plane - self.tissue_z)
        R = max(self.radius, 1.0)
        _, _, _, _, _, _, shed_x, shed_y, shed_z, R_mat = self._get_view_coords()

        # 1) Fast low-res (128x128) physical 3D optical thickness & necrotic core profile
        lh, lw = max(32, out_h // 4), max(32, out_w // 4)
        l_scale = scale * (lw / float(out_w))
        wx_l = np.float32(x0) + (np.arange(lw, dtype=np.float32) + np.float32(0.5)) * np.float32(1.0 / l_scale)
        wy_l = np.float32(y0) + (np.arange(lh, dtype=np.float32) + np.float32(0.5)) * np.float32(1.0 / l_scale)
        dx = wx_l[None, :] - np.float32(self._cx)
        dy = wy_l[:, None] - np.float32(self._cy)
        r_perp2 = dx * dx + dy * dy
        r_perp = np.sqrt(r_perp2)

        inv_rp = np.float32(1.0) / np.maximum(r_perp, np.float32(1e-4))
        ux_eq = dx * inv_rp
        uy_eq = dy * inv_rp
        uz_zero = np.zeros_like(ux_eq)
        surf_mod_eq = self._shape_mod_3d(ux_eq, uy_eq, uz_zero, is_core=False, rot_mat=R_mat)
        core_mod_eq = self._shape_mod_3d(ux_eq, uy_eq, uz_zero, is_core=True, rot_mat=R_mat)

        R_proj = np.float32(R) * (np.float32(1.0) + surf_mod_eq)
        R_nec_proj = np.float32(self._necrotic_r) * (np.float32(1.0) + core_mod_eq)

        chord_total = np.sqrt(np.maximum(0.0, R_proj * R_proj - r_perp2)) / np.maximum(R_proj, np.float32(1.0))
        chord_nec = np.sqrt(np.maximum(0.0, R_nec_proj * R_nec_proj - r_perp2)) / np.maximum(
            R_nec_proj, np.float32(1.0)
        )

        nec_ratio = np.float32(self._necrotic_r / R)
        norm_r_core = r_perp / np.maximum(R_nec_proj, np.float32(1.0))
        core_soft = np.exp(-np.float32(0.55) * (norm_r_core ** np.float32(2.0))) * (chord_total > 0.0)

        z_frac = abs(z0) / R
        core_z_sharp = float(np.clip(1.0 - (abs(z0) / max(self._necrotic_r * 1.45, 1.0)) ** 2, 0.0, 1.0))
        z_fade = 1.0 if z_frac <= 0.85 else max(0.18, math.exp(-((z_frac - 0.85) ** 1.5) * 2.0))

        # Smooth Beer-Lambert optical density (translucent proliferative rim -> dense necrotic core)
        tau_viable_l = np.float32(0.52 * z_fade) * (chord_total ** np.float32(1.40))
        tau_core_l = np.float32(
            1.45 * z_fade * (0.45 + 0.55 * core_z_sharp) * np.clip(nec_ratio / 0.45, 0.35, 1.35)
        ) * (np.float32(0.20) * chord_nec + np.float32(0.80) * core_soft)

        body_blur_l = min(9.0, (1.15 + 3.0 * (z_frac ** 1.35)) * scale)
        tau_viable_l = cv2.GaussianBlur(tau_viable_l, (0, 0), max(0.9, body_blur_l))
        tau_core_l = cv2.GaussianBlur(tau_core_l, (0, 0), max(1.0, body_blur_l * 1.1))

        tau_viable = cv2.resize(tau_viable_l, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        tau_core = cv2.resize(tau_core_l, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        chord_full = cv2.resize(chord_total, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        sphere_env = np.clip(chord_full / np.float32(0.16), 0.0, 1.0)
        sphere_env = sphere_env * sphere_env * (np.float32(3.0) - np.float32(2.0) * sphere_env)

        # World-locked cytoplasmic & necrotic debris textures
        fine_tex = self._sample_world_texture(self._fine_tex, x0, y0, scale, out_h, out_w, tex_scale=1.25)
        coarse_tex = self._sample_world_texture(self._coarse_tex, x0, y0, scale, out_h, out_w, tex_scale=0.92)

        # 2) Smoothly Gaussian-weighted 3D cobblestone proliferative cellular layer
        geom = self._get_cobblestone_geometry(x0, y0, fov_world, scale, out_h, out_w, z0)
        h1 = geom["h1"]
        h2 = geom["h2"]
        cid = geom["cid"]
        nuc_d2 = geom["nuc_d2"]
        sub_h = geom["sub_h"]
        z_wt = geom.get("z_wt", np.where(cid >= 0, np.float32(1.0), np.float32(0.0)))

        in_cell = cid >= 0
        soft_cov = np.clip(h1 / np.float32(0.24), 0.0, 1.0)
        soft_cov = soft_cov * soft_cov * (np.float32(3.0) - np.float32(2.0) * soft_cov)
        dome = np.sqrt(np.clip(h1 / np.maximum(z_wt, np.float32(0.12)), 0.0, 1.0))
        cleft_margin = np.maximum(0.0, h1 - h2) / np.maximum(z_wt, np.float32(0.15))

        cleft_t = np.clip(cleft_margin / np.float32(0.32), 0.0, 1.0)
        cleft_smooth = cleft_t * cleft_t * (np.float32(3.0) - np.float32(2.0) * cleft_t)

        rim_t = np.clip(h1 / np.maximum(z_wt * np.float32(0.28), np.float32(0.04)), 0.0, 1.0)
        rim_smooth = rim_t * rim_t * (np.float32(3.0) - np.float32(2.0) * rim_t)

        tone_map = np.ones((out_h, out_w), dtype=np.float32)
        if np.any(in_cell):
            tone_map[in_cell] = np.float32(0.50) + np.float32(0.50) * self._cell_bf_tone[cid[in_cell]]

        rim_taper = np.float32(0.30) + np.float32(0.70) * sphere_env
        focus_blend = soft_cov * np.clip(z_wt * np.float32(1.15), 0.0, 1.0) * rim_taper

        # Smooth transition from translucent outer proliferative rim to dense scattering necrotic core
        bulk_tau = tau_viable + tau_core
        core_obscure = np.clip((tau_core - np.float32(0.25)) / np.float32(0.70), 0.0, 1.0) * np.float32(
            0.45 + 0.55 * core_z_sharp
        )
        obscure_s = core_obscure * core_obscure * (np.float32(3.0) - np.float32(2.0) * core_obscure)

        # Cohesive curved 3D spherical meniscus rim
        limb_rim = np.exp(-((chord_full - np.float32(0.14)) / np.float32(0.09)) ** 2) * (chord_full > 0.005)
        nuc_bump = np.exp(-nuc_d2 * np.float32(3.6))

        # Assemble physical OPD, absorption, and high-angle scatter fields
        bulk_opd = np.float32(0.46 * z_fade) * np.power(np.maximum(chord_full, np.float32(0.0)), np.float32(0.72))
        cell_opd = (
            (np.float32(0.56) * dome * (np.float32(0.22) + np.float32(0.78) * cleft_smooth) * rim_smooth
             + np.float32(0.10) * nuc_bump)
            * tone_map
            * (np.float32(1.0) + np.float32(0.08) * fine_tex)
            * focus_blend
            * (np.float32(1.0) - np.float32(0.60) * obscure_s)
        )
        sub_opd = np.float32(0.18) * np.clip(sub_h, 0.0, 1.1) * (np.float32(0.25) + np.float32(0.75) * sphere_env)
        core_gran_opd = np.float32(0.18) * obscure_s * (np.float32(0.5) + np.float32(0.45) * coarse_tex)
        opd = bulk_opd + cell_opd + sub_opd + core_gran_opd + np.float32(0.16 * z_fade) * limb_rim

        cleft_abs = (np.float32(1.0) - cleft_smooth * rim_smooth) * focus_blend * (np.float32(1.0) - np.float32(0.70) * obscure_s)
        debris_abs_mod = np.clip(
            np.float32(1.0) + (np.float32(0.26) * obscure_s + np.float32(0.08) * sphere_env) * (-coarse_tex),
            0.55,
            1.55,
        )
        absorb = (
            bulk_tau * debris_abs_mod
            + np.float32(0.24) * cleft_abs
            + np.float32(0.08) * nuc_bump * focus_blend
            + np.float32(0.22 * z_fade) * limb_rim
        )

        # High-angle optical scattering: dense necrotic center + intercellular borders + outer rim
        scatter = (
            np.float32(0.78) * obscure_s * np.clip(np.float32(0.75) + np.float32(0.35) * coarse_tex, 0.25, 1.45)
            + np.float32(0.12) * tau_viable
            + np.float32(0.28) * cleft_abs
            + np.float32(0.32 * z_fade) * limb_rim
            + np.float32(0.06) * np.abs(fine_tex) * focus_blend
        )

        # 3) Floating single-cell shed debris in medium
        half_dof = float(self._dof) * 0.5
        max_dz = 28.0 if not self._volumetric_3d else R * 1.8
        for k in range(len(shed_x)):
            dz_s = abs(float(shed_z[k]) - z0)
            if dz_s > max_dz:
                continue
            uc = (float(shed_x[k]) - x0) * scale
            vc = (float(shed_y[k]) - y0) * scale
            r_px = float(self._shed_r[k]) * scale
            defocus = max(0.0, dz_s - half_dof)
            blur_px = defocus * (0.35 if max_dz <= 30.0 else 0.08) * scale
            pad = int(math.ceil(r_px * 1.9 + blur_px * 2.5)) + 2
            ix0 = max(0, int(math.floor(uc)) - pad)
            ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
            iy0 = max(0, int(math.floor(vc)) - pad)
            iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
            dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
            dist_s = np.hypot(dx_v[None, :], dy_v[:, None])
            rn = dist_s / max(r_px, 1.0)
            atten_scale = 6.5 if max_dz <= 30.0 else max(28.0, R * 0.65)
            atten = np.float32(1.0 / (1.0 + (defocus / atten_scale) ** 2))
            body = np.clip((np.float32(1.0) - rn) / np.float32(0.25), 0.0, 1.0)
            ring = np.exp(-((rn - np.float32(0.94)) / np.float32(0.16)) ** 2)

            s_opd = (np.float32(0.46) * body + np.float32(0.20) * ring) * atten
            s_abs = (np.float32(0.24) * body + np.float32(0.55) * ring) * atten
            s_sct = (np.float32(0.26) * body + np.float32(0.62) * ring) * atten
            if blur_px > 0.4:
                bs = min(blur_px, 8.0)
                s_opd = cv2.GaussianBlur(s_opd, (0, 0), bs)
                s_abs = cv2.GaussianBlur(s_abs, (0, 0), bs)
                s_sct = cv2.GaussianBlur(s_sct, (0, 0), bs)
            opd[iy0:iy1, ix0:ix1] += s_opd
            absorb[iy0:iy1, ix0:ix1] += s_abs
            scatter[iy0:iy1, ix0:ix1] += s_sct

        return OpticalPathField(
            opd=opd,
            absorb=np.maximum(absorb, np.float32(0.0)),
            scatter=np.maximum(scatter, np.float32(0.0)),
            scale=float(scale),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS noise or pedestal."""
        return self._render_viewport(mode_id).astype(np.float32, copy=False)

    def _spectral_state_key(self) -> tuple:
        return (
            round(float(getattr(self, "_time", 0.0)), 6),
            int(self._geom_version),
            round(float(self.focal_plane - self.tissue_z), 4),
            tuple(np.round(self.camera_offset, 3)),
            int(self.current_objectiv),
            bool(self._volumetric_3d),
            round(self._rot_yaw, 5),
            round(self._rot_pitch, 5),
            round(self._rot_roll, 5),
        )

    def _apply_spectral_optics(
        self,
        raw_mixed: np.ndarray,
        exposure: float,
        intensity: float,
        *,
        is_dark: bool = False,
    ) -> np.ndarray:
        """3D-aware spectral optics: only blur mechanical tissue_z drift, preserving 3D Z-slicing."""
        saved_fp = self.focal_plane
        try:
            self.focal_plane = 0.0
            return super()._apply_spectral_optics(
                raw_mixed, exposure, intensity, is_dark=is_dark
            )
        finally:
            self.focal_plane = saved_fp

    def _try_modular_snap(
        self,
        exposure: float,
        intensity: float,
    ) -> np.ndarray | None:
        """3D-aware modular snap: preserves crisp 3D Z-sectioning without double-blurring focal_plane."""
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
                defocus_um = -float(self.tissue_z)
                engine = self._get_transmitted_engine()
                frame = engine.render(
                    fields,
                    modality=modality,
                    defocus_um=defocus_um,
                    dic_angle_deg=dic_angle,
                    bg_level=float(getattr(self, "_transmitted_bg_level", 156.0)),
                    illumination_power=tx_power * float(intensity),
                    exposure_scale=float(exposure) / 50.0,
                )
                frame = self._apply_off_axis_lateral_shift(frame)
                frame = self._apply_sample_rotation(frame)
                return np.clip(frame, 0.0, 255.0).astype(np.uint8)
        return super()._try_modular_snap(exposure, intensity)

    # ── Channel 1: Calcein-AM (Live Green Fluorescence) Renderer ─────────

    def _render_calcein_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Render cellular-resolution 3D Calcein-AM live-cell fluorescence."""
        z0 = float(self.focal_plane - self.tissue_z)
        img = np.zeros((out_h, out_w), dtype=np.float32)
        cell_x, cell_y, cell_z, _, _, _, _, _, _, _ = self._get_view_coords()

        # World-locked subtle intracellular cytoplasmic texture
        fine_tex = self._sample_world_texture(self._fine_tex, x0, y0, scale, out_h, out_w, tex_scale=1.25)

        pen = self._calcein_penetration_factor()
        depth_atten = self._depth_attenuation(cell_z)
        # Per-cell effective Calcein brightness
        # Boost slightly near outer rim (metabolically active + maximal AM-ester loading)
        eff_cal = self._calcein * (np.float32(0.32) + np.float32(0.88) * pen) * depth_atten * self._cell_maturation

        # 1) Widefield 3D out-of-focus haze from live cells above/below the focal plane
        # Splat live cells onto a 1/4-res grid in 2 axial distance bands -> fast pyramid blur
        live_idx = np.flatnonzero(eff_cal > 8.0)
        if len(live_idx) > 0:
            dz_live = np.abs(cell_z[live_idx] - np.float32(z0))
            half_dof = float(self._dof) * 0.5
            r_live = self._cell_radius[live_idx]

            # Near-OOF band (just behind/ahead of focal plane: gives luminous cellular rim glow)
            # Far-OOF band (rest of 3D live shell: gentle volumetric widefield haze)
            qh, qw = max(32, out_h // 4), max(32, out_w // 4)
            q_scale = scale * 0.25
            ux = ((cell_x[live_idx] - np.float32(x0)) * np.float32(q_scale)).astype(np.int32)
            uy = ((cell_y[live_idx] - np.float32(y0)) * np.float32(q_scale)).astype(np.int32)
            in_q = (ux >= 0) & (ux < qw) & (uy >= 0) & (uy < qh)

            if np.any(in_q):
                ux_v = ux[in_q]
                uy_v = uy[in_q]
                dz_v = dz_live[in_q]
                ec_v = eff_cal[live_idx[in_q]]
                rl_v = r_live[in_q]

                # Smooth continuous Gaussian OOF weights (ZERO discrete axial cutoff popping!)
                z_psf_l = np.maximum(rl_v * np.float32(0.95) + np.float32(half_dof * 0.65), np.float32(3.5))
                in_foc_g = np.exp(-np.float32(0.5) * (dz_v / z_psf_l) ** 2)

                # Near-OOF (luminous blurred live cells slightly above/below focal plane)
                w_near = ec_v * np.exp(-np.float32(0.5) * (dz_v / np.float32(14.0)) ** 2) * (
                    np.float32(1.0) - np.float32(0.65) * in_foc_g
                )
                near_q = np.zeros((qh, qw), dtype=np.float32)
                np.add.at(near_q, (uy_v, ux_v), w_near)
                norm_near = np.float32(0.145 / max(0.25, (scale * 0.65) ** 1.35))
                near_q = _fast_blur(near_q * norm_near, max(2.2, 3.0 * scale * 0.5))

                # Far-OOF (broader diffuse 3D haze across live shell)
                w_far = ec_v * np.exp(-np.float32(0.5) * (dz_v / np.float32(30.0)) ** 2) * (
                    np.float32(1.0) - np.float32(0.50) * in_foc_g
                )
                far_q = np.zeros((qh, qw), dtype=np.float32)
                np.add.at(far_q, (uy_v, ux_v), w_far)
                norm_far = np.float32(0.044 / max(0.25, (scale * 0.65) ** 1.35))
                far_q = _fast_blur(far_q * norm_far, max(4.0, 5.6 * scale * 0.5))

                haze_q = np.minimum(near_q + far_q, np.float32(96.0))
                img += cv2.resize(haze_q, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        # 2) Smoothly Gaussian-weighted in-focus 3D cobblestone live cells (pixel-registered with BF!)
        geom = self._get_cobblestone_geometry(x0, y0, fov_world, scale, out_h, out_w, z0)
        h1 = geom["h1"]
        h2 = geom["h2"]
        cid = geom["cid"]
        nuc_d2 = geom["nuc_d2"]
        z_wt = geom.get("z_wt", np.where(cid >= 0, np.float32(1.0), np.float32(0.0)))

        in_cell = cid >= 0
        if np.any(in_cell):
            cell_sig = np.zeros((out_h, out_w), dtype=np.float32)
            cell_sig[in_cell] = eff_cal[cid[in_cell]]

            live_px = cell_sig > 1.0
            if np.any(live_px):
                dome = np.sqrt(np.clip(h1 / np.maximum(z_wt, np.float32(0.12)), 0.0, 1.0))
                cleft_margin = np.maximum(0.0, h1 - h2) / np.maximum(z_wt, np.float32(0.15))

                # Smooth dark intercellular clefts between tightly packed live cells
                cleft_w = np.float32(0.24)
                ct = np.clip(cleft_margin / cleft_w, 0.0, 1.0)
                cleft_smooth = ct * ct * (np.float32(3.0) - np.float32(2.0) * ct)

                # Smooth outer dome taper & axial Gaussian attenuation (zero Z-popping!)
                rim_w = np.float32(0.28)
                rt = np.clip(h1 / np.maximum(z_wt * rim_w, np.float32(0.04)), 0.0, 1.0)
                rim_smooth = rt * rt * (np.float32(3.0) - np.float32(2.0) * rt)
                z_atten_px = np.clip(z_wt, 0.0, 1.0)

                nuc_dip = np.float32(1.0) - np.float32(0.20) * np.exp(-nuc_d2 * np.float32(4.0))
                cyto_dome = (np.float32(0.40) + np.float32(0.68) * (dome ** np.float32(0.55))) * nuc_dip
                cyto_grain = np.clip(np.float32(1.0) + np.float32(0.17) * fine_tex, 0.66, 1.34)
                cleft_mult = np.float32(0.26) + np.float32(0.74) * cleft_smooth

                in_focus_cal = np.where(
                    live_px,
                    cell_sig * z_atten_px * cyto_dome * cleft_mult * rim_smooth * cyto_grain,
                    np.float32(0.0),
                )

                # Smooth cleft occlusion weighted by z_atten_px so fading cells never snap
                cleft_occlude = np.where(
                    live_px,
                    np.float32(1.0) - z_atten_px * (np.float32(0.50) * (np.float32(1.0) - cleft_smooth)),
                    np.float32(1.0),
                )
                dead_cell_px = in_cell & (~live_px)
                core_atten = np.where(dead_cell_px, np.float32(1.0) - np.float32(0.62) * z_atten_px, np.float32(1.0))

                wf_halo = np.float32(0.16) * _fast_blur(in_focus_cal, max(2.2, 3.6 * scale))
                wf_halo *= np.where(dead_cell_px, np.float32(0.35), np.float32(1.0))

                img = img * cleft_occlude * core_atten + in_focus_cal + wf_halo

        # Subtle widefield fluorescence optical PSF
        psf = 0.62 * (scale ** 0.38)
        if psf > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf)

        return np.clip(img, 0.0, 255.0)

    # ── Channel 2: Propidium Iodide (Dead Red Punctate Nuclei) Renderer ──

    def _render_pi_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Render individual crisp condensed punctate PI+ dead cell nuclei + soft core glow."""
        z0 = float(self.focal_plane - self.tissue_z)
        img = np.zeros((out_h, out_w), dtype=np.float32)
        cell_x, cell_y, cell_z, nuc_dx, nuc_dy, nuc_dz, shed_x, shed_y, shed_z, _ = self._get_view_coords()

        pi_load = self._pi_loading()
        depth_atten = self._depth_attenuation(cell_z)
        eff_pi = self._pi * pi_load * depth_atten

        pi_idx = np.flatnonzero(eff_pi > 8.0)
        if len(pi_idx) == 0 and not np.any(self._shed_pi > 8.0):
            return img

        fine_tex = self._sample_world_texture(self._fine_tex, x0, y0, scale, out_h, out_w, tex_scale=1.5)
        half_dof = float(self._dof) * 0.5

        if len(pi_idx) > 0:
            nx_all = cell_x[pi_idx] + nuc_dx[pi_idx]
            ny_all = cell_y[pi_idx] + nuc_dy[pi_idx]
            nz_all = cell_z[pi_idx] + nuc_dz[pi_idx]
            nr_all = self._nuc_radius[pi_idx]
            ep_all = eff_pi[pi_idx]
            dz_all = np.abs(nz_all - np.float32(z0))

            # 1) Soft volumetric 3D scatter glow inside the dead-cell cluster (quarter-res splat)
            # Restrained (~20-28% of puncta peak) so crisp individual nuclei ALWAYS dominate!
            qh, qw = max(32, out_h // 4), max(32, out_w // 4)
            q_scale = scale * 0.25
            ux_q = ((nx_all - np.float32(x0)) * np.float32(q_scale)).astype(np.int32)
            uy_q = ((ny_all - np.float32(y0)) * np.float32(q_scale)).astype(np.int32)
            in_q = (ux_q >= 0) & (ux_q < qw) & (uy_q >= 0) & (uy_q < qh)
            if np.any(in_q):
                w_glow = ep_all[in_q] / (np.float32(1.0) + (dz_all[in_q] / np.float32(24.0)) ** 2)
                glow_q = np.zeros((qh, qw), dtype=np.float32)
                np.add.at(glow_q, (uy_q[in_q], ux_q[in_q]), w_glow)
                norm_g = np.float32(0.068 / max(0.25, (scale * 0.65) ** 1.35))
                glow_q = _fast_blur(glow_q * norm_g, max(2.6, 3.6 * scale * 0.5))
                # Soft compressive cap -> dark crimson 3D scatter bed beneath bright crisp puncta
                glow_q = np.float32(66.0) * (glow_q / (glow_q + np.float32(42.0)))
                img += cv2.resize(glow_q, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            margin = 16.0
            in_xy = (
                (nx_all >= x0 - margin)
                & (nx_all <= x0 + fov_world + margin)
                & (ny_all >= y0 - margin)
                & (ny_all <= y0 + fov_world + margin)
            )

            # 2) Unified continuous Gaussian Z-axial PSF rendering for ALL PI+ nuclei
            #    (eliminates discrete in-focus vs near-OOF bucket popping during Z-stacks!)
            z_psf_pi = np.maximum(nr_all * np.float32(2.05) + np.float32(half_dof * 0.75), np.float32(4.2))
            z_g_pi = np.exp(-np.float32(0.5) * (dz_all / z_psf_pi) ** 2)
            z_bokeh_pi = np.exp(-np.float32(0.5) * (dz_all / (z_psf_pi * np.float32(2.1))) ** 2)
            vis_local = np.flatnonzero(in_xy & (z_bokeh_pi > np.float32(0.06)))
            if len(vis_local) > 0:
                nuc_buf = np.zeros((out_h, out_w), dtype=np.float32)
                bokeh_buf = np.zeros((out_h, out_w), dtype=np.float32)
                for m in vis_local:
                    idx = int(pi_idx[m])
                    dz_m = float(dz_all[m])
                    r_w = float(nr_all[m])
                    zg = float(z_g_pi[m])
                    zb = float(z_bokeh_pi[m])

                    # Smooth defocus broadening & intensity transition
                    r_px = max(1.3, (r_w * (0.94 + 0.16 * zg) + 0.15 * max(0.0, dz_m - half_dof)) * scale)
                    amp_sharp = min(265.0, float(ep_all[m]) * 1.48 * zg)
                    amp_oof = float(ep_all[m]) * 0.42 * zb * (1.0 - 0.75 * zg)
                    if amp_sharp + amp_oof < 3.5:
                        continue

                    uc = (float(nx_all[m]) - x0) * scale
                    vc = (float(ny_all[m]) - y0) * scale
                    pad = min(int(math.ceil(r_px * 2.0)) + 1, 22)
                    ix0 = max(0, int(math.floor(uc)) - pad)
                    ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
                    iy0 = max(0, int(math.floor(vc)) - pad)
                    iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue

                    dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
                    dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
                    ca = float(self._nuc_cos[idx])
                    sa = float(self._nuc_sin[idx])
                    xr = dx_v[None, :] * ca - dy_v[:, None] * sa
                    yr = dx_v[None, :] * sa + dy_v[:, None] * ca
                    inv_a = np.float32(1.0 / r_px)
                    inv_b = np.float32(1.0 / max(1.0, r_px * float(self._nuc_aspect[idx])))
                    d2 = (xr * inv_a) ** 2 + (yr * inv_b) ** 2

                    if amp_sharp > 3.0:
                        exp_p = np.float32(1.0 + 0.45 * zg)
                        spot = np.float32(amp_sharp) * np.exp(-np.float32(0.95) * (d2 ** exp_p))
                        tex_sub = fine_tex[iy0:iy1, ix0:ix1]
                        spot *= np.clip(np.float32(1.0) + np.float32(0.14) * tex_sub, 0.76, 1.25)
                        np.maximum(nuc_buf[iy0:iy1, ix0:ix1], spot, out=nuc_buf[iy0:iy1, ix0:ix1])
                    if amp_oof > 2.5:
                        bokeh_buf[iy0:iy1, ix0:ix1] += np.float32(amp_oof) * np.exp(-np.float32(0.80) * d2)

                img += np.minimum(bokeh_buf, np.float32(110.0)) + nuc_buf

        # 4) Dead shed cells outside the spheroid (if PI+)
        for k in range(len(shed_x)):
            if self._shed_pi[k] < 10.0:
                continue
            dz = abs(float(shed_z[k]) - z0)
            if dz > 14.0:
                continue
            uc = (float(shed_x[k]) - x0) * scale
            vc = (float(shed_y[k]) - y0) * scale
            r_px = max(1.1, float(self._shed_r[k]) * 0.42 * scale)
            atten = 1.0 / (1.0 + (max(0.0, dz - half_dof) / 4.5) ** 2)
            pad = int(math.ceil(r_px * 2.2)) + 1
            ix0 = max(0, int(math.floor(uc)) - pad)
            ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
            iy0 = max(0, int(math.floor(vc)) - pad)
            iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
            dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
            d2 = (dx_v[None, :] ** 2 + dy_v[:, None] ** 2) / np.float32(r_px * r_px)
            spot = np.float32(float(self._shed_pi[k]) * atten) * np.exp(-np.float32(1.2) * d2)
            np.maximum(img[iy0:iy1, ix0:ix1], spot, out=img[iy0:iy1, ix0:ix1])

        # Subtle fluorescence PSF
        psf = 0.48 * (scale ** 0.35)
        if psf > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf)

        return np.clip(img, 0.0, 255.0)

    # ── Volumetric 3D Rendering (Rotating 3D Spheroid Architecture) ──────

    def _sample_object_texture(
        self,
        tile: np.ndarray,
        dx_w: np.ndarray,
        dy_w: np.ndarray,
        z_surf: np.ndarray,
        rot_mat: np.ndarray | None,
        tex_scale: float = 1.15,
    ) -> np.ndarray:
        """Sample seamless texture in 3D object space so texture rotates rigidly with the spheroid."""
        if rot_mat is not None:
            # p_obj = p_view @ R  (since p_view = p_obj @ R.T)
            ox = dx_w * rot_mat[0, 0] + dy_w * rot_mat[1, 0] + z_surf * rot_mat[2, 0]
            oy = dx_w * rot_mat[0, 1] + dy_w * rot_mat[1, 1] + z_surf * rot_mat[2, 1]
            oz = dx_w * rot_mat[0, 2] + dy_w * rot_mat[1, 2] + z_surf * rot_mat[2, 2]
        else:
            ox, oy, oz = dx_w, dy_w, z_surf
        th, tw = tile.shape[:2]
        ts = np.float32(tex_scale)
        map_x = ((ox + np.float32(0.37) * oz) * ts + np.float32(tw * 0.5)) % np.float32(tw)
        map_y = ((oy - np.float32(0.29) * oz) * ts + np.float32(th * 0.5)) % np.float32(th)
        return cv2.remap(
            tile,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )

    def _get_volumetric_3d_geometry(
        self,
        x0: float,
        y0: float,
        fov_world: float,
        scale: float,
        out_h: int,
        out_w: int,
    ) -> dict:
        """Compute (or fetch cached) front-hemisphere 3D z-buffered cobblestone surface."""
        key = (
            round(x0, 2),
            round(y0, 2),
            round(fov_world, 2),
            out_w,
            out_h,
            self._geom_version,
            round(self._rot_yaw, 5),
            round(self._rot_pitch, 5),
            round(self._rot_roll, 5),
        )
        cached = self._vol_geom_cache.get(key)
        if cached is not None:
            return cached

        cell_x, cell_y, cell_z, nuc_dx, nuc_dy, _, _, _, _, _ = self._get_view_coords()
        R = max(self.radius, 1.0)
        r_cell = self._cell_radius * self._cell_maturation
        r_fill = r_cell * np.float32(1.24)

        neg_inf = np.float32(-1e6)
        e1 = np.full((out_h, out_w), neg_inf, dtype=np.float32)
        e2 = np.full((out_h, out_w), neg_inf, dtype=np.float32)
        cid = np.full((out_h, out_w), -1, dtype=np.int32)
        dome_map = np.zeros((out_h, out_w), dtype=np.float32)
        lx_map = np.zeros((out_h, out_w), dtype=np.float32)
        ly_map = np.zeros((out_h, out_w), dtype=np.float32)
        nuc_d2 = np.full((out_h, out_w), 4.0, dtype=np.float32)

        margin = float(r_fill.max() if len(r_fill) else 10.0) * 1.2 + 2.0
        in_xy = (
            (cell_x >= x0 - margin)
            & (cell_x <= x0 + fov_world + margin)
            & (cell_y >= y0 - margin)
            & (cell_y <= y0 + fov_world + margin)
        )
        # Select outer multi-layer shell across the front hemisphere (z <= +0.34*R covers limb cleanly)
        if self.n_cells >= 400:
            shell_mask = (self._cell_dist >= np.float32(R * 0.62)) & (cell_z <= np.float32(R * 0.34))
        else:
            shell_mask = cell_z <= np.float32(R * 0.40)

        cand = np.flatnonzero(in_xy & shell_mask)
        if len(cand) > 0:
            # Sort back-to-front (largest z first, smallest/closest z last)
            order = np.argsort(-cell_z[cand])
            cand = cand[order]

            cx_all = (cell_x[cand] - np.float32(x0)) * np.float32(scale)
            cy_all = (cell_y[cand] - np.float32(y0)) * np.float32(scale)
            cz_all = cell_z[cand]
            rf_all = r_fill[cand]
            rc_all = r_cell[cand]
            asp_all = self._cell_aspect[cand]
            cos_all = self._cell_cos[cand]
            sin_all = self._cell_sin[cand]
            ndx_all = nuc_dx[cand] * np.float32(scale)
            ndy_all = nuc_dy[cand] * np.float32(scale)

            for k in range(len(cand)):
                idx = int(cand[k])
                r_px = float(rf_all[k]) * scale
                if r_px < 1.6:
                    continue
                uc = float(cx_all[k])
                vc = float(cy_all[k])
                pad = int(math.ceil(r_px * 1.05)) + 1
                ix0 = max(0, int(math.floor(uc)) - pad)
                ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
                iy0 = max(0, int(math.floor(vc)) - pad)
                iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue

                dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
                dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
                ca = float(cos_all[k])
                sa = float(sin_all[k])
                xr = dx_v[None, :] * ca - dy_v[:, None] * sa
                yr = dx_v[None, :] * sa + dy_v[:, None] * ca

                inv_a = np.float32(1.0 / r_px)
                inv_b = np.float32(1.0 / max(1.0, r_px * float(asp_all[k])))
                d2 = (xr * inv_a) ** 2 + (yr * inv_b) ** 2

                inside = d2 < np.float32(1.0)
                if not np.any(inside):
                    continue

                dome = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - d2))
                # True 3D camera-facing surface elevation (-z_pixel in world units)
                elev = -cz_all[k] + rc_all[k] * dome

                e1_sub = e1[iy0:iy1, ix0:ix1]
                e2_sub = e2[iy0:iy1, ix0:ix1]
                cid_sub = cid[iy0:iy1, ix0:ix1]
                dm_sub = dome_map[iy0:iy1, ix0:ix1]
                lx_sub = lx_map[iy0:iy1, ix0:ix1]
                ly_sub = ly_map[iy0:iy1, ix0:ix1]
                nd2_sub = nuc_d2[iy0:iy1, ix0:ix1]

                win1 = inside & (elev > e1_sub)
                win2 = inside & (~win1) & (elev > e2_sub)

                if np.any(win1):
                    e2_sub[win1] = e1_sub[win1]
                    e1_sub[win1] = elev[win1]
                    cid_sub[win1] = idx
                    dm_sub[win1] = dome[win1]
                    lx_sub[win1] = np.broadcast_to(dx_v[None, :] * inv_a, win1.shape)[win1]
                    ly_sub[win1] = np.broadcast_to(dy_v[:, None] * inv_a, win1.shape)[win1]
                    nx_d = (dx_v[None, :] - ndx_all[k]) * inv_a
                    ny_d = (dy_v[:, None] - ndy_all[k]) * inv_a
                    nd2_sub[win1] = (nx_d * nx_d + ny_d * ny_d)[win1]
                if np.any(win2):
                    e2_sub[win2] = elev[win2]

        entry = {
            "e1": e1,
            "e2": e2,
            "cid": cid,
            "dome": dome_map,
            "lx": lx_map,
            "ly": ly_map,
            "nuc_d2": nuc_d2,
        }
        if len(self._vol_geom_cache) >= 6:
            self._vol_geom_cache.clear()
        self._vol_geom_cache[key] = entry
        return entry

    def _render_bf_3d_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Render extended-depth 3D rotating brightfield view with oblique 3D hemisphere shading."""
        R = max(self.radius, 1.0)
        bg_val = np.float32(224.0)
        _, _, _, _, _, _, _, _, _, R_mat = self._get_view_coords()

        # 1) Rotated 3D Beer-Lambert optical thickness field (extended depth of field)
        lh, lw = max(32, out_h // 4), max(32, out_w // 4)
        l_scale = scale * (lw / float(out_w))
        wx_l = np.float32(x0) + (np.arange(lw, dtype=np.float32) + np.float32(0.5)) * np.float32(1.0 / l_scale)
        wy_l = np.float32(y0) + (np.arange(lh, dtype=np.float32) + np.float32(0.5)) * np.float32(1.0 / l_scale)
        dx_l = wx_l[None, :] - np.float32(self._cx)
        dy_l = wy_l[:, None] - np.float32(self._cy)
        r_perp2_l = dx_l * dx_l + dy_l * dy_l
        r_perp_l = np.sqrt(r_perp2_l)

        inv_rp = np.float32(1.0) / np.maximum(r_perp_l, np.float32(1e-4))
        ux_eq = dx_l * inv_rp
        uy_eq = dy_l * inv_rp
        uz_zero = np.zeros_like(ux_eq)
        surf_mod_eq = self._shape_mod_3d(ux_eq, uy_eq, uz_zero, is_core=False, rot_mat=R_mat)
        core_mod_eq = self._shape_mod_3d(ux_eq, uy_eq, uz_zero, is_core=True, rot_mat=R_mat)

        R_proj = np.float32(R) * (np.float32(1.0) + surf_mod_eq)
        R_nec_proj = np.float32(self._necrotic_r) * (np.float32(1.0) + core_mod_eq)

        chord_total = np.sqrt(np.maximum(0.0, R_proj * R_proj - r_perp2_l)) / np.maximum(R_proj, np.float32(1.0))
        chord_nec = np.sqrt(np.maximum(0.0, R_nec_proj * R_nec_proj - r_perp2_l)) / np.maximum(
            R_nec_proj, np.float32(1.0)
        )

        nec_ratio = np.float32(self._necrotic_r / R)
        norm_r_core = r_perp_l / np.maximum(R_nec_proj, np.float32(1.0))
        core_soft = np.exp(-np.float32(0.75) * (norm_r_core ** np.float32(2.0))) * (chord_total > 0.0)

        tau_viable = np.float32(0.42) * (chord_total ** np.float32(1.30))
        tau_core = np.float32(0.80 * np.clip(nec_ratio / 0.45, 0.35, 1.35)) * (
            np.float32(0.38) * chord_nec + np.float32(0.62) * core_soft
        )
        bulk_T_l = np.exp(-(tau_viable + tau_core)).astype(np.float32)
        bulk_T_l = cv2.GaussianBlur(bulk_T_l, (0, 0), max(1.0, 1.25 * scale))
        bulk_T = cv2.resize(bulk_T_l, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        # 2) Front-hemisphere 3D cobblestone surface geometry
        geom = self._get_volumetric_3d_geometry(x0, y0, fov_world, scale, out_h, out_w)
        e1 = geom["e1"]
        e2 = geom["e2"]
        cid = geom["cid"]
        dome = geom["dome"]
        lx = geom["lx"]
        ly = geom["ly"]
        nuc_d2 = geom["nuc_d2"]

        in_cell = cid >= 0

        # 3D object-space coordinates for zero-sliding rotating textures & macro sphere normal
        wx, wy = self._world_grid_xy(x0, y0, scale, out_h, out_w)
        dx_w = (wx - np.float32(self._cx))[None, :]
        dy_w = (wy - np.float32(self._cy))[:, None]
        z_surf = np.where(in_cell, -e1, np.float32(0.0))

        fine_tex = self._sample_object_texture(self._fine_tex, dx_w, dy_w, z_surf, R_mat, tex_scale=1.18)
        coarse_tex = self._sample_object_texture(self._coarse_tex, dx_w, dy_w, z_surf, R_mat, tex_scale=0.88)

        # Macro sphere normal + local cobblestone dome normal -> oblique 3D shading
        nx_s = np.clip(dx_w / np.float32(R), -1.0, 1.0)
        ny_s = np.clip(dy_w / np.float32(R), -1.0, 1.0)
        nz_s = -np.sqrt(np.maximum(np.float32(0.04), np.float32(1.0) - nx_s * nx_s - ny_s * ny_s))

        nx_c = np.float32(0.50) * nx_s + np.float32(0.50) * lx
        ny_c = np.float32(0.50) * ny_s + np.float32(0.50) * ly
        nz_c = np.float32(0.50) * nz_s - np.float32(0.50) * dome
        n_len = np.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c + np.float32(1e-6))
        nx_c /= n_len
        ny_c /= n_len
        nz_c /= n_len

        # Upper-left-front oblique condenser illumination vector
        ndotl = np.clip(
            nx_c * np.float32(-0.42) + ny_c * np.float32(-0.36) + nz_c * np.float32(-0.83),
            0.0,
            1.0,
        )
        # Gentle macro 3D sphere form shading (brighter upper-left cap, deeper lower-right curve)
        macro_shade = np.clip(
            nx_s * np.float32(-0.40) + ny_s * np.float32(-0.34) + nz_s * np.float32(-0.85),
            0.0,
            1.0,
        )
        oblique_3d = (np.float32(0.68) + np.float32(0.46) * ndotl) * (np.float32(0.84) + np.float32(0.24) * macro_shade)

        # 3D intercellular clefts from elevation difference e1 - e2
        cleft_scale = np.float32(max(1.5, self._cell_spacing * 0.30))
        cleft_margin = np.where(e2 > np.float32(-1e5), np.maximum(np.float32(0.0), e1 - e2), cleft_scale)
        ct = np.clip(cleft_margin / cleft_scale, 0.0, 1.0)
        cleft_smooth = ct * ct * (np.float32(3.0) - np.float32(2.0) * ct)

        rim_t = np.clip(dome / np.float32(0.42), 0.0, 1.0)
        rim_smooth = rim_t * rim_t * (np.float32(3.0) - np.float32(2.0) * rim_t)

        wall_T = np.float32(0.76) + np.float32(0.24) * (cleft_smooth * rim_smooth)
        nuc_shadow = np.float32(1.0) - np.float32(0.08) * np.exp(-nuc_d2 * np.float32(3.6))
        cyto_grain = np.float32(1.0) + np.float32(0.065) * fine_tex

        tone_map = np.ones((out_h, out_w), dtype=np.float32)
        if np.any(in_cell):
            tone_map[in_cell] = np.float32(0.50) + np.float32(0.50) * self._cell_bf_tone[cid[in_cell]]

        cell_T = np.where(
            in_cell,
            np.float32(0.96) * wall_T * oblique_3d * nuc_shadow * cyto_grain * tone_map,
            np.float32(1.0),
        )

        # Keep front 3D cobblestone cells softly visible over the dense warm-gray necrotic center
        opacity_depth = np.clip(np.float32(1.0) - bulk_T, 0.0, 1.0)
        core_obscure = np.clip((opacity_depth - np.float32(0.38)) / np.float32(0.36), 0.0, 1.0)
        obscure_s = core_obscure * core_obscure * (np.float32(3.0) - np.float32(2.0) * core_obscure)

        effective_cell_T = cell_T * (np.float32(1.0) - np.float32(0.45) * obscure_s) + np.float32(0.84) * (
            np.float32(0.45) * obscure_s
        )
        debris_mod = np.float32(1.0) + (np.float32(0.14) * obscure_s + np.float32(0.05) * opacity_depth) * coarse_tex

        total_T = np.clip(bulk_T * effective_cell_T * debris_mod, 0.24, 1.05)
        img = bg_val * total_T

        # Soft Becke rim halo hugging the rotating 3D cobblestone silhouette
        if np.any(in_cell):
            sil_mask = in_cell.astype(np.float32)
            halo_outer = _fast_blur(sil_mask, max(2.2, 3.2 * scale))
            halo_inner = _fast_blur(sil_mask, max(0.8, 1.0 * scale))
            becke = np.clip(halo_outer - halo_inner * np.float32(0.86), 0.0, 1.0)
            becke *= np.where(in_cell, np.float32(0.08), np.float32(1.0))
            img += becke * np.float32(36.0)

        # Orbiting detached shed cells (extended depth range so they stay visible across full 3D orbit)
        self._render_shed_cells_bf(img, x0, y0, scale, out_h, out_w, 0.0, bg_val, fine_tex, max_dz=R * 1.8)

        psf = 0.50 * (scale ** 0.38)
        if psf > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf)
        return np.clip(img, 0.0, 255.0)

    def _render_calcein_3d_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Render translucent 3D volumetric Calcein-AM live shell (Fresnel limb + front/back parallax)."""
        R = max(self.radius, 1.0)
        img = np.zeros((out_h, out_w), dtype=np.float32)
        cell_x, cell_y, cell_z, _, _, _, _, _, _, R_mat = self._get_view_coords()

        pen = self._calcein_penetration_factor()
        depth_atten = self._depth_attenuation(cell_z)
        eff_cal = self._calcein * (np.float32(0.32) + np.float32(0.88) * pen) * depth_atten * self._cell_maturation

        # 1) Back-hemisphere translucent live shell (soft depth-blurred opposite-parallax cue!)
        back_idx = np.flatnonzero((eff_cal > 8.0) & (cell_z > np.float32(R * 0.04)))
        if len(back_idx) > 0:
            bh, bw = max(32, out_h // 2), max(32, out_w // 2)
            b_scale = scale * 0.5
            back_buf = np.zeros((bh, bw), dtype=np.float32)
            # Sort back-to-front
            order_b = np.argsort(-cell_z[back_idx])
            back_idx = back_idx[order_b]
            for idx in back_idx:
                uc = int(round((float(cell_x[idx]) - x0) * b_scale))
                vc = int(round((float(cell_y[idx]) - y0) * b_scale))
                rp = max(2, int(round(float(self._cell_radius[idx]) * b_scale * 1.05)))
                if -rp <= uc < bw + rp and -rp <= vc < bh + rp:
                    # Stronger near the limb, softly attenuated deeper behind the core
                    z_frac = np.clip((float(cell_z[idx]) + R) / (2.0 * R), 0.0, 1.0)
                    r_perp_c = math.hypot(float(cell_x[idx]) - self._cx, float(cell_y[idx]) - self._cy)
                    limb_w = 0.24 + 0.55 * min(1.0, (r_perp_c / R) ** 2)
                    val = float(eff_cal[idx]) * (0.42 - 0.16 * z_frac) * limb_w
                    cv2.circle(back_buf, (uc, vc), rp, float(val), -1)
            back_buf = _fast_blur(back_buf, max(1.8, 2.5 * b_scale))
            img += cv2.resize(back_buf, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        # 2) Front-hemisphere crisp 3D cobblestone live shell (shared z-buffered geometry)
        geom = self._get_volumetric_3d_geometry(x0, y0, fov_world, scale, out_h, out_w)
        e1 = geom["e1"]
        e2 = geom["e2"]
        cid = geom["cid"]
        dome = geom["dome"]
        lx = geom["lx"]
        ly = geom["ly"]
        nuc_d2 = geom["nuc_d2"]

        in_cell = cid >= 0
        if np.any(in_cell):
            cell_sig = np.zeros((out_h, out_w), dtype=np.float32)
            cell_sig[in_cell] = eff_cal[cid[in_cell]]
            live_px = cell_sig > 1.0
            if np.any(live_px):
                wx, wy = self._world_grid_xy(x0, y0, scale, out_h, out_w)
                dx_w = (wx - np.float32(self._cx))[None, :]
                dy_w = (wy - np.float32(self._cy))[:, None]
                z_surf = np.where(in_cell, -e1, np.float32(0.0))
                fine_tex = self._sample_object_texture(self._fine_tex, dx_w, dy_w, z_surf, R_mat, tex_scale=1.22)

                # 3D Fresnel / hollow-shell limb weighting:
                # Tangential limb glows bright emerald; front cap over necrotic core is glassy-translucent
                # so individual front-surface cobblestone cells sweep across while letting crimson core glow vividly!
                r_norm = np.clip(np.hypot(dx_w, dy_w) / np.float32(R), 0.0, 1.15)
                limb_t = np.clip((r_norm - np.float32(0.36)) / np.float32(0.56), 0.0, 1.0)
                limb_smooth = limb_t * limb_t * (np.float32(3.0) - np.float32(2.0) * limb_t)
                shell_trans = np.float32(0.28) + np.float32(0.84) * limb_smooth

                # 3D directional dome lighting
                nx_s = np.clip(dx_w / np.float32(R), -1.0, 1.0)
                ny_s = np.clip(dy_w / np.float32(R), -1.0, 1.0)
                nz_s = -np.sqrt(np.maximum(np.float32(0.04), np.float32(1.0) - nx_s * nx_s - ny_s * ny_s))
                nx_c = np.float32(0.42) * nx_s + np.float32(0.58) * lx
                ny_c = np.float32(0.42) * ny_s + np.float32(0.58) * ly
                nz_c = np.float32(0.42) * nz_s - np.float32(0.58) * dome
                n_len = np.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c + np.float32(1e-6))
                ndotl = np.clip(
                    (nx_c * np.float32(-0.38) + ny_c * np.float32(-0.34) + nz_c * np.float32(-0.86)) / n_len,
                    0.0,
                    1.0,
                )
                dome_3d = np.float32(0.66) + np.float32(0.44) * ndotl

                # Crisp 3D intercellular clefts
                cleft_scale = np.float32(max(1.4, self._cell_spacing * 0.25))
                cleft_margin = np.where(e2 > np.float32(-1e5), np.maximum(np.float32(0.0), e1 - e2), cleft_scale)
                ct = np.clip(cleft_margin / cleft_scale, 0.0, 1.0)
                cleft_smooth = ct * ct * (np.float32(3.0) - np.float32(2.0) * ct)

                rim_t = np.clip(dome / np.float32(0.36), 0.0, 1.0)
                rim_smooth = rim_t * rim_t * (np.float32(3.0) - np.float32(2.0) * rim_t)

                nuc_dip = np.float32(1.0) - np.float32(0.20) * np.exp(-nuc_d2 * np.float32(4.0))
                cyto_dome = (np.float32(0.38) + np.float32(0.68) * (dome ** np.float32(0.55))) * nuc_dip * dome_3d
                cyto_grain = np.clip(np.float32(1.0) + np.float32(0.16) * fine_tex, 0.68, 1.32)
                cleft_mult = np.float32(0.16) + np.float32(0.84) * cleft_smooth

                front_cal = np.where(
                    live_px,
                    cell_sig * shell_trans * cyto_dome * cleft_mult * rim_smooth * cyto_grain,
                    np.float32(0.0),
                )

                # Soft 3D fluorescence rim bloom
                wf_halo = np.float32(0.15) * _fast_blur(front_cal, max(2.2, 3.4 * scale))
                cleft_occ = np.where(live_px, np.float32(0.48) + np.float32(0.52) * cleft_smooth, np.float32(1.0))
                img = img * cleft_occ + front_cal + wf_halo

        psf = 0.56 * (scale ** 0.38)
        if psf > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf)
        return np.clip(img, 0.0, 255.0)

    def _render_pi_3d_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Render full-3D depth-cued PI+ necrotic core + orbiting outer apoptotic nuclei."""
        R = max(self.radius, 1.0)
        img = np.zeros((out_h, out_w), dtype=np.float32)
        cell_x, cell_y, cell_z, nuc_dx, nuc_dy, nuc_dz, shed_x, shed_y, shed_z, _ = self._get_view_coords()

        pi_load = self._pi_loading()
        depth_atten = self._depth_attenuation(cell_z)
        eff_pi = self._pi * pi_load * depth_atten

        pi_idx = np.flatnonzero(eff_pi > 8.0)
        if len(pi_idx) == 0 and not np.any(self._shed_pi > 8.0):
            return img

        if len(pi_idx) > 0:
            nx_all = cell_x[pi_idx] + nuc_dx[pi_idx]
            ny_all = cell_y[pi_idx] + nuc_dy[pi_idx]
            nz_all = cell_z[pi_idx] + nuc_dz[pi_idx]
            nr_all = self._nuc_radius[pi_idx]
            ep_all = eff_pi[pi_idx]

            # 1) Soft rotated 3D volumetric crimson core scatter glow (quarter-res)
            qh, qw = max(32, out_h // 4), max(32, out_w // 4)
            q_scale = scale * 0.25
            ux_q = ((nx_all - np.float32(x0)) * np.float32(q_scale)).astype(np.int32)
            uy_q = ((ny_all - np.float32(y0)) * np.float32(q_scale)).astype(np.int32)
            in_q = (ux_q >= 0) & (ux_q < qw) & (uy_q >= 0) & (uy_q < qh)
            if np.any(in_q):
                z_f = np.clip((nz_all[in_q] + np.float32(R)) / np.float32(2.0 * R), 0.0, 1.0)
                w_glow = ep_all[in_q] * (np.float32(1.0) - np.float32(0.45) * z_f)
                glow_q = np.zeros((qh, qw), dtype=np.float32)
                np.add.at(glow_q, (uy_q[in_q], ux_q[in_q]), w_glow)
                norm_g = np.float32(0.048 / max(0.25, (scale * 0.65) ** 1.35))
                glow_q = _fast_blur(glow_q * norm_g, max(2.6, 3.6 * scale * 0.5))
                glow_q = np.float32(72.0) * (glow_q / (glow_q + np.float32(48.0)))
                img += cv2.resize(glow_q, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            # 2) All 3D PI+ nuclei sorted back-to-front with depth-cued sharpness & brightness
            margin = 16.0
            in_xy = (
                (nx_all >= x0 - margin)
                & (nx_all <= x0 + fov_world + margin)
                & (ny_all >= y0 - margin)
                & (ny_all <= y0 + fov_world + margin)
            )
            vis_local = np.flatnonzero(in_xy)
            if len(vis_local) > 0:
                order = np.argsort(-nz_all[vis_local])
                vis_local = vis_local[order]

                nuc_buf = np.zeros((out_h, out_w), dtype=np.float32)
                for m in vis_local:
                    idx = int(pi_idx[m])
                    nz_m = float(nz_all[m])
                    r_w = float(nr_all[m])
                    # 0.0 = front surface (-R), 1.0 = back surface (+R)
                    d_frac = float(np.clip((nz_m + R) / (2.0 * R), 0.0, 1.0))
                    # Front nuclei are razor-sharp & bright; deep back nuclei soften & dim slightly
                    blur_expand = 1.0 + 0.55 * (d_frac ** 1.35)
                    r_px = max(1.3, r_w * 0.92 * blur_expand * scale)
                    depth_gain = 1.38 - 0.72 * (d_frac ** 1.15)
                    amp = min(265.0, float(ep_all[m]) * depth_gain)
                    if amp < 8.0:
                        continue

                    uc = (float(nx_all[m]) - x0) * scale
                    vc = (float(ny_all[m]) - y0) * scale
                    pad = int(math.ceil(r_px * 2.0)) + 1
                    ix0 = max(0, int(math.floor(uc)) - pad)
                    ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
                    iy0 = max(0, int(math.floor(vc)) - pad)
                    iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue

                    dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
                    dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
                    ca = float(self._nuc_cos[idx])
                    sa = float(self._nuc_sin[idx])
                    xr = dx_v[None, :] * ca - dy_v[:, None] * sa
                    yr = dx_v[None, :] * sa + dy_v[:, None] * ca
                    inv_a = np.float32(1.0 / r_px)
                    inv_b = np.float32(1.0 / max(1.0, r_px * float(self._nuc_aspect[idx])))
                    d2 = (xr * inv_a) ** 2 + (yr * inv_b) ** 2

                    # Front nuclei get crisp super-Gaussian; back nuclei get softer Gaussian
                    exp_p = np.float32(1.45 - 0.45 * d_frac)
                    spot = np.float32(amp) * np.exp(-np.float32(0.95) * (d2 ** exp_p))
                    # Alpha-over back-to-front blend preserves depth occlusion of front over back!
                    alpha = np.clip(spot / np.float32(255.0), 0.0, 0.92)
                    sub = nuc_buf[iy0:iy1, ix0:ix1]
                    nuc_buf[iy0:iy1, ix0:ix1] = sub * (np.float32(1.0) - alpha * np.float32(0.65)) + spot * np.float32(0.88)

                img += np.minimum(nuc_buf, np.float32(255.0))

        # 3) Orbiting PI+ shed cells outside the spheroid
        for k in range(len(shed_x)):
            if self._shed_pi[k] < 10.0:
                continue
            d_frac = float(np.clip((float(shed_z[k]) + R * 1.4) / (2.8 * R), 0.0, 1.0))
            uc = (float(shed_x[k]) - x0) * scale
            vc = (float(shed_y[k]) - y0) * scale
            r_px = max(1.1, float(self._shed_r[k]) * (0.42 + 0.25 * d_frac) * scale)
            atten = 1.05 - 0.55 * d_frac
            pad = int(math.ceil(r_px * 2.2)) + 1
            ix0 = max(0, int(math.floor(uc)) - pad)
            ix1 = min(out_w, int(math.ceil(uc)) + pad + 1)
            iy0 = max(0, int(math.floor(vc)) - pad)
            iy1 = min(out_h, int(math.ceil(vc)) + pad + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            dx_v = np.arange(ix0, ix1, dtype=np.float32) - np.float32(uc)
            dy_v = np.arange(iy0, iy1, dtype=np.float32) - np.float32(vc)
            d2 = (dx_v[None, :] ** 2 + dy_v[:, None] ** 2) / np.float32(r_px * r_px)
            spot = np.float32(float(self._shed_pi[k]) * atten) * np.exp(-np.float32(1.15) * d2)
            np.maximum(img[iy0:iy1, ix0:ix1], spot, out=img[iy0:iy1, ix0:ix1])

        psf = 0.46 * (scale ** 0.35)
        if psf > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf)
        return np.clip(img, 0.0, 255.0)

    def render_3d_view(
        self,
        mode: int = 0,
        yaw: float | None = None,
        pitch: float | None = None,
        roll: float | None = None,
        degrees: bool = False,
        exposure: float = 50.0,
        intensity: float = 1.0,
        apply_optics: bool = True,
    ) -> np.ndarray:
        """Render a single-channel 3D volumetric view at (yaw, pitch, roll) without disturbing state."""
        old_yaw, old_pitch, old_roll = self._rot_yaw, self._rot_pitch, self._rot_roll
        old_vol = self._volumetric_3d
        old_mode = self.mode
        try:
            self._volumetric_3d = True
            self.mode = int(mode)
            if yaw is not None or pitch is not None or roll is not None:
                y_val = old_yaw if yaw is None else (math.radians(yaw) if degrees else float(yaw))
                p_val = old_pitch if pitch is None else (math.radians(pitch) if degrees else float(pitch))
                r_val = old_roll if roll is None else (math.radians(roll) if degrees else float(roll))
                self.set_rotation(y_val, p_val, r_val, degrees=False)
            vp = self._render_viewport(self.mode)
            if apply_optics:
                return self._apply_optics_and_exposure(vp, exposure, intensity)
            return self._apply_exposure(vp, exposure, intensity)
        finally:
            self.mode = old_mode
            self._volumetric_3d = old_vol
            self.set_rotation(old_yaw, old_pitch, old_roll, degrees=False)

    def render_3d_live_dead(
        self,
        yaw: float | None = None,
        pitch: float | None = None,
        roll: float | None = None,
        degrees: bool = False,
        exposure: float = 52.0,
        intensity: float = 1.0,
        apply_optics: bool = True,
    ) -> np.ndarray:
        """Render an RGB (H, W, 3) uint8 3D volumetric Live/Dead merge (Calcein-AM + PI)."""
        cal = self.render_3d_view(
            mode=1, yaw=yaw, pitch=pitch, roll=roll, degrees=degrees,
            exposure=exposure, intensity=intensity, apply_optics=apply_optics,
        )
        pi = self.render_3d_view(
            mode=2, yaw=yaw, pitch=pitch, roll=roll, degrees=degrees,
            exposure=exposure, intensity=intensity, apply_optics=apply_optics,
        )
        fc = np.clip(cal.astype(np.float32) / 255.0, 0.0, 1.0)
        fp = np.clip(pi.astype(np.float32) / 255.0, 0.0, 1.0)
        rgb = np.zeros((*cal.shape, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(fc * 18.0 + fp * 255.0, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(fc * 245.0 + fp * 24.0, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(fc * 58.0 + fp * 20.0, 0, 255).astype(np.uint8)
        return rgb

    # ── Direct Viewport Dispatch + SimBase Compatibility ─────────────────

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Render active channel directly at viewport resolution (float32)."""
        if mode in self._extra_channels:
            extra_img = self._extra_channels[mode].get("image")
            if extra_img is not None:
                return self._crop_fov(extra_img).astype(np.float32)
            render_fn = self._extra_channels[mode].get("render_fn")
            if callable(render_fn):
                return self._crop_fov(render_fn()).astype(np.float32)

        x0, y0, fov_world, scale = self._viewport_world_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height

        if self._volumetric_3d:
            if mode == 1:
                return self._render_calcein_3d_viewport(x0, y0, fov_world, scale, out_h, out_w)
            if mode == 2:
                return self._render_pi_3d_viewport(x0, y0, fov_world, scale, out_h, out_w)
            return self._render_bf_3d_viewport(x0, y0, fov_world, scale, out_h, out_w)

        if mode == 1:
            return self._render_calcein_viewport(x0, y0, fov_world, scale, out_h, out_w)
        if mode == 2:
            return self._render_pi_viewport(x0, y0, fov_world, scale, out_h, out_w)
        return self._render_bf_viewport(x0, y0, fov_world, scale, out_h, out_w)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """SimBase abstract hook: return full-world BGR uint8 image."""
        w, h = self.width, self.height
        if mode == 1:
            gray = self._render_calcein_viewport(0.0, 0.0, float(w), 1.0, h, w)
        elif mode == 2:
            gray = self._render_pi_viewport(0.0, 0.0, float(w), 1.0, h, w)
        elif mode in self._extra_channels:
            extra = self._extra_channels[mode].get("image")
            if extra is not None:
                return extra if extra.ndim == 3 else cv2.cvtColor(extra, cv2.COLOR_GRAY2BGR)
            gray = self._render_bf_viewport(0.0, 0.0, float(w), 1.0, h, w)
        else:
            gray = self._render_bf_viewport(0.0, 0.0, float(w), 1.0, h, w)
        u8 = np.clip(gray, 0.0, 255.0).astype(np.uint8)
        if self.internal_scale > 1:
            u8 = cv2.resize(u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    # ── Optics, Defocus, Linear Exposure & Fast sCMOS Noise ──────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply mechanical Z-drift blur only (intentional Z-sectioning is native 3D)."""
        drift = abs(float(getattr(self, "tissue_z", 0.0)))
        half_dof = float(self._dof) * 0.5
        if drift <= half_dof:
            return img
        sigma = min((drift - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5), 28.0)
        if sigma < 0.3:
            return img
        return _fast_blur(img.astype(np.float32), sigma)

    def _vignette_map(self, h: int, w: int, mode: int) -> np.ndarray:
        """Cached off-center Köhler / epi-illumination vignetting map."""
        key = (h, w, 0 if mode == 0 else 1)
        vig = self._vignette_cache.get(key)
        if vig is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            # Subtle off-center hotspot like a real aligned Köhler condenser / epi lamp
            cx, cy = (0.08, -0.07) if mode == 0 else (-0.05, 0.06)
            strength = 0.085 if mode == 0 else 0.075
            r2 = ((xx - w * 0.5) / (w * 0.5) - cx) ** 2 + ((yy - h * 0.5) / (h * 0.5) - cy) ** 2
            vig = np.clip(1.0 - strength * r2, 0.76, 1.0).astype(np.float32)
            self._vignette_cache[key] = vig
        return vig

    def _hot_pixels(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        """Fixed camera hot pixels (dark current grows with exposure)."""
        key = (h, w)
        entry = self._hot_pixel_cache.get(key)
        if entry is None:
            rng = np.random.default_rng(self._seed + 20260924 + h)
            n = max(1, int(1.0e-4 * h * w))
            idx = rng.choice(h * w, n, replace=False)
            amp = rng.uniform(8.0, 26.0, n).astype(np.float32)
            entry = (idx, amp)
            self._hot_pixel_cache[key] = entry
        return entry

    def _sample_noise(self, h: int, w: int) -> np.ndarray:
        """Fast stochastic Gaussian noise slice from preallocated pool (~0.1 ms)."""
        ph, pw = self._noise_pool.shape
        if h <= ph and w <= pw:
            oy = int(self._noise_rng.integers(0, ph - h + 1))
            ox = int(self._noise_rng.integers(0, pw - w + 1))
            return self._noise_pool[oy : oy + h, ox : ox + w]
        return self._noise_rng.standard_normal((h, w)).astype(np.float32)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Linear (exposure / 50.0) * intensity scaling (unclamped, intensity=0 -> dark)."""
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        return np.clip(viewport.astype(np.float32) * np.float32(scale), 0.0, 255.0).astype(np.uint8)

    def _apply_optics_and_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """Apply off-center Köhler vignetting, linear (exposure/50)*intensity scaling,
        optional photobleaching, camera dark offset, hot pixels, and sCMOS noise."""
        h, w = viewport.shape[:2]
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        noise = self._sample_noise(h, w)

        # Dark frame fast path: intensity == 0 or exposure == 0 -> dark camera readout only
        if scale <= 1e-6:
            out = np.float32(2.0) + noise * np.float32(1.35)
            np.clip(out, 0.0, 255.0, out=out)
            return out.astype(np.uint8)

        # Photobleaching support if enabled on fluorescence pipeline
        pipe = self._pipeline.get(self.mode)
        f = viewport.astype(np.float32, copy=True)
        if pipe is not None and self.mode > 0 and pipe.photobleach_rate > 0:
            pipe._total_exposure += float(exposure)
            bleach_factor = math.exp(-pipe.photobleach_rate * pipe._total_exposure * 0.02)
            f *= np.float32(bleach_factor)

        # Vignetting + linear exposure/intensity gain
        vig = self._vignette_map(h, w, self.mode)
        f *= np.float32(scale) * vig

        # Subtle camera hot pixels + live sCMOS dark offset (never pure clipped zero)
        if self.mode > 0:
            idx, amp = self._hot_pixels(h, w)
            f.reshape(-1)[idx] += amp * np.float32(exposure / 50.0)
            f += np.float32(4.2)
            # sCMOS read + photon shot noise
            sigma = np.float32(1.65) + np.float32(0.24) * np.sqrt(np.maximum(f, np.float32(0.0)))
        else:
            # Brightfield: clean low-noise sCMOS readout
            sigma = np.float32(1.25) + np.float32(0.14) * np.sqrt(np.maximum(f, np.float32(0.0)))

        f += noise * sigma
        np.clip(f, 0.0, 255.0, out=f)
        return f.astype(np.uint8)

    def snap_frame(
        self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs
    ) -> np.ndarray:
        """Capture a pure monochrome (H, W) uint8 sensor frame."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        viewport = self._render_viewport(self.mode)
        viewport = self._apply_defocus(viewport)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)
        viewport = self._apply_lightsheet_envelope(viewport)
        viewport = self._apply_sim_pattern(viewport)
        viewport = self._apply_optics_and_exposure(viewport, exposure, intensity)
        return self._finalize_output(viewport)

    # ── Dynamics: Growth, Drug Response, Perfusion & Temperature ─────────

    def enable_growth(self, growth_rate: float = 1.5, rim_thickness: float | None = None):
        """Enable spheroid growth dynamics."""
        self._growth_enabled = True
        self._growth_rate = float(growth_rate)
        self._rim_thickness = float(rim_thickness) if rim_thickness is not None else (
            self.radius - self._quiescent_r
        )

    def _temp_growth_factor(self) -> float:
        """Temperature-dependent growth factor (Q10 ~ 2.0, optimal 37°C)."""
        temp = self._get_temperature()
        if temp < 10.0:
            return 0.05
        factor = 2.0 ** ((temp - 37.0) / 10.0)
        if temp > 42.0:
            factor *= max(0.05, 1.0 - (temp - 42.0) * 0.3)
        return float(factor)

    def _sync_perfusion_device(self):
        """Sync optional Perfusion state device with drug state."""
        perf = self.state_devices.get("Perfusion") if hasattr(self, "state_devices") else None
        if not perf:
            return
        label = (perf.get("label") or perf.get("Label") or "").strip().lower()
        if not label or label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label
        if label in self._drug_profiles:
            self.apply_drug(label)
        elif label in ("pbs", "control", "media", "medium", "none", "off", "wash", "washout"):
            self.remove_drug()

    def step(self, dt: float = 1.0):
        """Advance spheroid growth, shed-cell drift, and drug kinetics smoothly by dt."""
        dt = float(dt)
        self._sync_perfusion_device()
        self._accumulate_z_drift(dt)
        temp_factor = self._temp_growth_factor()
        self._update_drug_effect(dt)

        # Gentle Brownian/convective drift of detached shed cells (smooth at any dt)
        if len(self._shed_x) > 0:
            self._shed_x += self._shed_drift_vx * np.float32(dt)
            self._shed_y += self._shed_drift_vy * np.float32(dt)
            # Keep shed cells softly outside the spheroid rim
            sdx = self._shed_x - np.float32(self._cx)
            sdy = self._shed_y - np.float32(self._cy)
            sdist = np.hypot(sdx, sdy)
            min_d = np.float32(self.radius * 1.07)
            too_close = sdist < min_d
            if np.any(too_close):
                push = min_d / np.maximum(sdist[too_close], np.float32(1e-4))
                self._shed_x[too_close] = np.float32(self._cx) + sdx[too_close] * push
                self._shed_y[too_close] = np.float32(self._cy) + sdy[too_close] * push
            # Reflect shed cells at arena (and optional well) bounds so they never drift to infinity
            margin = np.float32(8.0)
            hi_x = np.float32(self.width - 8.0)
            hi_y = np.float32(self.height - 8.0)
            hit_lo_x = self._shed_x < margin
            hit_hi_x = self._shed_x > hi_x
            hit_lo_y = self._shed_y < margin
            hit_hi_y = self._shed_y > hi_y
            if np.any(hit_lo_x):
                self._shed_x[hit_lo_x] = margin
                self._shed_drift_vx[hit_lo_x] = np.abs(self._shed_drift_vx[hit_lo_x])
            if np.any(hit_hi_x):
                self._shed_x[hit_hi_x] = hi_x
                self._shed_drift_vx[hit_hi_x] = -np.abs(self._shed_drift_vx[hit_hi_x])
            if np.any(hit_lo_y):
                self._shed_y[hit_lo_y] = margin
                self._shed_drift_vy[hit_lo_y] = np.abs(self._shed_drift_vy[hit_lo_y])
            if np.any(hit_hi_y):
                self._shed_y[hit_hi_y] = hi_y
                self._shed_drift_vy[hit_hi_y] = -np.abs(self._shed_drift_vy[hit_hi_y])
            wb = getattr(self, "_well_boundary", None)
            if wb is not None:
                sx_new, sy_new, vx_new, vy_new, _ = wb.reflect_velocities(
                    self._shed_x, self._shed_y,
                    self._shed_drift_vx, self._shed_drift_vy,
                    margin=8.0,
                )
                self._shed_x = sx_new.astype(np.float32)
                self._shed_y = sy_new.astype(np.float32)
                self._shed_drift_vx = vx_new.astype(np.float32)
                self._shed_drift_vy = vy_new.astype(np.float32)

        # Smoothly relax fluorescence intensities & newborn cell maturation (no 1-frame popping!)
        relax = float(1.0 - math.exp(-0.65 * max(dt, 0.0)))
        if relax > 0.0:
            self._calcein += np.float32(relax) * (self._calcein_target - self._calcein)
            self._pi += np.float32(relax) * (self._pi_target - self._pi)
            if np.any(self._cell_maturation < 0.999):
                self._cell_maturation = np.minimum(
                    np.float32(1.0),
                    self._cell_maturation + np.float32(0.55 * dt),
                )

        if not self._growth_enabled:
            if self._drug_active or self._drug_washing_out:
                self._apply_drug_killing(dt)
            self._time += dt
            self._geom_version += 1
            return

        old_radius = self.radius
        effective_rate = self._growth_rate * temp_factor
        if self._drug_effect > 0:
            profile = self._drug_profiles.get(self._drug_name, {})
            inhibit = profile.get("growth_inhibit", 0.0)
            effective_rate *= 1.0 - inhibit * self._drug_effect
        max_r = float(getattr(self, "_max_radius", min(self.width, self.height) * 0.42))
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            max_r = min(max_r, float(min(wb.half_x, wb.half_y)) * 0.85)
        self.radius = min(self.radius + max(0.0, effective_rate) * dt, max_r)

        # Maintain constant viable layer thickness (oxygen diffusion limit)
        viable_thickness = old_radius - self._necrotic_r
        self._necrotic_r = max(0.0, self.radius - viable_thickness)
        self._quiescent_r = max(self._necrotic_r, self.radius - self._rim_thickness)

        # Gently push outermost proliferating cells slightly outward as spheroid expands
        if old_radius > 1e-4 and self.radius > old_radius:
            dr = self.radius - old_radius
            outer_frac = np.clip((self._cell_dist - self._quiescent_r * 0.8) / max(old_radius * 0.5, 1.0), 0.0, 1.0)
            inv_d = 1.0 / np.maximum(self._cell_dist, 1e-4)
            shift = np.float32(0.45 * dr) * outer_frac
            self._cell_x += (self._cell_x - np.float32(self._cx)) * inv_d * shift
            self._cell_y += (self._cell_y - np.float32(self._cy)) * inv_d * shift
            self._cell_z += self._cell_z * inv_d * shift

        # Smooth fractional cell-addition accumulator (identical density at dt=0.2 vs dt=1.0!)
        old_vol = (4.0 / 3.0) * math.pi * (old_radius ** 3)
        new_vol = (4.0 / 3.0) * math.pi * (self.radius ** 3)
        vol_inc = max(0.0, new_vol - old_vol)
        cell_vol = (self._cell_spacing ** 3) / math.sqrt(2.0)
        self._new_cell_accum += vol_inc / max(cell_vol, 1.0)
        n_new = min(int(self._new_cell_accum), 120)
        max_cells = int(getattr(self, "_max_cells", 6000))
        remaining_cap = max(0, max_cells - len(self._cell_x))
        n_new = min(n_new, remaining_cap)
        if n_new > 0:
            self._new_cell_accum -= n_new
            self._add_rim_cells(n_new)
        elif remaining_cap == 0:
            self._new_cell_accum = 0.0

        self._reclassify_cells()

        if self._drug_effect > 0:
            self._apply_drug_killing(dt)

        self._time += dt
        self._geom_version += 1

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step."""
        self.step(dt)

    def _add_rim_cells(self, n_new: int):
        """Add new close-packed cells in the expanding outer proliferating shell."""
        rng = self._rng
        inner_r = max(self._quiescent_r, self.radius - self._cell_spacing * 1.15)
        outer_r = self.radius
        a = self._cell_spacing

        new_pts = []
        while len(new_pts) < n_new:
            batch = rng.uniform(-outer_r * 1.08, outer_r * 1.08, size=(n_new * 6, 3)).astype(np.float32)
            br = np.linalg.norm(batch, axis=1)
            binv = 1.0 / np.maximum(br, 1e-5)
            bmod = self._shape_mod_3d(batch[:, 0] * binv, batch[:, 1] * binv, batch[:, 2] * binv)
            local_outer = outer_r * (1.0 + bmod) - 0.25 * a
            local_inner = inner_r * (1.0 + bmod)
            valid = batch[(br >= local_inner) & (br < local_outer)]
            new_pts.extend(valid[: n_new - len(new_pts)])

        pts = np.asarray(new_pts[:n_new], dtype=np.float32)
        dists = np.linalg.norm(pts, axis=1).astype(np.float32)
        inv_d = 1.0 / np.maximum(dists, 1e-5)
        ux, uy, uz = pts[:, 0] * inv_d, pts[:, 1] * inv_d, pts[:, 2] * inv_d
        core_mod = self._shape_mod_3d(ux, uy, uz, is_core=True)
        surf_mod = self._shape_mod_3d(ux, uy, uz, is_core=False)

        new_r = (a * rng.uniform(0.51, 0.65, n_new)).astype(np.float32)
        new_aspect = rng.uniform(0.84, 1.0, n_new).astype(np.float32)
        new_angle = rng.uniform(0.0, np.pi, n_new).astype(np.float32)
        new_gain = np.clip(rng.lognormal(0.0, 0.22, n_new), 0.52, 1.55).astype(np.float32)
        new_bf_tone = rng.uniform(0.84, 1.15, n_new).astype(np.float32)
        nuc_off = new_r * 0.20
        new_nuc_r = np.clip(new_r * rng.uniform(0.29, 0.42, n_new), 1.35, 3.1).astype(np.float32)
        new_nuc_angle = rng.uniform(0.0, np.pi, n_new).astype(np.float32)
        new_jitter = rng.normal(0.0, 0.085, n_new).astype(np.float32)

        self._cell_x = np.append(self._cell_x, pts[:, 0] + np.float32(self._cx))
        self._cell_y = np.append(self._cell_y, pts[:, 1] + np.float32(self._cy))
        self._cell_z = np.append(self._cell_z, pts[:, 2])
        self._cell_dist = np.append(self._cell_dist, dists)
        self._cell_radius = np.append(self._cell_radius, new_r)
        self._cell_aspect = np.append(self._cell_aspect, new_aspect)
        self._cell_angle = np.append(self._cell_angle, new_angle)
        self._cell_cos = np.append(self._cell_cos, np.cos(-new_angle).astype(np.float32))
        self._cell_sin = np.append(self._cell_sin, np.sin(-new_angle).astype(np.float32))
        self._cell_gain = np.append(self._cell_gain, new_gain)
        self._cell_bf_tone = np.append(self._cell_bf_tone, new_bf_tone)
        # Newborn cells start at 65% radius and mature smoothly over ~0.8 time units
        self._cell_maturation = np.append(self._cell_maturation, np.full(n_new, 0.65, dtype=np.float32))

        self._nuc_dx = np.append(self._nuc_dx, (rng.uniform(-1.0, 1.0, n_new) * nuc_off).astype(np.float32))
        self._nuc_dy = np.append(self._nuc_dy, (rng.uniform(-1.0, 1.0, n_new) * nuc_off).astype(np.float32))
        self._nuc_dz = np.append(self._nuc_dz, (rng.uniform(-0.6, 0.6, n_new) * nuc_off).astype(np.float32))
        self._nuc_radius = np.append(self._nuc_radius, new_nuc_r)
        self._nuc_aspect = np.append(self._nuc_aspect, rng.uniform(0.75, 1.0, n_new).astype(np.float32))
        self._nuc_angle = np.append(self._nuc_angle, new_nuc_angle)
        self._nuc_cos = np.append(self._nuc_cos, np.cos(-new_nuc_angle).astype(np.float32))
        self._nuc_sin = np.append(self._nuc_sin, np.sin(-new_nuc_angle).astype(np.float32))

        self._cell_core_jitter = np.append(self._cell_core_jitter, new_jitter)
        self._cell_core_scale = np.append(self._cell_core_scale, (1.0 + core_mod + new_jitter).astype(np.float32))
        self._cell_surf_scale = np.append(self._cell_surf_scale, (1.0 + surf_mod).astype(np.float32))

        self._is_necrotic = np.append(self._is_necrotic, np.zeros(n_new, dtype=bool))
        self._is_quiescent = np.append(self._is_quiescent, np.zeros(n_new, dtype=bool))
        self._is_proliferating = np.append(self._is_proliferating, np.ones(n_new, dtype=bool))
        self._is_apoptotic = np.append(self._is_apoptotic, np.zeros(n_new, dtype=bool))

        cal_new = (rng.uniform(175.0, 225.0, n_new) * new_gain).clip(90.0, 255.0).astype(np.float32)
        self._calcein = np.append(self._calcein, cal_new * np.float32(0.7))
        self._calcein_target = np.append(self._calcein_target, cal_new)
        self._pi = np.append(self._pi, np.zeros(n_new, dtype=np.float32))
        self._pi_target = np.append(self._pi_target, np.zeros(n_new, dtype=np.float32))
        self._gfp = np.append(self._gfp, rng.uniform(150.0, 220.0, n_new).astype(np.float32))

        self.n_cells += n_new

    def _reclassify_cells(self):
        """Reclassify cells smoothly as proliferating/quiescent/necrotic layers shift."""
        self._cell_dist = np.sqrt(
            (self._cell_x - np.float32(self._cx)) ** 2
            + (self._cell_y - np.float32(self._cy)) ** 2
            + self._cell_z ** 2
        ).astype(np.float32)

        old_necrotic = self._is_necrotic.copy()
        local_nec_r = np.maximum(0.0, self._necrotic_r * self._cell_core_scale)
        local_qui_r = np.maximum(local_nec_r, self._quiescent_r * (1.0 + 0.55 * (self._cell_core_scale - 1.0)))

        # Preserve drug-killed necrotic cells even if outside core radius
        self._is_necrotic = old_necrotic | (self._cell_dist < local_nec_r)
        self._is_quiescent = (~self._is_necrotic) & (self._cell_dist < local_qui_r)
        self._is_proliferating = (~self._is_necrotic) & (self._cell_dist >= local_qui_r)

        newly_dead = self._is_necrotic & ~old_necrotic
        if newly_dead.any():
            n_nd = int(newly_dead.sum())
            self._calcein_target[newly_dead] = 0.0
            self._pi_target[newly_dead] = self._rng.uniform(145.0, 240.0, n_nd).astype(np.float32)
            self._gfp[newly_dead] = self._rng.uniform(0.0, 15.0, n_nd).astype(np.float32)

        newly_q = self._is_quiescent & (~self._is_apoptotic) & (self._calcein_target > 135.0)
        if newly_q.any():
            n_q = int(newly_q.sum())
            self._calcein_target[newly_q] = (
                self._rng.uniform(70.0, 125.0, n_q) * self._cell_gain[newly_q]
            ).clip(35.0, 175.0).astype(np.float32)

    # ── Drug response ────────────────────────────────────────────────────

    def apply_drug(self, name: str):
        """Apply a chemotherapy drug ('cisplatin', 'doxorubicin', 'staurosporine')."""
        name = name.lower()
        if name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {name}. Available: {list(self._drug_profiles)}")
        self._drug_active = True
        self._drug_name = name
        self._drug_effect = 0.0
        self._drug_washing_out = False

    def remove_drug(self):
        """Remove drug — begins gradual washout phase."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def _update_drug_effect(self, dt: float = 1.0):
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
        """Kill cells smoothly by drug effect, state, and penetration depth."""
        if self._drug_effect <= 0:
            return
        profile = self._drug_profiles.get(self._drug_name, {})
        rng = self._rng
        eff = self._drug_effect

        pen_depth = profile.get("penetration_depth", 1e6)
        depth_from_surface = np.maximum(0.0, self.radius * self._cell_surf_scale - self._cell_dist)
        local_conc = eff * np.clip(1.0 - depth_from_surface / pen_depth, 0.0, 1.0)

        for mask_attr, rate_key in (
            ("_is_proliferating", "prolif_kill_rate"),
            ("_is_quiescent", "quiesc_kill_rate"),
        ):
            base_rate = profile.get(rate_key, 0.0)
            if base_rate <= 0:
                continue
            state_mask = getattr(self, mask_attr) & (~self._is_necrotic)
            if not np.any(state_mask):
                continue
            # Continuous hazard probability 1 - exp(-rate * conc * dt) is dt-invariant!
            kill_prob = 1.0 - np.exp(-base_rate * local_conc * max(dt, 0.0))
            killed = state_mask & (rng.random(self.n_cells) < kill_prob)
            n_killed = int(killed.sum())
            if n_killed > 0:
                self._is_necrotic[killed] = True
                getattr(self, mask_attr)[killed] = False
                self._calcein_target[killed] = 0.0
                # Immediate partial jump + smooth ramp so single dt=1 step shows clear effect
                self._calcein[killed] *= np.float32(0.35)
                pi_vals = rng.uniform(155.0, 240.0, n_killed).astype(np.float32)
                self._pi_target[killed] = pi_vals
                self._pi[killed] = np.maximum(self._pi[killed], pi_vals * np.float32(0.65))
                self._gfp[killed] = rng.uniform(0.0, 15.0, n_killed).astype(np.float32)
                self._drug_killed += n_killed

    # ── Extra channels & Reset ───────────────────────────────────────────

    def add_channel(self, mode_id, name, led, filt, render_fn):
        """Register an extra fluorescence channel."""
        self._extra_channels[mode_id] = {
            "name": name,
            "led": led,
            "filter": filt,
            "render_fn": render_fn,
            "image": None,
        }

    def reset_sample(self, seed_override: int | None = None) -> None:
        """Re-initialise spheroid biological state in place (ResetDevice hook).

        Works consistently under ``SimServer``, ``MicroscopeRig``, and
        ``setup_spheroid()`` while preserving mounted hardware device state,
        stage offset, and focal plane.
        """
        saved_devices = dict(self.state_devices)
        saved_offset = self.camera_offset.copy()
        saved_focal = self.focal_plane
        saved_obj = self.current_objectiv
        saved_mode = self.mode
        params = dict(self._init_params)
        if seed_override is not None:
            params["seed"] = seed_override
        self.__init__(**params)
        self.state_devices = saved_devices
        self.camera_offset = saved_offset
        self.focal_plane = saved_focal
        self.current_objectiv = saved_obj
        self.mode = saved_mode
        self._update_objectif()
        self._update_mode()

    def reset(self, seed: int | None = None):
        """Reset simulation state cleanly."""
        super().reset(seed)
        if seed is not None:
            self._seed = int(seed)
        self.radius = self._initial_radius
        self._necrotic_r = self.radius * self.necrotic_fraction
        self._quiescent_r = self.radius * (self.necrotic_fraction + self.quiescent_fraction)
        self._time = 0.0
        self._snap_count = 0
        self._new_cell_accum = 0.0
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_killed = 0
        self._rot_yaw = 0.0
        self._rot_pitch = 0.0
        self._rot_roll = 0.0
        self._volumetric_3d = False
        self._rng = np.random.default_rng(self._seed)
        self._noise_rng = np.random.default_rng(self._seed + 13371)
        self._init_textures_and_caches()
        self._generate_cells()

    # ── Ground truth ─────────────────────────────────────────────────────

    def get_ground_truth(self) -> dict:
        """Return ground truth measurements for quantitative evaluation."""
        z_from_center = float(self.focal_plane - self.tissue_z)

        slice_r_sq = self.radius ** 2 - z_from_center ** 2
        slice_radius = math.sqrt(max(0.0, slice_r_sq))

        nec_slice_r_sq = self._necrotic_r ** 2 - z_from_center ** 2
        nec_slice_radius = math.sqrt(max(0.0, nec_slice_r_sq))

        dz = np.abs(self._cell_z - z_from_center)
        visible = dz <= self._dof / 2.0

        n_visible = int(visible.sum())
        n_live = int((visible & ~self._is_necrotic).sum())
        n_dead = int((visible & self._is_necrotic).sum())
        viability = n_live / max(1, n_visible)

        gt = {
            "spheroid_radius": round(self.radius, 1),
            "spheroid_diameter": round(self.radius * 2.0, 1),
            "necrotic_core_radius": round(self._necrotic_r, 1),
            "necrotic_core_diameter": round(self._necrotic_r * 2.0, 1),
            "quiescent_outer_radius": round(self._quiescent_r, 1),
            "n_cells_total": int(self.n_cells),
            "n_necrotic": int(self._is_necrotic.sum()),
            "n_quiescent": int(self._is_quiescent.sum()),
            "n_proliferating": int(self._is_proliferating.sum()),
            "overall_viability": round(1.0 - float(self._is_necrotic.sum()) / max(1, self.n_cells), 3),
            "current_z": round(z_from_center, 1),
            "slice_radius": round(slice_radius, 1),
            "necrotic_slice_radius": round(nec_slice_radius, 1),
            "n_visible": n_visible,
            "n_visible_live": n_live,
            "n_visible_dead": n_dead,
            "slice_viability": round(viability, 3),
            "rot_yaw_rad": round(float(self._rot_yaw), 4),
            "rot_pitch_rad": round(float(self._rot_pitch), 4),
            "volumetric_3d": bool(self._volumetric_3d),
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
                "total_killed": int(self._drug_killed),
                "penetration_depth": round(pen, 1),
            }
        return gt

    def get_z_profile(self, n_slices: int = 20) -> list[dict]:
        """Get viability profile across Z slices from -R to +R."""
        z_values = np.linspace(-self.radius, self.radius, n_slices)
        profile = []
        for z in z_values:
            dz = np.abs(self._cell_z - z)
            visible = dz <= self._dof / 2.0
            n_vis = int(visible.sum())
            n_live = int((visible & ~self._is_necrotic).sum())
            profile.append({
                "z": round(float(z), 1),
                "n_visible": n_vis,
                "viability": round(n_live / max(1, n_vis), 3),
            })
        return profile
