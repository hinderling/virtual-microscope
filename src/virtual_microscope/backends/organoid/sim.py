"""
OrganoidSim — Photorealistic 3D Matrigel-embedded intestinal organoid backend.

Simulates a true 3D budding or cystic intestinal epithelial organoid embedded
in Matrigel hydrogel (Sato et al., Nature 2009):
  - Unified 3D signed-distance geometry (central perturbed sphere smoothly
    blended with protruding 3D crypt buds via polynomial smooth-min)
  - Continuous 3D Voronoi columnar epithelial cell packing across the entire
    organoid wall & crypt buds (radial columnar palisade in equatorial cuts;
    polygonal cobblestone/honeycomb monolayer in oblique bud tips & polar caps)
  - Central hollow lumen with 3D shed apoptotic dead-cell debris & mucin haze
  - Out-of-focus 3D dome shading & widefield out-of-plane fluorescence glow
  - True 3D Z-sectioning (pole -> equator -> pole), exact XY panning, multi-mag
    analytical zoom, linear exposure/intensity optics, and forskolin/CFTR
    lumen swelling dynamics

Channels:
  - mode 0 (brightfield): Transmitted brightfield / modulation contrast — clean
    Matrigel hydrogel, translucent thick columnar epithelial wall, soft natural
    Becke halo, apical brush border, Paneth cell granules in crypt tips, hazy
    debris-filled lumen, and 3D out-of-focus dome shading
  - mode 1 (DAPI): 3D optical-sectioned basally aligned oval chromatin-textured
    nuclei with dark nucleoli, cell-cycle intensity spread, pyknotic luminal
    debris, defocused out-of-plane nuclear glow, and sCMOS noise
  - mode 2 (E-cadherin): Polarized basolateral epithelial cell-cell junctions
    (honeycomb/palisade lateral membranes, bright apico-lateral adherens belt,
    softer basal outline), defocused out-of-plane wall glow, and sCMOS noise

Usage:
    sim = OrganoidSim(outer_radius=120, wall_thickness=20, n_cells=400, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


# ──────────────────────────────────────────────────────────────────────
# Fast optical & texture helpers
# ──────────────────────────────────────────────────────────────────────

def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 2D images using pyramid downsampling."""
    if sigma <= 0.3:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum for organic 3D crypt-bud blending."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - (0.25 * k) * h * h


def _sample_tile_grid(tex: np.ndarray, wx: np.ndarray, wy: np.ndarray,
                      scale: float = 1.0) -> np.ndarray:
    """Fast C++ cv2.remap sampling of a periodic 2D texture on a 2D grid."""
    th, tw = tex.shape
    mx = np.mod(wx * np.float32(scale), np.float32(tw))
    my = np.mod(wy * np.float32(scale), np.float32(th))
    return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _sample_tile_1d(tex: np.ndarray, wx: np.ndarray, wy: np.ndarray,
                    scale: float = 1.0) -> np.ndarray:
    """Bilinear periodic texture lookup for 1D arrays of wall pixel coords."""
    th, tw = tex.shape
    u = np.mod(wx * np.float32(scale), np.float32(tw))
    v = np.mod(wy * np.float32(scale), np.float32(th))
    x0 = u.astype(np.int32)
    y0 = v.astype(np.int32)
    fx = u - x0
    fy = v - y0
    x1 = (x0 + 1) % tw
    y1 = (y0 + 1) % th
    return (tex[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + tex[y0, x1] * fx * (1.0 - fy)
            + tex[y1, x0] * (1.0 - fx) * fy
            + tex[y1, x1] * fx * fy)


class OrganoidSim(SimBase):
    """3D hollow/budding intestinal organoid simulation with true Z-stacking."""

    continuous = True

    def __init__(self, outer_radius=120, wall_thickness=20, n_cells=400,
                 n_buds=0, world_size=512, seed=42,
                 viewport_width=512, viewport_height=512,
                 internal_scale: int = 1,
                 lumen_opacity: float = 0.6):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,
                ("TagGFP2(483/506)", "GREEN"): 2,
            },
        )

        self.outer_radius = float(outer_radius)
        self.wall_thickness = float(wall_thickness)
        self.inner_radius = float(outer_radius - wall_thickness)
        self.n_cells = int(n_cells)
        self.n_buds = int(n_buds)
        self.morphology = "budded" if self.n_buds > 0 else "cystic"
        self.lumen_opacity = float(max(0.0, min(1.0, lumen_opacity)))
        self._seed = int(seed)

        # Override DOF table entry for 20x
        self._dof_table[20] = 3.0

        # Baseline geometry for swelling & scaling
        self._initial_outer_radius = float(outer_radius)
        self._initial_inner_radius = float(outer_radius - wall_thickness)
        self._initial_wall_thickness = float(wall_thickness)

        # Lumen swelling dynamics (forskolin/CFTR assay)
        self._swell_enabled = False
        self._swell_rate = 0.0
        self._swell_max = 0.0
        self._shrink_rate = 0.0
        self._lumen_delta = 0.0
        self._drug_active = False
        self._last_lattice_delta = 0.0
        self._dirty = True

        # Preserve OpticalPipeline instances for SimBase photobleaching /
        # chromatic / objective hooks.
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.45, noise={"photon_scale": 10.0, "read_std": 1.2},
                vignette=0.05, rng_seed=self._seed + 600),
            1: OpticalPipeline(
                psf_sigma=0.72, noise={"photon_scale": 6.0, "read_std": 1.3},
                vignette=0.08, chromatic=chromatic_fl, rng_seed=self._seed + 601),
            2: OpticalPipeline(
                psf_sigma=0.62, noise={"photon_scale": 6.0, "read_std": 1.3},
                vignette=0.08, chromatic=chromatic_fl, rng_seed=self._seed + 602),
        }

        # Deterministic camera sensor noise RNGs per channel
        self._cam_rng = {
            0: np.random.default_rng(self._seed + 1600),
            1: np.random.default_rng(self._seed + 1601),
            2: np.random.default_rng(self._seed + 1602),
        }
        self._vignette_cache: dict[tuple[int, int, int], np.ndarray] = {}

        # Geometry slice cache: reused across channels at identical Z/XY/FOV
        self._slice_cache_key = None
        self._slice_cache_data = None

        self._rng = np.random.default_rng(self._seed)
        self._cx = world_size / 2.0
        self._cy = world_size / 2.0
        self._cz = 0.0

        # Build 3D organoid anatomy & cached procedural textures
        self._generate_shape_perturbation()
        self._generate_buds_geometry()
        self._generate_cell_lattice()
        self._generate_luminal_debris()
        self._generate_matrigel_textures()

    # ──────────────────────────────────────────────────────────────────
    # 3D Organoid Geometry (Unified Smooth SDF)
    # ──────────────────────────────────────────────────────────────────

    def _generate_shape_perturbation(self):
        """Generate smooth 3D polynomial spherical harmonic coefficients."""
        rng = self._rng
        amp_scale = 0.036 if self.n_buds > 0 else 0.058
        self._sh_coeffs = rng.uniform(-amp_scale, amp_scale, 8).astype(np.float32)
        self._sh_coeffs[5:] *= 0.65

        # Legacy arrays preserved for external callers
        self._shape_amp = self._sh_coeffs.astype(np.float64)
        self._shape_phase_theta = rng.uniform(0, 2 * np.pi, 8)
        self._shape_phase_phi = rng.uniform(0, 2 * np.pi, 8)
        self._shape_freq = np.arange(2, 10)

    def _generate_buds_geometry(self):
        """Generate plump 3D intestinal crypt buds radiating from the cyst."""
        rng = self._rng
        R0 = self._initial_outer_radius
        W0 = self._initial_wall_thickness

        self._buds = []
        self._bud_info = []
        if self.n_buds <= 0:
            return

        base_theta = float(rng.uniform(0.0, 2.0 * np.pi))
        n_eq = max(1, int(round(self.n_buds * 0.80))) if self.n_buds >= 4 else self.n_buds
        tilted_mask = np.zeros(self.n_buds, dtype=bool)
        if self.n_buds > n_eq:
            tilt_idx = rng.choice(self.n_buds, self.n_buds - n_eq, replace=False)
            tilted_mask[tilt_idx] = True

        for b in range(self.n_buds):
            theta = (base_theta
                     + b * (2.0 * np.pi / self.n_buds)
                     + float(rng.uniform(-0.24, 0.24)))
            if tilted_mask[b]:
                sign = float(rng.choice([-1.0, 1.0]))
                phi = sign * float(rng.uniform(0.24, 0.42))
            else:
                phi = float(rng.uniform(-0.12, 0.12))

            ux = float(np.cos(theta) * np.cos(phi))
            uy = float(np.sin(theta) * np.cos(phi))
            uz = float(np.sin(phi))
            u = np.array([ux, uy, uz], dtype=np.float32)

            # Plump organic Sato-2009 crypt proportions: rounded broad buds
            # with generous crypt lumens inside thick columnar walls
            length_frac = float(rng.uniform(0.32, 0.48))
            rad_frac = float(rng.uniform(0.35, 0.43))
            bud_r = max(R0 * rad_frac, W0 * 1.68)

            self._buds.append({
                "dir": u,
                "theta": theta,
                "phi": phi,
                "length_frac": length_frac,
                "radius_base": float(bud_r),
            })

            bud_center = u * (R0 + R0 * length_frac * 0.55)
            self._bud_info.append({
                "center": bud_center.tolist(),
                "radius": float(bud_r),
                "n_cells": max(15, self.n_cells // 10),
            })

    def _swell_fraction(self) -> float:
        if self._swell_max > 0:
            return float(np.clip(self._lumen_delta / self._swell_max, 0.0, 1.0))
        return 0.0

    def _eval_sdf_outer(self, dx: np.ndarray, dy: np.ndarray,
                        dz: np.ndarray | float) -> np.ndarray:
        """Evaluate 3D signed distance to the outer basal organoid surface."""
        dx = np.asarray(dx, dtype=np.float32)
        dy = np.asarray(dy, dtype=np.float32)
        dz_arr = np.asarray(dz, dtype=np.float32)

        r2 = dx * dx + dy * dy + dz_arr * dz_arr
        r = np.sqrt(np.maximum(r2, 1e-8))
        inv_r = 1.0 / r
        nx = dx * inv_r
        ny = dy * inv_r
        nz = dz_arr * inv_r

        c = self._sh_coeffs
        nx2 = nx * nx
        ny2 = ny * ny
        nz2 = nz * nz
        pert = (c[0] * (nx2 - ny2)
                + c[1] * (2.0 * nx * ny)
                + c[2] * (2.0 * nx * nz)
                + c[3] * (2.0 * ny * nz)
                + c[4] * (1.5 * nz2 - 0.5)
                + c[5] * (nx * (3.0 * ny2 - nx2))
                + c[6] * (ny * (3.0 * nx2 - ny2))
                + c[7] * (nz * (nx2 - ny2)))

        sf = self._swell_fraction()
        pert_scale = np.float32(1.0 - 0.35 * sf)
        R_out = np.float32(self.outer_radius)
        d = r - R_out * (np.float32(1.0) + pert * pert_scale)

        if self._buds:
            R0 = np.float32(self._initial_outer_radius)
            k_blend = float(0.28 * self.outer_radius)
            len_scale = np.float32(1.0 - 0.24 * sf)
            rad_scale = np.float32(1.0 + 0.10 * sf)
            base_dist = np.float32(0.56 * self.outer_radius)

            for bud in self._buds:
                u = bud["dir"]
                ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
                tip_dist = float(self.outer_radius + R0 * bud["length_frac"] * len_scale)
                ax, ay, az = ux * base_dist, uy * base_dist, uz * base_dist
                ab_len = max(tip_dist - float(base_dist), 1.0)
                inv_ab = np.float32(1.0 / ab_len)

                proj = ((dx - ax) * ux + (dy - ay) * uy + (dz_arr - az) * uz)
                t = np.clip(proj * inv_ab, 0.0, 1.0)
                seg_d = base_dist + t * np.float32(ab_len)
                qx = dx - ux * seg_d
                qy = dy - uy * seg_d
                qz = dz_arr - uz * seg_d

                # Slightly pinched neck -> plump rounded crypt tip
                r_b = np.float32(bud["radius_base"]) * rad_scale
                r_local = r_b * (np.float32(0.84) + np.float32(0.20) * t)
                d_bud = np.sqrt(np.maximum(qx * qx + qy * qy + qz * qz, 1e-8)) - r_local
                d = _smin(d, d_bud, k_blend)

        return d

    def _eval_sdf_grad_1d(self, dx: np.ndarray, dy: np.ndarray,
                          dz: np.ndarray, eps: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute unit outward normal of the 3D outer SDF at 1D point arrays."""
        inv_2e = np.float32(0.5 / eps)
        gx = (self._eval_sdf_outer(dx + eps, dy, dz) - self._eval_sdf_outer(dx - eps, dy, dz)) * inv_2e
        gy = (self._eval_sdf_outer(dx, dy + eps, dz) - self._eval_sdf_outer(dx, dy - eps, dz)) * inv_2e
        gz = (self._eval_sdf_outer(dx, dy, dz + eps) - self._eval_sdf_outer(dx, dy, dz - eps)) * inv_2e
        norm = np.sqrt(np.maximum(gx * gx + gy * gy + gz * gz, 1e-8))
        inv_n = 1.0 / norm
        return gx * inv_n, gy * inv_n, gz * inv_n

    # ──────────────────────────────────────────────────────────────────
    # 3D Polarized Columnar Epithelial Cell Lattice
    # ──────────────────────────────────────────────────────────────────

    def _generate_cell_lattice(self):
        """Pack 3D columnar epithelial cells uniformly over the organoid shell."""
        rng = np.random.default_rng(self._seed + 2026)
        R0 = self._initial_outer_radius
        W0 = self._initial_wall_thickness
        R_mid = max(R0 - 0.5 * W0, 10.0)

        # Columnar cell width (~7.4-8.4 world px -> plump visible nuclei & cells)
        cell_spacing = max(6.6, min(8.8, R0 / 13.8))
        self._cell_spacing = float(cell_spacing)

        # 1. Fibonacci sphere candidates on central cyst mid-wall
        area_body = 4.0 * np.pi * R_mid * R_mid
        n_body = int(np.clip(area_body / (cell_spacing * cell_spacing * 0.88), 280, 1900))
        idx = np.arange(n_body, dtype=np.float32) + 0.5
        z_unit = 1.0 - 2.0 * idx / n_body
        r_xy = np.sqrt(np.maximum(1.0 - z_unit * z_unit, 0.0))
        golden = np.pi * (3.0 - np.sqrt(5.0))
        phi_fib = golden * idx
        pts_list = [np.stack([
            r_xy * np.cos(phi_fib) * R_mid,
            r_xy * np.sin(phi_fib) * R_mid,
            z_unit * R_mid,
        ], axis=1)]

        # 2. Candidate points on each crypt bud capsule
        for bud in self._buds:
            u = bud["dir"].astype(np.float64)
            ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(u, ref)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)

            bud_r_mid = max(bud["radius_base"] - 0.5 * W0, 6.0)
            base_d = 0.62 * R0
            tip_d = R0 + R0 * bud["length_frac"]
            n_rings = max(4, int((tip_d - base_d) / (cell_spacing * 0.88)))
            b_pts = []
            for ri in range(n_rings):
                frac = ri / max(n_rings - 1, 1)
                d_along = base_d + frac * (tip_d - base_d)
                r_ring = bud_r_mid * (0.84 + 0.20 * frac)
                n_ang = max(8, int(2.0 * np.pi * r_ring / (cell_spacing * 0.90)))
                ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False) + (ri % 2) * (np.pi / n_ang)
                for a in ang:
                    p = u * d_along + (e1 * np.cos(a) + e2 * np.sin(a)) * r_ring
                    b_pts.append(p)
            for lat in [0.35, 0.72, 0.96]:
                r_cap = bud_r_mid * 1.04 * np.sqrt(max(0.0, 1.0 - lat * lat))
                n_ang = max(1, int(2.0 * np.pi * r_cap / (cell_spacing * 0.90)))
                ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
                for a in ang:
                    p = u * (tip_d + lat * bud_r_mid * 0.96) + (e1 * np.cos(a) + e2 * np.sin(a)) * r_cap
                    b_pts.append(p)
            if b_pts:
                pts_list.append(np.array(b_pts, dtype=np.float32))

        pts = np.concatenate(pts_list, axis=0)
        pts += rng.normal(0.0, cell_spacing * 0.16, pts.shape).astype(np.float32)

        # 3. Project onto exact mid-wall SDF surface d_outer = -W0/2
        target_d = np.float32(-0.5 * W0)
        for _ in range(4):
            d_val = self._eval_sdf_outer(pts[:, 0], pts[:, 1], pts[:, 2])
            gx, gy, gz = self._eval_sdf_grad_1d(pts[:, 0], pts[:, 1], pts[:, 2])
            step = (d_val - target_d)
            pts[:, 0] -= step * gx
            pts[:, 1] -= step * gy
            pts[:, 2] -= step * gz

        # 4. Prune overly close points at bud-body junctions
        min_sep = cell_spacing * 0.72
        tree_tmp = cKDTree(pts)
        order = rng.permutation(len(pts))
        alive = np.ones(len(pts), dtype=bool)
        kept = []
        for i in order:
            if not alive[i]:
                continue
            kept.append(i)
            for nb in tree_tmp.query_ball_point(pts[i], min_sep):
                alive[nb] = False
        pts = pts[np.array(kept, dtype=np.int32)]

        # 5. Fast Lloyd-like repulsion pass for natural uniform columnar packing
        tree_r = cKDTree(pts)
        dists, nbrs = tree_r.query(pts, k=min(7, len(pts)))
        if dists.shape[1] > 1:
            diff = pts[:, None, :] - pts[nbrs[:, 1:], :]
            d_ij = np.maximum(dists[:, 1:, None], 1e-4)
            push = np.maximum(cell_spacing - d_ij, 0.0) * 0.24
            pts += np.sum((diff / d_ij) * push, axis=1).astype(np.float32)
            for _ in range(2):
                d_val = self._eval_sdf_outer(pts[:, 0], pts[:, 1], pts[:, 2])
                gx, gy, gz = self._eval_sdf_grad_1d(pts[:, 0], pts[:, 1], pts[:, 2])
                step = (d_val - target_d)
                pts[:, 0] -= step * gx
                pts[:, 1] -= step * gy
                pts[:, 2] -= step * gz

        gx, gy, gz = self._eval_sdf_grad_1d(pts[:, 0], pts[:, 1], pts[:, 2])
        normals = np.stack([gx, gy, gz], axis=1).astype(np.float32)

        self._lattice_pos_base = pts.copy()
        self._lattice_pos = pts
        self._lattice_norm = normals
        self._lattice_tree = cKDTree(self._lattice_pos)
        m = len(pts)
        self._n_lattice = m

        # Per-cell biological properties
        # Basally aligned oval nuclei (with gentle natural stagger across wall)
        self._cell_u_nuc = rng.uniform(0.50, 0.66, m).astype(np.float32)
        # Plump radially elongated oval nuclei (~64-78% of wall thickness long)
        self._cell_a_rad_frac = rng.uniform(0.32, 0.39, m).astype(np.float32)
        # Plump tangential width (mem_clip keeps neighbors cleanly separated)
        self._cell_a_tan = rng.uniform(
            cell_spacing * 0.47, cell_spacing * 0.55, m
        ).astype(np.float32)

        # DAPI cell-cycle intensity distribution (G1, S, G2, M)
        phase = rng.random(m)
        dapi_amp = np.where(
            phase < 0.56, rng.uniform(0.72, 0.92, m),
            np.where(phase < 0.80, rng.uniform(0.92, 1.08, m),
                     np.where(phase < 0.95, rng.uniform(1.08, 1.24, m),
                              rng.uniform(1.24, 1.40, m))))
        # ~3% dim/apoptotic cells for biological realism
        dapi_amp[rng.random(m) < 0.03] *= 0.38
        self._cell_dapi_amp = dapi_amp.astype(np.float32)

        # Random 2D offset into chromatin texture per cell
        self._cell_chrom_ox = rng.uniform(0.0, 512.0, m).astype(np.float32)
        self._cell_chrom_oy = rng.uniform(0.0, 512.0, m).astype(np.float32)

        # Orthonormal tangent frame (t1, t2) per cell for 3D nucleoli
        ref_v = np.where(np.abs(normals[:, 2:3]) < 0.85,
                         np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
                         np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        t1 = np.cross(normals, ref_v)
        t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-6)
        t2 = np.cross(normals, t1)
        self._cell_t1 = t1.astype(np.float32)
        self._cell_t2 = t2.astype(np.float32)

        # 2 nucleolar voids per nucleus (primary + optional secondary)
        self._cell_nu_r = rng.uniform(-0.32, 0.32, m).astype(np.float32)
        self._cell_nu_t1 = rng.uniform(-0.36, 0.36, m).astype(np.float32)
        self._cell_nu_t2 = rng.uniform(-0.36, 0.36, m).astype(np.float32)
        self._cell_nu_rad = rng.uniform(0.30, 0.44, m).astype(np.float32)

        self._cell_ecad_mod = rng.uniform(0.80, 1.20, m).astype(np.float32)
        self._cell_bf_tint = rng.normal(0.0, 6.0, m).clip(-14.0, 14.0).astype(np.float32)

        # Identify crypt-bud tip cells for Paneth secretory granules in BF
        is_paneth = np.zeros(m, dtype=bool)
        if self._buds:
            for bud in self._buds:
                u = bud["dir"]
                tip = u * (R0 + R0 * bud["length_frac"])
                dist_tip = np.linalg.norm(pts - tip[None, :], axis=1)
                near_tip = dist_tip < (bud["radius_base"] * 1.15)
                is_paneth |= near_tip & (rng.random(m) < 0.58)
        self._cell_is_paneth = is_paneth

        # Legacy cell arrays for backward compatibility
        self._cell_x = pts[:, 0] + self._cx
        self._cell_y = pts[:, 1] + self._cy
        self._cell_z = pts[:, 2]
        self._cell_dist = np.linalg.norm(pts, axis=1)
        self._is_apical = np.zeros(m, dtype=bool)
        self._cell_radius = np.full(m, cell_spacing * 0.5, dtype=np.float32)
        self._dapi = (self._cell_dapi_amp * 155.0).clip(50, 240).astype(np.float32)
        self._ecad = (self._cell_ecad_mod * 145.0).clip(60, 230).astype(np.float32)

        if self.n_buds > 0:
            self.n_cells += sum(b["n_cells"] for b in self._bud_info)

    def _update_lattice_for_swelling(self):
        """Smoothly project the 3D epithelial cell lattice onto the swollen shell."""
        if abs(self._lumen_delta - self._last_lattice_delta) < 1e-4:
            return
        scale = float(self.outer_radius / max(self._initial_outer_radius, 1.0))
        pts = self._lattice_pos_base * np.float32(scale)
        target_d = np.float32(-0.5 * self.wall_thickness)
        for _ in range(2):
            d_val = self._eval_sdf_outer(pts[:, 0], pts[:, 1], pts[:, 2])
            gx, gy, gz = self._eval_sdf_grad_1d(pts[:, 0], pts[:, 1], pts[:, 2])
            step = (d_val - target_d)
            pts[:, 0] -= step * gx
            pts[:, 1] -= step * gy
            pts[:, 2] -= step * gz
        gx, gy, gz = self._eval_sdf_grad_1d(pts[:, 0], pts[:, 1], pts[:, 2])
        self._lattice_pos = pts
        self._lattice_norm = np.stack([gx, gy, gz], axis=1).astype(np.float32)
        self._lattice_tree = cKDTree(self._lattice_pos)
        self._cell_x = pts[:, 0] + self._cx
        self._cell_y = pts[:, 1] + self._cy
        self._cell_z = pts[:, 2]
        self._last_lattice_delta = float(self._lumen_delta)

    # ──────────────────────────────────────────────────────────────────
    # Luminal Shed Debris & Cached Matrigel / Chromatin Textures
    # ──────────────────────────────────────────────────────────────────

    def _generate_luminal_debris(self):
        """Generate rich 3D apoptotic dead-cell debris clumps inside the lumen."""
        rng = np.random.default_rng(self._seed + 3030)
        r_in = max(self._initial_inner_radius, 12.0)

        # Clustered shed apoptotic enterocytes & cellular fragments
        n_clusters = max(34, int(r_in * 0.50))
        xs, ys, zs, sizes, bf_dark, dapi_amp = [], [], [], [], [], []
        for c_idx in range(n_clusters):
            u = rng.normal(0, 1, 3)
            u /= max(np.linalg.norm(u), 1e-6)
            # Spread across central-to-outer lumen, with natural clumping
            rad = r_in * (0.06 + 0.84 * (rng.random() ** 0.68))
            cx, cy, cz = u * rad
            # Keep ~60% of clusters near equatorial band so lumen looks rich at z=0
            if c_idx % 5 != 0:
                cz *= 0.48
            n_sub = int(rng.integers(3, 8))
            for _s in range(n_sub):
                ox, oy, oz = rng.normal(0, 4.2, 3)
                px, py, pz = cx + ox, cy + oy, cz + oz
                if px * px + py * py + pz * pz >= (r_in * 0.93) ** 2:
                    continue
                xs.append(px)
                ys.append(py)
                zs.append(pz)
                sizes.append(float(rng.uniform(1.1, 4.1)))
                bf_dark.append(float(rng.uniform(26.0, 72.0)))
                dapi_amp.append(float(rng.uniform(65.0, 165.0)) if rng.random() < 0.20 else 0.0)

        self._debris_dx = np.array(xs, dtype=np.float32)
        self._debris_dy = np.array(ys, dtype=np.float32)
        self._debris_z = np.array(zs, dtype=np.float32)
        self._debris_x = self._debris_dx + self._cx
        self._debris_y = self._debris_dy + self._cy
        self._debris_size = np.array(sizes, dtype=np.float32)
        self._debris_bf_intensity = np.array(bf_dark, dtype=np.float32)
        self._debris_dapi = np.array(dapi_amp, dtype=np.float32)
        self._n_debris = len(xs)

    def _generate_matrigel_textures(self):
        """Pre-generate seamless tileable textures for Matrigel, chromatin & mucin."""
        rng = np.random.default_rng(self._seed + 8888)
        sz = 512

        # 1. Silky smooth Matrigel hydrogel subtle depth variation (NO blotchy noise!)
        mat = np.zeros((sz, sz), dtype=np.float32)
        for sigma, amp in [(28.0, 0.75), (11.0, 0.42), (4.5, 0.22)]:
            layer = rng.normal(0, 1, (sz, sz)).astype(np.float32)
            layer = _fast_blur(layer, sigma)
            mat += (layer / (float(layer.std()) + 1e-6)) * amp
        self._matrigel_texture = mat.astype(np.float32)

        # 2. Tiny 3D Matrigel specks / micro-droplets in hydrogel volume
        n_specks = int(rng.integers(22, 34))
        self._speck_x = rng.uniform(-120, self.width + 120, n_specks).astype(np.float32)
        self._speck_y = rng.uniform(-120, self.height + 120, n_specks).astype(np.float32)
        self._speck_z = rng.uniform(-85, 85, n_specks).astype(np.float32)
        self._speck_r = rng.uniform(0.9, 2.2, n_specks).astype(np.float32)
        self._speck_amp = rng.uniform(8.0, 22.0, n_specks).astype(np.float32)

        # 3. Chromatin mottling texture (euchromatin + bright mouse chromocenters)
        chrom = np.zeros((sz, sz), dtype=np.float32)
        for sigma, amp in [(3.2, 0.42), (1.5, 0.48), (0.75, 0.34)]:
            layer = rng.normal(0, 1, (sz, sz)).astype(np.float32)
            layer = cv2.GaussianBlur(layer, (0, 0), sigma)
            chrom += (layer / (float(layer.std()) + 1e-6)) * amp
        foci = (rng.random((sz, sz)) < 0.015).astype(np.float32)
        foci = cv2.GaussianBlur(foci, (0, 0), 0.85)
        foci /= (float(foci.max()) + 1e-6)
        self._chromatin_tex = np.clip(0.84 + 0.28 * chrom + 0.48 * foci, 0.28, 1.62).astype(np.float32)

        # 4. Translucent luminal mucin & apoptotic haze texture
        mucin = np.zeros((sz, sz), dtype=np.float32)
        for sigma, amp in [(16.0, 0.52), (6.0, 0.36), (2.2, 0.28)]:
            layer = rng.normal(0, 1, (sz, sz)).astype(np.float32)
            layer = _fast_blur(layer, sigma)
            mucin += (layer / (float(layer.std()) + 1e-6)) * amp
        self._mucin_tex = np.clip(0.5 + 0.30 * mucin, 0.0, 1.0).astype(np.float32)

        # 5. Paneth secretory granules texture (bright shimmering refractile dots
        #    with crisp dark rims, iconic at mouse intestinal crypt tips)
        gran = (rng.random((sz, sz)) < 0.045).astype(np.float32)
        gran_bright = cv2.GaussianBlur(gran, (0, 0), 0.72)
        gran_bright /= (float(gran_bright.max()) + 1e-6)
        gran_ring = cv2.GaussianBlur(gran, (0, 0), 1.55)
        gran_ring /= (float(gran_ring.max()) + 1e-6)
        self._paneth_tex = (gran_bright * 1.45 - gran_ring * 0.65).astype(np.float32)

        # 6. Gentle organic apical brush-border undulation noise
        wob = rng.normal(0, 1, (sz, sz)).astype(np.float32)
        wob = _fast_blur(wob, 5.0)
        self._wobble_tex = (wob / (float(wob.std()) + 1e-6)).astype(np.float32)

    # ──────────────────────────────────────────────────────────────────
    # Viewport Coordinate Mapping & Cached 3D Geometry Slice
    # ──────────────────────────────────────────────────────────────────

    def _viewport_world_bounds(self) -> tuple[float, float, float, int, int]:
        """Return (x_start, y_start, fov_world, out_w, out_h) for current view."""
        out_w = int(self.viewport_width)
        out_h = int(self.viewport_height)
        fov_world = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h * 0.5
        x0 = cx_world - fov_world * 0.5
        y0 = cy_world - fov_world * 0.5
        return x0, y0, fov_world, out_w, out_h

    def _get_slice_geometry(self, x0: float, y0: float, fov_world: float,
                            out_w: int, out_h: int) -> dict:
        """Compute (or retrieve cached) 3D SDF, normals, Voronoi cell map & OOF shells."""
        self._update_lattice_for_swelling()
        z = float(self.focal_plane - self.tissue_z)
        key = (
            round(z, 3),
            round(x0, 3),
            round(y0, 3),
            round(fov_world, 3),
            out_w,
            out_h,
            round(self._lumen_delta, 3),
        )
        if self._slice_cache_key == key and self._slice_cache_data is not None:
            return self._slice_cache_data

        px_size = fov_world / out_w
        xs = (x0 + (np.arange(out_w, dtype=np.float32) + 0.5) * px_size)
        ys = (y0 + (np.arange(out_h, dtype=np.float32) + 0.5) * px_size)
        wx, wy = np.meshgrid(xs, ys)
        dx = wx - np.float32(self._cx)
        dy = wy - np.float32(self._cy)

        W = float(self.wall_thickness)
        d_outer = self._eval_sdf_outer(dx, dy, np.float32(z))
        # Subtle organic brush-border micro-undulation on the inner apical wall
        wob = _sample_tile_grid(self._wobble_tex, wx, wy, scale=1.0)
        d_inner = d_outer + np.float32(W) + wob * np.float32(1.05)

        # Tight wall band for Voronoi KDTree lookup (outer Becke halo computed
        # cheaply from 2D SDF without needing KDTree queries!)
        margin_out = max(3.2, 1.5 * px_size)
        margin_in = max(3.5, 1.5 * px_size)
        wall_band = (d_outer <= margin_out) & (d_inner >= -margin_in)
        wy_idx, wx_idx = np.nonzero(wall_band)

        # 2D SDF gradients computed once on full grid (used by wall & Becke halo)
        gx_grid = np.empty_like(d_outer)
        gy_grid = np.empty_like(d_outer)
        inv_2dx = np.float32(0.5 / px_size)
        gx_grid[:, 1:-1] = (d_outer[:, 2:] - d_outer[:, :-2]) * inv_2dx
        gx_grid[:, 0] = (d_outer[:, 1] - d_outer[:, 0]) * np.float32(1.0 / px_size)
        gx_grid[:, -1] = (d_outer[:, -1] - d_outer[:, -2]) * np.float32(1.0 / px_size)
        gy_grid[1:-1, :] = (d_outer[2:, :] - d_outer[:-2, :]) * inv_2dx
        gy_grid[0, :] = (d_outer[1, :] - d_outer[0, :]) * np.float32(1.0 / px_size)
        gy_grid[-1, :] = (d_outer[-1, :] - d_outer[-2, :]) * np.float32(1.0 / px_size)

        wall_data = None
        if len(wy_idx) > 0:
            dx_w = dx[wy_idx, wx_idx]
            dy_w = dy[wy_idx, wx_idx]
            d_w = d_outer[wy_idx, wx_idx]
            d_in_w = d_inner[wy_idx, wx_idx]
            gx_w = gx_grid[wy_idx, wx_idx]
            gy_w = gy_grid[wy_idx, wx_idx]
            eps_z = np.float32(0.5)
            gz_w = (self._eval_sdf_outer(dx_w, dy_w, np.float32(z) + eps_z) - d_w) * np.float32(1.0 / eps_z)
            gnorm = np.sqrt(np.maximum(gx_w * gx_w + gy_w * gy_w + gz_w * gz_w, 1e-8))
            inv_gn = 1.0 / gnorm
            nx_w = gx_w * inv_gn
            ny_w = gy_w * inv_gn
            nz_w = gz_w * inv_gn

            # Project band pixels onto mid-wall surface so Voronoi cells form
            # true perpendicular 3D columnar epithelial prisms
            shift = -(d_w + np.float32(0.5 * W))
            px_mid = dx_w + nx_w * shift
            py_mid = dy_w + ny_w * shift
            pz_mid = np.float32(z) + nz_w * shift
            q_pts = np.stack([px_mid, py_mid, pz_mid], axis=1)

            dists, idxs = self._lattice_tree.query(q_pts, k=2, eps=0.04)
            d1 = dists[:, 0].astype(np.float32)
            d2 = dists[:, 1].astype(np.float32)
            idx1 = idxs[:, 0].astype(np.int32)
            edge_dist = np.float32(0.5) * (d2 - d1)

            # Organic per-cell basal scalloping (each columnar cell bulges softly)
            u_wall = np.float32(1.0) + d_w / np.float32(max(W, 1.0))
            basal_weight = np.clip((u_wall - np.float32(0.45)) / np.float32(0.55), 0.0, 1.0)
            scallop = (np.float32(0.95) * (np.float32(1.0) - np.exp(-edge_dist * np.float32(0.62)))
                       - np.float32(0.50)) * basal_weight
            d_outer_sc = d_w - scallop

            wall_data = {
                "wy": wy_idx,
                "wx": wx_idx,
                "dx": dx_w,
                "dy": dy_w,
                "d_outer": d_w,
                "d_outer_sc": d_outer_sc,
                "d_inner": d_in_w,
                "u_wall": u_wall,
                "nx": nx_w,
                "ny": ny_w,
                "nz": nz_w,
                "d1": d1,
                "idx1": idx1,
                "edge_dist": edge_dist,
            }

        # Coarse 128x128 out-of-focus 3D dome & fluorescence shell accumulation
        oof_bf_dome, oof_fluo_shell, oof_fluo_nuc = self._compute_oof_layers(
            x0, y0, fov_world, z, W, out_w, out_h
        )

        data = {
            "z": z,
            "x0": x0,
            "y0": y0,
            "fov": fov_world,
            "px_size": px_size,
            "wx": wx,
            "wy": wy,
            "dx": dx,
            "dy": dy,
            "d_outer": d_outer,
            "d_inner": d_inner,
            "gx_grid": gx_grid,
            "gy_grid": gy_grid,
            "wall": wall_data,
            "oof_bf_dome": oof_bf_dome,
            "oof_fluo_shell": oof_fluo_shell,
            "oof_fluo_nuc": oof_fluo_nuc,
        }
        self._slice_cache_key = key
        self._slice_cache_data = data
        return data

    def _compute_oof_layers(self, x0: float, y0: float, fov_world: float,
                            z: float, W: float, out_w: int, out_h: int):
        """Compute 3D out-of-focus dome shadow (BF) & shell glow (fluo) at 128x128."""
        cw, ch = 128, 128
        c_px = fov_world / cw
        cxs = x0 + (np.arange(cw, dtype=np.float32) + 0.5) * c_px
        cys = y0 + (np.arange(ch, dtype=np.float32) + 0.5) * c_px
        cwx, cwy = np.meshgrid(cxs, cys)
        cdx = cwx - np.float32(self._cx)
        cdy = cwy - np.float32(self._cy)

        oof_bf = np.zeros((ch, cw), dtype=np.float32)
        oof_shell = np.zeros((ch, cw), dtype=np.float32)
        oof_nuc = np.zeros((ch, cw), dtype=np.float32)

        R_scale = max(self.outer_radius / 115.0, 0.5)
        dz_list = [-58.0, -34.0, -16.0, 16.0, 34.0, 58.0]

        for dz_off in dz_list:
            dz_eff = dz_off * R_scale
            zk = z + dz_eff
            if abs(zk) > self.outer_radius * 1.65:
                continue
            dk = self._eval_sdf_outer(cdx, cdy, np.float32(zk))
            wall_k = np.exp(-((dk + np.float32(0.5 * W)) / np.float32(max(0.65 * W, 4.0))) ** 2)
            inside_k = 1.0 / (1.0 + np.exp(np.clip(dk * np.float32(0.22), -15.0, 15.0)))

            blur_world = abs(dz_eff) * 0.24 + 2.4
            blur_cpx = max(0.8, blur_world / c_px)
            w_atten = float(1.0 / (1.0 + (dz_eff / 26.0) ** 2))

            wall_blur = cv2.GaussianBlur(wall_k, (0, 0), blur_cpx)
            inside_blur = cv2.GaussianBlur(inside_k, (0, 0), blur_cpx * 1.15)

            oof_bf += (wall_blur * 0.68 + inside_blur * 0.32) * w_atten
            oof_shell += wall_blur * w_atten
            basal_k = np.exp(-((dk + np.float32(0.35 * W)) / np.float32(max(0.45 * W, 3.0))) ** 2)
            oof_nuc += cv2.GaussianBlur(basal_k, (0, 0), blur_cpx * 0.9) * w_atten

        oof_bf_full = cv2.resize(oof_bf, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        oof_shell_full = cv2.resize(oof_shell, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        oof_nuc_full = cv2.resize(oof_nuc, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return oof_bf_full, oof_shell_full, oof_nuc_full

    # ──────────────────────────────────────────────────────────────────
    # Channel 0: Transmitted Brightfield (Matrigel + 3D Organoid)
    # ──────────────────────────────────────────────────────────────────

    def _render_brightfield_viewport(self, geo: dict) -> np.ndarray:
        """Render clean photorealistic transmitted brightfield float32 frame."""
        wx = geo["wx"]
        wy = geo["wy"]
        dx = geo["dx"]
        dy = geo["dy"]
        d_outer = geo["d_outer"]
        d_inner = geo["d_inner"]
        z = geo["z"]
        px_size = geo["px_size"]
        out_h, out_w = d_outer.shape

        # 1. Silky clean Matrigel hydrogel background (~188 ADU nominal)
        img = np.full((out_h, out_w), 188.0, dtype=np.float32)

        # Gentle Köhler uneven illumination drift (smooth, low-frequency)
        u_fov = (np.arange(out_w, dtype=np.float32) / out_w - 0.5)
        v_fov = (np.arange(out_h, dtype=np.float32) / out_h - 0.5)
        uu, vv = np.meshgrid(u_fov, v_fov)
        kohler = (4.2 * np.exp(-((uu - 0.08) ** 2 + (vv + 0.06) ** 2) / 0.70)
                  - 3.8 * (uu * 0.35 + vv * 0.35))
        img += kohler

        # Very subtle silky Matrigel hydrogel texture (scales with gel integrity)
        gel = float(self._matrigel_integrity())
        if gel > 0.01:
            mat = _sample_tile_grid(self._matrigel_texture, wx, wy, scale=1.0)
            img += mat * np.float32(gel)

            # Tiny 3D Matrigel micro-specks / droplets in hydrogel volume
            x0, y0 = geo["x0"], geo["y0"]
            inv_px = 1.0 / px_size
            for k in range(len(self._speck_x)):
                dz_s = abs(float(self._speck_z[k]) - z)
                if dz_s > 45.0:
                    continue
                sx = (float(self._speck_x[k]) - x0) * inv_px
                sy = (float(self._speck_y[k]) - y0) * inv_px
                if sx < -10 or sx >= out_w + 10 or sy < -10 or sy >= out_h + 10:
                    continue
                rad_px = (float(self._speck_r[k]) + dz_s * 0.09) * inv_px
                atten = gel / (1.0 + (dz_s / 10.0) ** 2)
                amp = float(self._speck_amp[k]) * atten
                ir = int(np.ceil(rad_px * 3.0)) + 1
                ix0, ix1 = max(0, int(sx) - ir), min(out_w, int(sx) + ir + 1)
                iy0, iy1 = max(0, int(sy) - ir), min(out_h, int(sy) + ir + 1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                yy_s, xx_s = np.ogrid[iy0:iy1, ix0:ix1]
                r2_s = ((xx_s - sx) ** 2 + (yy_s - sy) ** 2).astype(np.float32)
                s_core = np.exp(-r2_s / max(rad_px * rad_px, 0.45))
                s_halo = np.exp(-r2_s / max((rad_px * 2.1) ** 2, 1.4))
                img[iy0:iy1, ix0:ix1] += (-amp * s_core + 0.42 * amp * s_halo)

        # 2. Out-of-focus 3D dome shading & blurred out-of-plane bud domes
        oof_dome = geo["oof_bf_dome"]
        img -= np.clip(oof_dome * 17.0, 0.0, 35.0)

        # 3. Central hollow translucent lumen (mucin cloud + rich 3D shed debris)
        in_lumen_soft = 1.0 / (1.0 + np.exp(np.clip(d_inner * np.float32(1.05), -12.0, 12.0)))
        if float(in_lumen_soft.max()) > 0.02:
            muc = _sample_tile_grid(self._mucin_tex, wx, wy, scale=1.25)
            lumen_depth = np.clip(-d_inner / max(self.inner_radius * 0.65, 12.0), 0.0, 1.0)
            op = self.lumen_opacity
            lumen_dark = (4.0 + op * (16.0 + 32.0 * lumen_depth * (0.40 + 0.90 * muc)))
            # Soft central dark out-of-focus dead-cell accumulation cloud
            r_center = np.sqrt(dx * dx + dy * dy) / max(self.inner_radius, 12.0)
            core_cloud = np.exp(-(r_center ** 2) / 0.24) * (34.0 * op) * (0.55 + 0.85 * muc)
            img -= in_lumen_soft * (lumen_dark + core_cloud)

            # 3D shed dead-cell apoptotic debris clumps inside lumen
            if op > 0.05 and self._n_debris > 0:
                x0, y0 = geo["x0"], geo["y0"]
                inv_px = 1.0 / px_size
                sw_scale = float(self.inner_radius / max(self._initial_inner_radius, 1.0))
                for j in range(self._n_debris):
                    dz_d = abs(float(self._debris_z[j]) * sw_scale - z)
                    if dz_d > 38.0:
                        continue
                    px_d = (self._cx + float(self._debris_dx[j]) * sw_scale - x0) * inv_px
                    py_d = (self._cy + float(self._debris_dy[j]) * sw_scale - y0) * inv_px
                    if px_d < -14 or px_d >= out_w + 14 or py_d < -14 or py_d >= out_h + 14:
                        continue
                    ix_c = int(np.clip(round(px_d), 0, out_w - 1))
                    iy_c = int(np.clip(round(py_d), 0, out_h - 1))
                    if d_inner[iy_c, ix_c] > -1.5:
                        continue
                    r_base = float(self._debris_size[j])
                    r_eff = (r_base + dz_d * 0.13) * inv_px
                    atten = op / (1.0 + (dz_d / 10.5) ** 2)
                    amp = float(self._debris_bf_intensity[j]) * atten
                    ir = int(np.ceil(r_eff * 2.7)) + 1
                    ix0, ix1 = max(0, int(px_d) - ir), min(out_w, int(px_d) + ir + 1)
                    iy0, iy1 = max(0, int(py_d) - ir), min(out_h, int(py_d) + ir + 1)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    yy_d, xx_d = np.ogrid[iy0:iy1, ix0:ix1]
                    r2_d = ((xx_d - px_d) ** 2 + (yy_d - py_d) ** 2).astype(np.float32)
                    core = np.exp(-r2_d / max(r_eff * r_eff, 0.42))
                    # Refractile bright phase rim on crisp in-focus dead-cell fragments
                    rim = np.exp(-((np.sqrt(r2_d) - r_eff * 1.15) ** 2) / max(0.32 * r_eff * r_eff, 0.35))
                    in_l_patch = in_lumen_soft[iy0:iy1, ix0:ix1]
                    img[iy0:iy1, ix0:ix1] += in_l_patch * (-amp * core + 0.36 * amp * rim)

        # 4. Thick Translucent Columnar Polarized Epithelial Wall
        wall = geo["wall"]
        if wall is not None:
            wy_i = wall["wy"]
            wx_i = wall["wx"]
            d_sc = wall["d_outer_sc"]
            d_in = wall["d_inner"]
            u_wall = wall["u_wall"]
            nx = wall["nx"]
            ny = wall["ny"]
            nz = wall["nz"]
            idx1 = wall["idx1"]
            edge_dist = wall["edge_dist"]

            # Smooth wall occupancy mask (scalloped basal -> organic apical)
            m_out = 1.0 / (1.0 + np.exp(np.clip(d_sc * np.float32(2.1), -12.0, 12.0)))
            m_in = 1.0 / (1.0 + np.exp(np.clip(-d_in * np.float32(2.1), -12.0, 12.0)))
            in_wall_soft = m_out * m_in

            # 3D cylindrical-tube shading across epithelial wall thickness:
            # luminous translucent mid-wall ridge curving to darker optical edges
            sin_xy = np.sqrt(np.maximum(nx * nx + ny * ny, np.float32(0.0)))
            oblique_dark = np.float32(10.0) * sin_xy
            wall_arch = np.float32(24.0) * ((u_wall - np.float32(0.46)) * np.float32(2.0)) ** 2
            # Hoffman-like gentle directional lighting relief
            dir_light = nx * np.float32(-0.707) + ny * np.float32(-0.707)
            relief = dir_light * np.float32(13.0)
            cell_tint = self._cell_bf_tint[idx1]

            wx_w = wx[wy_i, wx_i]
            wy_w = wy[wy_i, wx_i]
            cyto_tex = (_sample_tile_1d(self._chromatin_tex, wx_w, wy_w, scale=1.45)
                        - np.float32(0.92)) * np.float32(19.0)

            wall_val = (np.float32(176.0)
                        - oblique_dark
                        - wall_arch
                        + relief * np.float32(0.75)
                        + cell_tint
                        + cyto_tex)

            # Columnar cell-cell lateral boundaries (palisade striations at
            # equator, polygonal cobblestone network at polar caps/bud tips)
            lat_line = np.exp(-((edge_dist / np.float32(0.92)) ** 2))
            lat_env = np.clip(np.sin(np.clip(u_wall, 0.0, 1.0) * np.float32(np.pi)), 0.18, 1.0)
            wall_val -= lat_line * lat_env * np.float32(24.0)
            # Subtle translucent cytoplasmic highlight in cell center
            cell_ridge = np.exp(-((wall["d1"] / np.float32(self._cell_spacing * 0.36)) ** 2))
            wall_val += cell_ridge * np.float32(9.0)

            # Subtle oval basal nuclear silhouettes inside columnar cells
            q2_nuc, _ = self._eval_nucleus_coords(wall, z)
            nuc_rim = np.exp(-((np.sqrt(np.maximum(q2_nuc, np.float32(0.0))) - np.float32(0.92)) ** 2) / np.float32(0.05))
            nuc_core = np.exp(-np.maximum(q2_nuc, np.float32(0.0)) ** np.float32(1.8))
            wall_val += nuc_core * np.float32(8.5) - nuc_rim * np.float32(11.0)

            # Paneth cell shimmering refractile secretory granules at crypt tips
            if self._buds:
                paneth_mask = self._cell_is_paneth[idx1]
                if np.any(paneth_mask):
                    ap_zone = np.exp(-((u_wall - np.float32(0.42)) / np.float32(0.24)) ** 2)
                    p_tex = _sample_tile_1d(self._paneth_tex, wx_w, wy_w, scale=1.55)
                    p_sig = np.where(
                        paneth_mask,
                        ap_zone * (np.float32(1.0) - lat_line * np.float32(0.75)) * p_tex * np.float32(92.0),
                        np.float32(0.0),
                    )
                    wall_val += p_sig

            bg_w = img[wy_i, wx_i]
            blended = bg_w * (np.float32(1.0) - in_wall_soft) + wall_val * in_wall_soft

            # Organic apical brush-border lumen lining (dark phase edge + microvilli haze)
            apical_dark = np.exp(-((d_in / np.float32(1.75)) ** 2))
            apical_bright = np.exp(-(((d_in - np.float32(2.6)) / np.float32(2.1)) ** 2))
            blended -= apical_dark * np.float32(34.0) * (np.float32(0.85) + np.float32(0.25) * np.clip(cyto_tex * np.float32(0.05) + np.float32(0.5), 0.0, 1.0))
            blended += apical_bright * in_wall_soft * np.float32(11.0)

            # Outer Basal Boundary: crisp dark refractive rim
            basal_dark = np.exp(-(((d_sc + np.float32(0.75)) / np.float32(1.65)) ** 2))
            rim_dir = np.float32(1.0) - np.float32(0.24) * dir_light
            blended -= basal_dark * rim_dir * sin_xy * np.float32(46.0)

            img[wy_i, wx_i] = blended

        # Broad natural bright Becke/phase halo outside outer basal contour
        # (computed cheaply on outer halo band only, gated by 2D gradient so
        # hovering out-of-plane caps never create white halo ghosts!)
        halo_mask = (d_outer > np.float32(0.2)) & (d_outer < np.float32(13.0))
        hy, hx = np.nonzero(halo_mask)
        if len(hy) > 0:
            dh = d_outer[hy, hx]
            gxh = geo["gx_grid"][hy, hx]
            gyh = geo["gy_grid"][hy, hx]
            g2d = np.minimum(np.sqrt(gxh * gxh + gyh * gyh), np.float32(1.0))
            inv_g = np.float32(1.0) / np.maximum(g2d, np.float32(1e-4))
            dir_h = (gxh * np.float32(-0.707) + gyh * np.float32(-0.707)) * inv_g
            becke = np.exp(-(((dh - np.float32(3.2)) / np.float32(3.9)) ** 2))
            out_fade = np.clip(dh / np.float32(1.6), 0.0, 1.0)
            img[hy, hx] += becke * out_fade * (g2d * g2d) * (np.float32(0.85) + np.float32(0.25) * dir_h) * np.float32(14.0)

        return np.clip(img, 0.0, 255.0)

    # ──────────────────────────────────────────────────────────────────
    # Shared 3D Optical-Section Nuclear Coordinates Helper
    # ──────────────────────────────────────────────────────────────────

    def _eval_nucleus_coords(self, wall: dict, z: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute normalized nuclear ellipsoid q^2 and axial section attenuation.

        Accounts for finite optical section thickness (~4-5 um axial PSF) so
        equatorial cross-sections show a full dense palisade of plump basally
        aligned oval nuclei (never thin slivers or dropouts), while polar cap
        cuts seamlessly show packed round/oval en-face nuclei.
        """
        idx1 = wall["idx1"]
        W = np.float32(max(self.wall_thickness, 4.0))

        c_pos = self._lattice_pos[idx1]      # (N, 3)
        c_norm = self._lattice_norm[idx1]    # (N, 3)

        u_nuc = self._cell_u_nuc[idx1]
        rad_shift = (u_nuc - np.float32(0.5)) * W
        nuc_x = c_pos[:, 0] + c_norm[:, 0] * rad_shift
        nuc_y = c_pos[:, 1] + c_norm[:, 1] * rad_shift
        nuc_z = c_pos[:, 2] + c_norm[:, 2] * rad_shift

        vx = wall["dx"] - nuc_x
        vy = wall["dy"] - nuc_y
        vz = np.float32(z) - nuc_z

        # Decompose offset along columnar radial axis vs tangential plane
        v_rad = vx * c_norm[:, 0] + vy * c_norm[:, 1] + vz * c_norm[:, 2]
        tx = vx - v_rad * c_norm[:, 0]
        ty = vy - v_rad * c_norm[:, 1]
        tz = vz - v_rad * c_norm[:, 2]

        # Finite optical sectioning: compress out-of-plane tangential tz by 0.35
        # (integrates fluorescence over ~5 um axial optical slice)
        v_tan_eff_sq = tx * tx + ty * ty + (tz * np.float32(0.35)) ** 2

        a_rad = np.maximum(self._cell_a_rad_frac[idx1] * W, np.float32(2.4))
        a_tan = self._cell_a_tan[idx1]
        q2 = (v_rad / a_rad) ** 2 + v_tan_eff_sq / (a_tan * a_tan)

        # Gentle axial intensity falloff for nuclei centered slightly off-plane
        dof_z = np.float32(max(self._cell_spacing * 0.75, 5.0))
        axial_atten = np.exp(-np.float32(0.5) * (tz / dof_z) ** 2)
        return q2, axial_atten

    # ──────────────────────────────────────────────────────────────────
    # Channel 1: DAPI Nuclear Fluorescence
    # ──────────────────────────────────────────────────────────────────

    def _render_dapi_viewport(self, geo: dict) -> np.ndarray:
        """Render 3D optical-sectioned DAPI nuclei with chromatin & widefield glow."""
        wx = geo["wx"]
        wy = geo["wy"]
        d_outer = geo["d_outer"]
        d_inner = geo["d_inner"]
        z = geo["z"]
        px_size = geo["px_size"]
        out_h, out_w = d_outer.shape

        img = np.zeros((out_h, out_w), dtype=np.float32)

        y_frac = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
        z_rel = abs(z) / max(self.outer_radius, 1.0)
        z_atten = float(np.clip(1.0 - 0.16 * z_rel, 0.74, 1.0))
        depth_2d = (0.78 + 0.22 * y_frac) * np.float32(z_atten)

        # 1. Faint defocused out-of-plane nuclei / widefield shell glow
        oof_nuc = geo["oof_fluo_nuc"]
        oof_mod = _sample_tile_grid(self._mucin_tex, wx, wy, scale=1.7)
        img += oof_nuc * (np.float32(15.0) + np.float32(12.0) * oof_mod) * depth_2d

        # 2. In-focus 3D basally aligned plump oval chromatin-textured nuclei
        wall = geo["wall"]
        if wall is not None:
            wy_i = wall["wy"]
            wx_i = wall["wx"]
            idx1 = wall["idx1"]
            edge_dist = wall["edge_dist"]
            d_sc = wall["d_outer_sc"]
            d_in = wall["d_inner"]
            W = np.float32(max(self.wall_thickness, 4.0))

            q2, axial_atten = self._eval_nucleus_coords(wall, z)

            # Plump crisp super-Gaussian nuclear envelope
            nuc_env = np.exp(-np.power(np.maximum(q2, np.float32(0.0)) * np.float32(1.02), np.float32(2.4)))

            # Strictly confine nuclei inside the epithelial wall & lateral cell boxes
            wall_clip = (1.0 / (1.0 + np.exp(np.clip((d_sc + np.float32(0.8)) * np.float32(2.6), -12.0, 12.0)))
                         * (1.0 / (1.0 + np.exp(np.clip((-d_in + np.float32(0.8)) * np.float32(2.6), -12.0, 12.0)))))
            mem_clip = np.float32(1.0) - np.exp(-((edge_dist / np.float32(0.58)) ** 2))
            nuc_env = nuc_env * wall_clip * mem_clip * axial_atten

            # Internal chromatin texture (euchromatin + bright mouse chromocenters)
            wx_w = wx[wy_i, wx_i]
            wy_w = wy[wy_i, wx_i]
            chrom = _sample_tile_1d(
                self._chromatin_tex,
                wx_w + self._cell_chrom_ox[idx1],
                wy_w + self._cell_chrom_oy[idx1],
                scale=1.55,
            )

            # Dark nucleolus void inside each nucleus
            c_pos = self._lattice_pos[idx1]
            c_norm = self._lattice_norm[idx1]
            u_nuc = self._cell_u_nuc[idx1]
            rad_shift = (u_nuc - np.float32(0.5)) * W
            vx = wall["dx"] - (c_pos[:, 0] + c_norm[:, 0] * rad_shift)
            vy = wall["dy"] - (c_pos[:, 1] + c_norm[:, 1] * rad_shift)
            vz = np.float32(z) - (c_pos[:, 2] + c_norm[:, 2] * rad_shift)
            v_rad = vx * c_norm[:, 0] + vy * c_norm[:, 1] + vz * c_norm[:, 2]
            t1 = self._cell_t1[idx1]
            t2 = self._cell_t2[idx1]
            vt1 = vx * t1[:, 0] + vy * t1[:, 1] + vz * t1[:, 2]
            vt2 = vx * t2[:, 0] + vy * t2[:, 1] + vz * t2[:, 2]
            a_rad = np.maximum(self._cell_a_rad_frac[idx1] * W, np.float32(2.4))
            a_tan = self._cell_a_tan[idx1]
            dr_nu = (v_rad / a_rad) - self._cell_nu_r[idx1]
            dt1_nu = (vt1 / a_tan) - self._cell_nu_t1[idx1]
            dt2_nu = (vt2 / a_tan) - self._cell_nu_t2[idx1]
            nu_r2 = (dr_nu * dr_nu + dt1_nu * dt1_nu + dt2_nu * dt2_nu) / (self._cell_nu_rad[idx1] ** 2)
            nucleolus_mask = np.float32(1.0) - np.float32(0.58) * np.exp(-nu_r2 * np.float32(1.5))

            # Subtle faint cytoplasmic autofluorescence in wall
            cyto_bg = wall_clip * np.float32(8.5)

            d_atten = depth_2d[wy_i, 0]
            nuc_sig = (nuc_env * chrom * nucleolus_mask
                       * self._cell_dapi_amp[idx1] * np.float32(160.0) * d_atten)

            img[wy_i, wx_i] = np.maximum(img[wy_i, wx_i], cyto_bg * d_atten) + nuc_sig

        # 3. Condensed pyknotic apoptotic nuclei / debris inside central lumen
        if self._n_debris > 0 and self.lumen_opacity > 0.05:
            x0, y0 = geo["x0"], geo["y0"]
            inv_px = 1.0 / px_size
            sw_scale = float(self.inner_radius / max(self._initial_inner_radius, 1.0))
            for j in range(self._n_debris):
                amp_d = float(self._debris_dapi[j])
                if amp_d <= 1.0:
                    continue
                dz_d = abs(float(self._debris_z[j]) * sw_scale - z)
                if dz_d > 30.0:
                    continue
                px_d = (self._cx + float(self._debris_dx[j]) * sw_scale - x0) * inv_px
                py_d = (self._cy + float(self._debris_dy[j]) * sw_scale - y0) * inv_px
                if px_d < -10 or px_d >= out_w + 10 or py_d < -10 or py_d >= out_h + 10:
                    continue
                ix_c = int(np.clip(round(px_d), 0, out_w - 1))
                iy_c = int(np.clip(round(py_d), 0, out_h - 1))
                if d_inner[iy_c, ix_c] > -3.0:
                    continue
                r_eff = (float(self._debris_size[j]) * 0.72 + dz_d * 0.14) * inv_px
                atten = self.lumen_opacity / (1.0 + (dz_d / 8.0) ** 2)
                val_d = amp_d * atten * 0.80
                ir = int(np.ceil(r_eff * 2.8)) + 1
                ix0, ix1 = max(0, int(px_d) - ir), min(out_w, int(px_d) + ir + 1)
                iy0, iy1 = max(0, int(py_d) - ir), min(out_h, int(py_d) + ir + 1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                yy_d, xx_d = np.ogrid[iy0:iy1, ix0:ix1]
                r2_d = ((xx_d - px_d) ** 2 + (yy_d - py_d) ** 2).astype(np.float32)
                img[iy0:iy1, ix0:ix1] += val_d * np.exp(-r2_d / max(r_eff * r_eff, 0.45))

        return np.clip(img, 0.0, 255.0)

    # ──────────────────────────────────────────────────────────────────
    # Channel 2: E-Cadherin Basolateral Epithelial Junctions
    # ──────────────────────────────────────────────────────────────────

    def _render_ecadherin_viewport(self, geo: dict) -> np.ndarray:
        """Render polarized basolateral E-cadherin junctions (honeycomb/palisade)."""
        wx = geo["wx"]
        wy = geo["wy"]
        d_outer = geo["d_outer"]
        d_inner = geo["d_inner"]
        z = geo["z"]
        px_size = geo["px_size"]
        out_h, out_w = d_outer.shape

        img = np.zeros((out_h, out_w), dtype=np.float32)

        y_frac = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
        z_rel = abs(z) / max(self.outer_radius, 1.0)
        z_atten = float(np.clip(1.0 - 0.14 * z_rel, 0.76, 1.0))
        depth_2d = (0.78 + 0.22 * y_frac) * np.float32(z_atten)

        # 1. Faint defocused out-of-plane wall shell + bud widefield glow
        oof_shell = geo["oof_fluo_shell"]
        img += oof_shell * np.float32(16.5) * depth_2d

        # 2. Crisp polarized basolateral junctions along the 3D epithelial wall
        wall = geo["wall"]
        if wall is not None:
            wy_i = wall["wy"]
            wx_i = wall["wx"]
            idx1 = wall["idx1"]
            edge_dist = wall["edge_dist"]
            d_sc = wall["d_outer_sc"]
            d_in = wall["d_inner"]
            u_wall = wall["u_wall"]

            m_out = 1.0 / (1.0 + np.exp(np.clip(d_sc * np.float32(2.4), -12.0, 12.0)))
            m_in = 1.0 / (1.0 + np.exp(np.clip(-d_in * np.float32(2.4), -12.0, 12.0)))
            in_wall = m_out * m_in

            cell_mod = self._cell_ecad_mod[idx1]
            wx_w = wx[wy_i, wx_i]
            wy_w = wy[wy_i, wx_i]
            mem_tex = _sample_tile_1d(self._chromatin_tex, wx_w, wy_w, scale=1.45)
            mem_mod = np.clip(0.76 + 0.30 * mem_tex, 0.55, 1.35) * cell_mod

            # A. Lateral cell-cell membranes (palisade in cross-section,
            #    polygonal honeycomb mesh in oblique bud tips & polar caps)
            w_lat = np.float32(max(0.95, 0.85 * px_size))
            lat_mem = np.exp(-((edge_dist / w_lat) ** 2)) * in_wall
            lat_pol = np.float32(1.18) - np.float32(0.32) * np.clip(u_wall, 0.0, 1.0)
            lat_sig = lat_mem * lat_pol * mem_mod * np.float32(130.0)

            # B. Bright apical-lateral adherens junction belt lining the lumen
            w_ap = np.float32(max(1.25, 1.05 * px_size))
            apical_belt = np.exp(-(((d_in - np.float32(0.4)) / w_ap) ** 2)) * m_out
            aj_vertex = apical_belt * lat_mem * np.float32(55.0)
            apical_sig = apical_belt * (np.float32(168.0) * (np.float32(0.82) + np.float32(0.22) * mem_tex)) + aj_vertex

            # C. Continuous softer basal membrane outline
            w_bas = np.float32(max(1.15, 0.95 * px_size))
            basal_line = np.exp(-(((d_sc + np.float32(0.5)) / w_bas) ** 2)) * m_in
            basal_sig = basal_line * np.float32(80.0) * (np.float32(0.80) + np.float32(0.22) * mem_tex)

            # D. Faint cytoplasmic E-cadherin background (excluded from nucleus)
            q2_nuc, _ = self._eval_nucleus_coords(wall, z)
            nuc_excl = np.float32(1.0) - np.float32(0.62) * np.exp(-np.maximum(q2_nuc, np.float32(0.0)) ** np.float32(2.0))
            cyto_fill = in_wall * nuc_excl * np.float32(15.5) * cell_mod

            junc = np.maximum(np.maximum(apical_sig, lat_sig), basal_sig)
            total = np.maximum(junc, cyto_fill) + np.minimum(lat_sig, apical_sig) * np.float32(0.22) + cyto_fill * np.float32(0.32)

            d_atten = depth_2d[wy_i, 0]
            img[wy_i, wx_i] += total * d_atten

        # 3. Very faint autofluorescent shed-cell ghosts inside lumen
        if self._n_debris > 0 and self.lumen_opacity > 0.1:
            x0, y0 = geo["x0"], geo["y0"]
            inv_px = 1.0 / px_size
            sw_scale = float(self.inner_radius / max(self._initial_inner_radius, 1.0))
            for j in range(0, self._n_debris, 3):
                dz_d = abs(float(self._debris_z[j]) * sw_scale - z)
                if dz_d > 28.0:
                    continue
                px_d = (self._cx + float(self._debris_dx[j]) * sw_scale - x0) * inv_px
                py_d = (self._cy + float(self._debris_dy[j]) * sw_scale - y0) * inv_px
                if px_d < -10 or px_d >= out_w + 10 or py_d < -10 or py_d >= out_h + 10:
                    continue
                ix_c = int(np.clip(round(px_d), 0, out_w - 1))
                iy_c = int(np.clip(round(py_d), 0, out_h - 1))
                if d_inner[iy_c, ix_c] > -4.0:
                    continue
                r_eff = (float(self._debris_size[j]) * 1.15 + dz_d * 0.16) * inv_px
                val_g = 22.0 * self.lumen_opacity / (1.0 + (dz_d / 9.5) ** 2)
                ir = int(np.ceil(r_eff * 2.5)) + 1
                ix0, ix1 = max(0, int(px_d) - ir), min(out_w, int(px_d) + ir + 1)
                iy0, iy1 = max(0, int(py_d) - ir), min(out_h, int(py_d) + ir + 1)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                yy_d, xx_d = np.ogrid[iy0:iy1, ix0:ix1]
                r2_d = ((xx_d - px_d) ** 2 + (yy_d - py_d) ** 2).astype(np.float32)
                img[iy0:iy1, ix0:ix1] += val_g * np.exp(-r2_d / max(r_eff * r_eff, 0.8))

        return np.clip(img, 0.0, 255.0)

    # ──────────────────────────────────────────────────────────────────
    # Optics, Camera Noise & Exposure Scaling (Exact Linear Model)
    # ──────────────────────────────────────────────────────────────────

    def _get_vignette_map(self, shape: tuple[int, int], mode: int) -> np.ndarray:
        key = (shape[0], shape[1], mode)
        if key not in self._vignette_cache:
            h, w = shape
            strength = 0.045 if mode == 0 else 0.085
            cx_off, cy_off = (0.04, -0.03) if mode == 0 else (-0.03, 0.04)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w * 0.5) / (w * 0.5) - cx_off) ** 2 + ((yy - h * 0.5) / (h * 0.5) - cy_off) ** 2
            self._vignette_cache[key] = np.clip(1.0 - strength * r2, 0.65, 1.0).astype(np.float32)
        return self._vignette_cache[key]

    def _apply_sensor_optics(self, img_f: np.ndarray, mode: int,
                             exposure: float, intensity: float,
                             px_size: float) -> np.ndarray:
        """Apply PSF, widefield glow, vignette, linear (exp/50)*intensity, sCMOS noise."""
        f = img_f.astype(np.float32, copy=True)

        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") if hasattr(self, "state_devices") else None
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros(f.shape, dtype=np.uint8)

        psf_mult = float(modality.get("psf_sigma_mult", 1.0))
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
            psf_mult *= sted_psf_sigma_mult(sted_sat)

        mag_scale = float(1.0 / max(px_size, 0.05))
        base_psf = 0.48 if mode == 0 else (0.68 if mode == 1 else 0.60)
        sigma = base_psf * (mag_scale ** 0.45) * psf_mult
        if sigma > 0.15:
            f = cv2.GaussianBlur(f, (0, 0), sigma)

        # Soft widefield fluorescence halo (DAPI & E-cadherin)
        if mode > 0:
            glow_frac = 0.16 if mode == 1 else 0.18
            glow_sigma = 6.5 * (mag_scale ** 0.5)
            f += glow_frac * _fast_blur(f, glow_sigma)

        # Photobleaching support if enabled on self._pipeline[mode]
        pipe = self._pipeline.get(mode)
        if mode > 0 and pipe is not None and pipe.photobleach_rate > 0:
            bleach_rate = pipe.photobleach_rate * modality.get("bleach_rate_mult", 1.0)
            fluor = self._active_fluorophore()
            if fluor is not None:
                bleach_rate *= float(fluor.bleach_kx)
            exp_eff = min(float(exposure), float(modality.get("exposure_ceiling_ms", float("inf"))))
            pipe._total_exposure += exp_eff
            f *= float(np.exp(-bleach_rate * pipe._total_exposure))

        # Linear exposure & illumination scaling: (exposure / 50) * intensity
        exp_capped = min(float(exposure), float(modality.get("exposure_ceiling_ms", float("inf"))))
        gain = (exp_capped / 50.0) * float(intensity)
        f *= np.float32(gain)
        f *= self._get_vignette_map(f.shape, mode)

        # Camera baseline offset + sCMOS read noise + Poisson shot noise
        rng = self._cam_rng.get(mode, self._cam_rng[0])
        offset = np.float32(1.2 if mode > 0 else 1.0)
        read_std = np.float32(1.0 if mode == 0 else 1.2)
        photon_k = np.float32(0.15 if mode == 0 else 0.23)
        f += offset
        noise = rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, np.float32(0.0))))

        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────
    # SimBase Pipeline Integration
    # ──────────────────────────────────────────────────────────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply Z-drift defocus only (intentional focal_plane is true 3D Z-slicing)."""
        drift = abs(getattr(self, "tissue_z", 0.0))
        half_dof = self._dof / 2.0
        if drift <= half_dof:
            return img
        sigma = min((drift - half_dof) * self._blur_scale_table.get(
            self.current_objectiv, 0.5), 30.0)
        if sigma < 0.3:
            return img
        return cv2.GaussianBlur(img, (0, 0), sigma)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear exposure/intensity scaling (used if called directly)."""
        scale = (float(exposure) / 50.0) * float(intensity)
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render clean viewport-sized BGR uint8 image for the active channel."""
        x0, y0, fov_world, out_w, out_h = self._viewport_world_bounds()
        geo = self._get_slice_geometry(x0, y0, fov_world, out_w, out_h)
        if mode == 0:
            gray_f = self._render_brightfield_viewport(geo)
        elif mode == 1:
            gray_f = self._render_dapi_viewport(geo)
        elif mode == 2:
            gray_f = self._render_ecadherin_viewport(geo)
        elif mode in self._extra_channels:
            extra = self._extra_channels[mode].get("image")
            if extra is not None:
                gray_f = extra.astype(np.float32)
                if gray_f.shape[:2] != (out_h, out_w):
                    gray_f = cv2.resize(gray_f, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            else:
                gray_f = self._render_brightfield_viewport(geo)
        else:
            gray_f = self._render_brightfield_viewport(geo)
        gray_u8 = np.clip(gray_f, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0,
                   **kwargs) -> np.ndarray:
        """Capture a 512x512 uint8 frame with true 3D Z-sectioning & camera optics."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        x0, y0, fov_world, out_w, out_h = self._viewport_world_bounds()
        geo = self._get_slice_geometry(x0, y0, fov_world, out_w, out_h)

        if self.mode == 0:
            clean = self._render_brightfield_viewport(geo)
        elif self.mode == 1:
            clean = self._render_dapi_viewport(geo)
        elif self.mode == 2:
            clean = self._render_ecadherin_viewport(geo)
        elif self.mode in self._extra_channels:
            extra = self._extra_channels[self.mode].get("image")
            if extra is not None:
                clean = extra.astype(np.float32)
                if clean.ndim == 3:
                    clean = cv2.cvtColor(clean.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                if clean.shape != (out_h, out_w):
                    clean = cv2.resize(clean, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            else:
                clean = self._render_brightfield_viewport(geo)
        else:
            clean = self._render_brightfield_viewport(geo)

        viewport = self._apply_defocus(clean)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)
        viewport = self._apply_lightsheet_envelope(viewport)
        viewport = self._apply_sim_pattern(viewport)

        out = self._apply_sensor_optics(
            viewport, self.mode, exposure=exposure, intensity=intensity,
            px_size=geo["px_size"],
        )
        return self._finalize_output(out)

    # ──────────────────────────────────────────────────────────────────
    # Dynamics: Temperature, Matrigel Integrity & Forskolin Swelling
    # ──────────────────────────────────────────────────────────────────

    def _temp_factor(self) -> float:
        """Temperature-dependent metabolic rate factor (Q10 ~ 2.0, ref 37°C)."""
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.0 ** ((temp - 37.0) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42.0) * 0.3)
        return float(factor)

    def _matrigel_integrity(self) -> float:
        """Matrigel gel integrity vs temperature (liquid <=4°C, gelled >=15°C)."""
        temp = self._get_temperature()
        if temp <= 4:
            return 0.0
        elif temp < 15:
            return float((temp - 4.0) / 11.0)
        return 1.0

    def enable_swelling(self, swell_rate=2.0, max_expansion=40.0,
                        shrink_rate=0.5):
        """Enable forskolin/CFTR-driven lumen swelling assay."""
        self._swell_enabled = True
        self._swell_rate = float(swell_rate)
        self._swell_max = float(max_expansion)
        self._shrink_rate = float(shrink_rate)

    def step(self, dt=1.0):
        """Advance organoid dynamics by *dt* time units."""
        self._time += dt
        self._accumulate_z_drift(dt)

        tfactor = self._temp_factor()
        effective_dt = dt * tfactor

        if self._swell_enabled:
            perf = self.state_devices.get("Perfusion", {})
            label = perf.get("label", "Off") if isinstance(perf, dict) else str(perf)
            self._drug_active = (label == "Drug")

            if self._drug_active:
                self._lumen_delta = min(
                    self._lumen_delta + self._swell_rate * effective_dt,
                    self._swell_max,
                )
            else:
                self._lumen_delta = max(
                    0.0,
                    self._lumen_delta - self._shrink_rate * effective_dt,
                )

            # Area-conserving wall thinning as lumen inflates
            r0 = self._initial_inner_radius
            R0 = r0 + self._initial_wall_thickness
            d = self._lumen_delta
            self.inner_radius = float(r0 + d)
            self.outer_radius = float(np.sqrt(R0 * R0 + 2.0 * r0 * d + d * d))
            self.wall_thickness = float(self.outer_radius - self.inner_radius)
            self._dirty = True
            self._slice_cache_key = None

    def step_autonomous(self, dt=1.0):
        """Step without SLM effects (for RealtimeEngine)."""
        self.step(dt)

    def get_swelling_state(self):
        """Get current swelling state for ground truth."""
        return {
            "enabled": self._swell_enabled,
            "drug_active": self._drug_active,
            "lumen_delta": round(float(self._lumen_delta), 1),
            "current_inner_radius": round(float(self.inner_radius), 1),
            "current_outer_radius": round(float(self.outer_radius), 1),
            "current_wall_thickness": round(float(self.wall_thickness), 1),
            "expansion_fraction": round(
                float(self._lumen_delta / self._swell_max)
                if self._swell_max > 0 else 0.0, 3
            ),
        }

    # ──────────────────────────────────────────────────────────────────
    # Extra channels & Ground truth APIs
    # ──────────────────────────────────────────────────────────────────

    def add_channel(self, mode_id, name, led, filt, render_fn):
        self._extra_channels[mode_id] = {
            "name": name, "led": led, "filter": filt,
            "render_fn": render_fn, "image": None,
        }

    def _slice_radii(self):
        """Compute base (unperturbed) outer and inner slice radii at current Z."""
        z = self.focal_plane - self.tissue_z
        R = self.outer_radius
        r = self.inner_radius
        r_out_sq = R * R - z * z
        r_out = float(np.sqrt(max(0.0, r_out_sq)))
        r_in_sq = r * r - z * z
        r_in = float(np.sqrt(max(0.0, r_in_sq))) if r_in_sq > 0 else 0.0
        return r_out, r_in

    def _analytical_nuclei_count(self, r_out, r_in):
        """Count visible epithelial nuclei for the given Z-slice radii."""
        if r_out < 1.0:
            return 0
        spacing = max(getattr(self, "_cell_spacing", 7.0), 4.0)
        if r_in > 2.0:
            nuc_ring_r = r_in + (r_out - r_in) * 0.65
            circumference = 2.0 * np.pi * nuc_ring_r
            return max(8, int(circumference / spacing))
        area = np.pi * r_out * r_out
        return max(8, int(area / (spacing * spacing)))

    def get_ground_truth(self):
        r_out, r_in = self._slice_radii()
        z_from_center = self.focal_plane - self.tissue_z
        n_visible = self._analytical_nuclei_count(r_out, r_in)

        return {
            "outer_radius": round(float(self.outer_radius), 1),
            "inner_radius": round(float(self.inner_radius), 1),
            "wall_thickness": round(float(self.wall_thickness), 1),
            "n_cells": self.n_cells,
            "morphology": self.morphology,
            "n_buds": self.n_buds,
            "lumen_diameter": round(float(self.inner_radius * 2), 1),
            "current_z": round(float(z_from_center), 1),
            "slice_outer_radius": round(float(r_out), 1),
            "slice_inner_radius": round(float(r_in), 1),
            "lumen_visible": bool(r_in > 0),
            "n_visible_cells": n_visible,
            "temperature_C": round(self._get_temperature(), 1),
            "matrigel_integrity": round(self._matrigel_integrity(), 2),
        }

    def get_z_profile(self, n_slices=20):
        z_values = np.linspace(-self.outer_radius, self.outer_radius, n_slices)
        profile = []
        R = self.outer_radius
        r = self.inner_radius
        for z in z_values:
            r_out = float(np.sqrt(max(0.0, R * R - z * z)))
            r_in_sq = r * r - z * z
            r_in = float(np.sqrt(max(0.0, r_in_sq))) if r_in_sq > 0 else 0.0
            n_vis = self._analytical_nuclei_count(r_out, r_in)
            profile.append({
                "z": round(float(z), 1),
                "outer_radius": round(float(r_out), 1),
                "inner_radius": round(float(r_in), 1),
                "lumen_visible": bool(r_in > 0),
                "n_visible": n_vis,
            })
        return profile

    def get_morphology(self):
        return self.morphology
