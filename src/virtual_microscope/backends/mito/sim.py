"""Multi-cell 60x confocal mitochondrial dynamics simulator.

A confluent/sub-confluent field of 3-5 neighboring spread mammalian cells
(COS-7 / HeLa / U2OS-like morphology) plus partial edge neighbors, each
containing a dense branching, curving perinuclear mitochondrial reticulum
wrapped tightly around a dark oval nuclear void, with continuous homeostatic
fission/fusion dynamics and reversible CCCP depolarization & washout.

World scale: 1 pixel = 0.1 µm (so 512 px = 51.2 µm, ~60x confocal FOV).

Channels:
  - mode 0 (brightfield): Multi-cell Zernike positive phase-contrast with
    organic spread cell borders, bright phase halos, translucent oval nuclei
    with irregular nucleoli, perinuclear vesicles, and phase-dense filaments.
  - mode 1 (DAPI): Clean chromatin-textured oval nuclei for all 3-5 cells
    (and partial edge cells) with chromocenters and nucleolar voids.
  - mode 2 (MitoTracker): 60x confocal MitoTracker Green FM showing fine
    diffraction-limited branching tubules, perinuclear plexus, peripheral
    puncta, and subtle confocal depth haze around dark oval nuclear voids.
  - mode 3 (TMRM): Nernstian membrane-potential (Δψm) fluorescence on the
    same multi-cell network with natural per-tubule/segment potential
    heterogeneity; collapses dramatically under CCCP and recovers on washout.
"""

from __future__ import annotations

import math
import numpy as np
import cv2
from scipy.spatial import cKDTree

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _chaikin_smooth(pts: list[tuple[float, float]], passes: int = 1) -> np.ndarray:
    """Fast Chaikin corner-cutting smoothing keeping endpoints fixed."""
    arr = np.asarray(pts, dtype=np.float32)
    for _ in range(passes):
        n = len(arr)
        if n < 3:
            return arr
        out = np.empty((2 * n, 2), dtype=np.float32)
        out[0] = arr[0]
        out[-1] = arr[-1]
        out[1:-1:2] = 0.75 * arr[:-1] + 0.25 * arr[1:]
        out[2:-1:2] = 0.25 * arr[:-1] + 0.75 * arr[1:]
        arr = out
    return arr


def _periodic_noise(shape: tuple[int, int], sigma: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-std tileable Gaussian-filtered noise in Fourier space."""
    h, w = shape
    ky = np.fft.fftfreq(h)
    kx = np.fft.fftfreq(w)
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    raw = rng.standard_normal((h, w))
    field = np.real(np.fft.ifft2(np.fft.fft2(raw) * g)).astype(np.float32)
    std = float(field.std())
    if std > 1e-6:
        field = (field - float(field.mean())) / std
    return field


class MitoSim(SimBase):
    """Multi-cell 60x confocal mitochondrial network simulator with reversible CCCP."""

    continuous = True

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling shared across BF and fluorescence channels."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_tubules: int = 380,
        fragmentation: float = 0.0,
        fission_rate: float = 0.03,
        fusion_rate: float = 0.03,
        n_cells: int = 3,
        seed: int = 42,
        fixed_dt: float = 5.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=2,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,          # DAPI
                ("TagGFP2(483/506)", "BLUE"): 2,      # MitoTracker Green FM (490/516 nm)
                ("mScarlet3(569/592)", "GREEN"): 3,   # TMRM membrane-potential dye
            },
        )

        self._seed = seed
        self._init_n_tubules = max(24, int(n_tubules))
        self._init_fragmentation = float(np.clip(fragmentation, 0.0, 1.0))
        self._n_cells_req = int(np.clip(n_cells, 3, 5))
        self._noise_rng = np.random.default_rng(seed + 6666)

        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 60,
        }
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.5, noise={"photon_scale": 34.0, "read_std": 1.1},
                vignette=0.09, rng_seed=seed + 400),
            1: OpticalPipeline(
                psf_sigma=0.95, noise={"photon_scale": 6.8, "read_std": 1.9},
                vignette=0.09, chromatic=chromatic_fl, rng_seed=seed + 401),
            2: OpticalPipeline(
                psf_sigma=0.72, noise={"photon_scale": 5.2, "read_std": 2.0},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 402),
            3: OpticalPipeline(
                psf_sigma=0.76, noise={"photon_scale": 5.0, "read_std": 2.0},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 403),
        }

        self._register_modality_profiles({
            "widefield_scout": {
                "psf_sigma_mult": 1.15,
                "exposure_ceiling_ms": 200.0,
                "bleach_rate_mult": 0.3,
            },
            "confocal": {
                "psf_sigma_mult": 0.72,
                "exposure_ceiling_ms": 500.0,
                "bleach_rate_mult": 1.0,
            },
            "sted_burst": {
                "psf_sigma_mult": 0.25,
                "exposure_ceiling_ms": 50.0,
                "bleach_rate_mult": 8.0,
                "channels_allowed": ["TagGFP2(483/506)"],
            },
        })

        # Dynamics
        self.fission_rate = float(fission_rate)
        self.fusion_rate = float(fusion_rate)
        self._step_count = 0
        self._cleanup_accum = 0.0
        self._event_log = []
        self._fixed_sample = False

        # Membrane potential and drug response
        self._membrane_potential = 1.0
        self._base_fission_rate = float(fission_rate)
        self._base_fusion_rate = float(fusion_rate)
        self._drug_active = False
        self._drug_name = None
        self._drug_target_psi = 1.0
        self._drug_rate = 0.0
        self._drug_washing_out = False
        self._drug_profiles = {
            "cccp": {"target_psi": 0.05, "onset_rate": 0.14, "washout_rate": 0.10},
            "fccp": {"target_psi": 0.02, "onset_rate": 0.16, "washout_rate": 0.08},
            "oligomycin": {"target_psi": 0.55, "onset_rate": 0.08, "washout_rate": 0.08},
            "rotenone": {"target_psi": 0.28, "onset_rate": 0.10, "washout_rate": 0.07},
        }

        # Build multi-cell spread monolayer & oval nuclei geometry
        self._build_cell_geometry(seed)

        # Generate branching multi-cell mitochondrial networks
        self._tubules: list[dict] = []
        self._target_mean_pts = 10.0
        self._target_n_tubules = self._init_n_tubules
        self._generate_network(self._init_n_tubules, self._init_fragmentation)

        # Lazy static/dynamic render caches
        self._dirty = True
        self._render_cache: dict[tuple, np.ndarray] = {}
        self._static_bf_base: np.ndarray | None = None
        self._static_tx_base: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._static_mito_fields: dict | None = None
        self._static_tex_w: dict | None = None
        self._nuc_world_cache: np.ndarray | None = None

        # Modular rig optics declarations
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("mitotracker", 2, "MitoTracker"),
            SampleFluorophore("tmrm", 3, "mScarlet3"),
        ]

    # ----------------------------------------------------------------
    # Multi-cell spread monolayer & oval nucleus geometry
    # ----------------------------------------------------------------

    def _build_cell_geometry(self, seed: int):
        """Construct 3-5 neighboring spread mammalian cells + 2-3 partial edge
        cells filling the 60x confocal FOV, each with a dark oval nuclear void
        and organic Voronoi-partitioned spread cytoplasm separated by narrow
        extracellular clefts."""
        ws = self.width
        grng = np.random.default_rng(seed + 1337)

        # Iconic multi-cell spread monolayer layouts (3-5 full cells + partial edge neighbors)
        if self._n_cells_req == 3:
            # 3 large prominent spread cells + 3 partial corner/edge neighbors (canonical 60x confocal)
            interior_templates = [
                (0.42, 0.30, 0.31, 1.46, -0.18),
                (0.58, 0.72, 0.32, 1.48, -0.30),
                (0.20, 0.56, 0.25, 1.42, 1.32),
            ]
            edge_templates = [
                (0.05, 0.04, 0.19, 1.25, 0.50),
                (0.95, 0.26, 0.21, 1.32, 0.80),
                (0.95, 0.94, 0.20, 1.28, -0.55),
            ]
        elif self._n_cells_req == 5:
            interior_templates = [
                (0.37, 0.27, 0.23, 1.34, -0.20),
                (0.64, 0.73, 0.24, 1.36, -0.32),
                (0.20, 0.57, 0.21, 1.32, 1.25),
                (0.77, 0.28, 0.21, 1.30, 0.65),
                (0.27, 0.84, 0.20, 1.28, -0.45),
            ]
            edge_templates = [
                (0.04, 0.07, 0.16, 1.22, 0.40),
                (0.96, 0.62, 0.17, 1.25, 1.10),
            ]
        else:  # default n_cells == 4 (3 large central + 1 upper-right + 2 partial edge)
            interior_templates = [
                (0.41, 0.29, 0.26, 1.38, -0.20),
                (0.59, 0.72, 0.27, 1.40, -0.34),
                (0.21, 0.56, 0.22, 1.36, 1.26),
                (0.81, 0.30, 0.21, 1.30, 0.62),
            ]
            edge_templates = [
                (0.06, 0.06, 0.18, 1.25, 0.45),
                (0.93, 0.91, 0.19, 1.26, -0.55),
            ]

        # Global subtle orientation jitter per seed (seed==0 stays near canonical framing)
        rot_global = 0.0 if seed == 0 else float(grng.uniform(-0.45, 0.45))
        flip_x = (seed != 0) and bool(grng.random() < 0.35)
        cg, sg = math.cos(rot_global), math.sin(rot_global)

        def _transform_pt(fx: float, fy: float) -> tuple[float, float]:
            dx, dy = fx - 0.5, fy - 0.5
            if flip_x:
                dx = -dx
            rx = dx * cg - dy * sg + 0.5
            ry = dx * sg + dy * cg + 0.5
            return rx * ws, ry * ws

        specs = []
        for idx, (fx, fy, r_frac, elong, ang) in enumerate(interior_templates):
            jit = 0.015 if seed == 0 else 0.032
            cx, cy = _transform_pt(
                fx + float(grng.uniform(-jit, jit)),
                fy + float(grng.uniform(-jit, jit)),
            )
            cx = float(np.clip(cx, 0.15 * ws, 0.85 * ws))
            cy = float(np.clip(cy, 0.15 * ws, 0.85 * ws))
            axis_ang = (-ang if flip_x else ang) + rot_global + float(grng.uniform(-0.18, 0.18))
            specs.append({
                "id": idx,
                "cx": cx,
                "cy": cy,
                "radius": r_frac * ws * float(grng.uniform(0.94, 1.06)),
                "elong": elong * float(grng.uniform(0.93, 1.07)),
                "axis": axis_ang,
                "is_partial": False,
            })

        base_id = len(specs)
        for k, (fx, fy, r_frac, elong, ang) in enumerate(edge_templates):
            cx, cy = _transform_pt(
                fx + float(grng.uniform(-0.025, 0.025)),
                fy + float(grng.uniform(-0.025, 0.025)),
            )
            axis_ang = (-ang if flip_x else ang) + rot_global + float(grng.uniform(-0.25, 0.25))
            specs.append({
                "id": base_id + k,
                "cx": cx,
                "cy": cy,
                "radius": r_frac * ws * float(grng.uniform(0.92, 1.08)),
                "elong": elong,
                "axis": axis_ang,
                "is_partial": True,
            })

        # Compute smooth anisotropic Voronoi partition with organic scalloped lobes
        yy, xx = np.mgrid[0:ws, 0:ws].astype(np.float32)
        n_tot = len(specs)
        norm_dists = np.empty((n_tot, ws, ws), dtype=np.float32)

        for i, sp in enumerate(specs):
            dx = xx - np.float32(sp["cx"])
            dy = yy - np.float32(sp["cy"])
            ca = math.cos(sp["axis"])
            sa = math.sin(sp["axis"])
            lx = dx * ca + dy * sa
            ly = -dx * sa + dy * ca
            el = float(sp["elong"])
            # Anisotropic radial distance normalized by cell spread radius
            r_aniso = np.hypot(lx / el, ly * (el ** 0.45))
            th = np.arctan2(ly, lx)
            p1, p2, p3 = grng.uniform(0.0, 2.0 * math.pi, 3)
            lobe_mod = (
                1.0
                + 0.14 * np.cos(3.0 * th + p1)
                + 0.09 * np.cos(5.0 * th + p2)
                + 0.05 * np.cos(7.0 * th + p3)
            )
            norm_dists[i] = r_aniso / (np.float32(sp["radius"]) * lobe_mod)

        order = np.argsort(norm_dists, axis=0)
        best_idx = order[0]
        d_first = np.take_along_axis(norm_dists, order[0:1], axis=0)[0]
        d_second = np.take_along_axis(norm_dists, order[1:2], axis=0)[0]

        # Narrow organic extracellular cleft between adjacent spread cells
        cleft_gap = 0.036
        inside_any = (d_first < 1.0) & ((d_second - d_first) > cleft_gap)

        self._cell_id_map = np.full((ws, ws), -1, dtype=np.int16)
        self._cell_mask_w = np.zeros((ws, ws), dtype=np.float32)
        self._cell_dist_in = np.zeros((ws, ws), dtype=np.float32)
        self._nuc_mask_w = np.zeros((ws, ws), dtype=np.float32)
        self._nuc_dist_in = np.zeros((ws, ws), dtype=np.float32)

        self._cells: list[dict] = []
        self._nucleoli: list[tuple] = []
        self._chromocenters: list[tuple] = []
        self._phase_vesicles: list[tuple] = []
        self._nuc_polys_w: list[np.ndarray] = []

        for i, sp in enumerate(specs):
            raw_bin = ((best_idx == i) & inside_any).astype(np.uint8)
            if int(raw_bin.sum()) < 450:
                continue
            # Smooth jagged Voronoi corners into graceful organic focal-adhesion arcs
            soft = cv2.GaussianBlur(raw_bin.astype(np.float32), (0, 0), 3.6)
            clean_bin = (soft >= 0.48).astype(np.uint8)
            # Keep largest connected component
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(clean_bin, connectivity=8)
            if n_lbl <= 1:
                continue
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            clean_bin = (lbls == largest).astype(np.uint8)
            area = int(clean_bin.sum())
            if area < 450:
                continue

            dist_in = cv2.distanceTransform(clean_bin, cv2.DIST_L2, 5)
            # Soft antialiased cell alpha mask
            cell_alpha = np.clip(cv2.GaussianBlur(clean_bin.astype(np.float32), (0, 0), 0.9), 0.0, 1.0)

            cid = len(self._cells)
            self._cell_id_map[clean_bin > 0] = cid
            self._cell_mask_w = np.maximum(self._cell_mask_w, cell_alpha)
            self._cell_dist_in = np.maximum(self._cell_dist_in, dist_in)

            # Find deep cytoplasmic center for oval nucleus placement
            cy_pts, cx_pts = np.where(clean_bin > 0)
            mean_cx = float(cx_pts.mean())
            mean_cy = float(cy_pts.mean())
            max_idx = int(np.argmax(dist_in))
            peak_y, peak_x = divmod(max_idx, ws)
            max_clear = float(dist_in[peak_y, peak_x])

            mtoc_angle = sp["axis"] + float(grng.uniform(-0.45, 0.45))

            # Build oval/slightly bean-shaped dark nuclear void (only if cell has room)
            has_nucleus = (not sp["is_partial"]) or (max_clear >= 28.0)
            nuc_poly = None
            nuc_a = nuc_b = nuc_angle = 0.0
            ncx, ncy = float(peak_x), float(peak_y)

            if has_nucleus:
                # Realistic 60x confocal oval nucleus size (~42-50 px semi-major, ~30-37 px semi-minor)
                scale_n = float(np.clip(max_clear / 58.0, 0.68, 1.08))
                nuc_a = ws * float(grng.uniform(0.082, 0.096)) * scale_n
                nuc_b = nuc_a * float(grng.uniform(0.68, 0.78))
                # Ensure comfortable perinuclear ring inside cell cytoplasm
                nuc_a = min(nuc_a, max(20.0, max_clear * 0.76))
                nuc_b = min(nuc_b, max(15.0, max_clear * 0.62))
                nuc_angle = sp["axis"] + float(grng.uniform(-0.24, 0.24))

                # Gently offset nucleus away from MTOC side so MTOC holds a lush perinuclear plexus
                shift_n = min(10.0, max(0.0, max_clear - nuc_a - 10.0) * 0.45)
                cand_x = float(peak_x) - shift_n * math.cos(mtoc_angle)
                cand_y = float(peak_y) - shift_n * math.sin(mtoc_angle)
                if (0 <= int(cand_y) < ws and 0 <= int(cand_x) < ws
                        and dist_in[int(cand_y), int(cand_x)] > nuc_b + 8.0):
                    ncx, ncy = cand_x, cand_y

                nt = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
                lx = nuc_a * np.cos(nt)
                ly = nuc_b * np.sin(nt)
                # Subtle organic kidney/oval waviness
                d_ang = np.arctan2(np.sin(nt + math.pi * 0.5), np.cos(nt + math.pi * 0.5))
                bean_d = float(grng.uniform(0.04, 0.11)) * nuc_b
                ly = ly + bean_d * np.exp(-(d_ang / 0.68) ** 2)
                np1, np2 = grng.uniform(0.0, 2.0 * math.pi, 2)
                wob = 1.0 + 0.020 * np.cos(2.0 * nt + np1) + 0.014 * np.cos(3.0 * nt + np2)
                lx *= wob
                ly *= wob
                ca, sa = math.cos(nuc_angle), math.sin(nuc_angle)
                nx = ncx + lx * ca - ly * sa
                ny = ncy + lx * sa + ly * ca

                # Shrink slightly if any perimeter point approaches cell boundary
                for _ in range(8):
                    ix = np.clip(np.rint(nx).astype(int), 0, ws - 1)
                    iy = np.clip(np.rint(ny).astype(int), 0, ws - 1)
                    if float(dist_in[iy, ix].min()) >= 11.0:
                        break
                    nx = ncx + (nx - ncx) * 0.90
                    ny = ncy + (ny - ncy) * 0.90
                    nuc_a *= 0.90
                    nuc_b *= 0.90

                nuc_poly = np.stack([nx, ny], axis=1).astype(np.float32)
                ncx = float(nx.mean())
                ncy = float(ny.mean())
                self._nuc_polys_w.append(nuc_poly)

                nuc_hi = np.zeros((ws * 2, ws * 2), dtype=np.uint8)
                cv2.fillPoly(nuc_hi, [np.rint(nuc_poly * 2.0).astype(np.int32)], 255, lineType=cv2.LINE_AA)
                nuc_alpha = cv2.resize(nuc_hi, (ws, ws), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                nuc_bin_i = (nuc_alpha >= 0.5).astype(np.uint8)
                nuc_din_i = cv2.distanceTransform(nuc_bin_i, cv2.DIST_L2, 5)
                nuc_dout_i = cv2.distanceTransform(1 - nuc_bin_i, cv2.DIST_L2, 5)

                self._nuc_mask_w = np.maximum(self._nuc_mask_w, nuc_alpha)
                self._nuc_dist_in = np.maximum(self._nuc_dist_in, nuc_din_i)

                # 1-2 irregular nucleoli + 4-7 heterochromatin chromocenters per nucleus
                ca, sa = math.cos(nuc_angle), math.sin(nuc_angle)
                n_nucl = int(grng.choice([1, 2, 2]))
                placed = []
                for ni in range(n_nucl):
                    sx = float(grng.uniform(-0.42, 0.42))
                    sy = float(grng.uniform(-0.34, 0.34))
                    if any(math.hypot(sx - px, sy - py) < 0.32 for px, py in placed):
                        sx, sy = -sx * 0.8, -sy * 0.8
                    placed.append((sx, sy))
                    px = ncx + sx * nuc_a * ca - sy * nuc_b * sa
                    py = ncy + sx * nuc_a * sa + sy * nuc_b * ca
                    rx = float(grng.uniform(0.14, 0.22) * nuc_b)
                    ry = float(rx * grng.uniform(0.68, 0.92))
                    self._nucleoli.append((px, py, rx, ry, float(grng.uniform(0, 180)), float(grng.uniform(0.65, 0.95))))
                for _ in range(int(grng.integers(4, 8))):
                    sx = float(grng.uniform(-0.70, 0.70))
                    sy = float(grng.uniform(-0.62, 0.62))
                    if sx * sx + sy * sy < 0.72:
                        px = ncx + sx * nuc_a * ca - sy * nuc_b * sa
                        py = ncy + sx * nuc_a * sa + sy * nuc_b * ca
                        self._chromocenters.append((px, py, float(grng.uniform(2.0, 4.8)), float(grng.uniform(0.28, 0.60))))
            else:
                nuc_dout_i = np.full((ws, ws), 999.0, dtype=np.float32)

            # Per-cell boundary deflection gradients
            cgx = cv2.Sobel(dist_in, cv2.CV_32F, 1, 0, ksize=3)
            cgy = cv2.Sobel(dist_in, cv2.CV_32F, 0, 1, ksize=3)
            cnorm = np.hypot(cgx, cgy) + 1e-6
            ngx = cv2.Sobel(nuc_dout_i, cv2.CV_32F, 1, 0, ksize=3)
            ngy = cv2.Sobel(nuc_dout_i, cv2.CV_32F, 0, 1, ksize=3)
            nnorm = np.hypot(ngx, ngy) + 1e-6

            self._cells.append({
                "id": cid,
                "cx": mean_cx,
                "cy": mean_cy,
                "radius": float(math.sqrt(area / math.pi)),
                "axis": sp["axis"],
                "is_partial": sp["is_partial"],
                "has_nucleus": has_nucleus,
                "nuc_cx": ncx,
                "nuc_cy": ncy,
                "nuc_a": float(nuc_a),
                "nuc_b": float(nuc_b),
                "nuc_angle": float(nuc_angle),
                "nuc_radius": float(0.5 * (nuc_a + nuc_b)) if has_nucleus else 0.0,
                "mtoc_angle": float(mtoc_angle),
                "area": area,
                "dist_in": dist_in,
                "nuc_dist_out": nuc_dout_i,
                "cell_gx": cgx / cnorm,
                "cell_gy": cgy / cnorm,
                "nuc_gx": ngx / nnorm,
                "nuc_gy": ngy / nnorm,
                "nuc_poly_w": nuc_poly,
            })

        nuc_bin_all = (self._nuc_mask_w >= 0.5).astype(np.uint8)
        self._nuc_dist_out = cv2.distanceTransform(1 - nuc_bin_all, cv2.DIST_L2, 5)

        # Global gradients for legacy helpers
        cgx = cv2.Sobel(self._cell_dist_in, cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(self._cell_dist_in, cv2.CV_32F, 0, 1, ksize=3)
        cnorm = np.hypot(cgx, cgy) + 1e-6
        self._cell_gx = cgx / cnorm
        self._cell_gy = cgy / cnorm

        ngx = cv2.Sobel(self._nuc_dist_out, cv2.CV_32F, 1, 0, ksize=3)
        ngy = cv2.Sobel(self._nuc_dist_out, cv2.CV_32F, 0, 1, ksize=3)
        nnorm = np.hypot(ngx, ngy) + 1e-6
        self._nuc_gx = ngx / nnorm
        self._nuc_gy = ngy / nnorm

        # Primary cell back-compat attributes
        c0 = self._cells[0]
        self._cell_cx = c0["cx"]
        self._cell_cy = c0["cy"]
        self._cell_radius = c0["radius"]
        self._nuc_cx = c0["nuc_cx"]
        self._nuc_cy = c0["nuc_cy"]
        self._nuc_a = c0["nuc_a"]
        self._nuc_b = c0["nuc_b"]
        self._nuc_angle = c0["nuc_angle"]
        self._nuc_radius = c0["nuc_radius"]
        self._mtoc_angle = c0["mtoc_angle"]

        # Static perinuclear vesicles & subtle extracellular debris for phase contrast
        cyto_ys, cyto_xs = np.where(
            (self._cell_dist_in > 6.0) & (self._nuc_dist_out > 2.0) & (self._nuc_dist_out < 55.0)
        )
        if len(cyto_xs) > 0:
            dists = self._nuc_dist_out[cyto_ys, cyto_xs]
            weights = np.exp(-dists / 22.0)
            cdf_v = np.cumsum(weights)
            cdf_v /= cdf_v[-1]
            n_dark = int(grng.integers(140, 195))
            idx_d = np.clip(np.searchsorted(cdf_v, grng.random(n_dark)), 0, len(cyto_xs) - 1)
            for k in idx_d:
                self._phase_vesicles.append((
                    float(cyto_xs[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(cyto_ys[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(grng.uniform(0.60, 1.35)),
                    False,
                    float(grng.uniform(0.50, 0.95)),
                ))
            n_bright = int(grng.integers(18, 28))
            idx_b = np.clip(np.searchsorted(cdf_v, grng.random(n_bright)), 0, len(cyto_xs) - 1)
            for k in idx_b:
                self._phase_vesicles.append((
                    float(cyto_xs[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(cyto_ys[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(grng.uniform(0.80, 1.60)),
                    True,
                    float(grng.uniform(0.55, 0.95)),
                ))

        self._debris = []
        for _ in range(int(grng.integers(3, 6))):
            dx = float(grng.uniform(15, ws - 15))
            dy = float(grng.uniform(15, ws - 15))
            if self._cell_dist_in[int(dy), int(dx)] == 0:
                self._debris.append((dx, dy, float(grng.uniform(1.0, 2.2))))

    # ----------------------------------------------------------------
    # Per-cell cytoplasm containment & smooth boundary deflection
    # ----------------------------------------------------------------

    def _in_cell_cytoplasm(self, x: float, y: float, cell_id: int,
                           min_cell: float = 2.0, min_nuc: float = 1.2) -> bool:
        ix = int(round(x))
        iy = int(round(y))
        if ix < 1 or ix >= self.width - 1 or iy < 1 or iy >= self.height - 1:
            return False
        if int(self._cell_id_map[iy, ix]) != cell_id:
            return False
        cell = self._cells[cell_id]
        return bool(cell["dist_in"][iy, ix] > min_cell and cell["nuc_dist_out"][iy, ix] > min_nuc)

    def _in_cytoplasm(self, x: float, y: float) -> bool:
        ix = int(round(x))
        iy = int(round(y))
        if ix < 1 or ix >= self.width - 1 or iy < 1 or iy >= self.height - 1:
            return False
        return bool(self._cell_dist_in[iy, ix] > 3.0 and self._nuc_dist_out[iy, ix] > 2.0)

    def _in_cytoplasm_loose(self, x: float, y: float) -> bool:
        ix = int(round(x))
        iy = int(round(y))
        if ix < 1 or ix >= self.width - 1 or iy < 1 or iy >= self.height - 1:
            return False
        return bool(self._cell_dist_in[iy, ix] > 1.5 and self._nuc_dist_out[iy, ix] > 1.0)

    def _deflect_to_cell(self, x: float, y: float, cell: dict,
                         min_cell_margin: float = 3.0,
                         min_nuc_margin: float = 1.6) -> tuple[float, float, bool]:
        """Push (x, y) smoothly inside its own cell's cytoplasm and outside its nucleus."""
        ws = self.width
        x = float(np.clip(x, 2.0, ws - 3.0))
        y = float(np.clip(y, 2.0, ws - 3.0))
        ix, iy = int(round(x)), int(round(y))
        deflected = False

        dc = float(cell["dist_in"][iy, ix])
        if dc < min_cell_margin:
            push = (min_cell_margin - dc) + 1.1
            gx = float(cell["cell_gx"][iy, ix])
            gy = float(cell["cell_gy"][iy, ix])
            if abs(gx) + abs(gy) < 0.1:
                dx, dy = cell["cx"] - x, cell["cy"] - y
                d = math.hypot(dx, dy) + 1e-6
                gx, gy = dx / d, dy / d
            x += gx * push
            y += gy * push
            deflected = True

        x = float(np.clip(x, 2.0, ws - 3.0))
        y = float(np.clip(y, 2.0, ws - 3.0))
        ix, iy = int(round(x)), int(round(y))

        if cell["has_nucleus"]:
            dn = float(cell["nuc_dist_out"][iy, ix])
            if dn < min_nuc_margin:
                push = (min_nuc_margin - dn) + 1.1
                gx = float(cell["nuc_gx"][iy, ix])
                gy = float(cell["nuc_gy"][iy, ix])
                if abs(gx) + abs(gy) < 0.1:
                    dx, dy = x - cell["nuc_cx"], y - cell["nuc_cy"]
                    d = math.hypot(dx, dy) + 1e-6
                    gx, gy = dx / d, dy / d
                x += gx * push
                y += gy * push
                deflected = True

        return x, y, deflected

    # ----------------------------------------------------------------
    # Multi-cell branching mitochondrial reticulum generation
    # ----------------------------------------------------------------

    def _make_tubule_dict(
        self,
        points,
        width: float,
        brightness: float,
        cell_id: int = 0,
        tmrm_ratio: float | None = None,
        mt_weight: float | None = None,
    ) -> dict:
        if tmrm_ratio is None or mt_weight is None:
            # Distinct 3-mode Δψm contrast: emerald-green, golden-amber, & fiery orange-red
            u = float(self.rng.random())
            if u < 0.36:
                # Green-dominant tubule (vibrant emerald)
                mt_w = float(self.rng.uniform(1.05, 1.38))
                tm_r = float(self.rng.uniform(0.16, 0.46))
            elif u < 0.70:
                # Balanced polarized tubule (luminous golden-amber)
                mt_w = float(self.rng.uniform(0.82, 1.15))
                tm_r = float(self.rng.uniform(0.78, 1.25))
            else:
                # High-Δψm TMRM-rich tubule (warm burnt orange / vermilion-red)
                mt_w = float(self.rng.uniform(0.42, 0.72))
                tm_r = float(self.rng.uniform(1.55, 2.65))
            if tmrm_ratio is None:
                tmrm_ratio = tm_r
            if mt_weight is None:
                mt_weight = mt_w
        mod_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        return {
            "points": points,
            "width": float(width),
            "brightness": float(brightness),
            "mt_weight": float(mt_weight),
            "tmrm_ratio": float(tmrm_ratio),
            "cell_id": int(cell_id),
            "alive": True,
            "mod_phase": mod_phase,
            "mod_freq": float(self.rng.uniform(0.46, 0.92)),
            "tmrm_phase": mod_phase + float(self.rng.uniform(1.8, 4.2)),
            "seed_id": int(self.rng.integers(0, 2**31 - 1)),
        }

    def _generate_network(self, n_tubules: int, fragmentation: float):
        """Generate dense branching, curving perinuclear mitochondrial networks
        inside every cell in the multi-cell field."""
        self._tubules = []
        total_area = sum(c["area"] for c in self._cells)
        if total_area <= 0:
            return

        # Allocate tubules proportionally by cell cytoplasmic area (ensuring every full cell is lush)
        allocs = []
        for c in self._cells:
            frac = c["area"] / total_area
            n_c = max(8 if not c["is_partial"] else 4, int(round(n_tubules * frac)))
            allocs.append(n_c)

        for cell, n_c in zip(self._cells, allocs):
            self._generate_cell_network(cell, n_c, fragmentation)

        alive = [t for t in self._tubules if t["alive"]]
        if alive:
            self._target_mean_pts = float(np.mean([len(t["points"]) for t in alive]))
            self._target_n_tubules = len(alive)

    def _generate_cell_network(self, cell: dict, n_tubules: int, fragmentation: float):
        cid = cell["id"]
        dist_in = cell["dist_in"]
        nuc_dout = cell["nuc_dist_out"]
        has_nuc = cell["has_nucleus"]
        ncx, ncy = cell["nuc_cx"], cell["nuc_cy"]

        # Cytoplasmic coordinate pools strictly inside this cell
        if has_nuc:
            peri_ys, peri_xs = np.where((dist_in > 3.5) & (nuc_dout >= 1.8) & (nuc_dout <= 38.0))
            rad_ys, rad_xs = np.where((dist_in > 4.0) & (nuc_dout >= 2.5))
        else:
            peri_ys, peri_xs = np.where(dist_in > 4.0)
            rad_ys, rad_xs = peri_ys, peri_xs

        if len(rad_xs) == 0:
            return

        if len(peri_xs) > 0 and has_nuc:
            ang_p = np.arctan2(peri_ys - ncy, peri_xs - ncx)
            d_mtoc = np.cos(ang_p - cell["mtoc_angle"])
            peri_w = np.exp(-nuc_dout[peri_ys, peri_xs] / 18.0) * (1.0 + 0.55 * np.clip(d_mtoc, -0.3, 1.0))
            peri_cdf = np.cumsum(peri_w)
            peri_cdf /= peri_cdf[-1]
        else:
            peri_cdf = None

        if has_nuc:
            # Broad uniform+mild perinuclear weighting fills ALL spread cell lobes evenly (no empty wedges!)
            rad_w = np.exp(-nuc_dout[rad_ys, rad_xs] / 55.0) + 0.55
        else:
            rad_w = np.ones(len(rad_xs), dtype=np.float32)
        rad_cdf = np.cumsum(rad_w)
        rad_cdf /= rad_cdf[-1]

        cell_tubules: list[dict] = []

        # 1. Interlaced perinuclear weaving strands (~18% — crisp individual filaments, no solid ring!)
        n_peri = max(7, int(n_tubules * 0.18)) if has_nuc else 0
        for _ in range(n_peri):
            t = self._perinuclear_tubule(cell, fragmentation, peri_xs, peri_ys, peri_cdf)
            if t is not None:
                cell_tubules.append(t)

        # 2. Long sweeping cell-axis & curving reticular filaments (~26% — curved meanders, not straight spokes!)
        n_rad = max(10, int(n_tubules * 0.26))
        for k in range(n_rad):
            sector_ang = (2.0 * math.pi * k / max(1, n_rad)) + float(self.rng.uniform(-0.32, 0.32))
            t = self._radiating_tubule(cell, fragmentation, rad_xs, rad_ys, rad_cdf, sector_ang)
            if t is not None:
                cell_tubules.append(t)

        # 3. Tangential / oblique / circumferential cross-strands weaving across mid & outer cytoplasm (~20%)
        n_tang = max(8, int(n_tubules * 0.20))
        for _ in range(n_tang):
            t = self._tangential_mesh_tubule(cell, fragmentation, rad_xs, rad_ys, rad_cdf)
            if t is not None:
                cell_tubules.append(t)

        # 4. Scattered peripheral bright puncta / ovoids (~11%, golden/amber/emerald beads)
        n_puncta = max(4, int(n_tubules * 0.11))
        for _ in range(n_puncta):
            idx = min(int(np.searchsorted(rad_cdf, self.rng.random())), len(rad_xs) - 1)
            px = float(rad_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
            py = float(rad_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            plen = float(self.rng.uniform(1.4, 3.4))
            qx, qy, _ = self._deflect_to_cell(px + plen * math.cos(ang), py + plen * math.sin(ang), cell)
            cell_tubules.append(self._make_tubule_dict(
                [(px, py), (qx, qy)],
                float(self.rng.uniform(0.95, 1.55)),
                float(self.rng.uniform(115.0, 175.0)),
                cell_id=cid,
            ))

        # 5. Oblique anastomosing Y-branches & lateral cross-loops closing the reticular meshwork (~25%)
        n_branches = max(0, n_tubules - len(cell_tubules))
        for _ in range(n_branches):
            b = self._branch_from_cell(cell, cell_tubules, fragmentation)
            if b is not None:
                cell_tubules.append(b)

        self._tubules.extend(cell_tubules)

    def _tangential_mesh_tubule(self, cell: dict, fragmentation: float,
                                rad_xs, rad_ys, rad_cdf):
        """Generate a curving tangential/oblique reticular strand weaving sideways
        across cytoplasmic wedges to eliminate sunburst spokes and form a tangled web."""
        if len(rad_xs) == 0:
            return None
        idx = min(int(np.searchsorted(rad_cdf, self.rng.random())), len(rad_xs) - 1)
        x1 = float(rad_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
        y1 = float(rad_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))

        length = float(self.rng.uniform(5.0, 11.0)) if self.rng.random() < fragmentation else float(self.rng.uniform(32.0, 96.0))
        if cell["has_nucleus"]:
            rad_ang = math.atan2(y1 - cell["nuc_cy"], x1 - cell["nuc_cx"])
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            # Tangential to oblique flow (55°-115° off radial -> true interwoven mesh!)
            if self.rng.random() < 0.55:
                track_dir = rad_ang + sign * float(self.rng.uniform(0.95, 1.95))
            else:
                # Sweeping along elongated cell major axis
                track_dir = cell["axis"] + (0.0 if self.rng.random() < 0.5 else math.pi) + float(self.rng.normal(0.0, 0.42))
        else:
            track_dir = float(self.rng.uniform(0.0, 2.0 * math.pi))

        direction = track_dir + float(self.rng.normal(0.0, 0.20))
        step = 3.7
        n_points = max(3, int(round(length / step)))
        points = [(x1, y1)]
        x, y = x1, y1
        wiggle_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        wiggle_freq = float(self.rng.uniform(0.36, 0.66))
        wiggle_amp = float(self.rng.uniform(0.45, 0.82))
        curve_bias = float(self.rng.normal(0.0, 0.085))

        for k in range(1, n_points):
            track_dir += curve_bias + float(self.rng.normal(0.0, 0.09))
            desired = track_dir + wiggle_amp * math.sin(wiggle_phase + k * wiggle_freq)
            ang_diff = math.atan2(math.sin(desired - direction), math.cos(desired - direction))
            direction += 0.36 * ang_diff + float(self.rng.normal(0.0, 0.16))

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            if x <= 3.5 or x >= self.width - 4.5 or y <= 3.5 or y >= self.height - 4.5:
                break
            x, y, deflected = self._deflect_to_cell(x, y, cell, min_cell_margin=3.0, min_nuc_margin=1.8)
            if deflected and len(points) >= 4:
                if math.hypot(x - points[-1][0], y - points[-1][1]) < 1.2:
                    break
            points.append((x, y))

        width = float(np.clip(self.rng.lognormal(mean=0.05, sigma=0.20), 0.78, 1.52))
        brightness = float(self.rng.uniform(90.0, 165.0))
        return self._make_tubule_dict(points, width, brightness, cell_id=cell["id"])

    def _perinuclear_tubule(self, cell: dict, fragmentation: float,
                            peri_xs, peri_ys, peri_cdf):
        if peri_cdf is None or len(peri_xs) == 0:
            return None
        idx = min(int(np.searchsorted(peri_cdf, self.rng.random())), len(peri_xs) - 1)
        x1 = float(peri_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
        y1 = float(peri_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))

        length = float(self.rng.uniform(5.0, 12.0)) if self.rng.random() < fragmentation else float(self.rng.uniform(24.0, 56.0))
        ix, iy = int(round(x1)), int(round(y1))
        rad_ang = math.atan2(float(cell["nuc_gy"][iy, ix]), float(cell["nuc_gx"][iy, ix]))
        sign = 1.0 if self.rng.random() < 0.5 else -1.0
        direction = rad_ang + sign * (math.pi * 0.48 + float(self.rng.uniform(-0.34, 0.34)))

        step = 3.5
        n_points = max(3, int(round(length / step)))
        points = [(x1, y1)]
        x, y = x1, y1
        max_ring = float(self.rng.uniform(12.0, 28.0))

        for _ in range(1, n_points):
            ix = int(np.clip(round(x), 1, self.width - 2))
            iy = int(np.clip(round(y), 1, self.height - 2))
            dn = float(cell["nuc_dist_out"][iy, ix])
            local_rad = math.atan2(float(cell["nuc_gy"][iy, ix]), float(cell["nuc_gx"][iy, ix]))
            target_dir = local_rad + sign * (math.pi * 0.50 if dn <= max_ring else math.pi * 0.64)
            ang_diff = math.atan2(math.sin(target_dir - direction), math.cos(target_dir - direction))
            direction += 0.34 * ang_diff + float(self.rng.normal(0.0, 0.16))

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            if x <= 3.5 or x >= self.width - 4.5 or y <= 3.5 or y >= self.height - 4.5:
                break
            x, y, deflected = self._deflect_to_cell(x, y, cell, min_cell_margin=3.0, min_nuc_margin=1.4)
            if deflected and len(points) >= 3:
                if math.hypot(x - points[-1][0], y - points[-1][1]) < 1.2:
                    break
            points.append((x, y))

        width = float(np.clip(self.rng.lognormal(mean=0.04, sigma=0.19), 0.78, 1.48))
        brightness = float(self.rng.uniform(92.0, 155.0))
        # Perinuclear plexus interleaves warm burnt-orange, golden, and emerald strands
        u = float(self.rng.random())
        if u < 0.30:
            mt_w, tmrm_r = float(self.rng.uniform(1.05, 1.35)), float(self.rng.uniform(0.18, 0.50))
        elif u < 0.60:
            mt_w, tmrm_r = float(self.rng.uniform(0.82, 1.12)), float(self.rng.uniform(0.82, 1.30))
        else:
            mt_w, tmrm_r = float(self.rng.uniform(0.45, 0.72)), float(self.rng.uniform(1.55, 2.60))
        return self._make_tubule_dict(points, width, brightness, cell_id=cell["id"], tmrm_ratio=tmrm_r, mt_weight=mt_w)

    def _radiating_tubule(self, cell: dict, fragmentation: float,
                          rad_xs, rad_ys, rad_cdf, sector_ang: float):
        ncx, ncy = cell["nuc_cx"], cell["nuc_cy"]
        has_nuc = cell["has_nucleus"]
        x1 = y1 = None

        if has_nuc and self.rng.random() < 0.68:
            ca, sa = math.cos(sector_ang), math.sin(sector_ang)
            r_start = float(cell["nuc_radius"] * 0.72)
            for dr in range(0, 90, 3):
                tx = ncx + (r_start + dr) * ca
                ty = ncy + (r_start + dr) * sa
                ix, iy = int(round(tx)), int(round(ty))
                if 2 <= ix < self.width - 2 and 2 <= iy < self.height - 2:
                    if int(self._cell_id_map[iy, ix]) == cell["id"]:
                        if cell["nuc_dist_out"][iy, ix] >= 2.2 and cell["dist_in"][iy, ix] > 6.0:
                            off = float(self.rng.uniform(0.0, 18.0))
                            cx_c, cy_c = tx + off * ca, ty + off * sa
                            if self._in_cell_cytoplasm(cx_c, cy_c, cell["id"]):
                                x1, y1 = cx_c, cy_c
                            else:
                                x1, y1 = tx, ty
                            break
        if x1 is None:
            idx = min(int(np.searchsorted(rad_cdf, self.rng.random())), len(rad_xs) - 1)
            x1 = float(rad_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
            y1 = float(rad_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))

        is_frag = (self.rng.random() < fragmentation) or (self.rng.random() < 0.05)
        length = float(self.rng.uniform(4.5, 11.0)) if is_frag else float(self.rng.uniform(55.0, 155.0))

        if has_nuc:
            # Blend radial outward flow with elongated cell-axis sweep & oblique twist (NO sunburst spokes!)
            rad_ang = math.atan2(y1 - ncy, x1 - ncx)
            ax_dir = cell["axis"] if math.cos(rad_ang - cell["axis"]) >= 0 else cell["axis"] + math.pi
            d_ax = math.atan2(math.sin(ax_dir - rad_ang), math.cos(ax_dir - rad_ang))
            track_dir = rad_ang + 0.45 * d_ax + float(self.rng.normal(0.0, 0.52))
        else:
            track_dir = cell["axis"] + float(self.rng.normal(0.0, 0.65))
        direction = track_dir + float(self.rng.normal(0.0, 0.22))

        step = 3.8
        n_points = max(2, int(round(length / step)))
        points = [(x1, y1)]
        x, y = x1, y1
        wiggle_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        wiggle_freq = float(self.rng.uniform(0.36, 0.64))
        wiggle_amp = float(self.rng.uniform(0.50, 0.88))
        sweep_bias = float(self.rng.normal(0.0, 0.06))

        for k in range(1, n_points):
            track_dir += sweep_bias + float(self.rng.normal(0.0, 0.095))
            desired = track_dir + wiggle_amp * math.sin(wiggle_phase + k * wiggle_freq)
            ang_diff = math.atan2(math.sin(desired - direction), math.cos(desired - direction))
            direction += 0.36 * ang_diff + float(self.rng.normal(0.0, 0.16))

            ix = int(np.clip(round(x), 1, self.width - 2))
            iy = int(np.clip(round(y), 1, self.height - 2))
            dc = float(cell["dist_in"][iy, ix])
            if dc < 7.0:
                in_ang = math.atan2(float(cell["cell_gy"][iy, ix]), float(cell["cell_gx"][iy, ix]))
                t1 = in_ang + math.pi * 0.5
                t2 = in_ang - math.pi * 0.5
                d1 = abs(math.atan2(math.sin(t1 - direction), math.cos(t1 - direction)))
                d2 = abs(math.atan2(math.sin(t2 - direction), math.cos(t2 - direction)))
                tang = t1 if d1 < d2 else t2
                diff = math.atan2(math.sin(tang - direction), math.cos(tang - direction))
                direction += 0.38 * diff
                track_dir = direction

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            if x <= 3.5 or x >= self.width - 4.5 or y <= 3.5 or y >= self.height - 4.5:
                break
            x, y, deflected = self._deflect_to_cell(x, y, cell, min_cell_margin=3.0, min_nuc_margin=1.6)
            if deflected and len(points) >= 4:
                if dc < 4.5 or math.hypot(x - points[-1][0], y - points[-1][1]) < 1.3:
                    break
            points.append((x, y))

        width = float(np.clip(self.rng.lognormal(mean=0.04, sigma=0.22), 0.78, 1.55))
        brightness = float(self.rng.uniform(96.0, 168.0))
        return self._make_tubule_dict(points, width, brightness, cell_id=cell["id"])

    def _branch_from_cell(self, cell: dict, cell_tubules: list[dict], fragmentation: float):
        candidates = [t for t in cell_tubules if t["alive"] and len(t["points"]) >= 4]
        if not candidates:
            return None
        parent = candidates[int(self.rng.integers(0, len(candidates)))]
        pts = parent["points"]
        junc_idx = int(self.rng.integers(1, len(pts) - 1))
        jx, jy = pts[junc_idx]

        dx = pts[min(junc_idx + 1, len(pts) - 1)][0] - pts[max(0, junc_idx - 1)][0]
        dy = pts[min(junc_idx + 1, len(pts) - 1)][1] - pts[max(0, junc_idx - 1)][1]
        parent_angle = math.atan2(dy, dx)
        sign = 1.0 if self.rng.random() < 0.5 else -1.0
        # Wide oblique-to-lateral cross-branching closes anastomosing loops across cytoplasmic wedges
        if self.rng.random() < 0.45:
            branch_angle = parent_angle + sign * float(self.rng.uniform(1.05, 1.85))
        else:
            branch_angle = parent_angle + sign * float(self.rng.uniform(0.50, 1.15))

        length = float(self.rng.uniform(4.5, 11.0)) if self.rng.random() < fragmentation else float(self.rng.uniform(22.0, 74.0))
        step = 3.6
        n_points = max(2, int(round(length / step)))
        points = [(jx, jy)]
        x, y = jx, jy
        track_dir = branch_angle
        direction = branch_angle
        wiggle_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        wiggle_freq = float(self.rng.uniform(0.38, 0.66))
        wiggle_amp = float(self.rng.uniform(0.42, 0.76))

        for k in range(1, n_points):
            track_dir += float(self.rng.normal(0.0, 0.10))
            desired = track_dir + wiggle_amp * math.sin(wiggle_phase + k * wiggle_freq)
            ang_diff = math.atan2(math.sin(desired - direction), math.cos(desired - direction))
            direction += 0.36 * ang_diff + float(self.rng.normal(0.0, 0.16))

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            if x <= 3.5 or x >= self.width - 4.5 or y <= 3.5 or y >= self.height - 4.5:
                break
            x, y, deflected = self._deflect_to_cell(x, y, cell, min_cell_margin=3.0, min_nuc_margin=1.6)
            if deflected and len(points) >= 3:
                if math.hypot(x - points[-1][0], y - points[-1][1]) < 1.2:
                    break
            points.append((x, y))

        brightness = float(np.clip(parent["brightness"] * self.rng.uniform(0.84, 1.15), 78.0, 170.0))
        width = float(np.clip(parent["width"] * self.rng.uniform(0.84, 1.05), 0.76, 1.48))
        # Branches can adopt either parent potential or distinct local Δψm
        if self.rng.random() < 0.45:
            return self._make_tubule_dict(points, width, brightness, cell_id=cell["id"])
        tmrm_r = float(np.clip(parent["tmrm_ratio"] * self.rng.uniform(0.65, 1.45), 0.18, 2.60))
        mt_w = float(np.clip(parent.get("mt_weight", 1.0) * self.rng.uniform(0.75, 1.25), 0.42, 1.38))
        return self._make_tubule_dict(points, width, brightness, cell_id=cell["id"], tmrm_ratio=tmrm_r, mt_weight=mt_w)

    # ----------------------------------------------------------------
    # Membrane potential, Perfusion drug delivery, & reversible CCCP
    # ----------------------------------------------------------------

    def apply_drug(self, drug_name: str, onset_rate: float = None):
        """Apply a mitochondrial uncoupler/inhibitor (cccp, fccp, oligomycin, rotenone)."""
        name = drug_name.lower()
        if name not in self._drug_profiles:
            raise ValueError(
                f"Unknown drug: {drug_name}. Available: {list(self._drug_profiles.keys())}"
            )
        profile = self._drug_profiles[name]
        self._drug_active = True
        self._drug_name = name
        self._drug_target_psi = profile["target_psi"]
        self._drug_rate = onset_rate if onset_rate is not None else profile["onset_rate"]
        self._drug_washing_out = False

    def remove_drug(self, washout_rate: float = None):
        """Wash out drug — restores membrane potential Δψm and triggers tubular re-fusion."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        if washout_rate is not None:
            self._drug_rate = washout_rate
        else:
            profile = self._drug_profiles.get(self._drug_name, {})
            self._drug_rate = profile.get("washout_rate", 0.10)
        self._drug_target_psi = 1.0

    def _update_membrane_potential(self, dt: float = 1.0):
        """Update Δψm smoothly toward target and couple fission/fusion kinetics."""
        if not self._drug_active:
            self.fission_rate = self._base_fission_rate
            self.fusion_rate = self._base_fusion_rate
            return

        # Scale rate gently with dt (calibrated so fixed_dt=5 or dt=1 both feel responsive)
        step_frac = 1.0 - math.exp(-self._drug_rate * max(0.25, min(dt, 3.0)))
        diff = self._drug_target_psi - self._membrane_potential
        self._membrane_potential += diff * step_frac

        if self._drug_washing_out and abs(self._membrane_potential - 1.0) < 0.015:
            self._membrane_potential = 1.0
            self._drug_active = False
            self._drug_name = None
            self._drug_washing_out = False
            self.fission_rate = self._base_fission_rate
            self.fusion_rate = self._base_fusion_rate
            return

        psi = self._membrane_potential
        self.fission_rate = self._base_fission_rate * (1.0 + 4.8 * (1.0 - psi))
        self.fusion_rate = self._base_fusion_rate * (0.08 + 0.92 * (psi ** 1.6))

    def _temp_rate_factor(self) -> float:
        return self._temp_q10_factor()

    def _check_perfusion_drug(self):
        """Sync Perfusion pump state with CCCP / Oligomycin / Wash / Off / Fix."""
        if "Perfusion" not in self.state_devices:
            return
        perf = self.state_devices.get("Perfusion", {})
        label = perf.get("label", "Off") if isinstance(perf, dict) else "Off"
        self._fixed_sample = (label == "Fix")
        if label == "Drug":
            if (not self._drug_active) or self._drug_washing_out or self._drug_name != "cccp":
                self.apply_drug("cccp")
        elif label == "Drug_B":
            if (not self._drug_active) or self._drug_washing_out or self._drug_name != "oligomycin":
                self.apply_drug("oligomycin")
        elif label == "Wash":
            if self._drug_active and not self._drug_washing_out:
                self.remove_drug(washout_rate=0.14)
        elif label != "Fix":
            # Off / Slow / Medium / Fast wash out drug back to healthy steady state
            if self._drug_active and not self._drug_washing_out:
                self.remove_drug(washout_rate=0.09)

    def get_network_state(self) -> dict:
        """Return current multi-cell mitochondrial network morphometric state."""
        alive = [t for t in self._tubules if t["alive"]]
        n_frags = len(alive)
        lengths = [len(t["points"]) for t in alive] if alive else [0]
        total_nodes = sum(lengths)
        mean_len = float(np.mean(lengths)) if alive else 0.0
        frag_idx = n_frags / max(1.0, total_nodes / 5.0)
        return {
            "n_cells": len([c for c in self._cells if not c["is_partial"]]),
            "n_fragments": n_frags,
            "mean_length": round(mean_len, 2),
            "total_nodes": total_nodes,
            "fragmentation_index": round(frag_idx, 3),
            "membrane_potential": round(self._membrane_potential, 3),
            "drug_active": self._drug_active,
            "drug_name": self._drug_name,
            "washing_out": self._drug_washing_out,
        }

    # ----------------------------------------------------------------
    # Continuous Steady-State Dynamics & Reversible CCCP Washout
    # ----------------------------------------------------------------

    def step(self, dt: float = 1.0):
        """Advance multi-cell motility, homeostatic fission/fusion, CCCP/washout, and bleach."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        dt = float(dt)
        self._step_count += 1
        self._time += dt

        self._accumulate_z_drift(dt)
        temp_factor = self._temp_rate_factor()
        self._check_perfusion_drug()
        if self._fixed_sample:
            return
        self._update_membrane_potential(dt)

        alive = [t for t in self._tubules if t["alive"]]
        if not alive:
            return

        psi = float(self._membrane_potential)
        sim_t = float(self._time)

        # 1. Spatially coherent sinuous cytoskeletal undulation + elastic smoothing
        # Fully batched across all alive tubules in ONE vectorized NumPy pass (~2 ms!)
        dt_mot = min(dt, 2.5)
        jitter_scale = float(0.14 * temp_factor * dt_mot)
        wave_amp = float(0.24 * temp_factor * dt_mot)
        retract_gain = float(0.10 * max(0.0, 0.70 - psi) * dt_mot)
        ws_lim = self.width - 2
        hs_lim = self.height - 2
        cid_map = self._cell_id_map
        rng = self.rng

        valid_tubs = [t for t in alive if len(t["points"]) > 0]
        if valid_tubs:
            lens = np.fromiter((len(t["points"]) for t in valid_tubs), dtype=np.int32, count=len(valid_tubs))
            total_n = int(lens.sum())
            starts = np.empty(len(valid_tubs), dtype=np.int32)
            starts[0] = 0
            if len(valid_tubs) > 1:
                np.cumsum(lens[:-1], out=starts[1:])
            ends = starts + lens

            all_pts = np.empty((total_n, 2), dtype=np.float32)
            all_cid = np.empty(total_n, dtype=np.int16)
            all_jit = np.empty(total_n, dtype=np.float32)
            all_phase = np.zeros(total_n, dtype=np.float32)
            all_freq = np.zeros(total_n, dtype=np.float32)
            all_idx = np.zeros(total_n, dtype=np.float32)
            is_mid = np.zeros(total_n, dtype=bool)
            has_wave = np.zeros(total_n, dtype=bool)

            for ti, t in enumerate(valid_tubs):
                s0, s1 = int(starts[ti]), int(ends[ti])
                n_p = s1 - s0
                all_pts[s0:s1] = t["points"]
                all_cid[s0:s1] = t["cell_id"]
                all_jit[s0:s1] = jitter_scale * (2.6 if (psi < 0.55 and n_p <= 4) else 1.0)
                if n_p >= 3:
                    has_wave[s0:s1] = True
                    is_mid[s0 + 1:s1 - 1] = True
                    all_phase[s0:s1] = float(t.get("mod_phase", 0.0))
                    all_freq[s0:s1] = float(t.get("mod_freq", 0.75)) * 0.65
                    all_idx[s0:s1] = np.arange(n_p, dtype=np.float32)

            disp = rng.standard_normal((total_n, 2), dtype=np.float32) * all_jit[:, None]
            # 1-2-1 smoothing along interior nodes
            if np.any(is_mid):
                mid_i = np.flatnonzero(is_mid)
                disp[mid_i] = 0.25 * disp[mid_i - 1] + 0.50 * disp[mid_i] + 0.25 * disp[mid_i + 1]
                # Elastic curvature smoothing on interior nodes
                disp[mid_i] += np.float32(0.14) * (
                    np.float32(0.5) * (all_pts[mid_i - 1] + all_pts[mid_i + 1]) - all_pts[mid_i]
                )

            # Sinuous normal undulation on tubules with >= 3 nodes
            if np.any(has_wave):
                p_prev = np.empty_like(all_pts)
                p_next = np.empty_like(all_pts)
                p_prev[1:] = all_pts[:-1]
                p_prev[starts] = all_pts[starts]
                p_next[:-1] = all_pts[1:]
                p_next[ends - 1] = all_pts[ends - 1]
                tang = p_next - p_prev
                tn = np.hypot(tang[:, 0], tang[:, 1]) + np.float32(1e-6)
                w_val = np.float32(wave_amp) * np.sin(
                    np.float32(0.42 * sim_t) + all_phase + all_idx * all_freq
                )
                w_mask = has_wave
                disp[w_mask, 0] += (-tang[w_mask, 1] / tn[w_mask]) * w_val[w_mask]
                disp[w_mask, 1] += (tang[w_mask, 0] / tn[w_mask]) * w_val[w_mask]

            # Short CCCP fragments: isotropic centroid scatter + globular retraction
            if psi < 0.55 or retract_gain > 1e-4:
                short_ti = np.flatnonzero(lens <= 5)
                if len(short_ti) > 0:
                    c_noise = rng.standard_normal((len(short_ti), 2), dtype=np.float32) * np.float32(
                        0.95 * temp_factor * dt_mot
                    )
                    for k_i, ti in enumerate(short_ti):
                        s0, s1 = int(starts[ti]), int(ends[ti])
                        if psi < 0.55 and (s1 - s0) <= 2:
                            disp[s0:s1] += c_noise[k_i]
                        if retract_gain > 1e-4:
                            cen = all_pts[s0:s1].mean(axis=0, keepdims=True)
                            disp[s0:s1] += (cen - all_pts[s0:s1]) * np.float32(retract_gain)

            cand = all_pts + disp
            ix = np.rint(cand[:, 0]).astype(np.int32)
            iy = np.rint(cand[:, 1]).astype(np.int32)
            in_b = (ix >= 1) & (ix <= ws_lim) & (iy >= 1) & (iy <= hs_lim)
            ix_c = np.clip(ix, 1, ws_lim)
            iy_c = np.clip(iy, 1, hs_lim)
            ok = (
                in_b
                & (cid_map[iy_c, ix_c] == all_cid)
                & (self._cell_dist_in[iy_c, ix_c] > 2.0)
                & (self._nuc_dist_out[iy_c, ix_c] > 1.2)
            )
            all_pts[ok] = cand[ok]

            pts_list = all_pts.tolist()
            for ti, t in enumerate(valid_tubs):
                s0, s1 = int(starts[ti]), int(ends[ti])
                t["points"] = [tuple(p) for p in pts_list[s0:s1]]

        # 2. Homeostatic fission & CCCP-driven progressive fragmentation
        mean_len = float(np.mean([len(t["points"]) for t in alive]))
        target_len = max(6.0, self._target_mean_pts)
        # During CCCP (psi < 0.65), strongly allow fragmentation down to 2-3 pt beads.
        # At baseline (psi >= 0.70), keep fission balanced so mean length stays steady forever!
        if psi < 0.65:
            min_split_pts = 3 if psi < 0.35 else 4
            homeo_fiss = 1.0
        else:
            min_split_pts = 6
            # Gently throttle fission if network is already shorter than baseline target
            homeo_fiss = float(np.clip((mean_len / target_len) ** 1.6, 0.25, 1.85))
            if len(alive) > self._target_n_tubules * 1.35:
                homeo_fiss *= 0.35

        fiss_base = self.fission_rate * temp_factor * min(dt, 3.0) * homeo_fiss
        for t in alive:
            n_p = len(t["points"])
            if n_p < min_split_pts:
                continue
            # Longer tubules split proportionally more often (natural steady-state length control)
            len_mult = float(np.clip(n_p / target_len, 0.5, 2.4))
            if self.rng.random() < min(0.75, fiss_base * len_mult):
                self._do_fission(t)

        # 3. Same-cell fusion + active washout re-fusion & tubular re-extension
        alive = [t for t in self._tubules if t["alive"]]
        mean_len_now = float(np.mean([len(t["points"]) for t in alive])) if alive else target_len
        recovering = (psi >= 0.55) and (mean_len_now < target_len * 0.90)
        fuse_boost = 2.6 if recovering else float(np.clip((target_len / max(mean_len_now, 2.0)) ** 1.3, 0.65, 2.0))
        fuse_radius = 18.0 if recovering else 13.0
        self._try_fusion(
            alive,
            rate_scale=temp_factor * min(dt, 3.0) * fuse_boost,
            radius=fuse_radius,
        )

        # When recovering from CCCP washout (or if baseline drifts short), gently
        # re-extend short tubules along local cell microtubule tracks & respace nodes
        if psi >= 0.58 and mean_len_now < target_len * 0.92:
            self._reextend_recovering_tubules(dt=min(dt, 3.0), temp_factor=temp_factor, target_len=target_len)

        # 4. Periodic dead-tubule cleanup
        self._cleanup_accum += dt
        if self._cleanup_accum >= 15.0:
            self._cleanup_accum = 0.0
            self._tubules = [t for t in self._tubules if t["alive"]]

        # 5. Photobleaching scaled by active modality profile (skipped in dark catch-up)
        if not getattr(self, "_in_catchup", False):
            profile = self._active_modality_profile()
            bleach_mult = float(profile.get("bleach_rate_mult", 1.0))
            if bleach_mult > 0:
                bleach_step = 0.005 * bleach_mult * dt
                survive = max(0.0, 1.0 - bleach_step)
                for t in self._tubules:
                    if not t["alive"]:
                        continue
                    base = t.get("_brightness_floor", max(18.0, t["brightness"] * 0.10))
                    t["_brightness_floor"] = base
                    t["brightness"] = base + (t["brightness"] - base) * survive

        self._dirty = True

    def _reextend_recovering_tubules(self, dt: float, temp_factor: float, target_len: float):
        """Elongate short fragmented tubules along local cytoskeletal tracks during
        CCCP washout recovery so the network restores its tubular architecture cleanly."""
        alive = [t for t in self._tubules if t["alive"]]
        if not alive:
            return
        grow_p = min(0.55, 0.14 * temp_factor * dt)
        step_len = 3.6
        for t in alive:
            pts = t["points"]
            n_p = len(pts)
            if n_p >= int(target_len * 1.05):
                continue
            if self.rng.random() > grow_p:
                continue
            cell = self._cells[t["cell_id"]]
            # Grow from either tip (head or tail)
            grow_tail = (self.rng.random() < 0.5)
            tip = pts[-1] if grow_tail else pts[0]
            if n_p >= 2:
                prev = pts[-2] if grow_tail else pts[1]
                dx, dy = tip[0] - prev[0], tip[1] - prev[1]
                if math.hypot(dx, dy) > 0.6:
                    ang = math.atan2(dy, dx) + float(self.rng.normal(0.0, 0.32))
                else:
                    ang = math.atan2(tip[1] - cell["nuc_cy"], tip[0] - cell["nuc_cx"]) + float(self.rng.normal(0.0, 0.7))
            else:
                ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            nx = tip[0] + step_len * math.cos(ang)
            ny = tip[1] + step_len * math.sin(ang)
            nx, ny, _ = self._deflect_to_cell(nx, ny, cell, min_cell_margin=3.0, min_nuc_margin=1.6)
            if math.hypot(nx - tip[0], ny - tip[1]) >= 1.5 and self._in_cell_cytoplasm(nx, ny, t["cell_id"]):
                if grow_tail:
                    pts.append((nx, ny))
                else:
                    pts.insert(0, (nx, ny))

    def fast_forward(self, lag: float) -> None:
        """Advance mitochondrial dynamics across ``lag`` in the dark without clock desync."""
        lag = float(lag)
        if lag <= 0.0:
            return
        prev_catchup = getattr(self, "_in_catchup", False)
        prev_fixed = self.fixed_dt
        self._in_catchup = True
        self.fixed_dt = 0.0
        try:
            n_steps = min(20, max(1, int(np.ceil(lag / 5.0))))
            phys_dt = min(lag / n_steps, 5.0)
            t_start = self._time
            for _ in range(n_steps):
                self.step(phys_dt)
            self._time = t_start + lag
        finally:
            self.fixed_dt = prev_fixed
            self._in_catchup = prev_catchup

    def _do_fission(self, tubule: dict):
        """Split a tubule at a random interior point into two same-cell daughters."""
        pts = tubule["points"]
        n_p = len(pts)
        if n_p < 3:
            return
        split_idx = 1 if n_p == 3 else int(self.rng.integers(2, n_p - 1))
        tubule["alive"] = False
        cid = tubule["cell_id"]
        tr = tubule.get("tmrm_ratio", 1.0)
        mw = tubule.get("mt_weight", 1.0)

        p1 = list(pts[:split_idx])
        p2 = list(pts[split_idx:])
        if len(p1) == 1:
            p1.append((p1[0][0] + float(self.rng.uniform(-1.0, 1.0)),
                       p1[0][1] + float(self.rng.uniform(-1.0, 1.0))))
        if len(p2) == 1:
            p2.append((p2[0][0] + float(self.rng.uniform(-1.0, 1.0)),
                       p2[0][1] + float(self.rng.uniform(-1.0, 1.0))))

        if len(p1) >= 2:
            f1 = self._make_tubule_dict(p1, tubule["width"], tubule["brightness"], cell_id=cid, tmrm_ratio=tr, mt_weight=mw)
            f1["mod_phase"] = tubule.get("mod_phase", f1["mod_phase"])
            f1["mod_freq"] = tubule.get("mod_freq", f1["mod_freq"])
            f1["tmrm_phase"] = tubule.get("tmrm_phase", f1["tmrm_phase"])
            if "_brightness_floor" in tubule:
                f1["_brightness_floor"] = tubule["_brightness_floor"]
            self._tubules.append(f1)
        if len(p2) >= 2:
            f2 = self._make_tubule_dict(p2, tubule["width"], tubule["brightness"], cell_id=cid, tmrm_ratio=tr, mt_weight=mw)
            f2["mod_phase"] = tubule.get("mod_phase", f2["mod_phase"]) + split_idx * f2["mod_freq"]
            f2["mod_freq"] = tubule.get("mod_freq", f2["mod_freq"])
            f2["tmrm_phase"] = tubule.get("tmrm_phase", f2["tmrm_phase"]) + split_idx * f2["mod_freq"]
            if "_brightness_floor" in tubule:
                f2["_brightness_floor"] = tubule["_brightness_floor"]
            self._tubules.append(f2)

        self._event_log.append((self._time, "fission", {
            "position": list(pts[min(split_idx, n_p - 1)]),
            "cell_id": cid,
        }))

    def _try_fusion(self, alive_tubules: list[dict], rate_scale: float = 1.0, radius: float = 13.0):
        """Fuse nearby same-cell tubule endpoints using a spatial KD-tree."""
        if len(alive_tubules) < 2:
            return

        endpoints = []
        coords = []
        for i, t in enumerate(alive_tubules):
            pts = t["points"]
            if len(pts) < 2 or len(pts) >= 24:
                continue
            endpoints.append((i, 0, t["cell_id"]))
            coords.append(pts[0])
            endpoints.append((i, -1, t["cell_id"]))
            coords.append(pts[-1])

        if len(coords) < 2:
            return

        ep_arr = np.asarray(coords, dtype=np.float32)
        tree = cKDTree(ep_arr)
        pairs = tree.query_pairs(radius, output_type="ndarray")
        if len(pairs) == 0:
            return

        fuse_p = min(0.85, self.fusion_rate * rate_scale)
        fused: set[int] = set()

        for a, b in pairs:
            i_a, end_a, cid_a = endpoints[int(a)]
            i_b, end_b, cid_b = endpoints[int(b)]
            if i_a == i_b or cid_a != cid_b or i_a in fused or i_b in fused:
                continue
            t_a = alive_tubules[i_a]
            t_b = alive_tubules[i_b]
            if len(t_a["points"]) + len(t_b["points"]) > 28:
                continue
            # Ensure midpoint of bridge stays inside cell cytoplasm (never jumps across nucleus!)
            x1, y1 = coords[int(a)]
            x2, y2 = coords[int(b)]
            if not self._in_cell_cytoplasm(0.5 * (x1 + x2), 0.5 * (y1 + y2), cid_a):
                continue

            if self.rng.random() < fuse_p:
                pts_a = list(t_a["points"])
                pts_b = list(t_b["points"])
                if end_a == 0:
                    pts_a = pts_a[::-1]
                if end_b == -1:
                    pts_b = pts_b[::-1]

                merged = self._make_tubule_dict(
                    pts_a + pts_b,
                    0.5 * (t_a["width"] + t_b["width"]),
                    0.5 * (t_a["brightness"] + t_b["brightness"]),
                    cell_id=cid_a,
                    tmrm_ratio=0.5 * (t_a.get("tmrm_ratio", 1.0) + t_b.get("tmrm_ratio", 1.0)),
                    mt_weight=0.5 * (t_a.get("mt_weight", 1.0) + t_b.get("mt_weight", 1.0)),
                )
                t_a["alive"] = False
                t_b["alive"] = False
                self._tubules.append(merged)
                fused.add(i_a)
                fused.add(i_b)

                self._event_log.append((self._time, "fusion", {
                    "position": [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
                    "cell_id": cid_a,
                }))

    # ----------------------------------------------------------------
    # Cached static textures & optical fields (multi-cell)
    # ----------------------------------------------------------------

    def _ensure_static_textures(self) -> dict:
        if self._static_tex_w is not None:
            return self._static_tex_w

        ws = self.width
        trng = np.random.default_rng(self._seed + 7777)

        tex_fine = _periodic_noise((ws, ws), sigma=1.0, rng=trng)
        tex_med = _periodic_noise((ws, ws), sigma=2.8, rng=trng)
        tex_coarse = _periodic_noise((ws, ws), sigma=11.0, rng=trng)

        # 3D Optical Thickness Dome across all spread cells
        edge_ramp = np.clip(self._cell_dist_in / 24.0, 0.0, 1.0) ** 0.62
        peri_dome = np.exp(-((self._nuc_dist_out / 42.0) ** 1.65)).astype(np.float32) * self._cell_mask_w
        T_raw = self._cell_mask_w * (0.16 + 0.34 * edge_ramp + 0.50 * peri_dome)
        T = fast_blur(T_raw, 2.8) * self._cell_mask_w

        # Multi-cell nuclear domes (each nucleus normalized by its own thickness)
        max_nd = max(float(self._nuc_dist_in.max()), 1.0)
        nuc_dome_raw = np.clip(self._nuc_dist_in / max_nd, 0.0, 1.0) ** 0.38
        nuc_dome = fast_blur(nuc_dome_raw.astype(np.float32), 1.2)
        nuc_soft = fast_blur(self._nuc_mask_w, 0.9)

        # Shared nucleoli & chromocenters across all nuclei
        nucleoli_hi = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        for entry in self._nucleoli:
            px, py, rx, ry, ang_deg, dens = entry
            cv2.ellipse(
                nucleoli_hi,
                (int(round(px * 2)), int(round(py * 2))),
                (max(2, int(round(rx * 2))), max(2, int(round(ry * 2)))),
                ang_deg, 0, 360, float(dens), -1, cv2.LINE_AA,
            )
        nucleoli_w = cv2.resize(nucleoli_hi, (ws, ws), interpolation=cv2.INTER_AREA)

        chromo_w = np.zeros((ws, ws), dtype=np.float32)
        for px, py, cr, camp in self._chromocenters:
            cv2.circle(
                chromo_w,
                (int(round(px)), int(round(py))),
                max(1, int(round(cr))),
                float(camp), -1, cv2.LINE_AA,
            )
        chromo_w = fast_blur(chromo_w, 2.0)

        self._static_tex_w = {
            "fine": tex_fine,
            "med": tex_med,
            "coarse": tex_coarse,
            "T": T,
            "peri_dome": peri_dome,
            "nuc_dome": nuc_dome,
            "nuc_soft": nuc_soft,
            "nucleoli_w": nucleoli_w,
            "chromo_w": chromo_w,
        }
        return self._static_tex_w

    def _ensure_static_bf_base(self) -> np.ndarray:
        """Lazily build static multi-cell phase-contrast base at 2x world resolution."""
        if self._static_bf_base is not None:
            return self._static_bf_base

        ws = self.width
        st = self._ensure_static_textures()
        T = st["T"]
        peri_dome = st["peri_dome"]
        nuc_soft = st["nuc_soft"]
        nucleoli_w = st["nucleoli_w"]
        tex_fine = st["fine"]
        tex_med = st["med"]
        tex_coarse = st["coarse"]
        cell_mask = self._cell_mask_w

        bg_val = 148.0
        bf_w = np.full((ws, ws), bg_val, dtype=np.float32)
        bf_w += (1.0 - cell_mask) * (0.42 * tex_coarse + 0.50 * tex_med + 0.72 * tex_fine)

        if self._debris:
            debris_w = np.zeros((ws, ws), dtype=np.float32)
            for dx, dy, dr in self._debris:
                cv2.circle(debris_w, (int(round(dx)), int(round(dy))),
                           max(1, int(round(dr))), 1.0, -1, cv2.LINE_AA)
            debris_soft = fast_blur(debris_w, 1.0)
            bf_w -= 15.0 * debris_soft
            debris_halo = np.clip(fast_blur(debris_soft, 3.2) - debris_soft, 0.0, None)
            bf_w += 28.0 * debris_halo

        cyto_mask = cell_mask * (1.0 - nuc_soft)
        bf_w -= 30.0 * T

        # Positive Zernike phase-contrast bright halo around every spread cell contour
        mask_soft = fast_blur(cell_mask, 1.6)
        extra = 0.30 * mask_soft + 0.70 * T
        halo = fast_blur(extra, 6.2) - extra
        bf_w += 58.0 * np.clip(halo, 0.0, None)
        bf_w -= 13.0 * np.clip(-halo, 0.0, None) * cell_mask

        # Delicate cortical ruffle along cell edges
        rim_band = np.exp(-((self._cell_dist_in - 1.8) / 2.2) ** 2).astype(np.float32) * mask_soft
        bf_w -= (4.5 + 2.8 * np.clip(tex_med, 0.0, 2.0)) * rim_band

        # Granular perinuclear cytoplasm
        gran_weight = cyto_mask * (0.14 + 0.86 * (peri_dome ** 1.25))
        bf_w -= 16.0 * np.clip(tex_fine - 0.22, 0.0, None) * gran_weight
        bf_w += 3.2 * tex_med * cyto_mask * (0.25 + 0.75 * T)

        # Translucent oval nuclei + crisp nuclear envelopes + dark irregular nucleoli
        bf_w += 22.0 * nuc_soft
        bf_w += (4.4 * tex_fine + 2.8 * tex_med) * nuc_soft
        nuc_rim_out = np.clip(fast_blur(nuc_soft, 1.9) - nuc_soft, 0.0, None)
        nuc_rim_in = np.clip(nuc_soft - fast_blur(nuc_soft, 1.5), 0.0, None)
        bf_w -= 44.0 * nuc_rim_in
        bf_w += 22.0 * nuc_rim_out * (1.0 - nuc_soft)

        nuc_dark = fast_blur(nucleoli_w, 1.6)
        bf_w -= (32.0 + 4.5 * tex_fine) * nuc_dark
        nuc_halo = np.clip(fast_blur(nuc_dark, 2.8) - nuc_dark, 0.0, None)
        bf_w += 16.0 * nuc_halo * nuc_soft

        # Vesicles & nuclear envelopes at 2x world resolution
        sz2 = (ws * 2, ws * 2)
        ves_dark = np.zeros(sz2, dtype=np.float32)
        ves_bright = np.zeros(sz2, dtype=np.float32)
        ves_ring = np.zeros(sz2, dtype=np.float32)
        for vx, vy, vr, is_bright, strength in self._phase_vesicles:
            cx_2 = int(round(vx * 2.0))
            cy_2 = int(round(vy * 2.0))
            r_2 = max(1, int(round(vr * 2.0)))
            if is_bright:
                cv2.circle(ves_ring, (cx_2, cy_2), r_2 + 2, strength, -1, cv2.LINE_AA)
                cv2.circle(ves_bright, (cx_2, cy_2), max(1, int(round(r_2 * 0.72))),
                           strength, -1, cv2.LINE_AA)
            else:
                cv2.circle(ves_dark, (cx_2, cy_2), r_2, strength, -1, cv2.LINE_AA)
        ves_dark = fast_blur(ves_dark, 1.0)
        ves_bright = fast_blur(ves_bright, 0.9)
        ves_ring = np.clip(fast_blur(ves_ring, 1.1) - ves_bright, 0.0, None)

        base_2 = cv2.resize(bf_w, sz2, interpolation=cv2.INTER_LINEAR)
        base_2 += -24.0 * ves_dark - 20.0 * ves_ring + 48.0 * ves_bright

        env_2 = np.zeros(sz2, dtype=np.float32)
        for poly in self._nuc_polys_w:
            cv2.polylines(env_2, [np.rint(poly * 2.0).astype(np.int32)], True, 1.0, 2, lineType=cv2.LINE_AA)
        env_2 = fast_blur(env_2, 1.1)
        base_2 -= 18.0 * env_2

        self._bf_mito_weight_2 = cv2.resize(
            (0.38 + 0.62 * (peri_dome ** 0.85)) * cyto_mask,
            sz2, interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

        self._static_bf_base = base_2
        return base_2

    def _ensure_static_mito_fields(self) -> dict:
        """Build multi-cell confocal background footprints, dark textured nuclear
        voids, and out-of-focus depth haze maps."""
        if self._static_mito_fields is not None:
            return self._static_mito_fields

        st = self._ensure_static_textures()
        cell_soft = fast_blur(self._cell_mask_w, 1.8)
        nuc_soft = st["nuc_soft"]
        T = st["T"]
        peri_dome = st["peri_dome"]
        tex_fine = st["fine"]
        tex_med = st["med"]

        # Soft organic confocal cytoplasmic haze + subtle textured dark oval nuclear voids
        # (soft edge blur avoids artificial hard cell-mask cutout while framing each cell!)
        cell_haze = fast_blur(self._cell_mask_w, 4.8)
        cyto_excl = cell_haze * (1.0 - 0.78 * nuc_soft)
        bg_mt_w = (
            cyto_excl * (2.0 + 3.8 * T + 2.2 * (peri_dome ** 1.4) + 0.9 * np.clip(tex_fine, -0.5, 2.0))
            + nuc_soft * (4.8 + 1.3 * tex_med + 1.0 * tex_fine)
        )
        bg_tmrm_w = (
            cyto_excl * (3.2 + 5.6 * T + 3.8 * (peri_dome ** 1.35) + 1.1 * np.clip(tex_med, -0.5, 2.0))
            + nuc_soft * (7.2 + 1.6 * tex_med + 1.1 * tex_fine)
        )

        # Out-of-focus confocal depth haze weight (thick perinuclear dome glows softly;
        # peripheral thin lamellipodia stay razor-crisp!)
        oof_w = np.clip(0.18 + 0.82 * (peri_dome ** 1.10) * cell_soft, 0.14, 1.0).astype(np.float32)

        self._static_mito_fields = {
            "bg_mt_w": np.clip(bg_mt_w, 0.0, 28.0).astype(np.float32),
            "bg_tmrm_w": np.clip(bg_tmrm_w, 0.0, 34.0).astype(np.float32),
            "oof_w": oof_w,
        }
        return self._static_mito_fields

    # ----------------------------------------------------------------
    # Fast Shared Viewport-Native Renderers (~10-20 ms/frame)
    # ----------------------------------------------------------------

    def _render_bf_viewport(self) -> np.ndarray:
        vb = self._viewport_bounds(snap_int=True)
        out_h, out_w = vb.out_h, vb.out_w
        vp_scale = vb.scale
        x0_w, y0_w = vb.x0, vb.y0

        base_2 = self._ensure_static_bf_base()
        img = self._crop_float_field(base_2, scale=2).copy()
        mito_w = self._crop_float_field(self._bf_mito_weight_2, scale=2)

        mito_vp = np.zeros((out_h, out_w), dtype=np.float32)
        swell = 1.0 + 0.35 * (1.0 - float(self._membrane_potential))
        for t in self._tubules:
            if not t["alive"] or len(t["points"]) < 2:
                continue
            spts = _chaikin_smooth(t["points"], passes=1)
            spts[:, 0] = (spts[:, 0] - x0_w) * vp_scale
            spts[:, 1] = (spts[:, 1] - y0_w) * vp_scale
            if (spts[:, 0].max() < -6 or spts[:, 0].min() > out_w + 6
                    or spts[:, 1].max() < -6 or spts[:, 1].min() > out_h + 6):
                continue
            pts_i = np.rint(spts * 4.0).astype(np.int32)
            thick = max(1, int(round(t["width"] * 0.62 * swell * vp_scale)))
            cv2.polylines(mito_vp, [pts_i], False, 1.0, thick, lineType=cv2.LINE_AA, shift=2)

        mito_vp = fast_blur(mito_vp, max(0.55, 0.70 * vp_scale)) * mito_w
        img -= 22.0 * mito_vp
        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_nuc_viewport(self) -> np.ndarray:
        """Render clean multi-cell DAPI nuclear channel (3-5 oval nuclei + edge nuclei)."""
        if self._nuc_world_cache is None:
            st = self._ensure_static_textures()
            nuc_dome = st["nuc_dome"]
            nuc_soft = st["nuc_soft"]
            nucleoli_w = st["nucleoli_w"]
            tex_fine = st["fine"]
            tex_med = st["med"]
            tex_coarse = st["coarse"]

            chromo = np.clip(tex_med - 0.50, 0.0, 2.2)
            chromo_foci = st["chromo_w"]
            lamina = np.exp(-((self._nuc_dist_in - 2.6) / 2.6) ** 2).astype(np.float32) * nuc_soft
            nuc_void = fast_blur(nucleoli_w, 2.2)
            perinuc_ring = np.clip(fast_blur(nuc_void, 4.0) - nuc_void, 0.0, None)

            chromatin = (
                0.84
                + 0.18 * tex_med
                + 0.12 * tex_fine
                + 0.07 * tex_coarse
                + 0.16 * chromo
                + 0.34 * chromo_foci
                + 0.12 * lamina
                + 0.26 * perinuc_ring
            )
            chromatin = np.clip(chromatin, 0.44, 1.44)
            sig_w = 162.0 * nuc_dome * chromatin * (1.0 - 0.54 * nuc_void)
            sig_w = sig_w + 0.08 * fast_blur(sig_w, 8.5) + 3.0
            self._nuc_world_cache = sig_w.astype(np.float32)

        vp = self._crop_float_field(self._nuc_world_cache, scale=1)
        return np.clip(vp, 0, 255).astype(np.uint8)

    def _render_mito_pair_viewport(self) -> tuple[np.ndarray, np.ndarray]:
        """Render MitoTracker Green (mode 2) and TMRM (mode 3) together in ONE
        fast viewport-native pass (~10-16 ms total for BOTH channels!)."""
        vb = self._viewport_bounds(snap_int=True)
        out_h, out_w = vb.out_h, vb.out_w
        vp_scale = vb.scale
        x0_w, y0_w = vb.x0, vb.y0

        psi = float(self._membrane_potential)
        # MitoTracker Green FM: covalently retained in matrix (dims moderately under CCCP
        # while clearly revealing beaded/globular fragmentation!)
        psi_mt = 0.44 + 0.56 * (psi ** 1.15)
        # TMRM: Nernstian Δψm indicator (collapses ~95% under CCCP, recovers cleanly on washout!)
        psi_tmrm = 0.04 + 0.96 * (psi ** 1.75)
        swell = 1.0 + 0.55 * (1.0 - psi)

        fields = self._ensure_static_mito_fields()
        # 3-layer soft optical sectioning buffers: eliminates ~750 per-tubule ROI
        # allocations while keeping overlapping perinuclear filaments crisp & unclipped!
        n_layers = 3
        layers_mt = [np.zeros((out_h, out_w), dtype=np.float32) for _ in range(n_layers)]
        layers_tm = [np.zeros((out_h, out_w), dtype=np.float32) for _ in range(n_layers)]
        shift_mult = 4.0
        scale_shift = vp_scale * shift_mult

        for t_idx, t in enumerate(self._tubules):
            if not t["alive"]:
                continue
            pts_w = t["points"]
            n_w = len(pts_w)
            if n_w == 0:
                continue

            b_base = t["brightness"]
            b_mt = b_base * t.get("mt_weight", 1.0) * psi_mt
            b_tm = b_base * t.get("tmrm_ratio", 1.0) * psi_tmrm
            if b_mt < 0.5 and b_tm < 0.5:
                continue

            cell = self._cells[t["cell_id"]]
            mx_w, my_w = pts_w[n_w // 2]
            if cell["has_nucleus"]:
                d_nuc_w = math.hypot(mx_w - cell["nuc_cx"], my_w - cell["nuc_cy"])
                peri_frac = max(0.0, 1.0 - max(0.0, d_nuc_w - cell["nuc_radius"]) / max(cell["radius"], 1.0))
            else:
                peri_frac = 0.45

            peri_boost = 0.94 + 0.08 * peri_frac
            periph_thin = 0.85 + 0.18 * peri_frac
            raw_w = t["width"] * periph_thin * swell
            thick = max(1, int(round(raw_w * 0.62 * vp_scale)))

            lay = t_idx % n_layers
            dst_mt = layers_mt[lay]
            dst_tm = layers_tm[lay]

            # Quick length estimate for puncta / swollen beads
            if n_w <= 4:
                total_len_w = 0.0
                for k in range(n_w - 1):
                    total_len_w += math.hypot(pts_w[k + 1][0] - pts_w[k][0],
                                              pts_w[k + 1][1] - pts_w[k][1])
            else:
                total_len_w = 999.0

            if (n_w <= 2 and total_len_w < 10.0) or (psi < 0.48 and n_w <= 4 and total_len_w < 16.0):
                px_vp = (sum(p[0] for p in pts_w) / n_w - x0_w) * vp_scale
                py_vp = (sum(p[1] for p in pts_w) / n_w - y0_w) * vp_scale
                if px_vp < -14 or px_vp > out_w + 14 or py_vp < -14 or py_vp > out_h + 14:
                    continue
                sid = t.get("seed_id", 1)
                # Fast deterministic jitter from seed_id (avoids spawning RNG per punctum!)
                u1 = ((sid * 1664525 + 1013904223) & 0xFFFF) / 65535.0
                u2 = (((sid >> 8) * 22695477 + 1) & 0xFFFF) / 65535.0
                size_j = 0.78 + 0.54 * u1
                axis_a = max(2, int(round(raw_w * 1.12 * size_j * scale_shift)))
                axis_b = max(2, int(round(axis_a * (0.68 + 0.28 * u2))))
                ang_deg = (
                    math.degrees(math.atan2(pts_w[-1][1] - pts_w[0][1], pts_w[-1][0] - pts_w[0][0]))
                    if n_w >= 2 else (180.0 * u1)
                )
                center_i = (int(round(px_vp * shift_mult)), int(round(py_vp * shift_mult)))
                mult_j = (1.02 + 0.30 * u2) * peri_boost
                cv2.ellipse(dst_mt, center_i, (axis_a, axis_b), ang_deg, 0, 360,
                            float(min(215.0, b_mt * mult_j)), -1, cv2.LINE_AA, shift=2)
                if b_tm >= 0.5:
                    cv2.ellipse(dst_tm, center_i, (axis_a, axis_b), ang_deg, 0, 360,
                                float(min(225.0, b_tm * mult_j)), -1, cv2.LINE_AA, shift=2)
                continue

            # Sinuous curving tubule (1-pass Chaikin directly into viewport layer!)
            spts = _chaikin_smooth(pts_w, passes=1)
            spts[:, 0] = (spts[:, 0] - x0_w) * vp_scale
            spts[:, 1] = (spts[:, 1] - y0_w) * vp_scale
            if (spts[:, 0].max() < -8 or spts[:, 0].min() > out_w + 8
                    or spts[:, 1].max() < -8 or spts[:, 1].min() > out_h + 8):
                continue

            n_seg = len(spts) - 1
            if n_seg <= 0:
                continue

            phase = float(t.get("mod_phase", 0.0))
            tm_phase = float(t.get("tmrm_phase", phase + 2.4))
            freq = float(t.get("mod_freq", 0.72)) * 0.85
            bead_amp = 0.30 + 0.34 * max(0.0, 0.85 - psi)
            base_mt = b_mt * peri_boost * 0.94
            base_tm = b_tm * (0.90 + 0.20 * peri_frac) * 0.94

            pts_i = np.rint(spts * shift_mult).astype(np.int32)
            chunk = max(2, (n_seg + 3) // 4)
            for seg_i in range(0, n_seg, chunk):
                seg_end = min(n_seg, seg_i + chunk)
                sub = pts_i[seg_i:seg_end + 1]
                w_mt = math.sin(phase + seg_i * freq)
                m_mt = 0.88 + bead_amp * w_mt + 0.14 * math.cos(phase * 1.5 + seg_i * freq * 0.48)
                if seg_i == 0 or seg_end == n_seg:
                    m_mt *= 0.84
                val_mt = float(min(210.0, max(10.0, base_mt * m_mt)))
                cv2.polylines(dst_mt, [sub], False, val_mt, thick, lineType=cv2.LINE_AA, shift=2)

                if b_tm >= 0.5:
                    m_tm = 0.86 + 0.48 * math.sin(tm_phase + seg_i * freq * 0.86) - 0.28 * w_mt
                    if seg_i == 0 or seg_end == n_seg:
                        m_tm *= 0.84
                    val_tm = float(min(220.0, max(4.0, base_tm * m_tm)))
                    cv2.polylines(dst_tm, [sub], False, val_tm, thick, lineType=cv2.LINE_AA, shift=2)

        # Soft confocal layer compositing in just 2 vectorized ops (<0.5 ms total!)
        canvas_mt = layers_mt[0]
        canvas_tm = layers_tm[0]
        for li in range(1, n_layers):
            canvas_mt = np.maximum(canvas_mt, layers_mt[li]) + np.float32(0.26) * np.minimum(canvas_mt, layers_mt[li])
            canvas_tm = np.maximum(canvas_tm, layers_tm[li]) + np.float32(0.26) * np.minimum(canvas_tm, layers_tm[li])

        # Same-cell anastomosing reticular bridges (fade cleanly under CCCP fragmentation!)
        junc_fac = float(np.clip((psi - 0.35) / 0.45, 0.0, 1.0))
        if junc_fac > 0.04:
            self._render_network_junctions_vp(
                canvas_mt, canvas_tm, psi_mt * junc_fac, psi_tmrm * junc_fac,
                x0_w, y0_w, vp_scale,
            )

        bg_mt = self._crop_float_field(fields["bg_mt_w"], scale=1)
        bg_tm = self._crop_float_field(fields["bg_tmrm_w"], scale=1)
        oof_w = self._crop_float_field(fields["oof_w"], scale=1)

        def _finish_confocal(raw_buf: np.ndarray, bg_field: np.ndarray, bg_scale: float) -> np.ndarray:
            sharp = fast_blur(raw_buf, max(0.32, 0.40 * vp_scale))
            mid = fast_blur(raw_buf, max(2.2, 2.8 * vp_scale))
            # Fast exact-equivalent broad OOF blur via 4x downsample (10x faster than full-res sigma=12!)
            ds_w, ds_h = max(16, out_w // 4), max(16, out_h // 4)
            small = cv2.resize(raw_buf, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), max(2.2, 3.0 * vp_scale))
            broad = cv2.resize(small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            out = sharp + 1.5 + bg_field * bg_scale + (0.18 * mid + 0.28 * broad) * oof_w
            over = np.maximum(out - 135.0, 0.0)
            np.minimum(out, 135.0, out=out)
            out += (115.0 * over) / (125.0 + over)
            np.clip(out, 0, 255, out=out)
            return out.astype(np.uint8)

        mt_u8 = _finish_confocal(canvas_mt, bg_mt, 0.65 + 0.35 * psi)
        tm_u8 = _finish_confocal(canvas_tm, bg_tm, 0.15 + 0.85 * (psi ** 1.4))
        return mt_u8, tm_u8

    def _render_network_junctions_vp(
        self,
        canvas_mt: np.ndarray,
        canvas_tm: np.ndarray,
        mt_scale: float,
        tm_scale: float,
        x0_w: float,
        y0_w: float,
        vp_scale: float,
    ):
        """Draw thin same-cell anastomosing bridges in viewport space in ONE fast buffer pass."""
        out_h, out_w = canvas_mt.shape[:2]
        junction_radius = 9.0
        conn_thick = max(1, int(round(0.85 * vp_scale)))
        shift_mult = 4.0

        endpoints = []
        ep_coords = []
        for ti, t in enumerate(self._tubules):
            if not t["alive"] or len(t["points"]) < 2:
                continue
            pts = t["points"]
            info = (ti, t["cell_id"], t["brightness"] * t.get("mt_weight", 1.0),
                    t["brightness"] * t.get("tmrm_ratio", 1.0))
            endpoints.append(info)
            ep_coords.append(pts[0])
            endpoints.append(info)
            ep_coords.append(pts[-1])
        if len(endpoints) < 2:
            return

        ep_arr = np.asarray(ep_coords, dtype=np.float32)
        tree = cKDTree(ep_arr)
        pairs = tree.query_pairs(junction_radius, output_type="ndarray")
        if len(pairs) == 0:
            return

        j_mt = np.zeros((out_h, out_w), dtype=np.float32)
        j_tm = np.zeros((out_h, out_w), dtype=np.float32) if tm_scale > 0.02 else None

        for a, b in pairs:
            tia, cida, mta, tma = endpoints[int(a)]
            tib, cidb, mtb, tmb = endpoints[int(b)]
            if tia == tib or cida != cidb:
                continue
            xa, ya = ep_coords[int(a)]
            xb, yb = ep_coords[int(b)]
            if not self._in_cell_cytoplasm(0.5 * (xa + xb), 0.5 * (ya + yb), cida):
                continue
            p0 = (int(round((xa - x0_w) * vp_scale * shift_mult)),
                  int(round((ya - y0_w) * vp_scale * shift_mult)))
            p1 = (int(round((xb - x0_w) * vp_scale * shift_mult)),
                  int(round((yb - y0_w) * vp_scale * shift_mult)))
            v_mt = float(min(155.0, min(mta, mtb) * mt_scale * 0.65))
            cv2.line(j_mt, p0, p1, v_mt, conn_thick, lineType=cv2.LINE_AA, shift=2)
            if j_tm is not None:
                v_tm = float(min(165.0, min(tma, tmb) * tm_scale * 0.65))
                if v_tm > 0.5:
                    cv2.line(j_tm, p0, p1, v_tm, conn_thick, lineType=cv2.LINE_AA, shift=2)

        canvas_mt[:] = np.maximum(canvas_mt, j_mt) + np.float32(0.22) * np.minimum(canvas_mt, j_mt)
        if j_tm is not None:
            canvas_tm[:] = np.maximum(canvas_tm, j_tm) + np.float32(0.22) * np.minimum(canvas_tm, j_tm)

    # ----------------------------------------------------------------
    # Modular rig optics hooks
    # ----------------------------------------------------------------

    def _ensure_static_tx_base(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._static_tx_base is not None:
            return self._static_tx_base

        ws = self.width
        st = self._ensure_static_textures()
        T = st["T"]
        peri_dome = st["peri_dome"]
        nuc_dome = st["nuc_dome"]
        nuc_soft = st["nuc_soft"]
        nucleoli_w = st["nucleoli_w"]
        tex_fine = st["fine"]
        tex_med = st["med"]
        tex_coarse = st["coarse"]
        cell_mask = self._cell_mask_w
        cyto_mask = cell_mask * (1.0 - nuc_soft)
        mask_soft = fast_blur(cell_mask, 1.5)

        opd_w = (1.0 - cell_mask) * (0.008 * tex_med + 0.006 * tex_fine)
        abs_w = np.zeros((ws, ws), dtype=np.float32)
        scat_w = np.zeros((ws, ws), dtype=np.float32)

        if self._debris:
            debris_w = np.zeros((ws, ws), dtype=np.float32)
            for dx, dy, dr in self._debris:
                cv2.circle(debris_w, (int(round(dx)), int(round(dy))),
                           max(1, int(round(dr))), 1.0, -1, cv2.LINE_AA)
            debris_soft = fast_blur(debris_w, 1.0)
            opd_w += 0.30 * debris_soft
            abs_w += 0.14 * debris_soft
            scat_w += 0.42 * debris_soft

        rim_band = np.exp(-((self._cell_dist_in - 1.8) / 2.4) ** 2).astype(np.float32) * mask_soft
        opd_w += 0.09 * mask_soft + 0.30 * T + 0.045 * rim_band
        abs_w += 0.035 * T + 0.025 * rim_band
        scat_w += 0.08 * rim_band

        gran_weight = cyto_mask * (0.12 + 0.88 * (peri_dome ** 1.3))
        pos_gran = np.clip(tex_fine - 0.35, 0.0, None) * gran_weight
        opd_w += 0.11 * pos_gran + 0.024 * tex_med * cyto_mask * (0.25 + 0.75 * T) + 0.012 * tex_coarse * cyto_mask
        abs_w += 0.07 * pos_gran
        scat_w += 0.22 * pos_gran

        nuc_dark = fast_blur(nucleoli_w, 1.6)
        opd_w += 0.28 * nuc_dome + (0.020 * tex_fine + 0.015 * tex_med) * nuc_soft + 0.28 * nuc_dark
        abs_w += 0.03 * nuc_dome + 0.20 * nuc_dark
        scat_w += 0.34 * nuc_dark

        sz2 = (ws * 2, ws * 2)
        opd_2 = cv2.resize(opd_w.astype(np.float32), sz2, interpolation=cv2.INTER_LINEAR)
        abs_2 = cv2.resize(abs_w.astype(np.float32), sz2, interpolation=cv2.INTER_LINEAR)
        scat_2 = cv2.resize(scat_w.astype(np.float32), sz2, interpolation=cv2.INTER_LINEAR)

        env_2 = np.zeros(sz2, dtype=np.float32)
        for poly in self._nuc_polys_w:
            cv2.polylines(env_2, [np.rint(poly * 2.0).astype(np.int32)], True, 1.0, 2, lineType=cv2.LINE_AA)
        env_2 = fast_blur(env_2, 1.0)
        opd_2 += 0.14 * env_2
        abs_2 += 0.10 * env_2
        scat_2 += 0.18 * env_2

        ves_dark = np.zeros(sz2, dtype=np.float32)
        ves_bright = np.zeros(sz2, dtype=np.float32)
        for vx, vy, vr, is_bright, strength in self._phase_vesicles:
            cx_2 = int(round(vx * 2.0))
            cy_2 = int(round(vy * 2.0))
            r_2 = max(1, int(round(vr * 2.0)))
            if is_bright:
                cv2.circle(ves_bright, (cx_2, cy_2), max(1, int(round(r_2 * 0.80))), strength, -1, cv2.LINE_AA)
            else:
                cv2.circle(ves_dark, (cx_2, cy_2), r_2, strength, -1, cv2.LINE_AA)
        ves_dark = fast_blur(ves_dark, 1.0)
        ves_bright = fast_blur(ves_bright, 0.9)
        opd_2 += 0.16 * ves_dark + 0.26 * ves_bright
        abs_2 += 0.12 * ves_dark + 0.05 * ves_bright
        scat_2 += 0.30 * ves_dark + 0.48 * ves_bright

        np.clip(opd_2, 0.0, None, out=opd_2)
        np.clip(abs_2, 0.0, None, out=abs_2)
        np.clip(scat_2, 0.0, None, out=scat_2)

        mito_w_2 = cv2.resize(
            (0.35 + 0.65 * (peri_dome ** 0.85)) * cyto_mask,
            sz2, interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

        self._static_tx_base = (opd_2, abs_2, scat_2, mito_w_2)
        return self._static_tx_base

    def _crop_tx_field(self, arr: np.ndarray, tx_scale: int) -> tuple[np.ndarray, float, float, float]:
        vb = self._viewport_bounds(snap_int=True)
        return self._crop_float_field(arr, scale=tx_scale), vb.scale, vb.x0, vb.y0

    def _render_transmitted_fields(self) -> OpticalPathField:
        opd_2, abs_2, scat_2, mito_w_2 = self._ensure_static_tx_base()
        opd, vp_scale, x0_w, y0_w = self._crop_tx_field(opd_2, 2)
        absorb, _, _, _ = self._crop_tx_field(abs_2, 2)
        scatter, _, _, _ = self._crop_tx_field(scat_2, 2)
        mito_w, _, _, _ = self._crop_tx_field(mito_w_2, 2)

        out_h, out_w = opd.shape[:2]
        mito_vp = np.zeros((out_h, out_w), dtype=np.float32)
        swell = 1.0 + 0.35 * (1.0 - float(self._membrane_potential))
        for t in self._tubules:
            if not t["alive"] or len(t["points"]) < 2:
                continue
            spts = _chaikin_smooth(t["points"], passes=1)
            spts[:, 0] = (spts[:, 0] - x0_w) * vp_scale
            spts[:, 1] = (spts[:, 1] - y0_w) * vp_scale
            if (spts[:, 0].max() < -4 or spts[:, 0].min() > out_w + 4
                    or spts[:, 1].max() < -4 or spts[:, 1].min() > out_h + 4):
                continue
            pts_i = np.rint(spts * 4.0).astype(np.int32)
            thick = max(1, int(round(t["width"] * 0.56 * swell * vp_scale)))
            cv2.polylines(mito_vp, [pts_i], False, 1.0, thick, lineType=cv2.LINE_AA, shift=2)

        mito_vp = fast_blur(mito_vp, max(0.55, 0.70 * vp_scale)) * mito_w
        opd += np.float32(0.15) * mito_vp
        absorb += np.float32(0.08) * mito_vp
        scatter += np.float32(0.26) * mito_vp
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=vp_scale)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (round(float(self._membrane_potential), 4),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        if mode_id in (1, 2, 3):
            saved_mode = self.mode
            try:
                self.mode = mode_id
                full = self._render_for_mode(mode_id)
                vp = self._crop_fov(full)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = cv2.cvtColor(vp, cv2.COLOR_BGR2GRAY)
            floor = np.float32(3.0 if mode_id == 1 else 2.2)
            return np.maximum(vp.astype(np.float32) - floor, np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ----------------------------------------------------------------
    # SimulationBridge interface & shared MitoTracker/TMRM render cache
    # ----------------------------------------------------------------

    def _get_pad_bg(self) -> int:
        return 148 if self.mode == 0 else 0

    def _render_for_mode(self, mode: int) -> np.ndarray:
        if mode in self._extra_channels:
            self._direct_vp = False
            return self._extra_channels[mode]["image"].copy()

        vb = self._viewport_bounds(snap_int=True)
        geom_key = (round(vb.x0, 2), round(vb.y0, 2), round(vb.scale, 4), vb.out_w, vb.out_h)
        vp_key = (mode,) + geom_key

        if self._dirty:
            self._render_cache = {k: v for k, v in self._render_cache.items() if k[0] == 1}
            self._dirty = False

        cached = self._render_cache.get(vp_key)
        if cached is not None:
            self._direct_vp = True
            return cached

        if mode == 0:
            out = self._render_bf_viewport()
            self._render_cache[vp_key] = out
        elif mode == 1:
            out = self._render_nuc_viewport()
            self._render_cache[vp_key] = out
        elif mode in (2, 3):
            mt_u8, tm_u8 = self._render_mito_pair_viewport()
            self._render_cache[(2,) + geom_key] = mt_u8
            self._render_cache[(3,) + geom_key] = tm_u8
            out = mt_u8 if mode == 2 else tm_u8
        else:
            out = self._render_bf_viewport()
            self._render_cache[vp_key] = out

        if len(self._render_cache) >= 16:
            self._render_cache = {k: v for k, v in self._render_cache.items() if k[0] == 1}
            self._render_cache[vp_key] = out
        self._direct_vp = True
        return out

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        if (getattr(self, "_direct_vp", False)
                and full.shape[0] == self.viewport_height
                and full.shape[1] == self.viewport_width):
            return full
        return super()._crop_fov(full)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        if viewport.ndim == 3:
            return cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        return viewport

    # ----------------------------------------------------------------
    # Ground truth & reset
    # ----------------------------------------------------------------

    def get_ground_truth(self) -> dict:
        alive = [t for t in self._tubules if t["alive"]]
        total_length = 0.0
        lengths = []
        for t in alive:
            tl = 0.0
            pts = t["points"]
            for i in range(len(pts) - 1):
                tl += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            total_length += tl
            lengths.append(tl)

        short_count = sum(1 for t in alive if len(t["points"]) <= 3)
        frag_ratio = short_count / max(len(alive), 1)

        gt = {
            "n_cells": len([c for c in self._cells if not c["is_partial"]]),
            "n_cells_total": len(self._cells),
            "n_tubules": len(alive),
            "total_network_length_px": round(total_length, 1),
            "mean_tubule_length_px": round(float(np.mean(lengths)) if lengths else 0.0, 1),
            "fragmentation_ratio": round(frag_ratio, 3),
            "n_fission_events": sum(1 for e in self._event_log if e[1] == "fission"),
            "n_fusion_events": sum(1 for e in self._event_log if e[1] == "fusion"),
            "event_log": self._event_log.copy(),
            "time": self._time,
            "membrane_potential": round(self._membrane_potential, 3),
        }
        if self._drug_active:
            gt["drug"] = {
                "name": self._drug_name,
                "membrane_potential": round(self._membrane_potential, 3),
                "fission_rate": round(self.fission_rate, 4),
                "fusion_rate": round(self.fusion_rate, 4),
                "washing_out": self._drug_washing_out,
            }
        return gt

    def add_channel(self, name, image, mode_id):
        self._extra_channels[mode_id] = {"name": name, "image": image}

    def reset(self, seed=None):
        super().reset(seed)
        if seed is not None:
            self._seed = seed
            self._noise_rng = np.random.default_rng(seed + 6666)
            self._build_cell_geometry(seed)
            self._static_bf_base = None
            self._static_tx_base = None
            self._static_mito_fields = None
            self._static_tex_w = None
            self._nuc_world_cache = None
            self._generate_network(self._init_n_tubules, self._init_fragmentation)
        self._step_count = 0
        self._cleanup_accum = 0.0
        self._event_log = []
        self._membrane_potential = 1.0
        self._drug_active = False
        self._drug_name = None
        self._drug_washing_out = False
        self._fixed_sample = False
        self.fission_rate = self._base_fission_rate
        self.fusion_rate = self._base_fusion_rate
        self._dirty = True
        self._render_cache.clear()
