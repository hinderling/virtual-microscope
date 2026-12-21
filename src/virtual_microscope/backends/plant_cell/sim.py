"""
PlantCellSim — Onion epidermis (iodine-stained) for virtual microscopy.

Simulates an onion epidermal peel with high brightfield transmitted-light
and widefield epifluorescence optical realism:
  - Space-filling staggered epidermal cell files with continuous gently waving
    longitudinal walls, slanted transverse cross-walls, relaxed 3-way Y-junctions
    (no artificial X-joints or inter-cell gaps), and concave tricellular corners
  - Translucent double-contoured refractive cell walls (bright refractile
    middle lamella + dark optical diffraction borders + directional phase bevel)
  - Physical Beer-Lambert spectral absorption (iodine / toluidine / unstained),
    off-center Köhler illumination with corner vignetting, and faint out-of-focus
    underlying tissue layer
  - Delicate intracellular cytoplasmic strands, peripheral starch granule
    clusters (leucoplasts), and translucent chromatin-mottled oval nuclei
  - Reversible hypertonic plasmolysis with bright Becke-line protoplast rim
    and sub-resolution Hechtian strands

Channels:
  - mode 0: Brightfield (iodine-stained / toluidine / unstained)
  - mode 1: "nucleus-channel" — DAPI nuclear stain (domed chromatin-mottled
            oval nuclei with dark nucleolus voids, widefield PSF & glow)
  - mode 2: "membrane-channel" — Calcofluor-White cellulosic cell wall stain
            (continuous shared glowing walls, brighter tricellular junctions,
            plasmodesmata texture, and widefield haze)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import (
    fast_blur,
    hot_pixels,
    make_periodic_tile,
    rgb_to_beer_lambert_absorb,
    vignette_map,
)
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Subpixel shift for crisp antialiased OpenCV vector rasterization (16x)
_SHIFT = 4
_SHIFT_MULT = 1 << _SHIFT

# Precomputed Beer-Lambert LUT domain
_OD_MAX = 2.6
_LUT_N = 1024


def _polygon_area_centroid(pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Fast vectorized signed area magnitude and centroid of a 2D polygon (N, 2)."""
    x0 = pts[:, 0]
    y0 = pts[:, 1]
    x1 = np.empty_like(x0)
    y1 = np.empty_like(y0)
    x1[:-1] = x0[1:]
    x1[-1] = x0[0]
    y1[:-1] = y0[1:]
    y1[-1] = y0[0]
    cross = x0 * y1 - x1 * y0
    a2 = float(cross.sum())
    if abs(a2) < 1e-6:
        return 0.0, pts.mean(axis=0)
    inv = 1.0 / (3.0 * a2)
    cx = float(((x0 + x1) * cross).sum() * inv)
    cy = float(((y0 + y1) * cross).sum() * inv)
    return abs(0.5 * a2), np.array([cx, cy], dtype=np.float32)


def _chaikin_closed(pts: np.ndarray, iterations: int = 1, ratio: float = 0.22) -> np.ndarray:
    """Smoothly round corners of a closed 2D polygon via Chaikin corner-cutting."""
    cur = pts
    for _ in range(iterations):
        nxt = np.empty_like(cur)
        nxt[:-1] = cur[1:]
        nxt[-1] = cur[0]
        out = np.empty((len(cur) * 2, 2), dtype=np.float32)
        out[0::2] = (1.0 - ratio) * cur + ratio * nxt
        out[1::2] = ratio * cur + (1.0 - ratio) * nxt
        cur = out
    return cur


def _inset_polygon(pts: np.ndarray, inset: float) -> np.ndarray:
    """Vectorized inward miter inset of a closed 2D polygon."""
    n = len(pts)
    if n < 3 or inset <= 0.0:
        return pts.copy()

    prev_pts = np.empty_like(pts)
    prev_pts[0] = pts[-1]
    prev_pts[1:] = pts[:-1]
    next_pts = np.empty_like(pts)
    next_pts[:-1] = pts[1:]
    next_pts[-1] = pts[0]

    area2 = float((pts[:, 0] * next_pts[:, 1] - next_pts[:, 0] * pts[:, 1]).sum())
    sign = 1.0 if area2 >= 0.0 else -1.0

    e1 = pts - prev_pts
    e2 = next_pts - pts
    e1 /= np.maximum(np.hypot(e1[:, 0], e1[:, 1]), 1e-6)[:, None]
    e2 /= np.maximum(np.hypot(e2[:, 0], e2[:, 1]), 1e-6)[:, None]

    n1 = np.column_stack((-e1[:, 1] * sign, e1[:, 0] * sign))
    n2 = np.column_stack((-e2[:, 1] * sign, e2[:, 0] * sign))

    bis = n1 + n2
    bis_len = np.hypot(bis[:, 0], bis[:, 1])
    safe_len = np.where(bis_len > 1e-4, bis_len, 1.0)
    bu = np.where((bis_len > 1e-4)[:, None], bis / safe_len[:, None], n1)
    denom = np.maximum(0.48, bu[:, 0] * n1[:, 0] + bu[:, 1] * n1[:, 1])
    step = np.minimum(inset / denom, inset * 2.0)
    out = (pts + bu * step[:, None]).astype(np.float32)

    old_area, c = _polygon_area_centroid(pts)
    new_area, _ = _polygon_area_centroid(out)
    if new_area < old_area * 0.15:
        return (c + 0.72 * (pts - c)).astype(np.float32)
    return out


class PlantCellSim(SimBase):
    """Onion epidermis simulation — realistic elongated plant cells with refractive walls."""

    continuous = True
    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False

    _TILE_SIZE = 256
    _TILE_WORLD = 256.0

    def _apply_exposure(self, viewport, exposure, intensity):
        """Fast clamped exposure scaling shared across brightfield and fluorescence."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        if abs(scale - 1.0) < 1e-4:
            return viewport
        return cv2.convertScaleAbs(viewport, alpha=scale)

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
                ("Electra1(402/454)", "UV"): 2,
            },
        )

        self._seed = int(seed)
        self._noise_rng = np.random.default_rng(self._seed + 5555)

        # Preserve 3-channel BGR output so iodine amber / toluidine violet
        # tints survive the SimBase camera pipeline intact.
        self.rgb_mode = True

        # Modular rig optics declarations (Iodine/Toluidine BF RGB + unstained Phase/DIC/DF + DAPI/Calcofluor)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 182.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=2.2),
            SampleFluorophore("calcofluor", 2, "Calcofluor-White", relative_brightness=6.5),
        ]
        self._tx_fields_cache: tuple | None = None

        # Cell parameters
        self.cell_length_range = cell_length_range
        self.cell_width_range = cell_width_range
        self.wall_thickness = float(wall_thickness)
        self.staining = staining

        # Plasmolysis state (0.0 = turgid, 1.0 = fully plasmolyzed)
        self._plasmolysis_level = 0.0
        self._plasmolysis_target = 0.0
        self._plasmolysis_rate = 0.05
        # Continuous cytoplasmic streaming (cyclosis) clock
        self._stream_time = 0.0

        # Per-channel OpticalPipelines (compatible with SimBase AO/STED/bleach;
        # fast widefield glow + Köhler vignette + sCMOS shot/read noise run in
        # our camera optics path for ~2-4 ms/frame speed).
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.40, vignette=0.0, rng_seed=self._seed + 101),
            1: OpticalPipeline(psf_sigma=0.75, vignette=0.0, rng_seed=self._seed + 202),
            2: OpticalPipeline(psf_sigma=0.65, vignette=0.0, rng_seed=self._seed + 303),
        }

        # Precompute periodic multi-scale Fourier noise tiles once (<3 ms)
        self._tile_fine = make_periodic_tile(self._TILE_SIZE, sigma_px=1.35, seed=self._seed + 4101)
        self._tile_med = make_periodic_tile(self._TILE_SIZE, sigma_px=3.6, seed=self._seed + 4102)
        self._tile_coarse = make_periodic_tile(self._TILE_SIZE, sigma_px=11.0, seed=self._seed + 4103)

        # Precompute Beer-Lambert spectral transmission LUTs for all staining modes
        self._beer_luts = self._build_beer_luts()

        # Caches
        self._viewport_cache: dict = {}
        self._bf_static_cache: tuple | None = None
        self._direct_viewport_flag: bool = False

        # Legacy attribute placeholders
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None

        # Generate tissue geometry (Layer 1 in-focus + Layer 2 out-of-focus)
        self._generate_cells()

    @staticmethod
    def _build_beer_luts() -> dict[str, np.ndarray]:
        """Precompute 1024-entry BGR float32 Beer-Lambert LUTs for fast color mapping."""
        od = np.linspace(0.0, _OD_MAX, _LUT_N, dtype=np.float32)[:, None]
        specs = {
            # Warm tungsten-halogen illumination + Lugol's iodine absorption:
            # luminous pale golden-cream translucent vacuoles, crisp glassy refractive
            # double-walls, rich amber-chestnut nuclei & starch plastids.
            "iodine": (
                np.array([218.0, 242.0, 254.0], dtype=np.float32),
                np.array([1.72, 0.84, 0.36], dtype=np.float32),
            ),
            # Toluidine Blue O: translucent pale lavender vacuoles, rich blue-violet walls/nuclei
            "toluidine": (
                np.array([244.0, 236.0, 240.0], dtype=np.float32),
                np.array([0.40, 1.28, 0.86], dtype=np.float32),
            ),
            # Unstained living peel: minimal neutral absorption, contrast via refraction
            "unstained": (
                np.array([232.0, 236.0, 234.0], dtype=np.float32),
                np.array([0.34, 0.30, 0.29], dtype=np.float32),
            ),
        }
        return {
            name: (i0[None, :] * np.exp(-od * alpha[None, :])).astype(np.float32)
            for name, (i0, alpha) in specs.items()
        }

    # ──────────────────────────────────────────────────────────────────
    # Tissue Geometry Generation (Row-Shared Epidermal Cell Files)
    # ──────────────────────────────────────────────────────────────────

    def _warp_points(self, pts: np.ndarray, tissue_angle: float,
                     warp_params: tuple) -> np.ndarray:
        """Apply gentle organic tissue undulation + global rotation around world center."""
        amp1, freq1, ph1, amp2, freq2, ph2 = warp_params
        wc = self.width * 0.5
        hc = self.height * 0.5
        u = pts[:, 0] - wc
        v = pts[:, 1] - hc

        dv = amp1 * np.sin(u * freq1 + ph1) + amp2 * np.cos(u * freq2 + v * 0.004 + ph2)
        du = (amp1 * 0.30) * np.sin(v * freq1 * 1.4 + ph2)
        u2 = u + du
        v2 = v + dv

        rad = np.radians(tissue_angle)
        c, s = np.cos(rad), np.sin(rad)
        out = np.empty_like(pts, dtype=np.float32)
        out[:, 0] = wc + u2 * c - v2 * s
        out[:, 1] = hc + u2 * s + v2 * c
        return out

    def _build_epidermal_layer(
        self,
        rng: np.random.Generator,
        tissue_angle: float,
        warp_params: tuple,
        offset_uv: tuple[float, float] = (0.0, 0.0),
        scale_mult: float = 1.0,
        build_cell_details: bool = True,
    ) -> tuple[list[dict], list[tuple[np.ndarray, tuple[float, float, float, float]]]]:
        """Build space-filling staggered onion epidermal cell files.

        Models real anticlinal cell-file development:
          - Continuous gently waving longitudinal walls spaced by cell_width_range
          - Steep naturally slanted (~68-86 deg) transverse cross-walls spaced by
            cell_length_range and staggered across neighboring rows
          - Relaxed 3-way tricellular Y-junctions (minimum separation enforced so
            cartoon 4-way X-joints never occur)
          - Every shared edge is a single gently curved polyline shared identically
            between both adjacent cells (zero gaps, zero overlaps).
        """
        l_min, l_max = self.cell_length_range
        w_min, w_max = self.cell_width_range
        l_mean = 0.5 * (l_min + l_max) * scale_mult
        w_mean = 0.5 * (w_min + w_max) * scale_mult

        pad_x = max(240.0, l_max * 1.2)
        pad_y = max(140.0, w_max * 3.0)
        ou, ov = offset_uv

        # 1. Longitudinal row boundary baseline positions
        row_y = []
        y = -pad_y + ov
        while y < self.height + pad_y:
            row_y.append(y)
            y += float(rng.uniform(w_min, w_max)) * scale_mult
        row_y.append(y)
        n_rows = len(row_y) - 1

        # 2. Generate staggered slanted transverse cross-walls per row
        # Each row r has a list of cross-wall tuples: (u_top, u_bot)
        row_cross: list[list[tuple[float, float]]] = []
        min_gap_u = max(14.0, w_mean * 0.35)
        for r in range(n_rows):
            rw = row_y[r + 1] - row_y[r]
            stagger = ((0.46 + float(rng.uniform(-0.14, 0.14))) * l_mean
                       if (r % 2) else float(rng.uniform(-0.12, 0.12)) * l_mean)
            u = -pad_x - stagger + ou
            walls = []
            while u < self.width + pad_x:
                # Natural slight transverse slant (~68-86 deg)
                slant = float(rng.normal(0.0, 0.24 * rw))
                slant = float(np.clip(slant, -0.45 * rw, 0.45 * rw))
                u_top = u - 0.5 * slant
                u_bot = u + 0.5 * slant
                walls.append((u_top, u_bot))
                u += float(rng.uniform(l_min, l_max)) * scale_mult
            row_cross.append(walls)

        # 3. Build shared vertices along each longitudinal boundary b = 0..n_rows
        # Collect incoming junctions from row b-1 (from above, side=-1) and
        # row b (from below, side=+1), enforcing separation to prevent 4-way X-joints.
        verts_uv: list[list[float]] = []
        # Map (row, wall_idx, is_bot) -> vertex id
        cross_vid: dict[tuple[int, int, int], int] = {}
        # Sorted list of vertex ids along each longitudinal boundary b
        boundary_vids: list[list[int]] = []

        for b in range(n_rows + 1):
            pts_on_b = []  # (u, side, row, wall_idx, is_bot)
            if b > 0:
                for wi, (_, u_bot) in enumerate(row_cross[b - 1]):
                    pts_on_b.append([u_bot, -1, b - 1, wi, 1])
            if b < n_rows:
                for wi, (u_top, _) in enumerate(row_cross[b]):
                    pts_on_b.append([u_top, +1, b, wi, 0])
            pts_on_b.sort(key=lambda item: item[0])

            # Enforce minimum separation between adjacent 3-way junctions so
            # two cross-walls from opposite rows never collide into an X-joint
            for i in range(1, len(pts_on_b)):
                if pts_on_b[i][0] - pts_on_b[i - 1][0] < min_gap_u:
                    pts_on_b[i][0] = pts_on_b[i - 1][0] + min_gap_u

            # Organic Y-junction relaxation: pull each 3-way vertex slightly
            # toward the incoming cross-wall (reproduces the ~115-125 deg
            # bends along longitudinal walls in real onion epidermis!)
            y_base = row_y[b]
            local_rw = (row_y[min(b + 1, n_rows)] - row_y[max(b - 1, 0)]) * 0.5
            b_vids = []
            for u_val, side, r_i, w_i, is_bot in pts_on_b:
                pull = side * float(rng.uniform(0.06, 0.14)) * local_rw
                jitter_y = float(rng.normal(0.0, 0.03 * local_rw))
                vid = len(verts_uv)
                verts_uv.append([u_val, y_base + pull + jitter_y])
                cross_vid[(r_i, w_i, is_bot)] = vid
                b_vids.append(vid)
            boundary_vids.append(b_vids)

        verts_uv_arr = np.asarray(verts_uv, dtype=np.float32)
        # Map vid -> index along its longitudinal boundary for O(1) slice lookups
        vid_pos_on_b: list[dict[int, int]] = [
            {vid: idx for idx, vid in enumerate(bv)} for bv in boundary_vids
        ]

        # 4. Build shared wavy edge curves in UV, then warp ALL points once!
        edge_uv_cache: dict[tuple[int, int], np.ndarray] = {}
        edge_world_cache: dict[tuple[int, int], np.ndarray] = {}

        def _make_edge(v0: int, v1: int, is_transverse: bool) -> np.ndarray:
            key = (v0, v1) if v0 < v1 else (v1, v0)
            arr = edge_world_cache.get(key)
            if arr is None:
                p0 = verts_uv_arr[key[0]]
                p1 = verts_uv_arr[key[1]]
                dv = p1 - p0
                elen = float(np.hypot(dv[0], dv[1]))
                n_seg = max(3, min(10, int(elen / 22.0) + 1))
                t = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)
                base = p0[None, :] + t[:, None] * dv[None, :]
                if elen > 5.0:
                    nx, ny = -dv[1] / elen, dv[0] / elen
                    bow_std = min(2.0, elen * (0.045 if is_transverse else 0.018))
                    wave_std = min(0.85, elen * 0.010)
                    bow = float(rng.normal(0.0, bow_std))
                    sw = float(rng.normal(0.0, wave_std))
                    disp = bow * np.sin(np.pi * t) + sw * np.sin(2.0 * np.pi * t)
                    base[:, 0] += nx * disp
                    base[:, 1] += ny * disp
                w_pts = self._warp_points(base, tissue_angle, warp_params)
                edge_uv_cache[key] = base
                edge_world_cache[key] = w_pts
                arr = w_pts
            return arr if v0 < v1 else arr[::-1]

        # 5. Assemble closed space-filling cell polygons inside padded world box
        keep_mx = l_max * 0.75
        keep_my = w_max * 2.0
        wall_half = max(0.75, self.wall_thickness * 0.165)

        cells = []
        used_edge_keys: set[tuple[int, int]] = set()
        shared_edges: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []

        def _register_edge(va: int, vb: int, is_trans: bool) -> np.ndarray:
            pts = _make_edge(va, vb, is_trans)
            ekey = (va, vb) if va < vb else (vb, va)
            if ekey not in used_edge_keys:
                used_edge_keys.add(ekey)
                ew = edge_world_cache[ekey]
                ebbox = (float(ew[:, 0].min()), float(ew[:, 1].min()),
                         float(ew[:, 0].max()), float(ew[:, 1].max()))
                shared_edges.append((ew, ebbox))
            return pts

        verts_world_all = self._warp_points(verts_uv_arr, tissue_angle, warp_params)

        for r in range(n_rows):
            n_w = len(row_cross[r])
            if n_w < 2:
                continue
            top_b = boundary_vids[r]
            bot_b = boundary_vids[r + 1]
            top_map = vid_pos_on_b[r]
            bot_map = vid_pos_on_b[r + 1]

            for k in range(n_w - 1):
                vt0 = cross_vid[(r, k, 0)]
                vt1 = cross_vid[(r, k + 1, 0)]
                vb0 = cross_vid[(r, k, 1)]
                vb1 = cross_vid[(r, k + 1, 1)]

                # Quick bounding-box reject using corner vertices in world coords
                c4 = verts_world_all[[vt0, vt1, vb1, vb0]]
                if (c4[:, 0].max() < -keep_mx or c4[:, 0].min() > self.width + keep_mx
                        or c4[:, 1].max() < -keep_my or c4[:, 1].min() > self.height + keep_my):
                    continue

                it0, it1 = top_map[vt0], top_map[vt1]
                ib0, ib1 = bot_map[vb0], bot_map[vb1]
                if it1 <= it0 or ib1 <= ib0:
                    continue

                parts = []
                cell_vids = []
                # Top longitudinal segments (left -> right)
                for idx in range(it0, it1):
                    va, vb = top_b[idx], top_b[idx + 1]
                    parts.append(_register_edge(va, vb, False)[:-1])
                    cell_vids.append(va)
                # Right transverse wall (top -> bottom)
                parts.append(_register_edge(vt1, vb1, True)[:-1])
                cell_vids.append(vt1)
                # Bottom longitudinal segments (right -> left)
                for idx in range(ib1, ib0, -1):
                    va, vb = bot_b[idx], bot_b[idx - 1]
                    parts.append(_register_edge(va, vb, False)[:-1])
                    cell_vids.append(va)
                # Left transverse wall (bottom -> top)
                parts.append(_register_edge(vb0, vt0, True)[:-1])
                cell_vids.append(vb0)

                poly_w = np.vstack(parts).astype(np.float32)
                area, centroid = _polygon_area_centroid(poly_w)
                if area < 180.0:
                    continue

                # Principal axis & accurate dimensions
                rel = poly_w - centroid
                cov = (rel.T @ rel) / len(rel)
                _, eigvecs = np.linalg.eigh(cov)
                major_vec = eigvecs[:, 1]
                if major_vec[0] < 0:
                    major_vec = -major_vec
                minor_vec = np.array([-major_vec[1], major_vec[0]], dtype=np.float32)
                cell_angle = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])))

                proj_maj = rel @ major_vec
                proj_min = rel @ minor_vec
                cell_len = float(proj_maj.max() - proj_maj.min())
                cell_wid = float(proj_min.max() - proj_min.min())
                if cell_len < 25.0 or cell_wid < 10.0:
                    continue

                if build_cell_details:
                    inner_poly = _inset_polygon(poly_w, wall_half)
                    inner_poly = _chaikin_closed(inner_poly, iterations=1, ratio=0.20)
                else:
                    inner_poly = poly_w

                wbx0, wby0 = float(poly_w[:, 0].min()), float(poly_w[:, 1].min())
                wbx1, wby1 = float(poly_w[:, 0].max()), float(poly_w[:, 1].max())

                cells.append({
                    "poly": poly_w,
                    "inner_poly": inner_poly,
                    "bbox": (wbx0, wby0, wbx1, wby1),
                    "cx": float(centroid[0]),
                    "cy": float(centroid[1]),
                    "length": cell_len,
                    "width": cell_wid,
                    "angle": cell_angle,
                    "major_vec": major_vec.astype(np.float32),
                    "minor_vec": minor_vec.astype(np.float32),
                    "vertices": verts_world_all[cell_vids],
                })

        return cells, shared_edges

    def _generate_cells(self):
        """Generate Layer-1 (in-focus) and Layer-2 (underlying out-of-focus) epidermal cells."""
        rng = self.rng
        tissue_angle = float(rng.uniform(-9.0, 9.0))
        self._tissue_angle = tissue_angle

        # Gentle organic sheet undulation parameters
        warp_params = (
            float(rng.uniform(5.0, 11.0)),
            float(rng.uniform(0.007, 0.012)),
            float(rng.uniform(0.0, 2.0 * np.pi)),
            float(rng.uniform(2.0, 4.5)),
            float(rng.uniform(0.015, 0.022)),
            float(rng.uniform(0.0, 2.0 * np.pi)),
        )

        # Layer 1: Primary in-focus epidermal peel
        cells, shared_edges = self._build_epidermal_layer(
            rng, tissue_angle, warp_params,
            offset_uv=(0.0, 0.0), scale_mult=1.0, build_cell_details=True,
        )

        # Populate per-cell biological structures strictly inside each cell
        for cell in cells:
            inner = cell["inner_poly"]
            inner_cv = inner.reshape(-1, 1, 2).astype(np.float32)
            cx, cy = cell["cx"], cell["cy"]
            c_len = cell["length"]
            c_wid = cell["width"]
            maj = cell["major_vec"]
            mnr = cell["minor_vec"]

            # Peripheral oval nucleus (~16-22 µm major diameter, lens-shaped,
            # pushed near a longitudinal wall by the large central vacuole).
            nuc_r = float(rng.uniform(8.0, 11.4))
            nuc_aspect = float(rng.uniform(1.42, 1.82))
            nuc_r2 = min(nuc_r / nuc_aspect, c_wid * 0.34)
            nuc_r = nuc_r2 * nuc_aspect

            # Sample candidate peripheral position safely inside inner_poly
            nuc_x, nuc_y = cx, cy
            best_dist = -1e9
            for _ in range(14):
                side = int(rng.integers(0, 8))
                if side < 6:
                    s_sign = -1.0 if side < 3 else 1.0
                    along = float(rng.uniform(-0.34, 0.34)) * c_len
                    across = s_sign * float(rng.uniform(0.14, 0.32)) * c_wid
                else:
                    e_sign = -1.0 if side == 6 else 1.0
                    along = e_sign * float(rng.uniform(0.20, 0.35)) * c_len
                    across = float(rng.uniform(-0.14, 0.14)) * c_wid
                cand_x = cx + along * maj[0] + across * mnr[0]
                cand_y = cy + along * maj[1] + across * mnr[1]
                d_wall = float(cv2.pointPolygonTest(inner_cv, (cand_x, cand_y), True))
                if d_wall >= nuc_r2 * 1.05:
                    nuc_x, nuc_y = cand_x, cand_y
                    break
                if d_wall > best_dist:
                    best_dist = d_wall
                    nuc_x, nuc_y = cand_x, cand_y

            # 1-2 prominent nucleoli (dark circular voids in DAPI, dense amber spots in BF)
            n_nucleoli = 2 if rng.random() < 0.28 else 1
            nucleoli = []
            for ni in range(n_nucleoli):
                n_ang = float(rng.uniform(0, 2.0 * np.pi))
                n_dist = float(rng.uniform(0.06, 0.32)) if n_nucleoli == 1 else float(rng.uniform(0.24, 0.42))
                if ni == 1:
                    n_ang = nucleoli[0][0] + float(rng.uniform(2.3, 4.0))
                n_rad = float(rng.uniform(0.27, 0.36))
                nucleoli.append((n_ang, n_dist, n_rad))

            # Delicate curved cytoplasmic strands radiating from nucleus to cell's own wall
            n_strands = int(rng.choice([1, 1, 2, 2, 3, 3]))
            strands = []
            if len(inner) >= 6:
                chosen_idx = rng.choice(len(inner), size=min(n_strands, len(inner)), replace=False)
                p0 = np.array([nuc_x, nuc_y], dtype=np.float32)
                ts = np.linspace(0.0, 1.0, 7, dtype=np.float32)[:, None]
                for idx in chosen_idx:
                    p2 = inner[int(idx)].astype(np.float32)
                    d = p2 - p0
                    dl = float(np.hypot(d[0], d[1]))
                    if dl < 10.0:
                        continue
                    perp = np.array([-d[1] / dl, d[0] / dl], dtype=np.float32)
                    ctrl = 0.5 * (p0 + p2) + perp * float(rng.normal(0.0, min(5.5, dl * 0.12)))
                    curve = ((1.0 - ts) ** 2) * p0 + 2.0 * (1.0 - ts) * ts * ctrl + (ts ** 2) * p2
                    strands.append(curve.astype(np.float32))

            # Precompute closed perimeter arc-length table along inner_poly for smooth
            # cyclosis (cytoplasmic streaming of peripheral plastids/leucoplasts/microsomes)
            ring = np.vstack([inner, inner[0:1]]).astype(np.float32)
            seg_d = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
            ring_s = np.concatenate(([0.0], np.cumsum(seg_d))).astype(np.float32)
            perim_len = float(ring_s[-1]) if len(ring_s) > 1 else 1.0

            # Streaming cortical organelles (plastids/leucoplasts/vesicles) around cell periphery
            n_stream = int(rng.integers(8, 15))
            s_init = rng.uniform(0.0, perim_len, n_stream).astype(np.float32)
            inward_off = rng.uniform(0.07, 0.22, n_stream).astype(np.float32)
            org_rad = rng.uniform(0.75, 1.55, n_stream).astype(np.float32)
            # Occasional slightly larger starch-rich amyloplasts
            big_mask = rng.random(n_stream) < 0.20
            org_rad[big_mask] = rng.uniform(1.60, 2.25, int(big_mask.sum())).astype(np.float32)
            org_od = rng.uniform(0.55, 1.0, n_stream).astype(np.float32)
            stream_dir = 1.0 if rng.random() < 0.5 else -1.0
            stream_speed = float(rng.uniform(2.6, 5.0)) * stream_dir

            # Keep legacy static granules populated from initial streaming positions
            granules = []
            cent_arr = np.array([cx, cy], dtype=np.float32)
            for k in range(min(6, n_stream)):
                u_s = float(s_init[k])
                idx_s = int(np.clip(np.searchsorted(ring_s, u_s), 1, len(ring_s) - 1))
                denom_s = max(float(ring_s[idx_s] - ring_s[idx_s - 1]), 1e-5)
                a_s = (u_s - float(ring_s[idx_s - 1])) / denom_s
                pt_b = (1.0 - a_s) * ring[idx_s - 1] + a_s * ring[idx_s]
                pt_in = pt_b + float(inward_off[k]) * (cent_arr - pt_b)
                granules.append((float(pt_in[0]), float(pt_in[1]), float(org_rad[k])))

            cell["nuc_x"] = float(nuc_x)
            cell["nuc_y"] = float(nuc_y)
            cell["nuc_r"] = float(nuc_r)
            cell["nuc_r2"] = float(nuc_r2)
            cell["nuc_aspect"] = float(nuc_aspect)
            cell["nuc_angle"] = cell["angle"] + float(rng.uniform(-9.0, 9.0))
            cell["nucleoli"] = nucleoli
            cell["strands"] = strands
            cell["granules"] = granules
            cell["n_strands"] = len(strands)
            cell["vacuole_clarity"] = float(rng.uniform(0.84, 0.96))
            cell["vac_od_jitter"] = float(rng.normal(0.0, 0.032))
            cell["dapi_expr"] = float(np.clip(np.exp(rng.normal(0.0, 0.16)), 0.72, 1.30))
            cell["plasm_lag"] = float(rng.uniform(0.84, 1.16))
            cell["ring_pts"] = ring
            cell["ring_s"] = ring_s
            cell["perim_len"] = perim_len
            cell["stream_s0"] = s_init
            cell["stream_inward"] = inward_off
            cell["stream_rad"] = org_rad
            cell["stream_od"] = org_od
            cell["stream_speed"] = stream_speed

            n_hech = min(9, len(inner))
            h_idx = rng.choice(len(inner), size=n_hech, replace=False)
            cell["hechtian_targets"] = [
                (inner[int(hi)].astype(np.float32), float(rng.uniform(0.65, 1.0)), int(hi))
                for hi in h_idx
            ]

        self._cells = cells
        self._shared_edges = shared_edges
        self.n_cells = len(cells)

        # Layer 2: Subtle out-of-focus underlying cell sheet (for genuine translucent depth)
        bg_rng = np.random.default_rng(self._seed + 88881)
        l2_cells, l2_edges = self._build_epidermal_layer(
            bg_rng,
            tissue_angle + float(bg_rng.uniform(-5.5, 5.5)),
            warp_params,
            offset_uv=(float(bg_rng.uniform(45.0, 95.0)), float(bg_rng.uniform(14.0, 26.0))),
            scale_mult=1.08,
            build_cell_details=False,
        )
        self._layer2_edges = l2_edges
        self._layer2_nuclei = []
        for c2 in l2_cells:
            if bg_rng.random() < 0.72:
                nx2 = c2["cx"] + float(bg_rng.uniform(-0.22, 0.22)) * c2["length"] * c2["major_vec"][0]
                ny2 = c2["cy"] + float(bg_rng.uniform(-0.22, 0.22)) * c2["length"] * c2["major_vec"][1]
                nr2 = float(bg_rng.uniform(7.5, 10.5))
                self._layer2_nuclei.append((nx2, ny2, nr2, nr2 / float(bg_rng.uniform(1.4, 1.75)), c2["angle"]))

        self._viewport_cache.clear()
        self._bf_static_cache = None

    # ──────────────────────────────────────────────────────────────────
    # Coordinate & Texture Helpers
    # ──────────────────────────────────────────────────────────────────

    def _current_fov_window(self) -> tuple[float, float, float, float]:
        """Return (x0_world, y0_world, fov_world, scale_px_per_world) for current view."""
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        cx_w = float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width * 0.5
        cy_w = float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height * 0.5
        half = fov_world * 0.5
        x0_w = max(0.0, min(cx_w - half, float(self.width) - fov_world))
        y0_w = max(0.0, min(cy_w - half, float(self.height) - fov_world))
        scale = self.viewport_width / fov_world
        return x0_w, y0_w, fov_world, scale

    def _sample_tile(self, tile: np.ndarray, x0_w: float, y0_w: float,
                     scale: float, out_h: int, out_w: int,
                     period_w: float) -> np.ndarray:
        """Fast seamless bilinear sampling of a periodic world-space Fourier tile."""
        n = tile.shape[0]
        inv_s = (n / period_w) / scale
        xs = ((np.arange(out_w, dtype=np.float32) * inv_s) + (x0_w * (n / period_w))) % n
        ys = ((np.arange(out_h, dtype=np.float32) * inv_s) + (y0_w * (n / period_w))) % n
        map_x = np.broadcast_to(xs[None, :], (out_h, out_w))
        map_y = np.broadcast_to(ys[:, None], (out_h, out_w))
        return cv2.remap(tile, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)

    @staticmethod
    def _to_subpx(pts: np.ndarray, x0_w: float, y0_w: float, scale: float) -> np.ndarray:
        """Transform world float32 polygon (N, 2) to int32 subpixel viewport coords."""
        out = np.empty_like(pts, dtype=np.float32)
        s = scale * _SHIFT_MULT
        out[:, 0] = (pts[:, 0] - x0_w) * s
        out[:, 1] = (pts[:, 1] - y0_w) * s
        return np.rint(out).astype(np.int32)

    def _visible_cells(self, x0_w: float, y0_w: float, fov_w: float, margin: float = 22.0) -> list[dict]:
        """Return cells whose bounding box overlaps the current viewport."""
        x1_w = x0_w + fov_w + margin
        y1_w = y0_w + fov_w + margin
        xm0 = x0_w - margin
        ym0 = y0_w - margin
        return [
            c for c in self._cells
            if c["bbox"][2] >= xm0 and c["bbox"][0] <= x1_w
            and c["bbox"][3] >= ym0 and c["bbox"][1] <= y1_w
        ]

    @staticmethod
    def _visible_edges(edges: list[tuple[np.ndarray, tuple[float, float, float, float]]],
                       x0_w: float, y0_w: float, fov_w: float, margin: float = 22.0) -> list[np.ndarray]:
        """Return shared wall polylines intersecting the current viewport using cached bboxes."""
        x1_w = x0_w + fov_w + margin
        y1_w = y0_w + fov_w + margin
        xm0 = x0_w - margin
        ym0 = y0_w - margin
        return [
            e for e, (bx0, by0, bx1, by1) in edges
            if bx1 >= xm0 and bx0 <= x1_w and by1 >= ym0 and by0 <= y1_w
        ]

    # ──────────────────────────────────────────────────────────────────
    # Viewport-Native Channel Renderers (Fast & High Optical Realism)
    # ──────────────────────────────────────────────────────────────────

    def _get_bf_static_base(self, x0_w: float, y0_w: float, fov_w: float, scale: float):
        """Cached static BF layers (walls, Layer-2 depth, textures, vignette) for ~6ms live frames."""
        h, w = self.viewport_height, self.viewport_width
        skey = (round(x0_w, 3), round(y0_w, 3), round(fov_w, 3), w, h, self.staining)
        cached = self._bf_static_cache
        if cached is not None and cached[0] == skey:
            return cached[1]

        s_eff = float(scale ** 0.55)
        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=120.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=200.0)
        tex_coarse = self._sample_tile(self._tile_coarse, x0_w, y0_w, scale, h, w, period_w=320.0)

        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)
        vis_edges = self._visible_edges(self._shared_edges, x0_w, y0_w, fov_w)

        # ── 1. Underlying out-of-focus tissue layer (Layer 2 translucent depth) ──
        l2_canvas = np.zeros((h, w), dtype=np.uint8)
        l2_edges = self._visible_edges(self._layer2_edges, x0_w, y0_w, fov_w, margin=40.0)
        if l2_edges:
            l2_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in l2_edges]
            cv2.polylines(l2_canvas, l2_polys, False, 210,
                          max(1, int(round(1.5 * scale))), cv2.LINE_AA, shift=_SHIFT)
        for nx2, ny2, nr2, nr2b, ang2 in self._layer2_nuclei:
            if x0_w - 30 <= nx2 <= x0_w + fov_w + 30 and y0_w - 30 <= ny2 <= y0_w + fov_w + 30:
                px = int(round((nx2 - x0_w) * scale * _SHIFT_MULT))
                py = int(round((ny2 - y0_w) * scale * _SHIFT_MULT))
                ax1 = max(2, int(round(nr2 * scale * _SHIFT_MULT)))
                ax2 = max(2, int(round(nr2b * scale * _SHIFT_MULT)))
                cv2.ellipse(l2_canvas, (px, py), (ax1, ax2), ang2, 0, 360,
                            165, -1, cv2.LINE_AA, shift=_SHIFT)
        l2_blur = fast_blur(l2_canvas.astype(np.float32) * (1.0 / 255.0), 5.6 * s_eff)

        # ── 2. Space-filling Layer-1 cell interiors & shared refractive walls ──
        interior_u8 = np.zeros((h, w), dtype=np.uint8)
        vac_tint_u8 = np.full((h, w), 128, dtype=np.uint8)
        inner_subpx_list = []

        cell_bins: dict[int, list[np.ndarray]] = {}
        for c in vis_cells:
            sp = self._to_subpx(c["inner_poly"], x0_w, y0_w, scale)
            inner_subpx_list.append(sp)
            b = int(np.clip(round(128.0 + c["vac_od_jitter"] * 1200.0), 64, 192))
            bq = (b // 8) * 8
            cell_bins.setdefault(bq, []).append(sp)

        if inner_subpx_list:
            cv2.fillPoly(interior_u8, inner_subpx_list, 255, cv2.LINE_AA, shift=_SHIFT)
            for bq, group in cell_bins.items():
                cv2.fillPoly(vac_tint_u8, group, bq, cv2.LINE_AA, shift=_SHIFT)

        interior_f = interior_u8.astype(np.float32) * (1.0 / 255.0)
        wall_band = 1.0 - interior_f

        dist_in = cv2.distanceTransform((interior_u8 > 127).astype(np.uint8), cv2.DIST_L2, 3)

        center_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_edges:
            edge_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in vis_edges]
            c_thick = max(1, int(round(0.13 * self.wall_thickness * scale)))
            cv2.polylines(center_u8, edge_polys, False, 255, c_thick, cv2.LINE_AA, shift=_SHIFT)
        center_f = fast_blur(center_u8.astype(np.float32) * (1.0 / 255.0), 0.48 * s_eff)

        wall_smooth = fast_blur(wall_band, 0.45 * s_eff)
        wall_wide = fast_blur(wall_band, 1.8 * s_eff)
        gx = cv2.Sobel(wall_smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(wall_smooth, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.clip(np.hypot(gx, gy) * 0.54, 0.0, 1.0)
        bevel = np.clip((gx * 0.62 + gy * 0.78) * 0.34, -0.24, 0.28)

        wall_mod = 1.0 + 0.16 * tex_med + 0.08 * tex_fine
        od_wall = (
            (0.62 * edge_mag + 0.24 * wall_smooth + 0.05 * wall_wide)
            * wall_mod
            * (1.0 - 0.72 * center_f)
        )

        inner_becke = np.exp(-((dist_in - 1.35 * s_eff) / max(0.75, 0.80 * s_eff)) ** 2) * interior_f
        refract_base = (
            1.0
            + 0.34 * center_f * (0.92 + 0.14 * tex_med)
            + 0.11 * inner_becke
            + bevel * (0.95 + 0.35 * wall_wide)
        )
        l2_gx = cv2.Sobel(l2_blur, cv2.CV_32F, 1, 0, ksize=3)
        l2_gy = cv2.Sobel(l2_blur, cv2.CV_32F, 0, 1, ksize=3)
        refract_base += np.clip((l2_gx * 0.6 + l2_gy * 0.8) * 0.32, -0.05, 0.05)

        vac_jitter = (vac_tint_u8.astype(np.float32) - 128.0) / 1350.0
        cyto_rim = np.exp(-dist_in / max(1.8, 3.2 * scale)) * interior_f
        od_base = (
            0.095
            + 0.19 * l2_blur
            + (vac_jitter + 0.020 * tex_coarse + 0.008 * tex_fine) * interior_f
            + 0.072 * cyto_rim * (1.0 + 0.22 * tex_med)
            + od_wall
        )

        if self.staining != "unstained":
            grad_rng = np.random.default_rng(self._seed + 77771)
            ga = float(grad_rng.uniform(0.0, 2.0 * np.pi))
            yy = (np.arange(h, dtype=np.float32) / h - 0.5)[:, None]
            xx = (np.arange(w, dtype=np.float32) / w - 0.5)[None, :]
            od_base += 0.050 * (xx * np.cos(ga) + yy * np.sin(ga))

        # Precompute turgid cytoplasmic strands & chromatin modulation
        strand_u8 = np.zeros((h, w), dtype=np.uint8)
        for c in vis_cells:
            for curve in c["strands"]:
                sp = self._to_subpx(curve, x0_w, y0_w, scale)
                cv2.polylines(strand_u8, [sp], False, 255, 1, cv2.LINE_AA, shift=_SHIFT)
        strand_f = fast_blur(strand_u8.astype(np.float32) * (1.0 / 255.0), 0.45 * s_eff) * interior_f
        strand_od = 0.105 * strand_f * (0.85 + 0.25 * tex_fine)
        strand_ref = 0.045 * strand_f

        chromatin = (1.0 + 0.22 * tex_fine + 0.14 * np.clip(tex_fine - 0.5, 0.0, 2.0)).astype(np.float32)
        vig = vignette_map((h, w), strength=0.19, center=(-0.07, -0.05), clip=(0.50, 1.06))

        # Precompute turgid nuclei OD (used directly when plasm <= 0.01)
        nuc_od_turgid = self._render_bf_nuclei_od(vis_cells, x0_w, y0_w, scale, h, w, s_eff, 0.0, chromatin, interior_f)

        payload = (
            vis_cells, interior_f, od_base, refract_base,
            strand_od, strand_ref, chromatin, vig, nuc_od_turgid,
        )
        self._bf_static_cache = (skey, payload)
        return payload

    def _render_bf_nuclei_od(
        self, vis_cells, x0_w: float, y0_w: float, scale: float,
        h: int, w: int, s_eff: float, plasm: float,
        chromatin: np.ndarray, interior_f: np.ndarray,
    ) -> np.ndarray:
        """Render translucent chromatin-textured oval peripheral nuclei OD."""
        nuc_body_u8 = np.zeros((h, w), dtype=np.uint8)
        nuc_rim_u8 = np.zeros((h, w), dtype=np.uint8)
        nucleolus_u8 = np.zeros((h, w), dtype=np.uint8)
        rim_w = max(1, int(round(0.75 * s_eff)))

        for c in vis_cells:
            nx, ny = c["nuc_x"], c["nuc_y"]
            if plasm > 0.01:
                p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
                nuc_shrink = 1.0 - 0.46 * p_loc
                nx = c["cx"] + (nx - c["cx"]) * nuc_shrink
                ny = c["cy"] + (ny - c["cy"]) * nuc_shrink
            px = int(round((nx - x0_w) * scale * _SHIFT_MULT))
            py = int(round((ny - y0_w) * scale * _SHIFT_MULT))
            ax1 = max(2, int(round(c["nuc_r"] * scale * _SHIFT_MULT)))
            ax2 = max(2, int(round(c["nuc_r2"] * scale * _SHIFT_MULT)))
            ang = c["nuc_angle"]

            cv2.ellipse(nuc_body_u8, (px, py), (ax1, ax2), ang, 0, 360,
                        195, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(nuc_body_u8, (px, py), (int(ax1 * 0.72), int(ax2 * 0.72)),
                        ang, 0, 360, 255, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(nuc_rim_u8, (px, py), (ax1, ax2), ang, 0, 360,
                        255, rim_w, cv2.LINE_AA, shift=_SHIFT)

            rad_a = np.radians(ang)
            ca, sa = float(np.cos(rad_a)), float(np.sin(rad_a))
            for n_ang, n_dist, n_rad in c["nucleoli"]:
                dx_loc = np.cos(n_ang) * n_dist * c["nuc_r"]
                dy_loc = np.sin(n_ang) * n_dist * c["nuc_r2"]
                lx = nx + dx_loc * ca - dy_loc * sa
                ly = ny + dx_loc * sa + dy_loc * ca
                lpx = int(round((lx - x0_w) * scale * _SHIFT_MULT))
                lpy = int(round((ly - y0_w) * scale * _SHIFT_MULT))
                lr = max(1, int(round(n_rad * c["nuc_r2"] * scale * _SHIFT_MULT)))
                cv2.circle(nucleolus_u8, (lpx, lpy), lr, 255, -1, cv2.LINE_AA, shift=_SHIFT)

        nuc_dome = fast_blur(nuc_body_u8.astype(np.float32) * (1.0 / 255.0), 0.75 * s_eff)
        nuc_rim = fast_blur(nuc_rim_u8.astype(np.float32) * (1.0 / 255.0), 0.50 * s_eff)
        nucleolus_f = fast_blur(nucleolus_u8.astype(np.float32) * (1.0 / 255.0), 0.45 * s_eff)
        return (0.42 * nuc_dome * chromatin + 0.24 * nuc_rim + 0.44 * nucleolus_f) * interior_f

    def _render_bf_viewport(self, x0_w: float, y0_w: float,
                            fov_w: float, scale: float) -> np.ndarray:
        """Render brightfield transmitted-light plant epidermis in BGR uint8."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.55)
        plasm = self._plasmolysis_level

        (
            vis_cells, interior_f, od_base, refract_base,
            strand_od, strand_ref, chromatin, vig, nuc_od_turgid,
        ) = self._get_bf_static_base(x0_w, y0_w, fov_w, scale)

        od = od_base.copy()
        refract_gain = refract_base.copy()

        if plasm > 0.01 and vis_cells:
            proto_u8 = np.zeros((h, w), dtype=np.uint8)
            proto_vac_u8 = np.zeros((h, w), dtype=np.uint8)
            proto_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            hech_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_thick = max(1, int(round(1.05 * s_eff)))

            for c in vis_cells:
                p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
                shrink = 1.0 - 0.42 * p_loc
                cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
                inner_p = c["inner_poly"]
                # Smooth concave-to-convex plasmolysis: gentle broad pinning near
                # plasmodesmata / Hechtian anchors (no jagged isolated spikes!)
                n_v = len(inner_p)
                pin = np.zeros(n_v, dtype=np.float32)
                n_h = max(3, int(round(p_loc * len(c["hechtian_targets"]))))
                pin_amp = 0.14 * p_loc * (1.0 - 0.65 * p_loc)
                for _tw, _fr, hi in c["hechtian_targets"][:n_h]:
                    if 0 <= hi < n_v:
                        pin[hi] = max(pin[hi], pin_amp)
                        pin[(hi - 1) % n_v] = max(pin[(hi - 1) % n_v], pin_amp * 0.55)
                        pin[(hi + 1) % n_v] = max(pin[(hi + 1) % n_v], pin_amp * 0.55)
                v_scale = shrink + pin
                p_shrunk = cent[None, :] + v_scale[:, None] * (inner_p - cent[None, :])
                p_smooth = _chaikin_closed(p_shrunk, iterations=2, ratio=0.25)
                p_sp = self._to_subpx(p_smooth, x0_w, y0_w, scale)
                cv2.fillPoly(proto_u8, [p_sp], 255, cv2.LINE_AA, shift=_SHIFT)
                cv2.polylines(proto_rim_u8, [p_sp], True, 255, rim_thick, cv2.LINE_AA, shift=_SHIFT)

                pv_sp = self._to_subpx(cent[None, :] + 0.80 * (p_smooth - cent[None, :]), x0_w, y0_w, scale)
                cv2.fillPoly(proto_vac_u8, [pv_sp], 255, cv2.LINE_AA, shift=_SHIFT)

                # Fine delicate Hechtian membrane tethers connecting retracted membrane to wall
                for target_w, frac, hi in c["hechtian_targets"][:n_h]:
                    loc_s = shrink + (pin[hi] if 0 <= hi < n_v else 0.0)
                    p0_w = cent + loc_s * (target_w - cent)
                    p1_w = p0_w + frac * (target_w - p0_w)
                    q0 = (int(round((p0_w[0] - x0_w) * scale * _SHIFT_MULT)),
                          int(round((p0_w[1] - y0_w) * scale * _SHIFT_MULT)))
                    q1 = (int(round((p1_w[0] - x0_w) * scale * _SHIFT_MULT)),
                          int(round((p1_w[1] - y0_w) * scale * _SHIFT_MULT)))
                    cv2.line(hech_u8, q0, q1, 255, 1, cv2.LINE_AA, shift=_SHIFT)

            proto_f = fast_blur(proto_u8.astype(np.float32) * (1.0 / 255.0), 0.65 * s_eff)
            proto_vac_f = fast_blur(proto_vac_u8.astype(np.float32) * (1.0 / 255.0), 0.90 * s_eff)
            periplasm_f = np.clip(interior_f - proto_f, 0.0, 1.0)
            rim_f = fast_blur(proto_rim_u8.astype(np.float32) * (1.0 / 255.0), 0.65 * s_eff)
            hech_f = (hech_u8.astype(np.float32) * (1.0 / 255.0)) * periplasm_f

            pgx = cv2.Sobel(proto_f, cv2.CV_32F, 1, 0, ksize=3)
            pgy = cv2.Sobel(proto_f, cv2.CV_32F, 0, 1, ksize=3)
            proto_bevel = np.clip((pgx * 0.62 + pgy * 0.78) * 0.28, -0.18, 0.20) * interior_f

            # Authentic optical contrast: clear hypertonic medium in periplasm,
            # slightly denser concentrated retracted protoplast with crisp Becke rim
            od += (
                0.04 * periplasm_f
                + 0.095 * proto_f * interior_f
                + 0.14 * np.clip(proto_f - proto_vac_f, 0.0, 1.0)
                + 0.24 * rim_f * interior_f
                + 0.18 * hech_f
            )
            refract_gain += 0.16 * rim_f * interior_f + proto_bevel + 0.05 * hech_f
            od += self._render_bf_nuclei_od(vis_cells, x0_w, y0_w, scale, h, w, s_eff, plasm, chromatin, interior_f)
        else:
            od += strand_od + nuc_od_turgid
            refract_gain += strand_ref

        # Continuous cytoplasmic streaming (cyclosis): translucent iodine-tinted refractive
        # cortical plastids / amyloplasts gliding smoothly inside the living cell
        if vis_cells:
            gran_opl_u8 = np.zeros((h, w), dtype=np.uint8)
            gran_core_u8 = np.zeros((h, w), dtype=np.uint8)
            t_st = float(self._stream_time)
            for c in vis_cells:
                ring = c["ring_pts"]
                ring_s = c["ring_s"]
                perim = c["perim_len"]
                if perim < 1e-3:
                    continue
                s_cur = np.mod(c["stream_s0"] + c["stream_speed"] * t_st, perim)
                idx_s = np.clip(np.searchsorted(ring_s, s_cur), 1, len(ring_s) - 1)
                sa = ring_s[idx_s - 1]
                sb = ring_s[idx_s]
                alpha = np.clip((s_cur - sa) / np.maximum(sb - sa, 1e-5), 0.0, 1.0)
                pt_b = (1.0 - alpha[:, None]) * ring[idx_s - 1] + alpha[:, None] * ring[idx_s]
                cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
                p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0)) if plasm > 0.01 else 0.0
                proto_shrink = 1.0 - 0.42 * p_loc
                inw = c["stream_inward"] * (1.0 - 0.30 * p_loc)
                pt_eff = cent[None, :] + (proto_shrink * (1.0 - inw))[:, None] * (pt_b - cent[None, :])

                px_a = (pt_eff[:, 0] - x0_w) * (scale * _SHIFT_MULT)
                py_a = (pt_eff[:, 1] - y0_w) * (scale * _SHIFT_MULT)
                rad_a = c["stream_rad"] * (scale * _SHIFT_MULT)
                od_a = c["stream_od"]

                vis_m = (
                    (pt_eff[:, 0] >= x0_w - 8) & (pt_eff[:, 0] <= x0_w + fov_w + 8)
                    & (pt_eff[:, 1] >= y0_w - 8) & (pt_eff[:, 1] <= y0_w + fov_w + 8)
                )
                for pxk, pyk, rk, odk in zip(px_a[vis_m], py_a[vis_m], rad_a[vis_m], od_a[vis_m]):
                    r_out = max(1, int(round(rk)))
                    r_in = max(1, int(round(rk * 0.48)))
                    val = int(np.clip(round(odk * 255.0), 100, 255))
                    cv2.circle(gran_opl_u8, (int(round(pxk)), int(round(pyk))), r_out, val, -1, cv2.LINE_AA, shift=_SHIFT)
                    cv2.circle(gran_core_u8, (int(round(pxk)), int(round(pyk))), r_in, val, -1, cv2.LINE_AA, shift=_SHIFT)

            if np.any(gran_opl_u8):
                g_opl = fast_blur(gran_opl_u8.astype(np.float32) * (1.0 / 255.0), 0.40 * s_eff) * interior_f
                g_core = fast_blur(gran_core_u8.astype(np.float32) * (1.0 / 255.0), 0.34 * s_eff) * interior_f
                ggx = cv2.Sobel(g_opl, cv2.CV_32F, 1, 0, ksize=3)
                ggy = cv2.Sobel(g_opl, cv2.CV_32F, 0, 1, ksize=3)
                g_bevel = np.clip((ggx * 0.62 + ggy * 0.78) * 0.22, -0.14, 0.14)
                # Iodine-stained amyloplasts/plastids: translucent warm amber-gold beads
                # (NOT bright chalk-white bubbles!)
                od += 0.52 * g_opl - 0.12 * g_core
                refract_gain += 0.05 * g_core + g_bevel

        # ── Fast Beer-Lambert LUT Spectral Transmission + Köhler Vignetting ──
        lut = self._beer_luts.get(self.staining, self._beer_luts["unstained"])
        if self.staining == "unstained":
            refract_gain = 1.0 + (refract_gain - 1.0) * 1.18

        idx = np.clip((od * ((_LUT_N - 1) / _OD_MAX)).astype(np.int32), 0, _LUT_N - 1)
        gain = refract_gain * vig
        bgr = lut[idx] * gain[:, :, None]
        return np.clip(bgr, 0.0, 255.0).astype(np.uint8)

    def _render_nuc_viewport(self, x0_w: float, y0_w: float,
                             fov_w: float, scale: float) -> np.ndarray:
        """Render DAPI nuclear epifluorescence (grayscale uint8 stacked to BGR)."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.50)
        plasm = self._plasmolysis_level

        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=105.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=180.0)
        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)

        # 1. Faint out-of-focus underlying nuclei (Layer 2 depth)
        l2_u8 = np.zeros((h, w), dtype=np.uint8)
        for nx2, ny2, nr2, nr2b, ang2 in self._layer2_nuclei:
            if x0_w - 30 <= nx2 <= x0_w + fov_w + 30 and y0_w - 30 <= ny2 <= y0_w + fov_w + 30:
                px = int(round((nx2 - x0_w) * scale * _SHIFT_MULT))
                py = int(round((ny2 - y0_w) * scale * _SHIFT_MULT))
                ax1 = max(2, int(round(nr2 * scale * _SHIFT_MULT)))
                ax2 = max(2, int(round(nr2b * scale * _SHIFT_MULT)))
                cv2.ellipse(l2_u8, (px, py), (ax1, ax2), ang2, 0, 360,
                            185, -1, cv2.LINE_AA, shift=_SHIFT)
        l2_sig = fast_blur(l2_u8.astype(np.float32) * (1.0 / 255.0), 6.2 * s_eff) * 32.0

        # 2. Layer-1 domed oval peripheral nuclei with smooth chromatin mottling & dark nucleoli
        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        lamina_u8 = np.zeros((h, w), dtype=np.uint8)
        void_u8 = np.zeros((h, w), dtype=np.uint8)
        lam_thick = max(1, int(round(0.75 * s_eff)))

        for c in vis_cells:
            nx, ny = c["nuc_x"], c["nuc_y"]
            if plasm > 0.01:
                nuc_shrink = 1.0 - 0.50 * plasm
                nx = c["cx"] + (nx - c["cx"]) * nuc_shrink
                ny = c["cy"] + (ny - c["cy"]) * nuc_shrink
            px = int(round((nx - x0_w) * scale * _SHIFT_MULT))
            py = int(round((ny - y0_w) * scale * _SHIFT_MULT))
            ax1 = max(2, int(round(c["nuc_r"] * scale * _SHIFT_MULT)))
            ax2 = max(2, int(round(c["nuc_r2"] * scale * _SHIFT_MULT)))
            ang = c["nuc_angle"]

            lv_hi = int(np.clip(round(192.0 * c["dapi_expr"]), 125, 248))
            lv_mid = int(round(lv_hi * 0.86))
            lv_out = int(round(lv_hi * 0.66))

            # Full 3D ovoid dome (preserves natural oval silhouette at 10x and 40x)
            cv2.ellipse(dome_u8, (px, py), (ax1, ax2), ang, 0, 360,
                        lv_out, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(dome_u8, (px, py), (int(ax1 * 0.82), int(ax2 * 0.82)),
                        ang, 0, 360, lv_mid, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(dome_u8, (px, py), (int(ax1 * 0.58), int(ax2 * 0.58)),
                        ang, 0, 360, lv_hi, -1, cv2.LINE_AA, shift=_SHIFT)

            # Subtle peripheral heterochromatin rim
            cv2.ellipse(lamina_u8, (px, py), (int(ax1 * 0.92), int(ax2 * 0.92)),
                        ang, 0, 360, int(lv_hi * 0.32), lam_thick, cv2.LINE_AA, shift=_SHIFT)

            # Dark nucleolus voids (DNA-poor nucleoli appear dark in real DAPI!)
            rad_a = np.radians(ang)
            ca, sa = float(np.cos(rad_a)), float(np.sin(rad_a))
            for n_ang, n_dist, n_rad in c["nucleoli"]:
                dx_loc = np.cos(n_ang) * n_dist * c["nuc_r"]
                dy_loc = np.sin(n_ang) * n_dist * c["nuc_r2"]
                lx = nx + dx_loc * ca - dy_loc * sa
                ly = ny + dx_loc * sa + dy_loc * ca
                lpx = int(round((lx - x0_w) * scale * _SHIFT_MULT))
                lpy = int(round((ly - y0_w) * scale * _SHIFT_MULT))
                lr = max(1, int(round(n_rad * 1.12 * c["nuc_r2"] * scale * _SHIFT_MULT)))
                cv2.circle(void_u8, (lpx, lpy), lr, 255, -1, cv2.LINE_AA, shift=_SHIFT)

        dome_f = fast_blur(dome_u8.astype(np.float32), 0.90 * s_eff)
        lamina_f = fast_blur(lamina_u8.astype(np.float32), 0.65 * s_eff)
        void_f = fast_blur(void_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s_eff)

        # Authentic smooth chromatin mottling (natural euchromatin + bright chromocenters)
        chromatin = np.clip(0.92 + 0.16 * tex_fine + 0.11 * tex_med + 0.10 * np.clip(tex_fine - 0.8, 0.0, 2.0), 0.65, 1.35)
        sig = (dome_f + 0.22 * lamina_f) * chromatin * (1.0 - 0.62 * void_f) + l2_sig

        # Widefield out-of-focus glow halo + off-center epi-illumination vignette
        s_glow = float(scale ** 0.35)
        sig = sig + 0.18 * fast_blur(sig, 8.5 * s_glow)
        sig *= vignette_map((h, w), strength=0.11, center=(0.06, -0.05), clip=(0.50, 1.06))

        gray = np.clip(sig, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _render_mem_viewport(self, x0_w: float, y0_w: float,
                             fov_w: float, scale: float) -> np.ndarray:
        """Render Calcofluor-White cellulosic cell wall epifluorescence."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.50)

        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=120.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=200.0)
        tex_coarse = self._sample_tile(self._tile_coarse, x0_w, y0_w, scale, h, w, period_w=340.0)

        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)
        vis_edges = self._visible_edges(self._shared_edges, x0_w, y0_w, fov_w)

        # 1. Faint out-of-focus underlying cell walls (Layer 2 depth)
        l2_u8 = np.zeros((h, w), dtype=np.uint8)
        l2_edges = self._visible_edges(self._layer2_edges, x0_w, y0_w, fov_w, margin=40.0)
        if l2_edges:
            l2_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in l2_edges]
            cv2.polylines(l2_u8, l2_polys, False, 195,
                          max(1, int(round(1.5 * scale))), cv2.LINE_AA, shift=_SHIFT)
        l2_sig = fast_blur(l2_u8.astype(np.float32) * (1.0 / 255.0), 5.6 * s_eff) * 28.0

        # 2. Continuous shared cellulosic wall network (ZERO gaps between cells)
        interior_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_cells:
            inner_polys = [self._to_subpx(c["inner_poly"], x0_w, y0_w, scale) for c in vis_cells]
            cv2.fillPoly(interior_u8, inner_polys, 255, cv2.LINE_AA, shift=_SHIFT)
        wall_band = 1.0 - interior_u8.astype(np.float32) * (1.0 / 255.0)

        core_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_edges:
            edge_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in vis_edges]
            core_thick = max(1, int(round(0.20 * self.wall_thickness * scale)))
            cv2.polylines(core_u8, edge_polys, False, 255, core_thick, cv2.LINE_AA, shift=_SHIFT)

        # Subtle natural optical brightening at 3-way tricellular junctions
        junc_u8 = np.zeros((h, w), dtype=np.uint8)
        j_rad = max(1, int(round(0.24 * self.wall_thickness * scale * _SHIFT_MULT)))
        seen_j: set[tuple[int, int]] = set()
        for c in vis_cells:
            for vx, vy in c["vertices"]:
                if x0_w - 10 <= vx <= x0_w + fov_w + 10 and y0_w - 10 <= vy <= y0_w + fov_w + 10:
                    key = (int(round(vx * 2)), int(round(vy * 2)))
                    if key in seen_j:
                        continue
                    seen_j.add(key)
                    px = int(round((vx - x0_w) * scale * _SHIFT_MULT))
                    py = int(round((vy - y0_w) * scale * _SHIFT_MULT))
                    cv2.circle(junc_u8, (px, py), j_rad, 255, -1, cv2.LINE_AA, shift=_SHIFT)

        wall_band_f = fast_blur(wall_band, 0.95 * s_eff)
        core_f = fast_blur(core_u8.astype(np.float32) * (1.0 / 255.0), 0.78 * s_eff)
        junc_f = fast_blur(junc_u8.astype(np.float32) * (1.0 / 255.0), 1.45 * s_eff)

        wall_tex = np.clip(0.84 + 0.18 * tex_coarse + 0.14 * tex_med + 0.08 * tex_fine, 0.52, 1.32)
        base_haze = 4.5 + 1.8 * tex_coarse
        sig = (
            base_haze
            + (125.0 * core_f + 78.0 * wall_band_f + 38.0 * junc_f) * wall_tex
            + l2_sig * 1.25
        )

        # Widefield out-of-focus haze + subtle off-center epi-illumination falloff
        s_glow = float(scale ** 0.35)
        sig = sig + 0.25 * fast_blur(sig, 9.5 * s_glow)
        sig *= vignette_map((h, w), strength=0.11, center=(0.05, 0.06), clip=(0.50, 1.06))

        gray = np.clip(sig, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # ──────────────────────────────────────────────────────────────────
    # Fast Dynamic sCMOS Sensor Noise (~1.5-2.5 ms/frame)
    # ──────────────────────────────────────────────────────────────────

    def _apply_sensor_noise(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Apply fast dynamic sCMOS shot+read noise and hot pixels on every snap."""
        h, w = viewport.shape[:2]
        inv_sqrt_exp = float(1.0 / np.sqrt(max(exposure / 50.0, 0.15)))

        if self.mode == 0:
            # Brightfield: add fast luminance shot+read noise in int16/uint8 via OpenCV
            # (avoids allocating a 3-channel float32 buffer on every live frame!)
            g = viewport[:, :, 1] if viewport.ndim == 3 else viewport
            sigma = (1.1 + 0.13 * np.sqrt(g.astype(np.float32))) * inv_sqrt_exp
            noise = np.rint(self._noise_rng.standard_normal((h, w), dtype=np.float32) * sigma).astype(np.int16)
            if viewport.ndim == 3:
                out = viewport.astype(np.int16)
                out += noise[:, :, None]
                return np.clip(out, 0, 255).astype(np.uint8)
            return np.clip(viewport.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Fluorescence (DAPI / Calcofluor-White): single-channel sCMOS shot+read noise
        f = viewport[:, :, 0].astype(np.float32) if viewport.ndim == 3 else viewport.astype(np.float32)
        read_std = 1.65 if self.mode == 1 else 1.75
        photon_k = 0.30
        offset = 4.5 if self.mode == 1 else 5.0

        # Deterministic camera hot pixels (dark current scales with exposure)
        idx, amp = hot_pixels((h, w), seed=self._seed + 202609 + h)
        f.reshape(-1)[idx] += amp * (exposure / 50.0) * 0.40
        f += offset

        noise = self._noise_rng.standard_normal((h, w), dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)) * inv_sqrt_exp)

        gray = np.clip(f, 0.0, 255.0).astype(np.uint8)
        if viewport.ndim == 3:
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return gray

    # ──────────────────────────────────────────────────────────────────
    # Modular Rig Optics Hooks (Transmitted Condenser & FPbase Spectral)
    # ──────────────────────────────────────────────────────────────────

    def _spectral_state_key(self) -> tuple:
        """Include plasmolysis state in spectral channel cache key."""
        return super()._spectral_state_key() + (round(self._plasmolysis_level, 4),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field for DAPI (1) or Calcofluor-White (2)."""
        img = self._render_for_mode(mode_id)
        if img.ndim == 3:
            return img[:, :, 0].astype(np.float32, copy=False)
        return img.astype(np.float32, copy=False)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space OpticalPathField with Beer-Lambert iodine/toluidine RGB
        absorption (for Brightfield) and physical unstained OPD & scatter of cellulose
        brick walls, shrinking plasmolyzed protoplasts, nuclei, and starch granules."""
        x0_w, y0_w, fov_w, scale = self._current_fov_window()
        h, w = self.viewport_height, self.viewport_width
        plasm = self._plasmolysis_level
        key = (
            round(x0_w, 3),
            round(y0_w, 3),
            round(fov_w, 3),
            w,
            h,
            round(plasm, 4),
            round(self._stream_time, 3),
            self.staining,
        )
        cached = self._tx_fields_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        # Colorimetric RGB optical absorption from Beer-Lambert stained viewport (BGR -> RGB).
        # Remove the legacy pre-baked vignette so TransmittedOpticsEngine applies Köhler
        # vignetting exactly once without dark corners.
        bgr = self._render_for_mode(0)
        if self.staining != "unstained":
            vig_legacy = vignette_map((h, w), strength=0.19, center=(-0.07, -0.05), clip=(0.50, 1.06))
            rgb = bgr[..., ::-1].astype(np.float32) / np.maximum(vig_legacy[:, :, None], np.float32(0.45))
            bg_ref = 254.0 if self.staining == "iodine" else 244.0
            rgb_absorb = rgb_to_beer_lambert_absorb(rgb, bg_ref)
        else:
            rgb_absorb = None

        s_eff = float(scale ** 0.55)
        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)
        vis_edges = self._visible_edges(self._shared_edges, x0_w, y0_w, fov_w)

        # 1. Thick cellulose brick walls + middle lamella
        interior_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_cells:
            inner_polys = [self._to_subpx(c["inner_poly"], x0_w, y0_w, scale) for c in vis_cells]
            cv2.fillPoly(interior_u8, inner_polys, 255, cv2.LINE_AA, shift=_SHIFT)
        interior_f = interior_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        wall_band = np.float32(1.0) - interior_f

        center_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_edges:
            edge_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in vis_edges]
            c_thick = max(1, int(round(0.16 * self.wall_thickness * scale)))
            cv2.polylines(center_u8, edge_polys, False, 255, c_thick, cv2.LINE_AA, shift=_SHIFT)
        center_f = fast_blur(center_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.50 * s_eff)
        wall_smooth = fast_blur(wall_band, 0.48 * s_eff)

        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=120.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=200.0)

        opd = (
            np.float32(1.08) * wall_smooth * (np.float32(1.0) + np.float32(0.12) * tex_med)
            + np.float32(0.32) * center_f
        )
        absorb = np.float32(0.16) * wall_smooth
        scatter = np.float32(0.55) * wall_smooth + np.float32(0.35) * center_f

        # 2. Shrinking plasmolyzed protoplasts & Hechtian strands (or turgid cytoplasmic strands)
        if plasm > 0.01 and vis_cells:
            shrink = 1.0 - 0.42 * plasm
            proto_u8 = np.zeros((h, w), dtype=np.uint8)
            proto_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            hech_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_thick = max(1, int(round(1.1 * s_eff)))
            for c in vis_cells:
                cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
                p_shrunk = cent + shrink * (c["inner_poly"] - cent)
                p_smooth = _chaikin_closed(p_shrunk, iterations=2, ratio=0.25)
                p_sp = self._to_subpx(p_smooth, x0_w, y0_w, scale)
                cv2.fillPoly(proto_u8, [p_sp], 255, cv2.LINE_AA, shift=_SHIFT)
                cv2.polylines(proto_rim_u8, [p_sp], True, 255, rim_thick, cv2.LINE_AA, shift=_SHIFT)
                n_h = max(3, int(round(plasm * len(c["hechtian_targets"]))))
                for target_w, frac, _hi in c["hechtian_targets"][:n_h]:
                    p0_w = cent + shrink * (target_w - cent)
                    p1_w = p0_w + frac * (target_w - p0_w)
                    q0 = (int(round((p0_w[0] - x0_w) * scale * _SHIFT_MULT)),
                          int(round((p0_w[1] - y0_w) * scale * _SHIFT_MULT)))
                    q1 = (int(round((p1_w[0] - x0_w) * scale * _SHIFT_MULT)),
                          int(round((p1_w[1] - y0_w) * scale * _SHIFT_MULT)))
                    cv2.line(hech_u8, q0, q1, 255, 1, cv2.LINE_AA, shift=_SHIFT)
            proto_f = fast_blur(proto_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.65 * s_eff) * interior_f
            rim_f = fast_blur(proto_rim_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.60 * s_eff) * interior_f
            hech_f = (hech_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * np.clip(interior_f - proto_f, 0.0, 1.0)
            opd += np.float32(0.38) * proto_f + np.float32(0.32) * rim_f + np.float32(0.22) * hech_f
            absorb += np.float32(0.08) * proto_f
            scatter += np.float32(0.60) * rim_f + np.float32(0.45) * hech_f
        elif vis_cells:
            strand_u8 = np.zeros((h, w), dtype=np.uint8)
            for c in vis_cells:
                for curve in c["strands"]:
                    sp = self._to_subpx(curve, x0_w, y0_w, scale)
                    cv2.polylines(strand_u8, [sp], False, 255, 1, cv2.LINE_AA, shift=_SHIFT)
            strand_f = fast_blur(strand_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.45 * s_eff) * interior_f
            opd += np.float32(0.18) * strand_f
            scatter += np.float32(0.28) * strand_f

        # 3. Peripheral starch granules / leucoplasts (high-RI beads)
        if plasm < 0.5 and vis_cells:
            gran_u8 = np.zeros((h, w), dtype=np.uint8)
            for c in vis_cells:
                for gx_w, gy_w, gr in c["granules"]:
                    if x0_w - 8 <= gx_w <= x0_w + fov_w + 8 and y0_w - 8 <= gy_w <= y0_w + fov_w + 8:
                        px = int(round((gx_w - x0_w) * scale * _SHIFT_MULT))
                        py = int(round((gy_w - y0_w) * scale * _SHIFT_MULT))
                        r_out = max(1, int(round(gr * scale * _SHIFT_MULT)))
                        cv2.circle(gran_u8, (px, py), r_out, 255, -1, cv2.LINE_AA, shift=_SHIFT)
            if np.any(gran_u8):
                gran_f = fast_blur(gran_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.36 * s_eff) * interior_f
                opd += np.float32(0.62) * gran_f
                absorb += np.float32(0.14) * gran_f
                scatter += np.float32(0.95) * gran_f

        # 4. Oval peripheral nuclei + dense nucleoli
        nuc_body_u8 = np.zeros((h, w), dtype=np.uint8)
        nuc_rim_u8 = np.zeros((h, w), dtype=np.uint8)
        nucleolus_u8 = np.zeros((h, w), dtype=np.uint8)
        rim_w = max(1, int(round(0.75 * s_eff)))
        for c in vis_cells:
            nx, ny = c["nuc_x"], c["nuc_y"]
            if plasm > 0.01:
                nuc_shrink = 1.0 - 0.50 * plasm
                nx = c["cx"] + (nx - c["cx"]) * nuc_shrink
                ny = c["cy"] + (ny - c["cy"]) * nuc_shrink
            px = int(round((nx - x0_w) * scale * _SHIFT_MULT))
            py = int(round((ny - y0_w) * scale * _SHIFT_MULT))
            ax1 = max(2, int(round(c["nuc_r"] * scale * _SHIFT_MULT)))
            ax2 = max(2, int(round(c["nuc_r2"] * scale * _SHIFT_MULT)))
            ang = c["nuc_angle"]
            cv2.ellipse(nuc_body_u8, (px, py), (ax1, ax2), ang, 0, 360, 195, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(nuc_body_u8, (px, py), (int(ax1 * 0.72), int(ax2 * 0.72)), ang, 0, 360, 255, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(nuc_rim_u8, (px, py), (ax1, ax2), ang, 0, 360, 255, rim_w, cv2.LINE_AA, shift=_SHIFT)
            rad_a = np.radians(ang)
            ca, sa = float(np.cos(rad_a)), float(np.sin(rad_a))
            for n_ang, n_dist, n_rad in c["nucleoli"]:
                dx_loc = np.cos(n_ang) * n_dist * c["nuc_r"]
                dy_loc = np.sin(n_ang) * n_dist * c["nuc_r2"]
                lx = nx + dx_loc * ca - dy_loc * sa
                ly = ny + dx_loc * sa + dy_loc * ca
                lpx = int(round((lx - x0_w) * scale * _SHIFT_MULT))
                lpy = int(round((ly - y0_w) * scale * _SHIFT_MULT))
                lr = max(1, int(round(n_rad * c["nuc_r2"] * scale * _SHIFT_MULT)))
                cv2.circle(nucleolus_u8, (lpx, lpy), lr, 255, -1, cv2.LINE_AA, shift=_SHIFT)

        nuc_dome = fast_blur(nuc_body_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.75 * s_eff) * interior_f
        nuc_rim = fast_blur(nuc_rim_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.50 * s_eff) * interior_f
        nucleolus_f = fast_blur(nucleolus_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.45 * s_eff) * interior_f

        opd += (
            np.float32(0.52) * nuc_dome * (np.float32(1.0) + np.float32(0.12) * tex_fine)
            + np.float32(0.24) * nuc_rim
            + np.float32(0.42) * nucleolus_f
        )
        absorb += np.float32(0.12) * nuc_dome + np.float32(0.18) * nucleolus_f
        scatter += np.float32(0.22) * nuc_rim + np.float32(0.40) * nucleolus_f

        field = OpticalPathField(
            opd=np.clip(opd, 0.0, 1.75).astype(np.float32),
            absorb=np.clip(absorb, 0.0, 0.48).astype(np.float32),
            scatter=np.clip(scatter, 0.0, 1.5).astype(np.float32),
            rgb_absorb=rgb_absorb,
            scale=float(scale),
        )
        self._tx_fields_cache = (key, field)
        return field

    # ──────────────────────────────────────────────────────────────────
    # SimBase Template Overrides
    # ──────────────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render clean viewport-space BGR frame for the active channel (cached)."""
        if mode in self._extra_channels:
            self._direct_viewport_flag = False
            extra = self._extra_channels[mode].get("image")
            if extra is not None:
                if extra.ndim == 2:
                    return cv2.cvtColor(extra, cv2.COLOR_GRAY2BGR)
                return extra

        x0_w, y0_w, fov_w, scale = self._current_fov_window()
        cache_key = (
            int(mode),
            round(x0_w, 3),
            round(y0_w, 3),
            round(fov_w, 3),
            self.viewport_width,
            self.viewport_height,
            round(self._plasmolysis_level, 4),
            round(self._stream_time, 3) if mode == 0 else 0.0,
            self.staining,
        )
        cached = self._viewport_cache.get(cache_key)
        if cached is not None:
            self._direct_viewport_flag = True
            return cached

        if mode == 1:
            img = self._render_nuc_viewport(x0_w, y0_w, fov_w, scale)
        elif mode == 2:
            img = self._render_mem_viewport(x0_w, y0_w, fov_w, scale)
        else:
            img = self._render_bf_viewport(x0_w, y0_w, fov_w, scale)

        if len(self._viewport_cache) >= 16:
            self._viewport_cache.pop(next(iter(self._viewport_cache)))
        self._viewport_cache[cache_key] = img
        self._direct_viewport_flag = True
        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Bypass full-world cropping when _render_for_mode already rendered viewport."""
        if (self._direct_viewport_flag
                and full.shape[0] == self.viewport_height
                and full.shape[1] == self.viewport_width):
            return full
        return super()._crop_fov(full)

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Run SimBase OpticalPipeline (PSF/AO/STED/bleach) + fast sCMOS sensor noise."""
        viewport = super()._apply_pipeline(viewport, exposure)
        return self._apply_sensor_noise(viewport, exposure)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Preserve BGR so iodine amber / toluidine violet tints survive the pipeline."""
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    # ──────────────────────────────────────────────────────────────────
    # Plasmolysis Physics, Lifecycle & Ground Truth API
    # ──────────────────────────────────────────────────────────────────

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
        """Advance cytoplasmic streaming (cyclosis) and plasmolysis/deplasmolysis."""
        self._accumulate_z_drift(dt)

        # Continuous cortical cyclosis slows smoothly under hypertonic stress
        self._stream_time += float(dt) * (1.0 - 0.55 * self._plasmolysis_level)
        plasm_changed = False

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
            plasm_changed = True

        if plasm_changed:
            self._viewport_cache.clear()
            self._tx_fields_cache = None
        elif abs(float(dt)) > 1e-6:
            # Only BF (mode 0) changes with streaming; keep DAPI/CFW cached!
            self._viewport_cache = {k: v for k, v in self._viewport_cache.items() if k[0] != 0}
            self._tx_fields_cache = None

    def update(self, dt: float = 0.016):
        pass

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(self._seed)
            self._noise_rng = np.random.default_rng(self._seed + 5555)
            self._tile_fine = make_periodic_tile(self._TILE_SIZE, sigma_px=1.35, seed=self._seed + 4101)
            self._tile_med = make_periodic_tile(self._TILE_SIZE, sigma_px=3.6, seed=self._seed + 4102)
            self._tile_coarse = make_periodic_tile(self._TILE_SIZE, sigma_px=11.0, seed=self._seed + 4103)
            self._plasmolysis_level = 0.0
            self._plasmolysis_target = 0.0
            self._stream_time = 0.0
            self._generate_cells()

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        obj = self.current_objectiv
        fov = self._FOV_MAP.get(obj, self.width)

        cx = int(self.camera_offset[0]) + self.viewport_width // 2
        cy = int(self.camera_offset[1]) + self.viewport_height // 2
        half = fov // 2
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(self.width, x0 + fov)
        y1 = min(self.height, y0 + fov)

        visible_cells = [
            i for i, cell in enumerate(self._cells)
            if x0 <= cell["cx"] <= x1 and y0 <= cell["cy"] <= y1
        ]

        lengths = [self._cells[i]["length"] for i in visible_cells]
        widths = [self._cells[i]["width"] for i in visible_cells]

        return {
            "n_cells_total": self.n_cells,
            "n_cells_visible": len(visible_cells),
            "mean_cell_length": float(np.mean(lengths)) if lengths else 0.0,
            "mean_cell_width": float(np.mean(widths)) if widths else 0.0,
            "wall_thickness": self.wall_thickness,
            "staining": self.staining,
            "tissue_angle": self._tissue_angle,
            "plasmolysis_level": round(self._plasmolysis_level, 3),
            "cell_positions": [
                {
                    "x": self._cells[i]["cx"],
                    "y": self._cells[i]["cy"],
                    "nuc_x": self._cells[i]["nuc_x"],
                    "nuc_y": self._cells[i]["nuc_y"],
                    "length": self._cells[i]["length"],
                    "width": self._cells[i]["width"],
                }
                for i in visible_cells
            ],
        }

    def add_channel(self, channel_id, name, filter_label, led_label, image=None):
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
