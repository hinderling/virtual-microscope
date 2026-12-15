"""Fast, photorealistic phase-contrast and fluorescence renderer for vertex-based cells.

Draws visible cells directly into camera pixels using vectorized periodic
Catmull-Rom contour interpolation, 3D optical thickness domes, phase-contrast
halos derived from thickness gradients, textured nuclei with nucleoli, and
realistic plasma-membrane + Golgi/vesicle fluorescence.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import cv2
import numpy as np

from .cell import CellBase
from .cycle import CellCycleNormal
from .chromatin import (
    draw_condensed_chromatin,
    draw_condensed_chromatin_equator,
    draw_condensed_chromatin_polar,
)
from .apoptosis import draw_apoptosis_phase

# Contour upsampling resolution (number of polygon points per cell)
_SMOOTH_PTS = 72

# 3D thickness dome layers: outline scaled toward nucleus -> thickness level
_T_SCALES = (1.0, 0.74, 0.52, 0.34)
_T_LEVELS = (0.22, 0.50, 0.78, 1.00)

_EXPR_MAX = 1.65        # max expression factor encoded into [0, 255] uint8 paint
_TEX_SIZE = 256         # periodic Fourier-filtered texture tile size (px at 1x)

_W_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur of a float32 2D image; constant cost for large sigma.

    For large kernels (sigma >= 4 px), downsamples by a power-of-two factor
    using INTER_AREA, blurs at reduced resolution, and upsamples back.
    """
    if sigma <= 0.25:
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


def _interp_matrix(nv: int, npts: int) -> np.ndarray:
    """(nv, npts) periodic Catmull-Rom interpolation weight matrix.

    Maps ``nv`` equally spaced vertex radii to ``npts`` smooth C1-continuous
    radii via a single matrix multiply ``r @ W``.
    """
    key = (nv, npts)
    W = _W_CACHE.get(key)
    if W is None:
        t = np.arange(npts, dtype=np.float64) * nv / npts
        i0 = np.floor(t).astype(int) % nv
        u = t - np.floor(t)
        u2 = u * u
        u3 = u2 * u
        W = np.zeros((nv, npts), dtype=np.float64)
        cols = np.arange(npts)
        W[(i0 - 1) % nv, cols] += -0.5 * u + u2 - 0.5 * u3
        W[i0, cols] += 1.0 - 2.5 * u2 + 1.5 * u3
        W[(i0 + 1) % nv, cols] += 0.5 * u + 2.0 * u2 - 1.5 * u3
        W[(i0 + 2) % nv, cols] += -0.5 * u2 + 0.5 * u3
        _W_CACHE[key] = W
    return W


def _scaled_polys(pts: np.ndarray, anchors: np.ndarray, s: float) -> List[np.ndarray]:
    """Scale ``(n, k, 2)`` outlines by ``s`` toward per-cell ``anchors`` -> int32 list."""
    if s == 1.0:
        return list(np.rint(pts).astype(np.int32))
    a = anchors[:, None, :]
    return list(np.rint(a + s * (pts - a)).astype(np.int32))


def _fill_polys_union(canvas: np.ndarray, polys: List[np.ndarray], val: int) -> None:
    """Fill polygons individually so overlapping regions form a clean union.

    Passing multiple overlapping polygons to a single ``cv2.fillPoly`` call
    triggers OpenCV's even-odd rule, which punches holes (0) in overlaps.
    """
    for poly in polys:
        cv2.fillPoly(canvas, [poly], val, lineType=cv2.LINE_AA)


def _paint_values(canvas: np.ndarray, polys: List[np.ndarray],
                  values: np.ndarray, bins: int = 32) -> None:
    """Fill each polygon with its own scalar value in [0, 1] on a uint8 canvas.

    Draws each polygon individually so overlapping cells never punch even-odd holes.
    """
    if not polys:
        return
    q = np.clip(np.rint(np.asarray(values, dtype=np.float64) * bins), 0, bins).astype(int)
    for poly, k in zip(polys, q):
        if k == 0:
            continue
        cv2.fillPoly(canvas, [poly], int(round(k * 255 / bins)), lineType=cv2.LINE_AA)


def _make_periodic_tile(size: int, sigma_px: float, seed: int) -> np.ndarray:
    """Create a zero-mean, unit-variance periodic Gaussian-filtered noise tile."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(size)
    g = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    tile = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * g))
    tile = (tile - tile.mean()) / max(float(tile.std()), 1e-6)
    return tile.astype(np.float32)


class _CellLook:
    """Deterministic per-cell visual traits (organic shape, expression, nucleoli, Golgi).

    Lazily attached to each cell object so appearance stays rock-steady across
    frames while giving every cell realistic biological individuality.
    """

    __slots__ = (
        "expr",
        "nucleoli",
        "tex_off",
        "golgi_dir",
        "golgi_dist",
        "shape_mod",
        "nuc_mod",
        "nuc_scale",
        "nuc_off",
    )

    def __init__(self, seed: int, nv: int = 24):
        rng = np.random.RandomState((int(seed) * 7919 + 104729) % (2 ** 31))

        # Per-channel lognormal expression variation (kept in a segmentable band)
        self.expr = {
            1: float(np.clip(np.exp(rng.normal(0.0, 0.24)), 0.65, 1.48)),  # DAPI / H2B
            2: float(np.clip(np.exp(rng.normal(0.0, 0.28)), 0.55, 1.58)),  # Membrane
        }

        # Organic adherent-cell contour modulation (low-order Fourier harmonics)
        # Prevents cells from appearing as identical stamped circles at t=0.
        ang = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
        major = rng.uniform(0.0, 2.0 * np.pi)
        a2 = rng.uniform(0.08, 0.20)
        a3 = rng.uniform(0.05, 0.13)
        a4 = rng.uniform(0.02, 0.065)
        a5 = rng.uniform(0.01, 0.035)
        mod = (
            1.0
            + a2 * np.cos(2.0 * (ang - major))
            + a3 * np.cos(3.0 * ang + rng.uniform(0.0, 2.0 * np.pi))
            + a4 * np.cos(4.0 * ang + rng.uniform(0.0, 2.0 * np.pi))
            + a5 * np.cos(5.0 * ang + rng.uniform(0.0, 2.0 * np.pi))
        )
        mod = np.clip(mod, 0.72, 1.34)
        mod /= np.sqrt(np.mean(mod * mod))  # preserve cell area
        self.shape_mod = mod.astype(np.float64)

        # Nucleus contour: smoother oval loosely aligned with cell body
        nuc_major = major + rng.uniform(-0.35, 0.35)
        na2 = rng.uniform(0.05, 0.15)
        na3 = rng.uniform(0.01, 0.035)
        nmod = (
            1.0
            + na2 * np.cos(2.0 * (ang - nuc_major))
            + na3 * np.cos(3.0 * ang + rng.uniform(0.0, 2.0 * np.pi))
        )
        nmod /= np.sqrt(np.mean(nmod * nmod))
        self.nuc_mod = nmod.astype(np.float64)
        self.nuc_scale = float(rng.uniform(0.42, 0.50))

        # Slight eccentric placement of nucleus within the cell body
        off_ang = rng.uniform(0.0, 2.0 * np.pi)
        off_mag = rng.uniform(0.03, 0.10)
        self.nuc_off = np.array(
            [np.cos(off_ang) * off_mag, np.sin(off_ang) * off_mag], dtype=np.float64
        )

        # 1 to 3 dark nucleoli inside the nucleus: (angle, dist_frac, rad_frac)
        k = int(rng.randint(1, 4))
        self.nucleoli = [
            (
                float(rng.uniform(0.0, 2.0 * np.pi)),
                float(rng.uniform(0.22, 0.52)),
                float(rng.uniform(0.15, 0.24)),
            )
            for _ in range(k)
        ]

        # Texture tile anchor offset (fraction of tile)
        self.tex_off = rng.uniform(0.0, 1.0, size=2)

        # Perinuclear Golgi complex direction and offset (in base_r units)
        g_ang = major + rng.uniform(-0.8, 0.8)
        self.golgi_dir = np.array([np.cos(g_ang), np.sin(g_ang)], dtype=np.float64)
        self.golgi_dist = float(rng.uniform(0.32, 0.48))


class CellCycleRenderer:
    """Fast, photorealistic OpenCV renderer for scattered and cycling vertex cells."""

    # Phase-contrast optical model (gray levels before camera exposure scaling)
    PHASE_BG = 152.0            # neutral mid-gray substrate (headroom to 255 for halos)
    PHASE_THICK = 28.0          # cytoplasmic optical path darkening at full thickness
    PHASE_NUC_LIGHT = 15.0      # nucleus reads slightly lighter than thick cytoplasm
    PHASE_NUCLEOLUS = 22.0      # dark phase-dense nucleoli
    PHASE_GRANULE = 24.0        # perinuclear organelles / granules
    PHASE_NUC_RIM = 12.0        # subtle dark nuclear envelope contrast ring
    PHASE_HALO = 275.0          # bright positive phase halo on thickness gradient
    PHASE_INNER_EDGE = 6.0      # subtle dark inner edge inside bright halo
    HALO_SIGMA = 1.65           # halo spatial width (px at 10x)

    # Fluorescence optical model (gray levels before camera exposure scaling)
    FLUO_BG = 6.0               # camera baseline / autofluorescence floor
    H2B_LEVEL = 188.0           # DAPI / H2B nuclear signal at expression 1.0
    MEMBRANE_LEVEL = 172.0      # membrane signal at expression 1.0
    RIM_WIDTH_PX = 2.0          # plasma membrane rim thickness (px)

    def __init__(self, width: int = 512, height: int = 512):
        self.width = width
        self.height = height
        self.contrast = 0.55
        self.brightness = 0.78
        self.margins = 100

        self.dof_map = {10: 6.0, 20: 3.0, 40: 1.5}
        self.objective = 10
        self.dof = self.dof_map[self.objective]

        # Visual Limits
        self.max_blur_radius = 25
        self.min_opacity = 0.2

        # Crop dimension according to objective
        self.crop_dim = 512
        # Master X-shape for mitotic chromosomes
        self.master_shape = np.array(
            [[-1.25, -5], [0, -1.25], [1.25, -5], [1.25, 5], [0, 1.25], [-1.25, 5]],
            dtype=np.float32,
        )

        # Pre-allocated scratch buffers (avoids per-frame allocation overhead)
        self._cell_buf = np.zeros((height, width, 3), dtype=np.uint8)
        self._u8_a = np.zeros((height, width), dtype=np.uint8)
        self._u8_b = np.zeros((height, width), dtype=np.uint8)
        self._u8_c = np.zeros((height, width), dtype=np.uint8)
        self._u8_d = np.zeros((height, width), dtype=np.uint8)
        self._u8_e = np.zeros((height, width), dtype=np.uint8)
        self._f32_gran = np.zeros((height, width), dtype=np.float32)
        self._f32_acc = np.zeros((height, width), dtype=np.float32)

        # Precomputed periodic Fourier-filtered texture tiles
        tile_fine = _make_periodic_tile(_TEX_SIZE, sigma_px=0.9, seed=4242)
        tile_coarse = _make_periodic_tile(_TEX_SIZE, sigma_px=3.0, seed=9187)
        self._tile_fine = tile_fine
        # Pre-blended multi-scale tiles (1 lookup per frame instead of 2)
        self._tile_nuc = (0.78 * tile_fine + 0.50 * tile_coarse).astype(np.float32)
        self._tile_substrate = _make_periodic_tile(_TEX_SIZE, sigma_px=12.0, seed=1337)

        # Precomputed unit circle for contour upsampling
        ang = np.arange(_SMOOTH_PTS, dtype=np.float64) * (2.0 * np.pi / _SMOOTH_PTS)
        self._cos_f = np.cos(ang)
        self._sin_f = np.sin(ang)

        # Cached world-anchored phase substrate (includes pre-blurred debris + halo)
        self._substrate_cache_key: Tuple[int, int] | None = None
        self._substrate_cache: np.ndarray | None = None

    # ── Static per-cell appearance ──────────────────────────────────────

    @staticmethod
    def _get_look(cell: CellBase) -> _CellLook:
        lk = getattr(cell, "_render_look", None)
        if lk is None:
            raw_seed = int(getattr(cell, "seed", 0))
            r_tag = int(round(float(getattr(cell, "base_r", 20.0)) * 1000.0))
            lk = _CellLook(raw_seed * 31 + r_tag, nv=len(cell.r))
            cell._render_look = lk
        return lk

    # ── Public rendering entry points ───────────────────────────────────

    def render_cells(
        self,
        cells: List[CellBase],
        mode: int = 0,
        camera_offset: Tuple[float, float] = (0, 0),
        focal_plane: float = 0.0,
        world_size: Tuple[float, float] | None = None,
    ) -> np.ndarray:
        """Render scattered cells to a uint8 (H, W) sensor image."""
        # Fast-path native-resolution polarized fibroblast renderer for optogenetic cells
        if cells and all(hasattr(c, "build_fibroblast_geometry") for c in cells):
            scale = float(self.objective) / 10.0
            self.crop_dim = max(4, int(512 * (10.0 / self.objective)))
            if mode == 1:
                return self._render_fibroblast_nuclei(
                    cells, camera_offset, focal_plane, world_size=world_size, scale=scale
                )
            if mode == 2:
                return self._render_fibroblast_membrane(
                    cells, camera_offset, focal_plane, world_size=world_size, scale=scale
                )
            return self._render_fibroblast_phase(
                cells, camera_offset, focal_plane, world_size=world_size, scale=scale
            )

        visible_cells = self._get_visible_cells(cells, camera_offset)

        if mode == 1:
            img = self._render_nuclei(visible_cells, camera_offset, focal_plane)
        elif mode == 2:
            img = self._render_membrane(visible_cells, camera_offset, focal_plane)
        else:
            img = self._render_phase_contrast(visible_cells, camera_offset, focal_plane)

        img = self._crop_and_rescale(img)
        return img

    def render_cell_cycle(
        self,
        cells: Sequence[CellCycleNormal],
        mode: int = 0,
        camera_offset: Tuple[float, float] = (0, 0),
        focal_plane: float = 0.0,
    ) -> np.ndarray:
        """Render cycling/apoptotic cells to a uint8 (H, W) sensor image."""
        visible_cells = self._get_visible_cells(cells, camera_offset)

        alive = [c for c in visible_cells if not getattr(c, "is_dying", False)]
        dying = [c for c in visible_cells if getattr(c, "is_dying", False)]

        if mode == 1:
            img = self._render_cell_cycle_nuclei(alive, camera_offset, focal_plane)
        elif mode == 2:
            img = self._render_membrane(alive, camera_offset, focal_plane, ignore_fluor_flag=True)
        else:
            img = self._render_cell_cycle_phase(alive, camera_offset, focal_plane)

        if dying:
            img = self._composite_apoptotic_cells(img, dying, mode, camera_offset, focal_plane)

        img = self._crop_and_rescale(img)
        return img

    # ── Geometry & Texture helpers ──────────────────────────────────────

    def _get_visible_cells(
        self,
        cells: Sequence[CellBase | CellCycleNormal],
        camera_offset: Tuple[float, float],
    ) -> List[CellBase | CellCycleNormal]:
        """Filter cells visible in or near the current viewport."""
        margin = self.margins
        vx, vy = float(camera_offset[0]), float(camera_offset[1])
        x_hi = vx + self.width + margin
        y_hi = vy + self.height + margin
        x_lo = vx - margin
        y_lo = vy - margin

        return [
            cell
            for cell in cells
            if (x_lo <= cell.center[0] <= x_hi and y_lo <= cell.center[1] <= y_hi)
        ]

    def _build_geometry(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[_CellLook]]:
        """Vectorized smooth body + nucleus outlines for all cells at once."""
        n = len(cells)
        ox, oy = float(camera_offset[0]), float(camera_offset[1])
        looks = [self._get_look(c) for c in cells]

        centers = np.empty((n, 2), dtype=np.float64)
        base = np.empty(n, dtype=np.float64)
        vel = np.empty((n, 2), dtype=np.float64)
        nv = len(cells[0].r)
        r_raw = np.empty((n, nv), dtype=np.float64)
        shape_mod = np.empty((n, nv), dtype=np.float64)
        nuc_mod = np.empty((n, nv), dtype=np.float64)
        nuc_scale = np.empty(n, dtype=np.float64)
        nuc_off = np.empty((n, 2), dtype=np.float64)

        for i, (c, lk) in enumerate(zip(cells, looks)):
            centers[i, 0] = c.center[0] - ox
            centers[i, 1] = c.center[1] - oy
            base[i] = float(c.base_r)
            vel[i, 0] = c.vel[0]
            vel[i, 1] = c.vel[1]
            r_raw[i] = c.r
            if len(lk.shape_mod) == nv:
                shape_mod[i] = lk.shape_mod
                nuc_mod[i] = lk.nuc_mod
            else:
                shape_mod[i] = 1.0
                nuc_mod[i] = 1.0
            nuc_scale[i] = lk.nuc_scale
            nuc_off[i] = lk.nuc_off

        r_body = r_raw * shape_mod
        W = _interp_matrix(nv, _SMOOTH_PTS)
        rb = np.maximum(r_body @ W, 1.0)

        bodies = np.empty((n, _SMOOTH_PTS, 2), dtype=np.float64)
        bodies[..., 0] = centers[:, :1] + rb * self._cos_f
        bodies[..., 1] = centers[:, 1:] + rb * self._sin_f

        # Subtle biological nuclear eccentricity + slight lag behind migration direction
        speed = np.hypot(vel[:, 0], vel[:, 1])
        lag = 0.06 * base * np.minimum(1.0, speed / 15.0)
        safe_spd = np.maximum(speed, 1e-9)
        lag_vec = np.where(
            speed[:, None] > 0.5,
            (vel / safe_spd[:, None]) * lag[:, None],
            0.0,
        )
        ncent = centers + nuc_off * base[:, None] - lag_vec

        r_nuc = (base * nuc_scale)[:, None] * nuc_mod
        r_nuc = np.minimum(r_nuc, 0.78 * r_body)
        rn = np.maximum(r_nuc @ W, 1.0)

        nuclei = np.empty((n, _SMOOTH_PTS, 2), dtype=np.float64)
        nuclei[..., 0] = ncent[:, :1] + rn * self._cos_f
        nuclei[..., 1] = ncent[:, 1:] + rn * self._sin_f

        return bodies, nuclei, centers, ncent, r_nuc.mean(axis=1), looks

    def _sample_texture(
        self,
        tile: np.ndarray,
        outlines: np.ndarray,
        anchors: np.ndarray,
        looks: List[_CellLook],
    ) -> np.ndarray:
        """Paste periodic texture tile rigidly anchored to each cell's bounding box."""
        h, w = self.height, self.width
        tex = np.zeros((h, w), dtype=np.float32)
        n = tile.shape[0]
        for pts, anchor, lk in zip(outlines, anchors, looks):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            ox = int(lk.tex_off[0] * n)
            oy = int(lk.tex_off[1] * n)
            ix = (np.arange(x0, x1) - int(round(anchor[0])) + ox) % n
            iy = (np.arange(y0, y1) - int(round(anchor[1])) + oy) % n
            tex[y0:y1, x0:x1] = tile[iy[:, None], ix[None, :]]
        return tex

    def _nucleus_dome(
        self,
        nuclei: np.ndarray,
        ncent: np.ndarray,
        nuc_polys: List[np.ndarray],
        values: np.ndarray | None = None,
    ) -> np.ndarray:
        """Lens-shaped soft nuclear intensity dome (fast uniform path when values is None)."""
        canvas = self._u8_a
        canvas.fill(0)
        inner = _scaled_polys(nuclei, ncent, 0.58)
        if values is None:
            _fill_polys_union(canvas, nuc_polys, 184)
            _fill_polys_union(canvas, inner, 255)
        else:
            _paint_values(canvas, nuc_polys, 0.72 * values)
            _paint_values(canvas, inner, values)
        return _fast_blur(canvas.astype(np.float32) * (1.0 / 255.0), 0.95)

    def _nucleoli_field(
        self,
        looks: List[_CellLook],
        ncent: np.ndarray,
        nrad: np.ndarray,
    ) -> np.ndarray:
        """Soft mask of 1–3 nucleoli per cell."""
        canvas = self._u8_b
        canvas.fill(0)
        for lk, anchor, nr in zip(looks, ncent, nrad):
            for ang, dist, rad in lk.nucleoli:
                rpx = rad * nr
                if rpx < 0.75:
                    continue
                cx = anchor[0] + np.cos(ang) * dist * nr
                cy = anchor[1] + np.sin(ang) * dist * nr
                cv2.circle(
                    canvas,
                    (int(round(cx * 4.0)), int(round(cy * 4.0))),
                    max(1, int(round(rpx * 4.0))),
                    255,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        return _fast_blur(canvas.astype(np.float32) * (1.0 / 255.0), 0.40)

    def _thickness_field(
        self,
        bodies: np.ndarray,
        ncent: np.ndarray,
        body_polys: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fast 3D optical thickness dome T (0 at substrate, ~1 over nucleus) and mask."""
        canvas = self._u8_a
        canvas.fill(0)
        for s_, lv in zip(_T_SCALES, _T_LEVELS):
            polys = body_polys if s_ == 1.0 else _scaled_polys(bodies, ncent, s_)
            _fill_polys_union(canvas, polys, int(round(lv * 255)))
        mask = self._u8_b
        mask.fill(0)
        _fill_polys_union(mask, body_polys, 255)
        dome = _fast_blur(canvas.astype(np.float32) * (1.0 / 255.0), 2.2)
        mask_f = mask.astype(np.float32) * (1.0 / 255.0)
        return dome * mask_f, mask_f

    def _group_by_focus(
        self,
        cells: Sequence[CellBase],
        focal_plane: float,
    ) -> List[Tuple[int, float, List[CellBase]]]:
        """Bucket cells by quantized (kernel_size, opacity) for fast batched defocus."""
        buckets: Dict[Tuple[int, float], List[CellBase]] = {}
        for c in cells:
            ks, op = self._compute_blur_and_opacity(c.z_position, focal_plane)
            key = (ks, round(op, 2))
            buckets.setdefault(key, []).append(c)
        return [(ks, op, grp) for (ks, op), grp in buckets.items()]

    # ── World-anchored phase-contrast substrate + debris ────────────────

    def _phase_substrate(self, camera_offset: Tuple[float, float]) -> np.ndarray:
        """Return cached float32 phase-contrast substrate with faint coverslip debris."""
        ox = int(round(camera_offset[0]))
        oy = int(round(camera_offset[1]))
        key = (ox, oy)
        if self._substrate_cache_key == key and self._substrate_cache is not None:
            return self._substrate_cache

        h, w = self.height, self.width
        n = self._tile_substrate.shape[0]
        ix = (np.arange(w) + ox) % n
        iy = (np.arange(h) + oy) % n
        # Very subtle coverslip variation (~±0.8 gray levels — smooth, never blotchy)
        bg = np.full((h, w), self.PHASE_BG, dtype=np.float32)
        bg += self._tile_substrate[iy[:, None], ix[None, :]] * 0.75

        # Sparse, subtle world-anchored microscopic debris specks
        tile_sz = 256
        gx0 = (ox - 12) // tile_sz
        gx1 = (ox + w + 12) // tile_sz
        gy0 = (oy - 12) // tile_sz
        gy1 = (oy + h + 12) // tile_sz
        dbr = self._u8_c
        dbr.fill(0)
        has_debris = False
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                tile_seed = ((gx * 73856093) ^ (gy * 19349663) ^ 0x5A17) & 0x7FFFFFFF
                rng = np.random.RandomState(tile_seed)
                n_specks = int(rng.randint(1, 3))
                for _ in range(n_specks):
                    wx = gx * tile_sz + rng.uniform(0.0, tile_sz)
                    wy = gy * tile_sz + rng.uniform(0.0, tile_sz)
                    rad = rng.uniform(0.65, 1.35)
                    px = wx - ox
                    py = wy - oy
                    if -4.0 < px < w + 4.0 and -4.0 < py < h + 4.0:
                        cv2.circle(
                            dbr,
                            (int(round(px * 4.0)), int(round(py * 4.0))),
                            max(1, int(round(rad * 4.0))),
                            int(rng.randint(110, 210)),
                            -1,
                            lineType=cv2.LINE_AA,
                            shift=2,
                        )
                        has_debris = True

        if has_debris:
            d = _fast_blur(dbr.astype(np.float32) * (1.0 / 255.0), 0.50)
            extra_d = 0.45 * d
            d_halo = _fast_blur(extra_d, self.HALO_SIGMA) - extra_d
            bg += -16.0 * d + self.PHASE_HALO * 0.55 * np.clip(d_halo, 0.0, None)

        self._substrate_cache_key = key
        self._substrate_cache = bg
        return bg

    # ── Mode 0: Photorealistic Phase-Contrast ───────────────────────────

    def _render_phase_contrast(
        self,
        visible_cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
    ) -> np.ndarray:
        img = self._phase_substrate(camera_offset).copy()
        if not visible_cells:
            return np.clip(img, 0, 255).astype(np.uint8)

        for ks, op, group in self._group_by_focus(visible_cells, focal_plane):
            delta = self._phase_delta_for_group(group, camera_offset)
            if ks > 0:
                delta = _fast_blur(delta, ks / 3.0)
            img += delta * op

        return np.clip(img, 0, 255).astype(np.uint8)

    def _phase_delta_for_group(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
    ) -> np.ndarray:
        """Compute signed phase-contrast modulation relative to neutral gray substrate."""
        bodies, nuclei, centers, ncent, nrad, looks = self._build_geometry(cells, camera_offset)
        body_polys = _scaled_polys(bodies, ncent, 1.0)
        nuc_polys = _scaled_polys(nuclei, ncent, 1.0)

        T, mask_f = self._thickness_field(bodies, ncent, body_polys)
        nm = np.minimum(self._nucleus_dome(nuclei, ncent, nuc_polys, values=None), 1.0)
        ncl = self._nucleoli_field(looks, ncent, nrad)
        tex = self._sample_texture(self._tile_fine, bodies, centers, looks)

        # Perinuclear cytoplasmic granules (dark organelles clustered around nucleus)
        granules = np.clip(tex - 0.85, 0.0, None) * (T * T) * (1.0 - 0.85 * nm)
        # Subtle cytoplasmic texture across cell body
        cyto_grain = tex * 2.2 * T
        # Delicate dark nuclear envelope ring
        nuc_rim = np.clip(_fast_blur(nm, 1.1) - nm, 0.0, None) * 4.0

        # Natural bright phase halo emerging from optical thickness gradient
        extra = 0.45 * mask_f + 0.60 * T
        halo = _fast_blur(extra, self.HALO_SIGMA) - extra

        delta = (
            -self.PHASE_THICK * T
            + self.PHASE_NUC_LIGHT * nm
            - self.PHASE_NUCLEOLUS * ncl
            - self.PHASE_GRANULE * granules
            - self.PHASE_NUC_RIM * nuc_rim
            - cyto_grain
            + self.PHASE_HALO * np.clip(halo, 0.0, None)
            - self.PHASE_INNER_EDGE * np.clip(-halo, 0.0, None)
        )
        return delta

    # ── Mode 1: DAPI / H2B Nuclear Fluorescence ─────────────────────────

    def _render_nuclei(
        self,
        visible_cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
    ) -> np.ndarray:
        h, w = self.height, self.width
        img = np.full((h, w), self.FLUO_BG, dtype=np.float32)

        labeled = [c for c in visible_cells if getattr(c, "nucleus_fluorescence", 0.0) > 0.0]
        if not labeled:
            return img.astype(np.uint8)

        for ks, op, group in self._group_by_focus(labeled, focal_plane):
            bodies, nuclei, centers, ncent, nrad, looks = self._build_geometry(group, camera_offset)
            nuc_polys = _scaled_polys(nuclei, ncent, 1.0)
            vals = np.array(
                [float(c.nucleus_fluorescence) * lk.expr[1] for c, lk in zip(group, looks)],
                dtype=np.float64,
            )
            nd = self._nucleus_dome(nuclei, ncent, nuc_polys, vals / _EXPR_MAX) * _EXPR_MAX
            ncl = self._nucleoli_field(looks, ncent, nrad)
            tex = self._sample_texture(self._tile_nuc, nuclei, ncent, looks)

            # Domed chromatin texture with heterochromatin foci + dark nucleolar voids
            chromatin = np.clip(1.0 + 0.14 * tex + 0.10 * np.clip(tex - 1.15, 0.0, None), 0.55, 1.55)
            sig = self.H2B_LEVEL * nd * (1.0 - 0.50 * ncl) * chromatin
            # Subtle widefield out-of-focus nuclear haze
            sig += 0.11 * _fast_blur(sig, 5.5)

            if ks > 0:
                sig = _fast_blur(sig, ks * 0.6)
            img += sig * op

        return np.clip(img, 0, 255).astype(np.uint8)

    # ── Mode 2: Plasma Membrane + Golgi/Vesicle Fluorescence ────────────

    def _render_membrane(
        self,
        visible_cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
        ignore_fluor_flag: bool = False,
    ) -> np.ndarray:
        h, w = self.height, self.width
        img = np.full((h, w), self.FLUO_BG, dtype=np.float32)

        if ignore_fluor_flag:
            labeled = list(visible_cells)
        else:
            labeled = [c for c in visible_cells if np.any(c.membrane_fluorescence > 0.0)]
        if not labeled:
            return img.astype(np.uint8)

        for ks, op, group in self._group_by_focus(labeled, focal_plane):
            bodies, nuclei, centers, ncent, nrad, looks = self._build_geometry(group, camera_offset)
            body_polys = _scaled_polys(bodies, ncent, 1.0)
            nuc_polys = _scaled_polys(nuclei, ncent, 1.0)

            if ignore_fluor_flag:
                fluor_scale = np.ones(len(group), dtype=np.float64)
            else:
                fluor_scale = np.array(
                    [float(np.mean(c.membrane_fluorescence)) for c in group],
                    dtype=np.float64,
                )
            e_norm = (fluor_scale * np.array([lk.expr[2] for lk in looks])) / _EXPR_MAX

            # 1) Dim continuous dorsal/ventral plasma membrane sheet
            fill = self._u8_a
            fill.fill(0)
            _paint_values(fill, body_polys, e_norm)
            fill_f = fill.astype(np.float32) * (_EXPR_MAX / 255.0)

            # 2) Brighter plasma membrane rim / ruffles
            rim = self._u8_b
            rim.fill(0)
            q = np.clip(np.rint(e_norm * 32.0), 0, 32).astype(int)
            thick = max(1, int(round(self.RIM_WIDTH_PX)))
            for k in np.unique(q):
                if k == 0:
                    continue
                grp_polys = [body_polys[i] for i in np.flatnonzero(q == k)]
                cv2.polylines(
                    rim,
                    grp_polys,
                    True,
                    int(round(k * 255 / 32)),
                    thick,
                    lineType=cv2.LINE_AA,
                )
            rim_f = _fast_blur(rim.astype(np.float32) * (1.0 / 255.0), 0.75) * _EXPR_MAX

            # 3) Perinuclear Golgi / recycling endosome cluster
            golgi = self._u8_c
            golgi.fill(0)
            for c, lk, anchor, ev in zip(group, looks, ncent, e_norm):
                val = int(np.clip(round(ev * 255.0), 0, 255))
                if val == 0:
                    continue
                spd = float(np.hypot(c.vel[0], c.vel[1]))
                gdir = (c.vel / spd) if spd > 1.0 else lk.golgi_dir
                d = lk.golgi_dist * float(c.base_r)
                gx = anchor[0] + d * gdir[0]
                gy = anchor[1] + d * gdir[1]
                gr = max(1.5, 0.22 * float(c.base_r))
                cv2.circle(
                    golgi,
                    (int(round(gx * 4.0)), int(round(gy * 4.0))),
                    int(round(gr * 4.0)),
                    val,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
            golgi_f = _fast_blur(golgi.astype(np.float32) * (1.0 / 255.0), 1.0) * _EXPR_MAX

            # 4) Subtle nuclear footprint darkening + punctate vesicles
            nm = np.minimum(self._nucleus_dome(nuclei, ncent, nuc_polys, values=None), 1.0)
            tex = self._sample_texture(self._tile_fine, bodies, centers, looks)

            sheet = fill_f * (0.24 + 0.03 * tex) * (1.0 - 0.22 * nm)
            vesicles = np.clip(tex - 1.55, 0.0, None) * fill_f
            golgi_sig = 0.28 * golgi_f * np.clip(1.0 + 0.45 * tex, 0.3, 2.2)

            sig = self.MEMBRANE_LEVEL * (
                sheet
                + 0.36 * rim_f * np.clip(1.0 + 0.12 * tex, 0.8, 1.3)
                + golgi_sig
                + 0.40 * vesicles
            )
            sig += 0.09 * _fast_blur(sig, 5.0)

            if ks > 0:
                sig = _fast_blur(sig, ks * 0.55)
            img += sig * op

        return np.clip(img, 0, 255).astype(np.uint8)

    # ── Polarized Migrating Fibroblast Renderer (Optogenetic Backend) ───

    def _collect_fibroblast_instances(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        world_size: Tuple[float, float] | None,
        scale: float,
        mode: int = 0,
    ) -> List[Tuple[CellBase, _CellLook, Dict[str, object]]]:
        """Collect visible fibroblast geometry dicts, including periodic boundary ghosts."""
        ox, oy = float(camera_offset[0]), float(camera_offset[1])
        vcx, vcy = self.width * 0.5, self.height * 0.5
        cam_cx = ox + vcx
        cam_cy = oy + vcy
        half_w = (self.width * 0.5) / max(scale, 1e-6)
        half_h = (self.height * 0.5) / max(scale, 1e-6)
        pad = 60.0  # covers stretched tail / lamellipodium crossing viewport edges

        x_lo = cam_cx - half_w - pad
        x_hi = cam_cx + half_w + pad
        y_lo = cam_cy - half_h - pad
        y_hi = cam_cy + half_h + pad

        shifts: List[Tuple[float, float]] = [(0.0, 0.0)]
        if world_size is not None:
            ww, wh = float(world_size[0]), float(world_size[1])
            if ww > 0 and wh > 0:
                shifts = [
                    (sx, sy)
                    for sx in (-ww, 0.0, ww)
                    for sy in (-wh, 0.0, wh)
                ]

        instances: List[Tuple[CellBase, _CellLook, Dict[str, object]]] = []
        vcenter = (vcx, vcy)
        for c in cells:
            cx0, cy0 = float(c.center[0]), float(c.center[1])
            lk = self._get_look(c)
            for sx, sy in shifts:
                wx = cx0 + sx
                wy = cy0 + sy
                if x_lo <= wx <= x_hi and y_lo <= wy <= y_hi:
                    geom = c.build_fibroblast_geometry(  # type: ignore[attr-defined]
                        camera_offset=camera_offset,
                        scale=scale,
                        viewport_center=vcenter,
                        world_shift=(sx, sy),
                        mode=mode,
                    )
                    instances.append((c, lk, geom))
        return instances

    def _phase_substrate_scaled(
        self, camera_offset: Tuple[float, float], scale: float
    ) -> np.ndarray:
        """Return world-anchored phase substrate at native objective scale."""
        if abs(scale - 1.0) < 1e-3:
            return self._phase_substrate(camera_offset)
        base_bg = self._phase_substrate(camera_offset)
        h, w = self.height, self.width
        crop = max(4, int(round(w / scale)))
        half = crop // 2
        my, mx = h // 2, w // 2
        sub = base_bg[my - half : my + half, mx - half : mx + half]
        return cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)

    def _render_fibroblast_phase(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
        world_size: Tuple[float, float] | None = None,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Photorealistic phase-contrast rendering of polarized migrating fibroblasts."""
        img = self._phase_substrate_scaled(camera_offset, scale).copy()
        if not cells:
            return np.clip(img, 0, 255).astype(np.uint8)

        for ks, op, group in self._group_by_focus(cells, focal_plane):
            insts = self._collect_fibroblast_instances(group, camera_offset, world_size, scale, mode=0)
            if not insts:
                continue
            delta = self._fibroblast_phase_delta(insts, scale)
            if ks > 0:
                delta = _fast_blur(delta, (ks / 3.0) * max(1.0, scale * 0.7))
            img += delta * op

        return np.clip(img, 0, 255).astype(np.uint8)

    def _fibroblast_phase_delta(
        self,
        insts: List[Tuple[CellBase, _CellLook, Dict[str, object]]],
        scale: float,
    ) -> np.ndarray:
        """Compute realistic phase-contrast modulation for polarized fibroblasts.

        Physical Zernike phase-contrast model:
          - Smooth continuous 3D optical thickness T from thick perinuclear dome
            and concave flanks/tail tapering gently into the thin translucent
            fan lamellipodium (zero sharp internal white seam!)
          - Outer positive phase halo concentrated along thick concave flanks,
            elongated spindle bodies, and contracted tails — virtually absent on
            the thin flat leading lamellipodium edge
          - Delicate phase-dark ruffling leading rim, faint retrograde waves,
            and subtle radial actin micro-ribs inside the translucent fan
          - Crisp axis-aligned ovoid nuclei with dark nuclear envelope & 1-2
            prominent dark nucleoli
          - Vectorized pinpoint perinuclear dark organelles & bright refractile
            lipid/secretory vesicles
          - Ultra-fine curved trailing retraction fibers
        """
        h, w = self.height, self.width
        body_polys: List[np.ndarray] = []
        soma_polys: List[np.ndarray] = []
        dome_polys: List[np.ndarray] = []
        dome_inner_polys: List[np.ndarray] = []
        nuc_polys: List[np.ndarray] = []
        nuc_inner_polys: List[np.ndarray] = []
        lam_arcs: List[Tuple[np.ndarray, float]] = []
        ruf_arcs: List[Tuple[np.ndarray, float]] = []
        outlines_arr: List[np.ndarray] = []
        anchors_arr: List[np.ndarray] = []
        looks: List[_CellLook] = []

        gran_chunks: List[np.ndarray] = []

        for _c, lk, g in insts:
            b_pts = g["body"]
            body_polys.append(np.rint(b_pts).astype(np.int32))
            soma_polys.append(np.rint(g["soma"]).astype(np.int32))
            d_pts = g["dome"]
            nc = g["ncent"]
            dome_polys.append(np.rint(d_pts).astype(np.int32))
            dome_inner_polys.append(np.rint(nc + 0.60 * (d_pts - nc)).astype(np.int32))
            n_pts = g["nucleus"]
            nuc_polys.append(np.rint(n_pts).astype(np.int32))
            nuc_inner_polys.append(np.rint(nc + 0.56 * (n_pts - nc)).astype(np.int32))
            for seg_pts, seg_w in g["lam_arcs"]:
                lam_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            for seg_pts, seg_w in g["ruffle_arcs"]:
                ruf_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            outlines_arr.append(b_pts)
            anchors_arr.append(nc)
            looks.append(lk)
            gran_chunks.append(g["granules"])

        s_blur = max(1.0, scale * 0.78)

        # 1) Union footprint mask + smooth additive-saturated 3D optical thickness T
        #    Draw each polygon individually so overlapping cells NEVER trigger
        #    OpenCV's even-odd hole inversion, and accumulate per-cell coverage
        #    in small ROIs so overlapping cells physically combine optical depth.
        body_u8 = self._u8_a
        body_u8.fill(0)
        body_acc = self._f32_acc
        body_acc.fill(0.0)
        for poly in body_polys:
            cv2.fillPoly(body_u8, [poly], 255, lineType=cv2.LINE_AA)
            x0 = max(0, int(poly[:, 0].min()) - 1)
            y0 = max(0, int(poly[:, 1].min()) - 1)
            x1 = min(w, int(poly[:, 0].max()) + 2)
            y1 = min(h, int(poly[:, 1].max()) + 2)
            if x1 > x0 and y1 > y0:
                roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.fillPoly(roi, [poly - np.array([x0, y0], dtype=np.int32)], 255, lineType=cv2.LINE_AA)
                body_acc[y0:y1, x0:x1] += roi.astype(np.float32) * (1.0 / 255.0)
        body_f = body_u8.astype(np.float32) * (1.0 / 255.0)

        soma_u8 = self._u8_b
        soma_u8.fill(0)
        _fill_polys_union(soma_u8, soma_polys, 255)
        # Smoothly feather soma into thin protruded lamellipodium (zero internal white seam)
        soma_soft = _fast_blur(soma_u8.astype(np.float32) * (1.0 / 255.0), 2.9 * s_blur)

        dome_u8 = self._u8_c
        dome_u8.fill(0)
        _fill_polys_union(dome_u8, dome_polys, 175)
        _fill_polys_union(dome_u8, dome_inner_polys, 255)
        dome_soft = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 2.6 * s_blur)

        # Continuous combined physical thickness field across all cells:
        # ~0.14 on thin lamellipodium, ~0.58 on soma/flanks/tail, ~0.98 over dome,
        # and smoothly slightly denser where two cells overlap.
        overlap_f = _fast_blur(np.clip(body_acc - 1.0, 0.0, 2.0), 1.0 * s_blur) * body_f
        T = np.minimum(1.26, body_f * (0.14 + 0.44 * soma_soft + 0.40 * dome_soft) + 0.22 * overlap_f)

        # 2) True outer Zernike phase halo derived from the COMBINED thickness field
        #    (wraps cleanly around union of touching cells, zero halo inside overlaps!)
        halo_sig = self.HALO_SIGMA * max(1.0, scale ** 0.65)
        halo_raw = _fast_blur(T, halo_sig) - T
        outer_mask = np.clip(1.0 - 0.96 * body_f, 0.0, 1.0)
        outer_halo = np.clip(halo_raw, 0.0, None) * outer_mask
        inner_shade = np.clip(-halo_raw, 0.0, None) * body_f

        # 3) Delicate phase-dark leading ruffling edge + retrograde waves + subtle radial ribs
        #    (strictly weighted by local lamellipodial / PA-Rac1 activation!)
        lam_u8 = self._u8_d
        lam_u8.fill(0)
        th_lam = max(1, int(round(1.05 * scale)))
        for seg_pts, seg_w in lam_arcs:
            val = int(np.clip(round(seg_w * 255.0), 40, 255))
            cv2.polylines(lam_u8, [seg_pts], False, val, th_lam, lineType=cv2.LINE_AA)
        lam_rim = _fast_blur(lam_u8.astype(np.float32) * (1.0 / 255.0), 0.50 * s_blur)

        ruf_u8 = self._u8_e
        ruf_u8.fill(0)
        th_ruf = max(1, int(round(1.0 * scale)))
        for seg_pts, seg_w in ruf_arcs:
            val = int(np.clip(round(seg_w * 210.0), 45, 220))
            cv2.polylines(ruf_u8, [seg_pts], False, val, th_ruf, lineType=cv2.LINE_AA)
        for _c, _lk, g in insts:
            for p0, p1 in g["radial_ribs"]:
                cv2.line(
                    ruf_u8,
                    (int(round(p0[0] * 4.0)), int(round(p0[1] * 4.0))),
                    (int(round(p1[0] * 4.0)), int(round(p1[1] * 4.0))),
                    135,
                    max(1, int(round(0.85 * scale))),
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        lam_detail = (
            _fast_blur(ruf_u8.astype(np.float32) * (1.0 / 255.0), 0.80 * s_blur)
            * body_f
            * np.clip(1.0 - 0.78 * soma_soft, 0.0, 1.0)
        )

        # 4) Crisp axis-aligned ovoid nucleus + dark nuclear envelope + smooth round dark nucleoli
        nuc_u8 = self._u8_d
        nuc_u8.fill(0)
        _fill_polys_union(nuc_u8, nuc_polys, 188)
        _fill_polys_union(nuc_u8, nuc_inner_polys, 255)
        nm = np.minimum(_fast_blur(nuc_u8.astype(np.float32) * (1.0 / 255.0), 0.75 * s_blur), 1.0) * body_f
        nuc_rim = np.clip(_fast_blur(nm, 0.95 * s_blur) - nm, 0.0, None) * 4.6 * body_f

        ncl_u8 = self._u8_e
        ncl_u8.fill(0)
        for _c, _lk, g in insts:
            for nx, ny, nrad in g["nucleoli"]:
                if nrad < 0.65:
                    continue
                # Use cv2.ellipse with float-rounded axes + gentle Gaussian blur for perfectly round nucleoli
                r_sub = max(3, int(round(nrad * 4.0)))
                cv2.ellipse(
                    ncl_u8,
                    (int(round(nx * 4.0)), int(round(ny * 4.0))),
                    (r_sub, r_sub),
                    0.0,
                    0.0,
                    360.0,
                    255,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        ncl = _fast_blur(ncl_u8.astype(np.float32) * (1.0 / 255.0), 0.62 * max(1.0, scale * 0.65))

        # 5) Vectorized pinpoint perinuclear organelles (dark granules + bright refractile vesicles)
        gran_buf = self._f32_gran
        gran_buf.fill(0.0)
        if gran_chunks:
            all_g = np.vstack(gran_chunks)
            ix = np.rint(all_g[:, 0]).astype(np.int32)
            iy = np.rint(all_g[:, 1]).astype(np.int32)
            valid = (ix >= 1) & (ix < w - 1) & (iy >= 1) & (iy < h - 1)
            ix = ix[valid]
            iy = iy[valid]
            pol = all_g[valid, 2].astype(np.float32)
            gran_buf[iy, ix] = pol
            if scale >= 1.5:
                gran_buf[iy, ix + 1] += 0.55 * pol
                gran_buf[iy + 1, ix] += 0.55 * pol
                gran_buf[iy + 1, ix + 1] += 0.35 * pol
            gran_field = _fast_blur(gran_buf, 0.42 * max(1.0, scale * 0.65))
        else:
            gran_field = gran_buf
        peri_mask = body_f * np.clip(1.0 - 0.92 * nm, 0.0, 1.0)

        # 6) Ultra-fine curved trailing retraction fibers & delicate lateral filopodia
        fib_u8 = self._u8_d
        fib_u8.fill(0)
        for _c, _lk, g in insts:
            for pts, alpha in g["retract_fibers"]:
                val = int(np.clip(round(alpha * 215.0), 25, 225))
                ip = np.rint(pts * 4.0).astype(np.int32)
                cv2.polylines(fib_u8, [ip], False, val, 1, lineType=cv2.LINE_AA, shift=2)
        fibers = _fast_blur(fib_u8.astype(np.float32) * (1.0 / 255.0), 0.32) * outer_mask

        # 7) Fine cytoplasmic texture anchored to each cell
        tex = self._sample_texture(
            self._tile_fine,
            np.asarray(outlines_arr, dtype=np.float64),
            np.asarray(anchors_arr, dtype=np.float64),
            looks,
        )

        # In-place accumulation of optical phase components (fewer temporary buffers)
        delta = -11.5 * body_f * (1.0 - 0.50 * soma_soft)
        delta -= 33.5 * T
        delta += 22.0 * nm
        delta -= 42.0 * ncl
        delta -= 18.5 * nuc_rim
        delta -= 14.5 * lam_rim
        delta -= 6.5 * lam_detail
        delta -= 34.0 * np.clip(-gran_field, 0.0, 1.2) * peri_mask
        delta += 36.0 * np.clip(gran_field, 0.0, 1.2) * peri_mask
        delta -= 18.0 * np.clip(tex - 0.88, 0.0, None) * (T * T) * peri_mask
        delta -= tex * (2.5 * T + 1.0 * body_f)
        delta -= 12.5 * fibers
        delta += 305.0 * outer_halo
        delta -= 11.0 * inner_shade
        return delta

    def _render_fibroblast_nuclei(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
        world_size: Tuple[float, float] | None = None,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Co-registered DAPI nuclear chromatin fluorescence aligned with fibroblast polarity."""
        h, w = self.height, self.width
        img = np.full((h, w), self.FLUO_BG, dtype=np.float32)

        labeled = [c for c in cells if getattr(c, "nucleus_fluorescence", 0.0) > 0.0]
        if not labeled:
            return img.astype(np.uint8)

        for ks, op, group in self._group_by_focus(labeled, focal_plane):
            insts = self._collect_fibroblast_instances(group, camera_offset, world_size, scale, mode=1)
            if not insts:
                continue

            nuc_polys: List[np.ndarray] = []
            nuc_inner: List[np.ndarray] = []
            nuc_outlines: List[np.ndarray] = []
            ncents: List[np.ndarray] = []
            looks: List[_CellLook] = []
            vals: List[float] = []

            for c, lk, g in insts:
                n_pts = g["nucleus"]
                nc = g["ncent"]
                nuc_polys.append(np.rint(n_pts).astype(np.int32))
                nuc_inner.append(np.rint(nc + 0.56 * (n_pts - nc)).astype(np.int32))
                nuc_outlines.append(n_pts)
                ncents.append(nc)
                looks.append(lk)
                vals.append(float(c.nucleus_fluorescence) * lk.expr[1])

            v_arr = np.asarray(vals, dtype=np.float64) / _EXPR_MAX
            canvas = self._u8_a
            canvas.fill(0)
            _paint_values(canvas, nuc_polys, 0.72 * v_arr)
            _paint_values(canvas, nuc_inner, v_arr)
            nd = _fast_blur(canvas.astype(np.float32) * (1.0 / 255.0), 0.90 * max(1.0, scale * 0.7)) * _EXPR_MAX

            ncl_u8 = self._u8_b
            ncl_u8.fill(0)
            for _c, _lk, g in insts:
                for nx, ny, nrad in g["nucleoli"]:
                    if nrad < 0.65:
                        continue
                    cv2.circle(
                        ncl_u8,
                        (int(round(nx * 4.0)), int(round(ny * 4.0))),
                        max(1, int(round(nrad * 4.0))),
                        255,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )
            ncl = _fast_blur(ncl_u8.astype(np.float32) * (1.0 / 255.0), 0.40 * max(1.0, scale * 0.6))

            tex = self._sample_texture(
                self._tile_nuc,
                np.asarray(nuc_outlines, dtype=np.float64),
                np.asarray(ncents, dtype=np.float64),
                looks,
            )
            chromatin = np.clip(1.0 + 0.15 * tex + 0.11 * np.clip(tex - 1.15, 0.0, None), 0.55, 1.55)
            sig = self.H2B_LEVEL * nd * (1.0 - 0.52 * ncl) * chromatin
            sig += 0.11 * _fast_blur(sig, 5.5 * max(1.0, scale * 0.7))

            if ks > 0:
                sig = _fast_blur(sig, ks * 0.6 * max(1.0, scale * 0.7))
            img += sig * op

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_fibroblast_membrane(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
        world_size: Tuple[float, float] | None = None,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Co-registered membrane / cortical actin fluorescence with feathered ruffling leading edges."""
        h, w = self.height, self.width
        img = np.full((h, w), self.FLUO_BG, dtype=np.float32)

        labeled = [c for c in cells if np.any(c.membrane_fluorescence > 0.0)]
        if not labeled:
            return img.astype(np.uint8)

        for ks, op, group in self._group_by_focus(labeled, focal_plane):
            insts = self._collect_fibroblast_instances(group, camera_offset, world_size, scale, mode=2)
            if not insts:
                continue

            body_polys: List[np.ndarray] = []
            nuc_polys: List[np.ndarray] = []
            nuc_inner: List[np.ndarray] = []
            outlines: List[np.ndarray] = []
            ncents: List[np.ndarray] = []
            looks: List[_CellLook] = []
            e_norms: List[float] = []

            for c, lk, g in insts:
                body_polys.append(np.rint(g["body"]).astype(np.int32))
                n_pts = g["nucleus"]
                nc = g["ncent"]
                nuc_polys.append(np.rint(n_pts).astype(np.int32))
                nuc_inner.append(np.rint(nc + 0.56 * (n_pts - nc)).astype(np.int32))
                outlines.append(g["body"])
                ncents.append(nc)
                looks.append(lk)
                fl = float(np.mean(c.membrane_fluorescence))
                e_norms.append((fl * lk.expr[2]) / _EXPR_MAX)

            e_arr = np.asarray(e_norms, dtype=np.float64)
            s_blur = max(1.0, scale * 0.75)

            # 1) Dim continuous dorsal/ventral plasma membrane sheet
            fill = self._u8_a
            fill.fill(0)
            _paint_values(fill, body_polys, e_arr)
            fill_f = fill.astype(np.float32) * (_EXPR_MAX / 255.0)
            body_mask = (fill > 0).astype(np.float32)

            # 2) Subtle cortical plasma-membrane rim around full perimeter
            rim = self._u8_b
            rim.fill(0)
            q = np.clip(np.rint(e_arr * 32.0), 0, 32).astype(int)
            thick_rim = max(1, int(round(1.35 * scale)))
            for k in np.unique(q):
                if k == 0:
                    continue
                grp_polys = [body_polys[i] for i in np.flatnonzero(q == k)]
                cv2.polylines(rim, grp_polys, True, int(round(k * 255 / 32)), thick_rim, lineType=cv2.LINE_AA)
            rim_f = _fast_blur(rim.astype(np.float32) * (1.0 / 255.0), 0.70 * s_blur) * _EXPR_MAX

            # 3) Feathered actin-rich ruffling leading lamellipodium band (localized to active arcs)
            lam_u8 = self._u8_c
            lam_u8.fill(0)
            thick_lam = max(1, int(round(1.85 * scale)))
            thick_ruf = max(1, int(round(1.30 * scale)))
            for (_c, _lk, g), ev in zip(insts, e_norms):
                for seg_pts, seg_w in g["lam_arcs"]:
                    v_lam = int(np.clip(round(ev * (0.45 + 0.85 * seg_w) * 215.0), 0, 245))
                    if v_lam > 0:
                        cv2.polylines(lam_u8, [np.rint(seg_pts).astype(np.int32)], False, v_lam, thick_lam, lineType=cv2.LINE_AA)
                for seg_pts, seg_w in g["ruffle_arcs"]:
                    v_ruf = int(np.clip(round(ev * (0.40 + 0.80 * seg_w) * 145.0), 0, 200))
                    if v_ruf > 0:
                        cv2.polylines(lam_u8, [np.rint(seg_pts).astype(np.int32)], False, v_ruf, thick_ruf, lineType=cv2.LINE_AA)
            lam_f = (
                _fast_blur(lam_u8.astype(np.float32) * (1.0 / 255.0), 1.35 * s_blur)
                * _EXPR_MAX
                * np.clip(0.30 + 0.70 * body_mask, 0.0, 1.0)
            )

            # 4) Smoothly curved cortical & ventral stress fibers + delicate retraction fibers
            sf_u8 = self._u8_d
            sf_u8.fill(0)
            sf_th = max(1, int(round(0.95 * scale)))
            for (_c, _lk, g), ev in zip(insts, e_norms):
                v_sf = int(np.clip(round(ev * 170.0), 0, 220))
                if v_sf == 0:
                    continue
                for curve in g["stress_curves"]:
                    ip = np.rint(curve * 4.0).astype(np.int32)
                    cv2.polylines(sf_u8, [ip], False, v_sf, sf_th, lineType=cv2.LINE_AA, shift=2)
                for pts, alpha in g["retract_fibers"]:
                    v_rf = int(np.clip(round(ev * alpha * 125.0), 0, 200))
                    ip = np.rint(pts * 4.0).astype(np.int32)
                    cv2.polylines(sf_u8, [ip], False, v_rf, 1, lineType=cv2.LINE_AA, shift=2)
            sf_f = _fast_blur(sf_u8.astype(np.float32) * (1.0 / 255.0), 0.65 * s_blur) * _EXPR_MAX

            # 5) Anterior perinuclear Golgi cluster (in front of nucleus)
            golgi_u8 = self._u8_e
            golgi_u8.fill(0)
            for (_c, _lk, g), ev in zip(insts, e_norms):
                val = int(np.clip(round(ev * 235.0), 0, 255))
                if val == 0:
                    continue
                gx, gy, gr = g["golgi"]
                cv2.circle(
                    golgi_u8,
                    (int(round(gx * 4.0)), int(round(gy * 4.0))),
                    max(1, int(round(gr * 4.0))),
                    val,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
            golgi_f = _fast_blur(golgi_u8.astype(np.float32) * (1.0 / 255.0), 1.05 * s_blur) * _EXPR_MAX

            # 6) Nuclear exclusion shadow + punctate vesicles
            nuc_u8 = self._u8_a
            nuc_u8.fill(0)
            _fill_polys_union(nuc_u8, nuc_polys, 185)
            _fill_polys_union(nuc_u8, nuc_inner, 255)
            nm = np.minimum(_fast_blur(nuc_u8.astype(np.float32) * (1.0 / 255.0), 0.90), 1.0)

            tex = self._sample_texture(
                self._tile_fine,
                np.asarray(outlines, dtype=np.float64),
                np.asarray(ncents, dtype=np.float64),
                looks,
            )

            sheet = fill_f * (0.20 + 0.03 * tex) * (1.0 - 0.30 * nm)
            vesicles = np.clip(tex - 1.50, 0.0, None) * fill_f
            golgi_sig = 0.25 * golgi_f * np.clip(1.0 + 0.40 * tex, 0.3, 2.0)

            sig = self.MEMBRANE_LEVEL * (
                sheet
                + 0.28 * rim_f * np.clip(1.0 + 0.14 * tex, 0.8, 1.3)
                + 0.48 * lam_f * np.clip(1.0 + 0.22 * tex, 0.65, 1.45)
                + 0.22 * sf_f
                + golgi_sig
                + 0.34 * vesicles
            )
            sig += 0.09 * _fast_blur(sig, 5.0 * s_blur)

            if ks > 0:
                sig = _fast_blur(sig, ks * 0.55 * s_blur)
            img += sig * op

        return np.clip(img, 0, 255).astype(np.uint8)

    # ── Cell-Cycle specific rendering (Interphase / Mitosis / Apoptosis) ─

    def _draw_mitotic_chromatin_mask(
        self,
        cells: Sequence[CellCycleNormal],
        camera_offset: Tuple[float, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rasterize condensed chromosomes & reforming telophase nuclei masks."""
        h, w = self.height, self.width
        cond_mask = np.zeros((h, w), dtype=np.uint8)
        telo_mask = np.zeros((h, w), dtype=np.uint8)
        ox, oy = float(camera_offset[0]), float(camera_offset[1])

        for cell in cells:
            state = getattr(cell, "cell_mitosis_state", "Interphase")
            if state == "Interphase":
                continue
            center_scr = np.array([cell.center[0] - ox, cell.center[1] - oy], dtype=np.float64)
            if state == "Prophase":
                draw_condensed_chromatin(
                    cond_mask, center_scr, cell.base_r, (0.0, 0.0),
                    self.master_shape, num_chromosomes=10,
                )
            elif state == "Metaphase":
                draw_condensed_chromatin_equator(
                    cond_mask, center_scr, cell.base_r,
                    self.master_shape, num_chromosomes=10,
                )
            elif state in ("Anaphase", "Cytokinesis"):
                draw_condensed_chromatin_polar(
                    cond_mask, center_scr, cell.base_r,
                    self.master_shape, num_chromosomes=10,
                )
            elif state == "Telophase":
                draw_condensed_chromatin_polar(
                    cond_mask, center_scr, cell.base_r,
                    self.master_shape, num_chromosomes=10,
                )
                pole_off = int(cell.base_r * 0.48)
                nuc_r = max(2, int(0.28 * cell.base_r))
                cx, cy = int(round(center_scr[0])), int(round(center_scr[1]))
                cv2.circle(telo_mask, (cx, cy - pole_off), nuc_r, 255, -1, lineType=cv2.LINE_AA)
                cv2.circle(telo_mask, (cx, cy + pole_off), nuc_r, 255, -1, lineType=cv2.LINE_AA)

        return (
            _fast_blur(cond_mask.astype(np.float32) * (1.0 / 255.0), 0.55),
            _fast_blur(telo_mask.astype(np.float32) * (1.0 / 255.0), 0.9),
        )

    def _render_cell_cycle_phase(
        self,
        alive_cells: Sequence[CellCycleNormal],
        camera_offset: Tuple[float, float],
        focal_plane: float,
    ) -> np.ndarray:
        img = self._phase_substrate(camera_offset).copy()
        if not alive_cells:
            return np.clip(img, 0, 255).astype(np.uint8)

        for ks, op, group in self._group_by_focus(alive_cells, focal_plane):
            delta = self._phase_delta_for_group(group, camera_offset)
            cond_f, _ = self._draw_mitotic_chromatin_mask(group, camera_offset)
            delta -= 36.0 * cond_f
            if ks > 0:
                delta = _fast_blur(delta, ks / 3.0)
            img += delta * op

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_cell_cycle_nuclei(
        self,
        alive_cells: Sequence[CellCycleNormal],
        camera_offset: Tuple[float, float],
        focal_plane: float,
    ) -> np.ndarray:
        h, w = self.height, self.width
        img = np.full((h, w), self.FLUO_BG, dtype=np.float32)
        if not alive_cells:
            return img.astype(np.uint8)

        for ks, op, group in self._group_by_focus(alive_cells, focal_plane):
            interphase = [c for c in group if getattr(c, "cell_mitosis_state", "Interphase") == "Interphase"]
            mitotic = [c for c in group if getattr(c, "cell_mitosis_state", "Interphase") != "Interphase"]
            sig = np.zeros((h, w), dtype=np.float32)

            if interphase:
                bodies, nuclei, centers, ncent, nrad, looks = self._build_geometry(interphase, camera_offset)
                nuc_polys = _scaled_polys(nuclei, ncent, 1.0)
                dna_mult = np.array(
                    [
                        (0.85 if getattr(c, "cell_cycle_state", "G1") == "G1" else 1.15) * lk.expr[1]
                        for c, lk in zip(interphase, looks)
                    ],
                    dtype=np.float64,
                )
                nd = self._nucleus_dome(nuclei, ncent, nuc_polys, dna_mult / _EXPR_MAX) * _EXPR_MAX
                ncl = self._nucleoli_field(looks, ncent, nrad)
                tex = self._sample_texture(self._tile_nuc, nuclei, ncent, looks)
                sig += self.H2B_LEVEL * nd * (1.0 - 0.48 * ncl) * np.clip(1.0 + 0.14 * tex, 0.55, 1.55)

            if mitotic:
                cond_f, telo_f = self._draw_mitotic_chromatin_mask(mitotic, camera_offset)
                sig += 235.0 * cond_f + 165.0 * telo_f

            sig += 0.11 * _fast_blur(sig, 5.5)
            if ks > 0:
                sig = _fast_blur(sig, ks * 0.6)
            img += sig * op

        return np.clip(img, 0, 255).astype(np.uint8)

    def _composite_apoptotic_cells(
        self,
        base_img: np.ndarray,
        dying_cells: Sequence[CellCycleNormal],
        mode: int,
        camera_offset: Tuple[float, float],
        focal_plane: float,
    ) -> np.ndarray:
        """Render apoptotic cells via apoptosis.py and composite into the 2D sensor image."""
        buf_bgr = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        ox, oy = float(camera_offset[0]), float(camera_offset[1])
        for cell in dying_cells:
            ks, op = self._compute_blur_and_opacity(cell.z_position, focal_plane)
            verts = cell.vertices_positions - np.array([ox, oy])
            center_scr = cell.center - np.array([ox, oy])
            chrom_scr = [(pt[0] - ox, pt[1] - oy) for pt in cell.chromatin_pts]
            draw_apoptosis_phase(
                buf_bgr,
                cell,
                center_scr,
                verts,
                chrom_scr,
                camera_offset,
                op,
                ks,
                self.height,
                self.width,
                self._draw_smooth_cell,
                self.master_shape,
            )
        apop_gray = cv2.cvtColor(buf_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
        out = base_img.astype(np.float32)
        if mode == 0:
            halo = _fast_blur(apop_gray, self.HALO_SIGMA) - apop_gray
            out += -38.0 * apop_gray + 210.0 * np.clip(halo, 0.0, None)
        else:
            out += 180.0 * apop_gray
        return np.clip(out, 0, 255).astype(np.uint8)

    # ── Compatibility helpers (used by apoptosis.py / SimBase / tests) ──

    def _draw_smooth_cell(
        self,
        img: np.ndarray,
        center: np.ndarray,
        vertices: np.ndarray,
        color: tuple,
        thickness: int = -1,
    ) -> None:
        """Draw a smooth closed cell contour using vectorized Catmull-Rom interpolation."""
        nv = len(vertices)
        radii_orig = np.linalg.norm(vertices - center, axis=1)
        W = _interp_matrix(nv, _SMOOTH_PTS)
        radii_interp = np.maximum(radii_orig @ W, 0.5)

        smooth_verts = np.empty((_SMOOTH_PTS, 2), dtype=np.float64)
        smooth_verts[:, 0] = center[0] + radii_interp * self._cos_f
        smooth_verts[:, 1] = center[1] + radii_interp * self._sin_f
        smooth_pts = np.rint(smooth_verts).astype(np.int32)

        if thickness == -1:
            cv2.fillPoly(img, [smooth_pts], color, lineType=cv2.LINE_AA)
        else:
            cv2.polylines(img, [smooth_pts], True, color, thickness, lineType=cv2.LINE_AA)

    def set_objective(self, mag: int, dof: float) -> None:
        """Set the current objective magnification and depth of field."""
        self.objective = mag
        self.dof = dof

    def _compute_blur_and_opacity(
        self, cell_z: float, focal_plane: float
    ) -> Tuple[int, float]:
        """Map cell z-distance from focal plane to (blur_kernel_size, opacity)."""
        z_dist_um = abs(cell_z - focal_plane)
        if z_dist_um <= self.dof:
            return 0, 1.0

        out_um = z_dist_um - self.dof
        norm = out_um / max(1.0, self.dof * 4.0)
        radius = int(min(self.max_blur_radius, (norm ** 0.75) * self.max_blur_radius))
        kernel = (radius if radius % 2 == 1 else radius + 1) if radius > 0 else 0
        opacity = max(self.min_opacity, 1.0 / (1.0 + 0.12 * (out_um / max(1.0, self.dof))))
        return kernel, float(opacity)

    def _crop_and_rescale(self, img: np.ndarray) -> np.ndarray:
        """Crop center region and rescale to viewport according to objective."""
        if self.objective == 10:
            self.crop_dim = 512
            return img

        self.crop_dim = max(4, int(512 * (10 / self.objective)))
        mid_y, mid_x = img.shape[0] // 2, img.shape[1] // 2
        half = self.crop_dim // 2
        crop_img = img[mid_y - half : mid_y + half, mid_x - half : mid_x + half]
        return cv2.resize(crop_img, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    def _draw_cytokenesis_furrow(
        self,
        img: np.ndarray,
        cell: CellCycleNormal,
        center: np.ndarray,
        vertices: np.ndarray,
        furrow_depth: float = 0.3,
    ) -> None:
        """Draw cleavage furrow during telophase/cytokinesis (legacy helper)."""
        equator_y = center[1]
        left_bound = int(center[0] - np.max(np.abs(vertices[:, 0] - center[0])))
        right_bound = int(center[0] + np.max(np.abs(vertices[:, 0] - center[0])))
        cv2.line(
            img,
            (left_bound, int(equator_y)),
            (right_bound, int(equator_y)),
            (50, 50, 50) if img.ndim == 3 else 50,
            2,
            lineType=cv2.LINE_AA,
        )

    def _draw_separating_cells(
        self,
        img: np.ndarray,
        cell: CellCycleNormal,
        center: np.ndarray,
        vertices: np.ndarray,
        separation_progress: float = 0.5,
        camera_offset: Tuple[float, float] = (0, 0),
    ) -> None:
        """Draw two separating daughter cells during cytokinesis (legacy helper)."""
        cell_radius = getattr(cell, "original_base_r", cell.base_r)
        separation_distance = cell_radius * separation_progress
        center_top = center + np.array([0.0, -separation_distance])
        center_bottom = center + np.array([0.0, separation_distance])
        scale_factor = np.sqrt(0.5)
        vertices_scaled = (vertices - center) * scale_factor
        col = (120, 120, 180) if img.ndim == 3 else 120
        self._draw_smooth_cell(img, center_top, vertices_scaled + center_top, col, thickness=-1)
        if not (center_bottom[1] < -self.margins or center_bottom[1] > self.height + self.margins):
            self._draw_smooth_cell(
                img, center_bottom, vertices_scaled + center_bottom, col, thickness=-1
            )
