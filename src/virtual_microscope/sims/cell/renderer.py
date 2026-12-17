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


def _make_anisotropic_tile(
    size: int,
    sigma_along: float,
    sigma_across: float,
    angle_rad: float,
    seed: int,
) -> np.ndarray:
    """Create a zero-mean, unit-variance periodic oriented fibrous noise tile."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(size)
    kx = k[None, :]
    ky = k[:, None]
    ca = float(np.cos(angle_rad))
    sa = float(np.sin(angle_rad))
    k_along = kx * ca + ky * sa
    k_across = -kx * sa + ky * ca
    g = np.exp(
        -2.0 * (np.pi ** 2)
        * ((sigma_along * k_along) ** 2 + (sigma_across * k_across) ** 2)
    )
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
        # Lazily built high-frequency chromatin, micro-organelle, & 12-angle fibrous tiles
        self._tile_chrom: np.ndarray | None = None
        self._tile_organelle: np.ndarray | None = None
        self._tiles_fibrous: List[np.ndarray] | None = None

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

    def _sample_texture_morphing(
        self,
        tile: np.ndarray,
        outlines: Sequence[np.ndarray],
        anchors: np.ndarray,
        looks: List[_CellLook],
        morph_times: Sequence[float],
        freq: float = 0.28,
    ) -> np.ndarray:
        """Sample periodic texture with smooth unit-variance ping-pong crossfading.

        Two half-cycle-shifted tile layers blend via ``w0 = sin(pi * f0)`` and
        ``w1 = sin(pi * f1)`` (so ``w0^2 + w1^2 == 1`` identically). Each layer's
        integer tile offset updates strictly at its zero-crossing, giving
        completely smooth, pop-free live-cell cytosolic & nuclear morphing.
        """
        h, w = self.height, self.width
        tex = np.zeros((h, w), dtype=np.float32)
        n = tile.shape[0]
        pi = np.pi
        for pts, anchor, lk, mt in zip(outlines, anchors, looks, morph_times):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            ox = int(lk.tex_off[0] * n)
            oy = int(lk.tex_off[1] * n)
            ax = int(round(anchor[0]))
            ay = int(round(anchor[1]))
            xs = np.arange(x0, x1) - ax + ox
            ys = np.arange(y0, y1) - ay + oy

            u0 = mt * freq
            k0 = int(np.floor(u0))
            w0 = np.float32(np.sin(pi * (u0 - k0)))
            u1 = u0 + 0.5
            k1 = int(np.floor(u1))
            w1 = np.float32(np.sin(pi * (u1 - k1)))

            ix0 = (xs + k0 * 37) % n
            iy0 = (ys + k0 * 53) % n
            ix1 = (xs + k1 * 71 + 19) % n
            iy1 = (ys + k1 * 29 + 43) % n
            tex[y0:y1, x0:x1] = w0 * tile[iy0[:, None], ix0[None, :]] + w1 * tile[iy1[:, None], ix1[None, :]]
        return tex

    def _sample_oriented_texture_morphing(
        self,
        tiles: List[np.ndarray],
        outlines: Sequence[np.ndarray],
        anchors: np.ndarray,
        looks: List[_CellLook],
        angles: Sequence[float],
        morph_times: Sequence[float],
        freq: float = 0.22,
    ) -> np.ndarray:
        """Angle-matched anisotropic fibrous tile with smooth zero-popping live turnover."""
        h, w = self.height, self.width
        tex = np.zeros((h, w), dtype=np.float32)
        n = tiles[0].shape[0]
        n_ang = len(tiles)
        pi = np.pi
        for pts, anchor, lk, ang, mt in zip(outlines, anchors, looks, angles, morph_times):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            k = int(round((ang % pi) * (n_ang / pi))) % n_ang
            tile = tiles[k]
            ox = int(lk.tex_off[0] * n)
            oy = int(lk.tex_off[1] * n)
            ax = int(round(anchor[0]))
            ay = int(round(anchor[1]))
            xs = np.arange(x0, x1) - ax + ox
            ys = np.arange(y0, y1) - ay + oy

            u0 = mt * freq
            k0 = int(np.floor(u0))
            w0 = np.float32(np.sin(pi * (u0 - k0)))
            u1 = u0 + 0.5
            k1 = int(np.floor(u1))
            w1 = np.float32(np.sin(pi * (u1 - k1)))

            ix0 = (xs + k0 * 41) % n
            iy0 = (ys + k0 * 67) % n
            ix1 = (xs + k1 * 59 + 23) % n
            iy1 = (ys + k1 * 31 + 47) % n
            tex[y0:y1, x0:x1] = w0 * tile[iy0[:, None], ix0[None, :]] + w1 * tile[iy1[:, None], ix1[None, :]]
        return tex

    def _ensure_fibroblast_tiles(self) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """Lazily build high-frequency chromatin, sub-pixel organelle, and 12-angle fibrous tiles."""
        if self._tile_chrom is None:
            # Fine delicate chromatin mottling (ZERO coarse dark cracks!)
            t_micro = _make_periodic_tile(_TEX_SIZE, sigma_px=0.68, seed=5511)
            t_med = _make_periodic_tile(_TEX_SIZE, sigma_px=1.48, seed=7733)
            self._tile_chrom = (0.58 * t_micro + 0.42 * t_med).astype(np.float32)
        if self._tile_organelle is None:
            # Soft multi-scale perinuclear organelles (ZERO harsh binary 1-px salt-and-pepper confetti!)
            t_org1 = _make_periodic_tile(_TEX_SIZE, sigma_px=0.78, seed=8123)
            t_org2 = _make_periodic_tile(_TEX_SIZE, sigma_px=1.55, seed=8451)
            self._tile_organelle = (0.52 * t_org1 + 0.48 * t_org2).astype(np.float32)
        if self._tiles_fibrous is None:
            self._tiles_fibrous = [
                _make_anisotropic_tile(_TEX_SIZE, sigma_along=4.8, sigma_across=0.72, angle_rad=k * (np.pi / 12.0), seed=6100 + k * 37)
                for k in range(12)
            ]
        return self._tile_chrom, self._tile_organelle, self._tiles_fibrous

    def _sample_oriented_texture(
        self,
        tiles: List[np.ndarray],
        outlines: Sequence[np.ndarray],
        anchors: np.ndarray,
        looks: List[_CellLook],
        angles: Sequence[float],
    ) -> np.ndarray:
        """Paste angle-matched anisotropic fibrous tile rigidly anchored to each cell."""
        h, w = self.height, self.width
        tex = np.zeros((h, w), dtype=np.float32)
        n = tiles[0].shape[0]
        n_ang = len(tiles)
        for pts, anchor, lk, ang in zip(outlines, anchors, looks, angles):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            k = int(round((ang % np.pi) * (n_ang / np.pi))) % n_ang
            tile = tiles[k]
            ox = int(lk.tex_off[0] * n)
            oy = int(lk.tex_off[1] * n)
            ix = (np.arange(x0, x1) - int(round(anchor[0])) + ox) % n
            iy = (np.arange(y0, y1) - int(round(anchor[1])) + oy) % n
            tex[y0:y1, x0:x1] = tile[iy[:, None], ix[None, :]]
        return tex

    def _sample_texture_morphing(
        self,
        tile: np.ndarray,
        outlines: Sequence[np.ndarray],
        anchors: np.ndarray,
        looks: List[_CellLook],
        morph_times: Sequence[float],
        freq: float = 0.28,
    ) -> np.ndarray:
        """Sample periodic texture with smooth unit-variance ping-pong crossfading.

        Two half-cycle-shifted tile layers blend via ``w0 = sin(pi * f0)`` and
        ``w1 = sin(pi * f1)`` (so ``w0^2 + w1^2 == 1`` identically). Each layer's
        integer tile offset updates strictly at its zero-crossing, giving
        completely smooth, pop-free live-cell cytosolic & nuclear morphing.
        """
        h, w = self.height, self.width
        tex = np.zeros((h, w), dtype=np.float32)
        n = tile.shape[0]
        pi = np.pi
        for pts, anchor, lk, mt in zip(outlines, anchors, looks, morph_times):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            ox = int(lk.tex_off[0] * n)
            oy = int(lk.tex_off[1] * n)
            ax = int(round(anchor[0]))
            ay = int(round(anchor[1]))
            xs = np.arange(x0, x1) - ax + ox
            ys = np.arange(y0, y1) - ay + oy

            u0 = mt * freq
            k0 = int(np.floor(u0))
            w0 = np.float32(np.sin(pi * (u0 - k0)))
            u1 = u0 + 0.5
            k1 = int(np.floor(u1))
            w1 = np.float32(np.sin(pi * (u1 - k1)))

            ix0 = (xs + k0 * 37) % n
            iy0 = (ys + k0 * 53) % n
            ix1 = (xs + k1 * 71 + 19) % n
            iy1 = (ys + k1 * 29 + 43) % n
            tex[y0:y1, x0:x1] = w0 * tile[iy0[:, None], ix0[None, :]] + w1 * tile[iy1[:, None], ix1[None, :]]
        return tex

    def _sample_oriented_texture_morphing(
        self,
        tiles: List[np.ndarray],
        outlines: Sequence[np.ndarray],
        anchors: np.ndarray,
        looks: List[_CellLook],
        angles: Sequence[float],
        morph_times: Sequence[float],
        freq: float = 0.22,
    ) -> np.ndarray:
        """Angle-matched anisotropic fibrous tile with smooth zero-popping live turnover."""
        h, w = self.height, self.width
        tex = np.zeros((h, w), dtype=np.float32)
        n = tiles[0].shape[0]
        n_ang = len(tiles)
        pi = np.pi
        for pts, anchor, lk, ang, mt in zip(outlines, anchors, looks, angles, morph_times):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            k = int(round((ang % pi) * (n_ang / pi))) % n_ang
            tile = tiles[k]
            ox = int(lk.tex_off[0] * n)
            oy = int(lk.tex_off[1] * n)
            ax = int(round(anchor[0]))
            ay = int(round(anchor[1]))
            xs = np.arange(x0, x1) - ax + ox
            ys = np.arange(y0, y1) - ay + oy

            u0 = mt * freq
            k0 = int(np.floor(u0))
            w0 = np.float32(np.sin(pi * (u0 - k0)))
            u1 = u0 + 0.5
            k1 = int(np.floor(u1))
            w1 = np.float32(np.sin(pi * (u1 - k1)))

            ix0 = (xs + k0 * 41) % n
            iy0 = (ys + k0 * 67) % n
            ix1 = (xs + k1 * 59 + 23) % n
            iy1 = (ys + k1 * 31 + 47) % n
            tex[y0:y1, x0:x1] = w0 * tile[iy0[:, None], ix0[None, :]] + w1 * tile[iy1[:, None], ix1[None, :]]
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
        base_pad = 36.0 if mode == 1 else 84.0

        x_lo = cam_cx - half_w - base_pad
        x_hi = cam_cx + half_w + base_pad
        y_lo = cam_cy - half_h - base_pad
        y_hi = cam_cy + half_h + base_pad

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
            c_pad = (c.base_r * 0.85) if mode == 1 else float(getattr(c, "_max_reach_px", base_pad))
            cx_lo = cam_cx - half_w - c_pad
            cx_hi = cam_cx + half_w + c_pad
            cy_lo = cam_cy - half_h - c_pad
            cy_hi = cam_cy + half_h + c_pad
            for sx, sy in shifts:
                wx = cx0 + sx
                wy = cy0 + sy
                if cx_lo <= wx <= cx_hi and cy_lo <= wy <= cy_hi:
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
        """Photorealistic Zernike phase-contrast rendering of polarized migrating fibroblasts."""
        img = self._phase_substrate_scaled(camera_offset, scale).copy()
        # Darker neutral optical glass (~116-120 gray at 100% exposure -> matches ref_phase_20x 116 & 10x 122!)
        img -= np.float32(25.0)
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
        """Compute physical Zernike phase-contrast modulation via continuous multi-scale DoG PSF.

        Matches live 10x & 20x NIH 3T3 phase-contrast microscopy:
          - Continuous smoothly-sloping 2D OPD heightmap (thick perinuclear dome
            & contracted flanks/spindles sloping down to gossamer ruffled veils).
          - True physical Zernike phase-ring DoG filter on ``OPD**1.5``: produces
            BOTH paired dark inner phase rim AND soft-falloff luminous outer white
            halo strictly along thick steep margins (ZERO halo on flat veils!).
          - Oriented anisotropic fibrous cytoplasmic texture (zero flat plastic gray!).
          - 35-50 dark curved mitochondrial/ER filaments + 75-110 asymmetric,
            gradually-fading varied-size granules & sparkling refractile lipid
            droplets (with tiny dark phase cores inside the largest droplets).
          - Crisp ovoid nucleus with razor-thin dark nuclear envelope + subtle
            lighter inner phase edge, fine chromatin mottling, and 1-3 irregular-
            sized tilted slightly-ovoid dark nucleoli.
        """
        h, w = self.height, self.width
        tile_chrom, tile_org, tiles_fib = self._ensure_fibroblast_tiles()
        body_polys: List[np.ndarray] = []
        soma_polys: List[np.ndarray] = []
        dome_polys: List[np.ndarray] = []
        dome_inner_polys: List[np.ndarray] = []
        org_cloud_polys: List[np.ndarray] = []
        nuc_polys: List[np.ndarray] = []
        nuc_inner_polys: List[np.ndarray] = []
        lam_arcs: List[Tuple[np.ndarray, float]] = []
        ruf_arcs: List[Tuple[np.ndarray, float]] = []
        ruf_in_arcs: List[Tuple[np.ndarray, float]] = []
        outlines_list: List[np.ndarray] = []
        anchors_arr: List[np.ndarray] = []
        looks: List[_CellLook] = []
        angles_list: List[float] = []
        morph_times: List[float] = []
        gran_chunks: List[np.ndarray] = []

        for _c, lk, g in insts:
            b_pts = g["body"]
            body_polys.append(np.rint(b_pts).astype(np.int32))
            soma_polys.append(np.rint(g["soma"]).astype(np.int32))
            d_pts = g["dome"]
            nc = g["ncent"]
            dome_polys.append(np.rint(d_pts).astype(np.int32))
            dome_inner_polys.append(np.rint(nc + 0.56 * (d_pts - nc)).astype(np.int32))
            org_cloud_polys.append(np.rint(g["org_cloud"]).astype(np.int32))
            n_pts = g["nucleus"]
            nuc_polys.append(np.rint(n_pts).astype(np.int32))
            nuc_inner_polys.append(np.rint(nc + 0.56 * (n_pts - nc)).astype(np.int32))
            for seg_pts, seg_w in g["lam_arcs"]:
                lam_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            for seg_pts, seg_w in g["ruffle_arcs"]:
                ruf_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            for seg_pts, seg_w in g["ruffle_arcs_inner"]:
                ruf_in_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            outlines_list.append(b_pts)
            anchors_arr.append(nc)
            looks.append(lk)
            angles_list.append(float(g["angle"]))
            morph_times.append(float(g.get("morph_time", 0.0)))
            gran_chunks.append(g["granules"])

        s_blur = max(1.0, scale * 0.78)

        # 1) Single-pass ROI union footprint + overlap accumulation (zero even-odd inversion)
        body_u8 = self._u8_a
        body_u8.fill(0)
        body_acc = self._f32_acc
        body_acc.fill(0.0)
        roi_scratch = self._u8_e
        for poly in body_polys:
            x0 = max(0, int(poly[:, 0].min()) - 1)
            y0 = max(0, int(poly[:, 1].min()) - 1)
            x1 = min(w, int(poly[:, 0].max()) + 2)
            y1 = min(h, int(poly[:, 1].max()) + 2)
            if x1 > x0 and y1 > y0:
                sub_roi = roi_scratch[: y1 - y0, : x1 - x0]
                sub_roi.fill(0)
                cv2.fillPoly(sub_roi, [poly - np.array([x0, y0], dtype=np.int32)], 255, lineType=cv2.LINE_AA)
                np.maximum(body_u8[y0:y1, x0:x1], sub_roi, out=body_u8[y0:y1, x0:x1])
                body_acc[y0:y1, x0:x1] += sub_roi * np.float32(1.0 / 255.0)
        body_f = body_u8.astype(np.float32) * np.float32(1.0 / 255.0)

        # 2) Continuous smoothly-sloping 2D OPD heightmap:
        #    thin ruffled lamellipodia ~0.12, sloping thick flanks/arms/spindles ~0.60, dome ~1.0
        sd_u8 = self._u8_b
        sd_u8.fill(0)
        _fill_polys_union(sd_u8, soma_polys, 152)
        _fill_polys_union(sd_u8, dome_polys, 214)
        _fill_polys_union(sd_u8, dome_inner_polys, 255)
        sd_soft = _fast_blur(sd_u8.astype(np.float32) * np.float32(1.0 / 255.0), 2.45 * s_blur)

        overlap_f = np.clip(body_acc - 1.0, 0.0, 2.0) * body_f
        OPD = np.minimum(1.24, body_f * (0.12 + 0.88 * sd_soft) + 0.22 * overlap_f)

        # 3) Optically crisp Zernike phase halo driven strictly by thick soma + dome + spindle
        #    thickness (tighter PSF 1.65 / 3.70 -> zero airbrushed haze, zero 1-px stroke, zero Rubin's vase!).
        thick_opd = np.clip((OPD - np.float32(0.24)) * np.float32(1.32), 0.0, 1.0)
        thick_nl = thick_opd * np.sqrt(thick_opd)
        s_h = 1.0 if scale < 1.5 else 1.28
        dog = (0.48 * _fast_blur(thick_nl, 1.65 * s_h) + 0.52 * _fast_blur(thick_nl, 3.70 * s_h)) - thick_nl
        outer_mask = np.clip(1.0 - 0.96 * body_f, 0.0, 1.0)
        halo_pos = np.clip(dog - np.float32(0.012), 0.0, None) * outer_mask
        outer_halo = halo_pos / (np.float32(1.0) + np.float32(1.00) * halo_pos)
        inner_rim = np.clip(-dog, 0.0, None) * body_f

        # 4) Delicate phase-dark scalloped leading edge + translucent membrane-ruffle folds + subtle ribs
        lam_u8 = self._u8_c
        lam_u8.fill(0)
        ruf_bright_u8 = self._u8_d
        ruf_bright_u8.fill(0)
        th_lam = max(1, int(round(0.85 * scale)))
        for seg_pts, seg_w in lam_arcs:
            val = min(215, max(55, int(round((0.46 + 0.54 * seg_w) * 190.0))))
            cv2.polylines(lam_u8, [seg_pts], False, val, th_lam, lineType=cv2.LINE_AA)
        for seg_pts, seg_w in ruf_arcs:
            val = min(145, max(35, int(round(seg_w * 135.0))))
            cv2.polylines(lam_u8, [seg_pts], False, val, th_lam, lineType=cv2.LINE_AA)
            cv2.polylines(ruf_bright_u8, [seg_pts], False, int(val * 0.85), max(1, th_lam + 1), lineType=cv2.LINE_AA)
        for seg_pts, seg_w in ruf_in_arcs:
            val = min(115, max(25, int(round(seg_w * 105.0))))
            cv2.polylines(lam_u8, [seg_pts], False, val, 1, lineType=cv2.LINE_AA)
        for _c, _lk, g in insts:
            for p0, p1 in g["radial_ribs"]:
                cv2.line(
                    lam_u8,
                    (int(round(p0[0] * 4.0)), int(round(p0[1] * 4.0))),
                    (int(round(p1[0] * 4.0)), int(round(p1[1] * 4.0))),
                    78,
                    1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        lam_detail = _fast_blur(lam_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.45 * s_blur)
        ruf_light = np.clip(
            _fast_blur(ruf_bright_u8.astype(np.float32) * np.float32(1.0 / 255.0), 1.35 * s_blur) - lam_detail,
            0.0,
            None,
        ) * body_f

        # 5) Crisp ovoid nucleus + razor-thin dark nuclear envelope + lighter inner phase edge + diverse nucleoli
        nuc_u8 = self._u8_d
        nuc_u8.fill(0)
        _fill_polys_union(nuc_u8, nuc_polys, 208)
        _fill_polys_union(nuc_u8, nuc_inner_polys, 255)
        nm = np.minimum(_fast_blur(nuc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.36 * s_blur), 1.0) * body_f

        nrim_u8 = self._u8_c
        nrim_u8.fill(0)
        cv2.polylines(nrim_u8, nuc_polys, True, 255, 1, lineType=cv2.LINE_AA)
        nuc_rim = nrim_u8.astype(np.float32) * np.float32(1.0 / 255.0) * body_f
        nuc_in_bright = np.clip(_fast_blur(nm, 1.20 * s_blur) - nm, 0.0, None) * (nm > 0.18)

        ncl_u8 = self._u8_d
        ncl_u8.fill(0)
        for _c, _lk, g in insts:
            for nx, ny, nrad, nasp, nang, ndk in g["nucleoli"]:
                if nrad < 0.65:
                    continue
                rx_sub = max(3, int(round(nrad * 4.0)))
                ry_sub = max(3, int(round(nrad * nasp * 4.0)))
                v_ncl = min(255, max(105, int(round(ndk * 238.0))))
                cv2.ellipse(
                    ncl_u8,
                    (int(round(nx * 4.0)), int(round(ny * 4.0))),
                    (rx_sub, ry_sub),
                    nang,
                    0.0,
                    360.0,
                    v_ncl,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        ncl = _fast_blur(ncl_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.42 * max(1.0, scale * 0.56)) * nm

        # 6) Soft multi-scale perinuclear organelle cloud grading smoothly into thick processes
        #    (ZERO binary 1-px salt-and-pepper confetti & ZERO narrow cutoff ring!)
        oc_u8 = self._u8_c
        oc_u8.fill(0)
        _fill_polys_union(oc_u8, org_cloud_polys, 255)
        org_cloud_f = _fast_blur(oc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 3.8 * s_blur)
        nuc_halo = _fast_blur(nm, 4.4 * s_blur) * np.clip(1.0 - 0.96 * nm, 0.0, 1.0)
        peri_mask = body_f * np.clip(1.0 - 0.96 * nm, 0.0, 1.0) * np.clip((sd_soft - 0.10) * 1.75, 0.0, 1.0)
        org_density = peri_mask * np.clip(0.32 + 0.68 * org_cloud_f + 0.72 * nuc_halo, 0.0, 1.32)

        gran_buf = self._f32_gran
        gran_buf.fill(0.0)
        if gran_chunks:
            all_g = np.vstack(gran_chunks)
            gx = all_g[:, 0]
            gy = all_g[:, 1]
            pol = all_g[:, 2].astype(np.float32)
            valid = (gx >= 1.0) & (gx < w - 1.0) & (gy >= 1.0) & (gy < h - 1.0)
            ix = np.rint(gx[valid]).astype(np.int32)
            iy = np.rint(gy[valid]).astype(np.int32)
            gran_buf[iy, ix] = pol[valid]
            gran_field = _fast_blur(gran_buf, 0.48)
        else:
            gran_field = gran_buf

        # 7) Smooth 7-point fading spline retraction fibers & filopodia (3 progressively dimming segments!)
        fib_u8 = self._u8_c
        fib_u8.fill(0)
        fib_s0: List[np.ndarray] = []
        fib_s1: List[np.ndarray] = []
        fib_s2: List[np.ndarray] = []
        for _c, _lk, g in insts:
            for pts, _alpha in g["retract_fibers"]:
                ip = np.rint(pts * 4.0).astype(np.int32)
                if len(ip) >= 5:
                    fib_s0.append(ip[:3])
                    fib_s1.append(ip[2:5])
                    fib_s2.append(ip[4:])
                else:
                    fib_s1.append(ip)
            for pts, _alpha in g["filopodia"]:
                ip = np.rint(pts * 4.0).astype(np.int32)
                if len(ip) >= 5:
                    fib_s0.append(ip[:3])
                    fib_s1.append(ip[2:5])
                    fib_s2.append(ip[4:])
                else:
                    fib_s1.append(ip)
        if fib_s2:
            cv2.polylines(fib_u8, fib_s2, False, 52, 1, lineType=cv2.LINE_AA, shift=2)
        if fib_s1:
            cv2.polylines(fib_u8, fib_s1, False, 118, 1, lineType=cv2.LINE_AA, shift=2)
        if fib_s0:
            cv2.polylines(fib_u8, fib_s0, False, 188, 1, lineType=cv2.LINE_AA, shift=2)
        fibers = fib_u8.astype(np.float32) * np.float32(1.0 / 255.0) * outer_mask

        # 8) Living, smoothly morphing multi-scale organelle & nucleoplasm texture (zero frozen sticker!)
        anchors_np = np.asarray(anchors_arr, dtype=np.float64)
        tex_org = self._sample_texture_morphing(tile_org, outlines_list, anchors_np, looks, morph_times, freq=0.34)
        tex_chr = self._sample_texture_morphing(tile_chrom, outlines_list, anchors_np, looks, morph_times, freq=0.18)

        # Continuous translucent multi-scale granules + tiny bright refractile vesicles with subtle dark ring!
        micro_dark = np.clip(tex_org - 0.34, 0.0, 2.1) * org_density
        micro_bright = np.clip(-tex_org - 0.92, 0.0, 1.8) * org_density
        gran_pos = np.clip(gran_field, 0.0, 1.45) * org_density
        gran_neg = np.clip(-gran_field, 0.0, 1.45) * org_density
        gran_ring = np.clip(_fast_blur(gran_pos, 1.30) - gran_pos, 0.0, 0.8)
        cyto_cloud = body_f * np.clip(1.0 - 0.92 * nm, 0.0, 1.0) * (np.float32(0.42) + np.float32(0.58) * sd_soft)

        # Gossamer translucent lamellipodia with delicate faint translucent ruffled edge (NO dark pencil border!)
        delta = -5.5 * body_f * (1.0 - 0.58 * sd_soft)
        delta -= 25.5 * OPD
        delta += 24.5 * nm
        delta += 13.0 * nuc_in_bright
        delta -= 58.0 * ncl
        delta -= 22.0 * nuc_rim
        delta -= 8.5 * lam_detail * np.clip(1.0 - 0.50 * sd_soft, 0.24, 1.0)
        delta += 6.5 * ruf_light * np.clip(1.0 - 0.55 * sd_soft, 0.22, 1.0)
        delta -= 36.0 * micro_dark
        delta += 20.0 * micro_bright
        delta -= 42.0 * gran_neg
        delta += 54.0 * gran_pos
        delta -= 20.0 * gran_ring
        delta -= tex_chr * (3.0 * nm + 3.2 * cyto_cloud)
        delta -= 22.0 * fibers
        delta += 445.0 * outer_halo
        delta -= 24.0 * inner_rim
        return delta

    def _fibroblast_optical_fields(
        self,
        insts: List[Tuple[CellBase, _CellLook, Dict[str, object]]],
        scale: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Synthesize physical viewport-space (opd, absorb, scatter) of polarized fibroblasts."""
        h, w = self.height, self.width
        tile_chrom, tile_org, _tiles_fib = self._ensure_fibroblast_tiles()
        body_polys: List[np.ndarray] = []
        soma_polys: List[np.ndarray] = []
        dome_polys: List[np.ndarray] = []
        dome_inner_polys: List[np.ndarray] = []
        org_cloud_polys: List[np.ndarray] = []
        nuc_polys: List[np.ndarray] = []
        nuc_inner_polys: List[np.ndarray] = []
        lam_arcs: List[Tuple[np.ndarray, float]] = []
        ruf_arcs: List[Tuple[np.ndarray, float]] = []
        ruf_in_arcs: List[Tuple[np.ndarray, float]] = []
        outlines_list: List[np.ndarray] = []
        anchors_arr: List[np.ndarray] = []
        looks: List[_CellLook] = []
        morph_times: List[float] = []
        gran_chunks: List[np.ndarray] = []

        for _c, lk, g in insts:
            b_pts = g["body"]
            body_polys.append(np.rint(b_pts).astype(np.int32))
            soma_polys.append(np.rint(g["soma"]).astype(np.int32))
            d_pts = g["dome"]
            nc = g["ncent"]
            dome_polys.append(np.rint(d_pts).astype(np.int32))
            dome_inner_polys.append(np.rint(nc + 0.56 * (d_pts - nc)).astype(np.int32))
            org_cloud_polys.append(np.rint(g["org_cloud"]).astype(np.int32))
            n_pts = g["nucleus"]
            nuc_polys.append(np.rint(n_pts).astype(np.int32))
            nuc_inner_polys.append(np.rint(nc + 0.56 * (n_pts - nc)).astype(np.int32))
            for seg_pts, seg_w in g["lam_arcs"]:
                lam_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            for seg_pts, seg_w in g["ruffle_arcs"]:
                ruf_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            for seg_pts, seg_w in g["ruffle_arcs_inner"]:
                ruf_in_arcs.append((np.rint(seg_pts).astype(np.int32), float(seg_w)))
            outlines_list.append(b_pts)
            anchors_arr.append(nc)
            looks.append(lk)
            morph_times.append(float(g.get("morph_time", 0.0)))
            gran_chunks.append(g["granules"])

        s_blur = max(1.0, scale * 0.78)

        # 1) Union cell footprint + cell-cell overlap height accumulation
        body_u8 = self._u8_a
        body_u8.fill(0)
        body_acc = self._f32_acc
        body_acc.fill(0.0)
        roi_scratch = self._u8_e
        for poly in body_polys:
            x0 = max(0, int(poly[:, 0].min()) - 1)
            y0 = max(0, int(poly[:, 1].min()) - 1)
            x1 = min(w, int(poly[:, 0].max()) + 2)
            y1 = min(h, int(poly[:, 1].max()) + 2)
            if x1 > x0 and y1 > y0:
                sub_roi = roi_scratch[: y1 - y0, : x1 - x0]
                sub_roi.fill(0)
                cv2.fillPoly(sub_roi, [poly - np.array([x0, y0], dtype=np.int32)], 255, lineType=cv2.LINE_AA)
                np.maximum(body_u8[y0:y1, x0:x1], sub_roi, out=body_u8[y0:y1, x0:x1])
                body_acc[y0:y1, x0:x1] += sub_roi * np.float32(1.0 / 255.0)
        body_f = body_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        outer_mask = np.clip(np.float32(1.0) - np.float32(0.96) * body_f, 0.0, 1.0)

        # 2) Continuous 3D fibroblast thickness heightmap:
        #    gossamer lamellipodium (~0.14) -> thick soma/spindle (~0.62) -> nuclear dome (~1.05)
        sd_u8 = self._u8_b
        sd_u8.fill(0)
        _fill_polys_union(sd_u8, soma_polys, 152)
        _fill_polys_union(sd_u8, dome_polys, 214)
        _fill_polys_union(sd_u8, dome_inner_polys, 255)
        sd_soft = _fast_blur(sd_u8.astype(np.float32) * np.float32(1.0 / 255.0), 2.45 * s_blur)

        overlap_f = np.clip(body_acc - np.float32(1.0), 0.0, 2.0) * body_f
        opd = np.minimum(
            np.float32(1.30),
            body_f * (np.float32(0.14) + np.float32(0.88) * sd_soft) + np.float32(0.24) * overlap_f,
        )
        absorb = body_f * (np.float32(0.02) + np.float32(0.085) * sd_soft)
        scatter = np.zeros((h, w), dtype=np.float32)

        # 3) Lamellipodium leading edge ruffles & radial micro-ribs
        lam_u8 = self._u8_c
        lam_u8.fill(0)
        th_lam = max(1, int(round(0.85 * scale)))
        for seg_pts, seg_w in lam_arcs:
            val = min(215, max(55, int(round((0.46 + 0.54 * seg_w) * 190.0))))
            cv2.polylines(lam_u8, [seg_pts], False, val, th_lam, lineType=cv2.LINE_AA)
        for seg_pts, seg_w in ruf_arcs:
            val = min(145, max(35, int(round(seg_w * 135.0))))
            cv2.polylines(lam_u8, [seg_pts], False, val, th_lam, lineType=cv2.LINE_AA)
        for seg_pts, seg_w in ruf_in_arcs:
            val = min(115, max(25, int(round(seg_w * 105.0))))
            cv2.polylines(lam_u8, [seg_pts], False, val, 1, lineType=cv2.LINE_AA)
        for _c, _lk, g in insts:
            for p0, p1 in g["radial_ribs"]:
                cv2.line(
                    lam_u8,
                    (int(round(p0[0] * 4.0)), int(round(p0[1] * 4.0))),
                    (int(round(p1[0] * 4.0)), int(round(p1[1] * 4.0))),
                    78,
                    1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        lam_detail = _fast_blur(lam_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.45 * s_blur)
        opd += np.float32(0.11) * lam_detail * np.clip(np.float32(1.0) - np.float32(0.45) * sd_soft, 0.25, 1.0)
        scatter += np.float32(0.32) * lam_detail

        # 4) Ovoid nucleus dome + razor-thin nuclear envelope rim + dense irregular nucleoli
        nuc_u8 = self._u8_d
        nuc_u8.fill(0)
        _fill_polys_union(nuc_u8, nuc_polys, 208)
        _fill_polys_union(nuc_u8, nuc_inner_polys, 255)
        nm = np.minimum(_fast_blur(nuc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.42 * s_blur), 1.0) * body_f

        nrim_u8 = self._u8_c
        nrim_u8.fill(0)
        cv2.polylines(nrim_u8, nuc_polys, True, 255, 1, lineType=cv2.LINE_AA)
        nuc_rim = nrim_u8.astype(np.float32) * np.float32(1.0 / 255.0) * body_f

        ncl_u8 = self._u8_d
        ncl_u8.fill(0)
        for _c, _lk, g in insts:
            for nx, ny, nrad, nasp, nang, ndk in g["nucleoli"]:
                if nrad < 0.65:
                    continue
                rx_sub = max(3, int(round(nrad * 4.0)))
                ry_sub = max(3, int(round(nrad * nasp * 4.0)))
                v_ncl = min(255, max(105, int(round(ndk * 238.0))))
                cv2.ellipse(
                    ncl_u8,
                    (int(round(nx * 4.0)), int(round(ny * 4.0))),
                    (rx_sub, ry_sub),
                    nang,
                    0.0,
                    360.0,
                    v_ncl,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        ncl = _fast_blur(ncl_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.42 * max(1.0, scale * 0.56)) * nm

        opd += np.float32(0.14) * nm + np.float32(0.18) * nuc_rim + np.float32(0.38) * ncl
        absorb += np.float32(0.11) * nuc_rim + np.float32(0.24) * ncl
        scatter += np.float32(0.34) * nuc_rim + np.float32(0.62) * ncl

        # 5) Perinuclear organelle cloud + refractile lipid droplets
        oc_u8 = self._u8_c
        oc_u8.fill(0)
        _fill_polys_union(oc_u8, org_cloud_polys, 255)
        org_cloud_f = _fast_blur(oc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 3.8 * s_blur)
        nuc_halo = _fast_blur(nm, 4.4 * s_blur) * np.clip(np.float32(1.0) - np.float32(0.96) * nm, 0.0, 1.0)
        peri_mask = body_f * np.clip(np.float32(1.0) - np.float32(0.96) * nm, 0.0, 1.0) * np.clip((sd_soft - np.float32(0.10)) * np.float32(1.75), 0.0, 1.0)
        org_density = peri_mask * np.clip(np.float32(0.32) + np.float32(0.68) * org_cloud_f + np.float32(0.72) * nuc_halo, 0.0, 1.32)

        gran_buf = self._f32_gran
        gran_buf.fill(0.0)
        if gran_chunks:
            all_g = np.vstack(gran_chunks)
            gx = all_g[:, 0]
            gy = all_g[:, 1]
            pol = all_g[:, 2].astype(np.float32)
            valid = (gx >= 1.0) & (gx < w - 1.0) & (gy >= 1.0) & (gy < h - 1.0)
            ix = np.rint(gx[valid]).astype(np.int32)
            iy = np.rint(gy[valid]).astype(np.int32)
            gran_buf[iy, ix] = pol[valid]
            gran_field = _fast_blur(gran_buf, 0.48)
        else:
            gran_field = gran_buf

        anchors_np = np.asarray(anchors_arr, dtype=np.float64)
        tex_org = self._sample_texture_morphing(tile_org, outlines_list, anchors_np, looks, morph_times, freq=0.34)
        tex_chr = self._sample_texture_morphing(tile_chrom, outlines_list, anchors_np, looks, morph_times, freq=0.18)

        micro_dark = np.clip(tex_org - np.float32(0.34), 0.0, 2.1) * org_density
        micro_bright = np.clip(-tex_org - np.float32(0.92), 0.0, 1.8) * org_density
        gran_pos = np.clip(gran_field, 0.0, 1.45) * org_density
        gran_neg = np.clip(-gran_field, 0.0, 1.45) * org_density

        opd += (
            np.float32(0.17) * micro_dark
            - np.float32(0.13) * micro_bright
            + np.float32(0.22) * gran_neg
            - np.float32(0.18) * gran_pos
            + np.float32(0.025) * tex_chr * body_f
        )
        absorb += np.float32(0.10) * micro_dark + np.float32(0.13) * gran_neg
        scatter += (
            np.float32(0.55) * micro_dark
            + np.float32(0.75) * micro_bright
            + np.float32(0.65) * gran_neg
            + np.float32(0.92) * gran_pos
        )

        # 6) Retraction fibers & filopodia
        fib_u8 = self._u8_c
        fib_u8.fill(0)
        fib_s0: List[np.ndarray] = []
        fib_s1: List[np.ndarray] = []
        fib_s2: List[np.ndarray] = []
        for _c, _lk, g in insts:
            for pts, _alpha in g["retract_fibers"]:
                ip = np.rint(pts * 4.0).astype(np.int32)
                if len(ip) >= 5:
                    fib_s0.append(ip[:3])
                    fib_s1.append(ip[2:5])
                    fib_s2.append(ip[4:])
                else:
                    fib_s1.append(ip)
            for pts, _alpha in g["filopodia"]:
                ip = np.rint(pts * 4.0).astype(np.int32)
                if len(ip) >= 5:
                    fib_s0.append(ip[:3])
                    fib_s1.append(ip[2:5])
                    fib_s2.append(ip[4:])
                else:
                    fib_s1.append(ip)
        if fib_s2:
            cv2.polylines(fib_u8, fib_s2, False, 52, 1, lineType=cv2.LINE_AA, shift=2)
        if fib_s1:
            cv2.polylines(fib_u8, fib_s1, False, 118, 1, lineType=cv2.LINE_AA, shift=2)
        if fib_s0:
            cv2.polylines(fib_u8, fib_s0, False, 188, 1, lineType=cv2.LINE_AA, shift=2)
        fibers = fib_u8.astype(np.float32) * np.float32(1.0 / 255.0) * outer_mask
        opd += np.float32(0.16) * fibers
        absorb += np.float32(0.05) * fibers
        scatter += np.float32(0.45) * fibers

        return opd, np.clip(absorb, 0.0, None), np.clip(scatter, 0.0, None)

    def render_transmitted_fields(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float] = (0.0, 0.0),
        focal_plane: float = 0.0,
        world_size: Tuple[float, float] | None = None,
        scale: float | None = None,
    ):
        """Return viewport-space ``OpticalPathField(opd, absorb, scatter, scale)``
        for unified rig-level BF / Phase / DIC / Darkfield synthesis."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        h, w = self.height, self.width
        eff_scale = float(self.objective) / 10.0 if scale is None else float(scale)

        # Gentle glass culture-dish substrate micro-texture (world-anchored)
        n = self._tile_substrate.shape[0]
        ox = int(round(float(camera_offset[0])))
        oy = int(round(float(camera_offset[1])))
        ix = (np.arange(w) + ox) % n
        iy = (np.arange(h) + oy) % n
        opd = (self._tile_substrate[iy[:, None], ix[None, :]] * np.float32(0.008)).astype(np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        if not cells:
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=eff_scale)

        if all(hasattr(c, "build_fibroblast_geometry") for c in cells):
            insts = self._collect_fibroblast_instances(cells, camera_offset, world_size, eff_scale, mode=0)
            if insts:
                c_opd, c_abs, c_scat = self._fibroblast_optical_fields(insts, eff_scale)
                opd = opd + c_opd
                absorb = absorb + c_abs
                scatter = scatter + c_scat
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=eff_scale)

        # Generic vertex-based cells (normal / drug / cycle)
        visible = self._get_visible_cells(cells, camera_offset)
        if visible:
            bodies, nuclei, _centers, ncent, nrad, looks = self._build_geometry(visible, camera_offset)
            body_polys = _scaled_polys(bodies, _centers, 1.0)
            nuc_polys = _scaled_polys(nuclei, ncent, 1.0)
            dome, mask_f = self._thickness_field(bodies, ncent, body_polys)
            nm = self._nucleus_dome(nuclei, ncent, nuc_polys) * mask_f
            ncl = self._nucleoli_field(looks, ncent, nrad) * nm
            nrim_u8 = self._u8_c
            nrim_u8.fill(0)
            cv2.polylines(nrim_u8, nuc_polys, True, 255, 1, lineType=cv2.LINE_AA)
            nuc_rim = nrim_u8.astype(np.float32) * np.float32(1.0 / 255.0) * mask_f

            opd = opd + np.float32(0.85) * dome + np.float32(0.14) * nm + np.float32(0.16) * nuc_rim + np.float32(0.32) * ncl
            absorb = absorb + np.float32(0.08) * dome + np.float32(0.10) * nuc_rim + np.float32(0.22) * ncl
            scatter = scatter + np.float32(0.25) * nuc_rim + np.float32(0.55) * ncl
            if abs(eff_scale - 1.0) > 1e-3:
                crop_dim = max(4, int(round(w / eff_scale)))
                my, mx = h // 2, w // 2
                half = crop_dim // 2
                opd = cv2.resize(opd[my - half:my + half, mx - half:mx + half], (w, h), interpolation=cv2.INTER_LINEAR)
                absorb = cv2.resize(absorb[my - half:my + half, mx - half:mx + half], (w, h), interpolation=cv2.INTER_LINEAR)
                scatter = cv2.resize(scatter[my - half:my + half, mx - half:mx + half], (w, h), interpolation=cv2.INTER_LINEAR)

        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=eff_scale)

    def _render_fibroblast_nuclei(
        self,
        cells: Sequence[CellBase],
        camera_offset: Tuple[float, float],
        focal_plane: float,
        world_size: Tuple[float, float] | None = None,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Razor-crisp royal-blue DAPI nuclear chromatin with native-resolution stippling & chromocenters."""
        h, w = self.height, self.width
        tile_chrom, _, _ = self._ensure_fibroblast_tiles()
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
            morph_times_n: List[float] = []
            vals: List[float] = []

            for c, lk, g in insts:
                n_pts = g["nucleus"]
                nc = g["ncent"]
                nuc_polys.append(np.rint(n_pts).astype(np.int32))
                nuc_inner.append(np.rint(nc + 0.68 * (n_pts - nc)).astype(np.int32))
                nuc_outlines.append(n_pts)
                ncents.append(nc)
                looks.append(lk)
                morph_times_n.append(float(g.get("morph_time", 0.0)))
                vals.append(float(c.nucleus_fluorescence) * lk.expr[1])

            s_edge = 0.28 if scale < 1.5 else 0.38
            v_arr = np.asarray(vals, dtype=np.float64) / _EXPR_MAX
            canvas = self._u8_a
            canvas.fill(0)
            _paint_values(canvas, nuc_polys, v_arr)
            nd = _fast_blur(canvas.astype(np.float32) * np.float32(1.0 / 255.0), s_edge) * _EXPR_MAX

            # True 3D ellipsoidal dome brightness falloff (bright luminous center -> crisp smooth rim!)
            dome_u8 = self._u8_e
            dome_u8.fill(0)
            _fill_polys_union(dome_u8, nuc_inner, 255)
            dome_s = _fast_blur(dome_u8.astype(np.float32) * np.float32(1.0 / 255.0), 2.4 * max(1.0, scale * 0.72))
            dome_3d = np.float32(0.68) + np.float32(0.38) * np.sqrt(np.clip(dome_s, 0.0, 1.0))

            rim_u8 = self._u8_c
            rim_u8.fill(0)
            cv2.polylines(rim_u8, nuc_polys, True, 255, 1, lineType=cv2.LINE_AA)
            nuc_rim = _fast_blur(rim_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.34) * (nd > 0.08)

            cc_u8 = self._u8_d
            cc_u8.fill(0)
            for _c, _lk, g in insts:
                for cx_c, cy_c, crad, cstr in g["chromocenters"]:
                    r_sub = max(2, int(round(crad * 4.0)))
                    v_cc = min(235, max(85, int(cstr * 215.0)))
                    cv2.circle(
                        cc_u8,
                        (int(round(cx_c * 4.0)), int(round(cy_c * 4.0))),
                        r_sub,
                        v_cc,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )
            cc_f = _fast_blur(cc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.36 if scale < 1.5 else 0.48)

            ncl_u8 = self._u8_b
            ncl_u8.fill(0)
            for _c, _lk, g in insts:
                for nx, ny, nrad, nasp, nang, ndk in g["nucleoli"]:
                    if nrad < 0.65:
                        continue
                    rx_sub = max(3, int(round(nrad * 4.0)))
                    ry_sub = max(3, int(round(nrad * nasp * 4.0)))
                    v_ncl = min(245, max(120, int(round(ndk * 230.0))))
                    cv2.ellipse(
                        ncl_u8,
                        (int(round(nx * 4.0)), int(round(ny * 4.0))),
                        (rx_sub, ry_sub),
                        nang,
                        0.0,
                        360.0,
                        v_ncl,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )
            ncl = _fast_blur(ncl_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.45 if scale < 1.5 else 0.62)
            # Subtly brighter perinucleolar heterochromatin rim around rounded dark-blue nucleolar voids!
            ncl_ring = np.clip(_fast_blur(ncl, 1.55 * max(1.0, scale * 0.65)) - ncl, 0.0, 0.65)

            tex = self._sample_texture_morphing(
                tile_chrom,
                nuc_outlines,
                np.asarray(ncents, dtype=np.float64),
                looks,
                morph_times_n,
                freq=0.15,
            )
            # Fine granular chromatin + perinucleolar heterochromatin rim + luminous 3D dome shading
            chromatin = np.clip(
                np.float32(0.92)
                + np.float32(0.12) * tex
                + np.float32(0.24) * cc_f
                + np.float32(0.28) * ncl_ring
                + np.float32(0.08) * nuc_rim,
                0.70,
                1.36,
            )
            sig = self.H2B_LEVEL * nd * dome_3d * (np.float32(1.0) - np.float32(0.50) * ncl) * chromatin
            sig += np.float32(0.045) * _fast_blur(sig, 2.8 * max(1.0, scale * 0.55))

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
        """Lush, velvety silky F-actin / Phalloidin / Lifeact-mScarlet3 cytoskeleton fluorescence.

        Eliminates wireframe borders & ruler-straight string-art:
          - 48-68 ultra-fine low-opacity curving ventral stress fibers arranged
            in coherent parallel/fanning sheets across 3 additive layers, softly
            tone-compressed BEFORE scaling so overlaps glow rich fiery copper/red-orange
            with crisp dynamic range and zero garish yellow-white clipping.
          - Deep smoky dark-umber cytoplasmic troughs + near-complete basal nuclear
            exclusion so DAPI stays pure deep royal-sapphire blue with only 2-4 crisp
            faint apical actin-cap filaments sweeping over the nucleus.
          - Signature 3-zone leading lamellipodium: (1) bright finely scalloped
            Arp2/3 ruffled leading rim, (2) darker lamella transition crossed by
            delicate radial micro-ribs & 2-3 crisp curved transverse dorsal arcs,
            (3) bright elongated focal-adhesion streaks + spiky filopodial tufts.
        """
        h, w = self.height, self.width
        _, tile_org, tiles_fib = self._ensure_fibroblast_tiles()
        img = np.full((h, w), self.FLUO_BG, dtype=np.float32)

        labeled = [c for c in cells if np.any(c.membrane_fluorescence > 0.0)]
        if not labeled:
            return img.astype(np.uint8)

        for ks, op, group in self._group_by_focus(labeled, focal_plane):
            insts = self._collect_fibroblast_instances(group, camera_offset, world_size, scale, mode=2)
            if not insts:
                continue

            body_polys: List[np.ndarray] = []
            soma_polys: List[np.ndarray] = []
            nuc_polys: List[np.ndarray] = []
            nuc_inner: List[np.ndarray] = []
            outlines_list: List[np.ndarray] = []
            ncents: List[np.ndarray] = []
            looks: List[_CellLook] = []
            angles_list: List[float] = []
            morph_times_m: List[float] = []
            e_norms: List[float] = []

            for c, lk, g in insts:
                body_polys.append(np.rint(g["body"]).astype(np.int32))
                soma_polys.append(np.rint(g["soma"]).astype(np.int32))
                n_pts = g["nucleus"]
                nc = g["ncent"]
                nuc_polys.append(np.rint(n_pts).astype(np.int32))
                nuc_inner.append(np.rint(nc + 0.62 * (n_pts - nc)).astype(np.int32))
                outlines_list.append(g["body"])
                ncents.append(nc)
                looks.append(lk)
                angles_list.append(float(g["angle"]))
                morph_times_m.append(float(g.get("morph_time", 0.0)))
                fl = float(np.mean(c.membrane_fluorescence))
                e_norms.append((fl * lk.expr[2]) / _EXPR_MAX)

            e_arr = np.asarray(e_norms, dtype=np.float64)
            # Silky high-NA optical PSF (crisp gossamer filaments, never aliased pixel wires!)
            s_sharp = 0.34 if scale < 1.5 else 0.44
            s_blur = max(1.0, scale * 0.68)

            # 1) Cytoplasmic G-actin footprint + soma mask (for darker lamella transition zone)
            fill = self._u8_a
            fill.fill(0)
            _paint_values(fill, body_polys, e_arr)
            fill_f = _fast_blur(fill.astype(np.float32) * np.float32(_EXPR_MAX / 255.0), 0.30 * s_blur)
            body_mask = (fill > 0).astype(np.float32)

            soma_u8 = self._u8_d
            soma_u8.fill(0)
            _fill_polys_union(soma_u8, soma_polys, 255)
            soma_f = _fast_blur(soma_u8.astype(np.float32) * np.float32(1.0 / 255.0), 2.4 * s_blur)
            # Smooth continuous lamella transition (ZERO dark moat behind leading rim!)
            lamella_dim = np.float32(0.82) + np.float32(0.18) * soma_f

            # 2) Clean basal nuclear exclusion void (tight crisp edge -> zero orange bleed into DAPI!)
            nuc_u8 = self._u8_b
            nuc_u8.fill(0)
            _fill_polys_union(nuc_u8, nuc_polys, 212)
            _fill_polys_union(nuc_u8, nuc_inner, 255)
            nm = np.minimum(_fast_blur(nuc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.42 * s_blur), 1.0)

            # 3) Razor-sharp 1-pixel silky stress fibers + focal adhesions + transverse arcs + radial ribs
            sf_soft_u8 = self._u8_e
            sf_mid_u8 = self._u8_c
            sf_soft_u8.fill(0)
            sf_mid_u8.fill(0)

            th_hair = 1
            th_fa = max(1, int(round(1.05 * scale)))

            sc_chunks: List[np.ndarray] = []
            sw_chunks: List[np.ndarray] = []
            cap_chunks: List[np.ndarray] = []
            fa_chunks: List[np.ndarray] = []
            tr_polys: List[np.ndarray] = []
            rib_segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            for (_c, _lk, g), ev in zip(insts, e_norms):
                if ev <= 0.01:
                    continue
                sc_arr = g["stress_curves_arr"]
                if len(sc_arr):
                    sc_chunks.append(sc_arr)
                    sw_chunks.append(g["stress_weights_arr"] * ev)
                cap_arr = g["dorsal_cap_arr"]
                if len(cap_arr):
                    cap_chunks.append(cap_arr)
                fa_arr = g["fa_arr"]
                if len(fa_arr):
                    fa_chunks.append(fa_arr)
                for seg_pts, _seg_w in g["transverse_arcs"]:
                    tr_polys.append(np.rint(seg_pts * 4.0).astype(np.int32))
                rib_segs.extend(g["radial_ribs"])

            if sc_chunks:
                all_sc = np.rint(np.concatenate(sc_chunks, axis=0) * 4.0).astype(np.int32)
                all_sw = np.concatenate(sw_chunks, axis=0)
                b0 = all_sw < 0.28
                b1 = (all_sw >= 0.28) & (all_sw < 0.50)
                b2 = (all_sw >= 0.50) & (all_sw < 0.76)
                b3 = all_sw >= 0.76
                if np.any(b0):
                    cv2.polylines(sf_soft_u8, list(all_sc[b0]), False, 78, th_hair, lineType=cv2.LINE_AA, shift=2)
                if np.any(b1):
                    cv2.polylines(sf_soft_u8, list(all_sc[b1]), False, 142, th_hair, lineType=cv2.LINE_AA, shift=2)
                if np.any(b2):
                    cv2.polylines(sf_mid_u8, list(all_sc[b2]), False, 152, th_hair, lineType=cv2.LINE_AA, shift=2)
                if np.any(b3):
                    cv2.polylines(sf_mid_u8, list(all_sc[b3]), False, 224, th_hair, lineType=cv2.LINE_AA, shift=2)

            if fa_chunks:
                all_fa = np.rint(np.concatenate(fa_chunks, axis=0) * 4.0).astype(np.int32)
                cv2.polylines(sf_mid_u8, list(all_fa), False, 174, 1, lineType=cv2.LINE_AA, shift=2)

            # Strictly clip ALL internal ventral stress fibers & tip FAs to cell footprint!
            zero_bg = fill == 0
            sf_soft_u8[zero_bg] = 0
            sf_mid_u8[zero_bg] = 0

            # Slender concave cortical cables + smooth 3-segment progressively fading filopodia & retraction splines!
            conc_polys: List[np.ndarray] = []
            fl_s0: List[np.ndarray] = []
            fl_s1: List[np.ndarray] = []
            fl_s2: List[np.ndarray] = []
            for (_c, _lk, g), ev in zip(insts, e_norms):
                if ev <= 0.01:
                    continue
                for seg_pts, _seg_w in g["concave_arcs"]:
                    conc_polys.append(np.rint(seg_pts * 4.0).astype(np.int32))
                for pts, _alpha in g["retract_fibers"]:
                    ip = np.rint(pts * 4.0).astype(np.int32)
                    if len(ip) >= 5:
                        fl_s0.append(ip[:3])
                        fl_s1.append(ip[2:5])
                        fl_s2.append(ip[4:])
                    else:
                        fl_s1.append(ip)
                for pts, _alpha in g["filopodia"]:
                    ip = np.rint(pts * 4.0).astype(np.int32)
                    if len(ip) >= 5:
                        fl_s0.append(ip[:3])
                        fl_s1.append(ip[2:5])
                        fl_s2.append(ip[4:])
                    else:
                        fl_s1.append(ip)

            if conc_polys:
                cv2.polylines(sf_mid_u8, conc_polys, False, 178, 1, lineType=cv2.LINE_AA, shift=2)
            if fl_s2:
                cv2.polylines(sf_soft_u8, fl_s2, False, 44, 1, lineType=cv2.LINE_AA, shift=2)
            if fl_s1:
                cv2.polylines(sf_soft_u8, fl_s1, False, 102, 1, lineType=cv2.LINE_AA, shift=2)
            if fl_s0:
                cv2.polylines(sf_soft_u8, fl_s0, False, 162, 1, lineType=cv2.LINE_AA, shift=2)

            sf_soft_f = _fast_blur(sf_soft_u8.astype(np.float32) * np.float32(1.0 / 255.0), s_sharp) * _EXPR_MAX
            sf_mid_f = _fast_blur(sf_mid_u8.astype(np.float32) * np.float32(1.0 / 255.0), s_sharp) * _EXPR_MAX

            # Faint discrete apical actin-cap filaments sweeping cleanly over the nuclear dome
            cap_u8 = self._u8_d
            cap_u8.fill(0)
            if cap_chunks:
                all_cap = np.rint(np.concatenate(cap_chunks, axis=0) * 4.0).astype(np.int32)
                cv2.polylines(cap_u8, list(all_cap), False, 92, 1, lineType=cv2.LINE_AA, shift=2)
                cap_u8[zero_bg] = 0
            cap_f = _fast_blur(cap_u8.astype(np.float32) * np.float32(1.0 / 255.0), s_sharp + 0.06) * _EXPR_MAX

            # 4) Crisp, organically scalloped, patchy Arp2/3 ruffled leading edge (ZERO murky border & ZERO onion rings!)
            lam_u8 = self._u8_d
            lam_u8.fill(0)
            th_lam = max(1, int(round(1.70 * scale)))
            th_ruf = max(1, int(round(1.20 * scale)))
            for (_c, _lk, g), ev in zip(insts, e_norms):
                if ev <= 0.01:
                    continue
                for seg_pts, seg_w in g["lam_arcs"]:
                    v_lam = min(225, max(0, int(ev * (0.42 + 0.68 * seg_w) * 198.0)))
                    if v_lam > 0:
                        cv2.polylines(
                            lam_u8,
                            [np.rint(seg_pts * 4.0).astype(np.int32)],
                            False,
                            v_lam,
                            th_lam,
                            lineType=cv2.LINE_AA,
                            shift=2,
                        )
                for seg_pts, seg_w in g["ruffle_arcs"]:
                    v_ruf = min(135, max(0, int(ev * (0.32 + 0.54 * seg_w) * 112.0)))
                    if v_ruf > 0:
                        cv2.polylines(
                            lam_u8,
                            [np.rint(seg_pts * 4.0).astype(np.int32)],
                            False,
                            v_ruf,
                            th_ruf,
                            lineType=cv2.LINE_AA,
                            shift=2,
                        )
            if tr_polys:
                cv2.polylines(lam_u8, tr_polys, False, 56, max(1, th_ruf), lineType=cv2.LINE_AA, shift=2)

            lam_sigma = 0.88 if scale < 1.5 else 1.22
            lam_f = (
                _fast_blur(lam_u8.astype(np.float32) * np.float32(1.0 / 255.0), lam_sigma)
                * _EXPR_MAX
                * np.clip(0.28 + 0.72 * body_mask, 0.0, 1.0)
            )

            # 5) Living, morphing oriented fibrous cytoplasmic texture + velvety Arp2/3 meshwork!
            anchors_np = np.asarray(ncents, dtype=np.float64)
            tex_fib = self._sample_oriented_texture_morphing(
                tiles_fib, outlines_list, anchors_np, looks, angles_list, morph_times_m, freq=0.22
            )
            tex_org = self._sample_texture_morphing(
                self._tile_nuc, outlines_list, anchors_np, looks, morph_times_m, freq=0.24
            )
            tex_speck = self._sample_texture_morphing(
                tile_org, outlines_list, anchors_np, looks, morph_times_m, freq=0.30
            )

            # Velvety crimson-to-copper cytoplasmic G-actin haze + semi-transparent ~16% dorsal nuclear overlap!
            speck_hi = np.clip(-tex_speck - 0.80, 0.0, 1.5) * np.float32(0.14)
            veil_mod = np.clip(0.86 + 0.30 * tex_fib + 0.16 * tex_org + speck_hi, 0.40, 1.58)
            sheet = fill_f * (np.float32(0.165) * veil_mod * lamella_dim) * (np.float32(1.0) - np.float32(0.83) * nm)

            # Silky coherent parallel ventral stress fibers + translucent apical cap
            sf_comb = (np.float32(0.46) * sf_soft_f + np.float32(0.68) * sf_mid_f) * np.clip(
                np.float32(0.94) + np.float32(0.22) * tex_org, 0.58, 1.32
            )
            cytoskel = sf_comb * (np.float32(1.0) - np.float32(0.82) * nm) + np.float32(0.26) * cap_f * (
                np.float32(0.32) + np.float32(0.68) * nm
            )

            # Crisp patchy Arp2/3 scalloped leading edge (glows organically on ruffle crests!)
            ruffle_patch = np.clip(
                np.float32(0.44) + np.float32(0.84) * np.clip(tex_org + np.float32(0.45), 0.0, 1.32) + np.float32(0.26) * tex_speck,
                0.24,
                1.42,
            )
            raw_actin = sheet + np.float32(0.76) * cytoskel + np.float32(0.48) * lam_f * ruffle_patch
            comp_actin = (np.float32(1.56) * raw_actin) / (np.float32(1.0) + np.float32(0.58) * raw_actin)
            sig = self.MEMBRANE_LEVEL * comp_actin
            sig += np.float32(0.055) * _fast_blur(sig, 3.2 * s_blur)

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
