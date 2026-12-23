"""
VoronoiSim — Confluent tissue simulation.

Implements the SimBase interface so it works with SimulationBridge and
all existing pymmcore devices without any changes.

Usage via SimulationBridge:
    sim = VoronoiSim(width=1024, height=1024, n_cells=200, seed=42)
    bridge = SimulationBridge(sim)
"""

import math
import time
import numpy as np
import cv2
from scipy.spatial import Voronoi
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import (
    fast_blur as _fast_blur,
    make_periodic_tile as _make_periodic_tile,
)
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.nuclear_texture import render_textured_nuclei
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ── Cached periodic texture tiles ─────────────────────────────────────────

_NUC_VERTS = 32
_NUC_ANGLES = np.linspace(0.0, 2.0 * np.pi, _NUC_VERTS, endpoint=False)
_NUC_COS = np.cos(_NUC_ANGLES)
_NUC_SIN = np.sin(_NUC_ANGLES)

# Tile side in world pixels; cached per internal_scale (pre-tiled 2x2 for O(1) slices)
_TILE_WORLD_PX = 128
_TILE_CACHE: dict[int, dict[str, np.ndarray]] = {}

# Precomputed edge subdivision interpolation weights (avoids per-edge np.linspace overhead)
_SUBDIV_T: dict[int, np.ndarray] = {
    k: np.linspace(0.0, 1.0, k, endpoint=False, dtype=np.float64)[:, None]
    for k in range(1, 16)
}
_SUBDIV_T_CLOSED: dict[int, np.ndarray] = {
    k: np.linspace(0.0, 1.0, k + 1, dtype=np.float64)[:, None]
    for k in range(1, 16)
}


def _clip_polygon_to_box(
    poly: np.ndarray,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> np.ndarray:
    """Exact continuous Sutherland-Hodgman clipping of a 2D polygon to an axis-aligned box.

    Avoids the area/centroid discontinuities caused by naive component-wise
    ``np.clip(verts, ...)`` when Voronoi vertices cross domain boundaries.
    """
    pts = poly
    if len(pts) < 3:
        return pts

    # Fast path: already strictly inside box
    if (
        pts[:, 0].min() >= x_min
        and pts[:, 0].max() <= x_max
        and pts[:, 1].min() >= y_min
        and pts[:, 1].max() <= y_max
    ):
        return pts

    def _clip_halfplane(verts: np.ndarray, axis: int, bound: float, keep_ge: bool) -> np.ndarray:
        m = len(verts)
        if m == 0:
            return verts
        out = []
        s = verts[-1]
        s_in = (s[axis] >= bound) if keep_ge else (s[axis] <= bound)
        for e in verts:
            e_in = (e[axis] >= bound) if keep_ge else (e[axis] <= bound)
            if e_in:
                if not s_in:
                    denom = e[axis] - s[axis]
                    t = (bound - s[axis]) / denom if abs(denom) > 1e-12 else 0.0
                    out.append(s + t * (e - s))
                out.append(e)
            elif s_in:
                denom = e[axis] - s[axis]
                t = (bound - s[axis]) / denom if abs(denom) > 1e-12 else 0.0
                out.append(s + t * (e - s))
            s = e
            s_in = e_in
        if not out:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray(out, dtype=np.float64)

    pts = _clip_halfplane(pts, 0, x_min, True)
    pts = _clip_halfplane(pts, 0, x_max, False)
    pts = _clip_halfplane(pts, 1, y_min, True)
    pts = _clip_halfplane(pts, 1, y_max, False)

    # Deduplicate consecutive near-coincident vertices
    if len(pts) >= 2:
        nxt = np.roll(pts, -1, axis=0)
        keep = np.hypot(pts[:, 0] - nxt[:, 0], pts[:, 1] - nxt[:, 1]) > 1e-6
        pts = pts[keep]
    return pts


def _shift_tile_bilinear(tile2x: np.ndarray, tile_n: int, dx: float, dy: float) -> np.ndarray:
    """Return a (tile_n, tile_n) sub-pixel-smoothly shifted periodic tile.

    Uses exact periodic bilinear interpolation so continuous time-driven
    advection never snaps to integer pixels.
    """
    sx = float(dx) % tile_n
    sy = float(dy) % tile_n
    x0 = int(np.floor(sx))
    y0 = int(np.floor(sy))
    fx = np.float32(sx - x0)
    fy = np.float32(sy - y0)
    omx = np.float32(1.0) - fx
    omy = np.float32(1.0) - fy
    t00 = tile2x[y0:y0 + tile_n, x0:x0 + tile_n]
    t10 = tile2x[y0:y0 + tile_n, x0 + 1:x0 + 1 + tile_n]
    t01 = tile2x[y0 + 1:y0 + 1 + tile_n, x0:x0 + tile_n]
    t11 = tile2x[y0 + 1:y0 + 1 + tile_n, x0 + 1:x0 + 1 + tile_n]
    return (t00 * (omx * omy) + t10 * (fx * omy) + t01 * (omx * fy) + t11 * (fx * fy)).astype(np.float32)


def _sample_morphing_tile(
    tile_a2x: np.ndarray,
    tile_b2x: np.ndarray,
    phase_tile: np.ndarray,
    tile_n: int,
    h: int,
    w: int,
    t: float,
    vel_a: tuple[float, float],
    vel_b: tuple[float, float],
    omega: float,
    phase_amp: float = 1.4,
    ox: int = 0,
    oy: int = 0,
    extra_phase: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize a stationary, locally morphing 2D noise field on (h, w).

    Combines two independent periodic Gaussian noise tiles drifting slowly
    with sub-pixel bilinear interpolation in opposing directions, blended
    via a spatially and temporally varying phase angle:
        F(x, y, t) = cos(theta) * A(x + va*t) + sin(theta) * B(x + vb*t)
    Since cos^2 + sin^2 == 1, the field preserves exact zero mean and unit
    variance at every pixel and time while organically morphing locally.
    """
    a_tile = _shift_tile_bilinear(tile_a2x, tile_n, ox + vel_a[0] * t, oy + vel_a[1] * t)
    b_tile = _shift_tile_bilinear(tile_b2x, tile_n, ox + vel_b[0] * t, oy + vel_b[1] * t)
    ry = (h + tile_n - 1) // tile_n
    rx = (w + tile_n - 1) // tile_n
    p_base = phase_tile[:tile_n, :tile_n]
    if ox or oy:
        p_base = np.roll(np.roll(p_base, oy % tile_n, axis=0), ox % tile_n, axis=1)
    if extra_phase is None:
        # Entire field is periodic with period tile_n: evaluate trig on 1 tile and tile result
        theta_t = p_base * np.float32(phase_amp)
        theta_t += np.float32(omega * t)
        out_tile = np.cos(theta_t)
        out_tile *= a_tile
        np.sin(theta_t, out=theta_t)
        theta_t *= b_tile
        out_tile += theta_t
        return np.tile(out_tile, (ry, rx))[:h, :w]

    a_full = np.tile(a_tile, (ry, rx))[:h, :w]
    b_full = np.tile(b_tile, (ry, rx))[:h, :w]
    p_full = np.tile(p_base, (ry, rx))[:h, :w]
    theta = p_full * np.float32(phase_amp)
    theta += np.float32(omega * t)
    theta += extra_phase
    out = np.cos(theta)
    out *= a_full
    np.sin(theta, out=theta)
    theta *= b_full
    out += theta
    return out


def _get_texture_tiles(internal_scale: int) -> dict[str, np.ndarray]:
    """Return cached 2x2-tiled periodic Fourier noise fields for this scale."""
    s = max(1, int(internal_scale))
    cached = _TILE_CACHE.get(s)
    if cached is not None:
        return cached

    # Generate at base resolution (2 px/world) then resample to internal_scale
    base_res = 2
    bn = _TILE_WORLD_PX * base_res  # 256
    rng = np.random.default_rng(424201)

    t_fine = _make_periodic_tile(bn, 0.85 * base_res, rng)
    t_med = _make_periodic_tile(bn, 3.2 * base_res, rng)
    t_chrom_c = _make_periodic_tile(bn, 2.4 * base_res, rng)
    t_chrom_f = _make_periodic_tile(bn, 0.9 * base_res, rng)
    t_chrom = 0.65 * t_chrom_c + 0.35 * t_chrom_f
    t_chrom = ((t_chrom - t_chrom.mean()) / max(float(t_chrom.std()), 1e-6)).astype(np.float32)
    t_mem = _make_periodic_tile(bn, 2.2 * base_res, rng)

    # Independent companion tiles for smooth local temporal morphing
    rng_b = np.random.default_rng(424202)
    t_fine_b = _make_periodic_tile(bn, 0.85 * base_res, rng_b)
    t_med_b = _make_periodic_tile(bn, 3.2 * base_res, rng_b)
    t_mem_b = _make_periodic_tile(bn, 2.2 * base_res, rng_b)
    t_phase = _make_periodic_tile(bn, 7.5 * base_res, rng_b)

    n = _TILE_WORLD_PX * s
    interp = cv2.INTER_AREA if s < base_res else cv2.INTER_LINEAR

    def _prep(tile: np.ndarray) -> np.ndarray:
        if tile.shape[0] != n:
            tile = cv2.resize(tile, (n, n), interpolation=interp)
        # 2x2 periodic tiling allows zero-copy contiguous bbox slicing
        return np.tile(tile, (2, 2))

    cached = {
        "n": n,
        "cyto_fine": _prep(t_fine),
        "cyto_fine_b": _prep(t_fine_b),
        "cyto_med": _prep(t_med),
        "cyto_med_b": _prep(t_med_b),
        "chromatin": _prep(t_chrom),
        "membrane": _prep(t_mem),
        "membrane_b": _prep(t_mem_b),
        "phase": _prep(t_phase),
    }
    _TILE_CACHE[s] = cached
    return cached


def _tile_full(tile2x: np.ndarray, n: int, h: int, w: int, ox: int = 0, oy: int = 0) -> np.ndarray:
    """Tile a periodic tile cleanly across an (h, w) canvas."""
    base = tile2x[:n, :n]
    ox %= n
    oy %= n
    if ox or oy:
        base = np.roll(np.roll(base, oy, axis=0), ox, axis=1)
    ry = (h + n - 1) // n
    rx = (w + n - 1) // n
    return np.tile(base, (ry, rx))[:h, :w]


def _paint_quantized(canvas: np.ndarray, polys: list, values: np.ndarray,
                     bins: int = 32) -> None:
    """Fill polygons with per-polygon values in [0, 1] using batched cv2 calls."""
    if not polys:
        return
    q = np.clip(np.rint(np.asarray(values, dtype=np.float32) * bins), 0, bins).astype(np.int32)
    for k in np.unique(q):
        if k <= 0:
            continue
        group = [polys[idx] for idx in np.flatnonzero(q == k)]
        cv2.fillPoly(canvas, group, int(round(k * 255.0 / bins)), lineType=cv2.LINE_AA)


class VoronoiSim(SimBase):
    """Confluent tissue simulation compatible with SimulationBridge.

    Generates a static Voronoi-tessellated tissue that supports:
    - Stage position (camera_offset) for viewport panning
    - Objective switching (10x/20x/40x with crop and rescale)
    - Channel switching (brightfield / nucleus / membrane)
    - Exposure and intensity scaling
    """

    wellplate_tiling: str | None = "mirror"

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        n_cells: int = 200,
        cell_type: str = "voronoi",
        viewport_width: int = 512,
        viewport_height: int = 512,
        base_radius: float = 20.0,
        seed: int = 42,
        jitter: float = 0.7,
        nucleus_fraction: float = 0.3,
        textured_nuclei: bool = True,
        membrane_ruffle: float = 0.0,
        internal_scale: int = 4,
        twin_stain_mode: bool = False,
        **kwargs,
    ):
        super().__init__(
            width=width, height=height,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("mScarlet3(569/592)", "GREEN"): 2,    # membrane
            },
        )

        self.n_cells = n_cells
        self.cell_type = cell_type
        self.base_radius = base_radius
        self.seed = seed
        self.textured_nuclei = textured_nuclei
        self.membrane_ruffle = membrane_ruffle
        # Twin-stain mode: when True, the membrane channel renders the
        # SAME nucleus content as the nucleus channel, just routed through
        # the membrane filter (mScarlet3 instead of SCFP2). Both channels
        # show identical features at identical underlying world positions
        # so any shift the agent measures between them is pure chromatic
        # aberration (LCA + axial), not biology. Used by ch605 colocali-
        # zation challenge to test chromatic-aware registration.
        self.twin_stain_mode = twin_stain_mode
        self._last_time = time.perf_counter()

        # VoronoiSim uses different blur scales (higher mag = more defocus)
        self._blur_scale_table = {10: 0.5, 20: 1.0, 40: 2.5, 100: 5.0}

        # Generate tissue
        self.nucleus_fraction = nucleus_fraction

        # Lazy per-cell appearance cache (auto-extends on cell division)
        self._cell_nucleoli: list = []
        self._cell_nucleoli_meta: list = []
        self._cell_chromocenters: list = []
        self._cell_nuc_harmonics: np.ndarray = np.zeros((0, 4), dtype=np.float32)
        self._cell_nuc_kidney: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._cell_tex_off: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        self._cell_golgi_angle: np.ndarray = np.zeros(0, dtype=np.float32)
        self._init_warp_field()

        self.centers = self._generate_centers(jitter)
        self._compute_voronoi()
        self._compute_cell_properties()
        self._compute_ruffled_polygons()

        # Per-cell marker flags
        self.has_nucleus_marker = np.ones(self.n_cells, dtype=bool)
        self.has_membrane_marker = np.ones(self.n_cells, dtype=bool)
        self.has_cytoplasm_marker = np.zeros(self.n_cells, dtype=bool)
        self.nucleus_intensity = self.rng.uniform(0.7, 1.0, self.n_cells)
        self.membrane_intensity = self.rng.uniform(0.6, 0.9, self.n_cells)
        self.cytoplasm_intensity = np.zeros(self.n_cells, dtype=float)
        self.cell_gray = self.rng.uniform(100, 155, self.n_cells).astype(np.uint8)

        # Per-cell nucleus morphology (stable across recomputes)
        # Offset: fraction of nucleus_radii in random direction
        self._nuc_offset_frac = self.rng.uniform(0.0, 0.3, self.n_cells)
        self._nuc_offset_angle = self.rng.uniform(0, 2 * np.pi, self.n_cells)
        # Ellipticity: axis ratio and orientation (natural kidney/oval variety)
        self._nuc_aspect = self.rng.uniform(1.06, 1.44, self.n_cells)
        self._nuc_orient = self.rng.uniform(0, np.pi, self.n_cells)

        # Per-cell render visibility (False = ghost cell, skipped in all channels)
        self._renderable = np.ones(self.n_cells, dtype=bool)

        # Optical pipelines per channel (standalone degradation).
        # Fluorescence channels (1=nuc, 2=mem) get a fluorite-grade
        # chromatic config — DAPI / SCFP2 (~474 nm) and mScarlet3
        # (~582 nm) sit on opposite sides of the 550 nm reference, so
        # multi-channel coloc tasks pick up a sub-pixel-to-1px LCA
        # offset at high magnification. BF stays broadband.
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._bf_pipeline = OpticalPipeline(
            psf_sigma=0, noise={"photon_scale": 8.0, "read_std": 1.6},
            vignette=0.10, rng_seed=seed + 1000,
        )
        self._nuc_pipeline = OpticalPipeline(
            psf_sigma=0.95, noise={"photon_scale": 5.0, "read_std": 1.4},
            chromatic=chromatic_fl, rng_seed=seed + 2000,
        )
        # Membrane PSF needs to be visible after the internal_scale (~4×)
        # downsample. Pure thin-line render + sigma=0.8 reads as a crisp
        # Voronoi diagram. Bumping sigma alone dims everything; the right
        # combo is moderate sigma + thicker base ridges (handled in
        # _render_mem_full).
        self._mem_pipeline = OpticalPipeline(
            psf_sigma=2.5, noise={"photon_scale": 5.0, "read_std": 1.4},
            chromatic=chromatic_fl, rng_seed=seed + 3000,
        )

        # Live pipeline mode: re-apply pipeline on each snap (for photobleaching)
        self.live_pipeline = False
        self._skip_pipeline = False
        self._bf_clean = None
        self._nuc_clean = None
        self._mem_clean = None
        # 3-way spectral bleed (cytoplasm as first-class fluorescence
        # channel): allocated lazily by enable_cytoplasm_channel +
        # enable_spectral_bleed. _cyto_mode_id tracks the extra-channel
        # mode so _render_full_tissue can refresh _extra_channels[mode]
        # post-bleed.
        self._cyto_clean = None
        self._cyto_mode_id = None
        self._cyto_wavelength = 0

        # Spectral crosstalk between fluorescence channels
        self.crosstalk = None

        # Channel wavelengths (nm) for chromatic aberration
        self.nuc_wavelength = 0
        self.mem_wavelength = 0

        # Extra channels (beyond BF/nucleus/membrane)
        self._next_mode = 3  # modes 0,1,2 are BF/nuc/mem

        # Pre-render full tissue images for each mode (cache for performance)
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._tx_geometry_version: int = 0
        self._tx_fields_cache = None
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("ecad", 2, "mScarlet3"),
        ]
        self._render_full_tissue()

        # Per-cell Z-stack support (None = all at tissue_z, no Z-stack)
        self.nucleus_z = None
        self._nuc_z_layers = None
        self._z_layer_positions = None

        # Stage drift angle (VoronoiSim adds directional drift)
        self.stage_drift_angle = 0.0
        self._drift_rng = np.random.default_rng(seed + 7777)

        # Dummy _cells list (empty — no particle cells)
        self._cells = []

    def _nuc_center(self, i: int) -> tuple:
        """Nucleus center in world coords (offset from cell centroid)."""
        cx, cy = self.cell_centroids[i]
        r = self.nucleus_radii[i]
        off = self._nuc_offset_frac[i] * r
        ang = self._nuc_offset_angle[i]
        return cx + off * np.cos(ang), cy + off * np.sin(ang)

    def _draw_nucleus(self, img, i: int, color, thickness=-1):
        """Draw nucleus as ellipse with per-cell offset, aspect, orientation."""
        s = self.internal_scale
        ncx, ncy = self._nuc_center(i)
        ix, iy = self._s(ncx), self._s(ncy)
        r = max(3 * s, self._s(self.nucleus_radii[i]))
        asp = self._nuc_aspect[i]
        angle_deg = np.degrees(self._nuc_orient[i])
        axes = (int(round(r * asp)), r)
        if isinstance(color, tuple):
            cv2.ellipse(img, (ix, iy), axes, angle_deg, 0, 360,
                        color, thickness, cv2.LINE_AA)
        else:
            cv2.ellipse(img, (ix, iy), axes, angle_deg, 0, 360,
                        (color, color, color), thickness, cv2.LINE_AA)

    # ---- Cell center generation ----

    def _generate_centers(self, jitter: float) -> np.ndarray:
        """Generate cell centers using jittered hex grid."""
        area_per_cell = (self.width * self.height) / self.n_cells
        spacing = np.sqrt(area_per_cell / 0.866)

        centers = []
        ny = int(self.height / (spacing * 0.866)) + 2
        nx = int(self.width / spacing) + 2
        for row in range(ny):
            for col in range(nx):
                x = col * spacing + (0.5 * spacing if row % 2 else 0)
                y = row * spacing * 0.866
                x -= spacing * 0.5
                y -= spacing * 0.5
                centers.append([x, y])

        centers = np.array(centers)

        if jitter > 0:
            noise = self.rng.normal(0, spacing * 0.25 * jitter, centers.shape)
            centers += noise

        # Keep centers within bounds so Voronoi polygons aren't degenerate
        margin = max(5, spacing * 0.1)
        mask = (
            (centers[:, 0] >= margin)
            & (centers[:, 0] <= self.width - margin)
            & (centers[:, 1] >= margin)
            & (centers[:, 1] <= self.height - margin)
        )
        centers = centers[mask]

        if len(centers) > self.n_cells:
            idx = self.rng.choice(len(centers), self.n_cells, replace=False)
            centers = centers[idx]
        elif len(centers) < self.n_cells:
            extra = self.n_cells - len(centers)
            new_pts = self.rng.uniform(
                [10, 10], [self.width - 10, self.height - 10], (extra, 2)
            )
            centers = np.vstack([centers, new_pts])

        return centers[: self.n_cells]

    def _compute_voronoi(self):
        """Compute Voronoi with mirrored boundary for clean edges.

        Subclasses can populate ``self._phantom_seeds`` with extra (x, y)
        points (e.g. inside a wound gap) that act as Voronoi-only seeds:
        they bound the tessellation but are not rendered or counted as
        cells. ``cell_polygons`` only iterates over the original cells.
        """
        pts = self.centers.copy()
        n = len(pts)

        mirror = [
            np.column_stack([-pts[:, 0], pts[:, 1]]),
            np.column_stack([2 * self.width - pts[:, 0], pts[:, 1]]),
            np.column_stack([pts[:, 0], -pts[:, 1]]),
            np.column_stack([pts[:, 0], 2 * self.height - pts[:, 1]]),
        ]
        # Corner mirrors for points in each quadrant ensure corner Voronoi cells
        # meet all 4 frame corners cleanly without clipping discontinuities.
        hw = 0.5 * self.width
        hh = 0.5 * self.height
        m_tl = (pts[:, 0] < hw) & (pts[:, 1] < hh)
        m_tr = (pts[:, 0] >= hw) & (pts[:, 1] < hh)
        m_bl = (pts[:, 0] < hw) & (pts[:, 1] >= hh)
        m_br = (pts[:, 0] >= hw) & (pts[:, 1] >= hh)
        if np.any(m_tl):
            mirror.append(np.column_stack([-pts[m_tl, 0], -pts[m_tl, 1]]))
        if np.any(m_tr):
            mirror.append(np.column_stack([2 * self.width - pts[m_tr, 0], -pts[m_tr, 1]]))
        if np.any(m_bl):
            mirror.append(np.column_stack([-pts[m_bl, 0], 2 * self.height - pts[m_bl, 1]]))
        if np.any(m_br):
            mirror.append(np.column_stack([2 * self.width - pts[m_br, 0], 2 * self.height - pts[m_br, 1]]))

        extras = list(mirror)
        phantoms = getattr(self, "_phantom_seeds", None)
        if phantoms is not None and len(phantoms) > 0:
            extras.append(np.asarray(phantoms, dtype=float))

        all_pts = np.vstack([pts] + extras)
        self.vor = Voronoi(all_pts)

        self.cell_regions = []
        self.cell_polygons = []
        x_hi = float(self.width - 1)
        y_hi = float(self.height - 1)
        for i in range(n):
            region_idx = self.vor.point_region[i]
            region = self.vor.regions[region_idx]
            if -1 not in region and len(region) > 0:
                verts = _clip_polygon_to_box(
                    self.vor.vertices[region].copy(), 0.0, 0.0, x_hi, y_hi
                )
                if len(verts) >= 3:
                    self.cell_polygons.append(verts)
                    continue
            # Fallback: small hexagon at center
            cx, cy = self.centers[i]
            r = 10
            angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
            poly = np.column_stack(
                [cx + r * np.cos(angles), cy + r * np.sin(angles)]
            )
            self.cell_polygons.append(poly)

        # Pad if fewer valid regions than cells
        while len(self.cell_polygons) < self.n_cells:
            idx = len(self.cell_polygons)
            cx, cy = self.centers[idx]
            r = 10
            angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
            poly = np.column_stack(
                [cx + r * np.cos(angles), cy + r * np.sin(angles)]
            )
            self.cell_polygons.append(poly)

    def get_neighbor_graph(self):
        """Return cell adjacency from Voronoi ridges.

        Returns:
            dict mapping cell index to set of neighbor indices.
            Only includes original cells (not mirror copies).
        """
        n = self.n_cells
        neighbors = {i: set() for i in range(n)}
        for p1, p2 in self.vor.ridge_points:
            if p1 < n and p2 < n:
                neighbors[p1].add(p2)
                neighbors[p2].add(p1)
        return neighbors

    def get_contact_lengths(self):
        """Return shared boundary lengths between adjacent cells.

        Returns:
            list of (cell_i, cell_j, length_px) tuples for each Voronoi ridge
            between original (non-mirror) cells.
        """
        n = self.n_cells
        contacts = []
        for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
            if p1 >= n or p2 >= n:
                continue
            verts = self.vor.ridge_vertices[ridge_idx]
            if -1 in verts:
                continue
            v1 = self.vor.vertices[verts[0]]
            v2 = self.vor.vertices[verts[1]]
            length = float(np.hypot(v2[0] - v1[0], v2[1] - v1[1]))
            contacts.append((int(p1), int(p2), round(length, 1)))
        return contacts

    def _compute_cell_properties(self):
        """Compute areas, area-weighted shoelace centroids, and nucleus radii."""
        self.cell_areas = np.zeros(self.n_cells)
        self.cell_centroids = np.zeros((self.n_cells, 2))
        self.nucleus_radii = np.zeros(self.n_cells)

        for i, poly in enumerate(self.cell_polygons[: self.n_cells]):
            # Area and exact area-weighted centroid (shoelace formula).
            # Unlike unweighted vertex mean ``poly.mean(axis=0)``, the true
            # polygon centroid is continuous across T1 edge flips and boundary
            # vertex creation/removal, preventing sudden nucleus jumps.
            n = len(poly)
            if n < 3:
                self.cell_areas[i] = 100.0
                self.cell_centroids[i] = self.centers[i]
                self.nucleus_radii[i] = 5.0
                continue
            x, y = poly[:, 0], poly[:, 1]
            c_body = x[:-1] * y[1:] - x[1:] * y[:-1]
            c_last = float(x[-1] * y[0] - x[0] * y[-1])
            signed_area = 0.5 * (float(c_body.sum()) + c_last)
            area = abs(signed_area)
            self.cell_areas[i] = max(area, 1.0)
            if area > 1e-6:
                inv_6a = 1.0 / (6.0 * signed_area)
                cx = (float(((x[:-1] + x[1:]) * c_body).sum()) + float(x[-1] + x[0]) * c_last) * inv_6a
                cy = (float(((y[:-1] + y[1:]) * c_body).sum()) + float(y[-1] + y[0]) * c_last) * inv_6a
                self.cell_centroids[i] = (cx, cy)
            else:
                self.cell_centroids[i] = self.centers[i]
            self.nucleus_radii[i] = math.sqrt(self.cell_areas[i] / math.pi) * self.nucleus_fraction

    # ---- Smooth organic boundary warp & per-cell look ----

    def _init_warp_field(self):
        """Build a deterministic low-frequency 2D diffeomorphic warp field.

        Evaluating the same continuous displacement field W(x, y) on subdivided
        Voronoi edges curves every cell boundary organically while keeping
        neighboring polygons 100% flush with zero gaps or overlaps.
        """
        area_per_cell = (self.width * self.height) / max(1, self.n_cells)
        spacing = float(np.sqrt(area_per_cell / 0.866))
        self._warp_spacing = spacing
        self._warp_margin = max(6.0, min(20.0, spacing * 0.35))

        wrng = np.random.default_rng(self.seed + 31337)
        # 3 spatial scales x 2 orientations = 6 harmonic components for dx and dy
        # Richer smooth organic curvature while keeping RMS gradient < 0.44 (fold-free).
        scale_specs = [
            (0.88 * spacing, min(4.2, 0.056 * spacing)),
            (0.45 * spacing, min(2.0, 0.023 * spacing)),
            (0.24 * spacing, min(0.85, 0.0075 * spacing) + 0.35 * max(0.0, self.membrane_ruffle)),
        ]
        kx_list, ky_list, px_list, py_list, ax_list, ay_list, om_list = [], [], [], [], [], [], []
        for si, (wl, amp) in enumerate(scale_specs):
            k_mag = 2.0 * np.pi / max(6.0, wl)
            base_ang = wrng.uniform(0.0, np.pi)
            for d_ang in (0.0, 0.5 * np.pi + wrng.uniform(-0.25, 0.25)):
                ang = base_ang + d_ang
                kx_list.append(k_mag * np.cos(ang))
                ky_list.append(k_mag * np.sin(ang))
                px_list.append(wrng.uniform(0.0, 2.0 * np.pi))
                py_list.append(wrng.uniform(0.0, 2.0 * np.pi))
                ax_list.append(amp)
                ay_list.append(amp)
                # Gentle temporal breathing frequencies on medium/fine scales only
                om_list.append(float(wrng.uniform(0.18, 0.42)) * (0.0 if si == 0 else (0.5 if si == 1 else 1.0)))
        self._warp_kx = np.array(kx_list, dtype=np.float64)
        self._warp_ky = np.array(ky_list, dtype=np.float64)
        self._warp_px = np.array(px_list, dtype=np.float64)
        self._warp_py = np.array(py_list, dtype=np.float64)
        self._warp_ax = np.array(ax_list, dtype=np.float64)
        self._warp_ay = np.array(ay_list, dtype=np.float64)
        self._warp_omega = np.array(om_list, dtype=np.float64)

    def _warp_points(self, pts: np.ndarray) -> np.ndarray:
        """Apply the smooth organic boundary displacement to an (N, 2) array."""
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) == 0:
            return pts
        x = pts[:, 0]
        y = pts[:, 1]
        # Smooth border taper so boundary edges stay flush with frame edges
        m = self._warp_margin
        tx = np.minimum(np.clip(x / m, 0.0, 1.0), np.clip((self.width - 1.0 - x) / m, 0.0, 1.0))
        ty = np.minimum(np.clip(y / m, 0.0, 1.0), np.clip((self.height - 1.0 - y) / m, 0.0, 1.0))
        taper = tx * ty

        phase = x[:, None] * self._warp_kx[None, :] + y[:, None] * self._warp_ky[None, :]
        # Subtle continuous sub-pixel cortical micro-ruffling on live specimens
        # (diffeomorphic: adjacent cells stay 100% flush with zero gaps or jumps)
        if not getattr(self, "_fixed_specimen", False):
            sim_t = float(getattr(self, "_time", 0.0))
            if sim_t > 0.0 and hasattr(self, "_warp_omega"):
                t_shift = 0.22 * np.sin(sim_t * self._warp_omega[None, :])
                phase = phase + t_shift
        dx = np.einsum("ij,j->i", np.sin(phase + self._warp_px[None, :]), self._warp_ax)
        dy = np.einsum("ij,j->i", np.sin(phase + self._warp_py[None, :]), self._warp_ay)

        out = np.empty_like(pts)
        out[:, 0] = np.clip(x + dx * taper, 0.0, self.width - 1.0)
        out[:, 1] = np.clip(y + dy * taper, 0.0, self.height - 1.0)
        return out

    def _subdivide_and_warp_segment(self, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """Subdivide edge (v1, v2) symmetrically and apply the shared organic warp."""
        edge = v2 - v1
        edge_len = math.hypot(float(edge[0]), float(edge[1]))
        n_sub = max(3, min(10, int(math.ceil(edge_len * 0.2))))
        t = _SUBDIV_T_CLOSED[n_sub]
        pts = v1[None, :] + t * edge[None, :]
        return self._warp_points(pts)

    def _compute_ruffled_polygons(self):
        """Create organic curved cell polygons for realistic epithelial rendering.

        Subdivides every Voronoi edge symmetrically and applies the continuous
        2D spatial warp field so neighboring cells stay 100% flush with zero
        gaps or overlaps. Original ``cell_polygons`` are kept intact for GT.
        """
        if not hasattr(self, "_warp_kx"):
            self._init_warp_field()

        n_cells = self.n_cells
        polys_in = self.cell_polygons[:n_cells]
        all_segs: list[np.ndarray] = []
        cell_spans: list[tuple[int, int] | None] = []
        cursor = 0
        subdiv_t = _SUBDIV_T
        hypot = math.hypot
        ceil = math.ceil

        for poly in polys_in:
            n_verts = len(poly)
            if n_verts < 3:
                cell_spans.append(None)
                continue
            start = cursor
            # Vectorized edge diffs per cell
            v1s = poly
            v2s = np.empty_like(poly)
            v2s[:-1] = poly[1:]
            v2s[-1] = poly[0]
            edges = v2s - v1s
            for j in range(n_verts):
                ex = float(edges[j, 0])
                ey = float(edges[j, 1])
                n_sub = int(ceil(hypot(ex, ey) * 0.2))
                if n_sub < 2:
                    n_sub = 2
                elif n_sub > 10:
                    n_sub = 10
                all_segs.append(v1s[j:j + 1] + subdiv_t[n_sub] * edges[j:j + 1])
                cursor += n_sub
            cell_spans.append((start, cursor))

        warped_all = self._warp_points(np.vstack(all_segs)) if all_segs else None
        self.render_polygons = [
            warped_all[span[0]:span[1]] if span is not None else polys_in[i]
            for i, span in enumerate(cell_spans)
        ]

        # Pad if needed
        while len(self.render_polygons) < n_cells:
            idx = len(self.render_polygons)
            if idx < len(self.cell_polygons):
                self.render_polygons.append(self.cell_polygons[idx])
            else:
                self.render_polygons.append(self.cell_polygons[-1])

    def _ensure_cell_looks(self):
        """Lazily populate deterministic per-cell nucleoli, chromocenters, kidney wobble, and texture offsets.

        Safe under DynamicVoronoiSim cell division (auto-extends whenever
        ``self.n_cells`` grows). Preserves ``_cell_nucleoli`` as 3-tuples
        ``(angle, dist_frac, radius_frac)`` and ``_cell_nuc_harmonics`` as
        shape ``(N, 4)`` for full subclass compatibility.
        """
        cur = len(self._cell_nucleoli)
        if cur >= self.n_cells:
            return
        if not hasattr(self, "_cell_nucleoli_meta"):
            self._cell_nucleoli_meta = []
        if not hasattr(self, "_cell_chromocenters"):
            self._cell_chromocenters = []
        if not hasattr(self, "_cell_nuc_kidney"):
            self._cell_nuc_kidney = np.zeros((cur, 3), dtype=np.float32)

        new_n = self.n_cells - cur
        harmonics = np.empty((new_n, 4), dtype=np.float32)
        kidney = np.empty((new_n, 3), dtype=np.float32)
        tex_off = np.empty((new_n, 2), dtype=np.float32)
        golgi_ang = np.empty(new_n, dtype=np.float32)
        for k in range(new_n):
            idx = cur + k
            lrng = np.random.default_rng(self.seed + idx * 7919 + 17)
            # 1-3 irregular varied-size nucleoli per cell (NEVER identical twin circles!)
            n_nuc = int(lrng.choice([1, 1, 2, 2, 2, 3]))
            nucs = []
            nucs_meta = []
            placed_ang: list[float] = []
            for ni in range(n_nuc):
                # Distinct size hierarchy: 1 dominant + smaller secondary/tertiary nucleoli
                if ni == 0:
                    rad_f = float(lrng.uniform(0.16, 0.25))
                    dist_f = float(lrng.uniform(0.08, 0.38))
                elif ni == 1:
                    rad_f = float(lrng.uniform(0.09, 0.17))
                    dist_f = float(lrng.uniform(0.24, 0.52))
                else:
                    rad_f = float(lrng.uniform(0.07, 0.13))
                    dist_f = float(lrng.uniform(0.26, 0.56))
                # Pick well-separated non-symmetric angles
                ang = float(lrng.uniform(0.0, 2.0 * np.pi))
                for _ in range(10):
                    cand = float(lrng.uniform(0.0, 2.0 * np.pi))
                    if all(abs(((cand - pa + np.pi) % (2.0 * np.pi)) - np.pi) > 1.05 for pa in placed_ang):
                        ang = cand
                        break
                placed_ang.append(ang)
                nucs.append((ang, dist_f, rad_f))
                # (ellipse_aspect, ellipse_angle_deg, density_weight)
                nucs_meta.append((
                    float(lrng.uniform(1.08, 1.52)),
                    float(lrng.uniform(0.0, 180.0)),
                    float(lrng.uniform(0.62, 1.00) if ni > 0 else lrng.uniform(0.78, 1.00)),
                ))
            self._cell_nucleoli.append(nucs)
            self._cell_nucleoli_meta.append(nucs_meta)

            # 4-8 bright heterochromatin chromocenters per cell: (ang, dist_f, rad_f, amp)
            n_cc = int(lrng.integers(4, 9))
            ccs = []
            for _ in range(n_cc):
                cc_ang = float(lrng.uniform(0.0, 2.0 * np.pi))
                cc_dist = float(np.sqrt(lrng.uniform(0.06, 0.72)))
                cc_rad = float(lrng.uniform(0.075, 0.155))
                cc_amp = float(lrng.uniform(0.32, 0.82))
                ccs.append((cc_ang, cc_dist, cc_rad, cc_amp))
            self._cell_chromocenters.append(ccs)

            # Organic nuclear contour irregularity (2nd & 3rd harmonics)
            harmonics[k, 0] = lrng.uniform(0.022, 0.070)
            harmonics[k, 1] = lrng.uniform(0.0, 2.0 * np.pi)
            harmonics[k, 2] = lrng.uniform(0.014, 0.046)
            harmonics[k, 3] = lrng.uniform(0.0, 2.0 * np.pi)
            # Optional gentle kidney-bean indentation (~48% of nuclei)
            if lrng.random() < 0.48:
                kidney[k, 0] = lrng.uniform(0.07, 0.20)
                # Indent along minor-axis flank (±pi/2) with mild angular jitter
                side_k = (0.5 * np.pi) if lrng.random() < 0.5 else (-0.5 * np.pi)
                kidney[k, 1] = side_k + lrng.uniform(-0.42, 0.42)
                kidney[k, 2] = lrng.uniform(0.48, 0.76)
            else:
                kidney[k, 0] = 0.0
                kidney[k, 1] = 0.0
                kidney[k, 2] = 0.60
            tex_off[k, 0] = lrng.uniform(0.0, 1.0)
            tex_off[k, 1] = lrng.uniform(0.0, 1.0)
            golgi_ang[k] = lrng.uniform(0.0, 2.0 * np.pi)

        self._cell_nuc_harmonics = (
            np.vstack([self._cell_nuc_harmonics, harmonics])
            if len(self._cell_nuc_harmonics) else harmonics
        )
        self._cell_nuc_kidney = (
            np.vstack([self._cell_nuc_kidney, kidney])
            if len(self._cell_nuc_kidney) else kidney
        )
        self._cell_tex_off = (
            np.vstack([self._cell_tex_off, tex_off])
            if len(self._cell_tex_off) else tex_off
        )
        self._cell_golgi_angle = (
            np.concatenate([self._cell_golgi_angle, golgi_ang])
            if len(self._cell_golgi_angle) else golgi_ang
        )

    def _build_nucleus_geometry(self, renderable=None, positive_mask=None):
        """Vectorized organic oval/kidney polygons for all visible nuclei at internal scale.

        Returns (indices, centers_int, radii_int, polys_float) where
        polys_float has shape (M, _NUC_VERTS, 2).
        """
        self._ensure_cell_looks()
        n = self.n_cells
        mask = np.ones(n, dtype=bool)
        if renderable is not None:
            mask &= np.asarray(renderable[:n], dtype=bool)
        if positive_mask is not None:
            mask &= np.asarray(positive_mask[:n], dtype=bool)

        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return (idxs, np.zeros((0, 2), dtype=np.float32),
                    np.zeros(0, dtype=np.float32),
                    np.zeros((0, _NUC_VERTS, 2), dtype=np.float32))

        s = float(self.internal_scale)
        cx = self.cell_centroids[idxs, 0]
        cy = self.cell_centroids[idxs, 1]
        r_w = self.nucleus_radii[idxs]
        off = self._nuc_offset_frac[idxs] * r_w
        ang = self._nuc_offset_angle[idxs]
        ncx = cx + off * np.cos(ang)
        ncy = cy + off * np.sin(ang)

        in_bounds = (ncx >= 0) & (ncx < self.width) & (ncy >= 0) & (ncy < self.height)
        idxs = idxs[in_bounds]
        if len(idxs) == 0:
            return (idxs, np.zeros((0, 2), dtype=np.float32),
                    np.zeros(0, dtype=np.float32),
                    np.zeros((0, _NUC_VERTS, 2), dtype=np.float32))

        ncx = ncx[in_bounds] * s
        ncy = ncy[in_bounds] * s
        r_i = np.maximum(3.0 * s, r_w[in_bounds] * s)
        asp = self._nuc_aspect[idxs]
        ori = self._nuc_orient[idxs]

        # Organic wobble + gentle kidney-bean flank indentation
        h = self._cell_nuc_harmonics[idxs]
        wobble = (1.0
                  + h[:, 0:1] * np.cos(2.0 * _NUC_ANGLES[None, :] + h[:, 1:2])
                  + h[:, 2:3] * np.cos(3.0 * _NUC_ANGLES[None, :] + h[:, 3:4]))
        if hasattr(self, "_cell_nuc_kidney") and len(self._cell_nuc_kidney) >= self.n_cells:
            kd = self._cell_nuc_kidney[idxs]
            d_th = np.arctan2(
                np.sin(_NUC_ANGLES[None, :] - kd[:, 1:2]),
                np.cos(_NUC_ANGLES[None, :] - kd[:, 1:2]),
            )
            wobble = wobble - kd[:, 0:1] * np.exp(-((d_th / np.maximum(kd[:, 2:3], 0.25)) ** 2))
            wobble = np.clip(wobble, 0.62, 1.25)

        lx = (r_i * asp)[:, None] * wobble * _NUC_COS[None, :]
        ly = r_i[:, None] * wobble * _NUC_SIN[None, :]
        co = np.cos(ori)[:, None]
        so = np.sin(ori)[:, None]

        polys = np.empty((len(idxs), _NUC_VERTS, 2), dtype=np.float32)
        polys[..., 0] = ncx[:, None] + lx * co - ly * so
        polys[..., 1] = ncy[:, None] + lx * so + ly * co

        centers = np.column_stack([ncx, ncy]).astype(np.float32)
        return idxs, centers, r_i.astype(np.float32), polys

    def _render_nucleoli_field(
        self,
        idxs: np.ndarray,
        centers: np.ndarray,
        radii: np.ndarray,
        target_shape: tuple[int, int] | None = None,
        scale: float | None = None,
    ) -> np.ndarray:
        """Render soft 2D float32 irregular nucleoli field in [0, 1] for given nuclei."""
        h, w = target_shape if target_shape is not None else (self._ih, self._iw)
        s = float(scale if scale is not None else self.internal_scale)
        canvas = np.zeros((h, w), dtype=np.uint8)
        meta_all = getattr(self, "_cell_nucleoli_meta", [])
        n_meta = len(meta_all)
        cos_f, sin_f, sqrt_f = math.cos, math.sin, math.sqrt
        nuc_asp = self._nuc_aspect
        nuc_ori = self._nuc_orient
        cell_nucleoli = self._cell_nucleoli
        for idx, (ncx, ncy), r_i in zip(idxs, centers, radii):
            idx_i = int(idx)
            asp = float(nuc_asp[idx_i])
            ori = float(nuc_ori[idx_i])
            co, so = cos_f(ori), sin_f(ori)
            r_f = float(r_i)
            cx_f = float(ncx)
            cy_f = float(ncy)
            meta_i = meta_all[idx_i] if idx_i < n_meta else None
            for ni, (ang, dist_f, rad_f) in enumerate(cell_nucleoli[idx_i]):
                nr = rad_f * r_f
                if nr < 0.7:
                    continue
                lx = dist_f * r_f * asp * cos_f(ang)
                ly = dist_f * r_f * sin_f(ang)
                px = cx_f + lx * co - ly * so
                py = cy_f + lx * so + ly * co
                if meta_i is not None and ni < len(meta_i):
                    e_asp, e_deg, dens = meta_i[ni]
                else:
                    e_asp, e_deg, dens = 1.22, 25.0 * ni, 0.85
                sq_asp = sqrt_f(e_asp)
                ax_maj = max(1, int(round(nr * sq_asp * 4.0)))
                ax_min = max(1, int(round((nr / sq_asp) * 4.0)))
                val = int(round(dens * 255.0))
                if val < 60:
                    val = 60
                elif val > 255:
                    val = 255
                cv2.ellipse(
                    canvas,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    (ax_maj, ax_min),
                    float(e_deg), 0.0, 360.0,
                    val, -1, lineType=cv2.LINE_AA, shift=2,
                )
        return _fast_blur(canvas.astype(np.float32) * np.float32(1.0 / 255.0), 0.38 * s)

    def _render_chromocenters_field(
        self,
        idxs: np.ndarray,
        centers: np.ndarray,
        radii: np.ndarray,
        target_shape: tuple[int, int] | None = None,
        scale: float | None = None,
    ) -> np.ndarray:
        """Render soft 2D float32 heterochromatin chromocenter field in [0, 1]."""
        h, w = target_shape if target_shape is not None else (self._ih, self._iw)
        s = float(scale if scale is not None else self.internal_scale)
        cc_all = getattr(self, "_cell_chromocenters", [])
        if not cc_all:
            return np.zeros((h, w), dtype=np.float32)
        canvas = np.zeros((h, w), dtype=np.uint8)
        n_cc = len(cc_all)
        cos_f, sin_f = math.cos, math.sin
        nuc_asp = self._nuc_aspect
        nuc_ori = self._nuc_orient
        for idx, (ncx, ncy), r_i in zip(idxs, centers, radii):
            idx_i = int(idx)
            if idx_i >= n_cc:
                continue
            asp = float(nuc_asp[idx_i])
            ori = float(nuc_ori[idx_i])
            co, so = cos_f(ori), sin_f(ori)
            r_f = float(r_i)
            cx_f = float(ncx)
            cy_f = float(ncy)
            for ang, dist_f, rad_f, amp in cc_all[idx_i]:
                cr = rad_f * r_f
                if cr < 0.65:
                    continue
                lx = dist_f * r_f * asp * cos_f(ang)
                ly = dist_f * r_f * sin_f(ang)
                px = cx_f + lx * co - ly * so
                py = cy_f + lx * so + ly * co
                val = int(round(amp * 255.0))
                if val < 30:
                    val = 30
                elif val > 255:
                    val = 255
                cv2.circle(
                    canvas,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(cr * 4.0))),
                    val, -1, lineType=cv2.LINE_AA, shift=2,
                )
        return _fast_blur(canvas.astype(np.float32) * np.float32(1.0 / 255.0), 0.52 * s)

    def _sample_cell_texture(
        self,
        tile2x: np.ndarray,
        tile_n: int,
        idxs: np.ndarray,
        polys_list: list,
        anchors: np.ndarray,
        target_shape: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Anchor periodic noise tile per cell using fast contiguous slices."""
        h, w = target_shape if target_shape is not None else (self._ih, self._iw)
        tex = np.zeros((h, w), dtype=np.float32)
        for idx, pts, anc in zip(idxs, polys_list, anchors):
            if len(pts) < 3:
                continue
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            ox_cell = int(self._cell_tex_off[idx, 0] * tile_n)
            oy_cell = int(self._cell_tex_off[idx, 1] * tile_n)
            ox = (x0 - int(round(float(anc[0]))) + ox_cell) % tile_n
            oy = (y0 - int(round(float(anc[1]))) + oy_cell) % tile_n
            if bw <= tile_n and bh <= tile_n:
                tex[y0:y1, x0:x1] = tile2x[oy:oy + bh, ox:ox + bw]
            else:
                ix = (np.arange(bw) + ox) % tile_n
                iy = (np.arange(bh) + oy) % tile_n
                tex[y0:y1, x0:x1] = tile2x[:tile_n, :tile_n][iy[:, None], ix[None, :]]
        return tex

    def _make_scaled_proxy(self):
        """Create a proxy object with scaled coordinates for external renderers."""
        s = self.internal_scale

        class Proxy:
            pass

        p = Proxy()
        p.n_cells = self.n_cells
        p.width = self._iw
        p.height = self._ih
        p.cell_polygons = [(poly * s) for poly in self.cell_polygons[:self.n_cells]]
        p.cell_centroids = self.cell_centroids * s
        p.nucleus_radii = self.nucleus_radii * s
        p.has_nucleus_marker = self.has_nucleus_marker
        p.nucleus_intensity = self.nucleus_intensity
        # Pass nucleus morphology for textured rendering
        p._nuc_offset_frac = self._nuc_offset_frac
        p._nuc_offset_angle = self._nuc_offset_angle
        p._nuc_aspect = self._nuc_aspect
        p._nuc_orient = self._nuc_orient
        return p

    # ---- Full tissue rendering ----

    def _voronoi_work_scale(self) -> int:
        """Working pixel scale matched to active objective's viewport density.

        - 10x (512 world px -> 512 viewport px): 1 px/world (512x512)
        - 20x (256 world px -> 512 viewport px): 2 px/world (1024x1024)
        - 40x/100x (<=128 world px -> 512 viewport px): full internal_scale (2048x2048)

        Avoids computing 4x-16x redundant pixels that are immediately
        downsampled away by ``_crop_fov``, while preserving full internal
        resolution at high magnification.
        """
        s_full = max(1, int(self.internal_scale))
        if s_full <= 1:
            return s_full
        obj = int(getattr(self, "current_objectiv", 10))
        fov_world = self._FOV_MAP.get(obj, min(512, self.width))
        vp_max = max(int(self.viewport_width), int(self.viewport_height))
        need = max(1, int(math.ceil(vp_max / max(1.0, float(fov_world)))))
        return min(s_full, need)

    def _on_objective_changed(self, mag: int, dof: float):
        """Rebuild cached renders at full resolution when crossing 20x <-> 40x+."""
        prev_ws = getattr(self, "_voronoi_last_ws", None)
        super()._on_objective_changed(mag, dof)
        new_ws = self._voronoi_work_scale()
        if prev_ws is not None and new_ws != prev_ws:
            self._invalidate_render_cache()

    def _invalidate_render_cache(self) -> None:
        """Null the cached per-channel renders so the next snap rebuilds.

        Called by ``SimulationBridge.update_state`` when the Modality
        device label changes — voronoi-family backends pre-render at
        sim init / step time, so a modality switch needs to discard the
        cache or the agent sees a stale frame from the prior modality.
        """
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._bf_clean = None
        self._nuc_clean = None
        self._mem_clean = None

    def _apply_voronoi_pipeline(self, pipe, img, wavelength_nm: float = 0,
                                 mode: int = 0, scale_ratio: float | None = None):
        """Apply ``pipe.apply()`` with the active modality profile knobs
        baked in. Mirrors ``SimBase._apply_pipeline`` but for the
        cached-render call sites in ``_render_full_tissue`` /
        ``_render_*_full``. Returns a possibly-modified image; if the
        active modality's ``channels_allowed`` excludes this mode's
        Filter Wheel label, returns a zero array (channel lockout)."""
        if scale_ratio is None:
            scale_ratio = (
                float(img.shape[1]) / float(self._iw)
                if getattr(self, "_iw", 0) > 0 else 1.0
            )
        modality = self._active_modality_profile()
        # Channel lockout
        if modality.get("channels_allowed") is not None:
            fw = (self.state_devices.get("Filter Wheel")
                  if hasattr(self, "state_devices") else None)
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros_like(img)
        # AO: build axis-distinguishable per-axis PSF parameters.
        # Identity (flat / no DM) yields psf_params=None → unchanged.
        zernike = self._active_zernike_coeffs()
        modality_mult = modality.get("psf_sigma_mult", 1.0)
        # STED depletion narrowing — composes with modality multiplier.
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import (
                sted_psf_sigma_mult)
            modality_mult = modality_mult * sted_psf_sigma_mult(sted_sat)
        base_sigma = pipe.psf_sigma * modality_mult * float(scale_ratio)
        psf_params = None
        if any(abs(c) > 1e-9 for c in zernike):
            from virtual_microscope.pipeline.optical_pipeline import (
                zernike_to_psf_params)
            psf_params = zernike_to_psf_params(zernike, base_sigma)

        saved_psf = pipe.psf_sigma
        saved_bleach = pipe.photobleach_rate
        saved_noise = pipe.noise_cfg
        is_3ch = img.ndim == 3
        work = img[:, :, 0] if is_3ch else img
        use_fast_noise = (
            bool(saved_noise)
            and saved_noise.get("photon_scale", 0) > 0
            and saved_noise.get("dark_current", 0) <= 0
            and saved_noise.get("banding_std", 0) <= 0
            and not pipe.camera_cfg
            and pipe.debris_cfg is None
        )
        try:
            pipe.psf_sigma = base_sigma
            pipe.photobleach_rate = saved_bleach * modality.get(
                "bleach_rate_mult", 1.0)
            if use_fast_noise:
                pipe.noise_cfg = {}
            out = pipe.apply(work, wavelength_nm=wavelength_nm,
                             psf_params=psf_params)
            if use_fast_noise:
                f = out.astype(np.float32)
                ps = float(saved_noise.get("photon_scale", 0.0))
                rs = float(saved_noise.get("read_std", 0.0))
                var = np.maximum(f, np.float32(0.0)) * np.float32(1.0 / ps) + np.float32(rs * rs)
                np.sqrt(var, out=var)
                if scale_ratio < 0.999:
                    var *= np.float32(scale_ratio)
                noise = pipe.rng.standard_normal(f.shape, dtype=np.float32)
                noise *= var
                f += noise
                np.clip(f, 0.0, 255.0, out=f)
                out = f.astype(np.uint8)
            return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if is_3ch else out
        finally:
            pipe.psf_sigma = saved_psf
            pipe.photobleach_rate = saved_bleach
            pipe.noise_cfg = saved_noise

    def _render_full_tissue(self):
        """Pre-render full tissue images for all 3 modes.

        In live_pipeline mode, stores clean (pre-pipeline) versions and applies
        pipeline dynamically during snap_frame() for photobleaching support.
        """
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None
        if self.live_pipeline:
            # Render without pipeline, store clean versions
            self._skip_pipeline = True
            self._bf_clean = self._render_bf_full()
            self._nuc_clean = self._render_nuc_full()
            self._mem_clean = self._render_mem_full()
            self._skip_pipeline = False
            # Apply spectral crosstalk to clean images
            self._apply_crosstalk_clean()
            # Apply static pipeline for initial display
            self._bf_full = self._apply_voronoi_pipeline(
                self._bf_pipeline, self._bf_clean.copy(), wavelength_nm=0, mode=0)
            self._nuc_full = self._apply_voronoi_pipeline(
                self._nuc_pipeline, self._nuc_clean.copy(),
                wavelength_nm=self.nuc_wavelength, mode=1)
            self._mem_full = self._apply_voronoi_pipeline(
                self._mem_pipeline, self._mem_clean.copy(),
                wavelength_nm=self.mem_wavelength, mode=2)
        else:
            # BF renders with its pipeline (no crosstalk applies to BF)
            self._bf_full = self._render_bf_full()
            bleed_on = getattr(self, "_spectral_bleed_enabled", False)
            three_way = (
                bleed_on
                and getattr(self, "_bleed_three_way", False)
                and self._cyto_mode_id is not None
            )
            if self.crosstalk or bleed_on:
                # Render clean, apply crosstalk/bleed, then pipeline.
                self._skip_pipeline = True
                nuc_clean = self._render_nuc_full()
                mem_clean = self._render_mem_full()
                cyto_clean = self._render_cyto_full() if three_way else None
                self._skip_pipeline = False
                if bleed_on:
                    from virtual_microscope.pipeline.optical_pipeline import (
                        apply_spectral_bleed)
                    nuc_label = getattr(self, "_nuc_filter_label", None)
                    mem_label = getattr(self, "_mem_filter_label", None)
                    cyto_label = getattr(self, "_cyto_filter_label", None)
                    if three_way and nuc_label and mem_label and cyto_label:
                        nuc_orig = nuc_clean
                        mem_orig = mem_clean
                        cyto_orig = cyto_clean
                        nuc_clean = apply_spectral_bleed(
                            nuc_orig,
                            [(mem_orig, mem_label),
                             (cyto_orig, cyto_label)],
                            nuc_label)
                        mem_clean = apply_spectral_bleed(
                            mem_orig,
                            [(nuc_orig, nuc_label),
                             (cyto_orig, cyto_label)],
                            mem_label)
                        cyto_clean = apply_spectral_bleed(
                            cyto_orig,
                            [(nuc_orig, nuc_label),
                             (mem_orig, mem_label)],
                            cyto_label)
                    elif nuc_label and mem_label:
                        nuc_orig = nuc_clean
                        mem_orig = mem_clean
                        nuc_clean = apply_spectral_bleed(
                            nuc_orig, [(mem_orig, mem_label)], nuc_label)
                        mem_clean = apply_spectral_bleed(
                            mem_orig, [(nuc_orig, nuc_label)], mem_label)
                if self.crosstalk and not bleed_on:
                    nuc_clean, mem_clean = self._mix_crosstalk(
                        nuc_clean, mem_clean, self.crosstalk)
                self._nuc_full = self._apply_voronoi_pipeline(
                    self._nuc_pipeline, nuc_clean,
                    wavelength_nm=self.nuc_wavelength, mode=1)
                self._mem_full = self._apply_voronoi_pipeline(
                    self._mem_pipeline, mem_clean,
                    wavelength_nm=self.mem_wavelength, mode=2)
                if three_way and cyto_clean is not None:
                    # Match _render_cyto_full's default — no
                    # wavelength_nm — so the bleed-path output stays
                    # byte-equivalent to the standard render path
                    # when leak is ~0.
                    cyto_full = self._nuc_pipeline.apply(cyto_clean)
                    self._extra_channels[self._cyto_mode_id]["image"] = (
                        cyto_full)
                    self._cyto_clean = cyto_clean
                self._nuc_clean = nuc_clean
                self._mem_clean = mem_clean
            else:
                # Standard path: render with pipeline baked in
                self._nuc_full = self._render_nuc_full()
                self._mem_full = self._render_mem_full()

    def _apply_crosstalk_clean(self):
        """Apply spectral crosstalk to clean (pre-pipeline) images.

        Two paths:
          1. Registry-derived (Lambert 2019 / Jameson 2017) — fires
             when ``enable_spectral_bleed(nuc_label, mem_label)`` was
             called. Computes leak coefficients via
             ``bleed_coefficient`` from the Fluorophore registry and
             uses ``apply_spectral_bleed`` to compose the mixed
             clean images.
          2. Legacy hand-keyed — fires when the registry path is OFF
             but ``self.crosstalk`` dict is set. Preserves the
             original ``_mix_crosstalk(nuc_to_mem, mem_to_nuc)``
             behavior for back-compat.

        Both paths write to ``self._nuc_clean`` / ``self._mem_clean``
        so downstream pipeline application sees the mixed signal.
        """
        if self._nuc_clean is None or self._mem_clean is None:
            return
        if getattr(self, "_spectral_bleed_enabled", False):
            from virtual_microscope.pipeline.optical_pipeline import (
                apply_spectral_bleed)
            nuc_label = getattr(self, "_nuc_filter_label", None)
            mem_label = getattr(self, "_mem_filter_label", None)
            if nuc_label and mem_label:
                # Save originals — apply_spectral_bleed needs the
                # CLEAN donor (not the post-mix observer) for both
                # composition passes.
                nuc_orig = self._nuc_clean
                mem_orig = self._mem_clean
                self._nuc_clean = apply_spectral_bleed(
                    nuc_orig, [(mem_orig, mem_label)], nuc_label)
                self._mem_clean = apply_spectral_bleed(
                    mem_orig, [(nuc_orig, nuc_label)], mem_label)
                return
        if self.crosstalk:
            self._nuc_clean, self._mem_clean = self._mix_crosstalk(
                self._nuc_clean, self._mem_clean, self.crosstalk)

    def enable_spectral_bleed(self, nuc_label: str, mem_label: str,
                              cyto_label: str | None = None) -> None:
        """Enable registry-derived spectral bleed-through between nuc + mem
        (and optionally cytoplasm as a 3rd fluorescence channel).

        Replaces the hand-keyed ``self.crosstalk`` dict with leak
        coefficients computed from the Fluorophore registry (Lambert
        2019 / Jameson 2017 spectral overlap). Backends opt in by
        passing the canonical Filter Wheel labels for nuc and mem
        (e.g. "TagGFP2(483/506)" + "mScarlet3(569/592)") — close
        em-pairs (TagGFP2 ↔ mVenus) leak ~0.6, distant pairs
        (mScarlet3 ↔ SCFP2) leak ~3e-5.

        ``cyto_label`` (optional) promotes the cytoplasm channel
        (registered via ``enable_cytoplasm_channel``) to a first-class
        bleed donor/observer. Each of the three channels then receives
        leak from the OTHER TWO, producing a 3×3 leak matrix the agent
        can invert for unmixing. Order doesn't matter: call
        enable_cytoplasm_channel before OR after this method.

        Identity-default at the backend level: backends that don't
        call this method see no behaviour change. The legacy
        ``self.crosstalk`` dict path is preserved for back-compat.
        """
        self._nuc_filter_label = nuc_label
        self._mem_filter_label = mem_label
        self._cyto_filter_label = cyto_label
        self._bleed_three_way = bool(cyto_label)
        self._spectral_bleed_enabled = True
        # Force render-cache + clean-cache rebuild on next snap so the
        # bleed pass takes effect immediately. Clean caches are mixed
        # in-place by _apply_crosstalk_clean, so re-mixing on top of
        # already-mixed cleans would compound — invalidating both
        # forces _render_full_tissue to re-render fresh cleans first,
        # then apply the bleed pass once.
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._bf_clean = None
        self._nuc_clean = None
        self._mem_clean = None
        self._cyto_clean = None

    @staticmethod
    def _mix_crosstalk(nuc_img: np.ndarray, mem_img: np.ndarray,
                       crosstalk: dict = None) -> tuple:
        """Mix spectral crosstalk between nucleus and membrane channels.

        Args:
            nuc_img: Clean nucleus channel image
            mem_img: Clean membrane channel image
            crosstalk: Dict with keys nuc_to_mem, mem_to_nuc (fractions 0-1)

        Returns:
            (nuc_with_crosstalk, mem_with_crosstalk)
        """
        if crosstalk is None:
            return nuc_img, mem_img

        nuc_f = nuc_img.astype(np.float32)
        mem_f = mem_img.astype(np.float32)

        nuc_leak = crosstalk.get("nuc_to_mem", 0)
        mem_leak = crosstalk.get("mem_to_nuc", 0)

        # Apply crosstalk: each channel gets a fraction of the other
        new_nuc = nuc_f + mem_f * mem_leak
        new_mem = mem_f + nuc_f * nuc_leak

        return (np.clip(new_nuc, 0, 255).astype(np.uint8),
                np.clip(new_mem, 0, 255).astype(np.uint8))

    def _get_apoptosis_stage(self, i: int) -> int:
        """Get apoptosis stage for cell i (0 if no apoptosis tracking)."""
        apo = getattr(self, 'apoptosis_stage', None)
        if apo is not None and i < len(apo):
            return int(apo[i])
        return 0

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Subclass hook to add specialized transmitted-light structures (e.g. mitotic rounding)."""

    def _build_transmitted_fields_full(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Synthesize full-world physical (opd, absorb, scatter) fields of the cobblestone monolayer."""
        tx_scale = 2 if (int(self.internal_scale) >= 2 and max(self.width, self.height) <= 768) else 1
        s = float(tx_scale)
        h = int(self.height * tx_scale)
        w = int(self.width * tx_scale)
        renderable = getattr(self, "_renderable", None)
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(tx_scale)
        tile_n = tiles["n"]

        opd = np.zeros((h, w), dtype=np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        normal_idxs = []
        normal_polys = []
        normal_anchors = []
        normal_base_opd = []
        apo_cells = []

        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            stage = self._get_apoptosis_stage(i)
            base_val = 0.30 + (float(self.cell_gray[i]) - 127.5) * 0.0020
            if stage >= 3:
                cx = float(self.cell_centroids[i][0]) * s
                cy = float(self.cell_centroids[i][1]) * s
                cell_r = max(8.0 * s, float(self.nucleus_radii[i] * 2.5) * s)
                apo_cells.append((i, cx, cy, cell_r, stage, base_val))
            else:
                pts_i = np.rint(poly * s).astype(np.int32)
                normal_idxs.append(i)
                normal_polys.append(pts_i)
                normal_anchors.append(self.cell_centroids[i] * s)
                normal_base_opd.append(base_val)

        cell_mask_u8 = np.zeros((h, w), dtype=np.uint8)
        dome_u8 = np.zeros((h, w), dtype=np.uint8)

        if normal_polys:
            cv2.fillPoly(cell_mask_u8, normal_polys, 255, lineType=cv2.LINE_AA)
            b_norm = np.clip((np.asarray(normal_base_opd, dtype=np.float32) - 0.18) / 0.28, 0.0, 1.0)
            b_canvas = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(b_canvas, normal_polys, b_norm, bins=24)
            inside = cell_mask_u8 > 0
            opd[inside] = 0.18 + b_canvas[inside].astype(np.float32) * (0.28 / 255.0)

            for sc, lv in ((1.0, 96), (0.74, 184), (0.46, 255)):
                if sc == 1.0:
                    cv2.fillPoly(dome_u8, normal_polys, lv, lineType=cv2.LINE_AA)
                else:
                    scaled_polys = [
                        np.rint(anc[None, :] + sc * (p.astype(np.float32) - anc[None, :])).astype(np.int32)
                        for p, anc in zip(normal_polys, normal_anchors)
                    ]
                    cv2.fillPoly(dome_u8, scaled_polys, lv, lineType=cv2.LINE_AA)

        for _i, cx, cy, cell_r, _stage, base_val in apo_cells:
            icx, icy, ir = int(round(cx)), int(round(cy)), max(1, int(round(cell_r)))
            cv2.circle(cell_mask_u8, (icx, icy), ir, 255, -1, cv2.LINE_AA)
            cv2.circle(dome_u8, (icx, icy), ir, 255, -1, cv2.LINE_AA)
            cv2.circle(scatter, (icx, icy), ir, 0.55, max(1, int(round(1.2 * s))), cv2.LINE_AA)
            y0, y1 = max(0, icy - ir - 1), min(h, icy + ir + 2)
            x0, x1 = max(0, icx - ir - 1), min(w, icx + ir + 2)
            if y1 > y0 and x1 > x0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                rr2 = ((xx - icx) ** 2 + (yy - icy) ** 2) / max(float(ir * ir), 1.0)
                cm = rr2 <= 1.0
                opd[y0:y1, x0:x1][cm] = base_val + 0.52 * np.sqrt(np.clip(1.0 - rr2[cm], 0.0, 1.0))

        cell_mask = cell_mask_u8.astype(np.float32) * (1.0 / 255.0)
        T = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 2.3 * s) * cell_mask
        opd += 0.44 * T
        absorb += 0.075 * T

        # Organic cell-cell junction cleft (delicate apical groove between cobblestone cells)
        junc_cleft_u8 = np.zeros((h, w), dtype=np.uint8)
        junc_seam_u8 = np.zeros((h, w), dtype=np.uint8)
        if normal_polys:
            cleft_t = max(1, int(round(1.05 * s)))
            seam_t = max(1, int(round(0.55 * s)))
            cv2.polylines(junc_cleft_u8, normal_polys, True, 255, thickness=cleft_t, lineType=cv2.LINE_AA)
            cv2.polylines(junc_seam_u8, normal_polys, True, 255, thickness=seam_t, lineType=cv2.LINE_AA)
        b_pad = max(2, int(round(1.5 * s)))
        for jc in (junc_cleft_u8, junc_seam_u8):
            jc[:b_pad, :] = 0
            jc[-b_pad:, :] = 0
            jc[:, :b_pad] = 0
            jc[:, -b_pad:] = 0

        mem_mod = _tile_full(tiles["membrane"], tile_n, h, w, ox=self.seed * 19, oy=self.seed * 23)
        j_mod = np.clip(0.56 + 0.50 * mem_mod, 0.22, 1.36)
        cleft_f = _fast_blur(junc_cleft_u8.astype(np.float32) * (1.0 / 255.0), 0.88 * s)
        seam_f = _fast_blur(junc_seam_u8.astype(np.float32) * (1.0 / 255.0), 0.42 * s)
        opd -= 0.21 * cleft_f * j_mod * cell_mask
        absorb += 0.074 * seam_f * np.clip(0.78 + 0.26 * mem_mod, 0.48, 1.24) * cell_mask
        scatter += 0.14 * seam_f * j_mod * cell_mask

        # Locally morphing cytoplasmic organelle & substrate micro-texture
        if normal_polys:
            sim_t = float(getattr(self, "_time", 0.0))
            idx_arr = np.array(normal_idxs, dtype=np.int32)
            ph_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(ph_u8, normal_polys, self._cell_tex_off[idx_arr, 0], bins=32)
            cell_ph = ph_u8.astype(np.float32) * (2.0 * np.pi / 255.0)
            cyto_fine = _sample_morphing_tile(
                tiles["cyto_fine"], tiles["cyto_fine_b"], tiles["phase"],
                tile_n, h, w, sim_t,
                vel_a=(-0.38 * tx_scale, 0.24 * tx_scale),
                vel_b=(0.30 * tx_scale, -0.34 * tx_scale),
                omega=0.38, phase_amp=1.55,
                ox=int(self.seed * 29), oy=int(self.seed * 7),
                extra_phase=cell_ph * np.float32(1.5),
            )
            cyto_med = _sample_morphing_tile(
                tiles["cyto_med"], tiles["cyto_med_b"], tiles["phase"],
                tile_n, h, w, sim_t,
                vel_a=(0.26 * tx_scale, 0.16 * tx_scale),
                vel_b=(-0.22 * tx_scale, 0.24 * tx_scale),
                omega=0.26, phase_amp=1.35,
                ox=int(self.seed * 11), oy=int(self.seed * 17),
                extra_phase=cell_ph,
            )
        else:
            cyto_fine = np.zeros((h, w), dtype=np.float32)
            cyto_med = np.zeros((h, w), dtype=np.float32)

        sub_tex = _tile_full(tiles["cyto_fine"], tile_n, h, w, ox=self.seed * 13, oy=self.seed * 7)
        opd += (1.0 - cell_mask) * (0.010 * sub_tex)
        opd += cell_mask * (0.044 * cyto_med + 0.026 * cyto_fine)

        # Nuclei: smooth oval/kidney dome + crisp nuclear envelope rim + dense nucleoli + perinuclear vesicles
        nuc_idxs, nuc_centers_i, nuc_radii_i, nuc_polys_i = self._build_nucleus_geometry(renderable=renderable)
        if len(nuc_idxs) > 0:
            ratio = s / float(self.internal_scale)
            nuc_centers = nuc_centers_i * ratio
            nuc_radii = nuc_radii_i * ratio
            nuc_polys_f = [p * ratio for p in nuc_polys_i]
            nuc_polys_int = [np.rint(p).astype(np.int32) for p in nuc_polys_f]
            inner_polys_int = [
                np.rint(c[None, :] + 0.62 * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]

            nm_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(nm_u8, nuc_polys_int, 195, lineType=cv2.LINE_AA)
            cv2.fillPoly(nm_u8, inner_polys_int, 255, lineType=cv2.LINE_AA)
            nm = np.minimum(_fast_blur(nm_u8.astype(np.float32) * (1.0 / 255.0), 0.85 * s), 1.0)

            # Nuclear envelope ridge
            nrim_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(nrim_u8, nuc_polys_int, True, 255, thickness=max(1, int(round(0.75 * s))), lineType=cv2.LINE_AA)
            nuc_rim = _fast_blur(nrim_u8.astype(np.float32) * (1.0 / 255.0), 0.50 * s) * cell_mask

            # Perinuclear organelle cloud (outside nucleus)
            peri_u8 = np.zeros((h, w), dtype=np.uint8)
            peri_polys_int = [
                np.rint(c[None, :] + 1.85 * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]
            cv2.fillPoly(peri_u8, peri_polys_int, 255, lineType=cv2.LINE_AA)
            peri_ring = _fast_blur(peri_u8.astype(np.float32) * (1.0 / 255.0), 1.7 * s)
            peri_ring *= cell_mask * np.clip(1.0 - nm * 1.4, 0.0, 1.0)

            pos_gran = np.clip(cyto_fine - 0.80, 0.0, None) * peri_ring
            neg_gran = np.clip(-cyto_fine - 1.35, 0.0, None) * peri_ring
            opd += 0.14 * pos_gran - 0.12 * neg_gran
            absorb += 0.11 * pos_gran
            scatter += 0.34 * pos_gran + 0.48 * neg_gran

            # Smooth raised oval nuclear dome + delicate crisp envelope ridge
            opd += (0.095 + 0.018 * cyto_med) * nm + 0.11 * nuc_rim
            absorb += 0.090 * nuc_rim
            scatter += 0.15 * nuc_rim

            # Dense high-refractive-index nucleoli (shared exact positions with DAPI/H2B!)
            ncl_u8 = np.zeros((h, w), dtype=np.uint8)
            meta_all = getattr(self, "_cell_nucleoli_meta", [])
            for idx, (ncx, ncy), r_i in zip(nuc_idxs, nuc_centers, nuc_radii):
                asp = float(self._nuc_aspect[idx])
                ori = float(self._nuc_orient[idx])
                co, so = np.cos(ori), np.sin(ori)
                meta_i = meta_all[idx] if idx < len(meta_all) else None
                for ni, (ang, dist_f, rad_f) in enumerate(self._cell_nucleoli[idx]):
                    nr = rad_f * r_i
                    if nr < 0.5:
                        continue
                    lx = dist_f * r_i * asp * np.cos(ang)
                    ly = dist_f * r_i * np.sin(ang)
                    px = ncx + lx * co - ly * so
                    py = ncy + lx * so + ly * co
                    if meta_i is not None and ni < len(meta_i):
                        e_asp, e_deg, dens = meta_i[ni]
                    else:
                        e_asp, e_deg, dens = 1.22, 25.0 * ni, 0.85
                    ax_maj = max(1, int(round(nr * np.sqrt(e_asp) * 4.0)))
                    ax_min = max(1, int(round((nr / np.sqrt(e_asp)) * 4.0)))
                    val = int(np.clip(round(dens * 255.0), 0, 255))
                    cv2.ellipse(
                        ncl_u8,
                        (int(round(px * 4.0)), int(round(py * 4.0))),
                        (ax_maj, ax_min),
                        float(e_deg), 0.0, 360.0,
                        val, -1, lineType=cv2.LINE_AA, shift=2,
                    )
            nucleoli = _fast_blur(ncl_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s)
            nm_gate = np.clip(nm * 1.6, 0.0, 1.0)
            opd += 0.34 * nucleoli * nm_gate
            absorb += 0.23 * nucleoli * nm_gate
            scatter += 0.40 * nucleoli * nm_gate

        # Wound debris particles (if present)
        debris = getattr(self, "_wound_debris", None)
        if debris:
            for ox, oy, r_world, bright in debris:
                ix, iy = int(round(ox * s)), int(round(oy * s))
                ir = max(1, int(round(r_world * s)))
                if 0 <= ix < w and 0 <= iy < h:
                    cv2.circle(opd, (ix, iy), ir, float(0.28 + 0.20 * bright), -1, cv2.LINE_AA)
                    cv2.circle(absorb, (ix, iy), ir, float(0.18 + 0.12 * (1.0 - bright)), -1, cv2.LINE_AA)
                    cv2.circle(scatter, (ix, iy), ir, float(0.55 + 0.30 * bright), -1, cv2.LINE_AA)

        # Allow subclasses (e.g. FucciSim mitotic rounding domes) to augment physical fields
        self._augment_transmitted_fields_full(opd, absorb, scatter, tx_scale)

        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        return opd, absorb, scatter, tx_scale

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return cached viewport-space OpticalPathField for unified condenser optics."""
        cache_key = (
            int(getattr(self, "_tx_geometry_version", 0)),
            round(float(getattr(self, "_time", 0.0)), 6),
        )
        cached = getattr(self, "_tx_fields_cache", None)
        if cached is not None and cached[0] == cache_key:
            opd_full, abs_full, scat_full, tx_scale = cached[1]
        else:
            opd_full, abs_full, scat_full, tx_scale = self._build_transmitted_fields_full()
            self._tx_fields_cache = (cache_key, (opd_full, abs_full, scat_full, tx_scale))

        opd_vp = self._crop_float_field(opd_full, scale=tx_scale)
        abs_vp = self._crop_float_field(abs_full, scale=tx_scale)
        scat_vp = self._crop_float_field(scat_full, scale=tx_scale)
        return OpticalPathField(
            opd=opd_vp,
            absorb=abs_vp,
            scatter=scat_vp,
            scale=self._viewport_bounds().scale,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without double-adding sCMOS noise."""
        if mode_id in (1, 2) and not getattr(self, "_fucci_enabled", False):
            # Prefer clean pre-pipeline image if cached, else render clean without noise
            if mode_id == 1 and self._nuc_clean is not None:
                full = self._nuc_clean
            elif mode_id == 2 and self._mem_clean is not None:
                full = self._mem_clean
            else:
                saved_skip = self._skip_pipeline
                self._skip_pipeline = True
                try:
                    full = self._render_nuc_full() if mode_id == 1 else self._render_mem_full()
                finally:
                    self._skip_pipeline = saved_skip
            vp = self._crop_fov(full)
            if vp.ndim == 3:
                vp = cv2.cvtColor(vp, cv2.COLOR_BGR2GRAY)
            # Remove fixed 5.0 baseline so pure fluorescence photon signal starts at 0
            return np.maximum(vp.astype(np.float32) - np.float32(5.0), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _render_bf_work(self) -> tuple[np.ndarray, int]:
        """Render clean float32 brightfield/phase-contrast at working scale ``ws``."""
        ws = self._voronoi_work_scale()
        self._voronoi_last_ws = ws
        s = float(ws)
        h, w = self.height * ws, self.width * ws
        renderable = getattr(self, '_renderable', None)
        n_rend = len(renderable) if renderable is not None else 0
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        # 1. Neutral phase-contrast substrate (visible in wounds / ghost gaps)
        base_bg = 130.0
        img = np.full((h, w), base_bg, dtype=np.float32)

        # Collect visible cells (normal polygonal vs stage >= 3 rounded apoptotic)
        normal_idxs = []
        normal_polys = []
        normal_anchors = []
        normal_shades = []
        apo_cells = []  # (i, cx, cy, cell_r, stage, shade)

        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and i < n_rend and not renderable[i]):
                continue
            stage = self._get_apoptosis_stage(i)
            # Subtle realistic cell-to-cell optical density variation (~104-116)
            shade = 110.0 + (float(self.cell_gray[i]) - 127.5) * 0.16
            if stage >= 2:
                shade = min(126.0, shade + 7.0 * stage)
            if stage >= 3:
                cx = float(self.cell_centroids[i][0]) * s
                cy = float(self.cell_centroids[i][1]) * s
                cell_r = max(8.0 * s, float(self.nucleus_radii[i] * 2.5) * s)
                apo_cells.append((i, cx, cy, cell_r, stage, shade))
            else:
                pts_i = np.rint(poly * s).astype(np.int32)
                normal_idxs.append(i)
                normal_polys.append(pts_i)
                normal_anchors.append(self.cell_centroids[i] * s)
                normal_shades.append(shade)

        # 2. Cell mask, subtle cell-to-cell base fill, and 3D thickness dome T
        cell_mask_u8 = np.zeros((h, w), dtype=np.uint8)
        dome_u8 = np.zeros((h, w), dtype=np.uint8)

        if normal_polys:
            cv2.fillPoly(cell_mask_u8, normal_polys, 255, lineType=cv2.LINE_AA)
            # Quantized per-cell shade fill (values in [0, 1] scaled from 85..150)
            sh_norm = np.clip((np.array(normal_shades, dtype=np.float32) - 85.0) / 65.0, 0.0, 1.0)
            sh_canvas = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(sh_canvas, normal_polys, sh_norm, bins=24)
            inside = cell_mask_u8 > 0
            img[inside] = 85.0 + sh_canvas[inside].astype(np.float32) * (65.0 / 255.0)

            # 3-layer concentric optical thickness dome scaled toward each cell centroid
            for sc, lv in ((1.0, 90), (0.72, 180), (0.45, 255)):
                if sc == 1.0:
                    cv2.fillPoly(dome_u8, normal_polys, lv, lineType=cv2.LINE_AA)
                else:
                    scaled_polys = [
                        np.rint(anc[None, :] + sc * (p.astype(np.float32) - anc[None, :])).astype(np.int32)
                        for p, anc in zip(normal_polys, normal_anchors)
                    ]
                    cv2.fillPoly(dome_u8, scaled_polys, lv, lineType=cv2.LINE_AA)

        # Apoptotic rounded stage >= 3 cells
        for i, cx, cy, cell_r, stage, shade in apo_cells:
            icx, icy, ir = int(round(cx)), int(round(cy)), max(1, int(round(cell_r)))
            cv2.circle(cell_mask_u8, (icx, icy), ir, 255, -1, cv2.LINE_AA)
            cv2.circle(dome_u8, (icx, icy), ir, 240, -1, cv2.LINE_AA)
            y0, y1 = max(0, icy - ir - 1), min(h, icy + ir + 2)
            x0, x1 = max(0, icx - ir - 1), min(w, icx + ir + 2)
            if y1 > y0 and x1 > x0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                cm = (xx - icx) ** 2 + (yy - icy) ** 2 <= ir * ir
                img[y0:y1, x0:x1][cm] = shade

        cell_mask = cell_mask_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        T = _fast_blur(dome_u8.astype(np.float32) * np.float32(1.0 / 255.0), 2.5 * s)
        T *= cell_mask
        # Subtle optical-path darkening at thicker cell core
        img -= np.float32(11.0) * T

        # 3. Locally morphing cytoplasmic texture + perinuclear granules
        #    Evaluated at band-limited working scale (<=2 px/world) with sub-pixel
        #    bilinear drift and per-cell independent phase so live phase-contrast
        #    granules evolve organically with zero integer-pixel snapping.
        if normal_polys:
            sim_t = float(getattr(self, "_time", 0.0))
            ws_bf = max(1, min(ws, 2))
            wh_bf = self.height * ws_bf
            ww_bf = self.width * ws_bf
            tiles_bf = tiles if ws_bf == ws else _get_texture_tiles(ws_bf)
            tn_bf = tiles_bf["n"]
            idx_arr = np.array(normal_idxs, dtype=np.int32)
            bf_ratio = float(ws_bf) / s
            polys_bf = (
                normal_polys if ws_bf == ws
                else [np.rint(p * bf_ratio).astype(np.int32) for p in normal_polys]
            )
            ph_u8 = np.zeros((wh_bf, ww_bf), dtype=np.uint8)
            _paint_quantized(ph_u8, polys_bf, self._cell_tex_off[idx_arr, 0], bins=32)
            cell_ph = ph_u8.astype(np.float32) * np.float32(2.0 * np.pi / 255.0)
            ref_bf_s = float(max(1, min(int(self.internal_scale), 2)))
            bf_ox_scale = float(ws_bf) / ref_bf_s
            cf_w = _sample_morphing_tile(
                tiles_bf["cyto_fine"], tiles_bf["cyto_fine_b"], tiles_bf["phase"],
                tn_bf, wh_bf, ww_bf, sim_t,
                vel_a=(-0.38 * ws_bf, 0.24 * ws_bf),
                vel_b=(0.30 * ws_bf, -0.34 * ws_bf),
                omega=0.38, phase_amp=1.55,
                ox=int(round(self.seed * 29 * bf_ox_scale)),
                oy=int(round(self.seed * 7 * bf_ox_scale)),
                extra_phase=cell_ph * np.float32(1.5),
            )
            cm_w = _sample_morphing_tile(
                tiles_bf["cyto_med"], tiles_bf["cyto_med_b"], tiles_bf["phase"],
                tn_bf, wh_bf, ww_bf, sim_t,
                vel_a=(0.26 * ws_bf, 0.16 * ws_bf),
                vel_b=(-0.22 * ws_bf, 0.24 * ws_bf),
                omega=0.26, phase_amp=1.35,
                ox=int(round(self.seed * 11 * bf_ox_scale)),
                oy=int(round(self.seed * 17 * bf_ox_scale)),
                extra_phase=cell_ph,
            )
            if (wh_bf, ww_bf) != (h, w):
                cyto_fine = cv2.resize(cf_w, (w, h), interpolation=cv2.INTER_LINEAR)
                cyto_med = cv2.resize(cm_w, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                cyto_fine = cf_w
                cyto_med = cm_w
        else:
            cyto_fine = np.zeros((h, w), dtype=np.float32)
            cyto_med = np.zeros((h, w), dtype=np.float32)

        # Gentle substrate grain outside cells + cytoplasmic heterogeneity inside
        full_ox_scale = s / float(max(1, self.internal_scale))
        sub_tex = _tile_full(
            tiles["cyto_fine"], tile_n, h, w,
            ox=int(round(self.seed * 13 * full_ox_scale)),
            oy=int(round(self.seed * 7 * full_ox_scale)),
        )
        img += (np.float32(1.0) - cell_mask) * (np.float32(1.2) * sub_tex)
        img += cell_mask * (np.float32(4.0) * cyto_med + np.float32(3.4) * cyto_fine)

        # 4. Translucent lighter nuclei + dark nuclear envelope rim + dark nucleoli + perinuclear granules
        nuc_idxs, nuc_centers_i, nuc_radii_i, nuc_polys_i = self._build_nucleus_geometry(renderable=renderable)
        if len(nuc_idxs) > 0:
            ratio = s / float(self.internal_scale)
            if ratio != 1.0:
                nuc_centers = nuc_centers_i * np.float32(ratio)
                nuc_radii = nuc_radii_i * np.float32(ratio)
                nuc_polys_f = nuc_polys_i * np.float32(ratio)
            else:
                nuc_centers = nuc_centers_i
                nuc_radii = nuc_radii_i
                nuc_polys_f = nuc_polys_i
            nuc_polys_int = [np.rint(p).astype(np.int32) for p in nuc_polys_f]
            inner_polys_int = [
                np.rint(c[None, :] + np.float32(0.62) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]
            nm_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(nm_u8, nuc_polys_int, 195, lineType=cv2.LINE_AA)
            cv2.fillPoly(nm_u8, inner_polys_int, 255, lineType=cv2.LINE_AA)
            nm = _fast_blur(nm_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.85 * s)
            np.minimum(nm, np.float32(1.0), out=nm)

            # Perinuclear organelle ring (1.0x to 1.85x nuclear radius, outside nucleus)
            peri_u8 = np.zeros((h, w), dtype=np.uint8)
            peri_polys_int = [
                np.rint(c[None, :] + np.float32(1.85) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]
            cv2.fillPoly(peri_u8, peri_polys_int, 255, lineType=cv2.LINE_AA)
            peri_ring = _fast_blur(peri_u8.astype(np.float32) * np.float32(1.0 / 255.0), 1.8 * s)
            peri_ring *= cell_mask
            peri_ring *= np.clip(np.float32(1.0) - nm * np.float32(1.4), np.float32(0.0), np.float32(1.0))

            # Dark perinuclear phase granules + occasional tiny bright refractile vesicles
            img -= np.float32(22.0) * np.maximum(cyto_fine - np.float32(0.72), np.float32(0.0)) * peri_ring
            img += np.float32(15.0) * np.maximum(-cyto_fine - np.float32(1.40), np.float32(0.0)) * peri_ring

            # Smooth, subtly clearer mid-grey nucleoplasm (dampens noisy cytoplasmic grain inside nucleus
            # so nuclei read as delicate translucent ovals with crisp dark nucleoli, never bright white bulbs)
            img -= cell_mask * (np.float32(2.6) * cyto_fine + np.float32(1.4) * cyto_med) * nm
            img += (np.float32(10.5) + np.float32(2.0) * cyto_med) * nm

            # Crisp delicate dark nuclear envelope rim from optical-path gradient
            nuc_env = _fast_blur(nm, 0.88 * s)
            nuc_env -= nm
            np.maximum(nuc_env, np.float32(0.0), out=nuc_env)
            img -= np.float32(38.0) * nuc_env

            # 1-3 crisp irregular varied-size phase-dark nucleoli inside each smooth nucleus (shared with DAPI!)
            nucleoli = self._render_nucleoli_field(
                nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
            )
            nucl_halo = _fast_blur(nucleoli, 0.80 * s)
            nucl_halo -= nucleoli
            np.maximum(nucl_halo, np.float32(0.0), out=nucl_halo)
            nm_gate = np.minimum(nm * np.float32(1.6), np.float32(1.0))
            img -= (np.float32(44.0) + np.float32(3.0) * cyto_fine) * nucleoli * nm_gate
            img += np.float32(10.0) * nucl_halo * nm

        # 5. Delicate organic cell-cell junctions & patchy luminous phase-contrast Becke glints
        junc_halo_u8 = np.zeros((h, w), dtype=np.uint8)
        junc_seam_u8 = np.zeros((h, w), dtype=np.uint8)
        halo_t = max(1, int(round(1.20 * s)))
        seam_t = max(1, int(round(0.60 * s)))
        if normal_polys:
            cv2.polylines(junc_halo_u8, normal_polys, True, 255, thickness=halo_t, lineType=cv2.LINE_AA)
            cv2.polylines(junc_seam_u8, normal_polys, True, 255, thickness=seam_t, lineType=cv2.LINE_AA)
        for i, cx, cy, cell_r, stage, shade in apo_cells:
            icx, icy, ir = int(round(cx)), int(round(cy)), max(1, int(round(cell_r)))
            cv2.circle(junc_halo_u8, (icx, icy), ir + max(1, int(round(1.1 * s))),
                       255, max(2, int(round(1.8 * s))), cv2.LINE_AA)
            cv2.circle(junc_seam_u8, (icx, icy), ir,
                       255, max(1, int(round(0.8 * s))), cv2.LINE_AA)

        # Suppress artificial junction lines along the clipped outer frame edges
        b = max(2, int(round(1.25 * s)))
        for jc in (junc_halo_u8, junc_seam_u8):
            jc[:b, :] = 0
            jc[-b:, :] = 0
            jc[:, :b] = 0
            jc[:, -b:] = 0

        # Modulate junctions with smooth periodic field so phase-bright glints appear
        # organically along curved segments & vertices rather than a uniform white fence
        mem_mod = _tile_full(
            tiles["membrane"], tile_n, h, w,
            ox=int(round(self.seed * 19 * full_ox_scale)),
            oy=int(round(self.seed * 23 * full_ox_scale)),
        )
        j_mod = np.clip(np.float32(0.42) + np.float32(0.76) * mem_mod, np.float32(0.14), np.float32(1.62))

        halo_field = _fast_blur(junc_halo_u8.astype(np.float32) * np.float32(1.0 / 255.0), 1.05 * s)
        seam_field = _fast_blur(junc_seam_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.38 * s)
        # Preserve integrated line energy when integer stroke thickness clamps at low working scale
        halo_gain = np.float32(76.0 * min(1.0, (1.20 * s) / float(halo_t)))
        seam_gain = np.float32(58.0 * min(1.0, (0.60 * s) / float(seam_t)))
        img += halo_gain * halo_field * j_mod
        img -= seam_gain * seam_field * np.clip(
            np.float32(0.84) + np.float32(0.24) * mem_mod, np.float32(0.56), np.float32(1.26),
        )

        # Free-edge Becke halo (soft non-clipping halo along wound edges & rounded apoptotic cells)
        extra = np.float32(0.55) * _fast_blur(cell_mask, 0.6 * s) + np.float32(0.45) * T
        edge_halo = _fast_blur(extra, 2.2 * s)
        edge_halo -= extra
        np.maximum(edge_halo, np.float32(0.0), out=edge_halo)
        img += np.float32(94.0) * edge_halo * np.clip(
            np.float32(0.76) + np.float32(0.32) * mem_mod, np.float32(0.42), np.float32(1.25),
        )

        # Gentle overall optical-system softness
        img = _fast_blur(img, 0.34 * s)
        return img, ws

    def _render_bf_full(self) -> np.ndarray:
        """Render full brightfield/phase-contrast epithelial monolayer at internal resolution."""
        img, ws = self._render_bf_work()
        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)

        # Wound debris (BF: small dark fragments)
        self._draw_wound_debris(img_u8, channel="bf", scale=ws)

        if not self._skip_pipeline:
            img_u8 = self._apply_voronoi_pipeline(
                self._bf_pipeline, img_u8,
                wavelength_nm=0, mode=0,
            )
        if img_u8.shape[:2] != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    def _draw_wound_debris(self, img, channel: str, scale: int | None = None):
        """Draw shed cellular fragments inside the wound mask.

        Real scratch wounds leave membrane bits / nuclear chromatin /
        organelle debris in the gap. ``_wound_debris`` is populated by
        ``create_wound``; rendered as small dim spots whose appearance
        depends on the channel:
          - "bf"        — dark spots against the cytoplasm grey
          - "nuc"       — faint signal (nuclear material leaks)
          - "mem"       — small membrane fragments
        """
        debris = getattr(self, "_wound_debris", None)
        if not debris:
            return
        s = float(scale if scale is not None else self.internal_scale)
        ih, iw = img.shape[:2]
        is_3ch = img.ndim == 3
        for ox, oy, r_world, bright in debris:
            ix, iy = int(round(ox * s)), int(round(oy * s))
            ir = max(1, int(r_world * s))
            if 0 <= ix < iw and 0 <= iy < ih:
                if channel == "bf":
                    val = int(60 + 40 * (1 - bright))   # dark, 60–100
                elif channel == "nuc":
                    val = int(bright * 90)              # dim ~20–50
                else:  # mem
                    val = int(bright * 110)             # dim ~25–60
                color = (val, val, val) if is_3ch else val
                cv2.circle(img, (ix, iy), ir, color, -1, cv2.LINE_AA)

    def _render_nuc_full(self) -> np.ndarray:
        """Render full DAPI nuclear fluorescence image at internal resolution."""
        ws = self._voronoi_work_scale()
        self._voronoi_last_ws = ws
        s = float(ws)
        h, w = self.height * ws, self.width * ws
        renderable = getattr(self, '_renderable', None)
        n_rend = len(renderable) if renderable is not None else 0
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        # Near-black epifluorescence baseline (~5 ADU) + faint perinuclear cytoplasmic autofluorescence
        img = np.full((h, w), 5.0, dtype=np.float32)

        cell_polys = [
            np.rint(poly * s).astype(np.int32)
            for i, poly in enumerate(self.render_polygons[: self.n_cells])
            if len(poly) >= 3 and (renderable is None or i >= n_rend or renderable[i])
        ]
        cell_mask_f = None
        if cell_polys:
            cm = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(cm, cell_polys, 255, lineType=cv2.LINE_AA)
            cell_mask_f = cm.astype(np.float32) * np.float32(1.0 / 255.0)
            cyto_af = _tile_full(tiles["cyto_med"], tile_n, h, w, ox=self.seed * 17, oy=self.seed * 13)
            img += cell_mask_f * np.clip(np.float32(2.6) + np.float32(1.2) * cyto_af, np.float32(1.0), np.float32(4.8))

        # Vectorized domed nuclei (bright on dark background)
        nuc_idxs, nuc_centers_i, nuc_radii_i, nuc_polys_i = self._build_nucleus_geometry(
            renderable=renderable, positive_mask=self.has_nucleus_marker,
        )
        if len(nuc_idxs) > 0:
            ratio = s / float(self.internal_scale)
            if ratio != 1.0:
                nuc_centers = nuc_centers_i * np.float32(ratio)
                nuc_radii = nuc_radii_i * np.float32(ratio)
                nuc_polys_f = nuc_polys_i * np.float32(ratio)
            else:
                nuc_centers = nuc_centers_i
                nuc_radii = nuc_radii_i
                nuc_polys_f = nuc_polys_i

            vals = np.clip(self.nucleus_intensity[nuc_idxs], 0.0, 1.25).astype(np.float32)
            vmax = max(1.0, float(vals.max()))
            v_norm = vals / np.float32(vmax)

            nuc_polys_int = [np.rint(p).astype(np.int32) for p in nuc_polys_f]
            mid_polys_int = [
                np.rint(c[None, :] + np.float32(0.78) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]
            inner_polys_int = [
                np.rint(c[None, :] + np.float32(0.50) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]

            dome_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(dome_u8, nuc_polys_int, 0.66 * v_norm, bins=32)
            _paint_quantized(dome_u8, mid_polys_int, 0.88 * v_norm, bins=32)
            _paint_quantized(dome_u8, inner_polys_int, v_norm, bins=32)
            dome = _fast_blur(dome_u8.astype(np.float32) * np.float32(vmax / 255.0), 0.64 * s)

            # Faint realistic perinuclear cytoplasmic autofluorescence halo
            peri_u8 = np.zeros((h, w), dtype=np.uint8)
            peri_polys_int = [
                np.rint(c[None, :] + np.float32(1.85) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]
            cv2.fillPoly(peri_u8, peri_polys_int, 255, lineType=cv2.LINE_AA)
            peri_af = _fast_blur(peri_u8.astype(np.float32) * np.float32(1.0 / 255.0), 3.0 * s)
            if cell_mask_f is not None:
                peri_af *= cell_mask_f
            img += np.float32(3.8) * peri_af

            # Subtle crisp nuclear lamina heterochromatin brightening near periphery
            rim_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_t = max(1, int(round(0.60 * s)))
            q_rim = np.clip(np.rint(v_norm * 16), 0, 16).astype(np.int32)
            for k in np.unique(q_rim):
                if k <= 0:
                    continue
                grp = [nuc_polys_int[j] for j in np.flatnonzero(q_rim == k)]
                cv2.polylines(rim_u8, grp, True, int(round(k * 255.0 / 16.0)),
                              thickness=rim_t, lineType=cv2.LINE_AA)
            rim = _fast_blur(rim_u8.astype(np.float32) * np.float32(vmax / 255.0), 0.56 * s)

            sig = np.float32(174.0) * dome + np.float32(28.0) * rim

            if self.textured_nuclei:
                # Multi-scale chromatin mottling (coarse domains + crisp fine nucleoplasmic grain)
                chrom_tex = self._sample_cell_texture(
                    tiles["chromatin"], tile_n, nuc_idxs, nuc_polys_int, nuc_centers,
                    target_shape=(h, w),
                )
                fine_tex = self._sample_cell_texture(
                    tiles["cyto_fine"], tile_n, nuc_idxs, nuc_polys_int, nuc_centers,
                    target_shape=(h, w),
                )
                # Shared irregular varied-size dark nucleolar voids + perinucleolar heterochromatin ring
                nucleoli = self._render_nucleoli_field(
                    nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
                )
                perinuc_het = _fast_blur(nucleoli, 0.90 * s)
                perinuc_het -= nucleoli
                np.maximum(perinuc_het, np.float32(0.0), out=perinuc_het)
                # Bright irregular heterochromatin chromocenters
                chromo = self._render_chromocenters_field(
                    nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
                )

                chrom_mod = np.clip(
                    np.float32(0.96) + np.float32(0.30) * chrom_tex + np.float32(0.16) * fine_tex
                    + np.float32(0.16) * np.maximum(chrom_tex - np.float32(0.55), np.float32(0.0)),
                    np.float32(0.46), np.float32(1.52),
                )
                sig *= chrom_mod
                # Add chromocenters & perinucleolar chromatin (masked cleanly inside nuclear dome)
                nuc_gate = np.clip(dome * np.float32(1.45), np.float32(0.0), np.float32(1.0))
                sig += (np.float32(76.0) * chromo + np.float32(50.0) * perinuc_het) * nuc_gate * (np.float32(1.0) - np.float32(0.84) * nucleoli)
                # Crisp irregular dark nucleolar cavities (deep mottled indigo, never flat 0 holes)
                void_depth = np.clip(np.float32(0.70) + np.float32(0.09) * chrom_tex, np.float32(0.58), np.float32(0.80))
                sig *= (np.float32(1.0) - void_depth * nucleoli)

            # Soft widefield epifluorescence glow
            sig += np.float32(0.12) * _fast_blur(sig, 3.6 * s)
            img += sig

        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        self._draw_wound_debris(img_u8, channel="nuc", scale=ws)

        if not self._skip_pipeline:
            img_u8 = self._apply_voronoi_pipeline(
                self._nuc_pipeline, img_u8,
                wavelength_nm=self.nuc_wavelength, mode=1,
            )
        if img_u8.shape[:2] != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    def _render_mem_full(self) -> np.ndarray:
        """Render full E-cadherin / membrane junction fluorescence at internal resolution.

        Glowing cell-cell junctions trace the exact same organic curved boundaries
        as phase-contrast, with subtle micro-clustered intensity variation,
        brighter tricellular vertices, faint mottled cytoplasmic ER/Golgi pool,
        and soft widefield PSF glow.

        Twin-stain mode override: render the SAME content as the nucleus
        channel, just routed through the membrane pipeline (mScarlet3
        wavelength) for pure chromatic-aberration benchmarking.
        """
        if getattr(self, "twin_stain_mode", False):
            saved = self._skip_pipeline
            self._skip_pipeline = True
            base = self._render_nuc_full()
            self._skip_pipeline = saved
            if not self._skip_pipeline:
                base = self._apply_voronoi_pipeline(
                    self._mem_pipeline, base,
                    wavelength_nm=self.mem_wavelength, mode=2,
                )
            return base

        ws = self._voronoi_work_scale()
        self._voronoi_last_ws = ws
        s = float(ws)
        h, w = self.height * ws, self.width * ws
        lt_exact = 0.95 * s
        lt = max(1, int(round(lt_exact)))
        lt_energy = min(1.0, lt_exact / float(lt))
        renderable = getattr(self, '_renderable', None)
        n_rend = len(renderable) if renderable is not None else 0
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        # Near-black epifluorescence background
        img = np.full((h, w), 3.0, dtype=np.float32)

        # 1. Faint mottled cytoplasmic E-cadherin / ER-Golgi pool (NOT flat bright polygons!)
        pos_polys = []
        pos_idxs = []
        pos_anchors = []
        neg_polys = []
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and i < n_rend and not renderable[i]):
                continue
            pts_i = np.rint(poly * s).astype(np.int32)
            if self.has_membrane_marker[i]:
                pos_polys.append(pts_i)
                pos_idxs.append(i)
                pos_anchors.append(self.cell_centroids[i] * s)
            else:
                neg_polys.append(pts_i)

        if neg_polys:
            neg_m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(neg_m, neg_polys, 255, lineType=cv2.LINE_AA)
            img += np.float32(2.5 / 255.0) * neg_m.astype(np.float32)

        if pos_polys:
            pos_m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(pos_m, pos_polys, 255, lineType=cv2.LINE_AA)
            pos_m_f = pos_m.astype(np.float32) * np.float32(1.0 / 255.0)
            cyto_med = self._sample_cell_texture(
                tiles["cyto_med"], tile_n,
                np.array(pos_idxs, dtype=np.int32),
                pos_polys,
                np.array(pos_anchors, dtype=np.float32),
                target_shape=(h, w),
            )
            # Subtle cytoplasmic autofluorescence (~8-16 ADU)
            img += pos_m_f * np.clip(np.float32(11.5) + np.float32(4.5) * cyto_med, np.float32(4.0), np.float32(20.0))

            # Subtle perinuclear Golgi E-cadherin secretory pool
            golgi_u8 = np.zeros((h, w), dtype=np.uint8)
            cos_f, sin_f = math.cos, math.sin
            for idx in pos_idxs:
                ncx, ncy = self._nuc_center(idx)
                nr = max(3.0, float(self.nucleus_radii[idx]))
                ga = float(self._cell_golgi_angle[idx])
                gx = (ncx + cos_f(ga) * nr * 1.15) * s
                gy = (ncy + sin_f(ga) * nr * 1.15) * s
                gr = max(1, int(round(nr * 0.42 * s)))
                mi = float(self.membrane_intensity[idx])
                val = int(round((0.0 if mi < 0.0 else (1.0 if mi > 1.0 else mi)) * 180.0))
                if 0.0 <= gx < w and 0.0 <= gy < h:
                    cv2.circle(golgi_u8, (int(round(gx)), int(round(gy))), gr, val, -1, cv2.LINE_AA)
            img += np.float32(0.085) * _fast_blur(golgi_u8.astype(np.float32), 2.2 * s) * pos_m_f

        # 2. Glowing cell-cell junctions along organic warped cell boundaries
        junc_u8 = np.zeros((h, w), dtype=np.uint8)

        # Base polygon junctions (covers free/outer boundaries & apoptotic blebs)
        # Compensate for cv2.LINE_AA minimum ~1.4px stroke width at ws=1 vs ws=4
        aa_norm = 0.72 if ws == 1 else (0.90 if ws == 2 else 1.0)
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or not self.has_membrane_marker[i]:
                continue
            if renderable is not None and i < n_rend and not renderable[i]:
                continue
            stage = self._get_apoptosis_stage(i)
            val_f = float(self.membrane_intensity[i]) * 145.0 * lt_energy * aa_norm
            intensity = 0 if val_f < 0.0 else (255 if val_f > 255.0 else int(val_f))
            pts = np.rint(poly * s).astype(np.int32).reshape(-1, 1, 2)

            if stage >= 3:
                cx, cy = self.cell_centroids[i]
                bleb_r = max(8.0 * s, float(self.nucleus_radii[i] * 2.0) * s)
                n_blebs = 5 + stage * 2
                bleb_intensity = max(30, intensity // 2)
                brng = np.random.default_rng(self.seed + i * 1000 + stage)
                for _ in range(n_blebs):
                    angle = float(brng.uniform(0, 2 * math.pi))
                    dist = float(brng.uniform(bleb_r * 0.5, bleb_r * 1.3))
                    bx = int(float(cx) * s + math.cos(angle) * dist)
                    by = int(float(cy) * s + math.sin(angle) * dist)
                    br = int(brng.integers(2, 5) * s)
                    if 0 <= bx < w and 0 <= by < h:
                        cv2.circle(junc_u8, (bx, by), br, bleb_intensity, lt, cv2.LINE_AA)
            elif stage >= 2:
                dim_intensity = max(20, intensity // 2)
                cv2.polylines(junc_u8, [pts], True, dim_intensity,
                              thickness=max(2, lt), lineType=cv2.LINE_AA)
            else:
                cv2.polylines(junc_u8, [pts], True, intensity,
                              thickness=max(2, lt), lineType=cv2.LINE_AA)

        # Identify tricellular vertices
        junction_gap = getattr(self, 'junction_gap_radius', 0)
        vert_degree = {}
        n = self.n_cells
        for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
            if p1 >= n or p2 >= n:
                continue
            vert_indices = self.vor.ridge_vertices[ridge_idx]
            if -1 in vert_indices:
                continue
            for vi in vert_indices:
                vert_degree[vi] = vert_degree.get(vi, 0) + 1
        tricell_vertices = {vi for vi, deg in vert_degree.items() if deg >= 3}

        # Shared-boundary ridges (subdivided + batched single warp to match render_polygons!)
        seed_i = int(self.seed)
        w_lim = float(self.width - 1)
        h_lim = float(self.height - 1)
        vor_verts = self.vor.vertices
        ridge_segs_raw: list[np.ndarray] = []
        ridge_draw_meta: list[tuple[int, int, int, int]] = []  # (start, end, bright, thick)
        r_cursor = 0
        subdiv_closed = _SUBDIV_T_CLOSED
        hypot_f, ceil_f = math.hypot, math.ceil

        for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
            if p1 >= n or p2 >= n:
                continue
            if not (self.has_membrane_marker[p1] and self.has_membrane_marker[p2]):
                continue
            p1_ok = renderable is None or p1 >= n_rend or renderable[p1]
            p2_ok = renderable is None or p2 >= n_rend or renderable[p2]
            if not p1_ok and not p2_ok:
                continue
            wound_edge = p1_ok != p2_ok
            alive_idx = p1 if p1_ok else p2
            if self._get_apoptosis_stage(alive_idx) >= 2:
                continue
            vert_indices = self.vor.ridge_vertices[ridge_idx]
            if -1 in vert_indices:
                continue
            vv0 = vor_verts[vert_indices[0]]
            vv1 = vor_verts[vert_indices[1]]
            x1_r = 0.0 if vv0[0] < 0.0 else (w_lim if vv0[0] > w_lim else float(vv0[0]))
            y1_r = 0.0 if vv0[1] < 0.0 else (h_lim if vv0[1] > h_lim else float(vv0[1]))
            x2_r = 0.0 if vv1[0] < 0.0 else (w_lim if vv1[0] > w_lim else float(vv1[0]))
            y2_r = 0.0 if vv1[1] < 0.0 else (h_lim if vv1[1] > h_lim else float(vv1[1]))

            if not wound_edge and junction_gap > 0:
                dx_r = x2_r - x1_r
                dy_r = y2_r - y1_r
                length = hypot_f(dx_r, dy_r)
                if length > 0.0:
                    ux_r = dx_r / length
                    uy_r = dy_r / length
                    gap_use = min(float(junction_gap), length * 0.4)
                    if vert_indices[0] in tricell_vertices:
                        x1_r += ux_r * gap_use
                        y1_r += uy_r * gap_use
                    if vert_indices[1] in tricell_vertices:
                        x2_r -= ux_r * gap_use
                        y2_r -= uy_r * gap_use

            avg_int = (
                float(self.membrane_intensity[alive_idx]) if wound_edge
                else 0.5 * (float(self.membrane_intensity[p1]) + float(self.membrane_intensity[p2]))
            )
            a_id, b_id = (int(p1), int(p2)) if p1 < p2 else (int(p2), int(p1))
            h1 = ((seed_i * 73856093) ^ (a_id * 19349663) ^ (b_id * 83492791)) & 0xFFFFFFFF
            h1 = ((h1 ^ (h1 >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
            u1 = ((h1 ^ (h1 >> 16)) & 0xFFFF) / 65535.0
            h2 = ((h1 * 0x45D9F3B) ^ 0x9E3779B9) & 0xFFFFFFFF
            u2 = ((h2 ^ (h2 >> 16)) & 0xFFFF) / 65535.0
            int_var = 0.80 + 0.40 * u1
            bright = min(255, int(avg_int * 215.0 * int_var))
            if wound_edge:
                bright = int(bright * 0.65)
                want_t = lt_exact * 1.4
                ridge_thick = max(1, int(round(want_t)))
            else:
                want_t = lt_exact * (0.75 + 0.60 * u2)
                ridge_thick = max(1, int(round(want_t)))
            if ridge_thick > want_t:
                bright = int(bright * (want_t / float(ridge_thick)))
            if aa_norm < 1.0:
                bright = int(bright * aa_norm)

            ex = x2_r - x1_r
            ey = y2_r - y1_r
            n_sub = int(ceil_f(hypot_f(ex, ey) * 0.2))
            if n_sub < 3:
                n_sub = 3
            elif n_sub > 10:
                n_sub = 10
            t_arr = subdiv_closed[n_sub]
            seg_pts = np.empty((n_sub + 1, 2), dtype=np.float64)
            seg_pts[:, 0] = x1_r + t_arr[:, 0] * ex
            seg_pts[:, 1] = y1_r + t_arr[:, 0] * ey
            ridge_segs_raw.append(seg_pts)
            ridge_draw_meta.append((r_cursor, r_cursor + n_sub + 1, bright, ridge_thick))
            r_cursor += n_sub + 1

        if ridge_segs_raw:
            warped_ridges = np.rint(self._warp_points(np.vstack(ridge_segs_raw)) * s).astype(np.int32)
            for st, en, bright, ridge_thick in ridge_draw_meta:
                pts_seg = warped_ridges[st:en].reshape(-1, 1, 2)
                cv2.polylines(junc_u8, [pts_seg], False, bright,
                              thickness=ridge_thick, lineType=cv2.LINE_AA)

        # Tricellular junction gaps vs soft cadherin vertex enrichment
        tri_glow = 0.0
        if tricell_vertices:
            tri_arr = np.array(
                [np.clip(self.vor.vertices[vi], [0, 0], [self.width - 1, self.height - 1])
                 for vi in tricell_vertices],
                dtype=np.float64,
            )
            tri_warped = self._warp_points(tri_arr)
            if junction_gap > 0:
                gap_r = max(1, int(round(junction_gap * s)))
                for vx, vy in tri_warped:
                    cv2.circle(junc_u8, (int(round(vx * s)), int(round(vy * s))),
                               gap_r, 0, -1, cv2.LINE_AA)
            else:
                # Modest soft brightening at tricellular vertices (~1.35x lateral E-cadherin)
                tri_u8 = np.zeros((h, w), dtype=np.uint8)
                vertex_r = max(1, int(round(1.35 * s)))
                for vx, vy in tri_warped:
                    if 0 <= vx < self.width and 0 <= vy < self.height:
                        cv2.circle(tri_u8, (int(round(vx * s)), int(round(vy * s))),
                                   vertex_r, 255, -1, cv2.LINE_AA)
                tri_glow = _fast_blur(tri_u8.astype(np.float32) * np.float32(1.0 / 255.0), 1.1 * s)

        # Suppress artificial junction lines along the clipped outer frame edges
        b = max(2, int(round(1.15 * s)))
        junc_u8[:b, :] = 0
        junc_u8[-b:, :] = 0
        junc_u8[:, :b] = 0
        junc_u8[:, -b:] = 0

        # Organic E-cadherin micro-clustering along junctions + widefield PSF glow
        mem_ox_scale = s / float(max(1, self.internal_scale))
        mem_tex = _tile_full(
            tiles["membrane"], tile_n, h, w,
            ox=int(round(self.seed * 19 * mem_ox_scale)),
            oy=int(round(self.seed * 23 * mem_ox_scale)),
        )
        j_mod = np.clip(np.float32(0.76) + np.float32(0.40) * mem_tex, np.float32(0.38), np.float32(1.42))
        junc_f = junc_u8.astype(np.float32) * j_mod + np.float32(62.0) * tri_glow
        junc_soft = np.float32(1.16) * _fast_blur(junc_f, 0.46 * s)
        junc_glow = np.float32(0.19) * _fast_blur(junc_f, 3.6 * s)

        img += junc_soft + junc_glow
        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)

        self._draw_wound_debris(img_u8, channel="mem", scale=ws)

        if not self._skip_pipeline:
            img_u8 = self._apply_voronoi_pipeline(
                self._mem_pipeline, img_u8,
                wavelength_nm=self.mem_wavelength, mode=2,
            )
        if img_u8.shape[:2] != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    def _render_cyto_full(self) -> np.ndarray:
        """Render cytoplasm fluorescence channel at internal resolution."""
        s = self.internal_scale
        img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)

        renderable = getattr(self, '_renderable', None)
        for i, poly in enumerate(self.render_polygons[:self.n_cells]):
            if len(poly) < 3 or not self.has_cytoplasm_marker[i]:
                continue
            if renderable is not None and not renderable[i]:
                continue
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            intensity = int(self.cytoplasm_intensity[i] * 180)
            cv2.fillPoly(img, [pts], (intensity, intensity, intensity))
            ncx, ncy = self._nuc_center(i)
            if 0 <= ncx < self.width and 0 <= ncy < self.height:
                nuc_val = max(0, int(intensity * 0.15))
                self._draw_nucleus(img, i, (nuc_val, nuc_val, nuc_val), -1)

        if not self._skip_pipeline:
            img = self._nuc_pipeline.apply(img)
        return img

    def _render_dic_full(self, shear_angle: float = 0.785) -> np.ndarray:
        """Render DIC image at internal resolution."""
        s = self.internal_scale
        opl = np.full((self._ih, self._iw), 0.0, dtype=np.float32)
        renderable = getattr(self, '_renderable', None)
        for i, poly in enumerate(self.render_polygons[:self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            cell_opl = float(self.cell_gray[i]) / 255.0 * 0.5 + 0.3
            mask = np.zeros((self._ih, self._iw), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            opl[mask > 0] = cell_opl

        for i in range(self.n_cells):
            if renderable is not None and not renderable[i]:
                continue
            ncx, ncy = self._nuc_center(i)
            r = max(3 * s, self._s(self.nucleus_radii[i]))
            ix, iy = self._s(ncx), self._s(ncy)
            if 0 <= ncx < self.width and 0 <= ncy < self.height:
                mask = np.zeros((self._ih, self._iw), dtype=np.uint8)
                asp = self._nuc_aspect[i]
                angle_deg = np.degrees(self._nuc_orient[i])
                axes = (int(round(r * asp)), r)
                cv2.ellipse(mask, (ix, iy), axes, angle_deg, 0, 360, 255, -1)
                opl[mask > 0] = 0.8

        k = max(3, 5 * s) | 1  # ensure odd kernel
        opl = cv2.GaussianBlur(opl, (k, k), 1.0 * s)

        dx = cv2.Sobel(opl, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(opl, cv2.CV_32F, 0, 1, ksize=3)
        dic = dx * np.cos(shear_angle) + dy * np.sin(shear_angle)

        dic_img = (128 + dic * 350).clip(0, 255).astype(np.uint8)
        dic_bgr = cv2.merge([dic_img, dic_img, dic_img])

        if not self._skip_pipeline:
            dic_bgr = self._bf_pipeline.apply(dic_bgr)
        return dic_bgr

    def enable_dic_channel(self, core=None, shear_angle: float = 0.785):
        """Render and register DIC as an extra channel.

        Returns the mode_id assigned to this channel.
        """
        dic_img = self._render_dic_full(shear_angle)
        mode_id = self.add_channel(
            "dic", dic_img,
            filter_label="Electra1(402/454)", led_label="BLUE",
        )
        if core is not None:
            core.defineConfig("Channel", "dic-channel",
                              "LED", "Label", "BLUE")
            core.defineConfig("Channel", "dic-channel",
                              "Filter Wheel", "Label", "Electra1(402/454)")
        return mode_id

    def enable_cytoplasm_channel(self, core=None,
                                 filter_label: str = "TagGFP2(483/506)",
                                 led_label: str = "BLUE",
                                 wavelength_nm: int = 488):
        """Render and register cytoplasm as an extra channel.

        Call after setting has_cytoplasm_marker and cytoplasm_intensity.
        Optionally pass a core object to register the Channel config.

        ``filter_label`` is the canonical Filter Wheel label used both
        for the Channel config AND as the cytoplasm donor/observer
        label when 3-way spectral bleed is enabled (see
        ``enable_spectral_bleed(cyto_label=...)``).

        Returns the mode_id assigned to this channel.
        """
        cyto_img = self._render_cyto_full()
        mode_id = self.add_channel(
            "cytoplasm", cyto_img,
            filter_label=filter_label, led_label=led_label,
        )
        self._cyto_mode_id = mode_id
        self._cyto_wavelength = wavelength_nm
        if core is not None:
            core.defineConfig("Channel", "cytoplasm-channel",
                              "LED", "Label", led_label)
            core.defineConfig("Channel", "cytoplasm-channel",
                              "Filter Wheel", "Label", filter_label)
        # If 3-way bleed was enabled BEFORE the cytoplasm channel was
        # registered, invalidate caches so the next snap composes the
        # cytoplasm donor into the leak pass.
        if (getattr(self, "_bleed_three_way", False)
                and getattr(self, "_spectral_bleed_enabled", False)):
            self._nuc_full = None
            self._mem_full = None
            self._nuc_clean = None
            self._mem_clean = None
            self._cyto_clean = None
        return mode_id

    def _render_translocation_full(self) -> np.ndarray:
        """Render GFP translocation reporter at internal resolution.

        Shows a protein (e.g. NF-kB-GFP) distributed between nucleus and
        cytoplasm. Nuclear fraction is controlled by _transloc_nuc_fraction.
        """
        s = self.internal_scale
        img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)
        renderable = getattr(self, '_renderable', None)
        nuc_frac = getattr(self, '_transloc_nuc_fraction', None)
        total = getattr(self, '_transloc_total_reporter', None)
        if nuc_frac is None or total is None:
            return img

        # Cytoplasmic GFP: fill cell polygon with (1 - nuc_fraction) * total
        for i, poly in enumerate(self.render_polygons[:self.n_cells]):
            if len(poly) < 3:
                continue
            if renderable is not None and not renderable[i]:
                continue
            cyto_signal = (1.0 - nuc_frac[i]) * total[i]
            intensity = int(cyto_signal * 120)
            pts = (poly * s).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(img, [pts], (intensity, intensity, intensity))

        # Nuclear GFP: bright nuclei where nuc_fraction is high
        for i in range(self.n_cells):
            if renderable is not None and not renderable[i]:
                continue
            ncx, ncy = self._nuc_center(i)
            if not (0 <= ncx < self.width and 0 <= ncy < self.height):
                continue
            nuc_signal = nuc_frac[i] * total[i]
            intensity = int(nuc_signal * 200)
            self._draw_nucleus(img, i, (intensity, intensity, intensity), -1)

        if not self._skip_pipeline:
            img = self._nuc_pipeline.apply(img, wavelength_nm=488)
        return img

    # ---- SimulationBridge-compatible interface ----

    def _render_for_mode(self, mode):
        """Render full-resolution image for the given channel mode.

        Handles both live_pipeline mode (re-apply per-channel pipeline with
        bleaching on clean images) and static mode (return pre-rendered images,
        with Z-layer compositing for nucleus channel when enabled).
        """
        exposure = getattr(self, '_current_exposure', 50.0)
        want_ws = self._voronoi_work_scale()
        last_ws = getattr(self, '_voronoi_last_ws', None)
        if last_ws is not None and last_ws != want_ws:
            self._invalidate_render_cache()

        if self.live_pipeline:
            if self._bf_clean is None:
                self._render_full_tissue()
            # Live pipeline: re-apply per-channel pipeline with bleaching
            pipelines = {0: self._bf_pipeline, 1: self._nuc_pipeline, 2: self._mem_pipeline}
            cleans = {0: self._bf_clean, 1: self._nuc_clean, 2: self._mem_clean}
            wavelengths = {0: 0, 1: self.nuc_wavelength, 2: self.mem_wavelength}
            if mode in pipelines and mode in cleans:
                return pipelines[mode].apply_with_bleach(
                    cleans[mode].copy(), exposure_ms=exposure,
                    wavelength_nm=wavelengths.get(mode, 0))
            elif mode in self._extra_channels:
                return self._extra_channels[mode]["image"]
            return self._bf_pipeline.apply_with_bleach(
                self._bf_clean.copy(), exposure_ms=exposure)
        else:
            # Static mode (default): lazy per-channel rebuild when no crosstalk/bleed
            if self.crosstalk or getattr(self, "_spectral_bleed_enabled", False):
                if self._bf_full is None or self._nuc_full is None or self._mem_full is None:
                    self._render_full_tissue()
            if mode == 0:
                if self._bf_full is None:
                    self._bf_full = self._render_bf_full()
                return self._bf_full
            elif mode == 1:
                if self._nuc_z_layers is not None:
                    return self._composite_z_nuc()
                if self._nuc_full is None:
                    self._nuc_full = self._render_nuc_full()
                return self._nuc_full
            elif mode == 2:
                if self._mem_full is None:
                    self._mem_full = self._render_mem_full()
                return self._mem_full
            elif mode in self._extra_channels:
                return self._extra_channels[mode]["image"]
            if self._bf_full is None:
                self._bf_full = self._render_bf_full()
            return self._bf_full

    def _crop_fov(self, full):
        """Apply stage drift and fast zero-copy FOV crop/resize to viewport.

        Bypasses ``SimBase._crop_fov``'s expensive fancy-index mirror copy
        (``full[iy][:, ix]``, ~42 ms on 2048x2048x3) whenever the requested
        FOV lies strictly inside the rendered buffer — mathematically
        bit-identical for in-bounds viewports and ~50x faster.
        """
        if self.stage_drift_rate > 0 or self.stage_drift_noise > 0:
            self._apply_stage_drift()

        ih, iw = full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv
        fov_world = self._FOV_MAP.get(obj, min(512, self.width))
        s = float(ih) / max(1.0, float(self.height))
        fov_int = max(1, int(round(fov_world * s)))

        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        cx_int = int(cx_world * s)
        cy_int = int(cy_world * s)
        half = fov_int // 2

        mirror = getattr(self, "_mirror_tile", False)
        if mirror:
            x0 = cx_int - half
            y0 = cy_int - half
            in_bounds = (0 <= x0 and x0 + fov_int <= iw and 0 <= y0 and y0 + fov_int <= ih)
            if not in_bounds:
                return super()._crop_fov(full)
        else:
            x0 = max(0, min(cx_int - half, iw - fov_int))
            y0 = max(0, min(cy_int - half, ih - fov_int))

        view = full[y0:y0 + fov_int, x0:x0 + fov_int]
        if view.shape[0] < fov_int or view.shape[1] < fov_int:
            bg = self._get_pad_bg()
            if view.ndim == 3:
                padded = np.full((fov_int, fov_int, view.shape[2]), bg, dtype=view.dtype)
            else:
                padded = np.full((fov_int, fov_int), bg, dtype=view.dtype)
            padded[:view.shape[0], :view.shape[1]] = view
            view = padded

        if view.shape[0] > out_h or view.shape[1] > out_w:
            # Grayscale Voronoi renders (all 3 channels identical) resize 3x faster as 2D
            if view.ndim == 3 and view.shape[2] == 3 and self.mode in (0, 1, 2):
                g = cv2.resize(view[:, :, 0], (out_w, out_h), interpolation=cv2.INTER_AREA)
                return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            return cv2.resize(view, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if view.shape[0] < out_h or view.shape[1] < out_w:
            if view.ndim == 3 and view.shape[2] == 3 and self.mode in (0, 1, 2):
                g = cv2.resize(view[:, :, 0], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
                return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            return cv2.resize(view, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return view.copy()

    def _apply_stage_drift(self):
        """Accumulate stage drift — called once per snap_frame().

        Combines linear drift (constant direction) with random walk noise.
        The drift is applied to the viewport extraction, not to camera_offset
        itself, so the agent can still read the "commanded" position correctly.
        """
        # Linear drift component
        if self.stage_drift_rate > 0:
            dx = self.stage_drift_rate * np.cos(self.stage_drift_angle)
            dy = self.stage_drift_rate * np.sin(self.stage_drift_angle)
            self._drift_accumulator[0] += dx
            self._drift_accumulator[1] += dy

        # Random walk component
        if self.stage_drift_noise > 0:
            self._drift_accumulator += self._drift_rng.normal(
                0, self.stage_drift_noise, 2)

    def get_stage_drift(self) -> tuple:
        """Return current accumulated stage drift (dx, dy) in pixels."""
        return (round(float(self._drift_accumulator[0]), 2),
                round(float(self._drift_accumulator[1]), 2))

    def reset_stage_drift(self):
        """Reset accumulated drift to zero."""
        self._drift_accumulator[:] = 0.0

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply defocus blur based on distance from focal plane to tissue."""
        # Skip for nucleus channel when Z-stack layers handle defocus
        if self.mode == 1 and self._nuc_z_layers is not None:
            return img
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof / 2.0
        if dz <= half_dof:
            return img  # within depth of field — sharp
        # Defocus amount in µm beyond DOF boundary
        defocus_um = dz - half_dof
        blur_scale = self._blur_scale_table.get(self.current_objectiv, 0.5)
        sigma = defocus_um * blur_scale
        if sigma < 0.3:
            return img
        # Cap sigma to avoid extreme blur (max ~30px)
        sigma = min(sigma, 30.0)
        blurred = cv2.GaussianBlur(img, (0, 0), sigma)
        # Fade toward background as defocus increases (opacity drop)
        # At 3x DOF defocus, opacity → ~0.3
        opacity = max(0.2, 1.0 / (1.0 + 0.3 * (defocus_um / max(0.5, self._dof))))
        if opacity < 0.99:
            bg_val = 20 if self.mode == 0 else 0
            bg = np.full_like(blurred, bg_val)
            blurred = cv2.addWeighted(blurred, opacity, bg, 1.0 - opacity, 0)
        return blurred

    # ---- Z-stack rendering ----

    def enable_z_stack(self, z_range: float = 6.0, n_layers: int = 7):
        """Enable per-cell Z-depth for nucleus channel.

        Assigns each cell nucleus a random Z position spanning ±z_range/2
        around tissue_z.  Nuclei are binned into *n_layers* discrete Z-layers
        and pre-rendered separately.  At snap time the layers are composited
        with per-layer defocus, so scanning through Z shows different nuclei
        coming in and out of focus.

        Args:
            z_range: Total depth range in µm (e.g. 6.0 means ±3 µm).
            n_layers: Number of discrete Z-layers (odd recommended).
        """
        z_lo = self.tissue_z - z_range / 2.0
        z_hi = self.tissue_z + z_range / 2.0
        self.nucleus_z = self.rng.uniform(z_lo, z_hi, self.n_cells)
        self._z_layer_positions = np.linspace(z_lo, z_hi, n_layers)
        # Assign each cell to its nearest layer
        self._cell_z_layer = np.argmin(
            np.abs(self.nucleus_z[:, None] - self._z_layer_positions[None, :]),
            axis=1,
        )
        self._render_z_layers()

    def _render_z_layers(self):
        """Pre-render nucleus images per Z-layer at internal resolution."""
        s = self.internal_scale
        self._nuc_z_layers = {}
        renderable = getattr(self, "_renderable", None)
        for layer_idx in range(len(self._z_layer_positions)):
            cells = np.where(self._cell_z_layer == layer_idx)[0]
            img = np.zeros((self._ih, self._iw, 3), dtype=np.uint8)
            for i in cells:
                if renderable is not None and not renderable[i]:
                    continue
                if not self.has_nucleus_marker[i]:
                    continue
                ncx, ncy = self._nuc_center(i)
                if 0 <= ncx < self.width and 0 <= ncy < self.height:
                    val = int(self.nucleus_intensity[i] * 200)
                    self._draw_nucleus(img, i, (val, val, val), -1)
                    r = max(3 * s, self._s(self.nucleus_radii[i]))
                    ix, iy = self._s(ncx), self._s(ncy)
                    bright = min(255, int(val * 1.2))
                    cv2.circle(img, (ix, iy), max(1, r // 2),
                               (bright, bright, bright), -1, cv2.LINE_AA)
            self._nuc_z_layers[layer_idx] = img

    def _composite_z_nuc(self) -> np.ndarray:
        """Composite pre-rendered nucleus Z-layers with per-layer defocus."""
        h, w = self._ih, self._iw
        composite = np.zeros((h, w, 3), dtype=np.float32)
        half_dof = self._dof / 2.0
        blur_scale = self._blur_scale_table.get(self.current_objectiv, 0.5)

        for layer_idx, z in enumerate(self._z_layer_positions):
            layer = self._nuc_z_layers[layer_idx]
            if layer.max() == 0:
                continue  # empty layer
            dz = abs(self.focal_plane - z)
            if dz <= half_dof:
                # In focus
                composite += layer.astype(np.float32)
            else:
                defocus_um = dz - half_dof
                sigma = min(defocus_um * blur_scale, 30.0)
                opacity = max(0.15, 1.0 / (1.0 + 0.3 * (defocus_um / max(0.5, self._dof))))
                if sigma >= 0.3:
                    blurred = cv2.GaussianBlur(layer, (0, 0), sigma)
                else:
                    blurred = layer
                composite += blurred.astype(np.float32) * opacity

        return np.clip(composite, 0, 255).astype(np.uint8)

    def _get_pad_bg(self) -> int:
        """VoronoiSim uses darker BF background for padding."""
        return 20 if self.mode == 0 else 0

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Convert to grayscale and add subtle live viewport-scale sCMOS noise.

        Deterministic per `(seed, mode, _snap_count)` so fresh sims remain
        byte-identical while consecutive video frames exhibit live sCMOS sensor
        grain and a natural non-zero fluorescence dark floor (never clipped 0).
        Preserves strictly dark frames when illumination is off or locked out.
        """
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        if self.mode not in (0, 1, 2):
            return viewport
        if not np.any(viewport):
            return viewport

        rng = np.random.default_rng(
            int(self.seed) * 1009 + int(self.mode) * 131 + int(getattr(self, "_snap_count", 0)) * 997 + 55103
        )
        v = viewport.astype(np.float32)
        if self.mode == 0:
            # Subtle live BF camera read/shot grain
            sigma = np.sqrt(0.015 * np.maximum(v, 0.0) + 1.15 * 1.15)
            out = v + rng.standard_normal(v.shape, dtype=np.float32) * sigma
        else:
            # Live epifluorescence sCMOS shot + read noise + minimal dark pedestal
            sigma = np.sqrt(0.065 * np.maximum(v, 0.0) + 1.35 * 1.35)
            out = v + rng.standard_normal(v.shape, dtype=np.float32) * sigma + 1.4
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def _init_numpy_arrays(self):
        """Initialize numpy arrays (compatibility stub)."""
        pass

    # ---- Renderer stub for set_objective calls ----

    class _RendererStub:
        def set_objective(self, obj, dof):
            pass

    @property
    def renderer(self):
        return self._RendererStub()

    # ---- Extra channel registration ----

    def add_channel(self, name: str, image: np.ndarray,
                    filter_label: str, led_label: str) -> int:
        """Register an extra fluorescence channel beyond BF/nucleus/membrane.

        Args:
            name: Channel name (e.g., "Ki67", "phalloidin")
            image: Pre-rendered full-tissue image (HxWx3, uint8)
            filter_label: Filter Wheel label for this channel
            led_label: LED label for this channel

        Returns:
            Mode ID assigned to this channel
        """
        mode_id = self._next_mode
        self._extra_channels[mode_id] = {
            "name": name,
            "image": image,
            "filter": filter_label,
            "led": led_label,
        }
        self._next_mode += 1
        return mode_id

    # ---- Marker configuration ----

    def set_marker_pattern(
        self,
        nucleus_positive_indices: list | None = None,
        membrane_positive_indices: list | None = None,
    ):
        """Configure which cells express each marker, then re-render."""
        if nucleus_positive_indices is not None:
            self.has_nucleus_marker[:] = False
            self.has_nucleus_marker[nucleus_positive_indices] = True
        if membrane_positive_indices is not None:
            self.has_membrane_marker[:] = False
            self.has_membrane_marker[membrane_positive_indices] = True
        self._render_full_tissue()

    def apply_marker_config(self, config: dict, rng=None):
        """Apply data-driven marker configuration.

        Config format:
            {
                "nucleus": {
                    "fraction": 0.5,       # fraction of cells that are positive
                    "pattern": "random",   # "random", "left", "right", "gradient_x"
                    "intensity": {
                        "mode": "uniform", # "uniform", "bimodal", "gradient_x"
                        "range": [0.7, 1.0],          # for uniform
                        "bright_range": [0.85, 1.0],  # for bimodal
                        "dim_range": [0.4, 0.6],      # for bimodal
                        "bright_fraction": 0.5,        # for bimodal
                    }
                },
                "membrane": {
                    "fraction": 1.0,
                    "pattern": "all",
                    "intensity": {"mode": "uniform", "range": [0.6, 0.9]}
                }
            }
        """
        if rng is None:
            rng = self.rng

        for channel, key, marker_arr, intensity_arr in [
            ("nucleus", "nucleus", self.has_nucleus_marker, self.nucleus_intensity),
            ("membrane", "membrane", self.has_membrane_marker, self.membrane_intensity),
            ("cytoplasm", "cytoplasm", self.has_cytoplasm_marker, self.cytoplasm_intensity),
        ]:
            cfg = config.get(key)
            if cfg is None:
                continue

            frac = cfg.get("fraction", 1.0)
            pattern = cfg.get("pattern", "random")
            n_pos = int(self.n_cells * frac)

            # Handle zero-fraction case
            if n_pos <= 0:
                marker_arr[:] = False
                continue

            # Select positive cells based on pattern
            if pattern == "all" or frac >= 1.0:
                indices = list(range(self.n_cells))
            elif pattern == "random":
                indices = sorted(rng.choice(self.n_cells, n_pos, replace=False).tolist())
            elif pattern == "left":
                left = [i for i in range(self.n_cells)
                        if self.cell_centroids[i][0] < self.width / 2]
                indices = sorted(rng.choice(left, min(n_pos, len(left)), replace=False).tolist())
            elif pattern == "right":
                right = [i for i in range(self.n_cells)
                         if self.cell_centroids[i][0] >= self.width / 2]
                indices = sorted(rng.choice(right, min(n_pos, len(right)), replace=False).tolist())
            elif pattern == "gradient_x":
                # Probability increases left to right
                probs = np.array([self.cell_centroids[i][0] / self.width
                                  for i in range(self.n_cells)])
                probs /= probs.sum()
                indices = sorted(rng.choice(self.n_cells, n_pos, replace=False, p=probs).tolist())
            else:
                indices = sorted(rng.choice(self.n_cells, n_pos, replace=False).tolist())

            marker_arr[:] = False
            marker_arr[indices] = True

            # Set intensities
            icfg = cfg.get("intensity")
            if icfg is not None:
                mode = icfg.get("mode", "uniform")
                if mode == "uniform":
                    lo, hi = icfg.get("range", [0.6, 1.0])
                    intensity_arr[:] = rng.uniform(lo, hi, self.n_cells)
                elif mode == "bimodal":
                    bright_r = icfg.get("bright_range", [0.85, 1.0])
                    dim_r = icfg.get("dim_range", [0.4, 0.6])
                    bf = icfg.get("bright_fraction", 0.5)
                    n_bright = int(len(indices) * bf)
                    for j, idx in enumerate(indices):
                        if j < n_bright:
                            intensity_arr[idx] = rng.uniform(*bright_r)
                        else:
                            intensity_arr[idx] = rng.uniform(*dim_r)
                elif mode == "gradient_x":
                    lo, hi = icfg.get("range", [0.4, 1.0])
                    for idx in indices:
                        frac_x = self.cell_centroids[idx][0] / self.width
                        intensity_arr[idx] = lo + (hi - lo) * frac_x

        self._render_full_tissue()

    # ---- Metrics ----

    def get_confluency(self, region=None):
        """Compute fraction of area covered by renderable cells.

        Args:
            region: Optional (x1, y1, x2, y2) to measure within a sub-region.
                    Default: full world.

        Returns:
            float in [0, 1] — fraction of region covered by cells.
        """
        if region is None:
            x1, y1, x2, y2 = 0, 0, self.width, self.height
        else:
            x1, y1, x2, y2 = region

        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        renderable = getattr(self, '_renderable', None)
        for i, poly in enumerate(self.cell_polygons[:self.n_cells]):
            if len(poly) < 3:
                continue
            if renderable is not None and not renderable[i]:
                continue
            pts = poly.astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255)

        roi = mask[y1:y2, x1:x2]
        total_pixels = roi.size
        covered_pixels = (roi > 0).sum()
        return round(float(covered_pixels / max(1, total_pixels)), 4)

    # ---- Ground truth ----

    def get_ground_truth(self):
        """Return ground truth data including shape descriptors."""
        cells = []
        for i in range(self.n_cells):
            cx, cy = self.cell_centroids[i]
            poly = self.cell_polygons[i] if i < len(self.cell_polygons) else np.array([])

            # Shape descriptors
            perimeter = 0.0
            circularity = 0.0
            elongation = 1.0
            if len(poly) >= 3:
                # Perimeter
                diffs = np.diff(np.vstack([poly, poly[:1]]), axis=0)
                perimeter = float(np.sum(np.sqrt((diffs ** 2).sum(axis=1))))
                # Circularity = 4π·area / perimeter²
                area = self.cell_areas[i]
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                # Elongation from fitted ellipse (if enough points)
                if len(poly) >= 5:
                    pts_i32 = poly.astype(np.float32).reshape(-1, 1, 2)
                    (_, _), (w, h), _ = cv2.fitEllipse(pts_i32)
                    if min(w, h) > 0:
                        elongation = max(w, h) / min(w, h)

            cells.append({
                "idx": i,
                "centroid_x": round(float(cx), 1),
                "centroid_y": round(float(cy), 1),
                "area": round(float(self.cell_areas[i]), 1),
                "perimeter": round(perimeter, 1),
                "circularity": round(circularity, 3),
                "elongation": round(elongation, 2),
                "nucleus_radius": round(float(self.nucleus_radii[i]), 1),
                "has_nucleus_marker": bool(self.has_nucleus_marker[i]),
                "has_membrane_marker": bool(self.has_membrane_marker[i]),
            })

        return {
            "n_cells": self.n_cells,
            "cells": cells,
            "mean_area": round(float(self.cell_areas.mean()), 1),
            "n_nucleus_positive": int(self.has_nucleus_marker.sum()),
            "n_membrane_positive": int(self.has_membrane_marker.sum()),
        }
