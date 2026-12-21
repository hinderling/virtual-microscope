"""Lipid droplet imaging — backend-specific hepatocyte tissue simulation.

Photorealistic hepatic steatosis epifluorescence + phase-contrast + DAPI
microscopy:
  - Strict organic polygon containment (``render_polygons[i]``) and exact
    elliptical/wobbly nuclear exclusion (``_build_nucleus_geometry``) so lipid
    droplets never overlap DAPI nuclei or cross hepatocyte borders.
  - Authentic 3D spherical BODIPY 493/503 droplets: PSF-convolved 3D spherical
    chord-thickness domes (brightest core, smooth optical falloff — never flat
    solid discs), wide multi-scale lognormal size distribution (micro-vesicular
    puncta + intermediate spheres + macro-vesicular coalescing globules),
    per-droplet brightness heterogeneity, subtle cell-confined diffuse
    cytoplasmic BODIPY with dark nuclear exclusion voids, and two-scale
    widefield epifluorescence bloom via fast pyramid blur.
  - Subtle physically co-registered refractile lipid droplet imprint in
    phase-contrast (mode 0).
  - Smooth high-FPS steatosis dynamics: Ornstein-Uhlenbeck cytoplasmic droplet
    motion, cell-centroid tracking with soft boundary/nucleus containment, and
    Perfusion/Fluidics lipogenesis (oleic acid) & lipolysis (forskolin)
    modulated by Temperature (Q10 ~ 2).
  - True lazy per-channel rendering, linear ``(exposure / 50) * intensity``
    scaling (dark at ``intensity=0``), real Z-focus defocus, exact XY pan,
    and viewport-scale sCMOS shot + read noise + FPN.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope.sims.voronoi.voronoi import (
    _fast_blur,
    _get_texture_tiles,
    _paint_quantized,
)


# ── Cached 3D spherical optical stamps ────────────────────────────────────

_SPHERE_STAMP_CACHE: dict[tuple[int, int], np.ndarray] = {}
_REFRACTILE_STAMP_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_TX_DROPLET_STAMP_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_tx_droplet_stamp(r_px_half: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (opd_sphere_dome, mie_scatter_rim) stamps for transmitted optics.

    Neutral lipid droplets have refractive index n ~ 1.47 vs cytosol n ~ 1.37,
    producing a crisp 3D spherical OPD lens dome and a high-angle rim-scatter ring.
    """
    r_px_half = max(2, int(r_px_half))
    cached = _TX_DROPLET_STAMP_CACHE.get(r_px_half)
    if cached is not None:
        return cached

    r = 0.5 * float(r_px_half)
    pad = int(np.ceil(r * 1.35 + 2.0))
    size = 2 * pad + 1
    coords = np.arange(-pad, pad + 1, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    u = np.hypot(xx, yy) / max(r, 0.75)

    dome = np.zeros((size, size), dtype=np.float32)
    inside = u < 1.0
    dome[inside] = np.sqrt(np.clip(1.0 - u[inside] ** 2, 0.0, 1.0))
    rim = np.exp(-0.5 * ((u - 0.90) / 0.18) ** 2).astype(np.float32)

    dome = cv2.GaussianBlur(dome, (0, 0), 0.45)
    rim = cv2.GaussianBlur(rim, (0, 0), 0.45)
    if dome.max() > 1e-6:
        dome *= np.float32(1.0 / float(dome.max()))
    if rim.max() > 1e-6:
        rim *= np.float32(1.0 / float(rim.max()))

    if len(_TX_DROPLET_STAMP_CACHE) < 512:
        _TX_DROPLET_STAMP_CACHE[r_px_half] = (dome, rim)
    return dome, rim


def _get_sphere_stamp(r_int_half: int, psf_q: int) -> np.ndarray:
    """Return a cached PSF-convolved 3D spherical optical-thickness stamp.

    Args:
        r_int_half: Droplet radius in half-internal-pixel units (``2 * r_int``).
        psf_q: Quantized PSF sigma in tenths of an internal pixel.

    Returns:
        2D float32 array normalized to peak 1.0, representing the widefield
        fluorescence image of a 3D uniformly stained spherical lipid droplet.
    """
    key = (r_int_half, psf_q)
    cached = _SPHERE_STAMP_CACHE.get(key)
    if cached is not None:
        return cached

    r = max(0.5, 0.5 * float(r_int_half))
    psf = max(0.35, 0.1 * float(psf_q))
    pad = int(np.ceil(r + 2.8 * psf)) + 1
    size = 2 * pad + 1

    coords = np.arange(-pad, pad + 1, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    dist2 = xx * xx + yy * yy
    r2 = r * r

    # Pronounced 3D spherical chord-thickness dome (bright rounded center falling
    # off smoothly toward a crisp spherical limb — never a flat uniform disc).
    u2 = dist2 / max(r2, 1e-4)
    inside = u2 < 1.0
    dome = np.zeros((size, size), dtype=np.float32)
    exp = 0.78 if r < 10.0 else 0.88
    dome[inside] = np.power(np.maximum(0.0, 1.0 - u2[inside]), exp)

    # Convolve with widefield optical PSF
    if psf >= 0.4:
        dome = cv2.GaussianBlur(dome, (0, 0), psf)

    peak = float(dome.max())
    if peak > 1e-6:
        dome *= (1.0 / peak)

    if len(_SPHERE_STAMP_CACHE) < 1024:
        _SPHERE_STAMP_CACHE[key] = dome
    return dome


def _get_refractile_stamp(r_int: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (bright_core, dark_ring) phase-contrast refractile stamps."""
    r_int = max(2, int(r_int))
    cached = _REFRACTILE_STAMP_CACHE.get(r_int)
    if cached is not None:
        return cached

    r = float(r_int)
    pad = int(np.ceil(r * 1.45 + 3.0))
    size = 2 * pad + 1
    coords = np.arange(-pad, pad + 1, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    u = np.sqrt(xx * xx + yy * yy) / max(r, 1.0)

    # Phase-contrast signature of high-RI lipid sphere: bright central dome
    # surrounded by a delicate narrow dark halo at r ≈ 1.08 * R.
    bright = np.where(u < 0.95, np.power(np.maximum(0.0, 1.0 - (u / 0.95) ** 2), 0.75), 0.0).astype(np.float32)
    ring = np.exp(-0.5 * ((u - 1.08) / 0.16) ** 2).astype(np.float32)

    sigma = max(0.6, 0.16 * r)
    bright = cv2.GaussianBlur(bright, (0, 0), sigma)
    ring = cv2.GaussianBlur(ring, (0, 0), sigma)

    if bright.max() > 1e-6:
        bright /= float(bright.max())
    if ring.max() > 1e-6:
        ring /= float(ring.max())

    if len(_REFRACTILE_STAMP_CACHE) < 256:
        _REFRACTILE_STAMP_CACHE[r_int] = (bright, ring)
    return bright, ring


def _splat_stamp(canvas: np.ndarray, stamp: np.ndarray,
                 cx: int, cy: int, weight: float) -> None:
    """Add ``weight * stamp`` centered at ``(cx, cy)`` with bounds clipping."""
    if weight <= 1e-5:
        return
    h, w = canvas.shape
    sh, sw = stamp.shape
    hy = sh >> 1
    hx = sw >> 1

    y0 = cy - hy
    x0 = cx - hx
    y1 = y0 + sh
    x1 = x0 + sw

    if y1 <= 0 or x1 <= 0 or y0 >= h or x0 >= w:
        return

    sy0 = max(0, -y0)
    sx0 = max(0, -x0)
    sy1 = sh - max(0, y1 - h)
    sx1 = sw - max(0, x1 - w)

    cy0 = max(0, y0)
    cx0 = max(0, x0)
    cy1 = min(h, y1)
    cx1 = min(w, x1)

    canvas[cy0:cy1, cx0:cx1] += stamp[sy0:sy1, sx0:sx1] * weight


def _splat_merger_bodipy(
    canvas: np.ndarray,
    cx_px: float,
    cy_px: float,
    u_x: float,
    u_y: float,
    d0_px: float,
    r1_px: float,
    r2_px: float,
    r_final_px: float,
    peak1: float,
    peak2: float,
    peak_final: float,
    prog: float,
    psf_r: float,
) -> None:
    """Render a smooth 3D coalescing peanut/hourglass meniscus onto ``canvas``.

    Uses a smooth-max metaball blend of two normalized 3D spherical chord-
    thickness fields so the transition is optically continuous at both
    ``prog == 0`` (two kissing spheres) and ``prog == 1`` (single merged sphere
    of volume-conserved radius ``r_final``).
    """
    h, w = canvas.shape
    p = float(np.clip(prog, 0.0, 1.0))
    ps = p * p * (3.0 - 2.0 * p)  # smoothstep

    v1 = max(r1_px ** 3, 1e-4)
    v2 = max(r2_px ** 3, 1e-4)
    vtot = v1 + v2

    sep_frac = (1.0 - ps) ** 1.35
    x1_rel = -u_x * d0_px * (v2 / vtot) * sep_frac
    y1_rel = -u_y * d0_px * (v2 / vtot) * sep_frac
    x2_rel = u_x * d0_px * (v1 / vtot) * sep_frac
    y2_rel = u_y * d0_px * (v1 / vtot) * sep_frac

    r1_p = r1_px + (r_final_px - r1_px) * (ps ** 1.25)
    r2_p = r2_px + (r_final_px - r2_px) * (ps ** 1.25)

    # Local patch bounds around the coalescing pair
    pad = max(3.0, 2.8 * psf_r + 1.5)
    min_x = min(x1_rel - r1_p, x2_rel - r2_p) - pad
    max_x = max(x1_rel + r1_p, x2_rel + r2_p) + pad
    min_y = min(y1_rel - r1_p, y2_rel - r2_p) - pad
    max_y = max(y1_rel + r1_p, y2_rel + r2_p) + pad

    ix0 = max(0, int(np.floor(cx_px + min_x)))
    iy0 = max(0, int(np.floor(cy_px + min_y)))
    ix1 = min(w, int(np.ceil(cx_px + max_x)) + 1)
    iy1 = min(h, int(np.ceil(cy_px + max_y)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return

    xs = np.arange(ix0, ix1, dtype=np.float32) - np.float32(cx_px)
    ys = np.arange(iy0, iy1, dtype=np.float32) - np.float32(cy_px)
    xx, yy = np.meshgrid(xs, ys)

    d1_sq = (xx - np.float32(x1_rel)) ** 2 + (yy - np.float32(y1_rel)) ** 2
    d2_sq = (xx - np.float32(x2_rel)) ** 2 + (yy - np.float32(y2_rel)) ** 2
    u1 = 1.0 - d1_sq / np.float32(max(r1_p * r1_p, 1e-4))
    u2 = 1.0 - d2_sq / np.float32(max(r2_p * r2_p, 1e-4))

    # Smooth-max meniscus necking envelope (0 at prog=0 & prog=1, peaks mid-merge)
    neck_env = float(np.sin(np.pi * ps)) ** 0.85
    k_u = np.float32(max(1e-4, 0.58 * neck_env))
    mix = np.clip(0.5 + 0.5 * (u2 - u1) / k_u, 0.0, 1.0)
    u_blend = u1 * (1.0 - mix) + u2 * mix + k_u * mix * (1.0 - mix)

    u_pos = np.maximum(0.0, u_blend)
    umax = float(u_pos.max())
    if umax <= 1e-5:
        return
    if umax > 1.0:
        u_pos *= np.float32(1.0 / umax)

    exp = 0.56 if r_final_px < 10.0 else 0.62
    dome = np.power(u_pos, exp).astype(np.float32)

    # Blend per-lobe intensity smoothly toward merged droplet peak
    p1_now = np.float32(peak1 * (1.0 - ps) + peak_final * ps)
    p2_now = np.float32(peak2 * (1.0 - ps) + peak_final * ps)
    peak_field = p1_now * (1.0 - mix) + p2_now * mix
    patch = dome * peak_field

    if psf_r >= 0.4:
        patch = cv2.GaussianBlur(patch, (0, 0), psf_r)

    canvas[iy0:iy1, ix0:ix1] += patch


def _splat_merger_refractile(
    bright_acc: np.ndarray,
    dark_acc: np.ndarray,
    cx_px: float,
    cy_px: float,
    u_x: float,
    u_y: float,
    d0_px: float,
    r1_px: float,
    r2_px: float,
    r_final_px: float,
    prog: float,
    strength: float,
) -> None:
    """Splat subtle coalescing peanut refractile imprint for phase-contrast."""
    h, w = bright_acc.shape
    p = float(np.clip(prog, 0.0, 1.0))
    ps = p * p * (3.0 - 2.0 * p)

    v1 = max(r1_px ** 3, 1e-4)
    v2 = max(r2_px ** 3, 1e-4)
    vtot = v1 + v2
    sep_frac = (1.0 - ps) ** 1.35
    x1_rel = -u_x * d0_px * (v2 / vtot) * sep_frac
    y1_rel = -u_y * d0_px * (v2 / vtot) * sep_frac
    x2_rel = u_x * d0_px * (v1 / vtot) * sep_frac
    y2_rel = u_y * d0_px * (v1 / vtot) * sep_frac
    r1_p = r1_px + (r_final_px - r1_px) * (ps ** 1.25)
    r2_p = r2_px + (r_final_px - r2_px) * (ps ** 1.25)

    pad = max(4.0, 0.55 * r_final_px + 3.0)
    ix0 = max(0, int(np.floor(cx_px + min(x1_rel - r1_p, x2_rel - r2_p) - pad)))
    iy0 = max(0, int(np.floor(cy_px + min(y1_rel - r1_p, y2_rel - r2_p) - pad)))
    ix1 = min(w, int(np.ceil(cx_px + max(x1_rel + r1_p, x2_rel + r2_p) + pad)) + 1)
    iy1 = min(h, int(np.ceil(cy_px + max(y1_rel + r1_p, y2_rel + r2_p) + pad)) + 1)
    if ix1 <= ix0 or iy1 <= iy0:
        return

    xs = np.arange(ix0, ix1, dtype=np.float32) - np.float32(cx_px)
    ys = np.arange(iy0, iy1, dtype=np.float32) - np.float32(cy_px)
    xx, yy = np.meshgrid(xs, ys)

    u1 = 1.0 - ((xx - np.float32(x1_rel)) ** 2 + (yy - np.float32(y1_rel)) ** 2) / np.float32(max(r1_p * r1_p, 1e-4))
    u2 = 1.0 - ((xx - np.float32(x2_rel)) ** 2 + (yy - np.float32(y2_rel)) ** 2) / np.float32(max(r2_p * r2_p, 1e-4))
    neck_env = float(np.sin(np.pi * ps)) ** 0.85
    k_u = np.float32(max(1e-4, 0.58 * neck_env))
    mix = np.clip(0.5 + 0.5 * (u2 - u1) / k_u, 0.0, 1.0)
    u_blend = u1 * (1.0 - mix) + u2 * mix + k_u * mix * (1.0 - mix)

    # Bright interior dome + delicate dark halo right outside u_blend == 0
    u_pos = np.clip(u_blend, 0.0, 1.0)
    bright = np.power(u_pos, 0.75).astype(np.float32)
    ring = np.exp(-0.5 * ((u_blend + 0.16) / 0.24) ** 2).astype(np.float32) * (u_blend < 0.08)
    sigma = max(0.6, 0.16 * r_final_px)
    bright = cv2.GaussianBlur(bright, (0, 0), sigma)
    ring = cv2.GaussianBlur(ring, (0, 0), sigma)
    if bright.max() > 1e-6:
        bright *= np.float32(16.5 * strength / float(bright.max()))
    if ring.max() > 1e-6:
        ring *= np.float32(7.5 * strength / float(ring.max()))
    bright_acc[iy0:iy1, ix0:ix1] += bright
    dark_acc[iy0:iy1, ix0:ix1] += ring


class LipidDropletSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with photorealistic BODIPY 493/503 lipid droplets."""

    def __init__(self, *args, random_motility: float = 0.04, **kwargs):
        super().__init__(*args, random_motility=random_motility, **kwargs)

    # ── Linear exposure & sCMOS sensor model ──────────────────────────────

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear photon-collection scaling: ``(exposure / 50.0) * intensity``.

        ``intensity=0`` or ``exposure=0`` returns a dark frame.
        ``exposure=50, intensity=1`` is unity gain without an artificial 2x cap,
        so exposure ``10 / 50 / 150`` and intensity ``0 / 1 / 2`` scale
        proportionally.
        """
        scale = max(0.0, float(exposure) / 50.0) * max(0.0, float(intensity))
        self._last_exposure_scale = scale
        if scale <= 1e-6:
            return np.zeros_like(viewport)
        return np.clip(
            viewport.astype(np.float32) * scale, 0.0, 255.0
        ).astype(np.uint8)

    def _make_ld_fpn(self, shape: tuple[int, int]) -> np.ndarray:
        """Cached sCMOS fixed-pattern dark-frame texture at viewport scale."""
        cache = getattr(self, "_ld_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        rng = np.random.default_rng(int(self.seed) + 81317)
        # Subtle per-pixel FPN + weak sCMOS column readout line pattern
        fpn = rng.normal(0.0, 0.60, shape).astype(np.float32)
        col = rng.normal(0.0, 0.24, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._ld_fpn_cache = (shape, composite)
        return composite

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Apply viewport-scale sCMOS shot + read noise and FPN on BODIPY."""
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        ld_id = getattr(self, "_ld_mode_id", None)
        if ld_id is not None and self.mode == ld_id:
            scale = float(getattr(self, "_last_exposure_scale", 1.0))
            if scale <= 1e-6:
                return np.zeros(viewport.shape, dtype=np.uint8)
            shape = viewport.shape
            fpn = self._make_ld_fpn(shape)
            shot_rng = np.random.default_rng(
                int(self.seed) + int(getattr(self, "_snap_count", 0)) * 97 + 16447
            )
            v = viewport.astype(np.float32)
            # Signal-dependent Poisson shot noise + sCMOS read noise floor
            shot_sigma = np.sqrt(0.085 * np.maximum(v, 0.0) + 0.90)
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32) * shot_sigma
            # Minimal dark-current bias pedestal (scales down with gain)
            pedestal = 2.0 * min(scale, 1.0)
            out = v + fpn * min(scale, 1.0) + shot + pedestal
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        return super()._finalize_output(viewport)

    # ── True lazy per-channel rendering ───────────────────────────────────

    def _recompute_tissue(self):
        """Recompute Voronoi geometry and mark BODIPY/cell caches dirty."""
        super()._recompute_tissue()
        self._ld_dirty = True
        self._ld_poly_f32_cache = None
        # Only invalidate the expensive cyto/nuclear cache if cells moved >= 0.25 px,
        # cell count / visibility changed, or steatosis load shifted appreciably.
        cyto_meta = getattr(self, "_ld_cyto_cache_meta", None)
        if cyto_meta is not None:
            c_n, c_rend, c_centers, c_load = cyto_meta
            cur_rend = int(self._renderable.sum()) if hasattr(self, "_renderable") else self.n_cells
            if (
                c_n != self.n_cells
                or c_rend != cur_rend
                or len(c_centers) != self.n_cells
                or float(np.max(np.abs(self.centers[: self.n_cells] - c_centers))) >= 0.25
                or (
                    hasattr(self, "_ld_steatosis_load")
                    and len(self._ld_steatosis_load) == len(c_load)
                    and float(np.max(np.abs(self._ld_steatosis_load - c_load))) >= 0.05
                )
            ):
                self._ld_cyto_cache = None
                self._ld_cyto_cache_meta = None
        else:
            self._ld_cyto_cache = None
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def _invalidate_render_cache(self) -> None:
        """Invalidate all cached renders (e.g., on modality/DM switch)."""
        super()._invalidate_render_cache()
        self._ld_dirty = True
        self._ld_cyto_cache = None
        self._ld_cyto_cache_meta = None
        self._ld_base_bf_cache = None
        self._ld_poly_f32_cache = None
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def _on_objective_changed(self, mag: int, dof: float):
        """Rebuild BODIPY cache at full internal resolution when zooming to 40x/100x."""
        prev_hi = getattr(self, "_ld_last_hi_res", False)
        now_hi = bool(mag > 20)
        super()._on_objective_changed(mag, dof)
        if prev_hi != now_hi:
            self._ld_dirty = True
            self._ld_base_bf_cache = None

    def _render_for_mode(self, mode):
        """Lazy per-channel rendering — only rebuilds the requested mode.

        Avoids re-rendering all 4 internal-resolution channels (BF, DAPI,
        membrane, BODIPY) on every ``step()`` when only one channel is snapped.
        """
        want_ws = self._voronoi_work_scale()
        last_ws = getattr(self, "_voronoi_last_ws", None)
        if last_ws is not None and last_ws != want_ws:
            self._invalidate_render_cache()

        ld_id = getattr(self, "_ld_mode_id", None)
        if (ld_id is not None
                and not self.live_pipeline
                and not self.crosstalk
                and not getattr(self, "_spectral_bleed_enabled", False)):
            if mode == 0:
                if self._bf_full is None:
                    self._bf_full = self._render_bf_full()
                return self._bf_full
            if mode == 1:
                if self._nuc_z_layers is not None:
                    return self._composite_z_nuc()
                if self._nuc_full is None:
                    self._nuc_full = self._render_nuc_full()
                return self._nuc_full
            if mode == 2:
                if self._mem_full is None:
                    self._mem_full = self._render_mem_full()
                return self._mem_full
            if mode == ld_id:
                if (getattr(self, "_ld_dirty", True)
                        or self._extra_channels[ld_id]["image"] is None):
                    self._extra_channels[ld_id]["image"] = (
                        self._render_lipid_droplets_full()
                    )
                    self._ld_dirty = False
                return self._extra_channels[ld_id]["image"]
            if mode in self._extra_channels:
                return self._extra_channels[mode]["image"]
        return super()._render_for_mode(mode)

    # ── Exact cell-polygon & nuclear-exclusion geometry ───────────────────

    def _get_world_nucleus_polygons(self) -> dict[int, np.ndarray]:
        """Map cell_idx → organic nuclear polygon in world coordinates."""
        s = float(self.internal_scale)
        nuc_idxs, _, _, nuc_polys_f = self._build_nucleus_geometry()
        inv_s = 1.0 / max(s, 1e-6)
        return {
            int(idx): (poly * inv_s)
            for idx, poly in zip(nuc_idxs, nuc_polys_f)
        }

    def _compute_cell_cyto_fields(
        self,
        cell_idx: int,
        nuc_poly_w: np.ndarray | None,
    ) -> tuple[int, int, np.ndarray, np.ndarray] | None:
        """Compute exact world-scale distance fields inside warped cell polygon.

        Returns ``(x0, y0, d_edge, d_nuc)`` on the cell's tight bounding box:
          - ``d_edge``: Euclidean distance in world px to the warped cell border
            (0 outside ``render_polygons[cell_idx]``).
          - ``d_nuc``: Euclidean distance in world px to the exact organic
            nuclear contour (0 inside the nucleus).
        """
        if cell_idx >= len(self.render_polygons):
            return None
        poly = self.render_polygons[cell_idx]
        if poly is None or len(poly) < 3:
            return None

        pts = np.asarray(poly, dtype=np.float32)
        x0 = max(0, int(np.floor(pts[:, 0].min())) - 2)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - 2)
        x1 = min(self.width, int(np.ceil(pts[:, 0].max())) + 3)
        y1 = min(self.height, int(np.ceil(pts[:, 1].max())) + 3)
        bw, bh = x1 - x0, y1 - y0
        if bw < 6 or bh < 6:
            return None

        # 1. Exact warped cell interior mask -> distance to cell wall
        poly_mask = np.zeros((bh, bw), dtype=np.uint8)
        local_poly = np.rint(pts - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(poly_mask, [local_poly], 1)
        if poly_mask.sum() < 16:
            return None
        d_edge = cv2.distanceTransform(poly_mask, cv2.DIST_L2, 5)

        # 2. Exact organic nucleus exclusion mask -> distance outside nucleus
        not_nuc = np.ones((bh, bw), dtype=np.uint8)
        if nuc_poly_w is not None and len(nuc_poly_w) >= 3:
            local_nuc = np.rint(
                nuc_poly_w - np.array([x0, y0], dtype=np.float32)
            ).astype(np.int32)
            cv2.fillPoly(not_nuc, [local_nuc], 0)
        else:
            ncx, ncy = self._nuc_center(cell_idx)
            nr = max(3.0, float(self.nucleus_radii[cell_idx]))
            asp = float(self._nuc_aspect[cell_idx])
            ang_deg = float(np.degrees(self._nuc_orient[cell_idx]))
            cv2.ellipse(
                not_nuc,
                (int(round(ncx - x0)), int(round(ncy - y0))),
                (max(2, int(round(nr * asp))), max(2, int(round(nr)))),
                ang_deg, 0, 360, 0, -1,
            )
        d_nuc = cv2.distanceTransform(not_nuc, cv2.DIST_L2, 5)
        return x0, y0, d_edge, d_nuc

    def _sample_droplet_position(
        self,
        rng: np.random.Generator,
        x0: int,
        y0: int,
        d_edge: np.ndarray,
        d_nuc: np.ndarray,
        radius: float,
        existing: list[dict],
        prefer_perinuclear: bool = False,
        wall_margin: float = 1.2,
        nuc_margin: float = 1.0,
        overlap_factor: float = 0.88,
        cluster_anchors: list[tuple[float, float]] | None = None,
    ) -> tuple[float, float] | None:
        """Sample a valid (x, y) strictly inside the cell and outside the nucleus."""
        valid = (d_edge >= radius + wall_margin) & (d_nuc >= radius + nuc_margin)
        ys, xs = np.nonzero(valid)
        if len(xs) == 0:
            # Slightly tighter margin fallback while still strictly inside cell & outside nucleus
            valid = (d_edge >= radius + 0.5) & (d_nuc >= radius + 0.5)
            ys, xs = np.nonzero(valid)
            if len(xs) == 0:
                return None

        # Spatial weighting: perinuclear + grape-like clustering around anchors
        n_cand = len(xs)
        sub_k = min(n_cand, 96)
        cand_idx = rng.choice(n_cand, size=sub_k, replace=False) if n_cand > sub_k else np.arange(n_cand)
        cxs = xs[cand_idx].astype(np.float32) + float(x0) + rng.uniform(-0.35, 0.35, size=sub_k).astype(np.float32)
        cys = ys[cand_idx].astype(np.float32) + float(y0) + rng.uniform(-0.35, 0.35, size=sub_k).astype(np.float32)
        cd_nuc = d_nuc[ys[cand_idx], xs[cand_idx]]

        weights = np.ones(sub_k, dtype=np.float32)
        if prefer_perinuclear:
            # Bias smoothly toward perinuclear cytoplasmic ring (real hepatocyte distribution)
            weights *= np.exp(-np.maximum(0.0, cd_nuc - radius - 4.0) / 14.0) + 0.22
        if cluster_anchors:
            # Gentle grape-like clustering near existing droplets/lobes
            ax = np.array([a[0] for a in cluster_anchors], dtype=np.float32)
            ay = np.array([a[1] for a in cluster_anchors], dtype=np.float32)
            d2 = (cxs[:, None] - ax[None, :]) ** 2 + (cys[:, None] - ay[None, :]) ** 2
            min_d = np.sqrt(d2.min(axis=1))
            weights *= 0.35 + 1.35 * np.exp(-min_d / 12.0)

        wsum = float(weights.sum())
        probs = (weights / wsum) if wsum > 1e-8 else None
        order = rng.choice(sub_k, size=sub_k, replace=False, p=probs)

        if not existing:
            k0 = int(order[0])
            return float(cxs[k0]), float(cys[k0])

        ex_x = np.array([d["x"] for d in existing], dtype=np.float32)
        ex_y = np.array([d["y"] for d in existing], dtype=np.float32)
        ex_r = np.array([d["r"] for d in existing], dtype=np.float32)

        for k in order:
            lx = float(cxs[k])
            ly = float(cys[k])
            min_sep = (radius + ex_r) * overlap_factor
            d2 = (lx - ex_x) ** 2 + (ly - ex_y) ** 2
            if np.all(d2 >= min_sep * min_sep):
                return lx, ly
        return None

    # ── Setup & droplet population initialization ─────────────────────────

    def enable_lipid_droplets(
        self,
        core=None,
        normal_n_range: tuple = (1, 5),
        steatotic_n_range: tuple = (15, 40),
        steatotic_fraction: float = 0.0,
        radius_range: tuple = (3.0, 7.0),
        intensity_mean: float = 155.0,
        intensity_std: float = 42.0,
        macrovesicular_fraction: float = 0.15,
    ):
        """Enable BODIPY 493/503 neutral-lipid droplets across hepatocytes.

        All droplets are strictly placed inside each cell's warped organic
        ``render_polygons[i]`` and strictly outside its exact elliptical/wobbly
        nucleus (``_build_nucleus_geometry``).

        Args:
            core: Optional UniMMCore — registers ``'bodipy-channel'`` if given.
            normal_n_range: (min, max) LD count for lean/normal hepatocytes.
            steatotic_n_range: (min, max) LD count for steatotic hepatocytes.
            steatotic_fraction: Fraction of cells initialized as steatotic.
            radius_range: Characteristic ``(r_lo, r_hi)`` world-px radius scale.
            intensity_mean: Mean BODIPY peak intensity (0–255 before exposure).
            intensity_std: Std-dev controlling lognormal per-droplet brightness.
            macrovesicular_fraction: Fraction of steatotic LDs in the large
                macro-vesicular tier.

        Returns:
            mode_id for the BODIPY channel.
        """
        rng = self.rng
        s = self.internal_scale

        # Save parameters for dynamic nucleation / lipolysis during step()
        self._ld_params = {
            "normal_n_range": tuple(normal_n_range),
            "steatotic_n_range": tuple(steatotic_n_range),
            "steatotic_fraction": float(steatotic_fraction),
            "radius_range": tuple(radius_range),
            "intensity_mean": float(intensity_mean),
            "intensity_std": float(intensity_std),
            "macrovesicular_fraction": float(macrovesicular_fraction),
        }

        self._ld_cells: list[list[dict]] = []
        self._ld_mergers: list[list[dict]] = []
        self._ld_micro_specks: list[list[dict]] = []
        self._ld_steatotic: list[bool] = []
        self._ld_steatosis_load: np.ndarray = np.zeros(self.n_cells, dtype=np.float32)
        self._ld_cyto_base: np.ndarray = np.zeros(self.n_cells, dtype=np.float32)
        self._ld_prev_centroids = self.cell_centroids[:self.n_cells].copy()
        self._ld_prev_centers = self.centers[:self.n_cells].copy()
        self._ld_fusion_count: int = 0

        # Drug / perfusion smooth kinetic state (0 = neutral, +1 = oleic acid, -1 = forskolin)
        self._ld_lipogenic_level = 0.0
        self._ld_lipolytic_level = 0.0
        self._ld_nucleation_accum = np.zeros(self.n_cells, dtype=np.float32)

        # Size tiers derived cleanly from radius_range=(r_lo, r_hi)
        r_lo, r_hi = float(radius_range[0]), float(radius_range[1])
        r_micro_lo = max(1.15, r_lo * 0.44)
        r_micro_hi = max(r_micro_lo + 0.6, r_lo * 0.96)
        r_mid_lo = r_micro_hi
        r_mid_hi = max(r_mid_lo + 0.8, r_hi * 0.74)
        r_macro_lo = max(r_mid_hi, r_hi * 0.80)
        r_macro_hi = max(r_macro_lo + 1.4, r_hi * 1.38)

        # Calibrate brightness so default exposure=50 has rich 3D dome contrast
        # (no flat 255 billiard balls, realistic dim-to-bright lognormal spread).
        eff_mean = float(np.clip(intensity_mean, 85.0, 175.0))
        log_mean = float(np.log(max(20.0, eff_mean)))
        log_sigma = float(np.clip(intensity_std / max(eff_mean, 1.0), 0.24, 0.42))

        nuc_polys_w = self._get_world_nucleus_polygons()

        for i in range(self.n_cells):
            is_steatotic = bool(rng.random() < steatotic_fraction)
            self._ld_steatotic.append(is_steatotic)

            # Continuous cell-to-cell steatosis heterogeneity
            if is_steatotic:
                load = float(rng.uniform(0.45, 1.0))
                cyto_b = float(rng.uniform(13.5, 24.0))
            else:
                load = float(rng.uniform(0.04, 0.22))
                cyto_b = float(rng.uniform(8.5, 15.0))
            self._ld_steatosis_load[i] = load
            self._ld_cyto_base[i] = cyto_b

            n_range = steatotic_n_range if is_steatotic else normal_n_range
            if is_steatotic:
                # Scale count gently with this cell's steatosis severity
                n_span = max(0, int(n_range[1]) - int(n_range[0]))
                n_ld = int(round(int(n_range[0]) + n_span * np.clip(load * rng.uniform(0.85, 1.15), 0.0, 1.0)))
                n_ld = max(int(n_range[0]), min(int(n_range[1]), n_ld))
            else:
                n_ld = int(rng.integers(int(n_range[0]), int(n_range[1]) + 1))

            fields = self._compute_cell_cyto_fields(i, nuc_polys_w.get(i))
            if fields is None:
                self._ld_cells.append([])
                self._ld_mergers.append([])
                self._ld_micro_specks.append([])
                continue
            x0, y0, d_edge, d_nuc = fields

            # Pick 1-3 cytoplasmic cluster foci inside cell to encourage organic
            # grape-like aggregation (matching real steatotic hepatocyte images).
            valid_focus = (d_edge >= 5.0) & (d_nuc >= 4.0)
            fys, fxs = np.nonzero(valid_focus)
            cluster_anchors: list[tuple[float, float]] = []
            if len(fxs) > 0:
                n_foci = int(rng.integers(2, 4)) if is_steatotic else 1
                pick = rng.choice(len(fxs), size=min(n_foci, len(fxs)), replace=False)
                for p in pick:
                    cluster_anchors.append((float(fxs[p] + x0), float(fys[p] + y0)))

            droplets: list[dict] = []

            if is_steatotic:
                # Multi-scale steatotic mix: macro globules + intermediate + micro-vesicular
                n_macro = max(1, int(round(n_ld * macrovesicular_fraction * (0.65 + 0.55 * load))))
                n_macro = min(n_macro, max(1, n_ld // 4))
                n_mid = int(round((n_ld - n_macro) * 0.36))
                n_micro = max(0, n_ld - n_macro - n_mid)

                # Build ordered target radii (largest first for clean packing)
                specs: list[tuple[float, bool, bool]] = []
                for _ in range(n_macro):
                    r = float(rng.uniform(r_macro_lo, r_macro_hi))
                    specs.append((r, True, False))
                for _ in range(n_mid):
                    r = float(rng.uniform(r_mid_lo, r_mid_hi))
                    specs.append((r, False, True))
                for _ in range(n_micro):
                    r = float(rng.uniform(r_micro_lo, r_micro_hi))
                    specs.append((r, False, True))
            else:
                specs = []
                for _ in range(n_ld):
                    # Normal hepatocytes: predominantly tiny-to-small droplets
                    r = float(np.clip(
                        rng.lognormal(np.log(max(1.4, r_lo * 0.72)), 0.32),
                        r_micro_lo, r_mid_hi * 0.75,
                    ))
                    specs.append((r, False, True))
                specs.sort(key=lambda t: -t[0])

            for r_target, is_macro, prefer_peri in specs:
                # Cap macro radius to actually fit inside this cell's cytoplasmic lobe
                max_fit = float(np.minimum(d_edge, d_nuc).max()) - 1.2
                if max_fit < 1.1:
                    continue
                r_use = min(r_target, max(1.1, max_fit))

                pos = self._sample_droplet_position(
                    rng, x0, y0, d_edge, d_nuc, r_use, droplets,
                    prefer_perinuclear=prefer_peri,
                    wall_margin=1.1 if is_macro else 0.85,
                    nuc_margin=0.85 if is_macro else 0.60,
                    overlap_factor=0.92 if is_macro else 0.84,
                    cluster_anchors=cluster_anchors if not is_macro else None,
                )
                if pos is None and is_steatotic:
                    # Relaxed partial-contact pass (pre-coalescence clusters)
                    pos = self._sample_droplet_position(
                        rng, x0, y0, d_edge, d_nuc, min(r_use, r_micro_hi), droplets,
                        prefer_perinuclear=True,
                        wall_margin=0.75,
                        nuc_margin=0.55,
                        overlap_factor=0.64,
                        cluster_anchors=cluster_anchors,
                    )
                    if pos is not None:
                        r_use = min(r_use, r_micro_hi)
                        is_macro = False
                if pos is None:
                    continue

                lx, ly = pos
                if is_macro:
                    cluster_anchors.append((lx, ly))
                base_i = float(np.clip(
                    rng.lognormal(mean=log_mean, sigma=log_sigma),
                    55.0, 235.0,
                ))
                if is_macro:
                    base_i = float(np.clip(base_i * 1.12, 110.0, 238.0))
                droplets.append({
                    "x": lx,
                    "y": ly,
                    "r": r_use,
                    "r_base": r_use,
                    "intensity": base_i,
                    "is_macro": bool(is_macro),
                    "maturity": 1.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "run_t": 0.0,
                    "run_vx": 0.0,
                    "run_vy": 0.0,
                    "fusion_cooldown": 0.0,
                })

            self._ld_cells.append(droplets)
            self._ld_mergers.append([])

            # Sub-resolution nascent micro-vesicular puncta (visual realism layer
            # strictly inside cytoplasm & outside nucleus — does not inflate GT count).
            specks: list[dict] = []
            n_specks = int(round(18 + 38 * load)) if is_steatotic else int(rng.integers(2, 7))
            speck_valid = (d_edge >= 1.6) & (d_nuc >= 1.4)
            sys_idx, sxs_idx = np.nonzero(speck_valid)
            if len(sxs_idx) > 0 and n_specks > 0:
                # Bias specks around perinuclear zone & droplet clusters
                k_pool = min(len(sxs_idx), max(n_specks * 6, 128))
                pool = rng.choice(len(sxs_idx), size=k_pool, replace=False) if len(sxs_idx) > k_pool else np.arange(len(sxs_idx))
                pxs = sxs_idx[pool].astype(np.float32) + float(x0)
                pys = sys_idx[pool].astype(np.float32) + float(y0)
                pd_nuc = d_nuc[sys_idx[pool], sxs_idx[pool]]
                sw = np.exp(-np.maximum(0.0, pd_nuc - 3.0) / 14.0) + 0.18
                if cluster_anchors:
                    ax = np.array([a[0] for a in cluster_anchors], dtype=np.float32)
                    ay = np.array([a[1] for a in cluster_anchors], dtype=np.float32)
                    d2 = (pxs[:, None] - ax[None, :]) ** 2 + (pys[:, None] - ay[None, :]) ** 2
                    sw *= 0.30 + 1.50 * np.exp(-np.sqrt(d2.min(axis=1)) / 10.0)
                sw /= max(float(sw.sum()), 1e-8)
                chosen = rng.choice(k_pool, size=min(n_specks * 2, k_pool), replace=False, p=sw)
                dr_x = np.array([d["x"] for d in droplets], dtype=np.float32) if droplets else None
                dr_y = np.array([d["y"] for d in droplets], dtype=np.float32) if droplets else None
                dr_r = np.array([d["r"] for d in droplets], dtype=np.float32) if droplets else None
                for idx_c in chosen:
                    if len(specks) >= n_specks:
                        break
                    sr = float(rng.uniform(0.75, 1.35))
                    sx = float(pxs[idx_c] + rng.uniform(-0.35, 0.35))
                    sy = float(pys[idx_c] + rng.uniform(-0.35, 0.35))
                    # Keep micro-specks out of existing droplet interiors so 3D domes stay glassy smooth
                    if dr_x is not None:
                        min_clear = dr_r * 0.96 + sr * 0.5
                        if np.any((sx - dr_x) ** 2 + (sy - dr_y) ** 2 < min_clear * min_clear):
                            continue
                    si = float(rng.uniform(45.0, 130.0) if is_steatotic else rng.uniform(30.0, 78.0))
                    specks.append({
                        "x": sx,
                        "y": sy,
                        "r": sr,
                        "intensity": si,
                        "maturity": 1.0,
                    })
            self._ld_micro_specks.append(specks)

        # PSF internal sigma (world ~0.42 px)
        self._ld_sigma_internal = max(0.8, 0.42 * s)
        self._ld_dirty = False
        self._ld_cyto_cache = None

        # Pre-render BODIPY once so _extra_channels[mode_id]["image"] is ready
        ld_img = self._render_lipid_droplets_full()

        if getattr(self, "_ld_mode_id", None) is not None and self._ld_mode_id in self._extra_channels:
            mode_id = self._ld_mode_id
            self._extra_channels[mode_id]["image"] = ld_img
        else:
            mode_id = self.add_channel(
                "bodipy", ld_img,
                filter_label="TagGFP2(483/506)", led_label="BLUE",
            )
            self._ld_mode_id = mode_id

        if core is not None:
            core.defineConfig("Channel", "bodipy-channel", "LED", "Label", "BLUE")
            core.defineConfig("Channel", "bodipy-channel", "Filter Wheel", "Label", "TagGFP2(483/506)")

        # Register render, step, and division hooks (avoid duplicates on re-enable)
        self._render_hooks[self._ld_mode_id] = self._render_lipid_droplets_full
        if self._step_lipid_droplets not in self._step_hooks:
            self._step_hooks.append(self._step_lipid_droplets)
        if self._on_cell_divide_ld not in self._divide_hooks:
            self._divide_hooks.append(self._on_cell_divide_ld)

        # Invalidate BF cache so subtle refractile phase-contrast imprint renders
        self._bf_full = None

        # Declare FPbase fluorophores for modular MicroscopeRig spectral mixing
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.45),
            SampleFluorophore("bodipy", self._ld_mode_id, "BODIPY", relative_brightness=1.45),
        ]
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None
        return mode_id

    def on_mount(self, rig) -> None:
        """Auto-enable BODIPY lipid droplets when mounted directly onto a MicroscopeRig."""
        if getattr(self, "_ld_mode_id", None) is None:
            kw = getattr(self, "_ld_init_kwargs", None) or {}
            self.enable_lipid_droplets(
                core=None,
                normal_n_range=kw.get("normal_n_range", (1, 5)),
                steatotic_n_range=kw.get("steatotic_n_range", (15, 40)),
                steatotic_fraction=kw.get("steatotic_fraction", 0.4),
                radius_range=kw.get("radius_range", (3.0, 8.0)),
                intensity_mean=155.0,
                intensity_std=42.0,
                macrovesicular_fraction=kw.get("macrovesicular_fraction", 0.15),
            )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean un-noised float32 viewport photon field for BODIPY/DAPI modes."""
        ld_id = getattr(self, "_ld_mode_id", None)
        if ld_id is not None and mode_id == ld_id:
            full = self._render_for_mode(ld_id)
            saved_mode = self.mode
            try:
                self.mode = ld_id
                vp = self._crop_fov(full)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = vp[:, :, 0]
            return np.maximum(vp.astype(np.float32) - np.float32(1.5), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Add high-refractive-index (n ~ 1.47 vs cytosol 1.37) neutral lipid droplet
        spherical domes and Mie rim scatter for BF, Phase, DIC, and Darkfield.
        """
        if not hasattr(self, "_ld_cells"):
            return

        h, w = opd.shape
        s = float(tx_scale)
        ld_opd = np.zeros((h, w), dtype=np.float32)
        ld_rim = np.zeros((h, w), dtype=np.float32)
        renderable = getattr(self, "_renderable", None)

        # 1. Main spherical neutral-lipid droplets (micro, mid, and macro-vesicular)
        for cell_idx, cell_droplets in enumerate(self._ld_cells):
            if renderable is not None and cell_idx < len(renderable) and not renderable[cell_idx]:
                continue
            for ld in cell_droplets:
                r_w = float(ld["r"])
                mat = float(ld.get("maturity", 1.0))
                if r_w < 0.8 or mat <= 0.08:
                    continue
                r_px_half = max(2, int(round(r_w * s * 2.0)))
                dome_st, rim_st = _get_tx_droplet_stamp(r_px_half)
                strength = (0.48 + 0.48 * min(1.0, r_w / 5.5)) * mat
                cx_i = int(round(float(ld["x"]) * s))
                cy_i = int(round(float(ld["y"]) * s))
                _splat_stamp(ld_opd, dome_st, cx_i, cy_i, 0.68 * strength)
                _splat_stamp(ld_rim, rim_st, cx_i, cy_i, 0.72 * strength)

        # 2. Sub-resolution nascent micro-vesicular specks (delicate refractive sparkle)
        for cell_idx, specks in enumerate(getattr(self, "_ld_micro_specks", [])):
            if renderable is not None and cell_idx < len(renderable) and not renderable[cell_idx]:
                continue
            for sp in specks:
                mat = float(sp.get("maturity", 1.0))
                if mat <= 0.15:
                    continue
                r_px_half = max(2, int(round(float(sp["r"]) * s * 2.0)))
                dome_st, rim_st = _get_tx_droplet_stamp(r_px_half)
                cx_i = int(round(float(sp["x"]) * s))
                cy_i = int(round(float(sp["y"]) * s))
                _splat_stamp(ld_opd, dome_st, cx_i, cy_i, 0.18 * mat)
                _splat_stamp(ld_rim, rim_st, cx_i, cy_i, 0.22 * mat)

        # 3. Coalescing droplet mergers
        for cell_idx, cell_mergers in enumerate(getattr(self, "_ld_mergers", [])):
            if renderable is not None and cell_idx < len(renderable) and not renderable[cell_idx]:
                continue
            for m in cell_mergers:
                rf_w = float(m["r_final"])
                if rf_w < 0.9:
                    continue
                r_px_half = max(2, int(round(rf_w * s * 2.0)))
                dome_st, rim_st = _get_tx_droplet_stamp(r_px_half)
                strength = 0.48 + 0.48 * min(1.0, rf_w / 5.5)
                cx_i = int(round(float(m["cx"]) * s))
                cy_i = int(round(float(m["cy"]) * s))
                _splat_stamp(ld_opd, dome_st, cx_i, cy_i, 0.68 * strength)
                _splat_stamp(ld_rim, rim_st, cx_i, cy_i, 0.72 * strength)

        # Keep lipid refractive imprints cleanly outside nuclear interiors
        _, _, nuc_mask_w, _ = self._build_cyto_and_nuclear_fields()
        if nuc_mask_w.shape != (h, w):
            nuc_gate = np.float32(1.0) - cv2.resize(nuc_mask_w, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            nuc_gate = np.float32(1.0) - nuc_mask_w

        ld_opd *= nuc_gate
        ld_rim *= nuc_gate

        opd += np.minimum(ld_opd, np.float32(0.92))
        absorb += np.minimum(ld_rim * np.float32(0.11) + ld_opd * np.float32(0.02), np.float32(0.22))
        scatter += np.minimum(ld_rim * np.float32(0.46) + ld_opd * np.float32(0.10), np.float32(0.75))

    def _on_cell_divide_ld(self, parent_idx: int) -> None:
        """Keep lipid droplet per-cell arrays synced if a hepatocyte divides."""
        if not hasattr(self, "_ld_cells"):
            return
        while len(self._ld_cells) < self.n_cells:
            is_st = bool(self._ld_steatotic[parent_idx]) if parent_idx < len(self._ld_steatotic) else False
            self._ld_steatotic.append(is_st)
            self._ld_cells.append([])
            self._ld_mergers.append([])
            self._ld_micro_specks.append([])
            self._ld_steatosis_load = np.concatenate([
                self._ld_steatosis_load,
                np.array([float(self._ld_steatosis_load[parent_idx]) * 0.6], dtype=np.float32),
            ])
            self._ld_cyto_base = np.concatenate([
                self._ld_cyto_base,
                np.array([float(self._ld_cyto_base[parent_idx])], dtype=np.float32),
            ])
            self._ld_nucleation_accum = np.concatenate([
                self._ld_nucleation_accum,
                np.array([0.0], dtype=np.float32),
            ])
        if len(self._ld_prev_centroids) < self.n_cells:
            pad = self.cell_centroids[len(self._ld_prev_centroids):self.n_cells].copy()
            self._ld_prev_centroids = np.vstack([self._ld_prev_centroids, pad])

    # ── Smooth high-FPS steatosis dynamics ────────────────────────────────

    def _read_lipid_drug_targets(self) -> tuple[float, float]:
        """Resolve Perfusion / Fluidics state into (lipogenic_target, lipolytic_target)."""
        # Check Fluidics first if explicitly active
        fl = self.state_devices.get("Fluidics", {}) if hasattr(self, "state_devices") else {}
        if isinstance(fl, dict) and fl:
            fl_lbl = str(fl.get("label") or fl.get("Label") or "buffer").lower()
            if fl_lbl in ("drug_a", "oleic", "oleic_acid"):
                if self._time >= getattr(self, "_fluidics_arrived_at", 0.0):
                    return 1.0, 0.0
                return 0.0, 0.0
            if fl_lbl in ("drug_b", "forskolin"):
                if self._time >= getattr(self, "_fluidics_arrived_at", 0.0):
                    return 0.0, 1.0
                return 0.0, 0.0

        perf = self.state_devices.get("Perfusion", {}) if hasattr(self, "state_devices") else {}
        if isinstance(perf, dict) and perf:
            state_str = str(perf.get("state", "0"))
            lbl = str(perf.get("label") or perf.get("Label") or "").lower()
            if state_str == "4" or lbl in ("drug", "oleic", "oleic_acid", "lipogenic"):
                return 1.0, 0.0
            if state_str == "5" or lbl in ("drug_b", "forskolin", "lipolytic"):
                return 0.0, 1.0
        return 0.0, 0.0

    def _contain_droplet(
        self,
        lx: float,
        ly: float,
        r: float,
        vx: float,
        vy: float,
        cx: float,
        cy: float,
        ncx: float,
        ncy: float,
        nr: float,
        asp: float,
        co_n: float,
        so_n: float,
        shifted_poly: np.ndarray | None,
        cell_r_approx: float,
        dt: float,
    ) -> tuple[float, float, float, float, bool]:
        """Keep a droplet strictly inside its host hepatocyte and outside nucleus.

        Returns ``(lx, ly, vx, vy, hit_boundary)``.
        """
        hypot = math.hypot
        hit = False
        # 1. Exact rotated nuclear ellipse exclusion with soft elastic bounce
        rx_n = lx - ncx
        ry_n = ly - ncy
        ux = rx_n * co_n - ry_n * so_n
        uy = rx_n * so_n + ry_n * co_n
        ax_n = nr * asp + r + 0.95
        ay_n = nr + r + 0.95
        ell_d = hypot(ux / (ax_n if ax_n > 1.0 else 1.0), uy / (ay_n if ay_n > 1.0 else 1.0))
        if ell_d < 1.0:
            hit = True
            if ell_d < 1e-4:
                ux, uy, ell_d = 1.0, 0.0, 1.0
            ax2 = ax_n * ax_n
            ay2 = ay_n * ay_n
            gx_l = ux / (ax2 if ax2 > 1.0 else 1.0)
            gy_l = uy / (ay2 if ay2 > 1.0 else 1.0)
            gnorm = hypot(gx_l, gy_l)
            if gnorm < 1e-6:
                gnorm = 1e-6
            nx_l = gx_l / gnorm
            ny_l = gy_l / gnorm
            wx = nx_l * co_n + ny_l * so_n
            wy = -nx_l * so_n + ny_l * co_n
            r_ray = hypot(rx_n, ry_n)
            if r_ray < 1e-4:
                r_ray = 1e-4
            deficit = r_ray * (1.0 / (ell_d if ell_d > 0.15 else 0.15) - 1.0)
            max_push = 0.75 * r
            if max_push < 1.4:
                max_push = 1.4
            push = deficit + 0.25
            if push > max_push:
                push = max_push
            lx += wx * push
            ly += wy * push
            vn = vx * wx + vy * wy
            if vn < 0.0:
                vx -= 1.45 * vn * wx
                vy -= 1.45 * vn * wy
            else:
                vx *= 0.65
                vy *= 0.65

        # 2. Exact warped cell polygon containment
        if shifted_poly is not None and len(shifted_poly) >= 3:
            dist_to_c = hypot(lx - cx, ly - cy)
            if dist_to_c > cell_r_approx * 0.40:
                sd = cv2.pointPolygonTest(shifted_poly, (lx, ly), True)
                need = r + 0.85
                if sd < need:
                    hit = True
                    to_cx = cx - lx
                    to_cy = cy - ly
                    norm_c = hypot(to_cx, to_cy)
                    if norm_c < 1e-4:
                        norm_c = 1e-4
                    in_x = to_cx / norm_c
                    in_y = to_cy / norm_c
                    max_in = r + 1.0
                    if max_in < 2.4:
                        max_in = 2.4
                    step_in = need - sd + 0.15
                    if step_in > max_in:
                        step_in = max_in
                    lx += in_x * step_in
                    ly += in_y * step_in
                    vn = vx * in_x + vy * in_y
                    if vn < 0.0:
                        vx -= 1.45 * vn * in_x
                        vy -= 1.45 * vn * in_y
                    else:
                        vx *= 0.65
                        vy *= 0.65

        w_hi = self.width - 2.0
        h_hi = self.height - 2.0
        if lx < 2.0:
            lx = 2.0
        elif lx > w_hi:
            lx = w_hi
        if ly < 2.0:
            ly = 2.0
        elif ly > h_hi:
            ly = h_hi
        return lx, ly, vx, vy, hit

    def _step_lipid_droplets(self, effective_dt: float) -> None:
        """Advance independent per-droplet Brownian motion, runs, and coalescence.

        Physics per step (smooth and continuous for arbitrary ``dt``):
          - Every droplet receives independent Stokes-Einstein Brownian
            diffusion (``D ∝ 1 / r`` so micro-droplets jiggle lively while
            macro-vesicular globules drift sluggishly), velocity-persistent
            cytoplasmic drift, and occasional brief independent directed runs
            along cytoplasmic tracks.
          - Pairwise droplet-droplet interactions within each hepatocyte:
            gentle short-range ripening attraction under oleic acid, smooth
            multi-step physical coalescence (volume-conserving
            ``r_merged = (r1^3 + r2^3)^(1/3)`` with an hourglass/peanut
            meniscus bridge), and soft steric repulsion for non-fusing pairs.
          - Strict warped-polygon boundary and rotated-nucleus exclusion with
            soft elastic reflection.
          - First-order Perfusion kinetics for oleic acid lipogenesis and
            forskolin lipolysis.
        """
        if not hasattr(self, "_ld_cells") or effective_dt <= 0.0:
            return

        rng = self.rng
        dt = float(effective_dt)
        n = min(self.n_cells, len(self._ld_cells))
        if not hasattr(self, "_ld_mergers") or len(self._ld_mergers) < n:
            self._ld_mergers = getattr(self, "_ld_mergers", [])
            while len(self._ld_mergers) < n:
                self._ld_mergers.append([])
        if not hasattr(self, "_ld_fusion_count"):
            self._ld_fusion_count = 0

        # 1. Smooth first-order drug kinetics (tau = 2.5 sim-sec)
        lipo_gen_t, lipo_lys_t = self._read_lipid_drug_targets()
        alpha_drug = min(1.0, dt / 2.5)
        self._ld_lipogenic_level += (lipo_gen_t - self._ld_lipogenic_level) * alpha_drug
        self._ld_lipolytic_level += (lipo_lys_t - self._ld_lipolytic_level) * alpha_drug
        gen = float(self._ld_lipogenic_level)
        lys = float(self._ld_lipolytic_level)

        # 2. Per-cell center delta since last step (small for calm hepatocytes)
        prev_c = getattr(self, "_ld_prev_centers", None)
        cur_c = self.centers[:n]
        if prev_c is None or len(prev_c) != n:
            deltas = np.zeros((n, 2), dtype=np.float64)
        else:
            deltas = cur_c - prev_c
        self._ld_prev_centers = cur_c.copy()

        # Viscoelastic Stokes-Einstein thermal scaling (D0 in world px^2 / sim-sec)
        D0_brown = 0.44
        ou_decay = float(np.exp(-dt * 1.15))
        ou_std_unit = float(np.sqrt(max(0.0, 1.0 - ou_decay * ou_decay))) * 0.38

        r_lo, r_hi = self._ld_params.get("radius_range", (3.0, 8.0))
        r_max_cap = max(7.2, float(r_hi) * 1.12)
        eff_mean = float(np.clip(self._ld_params.get("intensity_mean", 155.0), 85.0, 175.0))

        # Pre-compute cell & nucleus geometry only if needed for nucleation
        nuc_polys_w = self._get_world_nucleus_polygons() if gen > 0.08 else None

        for i in range(n):
            if not self.alive[i]:
                continue
            dx_c = float(deltas[i, 0])
            dy_c = float(deltas[i, 1])

            # Approximate cell centroid & nucleus ellipse after shift
            cx = float(self.cell_centroids[i, 0]) + dx_c
            cy = float(self.cell_centroids[i, 1]) + dy_c
            ncx, ncy = self._nuc_center(i)
            ncx += dx_c
            ncy += dy_c
            nr = max(3.0, float(self.nucleus_radii[i]))
            asp = float(self._nuc_aspect[i])
            ori = float(self._nuc_orient[i])
            co_n, so_n = float(np.cos(-ori)), float(np.sin(-ori))

            poly = self.render_polygons[i] if i < len(self.render_polygons) else None
            shifted_poly = (
                (poly + np.array([dx_c, dy_c], dtype=np.float64)).astype(np.float32)
                if poly is not None and len(poly) >= 3
                else None
            )
            cell_r_approx = float(np.sqrt(self.cell_areas[i] / np.pi))
            load_i = float(self._ld_steatosis_load[i]) if i < len(self._ld_steatosis_load) else 0.2

            surviving: list[dict] = []

            # ── A. Advance active droplet-droplet coalescence mergers ─────────
            active_mergers: list[dict] = []
            for m in self._ld_mergers[i]:
                rf = float(m["r_final"])
                # Sluggish Stokes-Einstein drift for the coalescing pair COM
                D_m = D0_brown / ((rf ** 1.35) + 0.45)
                sig_m = float(np.sqrt(2.0 * D_m * dt)) * 0.55
                mvx = float(m.get("vx", 0.0)) * ou_decay + float(rng.normal(0.0, ou_std_unit * 0.35 / (rf + 1.0)))
                mvy = float(m.get("vy", 0.0)) * ou_decay + float(rng.normal(0.0, ou_std_unit * 0.35 / (rf + 1.0)))
                mcx = float(m["cx"]) + dx_c + mvx * dt + float(rng.normal(0.0, sig_m))
                mcy = float(m["cy"]) + dy_c + mvy * dt + float(rng.normal(0.0, sig_m))
                mcx, mcy, mvx, mvy, _ = self._contain_droplet(
                    mcx, mcy, rf, mvx, mvy, cx, cy, ncx, ncy, nr, asp, co_n, so_n,
                    shifted_poly, cell_r_approx, dt,
                )
                m["cx"] = mcx
                m["cy"] = mcy
                m["vx"] = mvx
                m["vy"] = mvy

                # Gentle lipogenic growth continues smoothly during coalescence
                if gen > 0.02:
                    grow_f = 0.16 * gen * max(0.0, 1.0 - rf / r_max_cap) * dt
                    m["r_final"] = min(r_max_cap, rf + grow_f)

                dur = max(0.6, float(m["duration"]))
                m["prog"] = float(m["prog"]) + dt / dur
                if m["prog"] >= 1.0:
                    r_done = float(m["r_final"])
                    surviving.append({
                        "x": mcx,
                        "y": mcy,
                        "r": r_done,
                        "r_base": r_done,
                        "intensity": float(m["i_final"]),
                        "is_macro": bool(r_done >= float(r_hi) * 0.72),
                        "maturity": 1.0,
                        "vx": mvx,
                        "vy": mvy,
                        "run_t": 0.0,
                        "run_vx": 0.0,
                        "run_vy": 0.0,
                        "fusion_cooldown": 1.4,
                    })
                    self._ld_fusion_count += 1
                else:
                    active_mergers.append(m)

            # ── B. Advance independent per-droplet Brownian motion + runs ─────
            droplets = self._ld_cells[i]
            sqrt_f = math.sqrt
            exp_f = math.exp
            cos_f = math.cos
            sin_f = math.sin
            sqrt_dt = sqrt_f(dt)
            r_hi_macro = float(r_hi) * 0.72
            n_dr = len(droplets)
            # Draw all Gaussian noise for this cell in one vectorized RNG call
            if n_dr > 0:
                z_all = rng.standard_normal((n_dr, 4))
            for d_idx, ld in enumerate(droplets):
                r = float(ld["r"])
                mat = float(ld.get("maturity", 1.0))
                if mat < 1.0 and lys < 0.2:
                    mat = min(1.0, mat + dt * 0.45)

                # Independent Stokes-Einstein Brownian diffusion (caged viscoelastic cytoplasm)
                D_r = D0_brown / ((r ** 1.35) + 0.35)
                brown_sigma = sqrt_f(2.0 * D_r * dt)
                bx = float(z_all[d_idx, 0]) * brown_sigma
                by = float(z_all[d_idx, 1]) * brown_sigma

                # Independent OU cytoplasmic velocity (smooth persistence)
                mob = 2.4 / ((r ** 1.2) + 0.8)
                if mob < 0.14:
                    mob = 0.14
                elif mob > 1.35:
                    mob = 1.35
                ou_sig = ou_std_unit * mob
                vx = float(ld.get("vx", 0.0)) * ou_decay + float(z_all[d_idx, 2]) * ou_sig
                vy = float(ld.get("vy", 0.0)) * ou_decay + float(z_all[d_idx, 3]) * ou_sig

                # Occasional brief independent directed microtubule run
                run_t = float(ld.get("run_t", 0.0))
                run_vx = float(ld.get("run_vx", 0.0))
                run_vy = float(ld.get("run_vy", 0.0))
                if run_t > 0.0:
                    run_t = max(0.0, run_t - dt)
                    # Gentle track curvature
                    ang_jit = float(rng.normal(0.0, 0.14 * sqrt_dt))
                    ca, sa = cos_f(ang_jit), sin_f(ang_jit)
                    run_vx, run_vy = run_vx * ca - run_vy * sa, run_vx * sa + run_vy * ca
                elif r < 5.8:
                    p_run = 1.0 - exp_f(-0.055 * (3.2 / (r + 1.0)) * dt)
                    if rng.random() < p_run:
                        ang = float(rng.uniform(0.0, 2.0 * math.pi))
                        spd = float(rng.uniform(0.85, 1.65)) * (2.6 / (r + 1.2))
                        run_vx = cos_f(ang) * spd
                        run_vy = sin_f(ang) * spd
                        run_t = float(rng.uniform(1.4, 3.2))

                lx = float(ld["x"]) + dx_c + bx + (vx + (run_vx if run_t > 0.0 else 0.0)) * dt
                ly = float(ld["y"]) + dy_c + by + (vy + (run_vy if run_t > 0.0 else 0.0)) * dt

                # Smooth radius & maturity evolution under oleic acid / forskolin / basal
                if gen > 0.02:
                    grow_rate = 0.17 * gen * max(0.0, 1.0 - r / r_max_cap)
                    r = min(r_max_cap, r + grow_rate * dt)
                    # Gentle intensity rise capped so mature droplets retain 3D spherical dome shading
                    target_int = min(192.0, eff_mean * 1.18)
                    cur_int = float(ld["intensity"])
                    if cur_int < target_int:
                        ld["intensity"] = min(target_int, cur_int + 2.2 * gen * dt)
                elif lys > 0.02:
                    shrink_rate = (0.24 + 0.035 * r) * lys
                    r = max(0.0, r - shrink_rate * dt)
                    if r < 1.2:
                        mat = max(0.0, mat - 0.55 * lys * dt)
                    ld["intensity"] = max(45.0, float(ld["intensity"]) - 6.0 * lys * dt)
                else:
                    r_base = float(ld.get("r_base", r))
                    r += ((r_base - r) * 0.08 + float(rng.normal(0.0, 0.015))) * dt
                    if r < 0.9:
                        r = 0.9

                if r <= 0.45 or mat <= 0.03:
                    continue

                lx, ly, vx, vy, hit = self._contain_droplet(
                    lx, ly, r, vx, vy, cx, cy, ncx, ncy, nr, asp, co_n, so_n,
                    shifted_poly, cell_r_approx, dt,
                )
                if hit:
                    run_t = 0.0

                ld["x"] = lx
                ld["y"] = ly
                ld["r"] = r
                ld["maturity"] = mat
                ld["is_macro"] = r >= r_hi_macro
                ld["vx"] = vx
                ld["vy"] = vy
                ld["run_t"] = run_t
                ld["run_vx"] = run_vx
                ld["run_vy"] = run_vy
                fc = float(ld.get("fusion_cooldown", 0.0)) - dt
                ld["fusion_cooldown"] = fc if fc > 0.0 else 0.0
                surviving.append(ld)

            # ── C. Pairwise droplet-droplet coalescence & steric packing ─────
            k_d = len(surviving)
            if k_d >= 2:
                xs = np.array([d["x"] for d in surviving], dtype=np.float64)
                ys = np.array([d["y"] for d in surviving], dtype=np.float64)
                rs = np.array([d["r"] for d in surviving], dtype=np.float64)
                vols = np.maximum(rs ** 3, 0.25)

                dx_m = xs[None, :] - xs[:, None]
                dy_m = ys[None, :] - ys[:, None]
                d_mat = np.hypot(dx_m, dy_m)
                rsum_mat = rs[:, None] + rs[None, :]

                # Identify upper-triangle close pairs
                iu, ju = np.triu_indices(k_d, k=1)
                dists = d_mat[iu, ju]
                rsums = rsum_mat[iu, ju]

                # 1. Gentle short-range ripening attraction (CIDE/FSP27 tethering)
                #    under lipogenesis or in steatotic cells brings close neighbors
                #    into smooth kissing contact before coalescence.
                tether_strength = (0.38 * gen + 0.08 * load_i) * (0.0 if lys > 0.2 else 1.0)
                if tether_strength > 0.02:
                    tether_mask = (dists >= 0.92 * rsums) & (dists < 1.38 * rsums)
                    for idx_p in np.flatnonzero(tether_mask):
                        a = int(iu[idx_p])
                        b = int(ju[idx_p])
                        d_ab = max(float(dists[idx_p]), 1e-4)
                        ux_ab = (xs[b] - xs[a]) / d_ab
                        uy_ab = (ys[b] - ys[a]) / d_ab
                        pull = min(0.32, tether_strength * dt * (1.38 * rsums[idx_p] - d_ab) / max(rsums[idx_p], 1.0))
                        wa = vols[b] / (vols[a] + vols[b])
                        wb = vols[a] / (vols[a] + vols[b])
                        xs[a] += ux_ab * pull * wa
                        ys[a] += uy_ab * pull * wa
                        xs[b] -= ux_ab * pull * wb
                        ys[b] -= uy_ab * pull * wb

                # 2. Contact coalescence initiation & soft steric repulsion
                contact_mask = dists < 0.96 * rsums
                consumed: set[int] = set()
                # Process closest pairs first for natural nucleation
                contact_idxs = np.flatnonzero(contact_mask)
                if len(contact_idxs) > 1:
                    contact_idxs = contact_idxs[np.argsort(dists[contact_idxs])]

                for idx_p in contact_idxs:
                    a = int(iu[idx_p])
                    b = int(ju[idx_p])
                    if a in consumed or b in consumed:
                        continue

                    d_ab = float(np.hypot(xs[b] - xs[a], ys[b] - ys[a]))
                    r_a, r_b = float(rs[a]), float(rs[b])
                    r_sum = r_a + r_b
                    if d_ab >= 0.96 * r_sum:
                        continue

                    da = surviving[a]
                    db = surviving[b]
                    r_merged = float((r_a ** 3 + r_b ** 3) ** (1.0 / 3.0))

                    can_fuse = (
                        d_ab < 0.94 * r_sum
                        and len(active_mergers) < 4
                        and r_merged <= r_max_cap * 1.12
                        and float(da.get("maturity", 1.0)) > 0.55
                        and float(db.get("maturity", 1.0)) > 0.55
                        and float(da.get("fusion_cooldown", 0.0)) <= 0.0
                        and float(db.get("fusion_cooldown", 0.0)) <= 0.0
                    )

                    initiated = False
                    if can_fuse:
                        base_rate = (0.14 * load_i + 1.15 * gen) * (0.12 if lys > 0.2 else 1.0)
                        size_boost = 0.85 + 0.75 / (min(r_a, r_b) + 1.0)
                        p_fuse = 1.0 - float(np.exp(-base_rate * size_boost * dt))
                        if rng.random() < p_fuse:
                            v1 = max(r_a ** 3, 1e-4)
                            v2 = max(r_b ** 3, 1e-4)
                            vtot = v1 + v2
                            com_x = float((xs[a] * v1 + xs[b] * v2) / vtot)
                            com_y = float((ys[a] * v1 + ys[b] * v2) / vtot)
                            if d_ab > 1e-4:
                                ux_m = float((xs[b] - xs[a]) / d_ab)
                                uy_m = float((ys[b] - ys[a]) / d_ab)
                            else:
                                ang_m = float(rng.uniform(0.0, 2.0 * np.pi))
                                ux_m, uy_m = float(np.cos(ang_m)), float(np.sin(ang_m))
                            i1 = float(da["intensity"])
                            i2 = float(db["intensity"])
                            i_fin = float(np.clip((i1 * v1 + i2 * v2) / vtot * 1.04, 60.0, 238.0))
                            dur = float(np.clip(2.35 + 0.32 * min(r_a, r_b), 2.35, 4.4))
                            active_mergers.append({
                                "cx": com_x,
                                "cy": com_y,
                                "u_x": ux_m,
                                "u_y": uy_m,
                                "d0": max(d_ab, 0.45 * r_sum),
                                "r1": r_a,
                                "r2": r_b,
                                "r_final": r_merged,
                                "i1": i1,
                                "i2": i2,
                                "i_final": i_fin,
                                "prog": 0.06,
                                "duration": dur,
                                "vx": float((da["vx"] * v1 + db["vx"] * v2) / vtot),
                                "vy": float((da["vy"] * v1 + db["vy"] * v2) / vtot),
                            })
                            consumed.add(a)
                            consumed.add(b)
                            initiated = True

                    if not initiated:
                        # Soft elastic steric repulsion so touching non-fusing
                        # droplets pack cleanly without static disc overlap
                        overlap = 0.96 * r_sum - d_ab
                        if d_ab > 1e-4:
                            ux_ab = (xs[b] - xs[a]) / d_ab
                            uy_ab = (ys[b] - ys[a]) / d_ab
                        else:
                            ang_r = float(rng.uniform(0.0, 2.0 * np.pi))
                            ux_ab, uy_ab = float(np.cos(ang_r)), float(np.sin(ang_r))
                        push = min(overlap * 0.48, 0.72)
                        wa = vols[b] / (vols[a] + vols[b])
                        wb = vols[a] / (vols[a] + vols[b])
                        xs[a] -= ux_ab * push * wa
                        ys[a] -= uy_ab * push * wa
                        xs[b] += ux_ab * push * wb
                        ys[b] += uy_ab * push * wb

                # Commit updated positions & re-check strict containment
                next_surviving: list[dict] = []
                for idx_d, ld in enumerate(surviving):
                    if idx_d in consumed:
                        continue
                    lx, ly, vx, vy, _ = self._contain_droplet(
                        float(xs[idx_d]), float(ys[idx_d]), float(ld["r"]),
                        float(ld["vx"]), float(ld["vy"]),
                        cx, cy, ncx, ncy, nr, asp, co_n, so_n,
                        shifted_poly, cell_r_approx, dt,
                    )
                    ld["x"] = lx
                    ld["y"] = ly
                    ld["vx"] = vx
                    ld["vy"] = vy
                    next_surviving.append(ld)
                surviving = next_surviving

            self._ld_cells[i] = surviving
            self._ld_mergers[i] = active_mergers

            # Move & modulate nascent micro-specks with independent Brownian jitter
            if i < len(self._ld_micro_specks):
                specks_i = self._ld_micro_specks[i]
                n_sp = len(specks_i)
                if n_sp > 0:
                    new_specks = []
                    sp_sig = 0.42 * math.sqrt(dt)
                    sp_z = rng.standard_normal((n_sp, 2)) * sp_sig
                    for sp_idx, sp in enumerate(specks_i):
                        sx = float(sp["x"]) + dx_c + float(sp_z[sp_idx, 0])
                        sy = float(sp["y"]) + dy_c + float(sp_z[sp_idx, 1])
                        sx, sy, _, _, _ = self._contain_droplet(
                            sx, sy, float(sp["r"]), 0.0, 0.0,
                            cx, cy, ncx, ncy, nr, asp, co_n, so_n,
                            shifted_poly, cell_r_approx, dt,
                        )
                        sp["x"] = sx
                        sp["y"] = sy
                        if lys > 0.05:
                            sp["maturity"] = max(0.0, float(sp.get("maturity", 1.0)) - 0.14 * lys * dt)
                        elif gen > 0.05:
                            sp["maturity"] = min(1.0, float(sp.get("maturity", 1.0)) + 0.18 * gen * dt)
                        if sp.get("maturity", 1.0) > 0.05:
                            new_specks.append(sp)
                    self._ld_micro_specks[i] = new_specks

            # Smooth oleic-acid nucleation of new micro-droplets
            if gen > 0.08 and len(surviving) < 55:
                rate = (0.46 if self._ld_steatotic[i] else 0.28) * gen
                self._ld_nucleation_accum[i] += rate * dt
                while self._ld_nucleation_accum[i] >= 1.0 and len(surviving) < 55:
                    self._ld_nucleation_accum[i] -= 1.0
                    fields = self._compute_cell_cyto_fields(i, nuc_polys_w.get(i) if nuc_polys_w else None)
                    if fields is None:
                        break
                    x0, y0, d_edge, d_nuc = fields
                    r_new = float(rng.uniform(1.20, max(1.75, float(r_lo) * 0.76)))
                    # Gently bias new droplets near existing droplets so clusters grow & coalesce
                    anchors = [(d["x"], d["y"]) for d in surviving[:8]] if surviving else None
                    pos = self._sample_droplet_position(
                        rng, x0, y0, d_edge, d_nuc, r_new, surviving,
                        prefer_perinuclear=True, wall_margin=1.0, nuc_margin=0.9,
                        overlap_factor=0.82,
                        cluster_anchors=anchors,
                    )
                    if pos is not None:
                        surviving.append({
                            "x": pos[0] + dx_c,
                            "y": pos[1] + dy_c,
                            "r": r_new,
                            "r_base": r_new,
                            "intensity": float(np.clip(rng.normal(eff_mean, 28.0), 65.0, 210.0)),
                            "is_macro": False,
                            "maturity": 0.14,  # fades in smoothly!
                            "vx": 0.0,
                            "vy": 0.0,
                            "run_t": 0.0,
                            "run_vx": 0.0,
                            "run_vy": 0.0,
                            "fusion_cooldown": 1.2,
                        })
                self._ld_cells[i] = surviving

            # Update steatotic classification & cytoplasmic lipid load smoothly
            total_area = sum(np.pi * (d["r"] ** 2) * d.get("maturity", 1.0) for d in surviving)
            total_area += sum(np.pi * (m["r_final"] ** 2) for m in active_mergers)
            self._ld_steatosis_load[i] = float(np.clip(total_area / 520.0, 0.04, 1.0))
            if gen > 0.05 and (len(surviving) + len(active_mergers) >= 10 or total_area >= 220.0):
                self._ld_steatotic[i] = True
            elif lys > 0.05 and len(surviving) + len(active_mergers) <= 5 and total_area < 90.0:
                self._ld_steatotic[i] = False

        self._ld_dirty = True
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    # ── Ground truth statistics ───────────────────────────────────────────

    def get_lipid_droplet_stats(self) -> dict:
        """Return ground truth lipid droplet statistics per cell."""
        if not hasattr(self, "_ld_cells"):
            return {"enabled": False}
        per_cell = []
        all_counts = []
        total_area = 0.0
        mergers_all = getattr(self, "_ld_mergers", [])
        for i, droplets in enumerate(self._ld_cells):
            cell_mergers = mergers_all[i] if i < len(mergers_all) else []
            n = len(droplets) + len(cell_mergers)
            all_counts.append(n)
            radii_i = [d["r"] for d in droplets] + [m["r_final"] for m in cell_mergers]
            area_i = float(sum(np.pi * (r ** 2) for r in radii_i))
            total_area += area_i
            positions_i = [[round(d["x"], 1), round(d["y"], 1)] for d in droplets] + [
                [round(m["cx"], 1), round(m["cy"], 1)] for m in cell_mergers
            ]
            per_cell.append({
                "cell_id": i,
                "n_droplets": n,
                "is_steatotic": bool(getattr(self, "_ld_steatotic", [False] * (i + 1))[i]),
                "mean_radius_px": round(float(np.mean(radii_i)) if radii_i else 0.0, 1),
                "lipid_area_px": round(area_i, 1),
                "positions_world": positions_i,
            })
        n_steatotic = sum(1 for x in getattr(self, "_ld_steatotic", []) if x)
        return {
            "enabled": True,
            "n_cells": len(per_cell),
            "n_steatotic": n_steatotic,
            "n_normal": len(per_cell) - n_steatotic,
            "steatotic_fraction": round(n_steatotic / max(1, len(per_cell)), 3),
            "total_droplets": sum(all_counts),
            "mean_per_cell": round(float(np.mean(all_counts)), 1),
            "total_lipid_area_px": round(total_area, 1),
            "fusion_count": int(getattr(self, "_ld_fusion_count", 0)),
            "active_mergers": sum(len(m) for m in mergers_all),
            "per_cell": per_cell,
        }

    # ── Photorealistic 3D BODIPY 493/503 renderer ─────────────────────────

    def _build_cyto_and_nuclear_fields(self) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """Build cached (work_scale, cyto_bg, nuc_mask, nuc_core_mask).

        Diffuse cytoplasmic haze and smooth nuclear exclusion masks are
        band-limited low-frequency fields; computing them at ``work_scale =
        min(internal_scale, 2)`` (e.g. 1024×1024 instead of 2048×2048) is ~4x
        faster with identical visual fidelity.
        """
        cache = getattr(self, "_ld_cyto_cache", None)
        if cache is not None:
            return cache

        ws = min(int(self.internal_scale), 2)
        s = float(ws)
        h, w = int(self.height * ws), int(self.width * ws)
        renderable = getattr(self, "_renderable", None)
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        polys_i: list[np.ndarray] = []
        idxs: list[int] = []
        anchors: list[np.ndarray] = []
        cyto_vals: list[float] = []

        cyto_base_arr = getattr(self, "_ld_cyto_base", None)
        load_arr = getattr(self, "_ld_steatosis_load", None)

        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or (renderable is not None and not renderable[i]):
                continue
            pts_i = np.rint(poly * s).astype(np.int32)
            polys_i.append(pts_i)
            idxs.append(i)
            anchors.append(self.cell_centroids[i] * s)
            base = float(cyto_base_arr[i]) if cyto_base_arr is not None and i < len(cyto_base_arr) else 11.0
            load = float(load_arr[i]) if load_arr is not None and i < len(load_arr) else 0.2
            cyto_vals.append(base + 6.5 * load)

        # 1. Cell-confined diffuse cytoplasmic BODIPY background
        cyto_bg = np.full((h, w), 1.5, dtype=np.float32)
        if polys_i:
            cell_mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(cell_mask_u8, polys_i, 255, lineType=cv2.LINE_AA)

            vmax = 36.0
            norm_vals = np.clip(np.array(cyto_vals, dtype=np.float32) / vmax, 0.0, 1.0)
            c_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(c_u8, polys_i, norm_vals, bins=24)

            # Carve thin dark intercellular cleft so polygonal hepatocyte outlines
            # read naturally like real confluent monolayer BODIPY micrographs.
            seam_t = max(2, int(round(0.95 * s)))
            cv2.polylines(c_u8, polys_i, True, 0, thickness=seam_t, lineType=cv2.LINE_AA)
            b = max(2, int(round(1.2 * s)))
            c_u8[:b, :] = c_u8[b:b + 1, :]
            c_u8[-b:, :] = c_u8[-b - 1:-b, :]
            c_u8[:, :b] = c_u8[:, b:b + 1]
            c_u8[:, -b:] = c_u8[:, -b - 1:-b]

            cyto_f = _fast_blur(c_u8.astype(np.float32) * (vmax / 255.0), 0.72 * s)

            # Fast per-cell organic mottling anchored at work_scale
            tex_med = np.zeros((h, w), dtype=np.float32)
            tex_fine = np.zeros((h, w), dtype=np.float32)
            t_med = tiles["cyto_med"]
            t_fine = tiles["cyto_fine"]
            for idx, pts, anc in zip(idxs, polys_i, anchors):
                x0 = max(0, int(pts[:, 0].min()) - 1)
                y0 = max(0, int(pts[:, 1].min()) - 1)
                x1 = min(w, int(pts[:, 0].max()) + 2)
                y1 = min(h, int(pts[:, 1].max()) + 2)
                bw, bh = x1 - x0, y1 - y0
                if bw <= 0 or bh <= 0:
                    continue
                ox_c = int(self._cell_tex_off[idx, 0] * tile_n)
                oy_c = int(self._cell_tex_off[idx, 1] * tile_n)
                ox = (x0 - int(round(float(anc[0]))) + ox_c) % tile_n
                oy = (y0 - int(round(float(anc[1]))) + oy_c) % tile_n
                if bw <= tile_n and bh <= tile_n:
                    tex_med[y0:y1, x0:x1] = t_med[oy:oy + bh, ox:ox + bw]
                    tex_fine[y0:y1, x0:x1] = t_fine[oy:oy + bh, ox:ox + bw]
                else:
                    ix = (np.arange(bw) + ox) % tile_n
                    iy = (np.arange(bh) + oy) % tile_n
                    tex_med[y0:y1, x0:x1] = t_med[:tile_n, :tile_n][iy[:, None], ix[None, :]]
                    tex_fine[y0:y1, x0:x1] = t_fine[:tile_n, :tile_n][iy[:, None], ix[None, :]]

            mod = np.clip(1.0 + 0.24 * tex_med + 0.18 * tex_fine, 0.50, 1.65)
            sparkle = np.clip(tex_fine - 0.85, 0.0, None) * (0.30 * cyto_f)
            cyto_bg += (cyto_f * mod + sparkle) * (cell_mask_u8.astype(np.float32) * (1.0 / 255.0))

        # 2. Exact organic nuclear exclusion masks (matching DAPI pixel-for-pixel!)
        nuc_idxs, nuc_centers_int, _, nuc_polys_int = self._build_nucleus_geometry(renderable=renderable)
        ratio = s / float(self.internal_scale)
        nuc_mask = np.zeros((h, w), dtype=np.float32)
        nuc_core_mask = np.zeros((h, w), dtype=np.float32)
        if len(nuc_idxs) > 0:
            nuc_polys_w = nuc_polys_int * ratio
            nuc_centers_w = nuc_centers_int * ratio
            nuc_polys_i = [np.rint(p).astype(np.int32) for p in nuc_polys_w]
            nm_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(nm_u8, nuc_polys_i, 255, lineType=cv2.LINE_AA)
            nuc_mask = _fast_blur(nm_u8.astype(np.float32) * (1.0 / 255.0), 0.68 * s)
            np.clip(nuc_mask, 0.0, 1.0, out=nuc_mask)

            # Inset nuclear core guard (0.84x) keeps broad PSF tails out of nuclei
            # while letting perinuclear droplets nestle right against the rim.
            core_polys_i = [
                np.rint(c[None, :] + 0.84 * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_w, nuc_centers_w)
            ]
            nc_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(nc_u8, core_polys_i, 255, lineType=cv2.LINE_AA)
            nuc_core_mask = _fast_blur(nc_u8.astype(np.float32) * (1.0 / 255.0), 0.50 * s)
            np.clip(nuc_core_mask, 0.0, 1.0, out=nuc_core_mask)

        cyto_bg *= (1.0 - 0.90 * nuc_mask)

        self._ld_cyto_cache = (ws, cyto_bg, nuc_mask, nuc_core_mask)
        cur_rend = int(self._renderable.sum()) if hasattr(self, "_renderable") else self.n_cells
        self._ld_cyto_cache_meta = (
            self.n_cells,
            cur_rend,
            self.centers[: self.n_cells].copy(),
            self._ld_steatosis_load.copy() if hasattr(self, "_ld_steatosis_load") else np.zeros(0, dtype=np.float32),
        )
        return self._ld_cyto_cache

    def _render_lipid_droplets_full(self) -> np.ndarray:
        """Render photorealistic 3D BODIPY 493/503 channel at internal resolution.

        Composition:
          1. Cell-confined mottled diffuse cytoplasmic BODIPY with dark
             intercellular clefts and exact organic dark nuclear exclusion voids.
          2. Sub-resolution nascent micro-vesicular puncta inside steatotic cells.
          3. 3D spherical PSF-convolved lipid droplets (chord-thickness domed
             cores with size-dependent optical thickness and lognormal
             brightness spread, plus smooth highlight roll-off).
          4. Two-scale widefield epifluorescence bloom (fast pyramid blur) with
             nuclear shadow attenuation.
        """
        ih, iw = self._ih, self._iw
        if not hasattr(self, "_ld_cells"):
            return np.zeros((ih, iw, 3), dtype=np.uint8)

        # Modality channel lockout & PSF scaling (widefield / confocal / STED)
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") if hasattr(self, "state_devices") else None
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros((ih, iw, 3), dtype=np.uint8)

        psf_mult = float(modality.get("psf_sigma_mult", 1.0))
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
            psf_mult *= float(sted_psf_sigma_mult(sted_sat))

        ws, cyto_bg_w, nuc_mask_w, nuc_core_w = self._build_cyto_and_nuclear_fields()

        # At 10x/20x, rendering at work_scale=2 (1024x1024) is already >= 1:1
        # with the viewport (2x oversampled at 10x, 1:1 at 20x) and ~4x faster;
        # at 40x/100x we render droplets at full internal_scale for razor sharpness.
        hi_res = bool(self.current_objectiv > 20 and int(self.internal_scale) > ws)
        self._ld_last_hi_res = hi_res
        rs = float(self.internal_scale) if hi_res else float(ws)
        rh = ih if hi_res else cyto_bg_w.shape[0]
        rw = iw if hi_res else cyto_bg_w.shape[1]

        psf_world = float(getattr(self, "_ld_sigma_internal", 0.42 * self.internal_scale)) / max(float(self.internal_scale), 1.0)
        psf_r = max(0.45, psf_world * rs * psf_mult)
        psf_q = max(4, int(round(psf_r * 10.0)))

        renderable = getattr(self, "_renderable", None)
        droplet_buf = np.zeros((rh, rw), dtype=np.float32)

        # 1. Nascent micro-vesicular puncta (sparkling fine BODIPY dots in cytoplasm)
        micro_specks = getattr(self, "_ld_micro_specks", [])
        for cell_idx, specks in enumerate(micro_specks):
            if renderable is not None and cell_idx < len(renderable) and not renderable[cell_idx]:
                continue
            for sp in specks:
                mat = float(sp.get("maturity", 1.0))
                if mat <= 0.03:
                    continue
                r_half = max(2, int(round(float(sp["r"]) * rs * 2.0)))
                stamp = _get_sphere_stamp(r_half, psf_q)
                lx_i = int(round(float(sp["x"]) * rs))
                ly_i = int(round(float(sp["y"]) * rs))
                _splat_stamp(droplet_buf, stamp, lx_i, ly_i, float(sp["intensity"]) * mat)

        # 2. 3D spherical neutral-lipid droplets
        for cell_idx, cell_droplets in enumerate(self._ld_cells):
            if renderable is not None and cell_idx < len(renderable) and not renderable[cell_idx]:
                continue
            for ld in cell_droplets:
                mat = float(ld.get("maturity", 1.0))
                r_w = float(ld["r"])
                if r_w <= 0.35 or mat <= 0.03:
                    continue
                r_px = r_w * rs
                if r_px < 12.0:
                    r_half = max(2, int(round(r_px * 2.0)))
                else:
                    r_half = max(2, int(round(r_px)) * 2)
                stamp = _get_sphere_stamp(r_half, psf_q)

                size_factor = 0.68 + 0.42 * (r_w / (r_w + 2.6))
                peak = float(ld["intensity"]) * size_factor * mat

                lx_i = int(round(float(ld["x"]) * rs))
                ly_i = int(round(float(ld["y"]) * rs))
                _splat_stamp(droplet_buf, stamp, lx_i, ly_i, peak)

        # 2b. Coalescing peanut/hourglass meniscus bridges (smooth 3D metaball fusion)
        for cell_idx, cell_mergers in enumerate(getattr(self, "_ld_mergers", [])):
            if renderable is not None and cell_idx < len(renderable) and not renderable[cell_idx]:
                continue
            for m in cell_mergers:
                r1_w = float(m["r1"])
                r2_w = float(m["r2"])
                rf_w = float(m["r_final"])
                sf1 = 0.68 + 0.42 * (r1_w / (r1_w + 2.6))
                sf2 = 0.68 + 0.42 * (r2_w / (r2_w + 2.6))
                sff = 0.68 + 0.42 * (rf_w / (rf_w + 2.6))
                _splat_merger_bodipy(
                    droplet_buf,
                    float(m["cx"]) * rs,
                    float(m["cy"]) * rs,
                    float(m["u_x"]),
                    float(m["u_y"]),
                    float(m["d0"]) * rs,
                    r1_w * rs,
                    r2_w * rs,
                    rf_w * rs,
                    float(m["i1"]) * sf1,
                    float(m["i2"]) * sf2,
                    float(m["i_final"]) * sff,
                    float(m["prog"]),
                    psf_r,
                )

        # Soft highlight roll-off on droplet buffer so densely clustered domes stay 3D
        over = droplet_buf > 158.0
        if np.any(over):
            droplet_buf[over] = 158.0 + 42.0 * np.tanh((droplet_buf[over] - 158.0) / 62.0)

        # 3. Two-scale widefield epifluorescence bloom computed at work_scale
        bloom_scale = min(1.0, psf_mult)
        if hi_res:
            wh, ww = cyto_bg_w.shape
            drop_low = cv2.resize(droplet_buf, (ww, wh), interpolation=cv2.INTER_AREA)
            nuc_core_hi = cv2.resize(nuc_core_w, (rw, rh), interpolation=cv2.INTER_LINEAR)
            droplet_buf *= (1.0 - 0.88 * nuc_core_hi)
            halo_near_w = (0.10 * bloom_scale) * _fast_blur(drop_low, max(0.8, 1.45 * float(ws) * bloom_scale))
            halo_far_w = (0.055 * bloom_scale) * _fast_blur(drop_low, max(1.8, 4.6 * float(ws) * bloom_scale))
            halo_w = halo_near_w * (1.0 - 0.45 * nuc_core_w) + halo_far_w * (1.0 - 0.60 * nuc_mask_w)
            bg_hi = cv2.resize(cyto_bg_w + halo_w, (rw, rh), interpolation=cv2.INTER_LINEAR)
            total = bg_hi + droplet_buf
            ov_tot = total > 152.0
            if np.any(ov_tot):
                total[ov_tot] = 152.0 + 52.0 * np.tanh((total[ov_tot] - 152.0) / 68.0)
            img_g = np.clip(total, 0.0, 255.0).astype(np.uint8)
            return cv2.cvtColor(img_g, cv2.COLOR_GRAY2BGR)

        droplet_buf *= (1.0 - 0.88 * nuc_core_w)
        halo_near = (0.10 * bloom_scale) * _fast_blur(droplet_buf, max(0.8, 1.45 * rs * bloom_scale))
        halo_far = (0.055 * bloom_scale) * _fast_blur(droplet_buf, max(1.8, 4.6 * rs * bloom_scale))
        halo_far *= (1.0 - 0.60 * nuc_mask_w)
        halo_near *= (1.0 - 0.45 * nuc_core_w)

        total = cyto_bg_w + droplet_buf + halo_near + halo_far
        ov_tot = total > 152.0
        if np.any(ov_tot):
            total[ov_tot] = 152.0 + 52.0 * np.tanh((total[ov_tot] - 152.0) / 68.0)
        img_g = np.clip(total, 0.0, 255.0).astype(np.uint8)
        if img_g.shape != (ih, iw):
            img_g = cv2.resize(img_g, (iw, ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_g, cv2.COLOR_GRAY2BGR)

    # ── Phase-contrast with subtle refractile lipid droplet imprint ───────

    def _render_bf_full(self) -> np.ndarray:
        """Render VoronoiSim organic phase-contrast + subtle refractile LDs.

        Caches the calm hepatocyte monolayer brightfield sheet while cell
        centroids stay within 0.08 world px (and refreshes cytoplasmic
        breathing every ~0.3 sim-sec), splatting dynamic moving lipid droplets
        at working scale on every frame.
        """
        if not hasattr(self, "_ld_cells"):
            return super()._render_bf_full()

        want_ws = self._voronoi_work_scale()
        sim_t = float(getattr(self, "_time", 0.0))
        cur_rend = int(self._renderable.sum()) if hasattr(self, "_renderable") else self.n_cells
        base_cache = getattr(self, "_ld_base_bf_cache", None)
        base_bf_w = None
        if base_cache is not None:
            c_ws, c_bf, c_centers, c_n, c_rend, c_t = base_cache
            if (
                c_ws == want_ws
                and c_n == self.n_cells
                and c_rend == cur_rend
                and len(c_centers) == self.n_cells
                and abs(sim_t - c_t) < 0.30
                and float(np.max(np.abs(self.centers[: self.n_cells] - c_centers))) < 0.08
            ):
                base_bf_w = c_bf
                self._voronoi_last_ws = c_ws

        if base_bf_w is None:
            base_bf_w, ws_bf = self._render_bf_work()
            self._ld_base_bf_cache = (
                ws_bf,
                base_bf_w,
                self.centers[: self.n_cells].copy(),
                self.n_cells,
                cur_rend,
                sim_t,
            )
        else:
            ws_bf = want_ws

        bh, bw = base_bf_w.shape
        ws, _, nuc_mask_w, _ = self._build_cyto_and_nuclear_fields()
        wh, ww = nuc_mask_w.shape
        rs = float(ws)

        # Splat subtle refractile bright-core + delicate dark-ring imprint at work_scale
        bright_acc = np.zeros((wh, ww), dtype=np.float32)
        dark_acc = np.zeros((wh, ww), dtype=np.float32)
        renderable = getattr(self, "_renderable", None)
        n_rend = len(renderable) if renderable is not None else 0

        for cell_idx, cell_droplets in enumerate(self._ld_cells):
            if renderable is not None and cell_idx < n_rend and not renderable[cell_idx]:
                continue
            for ld in cell_droplets:
                r_w = float(ld["r"])
                mat = float(ld.get("maturity", 1.0))
                if r_w < 1.5 or mat <= 0.15:
                    continue
                r_i = max(2, int(round(r_w * rs)))
                b_stamp, d_stamp = _get_refractile_stamp(r_i)
                strength = (0.40 + 0.60 * min(1.0, r_w / 6.0)) * mat
                lx_i = int(round(float(ld["x"]) * rs))
                ly_i = int(round(float(ld["y"]) * rs))
                _splat_stamp(bright_acc, b_stamp, lx_i, ly_i, 19.5 * strength)
                _splat_stamp(dark_acc, d_stamp, lx_i, ly_i, 9.8 * strength)

        for cell_idx, cell_mergers in enumerate(getattr(self, "_ld_mergers", [])):
            if renderable is not None and cell_idx < n_rend and not renderable[cell_idx]:
                continue
            for m in cell_mergers:
                rf_w = float(m["r_final"])
                if rf_w < 1.5:
                    continue
                strength = 0.40 + 0.60 * min(1.0, rf_w / 6.0)
                _splat_merger_refractile(
                    bright_acc,
                    dark_acc,
                    float(m["cx"]) * rs,
                    float(m["cy"]) * rs,
                    float(m["u_x"]),
                    float(m["u_y"]),
                    float(m["d0"]) * rs,
                    float(m["r1"]) * rs,
                    float(m["r2"]) * rs,
                    rf_w * rs,
                    float(m["prog"]),
                    strength,
                )

        cyto_gate = np.float32(1.0) - nuc_mask_w
        delta_w = (np.minimum(bright_acc, np.float32(24.0)) - np.minimum(dark_acc, np.float32(11.5))) * cyto_gate
        if delta_w.shape != (bh, bw):
            delta = cv2.resize(delta_w, (bw, bh), interpolation=cv2.INTER_LINEAR)
        else:
            delta = delta_w

        bf = base_bf_w + delta
        np.clip(bf, 0.0, 255.0, out=bf)
        img_u8 = bf.astype(np.uint8)
        self._draw_wound_debris(img_u8, channel="bf", scale=ws_bf)
        if not self._skip_pipeline:
            img_u8 = self._apply_voronoi_pipeline(
                self._bf_pipeline, img_u8,
                wavelength_nm=0, mode=0,
                scale_ratio=float(ws_bf) / float(self.internal_scale),
            )
        if img_u8.shape[:2] != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
