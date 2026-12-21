"""Fast viewport-space optical renderer for germinating pollen tubes.

Draws authentic hydrated reticulate/echinate golden-amber pollen grains (both
germinating and dormant ungerminated grains), translucent cylindrical undulating
pollen tubes with crisp refractive cell walls, 3D oblique brightfield shading,
apical clear zones, reverse-fountain streaming granular cytoplasm, translucent
vacuoles, callose plugs, Köhler illumination vignette, out-of-focus agar debris,
and tip-focused Ca2+ fluorescence directly into camera viewport pixels.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import (
    make_periodic_tile,
    rgb_to_beer_lambert_absorb,
)


_TILE_WORLD = 128.0       # periodic noise tile period (world px)
_TILE_PX_PER_WORLD = 4.0  # native generation resolution of noise tiles


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Constant-cost pyramid Gaussian blur for float32/uint8 images."""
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


def _make_reticulate_tile(rng: np.random.Generator, n: int = 128,
                          grid_n: int = 10) -> np.ndarray:
    """Periodic Voronoi honeycomb ridge tile (0 = bright lumen, 1 = dark exine ridge)."""
    cell = n / float(grid_n)
    gx, gy = np.meshgrid(np.arange(grid_n), np.arange(grid_n))
    px = (gx.ravel() + rng.uniform(0.16, 0.84, grid_n * grid_n)) * cell
    py = (gy.ravel() + rng.uniform(0.16, 0.84, grid_n * grid_n)) * cell

    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d1 = np.full((n, n), 1e9, dtype=np.float32)
    d2 = np.full((n, n), 1e9, dtype=np.float32)
    half_n = np.float32(n * 0.5)
    fn = np.float32(n)

    for sx, sy in zip(px.astype(np.float32), py.astype(np.float32)):
        dx = np.abs(xx - sx)
        dx = np.where(dx > half_n, fn - dx, dx)
        dy = np.abs(yy - sy)
        dy = np.where(dy > half_n, fn - dy, dy)
        dist = np.sqrt(dx * dx + dy * dy)
        closer = dist < d1
        d2 = np.where(closer, d1, np.minimum(d2, dist))
        d1 = np.where(closer, dist, d1)

    edge = d2 - d1
    ridge = np.exp(-np.square(edge / (cell * 0.16))).astype(np.float32)
    return cv2.GaussianBlur(ridge, (0, 0), 0.75)


def _decimate_path(pts: np.ndarray, s_arr: np.ndarray,
                   min_step: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Keep smoothly spaced centerline vertices plus exact start and tip."""
    n = len(pts)
    if n <= 4:
        return pts, s_arr
    total_s = float(s_arr[-1])
    keep = [0]
    last_s = float(s_arr[0])
    apical_cutoff = total_s - 20.0
    for idx in range(1, n - 1):
        sv = float(s_arr[idx])
        step = 1.2 if sv >= apical_cutoff else min_step
        if sv - last_s >= step:
            keep.append(idx)
            last_s = sv
    if keep[-1] != n - 1:
        keep.append(n - 1)
    idx_arr = np.asarray(keep, dtype=np.int32)
    return pts[idx_arr], s_arr[idx_arr]


_ARC_ANG = np.linspace(0.0, np.pi, 11, dtype=np.float32)
_ARC_COS = np.cos(_ARC_ANG)[:, None]
_ARC_SIN = np.sin(_ARC_ANG)[:, None]
_MEN_ANG = np.linspace(0.0, np.pi, 7, dtype=np.float32)
_MEN_COS = np.cos(_MEN_ANG)[:, None]
_MEN_SIN = np.sin(_MEN_ANG)[:, None]


def _tube_polygons(
    pts_vp: np.ndarray,
    s_world: np.ndarray,
    radius_vp: float,
    phase: float,
    clear_zone_world: float,
):
    """Build smooth cylindrical wall, inner highlight, and shank-granule polygons.

    Returns ``(outer_poly, mid_poly, core_poly, shank_poly, tip_info)``.
    """
    m = len(pts_vp)
    if m < 2:
        return None

    d = np.diff(pts_vp, axis=0)
    seg_len = np.hypot(d[:, 0], d[:, 1])
    valid = seg_len > 1e-5
    if not valid.any():
        return None
    u = np.zeros_like(d)
    u[valid] = d[valid] / seg_len[valid, None]
    if not valid.all():
        for k in range(1, len(u)):
            if not valid[k]:
                u[k] = u[k - 1]
        for k in range(len(u) - 2, -1, -1):
            if not valid[k]:
                u[k] = u[k + 1]

    tang = np.empty_like(pts_vp)
    tang[0] = u[0]
    tang[-1] = u[-1]
    if m > 2:
        avg = u[:-1] + u[1:]
        alen = np.hypot(avg[:, 0], avg[:, 1])
        ok = alen > 1e-5
        tang[1:-1] = np.where(ok[:, None], avg / np.maximum(alen, 1e-5)[:, None], u[1:])

    norm = np.stack([-tang[:, 1], tang[:, 0]], axis=-1)

    total_s = float(s_world[-1])
    s_from_tip = total_s - s_world
    apical_smooth = np.clip(s_from_tip / max(8.0, clear_zone_world), 0.0, 1.0)
    undul = 1.0 + apical_smooth * (
        0.058 * np.sin(0.15 * s_world + phase)
        + 0.028 * np.cos(0.34 * s_world - 0.5 * phase)
    )
    # Slight basal flare where tube emerges from pollen grain aperture
    prox_flare = 1.0 + 0.14 * np.exp(-s_world / 12.0)
    # Very gentle apical taper at the rounded dome tip
    tip_taper = 1.0 - 0.08 * np.exp(-s_from_tip / 10.0)
    r_vert = (radius_vp * undul * prox_flare * tip_taper)[:, None]

    tip = pts_vp[-1]
    t_tip = tang[-1]
    n_tip = norm[-1]
    r_tip = float(r_vert[-1, 0])
    cap_unit = _ARC_COS * n_tip + _ARC_SIN * t_tip

    def _build_poly(frac: float) -> np.ndarray:
        rf = r_vert * frac
        left = pts_vp + norm * rf
        right = (pts_vp - norm * rf)[::-1]
        cap = tip + (r_tip * frac) * cap_unit[1:-1]
        return np.rint(np.vstack([left, cap, right])).astype(np.int32)

    outer_poly = _build_poly(1.0)
    mid_poly = _build_poly(0.74)
    core_poly = _build_poly(0.42)

    # Granular cytoplasmic shank polygon (stops cleanly behind apical clear-zone)
    shank_poly = None
    if total_s > clear_zone_world + 2.0:
        cut_s = total_s - clear_zone_world
        idx = int(np.searchsorted(s_world, cut_s))
        idx = max(1, min(idx, m - 1))
        s0, s1 = float(s_world[idx - 1]), float(s_world[idx])
        alpha = float(np.clip((cut_s - s0) / max(s1 - s0, 1e-6), 0.0, 1.0))
        p_cut = (1.0 - alpha) * pts_vp[idx - 1] + alpha * pts_vp[idx]
        n_cut = (1.0 - alpha) * norm[idx - 1] + alpha * norm[idx]
        nlen = float(np.hypot(n_cut[0], n_cut[1]))
        if nlen > 1e-5:
            n_cut = n_cut / nlen
        t_cut = np.array([n_cut[1], -n_cut[0]], dtype=np.float32)
        r_cut = float((1.0 - alpha) * r_vert[idx - 1, 0] + alpha * r_vert[idx, 0]) * 0.78

        p_sub = np.vstack([pts_vp[:idx], p_cut[None, :]])
        n_sub = np.vstack([norm[:idx], n_cut[None, :]])
        r_sub = np.vstack([r_vert[:idx] * 0.78, [[r_cut]]])

        men_pts = (
            p_cut
            + r_cut * _MEN_COS * n_cut
            + (0.28 * r_cut) * _MEN_SIN * t_cut
        )
        left_s = p_sub + n_sub * r_sub
        right_s = (p_sub - n_sub * r_sub)[::-1]
        shank_poly = np.rint(np.vstack([left_s, men_pts[1:-1], right_s])).astype(np.int32)

    return outer_poly, mid_poly, core_poly, shank_poly, (tip, t_tip, n_tip, r_tip)


def _dic_shear(field: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """Nomarski / oblique directional OPL derivative (upper-left illumination)."""
    gx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
    return np.float32(0.70710678 * gain) * (gx + gy)


def _eval_along_path(pts_vp: np.ndarray, s_world: np.ndarray, s_query: float):
    """Interpolate (point_vp, tangent, normal) at arc-length ``s_query``."""
    m = len(pts_vp)
    if m < 2 or s_query <= s_world[0] or s_query >= s_world[-1]:
        return None
    idx = int(np.searchsorted(s_world, s_query))
    idx = max(1, min(idx, m - 1))
    s0, s1 = float(s_world[idx - 1]), float(s_world[idx])
    alpha = float(np.clip((s_query - s0) / max(s1 - s0, 1e-6), 0.0, 1.0))
    p = (1.0 - alpha) * pts_vp[idx - 1] + alpha * pts_vp[idx]
    d = pts_vp[idx] - pts_vp[idx - 1]
    dlen = float(np.hypot(d[0], d[1]))
    if dlen < 1e-5:
        return None
    t = d / dlen
    n = np.array([-t[1], t[0]], dtype=np.float32)
    return p, t, n


class PollenTubeRenderer:
    """Viewport-space photorealistic oblique/DIC brightfield and Ca2+ fluorescence renderer."""

    # Clean neutral-warm DIC / oblique brightfield medium palette (RGB)
    AGAR_RGB = np.array([170.0, 169.0, 166.0], dtype=np.float32)

    FLUO_BG = 3.2
    GLOW_GAIN = 0.22
    GLOW_WORLD = 6.8

    def __init__(self, world_w: int, world_h: int, seed: int = 42):
        rng = np.random.default_rng(seed + 1337)
        n = int(_TILE_WORLD * _TILE_PX_PER_WORLD)  # 512x512 tile

        self._fine_base = make_periodic_tile(n, 0.44 * _TILE_PX_PER_WORLD, rng=rng)
        self._med_base = make_periodic_tile(n, 1.15 * _TILE_PX_PER_WORLD, rng=rng)
        self._bg_base = make_periodic_tile(n, 15.0 * _TILE_PX_PER_WORLD, rng=rng)
        # Reticulate honeycomb exine mesh tile (128x128 periodic Voronoi ridges)
        self._retic_base = _make_reticulate_tile(rng, n=128, grid_n=11)

        # Pre-tiled wrap-around caches: keyed by (scale, h, w)
        self._fine_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._med_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._bg_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._retic_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        # Precomputed composite cytoplasmic tiles
        self._cyto_bf_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._cyto_rev_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._ves_ca_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}

        # Static agar micro-debris: crisp specks + soft out-of-focus bokeh dots
        n_crisp = max(45, int(52 * (world_w / 512.0) ** 2))
        n_crisp = min(n_crisp, 180)
        self._debris_crisp = np.column_stack([
            rng.uniform(10.0, world_w - 10.0, n_crisp),
            rng.uniform(10.0, world_h - 10.0, n_crisp),
            rng.uniform(0.55, 1.45, n_crisp),
            rng.uniform(0.28, 0.82, n_crisp),
        ]).astype(np.float32)

        n_bokeh = max(14, int(18 * (world_w / 512.0) ** 2))
        n_bokeh = min(n_bokeh, 64)
        self._debris_bokeh = np.column_stack([
            rng.uniform(14.0, world_w - 14.0, n_bokeh),
            rng.uniform(14.0, world_h - 14.0, n_bokeh),
            rng.uniform(1.8, 4.2, n_bokeh),
            rng.uniform(0.18, 0.45, n_bokeh),
        ]).astype(np.float32)

        # Cached off-center Köhler illumination gradient per viewport shape
        self._illum_cache: dict[tuple[int, int], np.ndarray] = {}
        self._illum_center = (
            float(rng.uniform(-0.14, 0.18)),
            float(rng.uniform(-0.14, 0.14)),
        )

        # Cached static viewport layers (agar + debris + static pollen grains)
        self._static_bf_cache: tuple | None = None
        self._static_ca_cache: tuple | None = None
        self._static_opt_cache: tuple | None = None

        # Deterministic per-tube streaming organelle/vesicle templates (reverse-fountain)
        # Stored as normalized (u_s in [0,1], r_frac in [-0.76,0.76], radius_w, amp, speed_mul)
        self._granule_rng_seed = seed + 7717
        self._granule_bank: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        # Cached hot pixels per viewport shape
        self._hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._hot_seed = seed + 9901

    def _get_granule_bank(self, tube_idx: int):
        """Deterministic bank of refractive cytoplasmic vesicles/amyloplasts per tube."""
        entry = self._granule_bank.get(tube_idx)
        if entry is None:
            rng = np.random.default_rng(self._granule_rng_seed + tube_idx * 131)
            # 160 slots across a 520-world-px tube (~1 organelle per 3.2 world px)
            n_g = 160
            s0 = rng.uniform(0.0, 520.0, n_g).astype(np.float32)
            # Biased slightly toward cortical lanes (reverse-fountain) + core return lane
            r_frac = rng.uniform(-0.72, 0.72, n_g).astype(np.float32)
            rad_w = rng.uniform(0.38, 0.92, n_g).astype(np.float32)
            # Occasional slightly larger refractive amyloplasts / lipid droplets
            big = rng.random(n_g) < 0.16
            rad_w[big] = rng.uniform(0.95, 1.45, int(big.sum())).astype(np.float32)
            amp = rng.uniform(0.55, 1.0, n_g).astype(np.float32)
            # Cortical (|r|>0.34) stream forward (+), core (|r|<=0.34) return backward (-)
            spd = np.where(
                np.abs(r_frac) > 0.34,
                rng.uniform(0.95, 1.55, n_g),
                -rng.uniform(0.65, 1.15, n_g),
            ).astype(np.float32)
            entry = (s0, r_frac, rad_w, amp, spd)
            self._granule_bank[tube_idx] = entry
        return entry

    def _render_streaming_granules_opl(
        self,
        sim,
        tubes,
        off: np.ndarray,
        rh: int,
        rw: int,
        scale: float,
    ) -> np.ndarray:
        """Stamp discrete refractive organelles streaming in reverse-fountain trajectories."""
        buf = np.zeros((rh, rw), dtype=np.uint8)
        t_now = float(sim._time)
        ox_i, oy_i = float(off[0]), float(off[1])
        has_any = False

        for i, pts_d, s_d, r_vp, cz_w, _ in tubes:
            total_s = float(s_d[-1])
            s_min = 10.0
            s_max = total_s - cz_w - 1.2
            span = s_max - s_min
            if span < 6.0 or len(pts_d) < 2:
                continue

            s0, r_frac, rad_w, amp, spd = self._get_granule_bank(i)
            # Only keep slots that fall within the tube's current streaming span
            s_cur = s_min + np.mod(s0 + spd * (t_now * 1.15), span)
            # Smoothly cap granule count proportional to tube length (dense near sub-apex!)
            n_active = min(len(s0), max(12, int(span * 0.48)))
            s_cur = s_cur[:n_active]
            rf = r_frac[:n_active]
            rw_a = rad_w[:n_active]
            am = amp[:n_active]

            # Sub-apical enrichment: vesicles pack densely 0..55 px behind clear zone,
            # sparser in older vacuolated shank
            dist_behind = np.maximum(s_max - s_cur, 0.0)
            # Taper smoothly at meniscus & grain base so granules never pop in/out
            edge_fade = np.clip(dist_behind / 5.5, 0.0, 1.0) * np.clip((s_cur - s_min) / 8.0, 0.0, 1.0)
            shank_keep = np.where(dist_behind < 65.0, 1.0, 0.55 + 0.45 * np.exp(-(dist_behind - 65.0) / 85.0))

            idx = np.clip(np.searchsorted(s_d, s_cur), 1, len(s_d) - 1)
            sa = s_d[idx - 1]
            sb = s_d[idx]
            alpha = np.clip((s_cur - sa) / np.maximum(sb - sa, 1e-5), 0.0, 1.0)
            p = (1.0 - alpha[:, None]) * pts_d[idx - 1] + alpha[:, None] * pts_d[idx]
            d = pts_d[idx] - pts_d[idx - 1]
            dlen = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-5)
            t_vec = d / dlen[:, None]
            n_vec = np.stack([-t_vec[:, 1], t_vec[:, 0]], axis=-1)

            # Slight radial pinch right near the meniscus where flow turns inward
            turn_pinch = 0.55 + 0.45 * np.clip(dist_behind / 14.0, 0.0, 1.0)
            pos = p + n_vec * (rf[:, None] * (r_vp * 0.72) * turn_pinch[:, None])
            px = pos[:, 0] - ox_i
            py = pos[:, 1] - oy_i
            val = am * edge_fade * shank_keep * 235.0
            rad_px = np.maximum(0.65, rw_a * scale * 0.78)

            vis = (px >= -3) & (px < rw + 3) & (py >= -3) & (py < rh + 3) & (val > 18.0)
            if not np.any(vis):
                continue
            has_any = True
            for xk, yk, rk, vk in zip(px[vis], py[vis], rad_px[vis], val[vis]):
                cv2.circle(
                    buf,
                    (int(round(xk * 4.0)), int(round(yk * 4.0))),
                    max(2, int(round(rk * 4.0))),
                    int(min(255, vk)),
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )

        if not has_any:
            return np.zeros((rh, rw), dtype=np.float32)
        return fast_blur(buf, max(0.28, 0.34 * scale)).astype(np.float32) * (1.0 / 255.0)

    def _get_tiled(self, base: np.ndarray, cache: dict,
                   scale: float, h: int, w: int,
                   tile_world: float = _TILE_WORLD,
                   normalize_std: bool = True) -> tuple[int, np.ndarray]:
        key = (round(scale, 4), h, w)
        entry = cache.get(key)
        if entry is None:
            n = max(16, int(round(tile_world * scale)))
            interp = cv2.INTER_AREA if n < base.shape[0] else cv2.INTER_LINEAR
            tile = cv2.resize(base, (n, n), interpolation=interp).astype(np.float32)
            if normalize_std:
                std = float(tile.std())
                if std > 1e-4:
                    tile *= min(1.80, 1.0 / max(std, 0.48))
            ry = (h + n - 1) // n + 1
            rx = (w + n - 1) // n + 1
            tiled = np.ascontiguousarray(np.tile(tile, (ry, rx)))
            entry = (n, tiled)
            cache[key] = entry
        return entry

    def _get_cyto_tiles(self, scale: float, h: int, w: int):
        """Precomputed brightfield streaming granule tiles and calcium vesicle tile."""
        key = (round(scale, 4), h, w)
        bf_entry = self._cyto_bf_cache.get(key)
        rev_entry = self._cyto_rev_cache.get(key)
        ca_entry = self._ves_ca_cache.get(key)
        if bf_entry is None or rev_entry is None or ca_entry is None:
            n, fine_t = self._get_tiled(self._fine_base, self._fine_cache, scale, h, w)
            _, med_t = self._get_tiled(self._med_base, self._med_cache, scale, h, w)
            fine_s = fine_t[:n, :n]
            med_shift = np.roll(med_t[:n, :n], shift=17, axis=0)
            fine_rev = np.roll(np.roll(fine_s, shift=29, axis=0), shift=41, axis=1)

            # Fine refractive cytoplasmic granules (delicate micro-stippling)
            g_fwd = 0.74 * fine_s + 0.26 * med_shift
            bf_fwd = (
                -28.0 * np.clip(g_fwd - 0.30, 0.0, None)
                + 22.0 * np.clip(-g_fwd - 0.40, 0.0, None)
                - 4.5 * med_shift
            ).astype(np.float32)

            bf_rev = (
                -18.0 * np.clip(fine_rev - 0.45, 0.0, None)
                + 16.0 * np.clip(-fine_rev - 0.50, 0.0, None)
            ).astype(np.float32)

            ca_ves = np.clip(1.0 + 0.24 * fine_s + 0.16 * med_shift, 0.45, 1.65).astype(np.float32)

            ry = (h + n - 1) // n + 1
            rx = (w + n - 1) // n + 1
            bf_entry = (n, np.ascontiguousarray(np.tile(bf_fwd, (ry, rx))))
            rev_entry = (n, np.ascontiguousarray(np.tile(bf_rev, (ry, rx))))
            ca_entry = (n, np.ascontiguousarray(np.tile(ca_ves, (ry, rx))))
            self._cyto_bf_cache[key] = bf_entry
            self._cyto_rev_cache[key] = rev_entry
            self._ves_ca_cache[key] = ca_entry
        return bf_entry, rev_entry, ca_entry

    @staticmethod
    def _slice_tile(entry: tuple[int, np.ndarray], h: int, w: int,
                    ox_px: int, oy_px: int) -> np.ndarray:
        n, tiled = entry
        ox = ox_px % n
        oy = oy_px % n
        return tiled[oy : oy + h, ox : ox + w]

    def _illum_field(self, shape: tuple[int, int]) -> np.ndarray:
        """Realistic uneven Köhler brightfield illumination vignette."""
        field = self._illum_cache.get(shape)
        if field is None:
            h, w = shape
            cx, cy = self._illum_center
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.5) / (w * 0.5) - cx
            ny = (yy - h * 0.5) / (h * 0.5) - cy
            r2 = nx * nx + ny * ny
            # Smooth Köhler condenser rolloff: subtle bright center, gentle corner falloff
            field = np.clip(
                1.03 - 0.095 * r2 - 0.018 * (r2 * r2) + 0.022 * nx - 0.016 * ny,
                0.78, 1.06,
            ).astype(np.float32)
            self._illum_cache[shape] = field
        return field

    def get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        hp = self._hot_cache.get(shape)
        if hp is None:
            rng = np.random.default_rng(self._hot_seed + shape[0])
            n = max(1, int(1.2e-4 * shape[0] * shape[1]))
            idx = rng.choice(shape[0] * shape[1], n, replace=False)
            amp = rng.uniform(14.0, 38.0, n).astype(np.float32)
            hp = (idx, amp)
            self._hot_cache[shape] = hp
        return hp

    def _all_grains(self, sim, origin: tuple[float, float],
                    scale: float, h: int, w: int):
        """Collect all visible germinating + dormant ungerminated pollen grains."""
        ox, oy = origin
        grains = []

        def _append_grain(gx_w, gy_w, rx_w, ry_w, ang, cx_arr, cy_arr, tone,
                          has_colpus, spiky, expr, is_germ):
            gx = (float(gx_w) - ox) * scale
            gy = (float(gy_w) - oy) * scale
            rad_max = float(rx_w) * scale * 1.35 + 8.0 * scale
            if gx < -rad_max or gx > w + rad_max or gy < -rad_max or gy > h + rad_max:
                return
            lx = cx_arr * scale
            ly = cy_arr * scale
            outer = np.rint(np.column_stack([gx + lx, gy + ly])).astype(np.int32)
            inner = np.rint(np.column_stack([gx + lx * 0.78, gy + ly * 0.78])).astype(np.int32)
            core = np.rint(np.column_stack([gx + lx * 0.48, gy + ly * 0.48])).astype(np.int32)
            grains.append((
                gx, gy, float(rx_w) * scale, float(ry_w) * scale, float(ang),
                outer, inner, core, float(tone), bool(has_colpus), bool(spiky),
                float(expr), is_germ,
            ))

        for i in range(sim.n_tubes):
            _append_grain(
                sim._grain_x[i], sim._grain_y[i],
                sim._grain_rx[i], sim._grain_ry[i], sim._grain_angle[i],
                sim._grain_contour_x[i], sim._grain_contour_y[i],
                sim._grain_tone[i], sim._grain_has_colpus[i], sim._grain_spiky[i],
                sim._expr[i], True,
            )

        n_u = len(getattr(sim, "_ungerm_x", ()))
        for j in range(n_u):
            _append_grain(
                sim._ungerm_x[j], sim._ungerm_y[j],
                sim._ungerm_rx[j], sim._ungerm_ry[j], sim._ungerm_angle[j],
                sim._ungerm_cx[j], sim._ungerm_cy[j],
                sim._ungerm_tone[j], sim._ungerm_has_colpus[j], sim._ungerm_spiky[j],
                0.72, False,
            )
        return grains

    def _get_static_bf(self, sim, origin: tuple[float, float],
                       scale: float, shape: tuple[int, int]):
        """Cached static agar background, debris bokeh, and RGB reticulate pollen grains."""
        key = (round(origin[0], 3), round(origin[1], 3), round(scale, 4), shape)
        cached = self._static_bf_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        h, w = shape
        ox, oy = origin
        f32 = np.float32
        ox_px = int(round(ox * scale))
        oy_px = int(round(oy * scale))

        bg_entry = self._get_tiled(self._bg_base, self._bg_cache, scale, h, w)
        med_entry = self._get_tiled(self._med_base, self._med_cache, scale, h, w)
        fine_entry = self._get_tiled(self._fine_base, self._fine_cache, scale, h, w)
        retic_entry = self._get_tiled(
            self._retic_base, self._retic_cache, scale, h, w,
            tile_world=58.0, normalize_std=False,
        )

        bg_mottle = self._slice_tile(bg_entry, h, w, ox_px, oy_px)
        med_mottle = self._slice_tile(med_entry, h, w, ox_px + 13, oy_px + 29)
        bg_delta = (1.6 * bg_mottle + 0.45 * med_mottle).astype(f32)
        bg_rgb = np.empty((h, w, 3), dtype=f32)
        bg_rgb[:, :, 0] = self.AGAR_RGB[0] + bg_delta
        bg_rgb[:, :, 1] = self.AGAR_RGB[1] + bg_delta * 0.99
        bg_rgb[:, :, 2] = self.AGAR_RGB[2] + bg_delta * 0.97

        # Soft out-of-focus background medium bokeh & tiny DIC refractive micro-specks
        bokeh = np.zeros((h, w), dtype=np.uint8)
        for dx, dy, dr, ddark in self._debris_bokeh[: max(6, len(self._debris_bokeh) // 2)]:
            px = (float(dx) - ox) * scale
            py = (float(dy) - oy) * scale
            rp = float(dr) * scale
            if -rp - 4 < px < w + rp + 4 and -rp - 4 < py < h + rp + 4 and rp >= 0.8:
                cv2.circle(
                    bokeh,
                    (int(round(px * 4)), int(round(py * 4))),
                    max(1, int(round(rp * 4))),
                    int(round(255 * float(ddark))),
                    -1, lineType=cv2.LINE_AA, shift=2,
                )
        if bokeh.any():
            b_f = fast_blur(bokeh, max(2.2, 3.0 * scale)).astype(f32) * (1.0 / 255.0)
            b_dic = _dic_shear(b_f, gain=42.0)
            bg_rgb += (b_dic - 7.5 * b_f)[:, :, None]

        dbr = np.zeros((h, w), dtype=np.uint8)
        for dx, dy, dr, ddark in self._debris_crisp[: max(18, len(self._debris_crisp) // 2)]:
            px = (float(dx) - ox) * scale
            py = (float(dy) - oy) * scale
            rp = float(dr) * scale
            if -rp - 2 < px < w + rp + 2 and -rp - 2 < py < h + rp + 2 and rp >= 0.4:
                cv2.circle(
                    dbr,
                    (int(round(px * 4)), int(round(py * 4))),
                    max(1, int(round(rp * 4))),
                    int(round(255 * float(ddark))),
                    -1, lineType=cv2.LINE_AA, shift=2,
                )
        if dbr.any():
            d_f = fast_blur(dbr, max(0.55, 0.65 * scale)).astype(f32) * (1.0 / 255.0)
            d_dic = _dic_shear(d_f, gain=38.0)
            bg_rgb += (d_dic - 6.0 * d_f)[:, :, None]

        # Static sculpted translucent refractive pollen grains (authentic DIC/oblique BF)
        grains = self._all_grains(sim, origin, scale, h, w)
        if grains:
            g_outer = [g[5] for g in grains]
            g_inner = [g[6] for g in grains]
            g_core = [g[7] for g in grains]

            g_mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_mask_u8, g_outer, 255, lineType=cv2.LINE_AA)
            g_mask = fast_blur(g_mask_u8, max(0.45, 0.50 * scale)).astype(f32) * (1.0 / 255.0)

            g_inner_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_inner_u8, g_inner, 255, lineType=cv2.LINE_AA)
            g_inner_mask = fast_blur(g_inner_u8, max(0.65, 0.75 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            # Optical-section translucent outer exine ring (baculate/reticulate glassy halo)
            exine_ring = np.clip(g_mask - g_inner_mask, 0.0, 1.0)

            # Delicate radial optical baculae/spines along the translucent exine border
            spine_u8 = np.zeros((h, w), dtype=np.uint8)
            spine_w = max(1, int(round(0.85 * scale)))
            for gx, gy, rx_v, ry_v, ang, _, _, _, _, _, spiky, _, _ in grains:
                n_sp = 34 if spiky else 26
                sp_len = max(1.6, (2.5 if spiky else 1.5) * scale)
                ca, sa = np.cos(ang), np.sin(ang)
                thetas = np.linspace(0.0, 2.0 * np.pi, n_sp, endpoint=False)
                for th in thetas:
                    ct, st = np.cos(th), np.sin(th)
                    lx0, ly0 = rx_v * 0.78 * ct, ry_v * 0.78 * st
                    nx_l = ct / max(rx_v, 1.0)
                    ny_l = st / max(ry_v, 1.0)
                    nl = float(np.hypot(nx_l, ny_l)) + 1e-6
                    lx1 = rx_v * 0.96 * ct + sp_len * (nx_l / nl)
                    ly1 = ry_v * 0.96 * st + sp_len * (ny_l / nl)
                    p0 = (int(round(gx + ca * lx0 - sa * ly0)),
                          int(round(gy + sa * lx0 + ca * ly0)))
                    p1 = (int(round(gx + ca * lx1 - sa * ly1)),
                          int(round(gy + sa * lx1 + ca * ly1)))
                    cv2.line(spine_u8, p0, p1, 225, spine_w, lineType=cv2.LINE_AA)
            spine_f = fast_blur(spine_u8, max(0.42, 0.50 * scale)).astype(f32) * (1.0 / 255.0)

            # Smooth 3D prolate dome optical path heightfield
            g_dome_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_dome_u8, g_outer, 92, lineType=cv2.LINE_AA)
            cv2.fillPoly(g_dome_u8, g_inner, 195, lineType=cv2.LINE_AA)
            cv2.fillPoly(g_dome_u8, g_core, 255, lineType=cv2.LINE_AA)
            g_dome = fast_blur(g_dome_u8, max(2.2, 3.0 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            # Delicate colpus furrow optical groove + interior granular stippling
            tone_map = np.ones((h, w), dtype=f32)
            colpus_opl = np.zeros((h, w), dtype=np.uint8)
            for gx, gy, rx_v, ry_v, ang, outer_p, _, _, tone, has_colp, _, _, _ in grains:
                cv2.fillPoly(tone_map, [outer_p], float(tone), lineType=cv2.LINE_AA)
                if has_colp and rx_v > 5.0:
                    ca, sa = np.cos(ang), np.sin(ang)
                    d0 = rx_v * 0.62
                    off_n = max(1.0, ry_v * 0.14)
                    p_a = (int(round(gx - ca * d0)), int(round(gy - sa * d0)))
                    p_b = (int(round(gx + ca * d0)), int(round(gy + sa * d0)))
                    cv2.line(colpus_opl, p_a, p_b, 200, max(1, int(round(off_n * 1.4))),
                             lineType=cv2.LINE_AA)
            colp_f = fast_blur(colpus_opl, max(0.9, 1.1 * scale)).astype(f32) * (1.0 / 255.0) * g_inner_mask

            # Reticulate exine surface texture & fine interior cytoplasmic micro-granules
            retic = self._slice_tile(retic_entry, h, w, ox_px + 23, oy_px + 41)
            ex_fine = self._slice_tile(fine_entry, h, w, ox_px + 19, oy_px + 53)
            ex_med = self._slice_tile(med_entry, h, w, ox_px + 47, oy_px + 17)

            # Unified physical OPL heightfield for the pollen grain -> true crisp DIC relief!
            g_opl = (
                0.76 * g_dome
                + 0.36 * exine_ring
                + 0.30 * spine_f * (0.30 + 0.70 * np.clip(1.0 - g_inner_mask, 0.0, 1.0))
                + 0.24 * retic * (0.35 + 0.65 * exine_ring) * g_mask
                + 0.16 * ex_fine * g_inner_mask
                + 0.08 * ex_med * g_inner_mask
                - 0.20 * colp_f
            ).astype(f32)

            # Directional Nomarski / oblique relief (bright upper-left, dark lower-right; NO black ink outlines!)
            g_dic = _dic_shear(g_opl, gain=215.0)
            # Soft optical-section refraction ring (delicate bright inner Becke sheen + faint outer dispersion)
            g_soft_out = fast_blur(g_mask_u8, max(2.0, 2.6 * scale)).astype(f32) * (1.0 / 255.0)
            outer_disp = np.clip(g_soft_out - g_mask, 0.0, 1.0)
            # Fine double-wall exine optical boundary (inner intine refraction line)
            inner_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(inner_rim_u8, g_inner, True, 255, max(1, int(round(0.95 * scale))), lineType=cv2.LINE_AA)
            inner_rim_f = fast_blur(inner_rim_u8, max(0.45, 0.55 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            # Translucent hydrated pollen luminance: slightly deeper glassy body + crisp refractive DIC rim
            base_luma = (
                148.0
                + 11.0 * g_dome
                - 24.0 * exine_ring
                - 18.0 * inner_rim_f
                - 16.0 * retic * (0.35 + 0.65 * exine_ring) * g_mask
                + g_dic
            ) * (0.94 + 0.06 * tone_map)

            # Subtle natural sporopollenin golden-olive translucency (strongest in exine ring)
            amber = (0.32 * g_mask + 0.68 * exine_ring + 0.35 * spine_f) * (0.90 + 0.12 * tone_map)
            g_rgb = np.empty((h, w, 3), dtype=f32)
            g_rgb[:, :, 0] = np.clip(base_luma + 4.5 * amber, 20.0, 248.0)
            g_rgb[:, :, 1] = np.clip(base_luma + 1.8 * amber, 20.0, 246.0)
            g_rgb[:, :, 2] = np.clip(base_luma - 10.5 * amber, 18.0, 242.0)

            # Soft translucent optical alpha
            alpha = np.clip(g_mask * 0.92 + 0.64 * spine_f * (1.0 - g_inner_mask), 0.0, 0.97).astype(f32)
            fg_rgb = g_rgb * alpha[:, :, None]
            inv_alpha = (1.0 - alpha).astype(f32)
            bg_mod = (_dic_shear(g_soft_out, gain=52.0) - 9.0 * outer_disp).astype(f32)
            g_data = (inv_alpha, fg_rgb, bg_mod)
        else:
            g_data = None

        payload = (bg_rgb, g_data)
        self._static_bf_cache = (key, payload)
        return payload

    def _get_static_ca(self, sim, origin: tuple[float, float],
                       scale: float, shape: tuple[int, int]):
        """Cached static pollen grain attenuation & soft diffuse sporopollenin autofluorescence."""
        key = (round(origin[0], 3), round(origin[1], 3), round(scale, 4), shape)
        cached = self._static_ca_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        h, w = shape
        ox, oy = origin
        f32 = np.float32
        ox_px = int(round(ox * scale))
        oy_px = int(round(oy * scale))

        grains = self._all_grains(sim, origin, scale, h, w)
        if not grains:
            payload = (None, None)
        else:
            g_outer = [g[5] for g in grains]
            g_inner = [g[6] for g in grains]
            g_mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_mask_u8, g_outer, 255, lineType=cv2.LINE_AA)
            g_mask = fast_blur(g_mask_u8, max(0.8, 1.0 * scale)).astype(f32) * (1.0 / 255.0)
            g_atten = (1.0 - 0.72 * g_mask).astype(f32)

            # Soft 3D diffuse exine autofluorescence (slightly brighter optical-section limb,
            # NO hollow wireframe outline!)
            g_inner_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_inner_u8, g_inner, 255, lineType=cv2.LINE_AA)
            g_in = fast_blur(g_inner_u8, max(1.6, 2.0 * scale)).astype(f32) * (1.0 / 255.0)
            limb = np.clip(g_mask - 0.55 * g_in, 0.0, 1.0)
            ex_soft = fast_blur(0.45 * g_mask + 0.85 * limb, max(1.4, 1.8 * scale))

            fine_entry = self._get_tiled(self._fine_base, self._fine_cache, scale, h, w)
            ex_tex = self._slice_tile(fine_entry, h, w, ox_px + 19, oy_px + 53)
            ex_auto = (9.5 * ex_soft * (1.0 + 0.14 * ex_tex)).astype(f32)
            payload = (g_atten, ex_auto)

        self._static_ca_cache = (key, payload)
        return payload

    def _visible_tubes(self, sim, origin: tuple[float, float],
                       scale: float, h: int, w: int):
        ox, oy = origin
        tubes = []
        pad = 24.0 * scale
        min_step = max(1.8, 2.8 / max(scale, 1.0))
        alpha_arr = getattr(sim, "_tube_alpha", None)
        for i in range(sim.n_tubes):
            if alpha_arr is not None and float(alpha_arr[i]) <= 0.02:
                continue
            path = sim._paths[i]
            if len(path) < 2:
                continue
            pts_w = np.asarray(path, dtype=np.float32)
            s_w = np.asarray(sim._path_s[i], dtype=np.float32)
            pts_vp = (pts_w - np.array([ox, oy], dtype=np.float32)) * np.float32(scale)

            if (pts_vp[:, 0].max() < -pad or pts_vp[:, 0].min() > w + pad
                    or pts_vp[:, 1].max() < -pad or pts_vp[:, 1].min() > h + pad):
                continue

            pts_d, s_d = _decimate_path(pts_vp, s_w, min_step=min_step)
            r_world = 0.5 * float(sim._tube_widths[i])
            r_vp = max(1.4, r_world * scale)
            clear_zone_world = max(7.5, 1.55 * float(sim._tube_widths[i]))
            geom = _tube_polygons(
                pts_d, s_d, r_vp, float(sim._wall_phase[i]), clear_zone_world
            )
            if geom is None:
                continue
            tubes.append((i, pts_d, s_d, r_vp, clear_zone_world, geom))
        return tubes

    # ──────────────────────────────────────────────────────────
    # Mode 0: True-RGB Brightfield (Hydrated Pollen on Agar)
    # ──────────────────────────────────────────────────────────

    def render_brightfield(self, sim, origin: tuple[float, float],
                           scale: float, shape: tuple[int, int]) -> np.ndarray:
        h, w = shape
        ox, oy = origin
        f32 = np.float32

        bg_rgb, g_data = self._get_static_bf(sim, origin, scale, shape)
        rgb = bg_rgb.copy()

        tubes = self._visible_tubes(sim, origin, scale, h, w)
        if tubes:
            cyto_fwd_entry, cyto_rev_entry, _ = self._get_cyto_tiles(scale, h, w)
            ox_px = int(round(ox * scale))
            oy_px = int(round(oy * scale))

            outer_polys = []
            mid_polys = []
            core_polys = []
            shank_polys = []
            for _, _, _, _, _, (op, mp, cp, sp, _) in tubes:
                outer_polys.append(op)
                mid_polys.append(mp)
                core_polys.append(cp)
                if sp is not None:
                    shank_polys.append(sp)

            all_x_min = min(int(p[:, 0].min()) for p in outer_polys)
            all_x_max = max(int(p[:, 0].max()) for p in outer_polys)
            all_y_min = min(int(p[:, 1].min()) for p in outer_polys)
            all_y_max = max(int(p[:, 1].max()) for p in outer_polys)
            pad_px = max(8, int(np.ceil(5.0 * scale)))
            rx0 = max(0, all_x_min - pad_px)
            rx1 = min(w, all_x_max + pad_px + 1)
            ry0 = max(0, all_y_min - pad_px)
            ry1 = min(h, all_y_max + pad_px + 1)

            if rx1 > rx0 and ry1 > ry0:
                rh, rw = ry1 - ry0, rx1 - rx0
                off = np.array([rx0, ry0], dtype=np.int32)
                outer_r = [p - off for p in outer_polys]
                mid_r = [p - off for p in mid_polys]
                core_r = [p - off for p in core_polys]
                shank_r = [p - off for p in shank_polys]

                # Per-tube Z-ordered cylindrical thickness & optical wall (zero crossing diamond seams!)
                t_tube = np.zeros((rh, rw), dtype=f32)
                mask_f = np.zeros((rh, rw), dtype=f32)
                wall_f = np.zeros((rh, rw), dtype=f32)
                inner_f = np.zeros((rh, rw), dtype=f32)
                wall_w = max(1, int(round(0.95 * scale)))
                t_blur_s = max(0.50, 0.62 * scale)
                m_blur_s = max(0.32, 0.36 * scale)
                w_blur_s = max(0.36, 0.42 * scale)

                alpha_arr = getattr(sim, "_tube_alpha", None)
                for idx_t, (op_i, mp_i, cp_i) in enumerate(zip(outer_r, mid_r, core_r)):
                    t_idx = tubes[idx_t][0]
                    t_alpha = float(alpha_arr[t_idx]) if alpha_arr is not None else 1.0
                    # Tight per-tube local bbox inside ROI for blazing speed
                    bx0 = max(0, int(op_i[:, 0].min()) - 4)
                    bx1 = min(rw, int(op_i[:, 0].max()) + 5)
                    by0 = max(0, int(op_i[:, 1].min()) - 4)
                    by1 = min(rh, int(op_i[:, 1].max()) + 5)
                    if bx1 <= bx0 or by1 <= by0:
                        continue
                    bh, bw = by1 - by0, bx1 - bx0
                    boff = np.array([bx0, by0], dtype=np.int32)
                    op_b = op_i - boff
                    mp_b = mp_i - boff
                    cp_b = cp_i - boff

                    tm = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.fillPoly(tm, [op_b], 255, lineType=cv2.LINE_AA)
                    mf_b = fast_blur(tm, m_blur_s).astype(f32) * (t_alpha / 255.0)

                    tt = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.fillPoly(tt, [op_b], 92, lineType=cv2.LINE_AA)
                    cv2.fillPoly(tt, [mp_b], 195, lineType=cv2.LINE_AA)
                    cv2.fillPoly(tt, [cp_b], 255, lineType=cv2.LINE_AA)
                    tf_b = fast_blur(tt, t_blur_s).astype(f32) * (1.0 / 255.0) * mf_b

                    tw = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.polylines(tw, [op_b], True, 255, wall_w, lineType=cv2.LINE_AA)
                    wf_b = fast_blur(tw, w_blur_s).astype(f32) * (t_alpha / 255.0)

                    ti = np.zeros((bh, bw), dtype=np.uint8)
                    cv2.polylines(ti, [mp_b], True, 255, wall_w, lineType=cv2.LINE_AA)
                    if_b = fast_blur(ti, w_blur_s).astype(f32) * (1.0 / 255.0) * mf_b

                    # Back-to-front 3D optical overlap: upper tube cleanly sits over lower tube
                    inv_m = np.float32(1.0) - mf_b * np.float32(0.88)
                    sl = (slice(by0, by1), slice(bx0, bx1))
                    t_tube[sl] = t_tube[sl] * inv_m + tf_b
                    wall_f[sl] = wall_f[sl] * (np.float32(1.0) - mf_b * np.float32(0.92)) + wf_b
                    inner_f[sl] = inner_f[sl] * inv_m + if_b
                    np.maximum(mask_f[sl], mf_b, out=mask_f[sl])

                mask_u8 = np.clip(mask_f * 255.0, 0.0, 255.0).astype(np.uint8)

                # Granular shank mask (clear apical dome stays glassy & granule-free)
                if shank_r:
                    gran_u8 = np.zeros((rh, rw), dtype=np.uint8)
                    cv2.fillPoly(gran_u8, shank_r, 255, lineType=cv2.LINE_AA)
                    gran_mask = fast_blur(gran_u8, max(0.55, 0.72 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                else:
                    gran_mask = np.zeros((rh, rw), dtype=f32)

                clear_mask = np.clip(mask_f - gran_mask, 0.0, 1.0)

                # Discrete reverse-fountain streaming organelles/vesicles in tube OPL!
                ves_opl = self._render_streaming_granules_opl(sim, tubes, off, rh, rw, scale) * gran_mask

                # Fine sub-resolution cytoplasmic background micro-texture (subtle)
                stream_fwd = int(round(sim._time * 0.85 * scale))
                stream_rev = int(round(sim._time * 0.55 * scale))
                cyto_fwd = self._slice_tile(cyto_fwd_entry, rh, rw, ox_px + rx0 - stream_fwd, oy_px + ry0)
                cyto_rev = self._slice_tile(cyto_rev_entry, rh, rw, ox_px + rx0 + stream_rev, oy_px + ry0 + stream_rev // 2)
                cyto_micro = (0.30 * cyto_fwd + 0.20 * cyto_rev) * gran_mask

                # Translucent vacuoles along older shank behind apical clear zone
                vac_fill = None
                vac_rim = None
                for i, pts_d, s_d, r_vp, cz_w, _ in tubes:
                    total_s = float(s_d[-1])
                    vac_limit = total_s - cz_w - 22.0
                    if vac_limit < 26.0:
                        continue
                    s_cur = 22.0 + 14.0 * ((float(sim._wall_phase[i]) % 1.0))
                    while s_cur < vac_limit:
                        ev = _eval_along_path(pts_d, s_d, s_cur)
                        if ev is not None:
                            p, t_vec, n_vec = ev
                            if vac_fill is None:
                                vac_fill = np.zeros((rh, rw), dtype=np.uint8)
                                vac_rim = np.zeros((rh, rw), dtype=np.uint8)
                            pr = p - off
                            ang_deg = float(np.degrees(np.arctan2(t_vec[1], t_vec[0])))
                            ax_len = max(2, int(round(r_vp * 1.15)))
                            ax_wid = max(1, int(round(r_vp * 0.46)))
                            ctr = (int(round(pr[0])), int(round(pr[1])))
                            cv2.ellipse(vac_fill, ctr, (ax_len, ax_wid), ang_deg, 0, 360, 220, -1, lineType=cv2.LINE_AA)
                            cv2.ellipse(vac_rim, ctr, (ax_len, ax_wid), ang_deg, 0, 360, 210, max(1, int(round(0.75 * scale))), lineType=cv2.LINE_AA)
                        s_cur += 36.0

                vac_opl = np.zeros((rh, rw), dtype=f32)
                if vac_fill is not None:
                    vf = fast_blur(vac_fill, max(0.65, 0.80 * scale)).astype(f32) * (1.0 / 255.0) * gran_mask
                    vr = fast_blur(vac_rim, max(0.45, 0.55 * scale)).astype(f32) * (1.0 / 255.0) * gran_mask
                    vac_opl = -0.32 * vf + 0.10 * vr
                    # Vacuole interior is clear of cytoplasmic granules
                    ves_opl *= np.clip(1.0 - 0.88 * vf, 0.10, 1.0)
                    cyto_micro *= np.clip(1.0 - 0.80 * vf, 0.15, 1.0)

                # Refractile callose plugs across older tube shafts
                plug_opl = np.zeros((rh, rw), dtype=f32)
                plug_core = None
                plug_edge = None
                for i, pts_d, s_d, r_vp, _, _ in tubes:
                    plugs = sim._callose_plugs[i]
                    if not plugs:
                        continue
                    for s_p in plugs:
                        ev = _eval_along_path(pts_d, s_d, s_p)
                        if ev is None:
                            continue
                        p, t_vec, n_vec = ev
                        if plug_core is None:
                            plug_core = np.zeros((rh, rw), dtype=np.uint8)
                            plug_edge = np.zeros((rh, rw), dtype=np.uint8)
                        pr = p - off
                        half_th = max(1.1, 1.45 * scale)
                        half_w = r_vp * 0.90
                        c_quad = np.array([
                            pr - n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w + t_vec * half_th,
                            pr - n_vec * half_w + t_vec * half_th,
                        ], dtype=np.float32)
                        cv2.fillPoly(plug_core, [np.rint(c_quad).astype(np.int32)], 255, lineType=cv2.LINE_AA)
                        p1a = tuple(np.rint(pr - n_vec * half_w - t_vec * half_th).astype(int))
                        p1b = tuple(np.rint(pr + n_vec * half_w - t_vec * half_th).astype(int))
                        p2a = tuple(np.rint(pr - n_vec * half_w + t_vec * half_th).astype(int))
                        p2b = tuple(np.rint(pr + n_vec * half_w + t_vec * half_th).astype(int))
                        ew = max(1, int(round(0.85 * scale)))
                        cv2.line(plug_edge, p1a, p1b, 255, ew, lineType=cv2.LINE_AA)
                        cv2.line(plug_edge, p2a, p2b, 255, ew, lineType=cv2.LINE_AA)

                plug_glow = np.zeros((rh, rw), dtype=f32)
                if plug_core is not None:
                    pc_f = fast_blur(plug_core, max(0.50, 0.60 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    pe_f = fast_blur(plug_edge, max(0.40, 0.45 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    plug_opl = 0.55 * pc_f + 0.18 * pe_f
                    plug_glow = 14.0 * pc_f - 10.0 * pe_f

                # Unified tube optical-path heightfield -> crisp Nomarski DIC relief!
                tube_opl = (
                    0.95 * t_tube
                    + 0.28 * wall_f * mask_f
                    + vac_opl
                    + plug_opl
                ).astype(f32)
                # Separate crisp DIC relief for cylinder walls vs sparkling micro-vesicles
                dic_wall = _dic_shear(tube_opl, gain=175.0)
                dic_ves = _dic_shear(ves_opl, gain=165.0) * gran_mask

                # Subtle brightfield Becke-line diffraction sheen & glassy clear-zone dome
                tube_halo = fast_blur(mask_u8, max(1.2, 1.6 * scale)).astype(f32) * (1.0 / 255.0)
                outer_halo = np.clip(tube_halo - mask_f, 0.0, 1.0)

                # Authentic glassy translucent DIC tube contrast (same median brightness as medium!)
                luma_delta = (
                    dic_wall
                    + dic_ves
                    + 7.5 * clear_mask * t_tube
                    - 4.5 * mask_f
                    + 8.5 * inner_f
                    + 0.35 * cyto_micro
                    + plug_glow
                    - 22.0 * wall_f
                    + 7.0 * outer_halo
                ).astype(f32)

                roi = rgb[ry0:ry1, rx0:rx1]
                roi[:, :, 0] += luma_delta - 0.8 * mask_f
                roi[:, :, 1] += luma_delta + 0.2 * mask_f
                roi[:, :, 2] += luma_delta + 1.2 * mask_f

        # Composite static sculpted golden-brown pollen grains cleanly on top of tube bases
        if g_data is not None:
            inv_alpha, fg_rgb, bg_mod = g_data
            rgb += bg_mod[:, :, None]
            rgb *= inv_alpha[:, :, None]
            rgb += fg_rgb

        # Apply uneven Köhler brightfield illumination vignette
        illum = self._illum_field((h, w))
        rgb *= illum[:, :, None]
        return np.clip(rgb, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────
    # Physical Optical Path Fields (Unified Transmitted Optics)
    # ──────────────────────────────────────────────────────────

    def _get_static_optical_fields(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ):
        """Cached static agar + debris + sculpted reticulate golden-amber pollen grains."""
        key = (round(origin[0], 3), round(origin[1], 3), round(scale, 4), shape)
        cached = self._static_opt_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        h, w = shape
        ox, oy = origin
        f32 = np.float32
        ox_px = int(round(ox * scale))
        oy_px = int(round(oy * scale))

        bg_entry = self._get_tiled(self._bg_base, self._bg_cache, scale, h, w)
        med_entry = self._get_tiled(self._med_base, self._med_cache, scale, h, w)
        fine_entry = self._get_tiled(self._fine_base, self._fine_cache, scale, h, w)
        retic_entry = self._get_tiled(
            self._retic_base, self._retic_cache, scale, h, w,
            tile_world=58.0, normalize_std=False,
        )

        bg_mottle = self._slice_tile(bg_entry, h, w, ox_px, oy_px)
        med_mottle = self._slice_tile(med_entry, h, w, ox_px + 13, oy_px + 29)

        bg_opd = (0.012 * bg_mottle + 0.005 * med_mottle).astype(f32)
        bg_abs = np.zeros((h, w), dtype=f32)
        bg_scat = np.zeros((h, w), dtype=f32)

        # Warm translucent agar tint in Beer-Lambert rgb_absorb (bf_bg = 206 -> [204, 199, 191])
        bg_rgb_abs = np.empty((h, w, 3), dtype=f32)
        bg_rgb_abs[:, :, 0] = 0.012
        bg_rgb_abs[:, :, 1] = 0.040
        bg_rgb_abs[:, :, 2] = 0.088

        # Soft out-of-focus agar bokeh specks
        bokeh = np.zeros((h, w), dtype=np.uint8)
        for dx, dy, dr, ddark in self._debris_bokeh:
            px = (float(dx) - ox) * scale
            py = (float(dy) - oy) * scale
            rp = float(dr) * scale
            if -rp - 4 < px < w + rp + 4 and -rp - 4 < py < h + rp + 4 and rp >= 0.8:
                cv2.circle(
                    bokeh,
                    (int(round(px * 4)), int(round(py * 4))),
                    max(1, int(round(rp * 4))),
                    int(round(255 * float(ddark))),
                    -1, lineType=cv2.LINE_AA, shift=2,
                )
        if bokeh.any():
            b_f = fast_blur(bokeh, max(1.8, 2.5 * scale)).astype(f32) * (1.0 / 255.0)
            bg_opd += 0.14 * b_f
            bg_abs += 0.14 * b_f
            bg_scat += 0.12 * b_f

        # Finer in-focus agar micro-debris specks
        dbr = np.zeros((h, w), dtype=np.uint8)
        for dx, dy, dr, ddark in self._debris_crisp:
            px = (float(dx) - ox) * scale
            py = (float(dy) - oy) * scale
            rp = float(dr) * scale
            if -rp - 2 < px < w + rp + 2 and -rp - 2 < py < h + rp + 2 and rp >= 0.4:
                cv2.circle(
                    dbr,
                    (int(round(px * 4)), int(round(py * 4))),
                    max(1, int(round(rp * 4))),
                    int(round(255 * float(ddark))),
                    -1, lineType=cv2.LINE_AA, shift=2,
                )
        if dbr.any():
            d_f = fast_blur(dbr, max(0.45, 0.55 * scale)).astype(f32) * (1.0 / 255.0)
            bg_opd += 0.18 * d_f
            bg_abs += 0.14 * d_f
            bg_scat += 0.28 * d_f

        # Static sculpted reticulate/echinate golden-amber pollen grains (composited over tube bases)
        grains = self._all_grains(sim, origin, scale, h, w)
        if grains:
            g_outer = [g[5] for g in grains]
            g_inner = [g[6] for g in grains]
            g_core = [g[7] for g in grains]

            g_mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_mask_u8, g_outer, 255, lineType=cv2.LINE_AA)
            g_mask = fast_blur(g_mask_u8, max(0.32, 0.35 * scale)).astype(f32) * (1.0 / 255.0)

            spine_u8 = np.zeros((h, w), dtype=np.uint8)
            spine_w = max(1, int(round(0.95 * scale)))
            for gx, gy, rx_v, ry_v, ang, _, _, _, _, _, spiky, _, _ in grains:
                if not spiky:
                    continue
                n_sp = 28
                sp_len = max(1.8, 2.7 * scale)
                ca, sa = np.cos(ang), np.sin(ang)
                thetas = np.linspace(0.0, 2.0 * np.pi, n_sp, endpoint=False)
                for th in thetas:
                    ct, st = np.cos(th), np.sin(th)
                    lx0, ly0 = rx_v * 0.94 * ct, ry_v * 0.94 * st
                    nx_l = ct / max(rx_v, 1.0)
                    ny_l = st / max(ry_v, 1.0)
                    nl = float(np.hypot(nx_l, ny_l)) + 1e-6
                    lx1 = lx0 + sp_len * (nx_l / nl)
                    ly1 = ly0 + sp_len * (ny_l / nl)
                    p0 = (int(round(gx + ca * lx0 - sa * ly0)),
                          int(round(gy + sa * lx0 + ca * ly0)))
                    p1 = (int(round(gx + ca * lx1 - sa * ly1)),
                          int(round(gy + sa * lx1 + ca * ly1)))
                    cv2.line(spine_u8, p0, p1, 240, spine_w, lineType=cv2.LINE_AA)
            spine_f = (
                fast_blur(spine_u8, max(0.40, 0.48 * scale)).astype(f32) * (1.0 / 255.0)
                * np.clip(1.0 - g_mask * 0.80, 0.0, 1.0)
            )

            g_dome_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_dome_u8, g_outer, 95, lineType=cv2.LINE_AA)
            cv2.fillPoly(g_dome_u8, g_inner, 198, lineType=cv2.LINE_AA)
            cv2.fillPoly(g_dome_u8, g_core, 255, lineType=cv2.LINE_AA)
            g_dome = fast_blur(g_dome_u8, max(1.6, 2.2 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            tone_map = np.ones((h, w), dtype=f32)
            colpus_dark = np.zeros((h, w), dtype=np.uint8)
            colpus_light = np.zeros((h, w), dtype=np.uint8)
            for gx, gy, rx_v, ry_v, ang, outer_p, _, _, tone, has_colp, _, _, _ in grains:
                cv2.fillPoly(tone_map, [outer_p], float(tone), lineType=cv2.LINE_AA)
                if has_colp and rx_v > 5.0:
                    ca, sa = np.cos(ang), np.sin(ang)
                    d0 = rx_v * 0.66
                    off_n = max(1.1, ry_v * 0.14)
                    p_a = (int(round(gx - ca * d0)), int(round(gy - sa * d0)))
                    p_b = (int(round(gx + ca * d0)), int(round(gy + sa * d0)))
                    cv2.line(colpus_light, p_a, p_b, 210, max(1, int(round(off_n * 1.4))),
                             lineType=cv2.LINE_AA)
                    for sgn in (-1.0, 1.0):
                        ox_n = -sa * off_n * sgn
                        oy_n = ca * off_n * sgn
                        pa2 = (int(round(gx - ca * d0 + ox_n)), int(round(gy - sa * d0 + oy_n)))
                        pb2 = (int(round(gx + ca * d0 + ox_n)), int(round(gy + sa * d0 + oy_n)))
                        cv2.line(colpus_dark, pa2, pb2, 220, max(1, int(round(0.95 * scale))),
                                 lineType=cv2.LINE_AA)

            colp_l = fast_blur(colpus_light, max(0.7, 0.9 * scale)).astype(f32) * (1.0 / 255.0) * g_mask
            colp_d = fast_blur(colpus_dark, max(0.55, 0.7 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            g_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(g_rim_u8, g_outer, True, 255, max(2, int(round(2.3 * scale))), lineType=cv2.LINE_AA)
            g_rim_f = fast_blur(g_rim_u8, max(0.45, 0.55 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            retic = self._slice_tile(retic_entry, h, w, ox_px + 23, oy_px + 41)
            ex_fine = self._slice_tile(fine_entry, h, w, ox_px + 19, oy_px + 53)

            g_alpha = np.clip(g_mask + 0.82 * spine_f, 0.0, 1.0).astype(f32)
            g_opd = (
                (0.58 * g_mask + 0.58 * g_dome + 0.34 * retic * g_mask + 0.28 * g_rim_f
                 - 0.22 * colp_l + 0.18 * colp_d + 0.06 * ex_fine * g_mask)
                + 0.34 * spine_f
            ).astype(f32)
            g_abs = (
                0.18 * g_mask + 0.16 * retic * g_mask + 0.14 * g_rim_f + 0.12 * spine_f
            ).astype(f32)
            g_scat = (
                0.22 * g_mask + 0.74 * retic * g_mask + 0.68 * g_rim_f + 0.66 * spine_f + 0.24 * colp_d
            ).astype(f32)

            # Rich golden-amber colorimetric rgb_absorb matching native BF exine color
            shade = np.clip(
                (0.46 + 0.54 * g_dome + 0.14 * colp_l - 0.36 * retic - 0.22 * colp_d
                 - 0.26 * g_rim_f + 0.05 * ex_fine) * tone_map,
                0.22, 1.22,
            ).astype(f32)
            sp_w = np.clip(spine_f * 0.82 * (1.0 - g_mask), 0.0, 1.0)
            tgt_r = np.clip(224.0 * np.power(shade, 0.86), 40.0, 238.0) * g_mask + 124.0 * sp_w
            tgt_g = np.clip(166.0 * np.power(shade, 1.08), 24.0, 198.0) * g_mask + 76.0 * sp_w
            tgt_b = np.clip(60.0 * np.power(shade, 1.42), 10.0, 110.0) * g_mask + 20.0 * sp_w

            # Compensate for scalar trans = exp(-0.55*g_abs - 0.22*g_scat) so BF hits true amber RGB
            scalar_t = np.exp(-0.55 * g_abs - 0.22 * g_scat).astype(f32)
            denom = np.maximum(np.float32(206.0) * scalar_t, np.float32(18.0))
            g_rgb_abs = rgb_to_beer_lambert_absorb(
                np.stack((tgt_r, tgt_g, tgt_b), axis=-1),
                denom,
                floor=(0.05, 0.04, 0.03),
                divisor=0.85,
            )
            g_overlay = (g_alpha, g_opd, g_abs, g_scat, g_rgb_abs)
        else:
            g_overlay = None

        payload = (bg_opd, bg_abs, bg_scat, bg_rgb_abs, g_overlay)
        self._static_opt_cache = (key, payload)
        return payload

    def render_transmitted_fields(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ):
        """Return viewport-space ``OpticalPathField`` with golden-amber ``rgb_absorb``."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        h, w = shape
        ox, oy = origin
        f32 = np.float32

        bg_opd, bg_abs, bg_scat, bg_rgb_abs, g_overlay = self._get_static_optical_fields(
            sim, origin, scale, shape
        )
        opd = bg_opd.copy()
        absorb = bg_abs.copy()
        scatter = bg_scat.copy()
        rgb_absorb = bg_rgb_abs.copy()

        tubes = self._visible_tubes(sim, origin, scale, h, w)
        if tubes:
            cyto_fwd_entry, cyto_rev_entry, _ = self._get_cyto_tiles(scale, h, w)
            ox_px = int(round(ox * scale))
            oy_px = int(round(oy * scale))

            outer_polys, mid_polys, core_polys, shank_polys = [], [], [], []
            for _, _, _, _, _, (op, mp, cp, sp, _) in tubes:
                outer_polys.append(op)
                mid_polys.append(mp)
                core_polys.append(cp)
                if sp is not None:
                    shank_polys.append(sp)

            all_x_min = min(int(p[:, 0].min()) for p in outer_polys)
            all_x_max = max(int(p[:, 0].max()) for p in outer_polys)
            all_y_min = min(int(p[:, 1].min()) for p in outer_polys)
            all_y_max = max(int(p[:, 1].max()) for p in outer_polys)
            pad_px = max(8, int(np.ceil(5.0 * scale)))
            rx0 = max(0, all_x_min - pad_px)
            rx1 = min(w, all_x_max + pad_px + 1)
            ry0 = max(0, all_y_min - pad_px)
            ry1 = min(h, all_y_max + pad_px + 1)

            if rx1 > rx0 and ry1 > ry0:
                rh, rw = ry1 - ry0, rx1 - rx0
                off = np.array([rx0, ry0], dtype=np.int32)
                outer_r = [p - off for p in outer_polys]
                mid_r = [p - off for p in mid_polys]
                core_r = [p - off for p in core_polys]
                shank_r = [p - off for p in shank_polys]

                t_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(t_u8, outer_r, 85, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, mid_r, 185, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, core_r, 255, lineType=cv2.LINE_AA)

                mask_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(mask_u8, outer_r, 255, lineType=cv2.LINE_AA)
                mask_f = fast_blur(mask_u8, max(0.32, 0.32 * scale)).astype(f32) * (1.0 / 255.0)
                t_tube = fast_blur(t_u8, max(0.65, 0.85 * scale)).astype(f32) * (1.0 / 255.0) * mask_f

                if shank_r:
                    gran_u8 = np.zeros((rh, rw), dtype=np.uint8)
                    cv2.fillPoly(gran_u8, shank_r, 255, lineType=cv2.LINE_AA)
                    gran_mask = fast_blur(gran_u8, max(0.55, 0.78 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                else:
                    gran_mask = np.zeros((rh, rw), dtype=f32)

                # Discrete reverse-fountain streaming organelles in optical path field
                ves_opl = self._render_streaming_granules_opl(sim, tubes, off, rh, rw, scale) * gran_mask
                stream_fwd = int(round(sim._time * 0.85 * scale))
                stream_rev = int(round(sim._time * 0.55 * scale))
                cyto_fwd = self._slice_tile(cyto_fwd_entry, rh, rw, ox_px + rx0 - stream_fwd, oy_px + ry0)
                cyto_rev = self._slice_tile(cyto_rev_entry, rh, rw, ox_px + rx0 + stream_rev, oy_px + ry0 + stream_rev // 2)
                cyto_raw = (0.36 * cyto_fwd + 0.24 * cyto_rev) * gran_mask

                wall_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.polylines(wall_u8, outer_r, True, 255, max(1, int(round(1.05 * scale))), lineType=cv2.LINE_AA)
                wall_f = fast_blur(wall_u8, max(0.35, 0.36 * scale)).astype(f32) * (1.0 / 255.0)

                # Translucent vacuoles along older shank
                vac_opd = np.zeros((rh, rw), dtype=f32)
                vac_scat = np.zeros((rh, rw), dtype=f32)
                vac_fill = None
                vac_rim = None
                for i, pts_d, s_d, r_vp, cz_w, _ in tubes:
                    total_s = float(s_d[-1])
                    vac_limit = total_s - cz_w - 18.0
                    if vac_limit < 24.0:
                        continue
                    s_cur = 22.0 + 14.0 * ((float(sim._wall_phase[i]) % 1.0))
                    while s_cur < vac_limit:
                        ev = _eval_along_path(pts_d, s_d, s_cur)
                        if ev is not None:
                            p, t_vec, _n_vec = ev
                            if vac_fill is None:
                                vac_fill = np.zeros((rh, rw), dtype=np.uint8)
                                vac_rim = np.zeros((rh, rw), dtype=np.uint8)
                            pr = p - off
                            ang_deg = float(np.degrees(np.arctan2(t_vec[1], t_vec[0])))
                            ax_len = max(2, int(round(r_vp * 1.05)))
                            ax_wid = max(1, int(round(r_vp * 0.44)))
                            ctr = (int(round(pr[0])), int(round(pr[1])))
                            cv2.ellipse(vac_fill, ctr, (ax_len, ax_wid), ang_deg, 0, 360, 220, -1, lineType=cv2.LINE_AA)
                            cv2.ellipse(vac_rim, ctr, (ax_len, ax_wid), ang_deg, 0, 360, 210, max(1, int(round(0.75 * scale))), lineType=cv2.LINE_AA)
                        s_cur += 34.0
                if vac_fill is not None:
                    vf = fast_blur(vac_fill, max(0.5, 0.65 * scale)).astype(f32) * (1.0 / 255.0) * gran_mask
                    vr = fast_blur(vac_rim, max(0.4, 0.45 * scale)).astype(f32) * (1.0 / 255.0) * gran_mask
                    vac_opd = -0.24 * vf + 0.08 * vr
                    vac_scat = 0.24 * vr
                    cyto_raw *= np.clip(1.0 - 0.80 * vf, 0.15, 1.0)

                # Refractile callose plugs across older tube shafts
                plug_opd = np.zeros((rh, rw), dtype=f32)
                plug_scat = np.zeros((rh, rw), dtype=f32)
                plug_core = None
                plug_edge = None
                for i, pts_d, s_d, r_vp, _, _ in tubes:
                    for s_p in sim._callose_plugs[i]:
                        ev = _eval_along_path(pts_d, s_d, s_p)
                        if ev is None:
                            continue
                        p, t_vec, n_vec = ev
                        if plug_core is None:
                            plug_core = np.zeros((rh, rw), dtype=np.uint8)
                            plug_edge = np.zeros((rh, rw), dtype=np.uint8)
                        pr = p - off
                        half_th = max(1.0, 1.25 * scale)
                        half_w = r_vp * 0.88
                        c_quad = np.array([
                            pr - n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w + t_vec * half_th,
                            pr - n_vec * half_w + t_vec * half_th,
                        ], dtype=np.float32)
                        cv2.fillPoly(plug_core, [np.rint(c_quad).astype(np.int32)], 255, lineType=cv2.LINE_AA)
                        p1a = tuple(np.rint(pr - n_vec * half_w - t_vec * half_th).astype(int))
                        p1b = tuple(np.rint(pr + n_vec * half_w - t_vec * half_th).astype(int))
                        p2a = tuple(np.rint(pr - n_vec * half_w + t_vec * half_th).astype(int))
                        p2b = tuple(np.rint(pr + n_vec * half_w + t_vec * half_th).astype(int))
                        ew = max(1, int(round(0.80 * scale)))
                        cv2.line(plug_edge, p1a, p1b, 255, ew, lineType=cv2.LINE_AA)
                        cv2.line(plug_edge, p2a, p2b, 255, ew, lineType=cv2.LINE_AA)
                if plug_core is not None:
                    pc_f = fast_blur(plug_core, max(0.4, 0.48 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    pe_f = fast_blur(plug_edge, max(0.35, 0.35 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    plug_opd = 0.36 * pc_f + 0.16 * pe_f
                    plug_scat = 0.62 * pc_f + 0.40 * pe_f

                tube_opd = (
                    0.66 * t_tube
                    + 0.22 * wall_f
                    + 0.48 * ves_opl
                    + np.float32(0.004) * cyto_raw
                    + vac_opd
                    + plug_opd
                )
                tube_abs = 0.03 * mask_f + 0.16 * wall_f + 0.08 * ves_opl
                tube_scat = (
                    0.46 * wall_f
                    + 0.14 * gran_mask
                    + 0.34 * ves_opl
                    + np.float32(0.010) * np.abs(cyto_raw)
                    + vac_scat
                    + plug_scat
                )

                opd[ry0:ry1, rx0:rx1] += tube_opd
                absorb[ry0:ry1, rx0:rx1] += tube_abs
                scatter[ry0:ry1, rx0:rx1] += tube_scat
                # Cool glassy tube tint over warm agar in brightfield
                rgb_absorb[ry0:ry1, rx0:rx1, 0] += 0.04 * mask_f + 0.14 * wall_f
                rgb_absorb[ry0:ry1, rx0:rx1, 1] += 0.02 * mask_f + 0.14 * wall_f
                rgb_absorb[ry0:ry1, rx0:rx1, 2] += 0.00 * mask_f + 0.12 * wall_f

        # Composite sculpted reticulate golden-amber grains cleanly on top of tube bases
        if g_overlay is not None:
            g_alpha, g_opd, g_abs, g_scat, g_rgb_abs = g_overlay
            inv_a = np.float32(1.0) - g_alpha
            opd = opd * inv_a + g_opd
            absorb = absorb * inv_a + g_abs
            scatter = scatter * inv_a + g_scat
            rgb_absorb = rgb_absorb * inv_a[:, :, None] + g_rgb_abs * g_alpha[:, :, None]

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            rgb_absorb=rgb_absorb,
            scale=float(scale),
        )

    # ──────────────────────────────────────────────────────────
    # Mode 1: Tip-Focused Ca2+ Fluorescence (YC3.6 / GCaMP)
    # ──────────────────────────────────────────────────────────

    def render_calcium(self, sim, origin: tuple[float, float],
                       scale: float, shape: tuple[int, int]) -> np.ndarray:
        h, w = shape
        ox, oy = origin
        f32 = np.float32

        img = np.full((h, w), self.FLUO_BG, dtype=f32)

        g_atten, ex_auto = self._get_static_ca(sim, origin, scale, shape)
        if ex_auto is not None:
            img += ex_auto

        tubes = self._visible_tubes(sim, origin, scale, h, w)
        if tubes:
            _, _, ves_ca_entry = self._get_cyto_tiles(scale, h, w)
            ox_px = int(round(ox * scale))
            oy_px = int(round(oy * scale))
            stream_px = int(round(sim._time * 0.70 * scale))

            act = getattr(sim, "_growth_activity", None)
            if act is None:
                act_f = np.ones(sim.n_tubes, dtype=np.float32)
            else:
                act_f = np.asarray(act, dtype=np.float32)
            ca_osc_eff = sim._osc_scale * (0.20 + 0.80 * act_f)
            ca_amp_pulse = (
                0.5
                + 0.5 * ca_osc_eff
                * np.sin(sim._osc_phase + sim._ca_phase_lead)
            ) * sim._ca_amp_scale * (0.32 + 0.68 * act_f)

            outer_polys = []
            mid_polys = []
            core_polys = []
            for _, _, _, _, _, (op, mp, cp, _, _) in tubes:
                outer_polys.append(op)
                mid_polys.append(mp)
                core_polys.append(cp)

            all_x_min = min(int(p[:, 0].min()) for p in outer_polys)
            all_x_max = max(int(p[:, 0].max()) for p in outer_polys)
            all_y_min = min(int(p[:, 1].min()) for p in outer_polys)
            all_y_max = max(int(p[:, 1].max()) for p in outer_polys)
            decay_vp = max(2.5, float(sim._ca_decay) * scale)
            pad_px = max(8, int(np.ceil(3.5 * decay_vp)))
            rx0 = max(0, all_x_min - pad_px)
            rx1 = min(w, all_x_max + pad_px + 1)
            ry0 = max(0, all_y_min - pad_px)
            ry1 = min(h, all_y_max + pad_px + 1)

            if rx1 > rx0 and ry1 > ry0:
                rh, rw = ry1 - ry0, rx1 - rx0
                off = np.array([rx0, ry0], dtype=np.int32)
                outer_r = [p - off for p in outer_polys]
                mid_r = [p - off for p in mid_polys]
                core_r = [p - off for p in core_polys]

                ves_mod = self._slice_tile(ves_ca_entry, rh, rw, ox_px + rx0 - stream_px, oy_px + ry0)
                ves_stream = self._render_streaming_granules_opl(sim, tubes, off, rh, rw, scale)
                ves_mod = np.clip(ves_mod * (0.90 + 0.28 * ves_stream), 0.45, 1.85).astype(f32)

                t_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(t_u8, outer_r, 115, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, mid_r, 200, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, core_r, 255, lineType=cv2.LINE_AA)

                mask_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(mask_u8, outer_r, 255, lineType=cv2.LINE_AA)
                mask_f = fast_blur(mask_u8, max(0.50, 0.55 * scale)).astype(f32) * (1.0 / 255.0)
                cyl_prof = fast_blur(t_u8, max(0.75, 0.85 * scale)).astype(f32) * (1.0 / 255.0) * mask_f

                alpha_arr = getattr(sim, "_tube_alpha", None)
                expr_u8 = np.zeros((rh, rw), dtype=np.uint8)
                for idx_t, (i, _, _, _, _, _) in enumerate(tubes):
                    t_alpha = float(alpha_arr[i]) if alpha_arr is not None else 1.0
                    e = float(sim._expr[i]) * t_alpha
                    cv2.fillPoly(expr_u8, [outer_r[idx_t]],
                                 int(round(np.clip(e / 1.4, 0.0, 1.0) * 255)),
                                 lineType=cv2.LINE_AA)
                expr_f = expr_u8.astype(f32) * (1.4 / 255.0)

                base_shank = 14.0 + 68.0 * float(sim._ca_base) * float(sim._ca_amp_scale)
                signal = base_shank * cyl_prof * expr_f * ves_mod

                # Subtle callose plug local fluorescence enhancement
                plug_u8 = None
                for i, pts_d, s_d, r_vp, _, _ in tubes:
                    for s_p in sim._callose_plugs[i]:
                        ev = _eval_along_path(pts_d, s_d, s_p)
                        if ev is None:
                            continue
                        p, t_vec, n_vec = ev
                        if plug_u8 is None:
                            plug_u8 = np.zeros((rh, rw), dtype=np.uint8)
                        pr = p - off
                        half_th = max(1.0, 1.2 * scale)
                        half_w = r_vp * 0.88
                        quad = np.array([
                            pr - n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w + t_vec * half_th,
                            pr - n_vec * half_w + t_vec * half_th,
                        ], dtype=np.float32)
                        cv2.fillPoly(plug_u8, [np.rint(quad).astype(np.int32)], 255,
                                     lineType=cv2.LINE_AA)
                if plug_u8 is not None:
                    pf = fast_blur(plug_u8, max(0.55, 0.65 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    signal += 18.0 * pf * float(sim._ca_amp_scale)

                # Tip-focused Ca2+ apical dome gradient (confined inside tube cytoplasm)
                tip_sig = np.zeros((rh, rw), dtype=f32)
                sigma_dome = decay_vp * 0.58
                inv_2s2 = np.float32(1.0 / (2.0 * sigma_dome * sigma_dome))
                inv_dec = np.float32(1.0 / decay_vp)
                box_r = int(np.ceil(3.4 * decay_vp))

                burst_flags = getattr(sim, "_burst_flag", None)
                burst_ages = getattr(sim, "_burst_age", None)
                for i, _, _, r_vp, _, (_, _, _, _, (tip_vp, _, _, _)) in tubes:
                    t_alpha = float(alpha_arr[i]) if alpha_arr is not None else 1.0
                    cx = float(tip_vp[0]) - rx0
                    cy = float(tip_vp[1]) - ry0
                    x0 = max(0, int(np.floor(cx - box_r)))
                    x1 = min(rw, int(np.ceil(cx + box_r)) + 1)
                    y0 = max(0, int(np.floor(cy - box_r)))
                    y1 = min(rh, int(np.ceil(cy + box_r)) + 1)
                    if x1 <= x0 or y1 <= y0:
                        continue

                    yy, xx = np.ogrid[y0:y1, x0:x1]
                    dx = xx.astype(f32) - cx
                    dy = yy.astype(f32) - cy
                    d2 = dx * dx + dy * dy
                    d = np.sqrt(d2)

                    grad = 0.70 * np.exp(-d2 * inv_2s2) + 0.30 * np.exp(-d * inv_dec)
                    dome_fill = 0.62 * mask_f[y0:y1, x0:x1] + 0.38 * cyl_prof[y0:y1, x0:x1]
                    local_ves = 1.0 + 0.14 * (ves_mod[y0:y1, x0:x1] - 1.0) * np.clip(
                        d / (1.4 * r_vp + 1e-3), 0.0, 1.0
                    )

                    peak = (195.0 * float(ca_amp_pulse[i]) + 34.0) * float(sim._expr[i]) * t_alpha
                    blob = peak * grad * dome_fill * local_ves

                    # Transient extracellular Ca2+ burst discharge plume upon osmotic tip rupture
                    if burst_flags is not None and bool(burst_flags[i]) and burst_ages is not None:
                        b_age = float(burst_ages[i])
                        if 0.0 <= b_age < 14.0:
                            b_fade = float(np.exp(-b_age / 5.5))
                            b_sig = max(2.5, (4.5 + 1.4 * b_age) * scale)
                            plume = (135.0 * b_fade * float(sim._ca_amp_scale)) * np.exp(-d2 / np.float32(2.0 * b_sig * b_sig))
                            blob = blob + plume

                    np.maximum(tip_sig[y0:y1, x0:x1], blob, out=tip_sig[y0:y1, x0:x1])

                signal += tip_sig
                if g_atten is not None:
                    signal *= g_atten[ry0:ry1, rx0:rx1]

                # PSF softening + widefield out-of-focus haze
                psf_sig = fast_blur(signal, max(0.65, 0.75 * scale))
                glow = fast_blur(signal, max(1.6, self.GLOW_WORLD * scale))
                img[ry0:ry1, rx0:rx1] += psf_sig + self.GLOW_GAIN * glow

        img *= self._illum_field((h, w))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
