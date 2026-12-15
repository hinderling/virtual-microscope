"""Fast viewport-space optical renderer for germinating pollen tubes.

Draws sculpted pollen grains, translucent cylindrical pollen tubes with
refractive cell walls, clear apical tip domes, streaming granular cytoplasm,
callose plugs, phase-contrast halos, agar debris, and tip-focused Ca2+
fluorescence directly into camera viewport pixels (independent of
``internal_scale``).
"""

from __future__ import annotations

import cv2
import numpy as np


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


def _make_periodic_tile(rng: np.random.Generator, n: int,
                        sigma_px: float) -> np.ndarray:
    """Zero-mean unit-std periodic Gaussian-filtered noise tile."""
    k = np.fft.fftfreq(n)
    g = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    raw = rng.standard_normal((n, n))
    tile = np.real(np.fft.ifft2(np.fft.fft2(raw) * g))
    tile = (tile - tile.mean()) / (tile.std() + 1e-8)
    return tile.astype(np.float32)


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
    """Build smooth cylindrical wall, inner thickness, and shank-granule polygons.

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
        0.062 * np.sin(0.16 * s_world + phase)
        + 0.030 * np.cos(0.37 * s_world - 0.5 * phase)
    )
    prox_flare = 1.0 + 0.08 * np.exp(-s_world / 10.0)
    r_vert = (radius_vp * undul * prox_flare)[:, None]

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
    mid_poly = _build_poly(0.75)
    core_poly = _build_poly(0.42)

    # Granular cytoplasmic shank polygon (stops cleanly behind the apical clear-zone)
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
            + (0.26 * r_cut) * _MEN_SIN * t_cut
        )
        left_s = p_sub + n_sub * r_sub
        right_s = (p_sub - n_sub * r_sub)[::-1]
        shank_poly = np.rint(np.vstack([left_s, men_pts[1:-1], right_s])).astype(np.int32)

    return outer_poly, mid_poly, core_poly, shank_poly, (tip, t_tip, n_tip, r_tip)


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
    """Viewport-space brightfield/phase-contrast and Ca2+ fluorescence renderer."""

    PHASE_BG = 158.0
    PHASE_HALO = 122.0
    HALO_WORLD = 2.1

    FLUO_BG = 3.5
    GLOW_GAIN = 0.17
    GLOW_WORLD = 6.5

    def __init__(self, world_w: int, world_h: int, seed: int = 42):
        rng = np.random.default_rng(seed + 1337)
        n = int(_TILE_WORLD * _TILE_PX_PER_WORLD)  # 512x512 tile

        self._fine_base = _make_periodic_tile(rng, n, sigma_px=0.58 * _TILE_PX_PER_WORLD)
        self._med_base = _make_periodic_tile(rng, n, sigma_px=1.35 * _TILE_PX_PER_WORLD)
        self._bg_base = _make_periodic_tile(rng, n, sigma_px=14.0 * _TILE_PX_PER_WORLD)

        # Pre-tiled wrap-around caches: keyed by (scale, h, w)
        self._fine_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._med_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._bg_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        # Precomputed composite cytoplasmic tiles (eliminates per-frame arithmetic!)
        self._cyto_bf_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}
        self._ves_ca_cache: dict[tuple[float, int, int], tuple[int, np.ndarray]] = {}

        # Static agar/medium micro-debris: (x, y, radius_world, darkness)
        n_debris = 58
        self._debris = np.column_stack([
            rng.uniform(14.0, world_w - 14.0, n_debris),
            rng.uniform(14.0, world_h - 14.0, n_debris),
            rng.uniform(0.75, 2.3, n_debris),
            rng.uniform(0.40, 1.0, n_debris),
        ]).astype(np.float32)

        # Cached off-center illumination gradient per viewport shape
        self._illum_cache: dict[tuple[int, int], np.ndarray] = {}
        self._illum_center = (
            float(rng.uniform(-0.14, 0.14)),
            float(rng.uniform(-0.14, 0.14)),
        )

        # Cached static viewport layers (background + debris + non-moving grains)
        self._static_bf_cache: tuple | None = None
        self._static_ca_cache: tuple | None = None

        # Cached hot pixels per viewport shape
        self._hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._hot_seed = seed + 9901

    def _get_tiled(self, base: np.ndarray, cache: dict,
                   scale: float, h: int, w: int) -> tuple[int, np.ndarray]:
        key = (round(scale, 4), h, w)
        entry = cache.get(key)
        if entry is None:
            n = max(16, int(round(_TILE_WORLD * scale)))
            interp = cv2.INTER_AREA if scale < _TILE_PX_PER_WORLD else cv2.INTER_LINEAR
            tile = cv2.resize(base, (n, n), interpolation=interp).astype(np.float32)
            std = float(tile.std())
            if std > 1e-4:
                tile *= min(1.85, 1.0 / max(std, 0.45))
            ry = (h + n - 1) // n + 1
            rx = (w + n - 1) // n + 1
            tiled = np.ascontiguousarray(np.tile(tile, (ry, rx)))
            entry = (n, tiled)
            cache[key] = entry
        return entry

    def _get_cyto_tiles(self, scale: float, h: int, w: int):
        """Precomputed brightfield granule-delta and calcium vesicle-mod tiles."""
        key = (round(scale, 4), h, w)
        bf_entry = self._cyto_bf_cache.get(key)
        ca_entry = self._ves_ca_cache.get(key)
        if bf_entry is None or ca_entry is None:
            n, fine_t = self._get_tiled(self._fine_base, self._fine_cache, scale, h, w)
            _, med_t = self._get_tiled(self._med_base, self._med_cache, scale, h, w)
            med_shift = np.roll(med_t[:n, :n], shift=13, axis=0)
            fine_s = fine_t[:n, :n]
            g_comb = 0.65 * fine_s + 0.35 * med_shift
            bf_delta = (
                -42.0 * np.clip(g_comb - 0.20, 0.0, None)
                + 28.0 * np.clip(-g_comb - 0.42, 0.0, None)
                - 8.0 * med_shift
            ).astype(np.float32)
            ca_ves = np.clip(1.0 + 0.28 * fine_s + 0.18 * med_shift, 0.40, 1.70).astype(np.float32)
            ry = (h + n - 1) // n + 1
            rx = (w + n - 1) // n + 1
            bf_entry = (n, np.ascontiguousarray(np.tile(bf_delta, (ry, rx))))
            ca_entry = (n, np.ascontiguousarray(np.tile(ca_ves, (ry, rx))))
            self._cyto_bf_cache[key] = bf_entry
            self._ves_ca_cache[key] = ca_entry
        return bf_entry, ca_entry

    @staticmethod
    def _slice_tile(entry: tuple[int, np.ndarray], h: int, w: int,
                    ox_px: int, oy_px: int) -> np.ndarray:
        n, tiled = entry
        ox = ox_px % n
        oy = oy_px % n
        return tiled[oy : oy + h, ox : ox + w]

    def _illum_field(self, shape: tuple[int, int]) -> np.ndarray:
        field = self._illum_cache.get(shape)
        if field is None:
            h, w = shape
            cx, cy = self._illum_center
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.5) / (w * 0.5) - cx
            ny = (yy - h * 0.5) / (h * 0.5) - cy
            r2 = nx * nx + ny * ny
            field = (1.03 - 0.068 * r2 + 0.015 * nx - 0.012 * ny).astype(np.float32)
            self._illum_cache[shape] = field
        return field

    def get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        hp = self._hot_cache.get(shape)
        if hp is None:
            rng = np.random.default_rng(self._hot_seed + shape[0])
            n = max(1, int(1.2e-4 * shape[0] * shape[1]))
            idx = rng.choice(shape[0] * shape[1], n, replace=False)
            amp = rng.uniform(14.0, 42.0, n).astype(np.float32)
            hp = (idx, amp)
            self._hot_cache[shape] = hp
        return hp

    def _grain_polygons(self, sim, origin: tuple[float, float],
                        scale: float, h: int, w: int):
        ox, oy = origin
        grains = []
        for i in range(sim.n_tubes):
            gx = (float(sim._grain_x[i]) - ox) * scale
            gy = (float(sim._grain_y[i]) - oy) * scale
            rad_max = float(sim._grain_rx[i]) * scale * 1.25 + 6.0 * scale
            if gx < -rad_max or gx > w + rad_max or gy < -rad_max or gy > h + rad_max:
                continue
            lx = sim._grain_contour_x[i] * scale
            ly = sim._grain_contour_y[i] * scale
            outer = np.rint(np.column_stack([gx + lx, gy + ly])).astype(np.int32)
            inner = np.rint(np.column_stack([gx + lx * 0.72, gy + ly * 0.72])).astype(np.int32)
            core = np.rint(np.column_stack([gx + lx * 0.45, gy + ly * 0.45])).astype(np.int32)
            grains.append((i, gx, gy, outer, inner, core))
        return grains

    def _get_static_bf(self, sim, origin: tuple[float, float],
                       scale: float, shape: tuple[int, int]):
        """Cached static agar background, debris specks, and sculpted pollen grains."""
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

        bg_mottle = self._slice_tile(bg_entry, h, w, ox_px, oy_px)
        bg_img = np.full((h, w), self.PHASE_BG, dtype=f32) + 2.5 * bg_mottle
        bg_extra = np.zeros((h, w), dtype=f32)

        # Static agar micro-debris specks
        dbr = np.zeros((h, w), dtype=np.uint8)
        for dx, dy, dr, ddark in self._debris:
            px = (float(dx) - ox) * scale
            py = (float(dy) - oy) * scale
            rp = float(dr) * scale
            if -rp - 2 < px < w + rp + 2 and -rp - 2 < py < h + rp + 2 and rp >= 0.5:
                cv2.circle(
                    dbr,
                    (int(round(px * 4)), int(round(py * 4))),
                    max(1, int(round(rp * 4))),
                    int(round(255 * float(ddark))),
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        if dbr.any():
            d_f = fast_blur(dbr, max(0.45, 0.58 * scale)).astype(f32) * (1.0 / 255.0)
            bg_img -= 24.0 * d_f
            bg_extra += 0.65 * d_f

        # Static sculpted pollen grains (exine shells)
        grains = self._grain_polygons(sim, origin, scale, h, w)
        if grains:
            g_outer = [g[3] for g in grains]
            g_inner = [g[4] for g in grains]
            g_core = [g[5] for g in grains]

            g_mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_mask_u8, g_outer, 255, lineType=cv2.LINE_AA)
            g_mask = g_mask_u8.astype(f32) * (1.0 / 255.0)
            g_inv_mask = (1.0 - g_mask).astype(f32)

            g_dome_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_dome_u8, g_outer, 135, lineType=cv2.LINE_AA)
            cv2.fillPoly(g_dome_u8, g_inner, 215, lineType=cv2.LINE_AA)
            cv2.fillPoly(g_dome_u8, g_core, 255, lineType=cv2.LINE_AA)
            g_dome = fast_blur(g_dome_u8, max(0.9, 1.3 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            g_inner_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_inner_u8, g_inner, 255, lineType=cv2.LINE_AA)
            g_inner_f = fast_blur(g_inner_u8, max(0.8, 1.1 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            # Thick sculpted dark outer exine wall + subtle secondary inner intine ring
            g_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_w = max(2, int(round(2.7 * scale)))
            cv2.polylines(g_rim_u8, g_outer, True, 255, rim_w, lineType=cv2.LINE_AA)
            g_rim_f = fast_blur(g_rim_u8, max(0.5, 0.52 * scale)).astype(f32) * (1.0 / 255.0)

            g_int_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(g_int_u8, g_inner, True, 255, max(1, int(round(1.3 * scale))),
                          lineType=cv2.LINE_AA)
            g_int_f = fast_blur(g_int_u8, max(0.45, 0.5 * scale)).astype(f32) * (1.0 / 255.0) * g_mask

            ex_med = self._slice_tile(med_entry, h, w, ox_px + 37, oy_px + 71)
            ex_fine = self._slice_tile(fine_entry, h, w, ox_px + 19, oy_px + 53)

            grain_val = (
                58.0
                + 28.0 * g_inner_f
                - 32.0 * g_rim_f
                - 17.0 * g_int_f
                - 21.0 * ex_med
                + 15.0 * ex_fine
            )
            grain_val = np.clip(grain_val, 18.0, 142.0).astype(f32)
            # Pre-multiply grain_val * g_mask and outer rim darkening for 1-step blend!
            g_premul = (grain_val * g_mask - 24.0 * g_rim_f * (1.0 - 0.5 * g_mask)).astype(f32)
            g_extra = (1.25 * g_dome + 0.65 * g_rim_f).astype(f32)
            g_data = (g_inv_mask, g_premul, g_extra)
        else:
            g_data = None

        payload = (bg_img, bg_extra, g_data)
        self._static_bf_cache = (key, payload)
        return payload

    def _get_static_ca(self, sim, origin: tuple[float, float],
                       scale: float, shape: tuple[int, int]):
        """Cached static pollen grain mask and exine autofluorescence ring."""
        key = (round(origin[0], 3), round(origin[1], 3), round(scale, 4), shape)
        cached = self._static_ca_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        h, w = shape
        ox, oy = origin
        f32 = np.float32
        ox_px = int(round(ox * scale))
        oy_px = int(round(oy * scale))

        grains = self._grain_polygons(sim, origin, scale, h, w)
        if not grains:
            payload = (None, None)
        else:
            g_outer = [g[3] for g in grains]
            g_mask_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(g_mask_u8, g_outer, 255, lineType=cv2.LINE_AA)
            g_atten = (1.0 - 0.88 * (g_mask_u8.astype(f32) * (1.0 / 255.0))).astype(f32)

            ex_ring = np.zeros((h, w), dtype=np.uint8)
            ring_w = max(1, int(round(1.5 * scale)))
            for i, _, _, outer, _, _ in grains:
                val = int(round(255 * np.clip(0.85 * float(sim._expr[i]), 0.4, 1.0)))
                cv2.polylines(ex_ring, [outer], True, val, ring_w, lineType=cv2.LINE_AA)
            ex_f = fast_blur(ex_ring, max(0.65, 0.75 * scale)).astype(f32) * (1.0 / 255.0)
            fine_entry = self._get_tiled(self._fine_base, self._fine_cache, scale, h, w)
            ex_tex = self._slice_tile(fine_entry, h, w, ox_px + 19, oy_px + 53)
            ex_auto = (18.0 * ex_f * (1.0 + 0.18 * ex_tex)).astype(f32)
            payload = (g_atten, ex_auto)

        self._static_ca_cache = (key, payload)
        return payload

    def _visible_tubes(self, sim, origin: tuple[float, float],
                       scale: float, h: int, w: int):
        ox, oy = origin
        tubes = []
        pad = 24.0 * scale
        min_step = max(1.8, 2.8 / max(scale, 1.0))
        for i in range(sim.n_tubes):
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
            r_vp = max(1.2, r_world * scale)
            clear_zone_world = max(7.0, 1.45 * float(sim._tube_widths[i]))
            geom = _tube_polygons(
                pts_d, s_d, r_vp, float(sim._wall_phase[i]), clear_zone_world
            )
            if geom is None:
                continue
            tubes.append((i, pts_d, s_d, r_vp, geom))
        return tubes

    # ──────────────────────────────────────────────────────────
    # Mode 0: Brightfield / Phase-Contrast
    # ──────────────────────────────────────────────────────────

    def render_brightfield(self, sim, origin: tuple[float, float],
                           scale: float, shape: tuple[int, int]) -> np.ndarray:
        h, w = shape
        ox, oy = origin
        f32 = np.float32

        bg_img, bg_extra, g_data = self._get_static_bf(sim, origin, scale, shape)
        img = bg_img.copy()
        extra = bg_extra.copy()

        tubes = self._visible_tubes(sim, origin, scale, h, w)
        if tubes:
            cyto_bf_entry, _ = self._get_cyto_tiles(scale, h, w)
            ox_px = int(round(ox * scale))
            oy_px = int(round(oy * scale))

            outer_polys = []
            mid_polys = []
            core_polys = []
            shank_polys = []
            for _, _, _, _, (op, mp, cp, sp, _) in tubes:
                outer_polys.append(op)
                mid_polys.append(mp)
                core_polys.append(cp)
                if sp is not None:
                    shank_polys.append(sp)

            # Tight bounding box of all visible tubes so per-pixel ops only touch tube ROI
            all_x_min = min(int(p[:, 0].min()) for p in outer_polys)
            all_x_max = max(int(p[:, 0].max()) for p in outer_polys)
            all_y_min = min(int(p[:, 1].min()) for p in outer_polys)
            all_y_max = max(int(p[:, 1].max()) for p in outer_polys)
            pad_px = max(6, int(np.ceil(4.0 * scale)))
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
                cv2.fillPoly(t_u8, outer_r, 80, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, mid_r, 178, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, core_r, 255, lineType=cv2.LINE_AA)

                mask_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(mask_u8, outer_r, 255, lineType=cv2.LINE_AA)
                mask_f = mask_u8.astype(f32) * (1.0 / 255.0)
                t_tube = fast_blur(t_u8, max(0.6, 0.75 * scale)).astype(f32) * (1.0 / 255.0) * mask_f

                if shank_r:
                    gran_u8 = np.zeros((rh, rw), dtype=np.uint8)
                    cv2.fillPoly(gran_u8, shank_r, 255, lineType=cv2.LINE_AA)
                    gran_mask = fast_blur(gran_u8, max(0.5, 0.72 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                else:
                    gran_mask = np.zeros((rh, rw), dtype=f32)

                clear_mask = np.clip(mask_f - gran_mask, 0.0, 1.0)

                stream_px = int(round(sim._time * 0.45 * scale))
                cyto_delta = self._slice_tile(cyto_bf_entry, rh, rw, ox_px + rx0 - stream_px, oy_px + ry0)

                wall_u8 = np.zeros((rh, rw), dtype=np.uint8)
                wall_w = max(1, int(round(1.15 * scale)))
                cv2.polylines(wall_u8, outer_r, True, 255, wall_w, lineType=cv2.LINE_AA)
                wall_f = fast_blur(wall_u8, max(0.35, 0.32 * scale)).astype(f32) * (1.0 / 255.0)

                inner_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.polylines(inner_u8, mid_r, True, 255, max(1, int(round(0.9 * scale))),
                              lineType=cv2.LINE_AA)

                roi_img = img[ry0:ry1, rx0:rx1]
                roi_extra = extra[ry0:ry1, rx0:rx1]

                roi_img += (
                    t_tube * (-11.0 + 12.5 * clear_mask)
                    + cyto_delta * gran_mask
                    + inner_u8.astype(f32) * (11.0 / 255.0) * mask_f
                    - 68.0 * wall_f
                )
                roi_extra += 0.52 * t_tube + 0.42 * wall_f

                # Callose plugs across older tube shafts
                plug_edge = None
                plug_core = None
                for i, pts_d, s_d, r_vp, _ in tubes:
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
                        half_th = max(1.1, 1.35 * scale)
                        half_w = r_vp * 0.90
                        c_quad = np.array([
                            pr - n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w - t_vec * half_th,
                            pr + n_vec * half_w + t_vec * half_th,
                            pr - n_vec * half_w + t_vec * half_th,
                        ], dtype=np.float32)
                        cv2.fillPoly(plug_core, [np.rint(c_quad).astype(np.int32)], 255,
                                     lineType=cv2.LINE_AA)
                        p1a = tuple(np.rint(pr - n_vec * half_w - t_vec * half_th).astype(int))
                        p1b = tuple(np.rint(pr + n_vec * half_w - t_vec * half_th).astype(int))
                        p2a = tuple(np.rint(pr - n_vec * half_w + t_vec * half_th).astype(int))
                        p2b = tuple(np.rint(pr + n_vec * half_w + t_vec * half_th).astype(int))
                        ew = max(1, int(round(0.85 * scale)))
                        cv2.line(plug_edge, p1a, p1b, 255, ew, lineType=cv2.LINE_AA)
                        cv2.line(plug_edge, p2a, p2b, 255, ew, lineType=cv2.LINE_AA)

                if plug_core is not None:
                    pc_f = fast_blur(plug_core, max(0.4, 0.45 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    pe_f = fast_blur(plug_edge, max(0.35, 0.35 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    roi_img += 34.0 * pc_f - 56.0 * pe_f
                    roi_extra += 0.35 * pc_f

        # Composite cached sculpted pollen grains on top of tube origin
        if g_data is not None:
            g_inv_mask, g_premul, g_extra = g_data
            img *= g_inv_mask
            img += g_premul
            extra += g_extra

        # Phase-contrast bright refractive halo: blur(T) - T
        halo = fast_blur(extra, max(1.1, self.HALO_WORLD * scale)) - extra
        np.maximum(halo, 0.0, out=halo)
        img += self.PHASE_HALO * halo

        img *= self._illum_field((h, w))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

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
            _, ves_ca_entry = self._get_cyto_tiles(scale, h, w)
            ox_px = int(round(ox * scale))
            oy_px = int(round(oy * scale))
            stream_px = int(round(sim._time * 0.45 * scale))

            ca_amp_pulse = (
                0.5
                + 0.5 * sim._osc_scale
                * np.sin(sim._osc_phase + sim._ca_phase_lead)
            ) * sim._ca_amp_scale

            outer_polys = []
            mid_polys = []
            core_polys = []
            for _, _, _, _, (op, mp, cp, _, _) in tubes:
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

                t_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(t_u8, outer_r, 115, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, mid_r, 200, lineType=cv2.LINE_AA)
                cv2.fillPoly(t_u8, core_r, 255, lineType=cv2.LINE_AA)

                mask_u8 = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(mask_u8, outer_r, 255, lineType=cv2.LINE_AA)
                mask_f = fast_blur(mask_u8, max(0.45, 0.45 * scale)).astype(f32) * (1.0 / 255.0)
                cyl_prof = fast_blur(t_u8, max(0.65, 0.75 * scale)).astype(f32) * (1.0 / 255.0) * mask_f

                expr_u8 = np.zeros((rh, rw), dtype=np.uint8)
                for idx_t, (i, _, _, _, _) in enumerate(tubes):
                    e = float(sim._expr[i])
                    cv2.fillPoly(expr_u8, [outer_r[idx_t]],
                                 int(round(np.clip(e / 1.4, 0.2, 1.0) * 255)),
                                 lineType=cv2.LINE_AA)
                expr_f = expr_u8.astype(f32) * (1.4 / 255.0)

                base_shank = 15.0 + 72.0 * float(sim._ca_base) * float(sim._ca_amp_scale)
                signal = base_shank * cyl_prof * expr_f * ves_mod

                # Subtle callose plug local fluorescence enhancement
                plug_u8 = None
                for i, pts_d, s_d, r_vp, _ in tubes:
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
                    pf = fast_blur(plug_u8, max(0.5, 0.6 * scale)).astype(f32) * (1.0 / 255.0) * mask_f
                    signal += 20.0 * pf * float(sim._ca_amp_scale)

                # Tip-focused Ca2+ apical dome gradient (confined inside tube cytoplasm)
                tip_sig = np.zeros((rh, rw), dtype=f32)
                sigma_dome = decay_vp * 0.56
                inv_2s2 = np.float32(1.0 / (2.0 * sigma_dome * sigma_dome))
                inv_dec = np.float32(1.0 / decay_vp)
                box_r = int(np.ceil(3.4 * decay_vp))

                for i, _, _, r_vp, (_, _, _, _, (tip_vp, _, _, _)) in tubes:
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
                    local_ves = 1.0 + 0.16 * (ves_mod[y0:y1, x0:x1] - 1.0) * np.clip(
                        d / (1.4 * r_vp + 1e-3), 0.0, 1.0
                    )

                    peak = (210.0 * float(ca_amp_pulse[i]) + 36.0) * float(sim._expr[i])
                    blob = peak * grad * dome_fill * local_ves
                    np.maximum(tip_sig[y0:y1, x0:x1], blob, out=tip_sig[y0:y1, x0:x1])

                signal += tip_sig
                if g_atten is not None:
                    signal *= g_atten[ry0:ry1, rx0:rx1]

                glow = fast_blur(signal, max(1.5, self.GLOW_WORLD * scale))
                img[ry0:ry1, rx0:rx1] += signal + self.GLOW_GAIN * glow

        img *= self._illum_field((h, w))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
