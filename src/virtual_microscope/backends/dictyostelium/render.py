"""Fast viewport-space photorealistic renderer for Dictyostelium discoideum.

Renders three authentic microscopy modalities directly into viewport pixels:
  - mode 0 (dark-field): authentic low-magnification dark-field microscopy of
    starving D. discoideum on charcoal agar — dense granular carpet of tiny
    resolvable bright-speckled amoebae, concentric/spiral optical-density cAMP
    wave bands modulated across the cellular lawn (synchronized cell rounding
    vs. elongation), fine lacy branching dendritic aggregation streams made of
    granular head-to-tail amoebae, and luminous multi-layered cell mounds.
  - mode 1 (GFP): widefield Lifeact/cytosolic GFP epifluorescence aligned with
    the granular amoeba population, dendritic streams, and luminous mounds,
    resolving polarized leading-edge actin crescents and nuclear exclusion at
    high magnification.
  - mode 2 (cAMP reporter): Flamindo2/Epac-camps widefield fluorescence showing
    causal outward-propagating spiral/target cAMP waves illuminating the dense
    granular amoeba lawn, dendritic streams, and pulsing aggregation mounds.
"""

from __future__ import annotations

import cv2
import numpy as np


# ── Fast O(N) pyramid Gaussian blur ───────────────────────────────────────────

def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a float32 image with ~O(N) cost for any sigma."""
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ── Module-level cached world-space periodic noise & granular lawn tiles ──────

_TILE_WORLD_PX = 256.0
_TILE_BASE_RES = 2.0  # 512x512 base periodic tiles
_BASE_TILES: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
_SCALED_TILES: dict[
    tuple[float, int, int],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int],
] = {}

_HOT_SEED = 20261215
_HOT_FRACTION = 1.4e-4
_HOT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_base_tiles() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (fine, med, coarse, warp, lawn_speckle) periodic tiles."""
    global _BASE_TILES
    if _BASE_TILES is None:
        rng = np.random.default_rng(20260711)
        n = int(_TILE_WORLD_PX * _TILE_BASE_RES)
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        def _make_tile(sig_world: float, bandpass_lo: float = 0.0) -> np.ndarray:
            sig = sig_world * _TILE_BASE_RES
            filt = np.exp(-2.0 * (np.pi * sig) ** 2 * k2)
            if bandpass_lo > 0.0:
                sig_lo = bandpass_lo * _TILE_BASE_RES
                filt = filt * (1.0 - np.exp(-2.0 * (np.pi * sig_lo) ** 2 * k2))
            raw = rng.standard_normal((n, n))
            t = np.real(np.fft.ifft2(np.fft.fft2(raw) * filt))
            t = (t - t.mean()) / (t.std() + 1e-6)
            return t.astype(np.float32)

        fine = _make_tile(0.45)
        med = _make_tile(1.10, bandpass_lo=5.0)
        coarse = _make_tile(36.0)
        warp = _make_tile(42.0)

        # Dense sub-resolved & resolvable granular amoeba lawn speckle tile
        # (thousands of tiny bright-speckled individual Dictyostelium cells on agar)
        lawn = np.zeros((n, n), dtype=np.float32)
        n_specks = 4200
        sx = rng.integers(0, n, size=n_specks)
        sy = rng.integers(0, n, size=n_specks)
        sa = np.clip(rng.lognormal(-0.35, 0.55, size=n_specks), 0.18, 2.2).astype(np.float32)
        np.add.at(lawn, (sy, sx), sa)
        # Add sparse slightly larger individual amoebae specks (2-3 px)
        for _ in range(520):
            cx = int(rng.integers(0, n))
            cy = int(rng.integers(0, n))
            ang = float(rng.uniform(0, 180))
            ax1 = int(rng.integers(1, 3))
            ax2 = 1
            amp = float(rng.uniform(0.55, 1.45))
            cv2.ellipse(lawn, (cx, cy), (ax1, ax2), ang, 0, 360, amp, -1, lineType=cv2.LINE_AA)
        lawn = cv2.GaussianBlur(lawn, (0, 0), 0.58, borderType=cv2.BORDER_REFLECT)
        lawn = np.clip(lawn / (np.percentile(lawn, 99.0) + 1e-5), 0.0, 1.8).astype(np.float32)

        _BASE_TILES = (fine, med, coarse, warp, lawn)
    return _BASE_TILES


def _get_tiled_textures(
    scale: float, h: int, w: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return pre-tiled (fine, med, coarse, lawn, period_n) for O(1) viewport slicing."""
    key = (round(float(scale), 3), h, w)
    cached = _SCALED_TILES.get(key)
    if cached is not None:
        return cached
    fine_b, med_b, coarse_b, _, lawn_b = _get_base_tiles()
    n_out = max(32, int(round(_TILE_WORLD_PX * scale)))
    interp = cv2.INTER_AREA if scale < _TILE_BASE_RES else cv2.INTER_LINEAR
    fine = cv2.resize(fine_b, (n_out, n_out), interpolation=interp).astype(np.float32)
    med = cv2.resize(med_b, (n_out, n_out), interpolation=interp).astype(np.float32)
    coarse = cv2.resize(coarse_b, (n_out, n_out), interpolation=interp).astype(np.float32)
    lawn = cv2.resize(lawn_b, (n_out, n_out), interpolation=interp).astype(np.float32)
    # Preserve crisp speckle variance after INTER_AREA downsampling at 10x
    if scale < _TILE_BASE_RES:
        lawn = np.clip(lawn * np.float32(1.45), 0.0, 1.8)

    rep_y = (h + n_out - 1) // n_out + 1
    rep_x = (w + n_out - 1) // n_out + 1
    entry = (
        np.tile(fine, (rep_y, rep_x)),
        np.tile(med, (rep_y, rep_x)),
        np.tile(coarse, (rep_y, rep_x)),
        np.tile(lawn, (rep_y, rep_x)),
        n_out,
    )
    if len(_SCALED_TILES) > 8:
        _SCALED_TILES.clear()
    _SCALED_TILES[key] = entry
    return entry


def _slice_tile(
    tiled: np.ndarray, period_n: int, origin_x: float, origin_y: float, scale: float, h: int, w: int
) -> np.ndarray:
    """Zero-copy world-anchored viewport slice of a pre-tiled periodic texture."""
    ox = int(round(origin_x * scale)) % period_n
    oy = int(round(origin_y * scale)) % period_n
    return tiled[oy:oy + h, ox:ox + w]


def _soft_compress(img: np.ndarray, knee: float = 192.0, ceiling: float = 248.0) -> np.ndarray:
    """Gentle photographic highlight shoulder above `knee`."""
    over = np.maximum(img - knee, 0.0)
    span = max(ceiling - knee, 1.0)
    return np.where(img > knee, knee + span * np.tanh(over / span), img)


class DictyosteliumRenderer:
    """Photorealistic dark-field, GFP, and cAMP-reporter renderer."""

    DF_BG = 26.0
    GFP_BG = 3.5
    CAMP_BG = 4.0

    # Contour sampling angles (18 pts — organic amoeboid silhouette, faster cv2 draw)
    _N_PTS = 18
    _THETA = np.linspace(0.0, 2.0 * np.pi, _N_PTS, endpoint=False, dtype=np.float32)
    _COS_T = np.cos(_THETA)
    _SIN_T = np.sin(_THETA)
    _FRONT_MASK = np.clip((_COS_T - 0.30) / 0.70, 0.0, 1.0) ** 1.6
    _TIP_MASK = np.clip((_COS_T - 0.65) / 0.35, 0.0, 1.0) ** 2
    _FLARE_MASK = np.exp(-0.5 * ((_COS_T - 0.62) / 0.28) ** 2)
    _FRONT_ARC_IDX = np.array([15, 16, 17, 0, 1, 2, 3], dtype=np.int32)

    def __init__(self, seed: int = 42):
        self._seed = seed
        rng = np.random.default_rng(seed + 9091)
        self._vig_center = (
            float(rng.uniform(-0.14, 0.14)),
            float(rng.uniform(-0.14, 0.14)),
        )
        self._vig_cache: dict[tuple[int, int, float], np.ndarray] = {}
        self._oblique_cache: dict[tuple[int, int], np.ndarray] = {}
        self._dendrite_cache: dict[tuple, np.ndarray] = {}
        # Deterministic micro-amoeba companion offsets around each real agent (purely visual)
        self._comp_rng_seed = seed + 44123
        self._comp_offsets: np.ndarray | None = None
        self._comp_n = 0

    def get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Fixed camera hot-pixel locations and amplitudes at nominal 50 ms."""
        if shape not in _HOT_CACHE:
            rng = np.random.default_rng(_HOT_SEED + shape[0] * 17 + shape[1])
            n = max(1, int(_HOT_FRACTION * shape[0] * shape[1]))
            idx = rng.choice(shape[0] * shape[1], n, replace=False)
            amp = rng.uniform(10.0, 32.0, n).astype(np.float32)
            _HOT_CACHE[shape] = (idx, amp)
        return _HOT_CACHE[shape]

    def _vignette(self, h: int, w: int, strength: float) -> np.ndarray:
        key = (h, w, round(strength, 3))
        v = self._vig_cache.get(key)
        if v is None:
            cx, cy = self._vig_center
            yy = (np.arange(h, dtype=np.float32) - h * 0.5) / (h * 0.5) - cy
            xx = (np.arange(w, dtype=np.float32) - w * 0.5) / (w * 0.5) - cx
            r2 = yy[:, None] ** 2 + xx[None, :] ** 2
            v = np.clip(1.0 - strength * r2, 0.72, 1.04).astype(np.float32)
            self._vig_cache[key] = v
        return v

    def _oblique_gradient(self, h: int, w: int) -> np.ndarray:
        """Subtle smooth oblique dark-field condenser scatter gradient."""
        key = (h, w)
        g = self._oblique_cache.get(key)
        if g is None:
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
            r2 = (xx[None, :] - self._vig_center[0]) ** 2 + (yy[:, None] - self._vig_center[1]) ** 2
            g = (4.5 * np.exp(-0.55 * r2) - 1.4 * xx[None, :] * 0.35 + 1.0 * yy[:, None] * 0.25).astype(np.float32)
            self._oblique_cache[key] = g
        return g

    def _get_companion_offsets(self, n_cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-agent companion micro-amoeba offsets (7 moving companions/agent -> lush tributaries)."""
        if self._comp_offsets is None or self._comp_n != n_cells:
            rng = np.random.default_rng(self._comp_rng_seed)
            # (n_cells, 7): along-axis offset, cross-axis offset, brightness
            k_comp = 7
            du = rng.normal(0.0, 6.8, size=(n_cells, k_comp)).astype(np.float32)
            dv = rng.normal(0.0, 3.8, size=(n_cells, k_comp)).astype(np.float32)
            amp = rng.uniform(0.45, 1.12, size=(n_cells, k_comp)).astype(np.float32)
            self._comp_offsets = (du, dv, amp)
            self._comp_n = n_cells
        return self._comp_offsets

    # ── Causal Multi-Band Optical-Density cAMP Wave Field ─────────────────────

    def _eval_darkfield_wave_bands(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        h: int,
        w: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Voronoi-annihilating concentric/spiral optical-density wave bands.

        Returns ``(wave_band, mound_prox)`` in [0, 1] at viewport resolution (~1.5 ms).
        Wave rings originate strictly at real aggregation mound centers (and SLM
        optogenetic spots), travel smoothly outward with ``sim._time``, and
        annihilate seamlessly along territory boundaries between neighboring mounds.
        """
        hh, hw = max(48, h // 4), max(48, w // 4)
        fov_w = w / float(scale)
        fov_h = h / float(scale)

        wx = origin_x + (np.arange(hw, dtype=np.float32) + 0.5) * (fov_w / hw)
        wy = origin_y + (np.arange(hh, dtype=np.float32) + 0.5) * (fov_h / hh)
        gx, gy = np.meshgrid(wx, wy)

        # Organic terrain distortion so wave rings feel like living cellular agar
        _, _, _, warp_tile, _ = _get_base_tiles()
        wn = warp_tile.shape[0]
        wx_i = (np.round(wx * _TILE_BASE_RES).astype(np.int32)) % wn
        wy_i = (np.round(wy * _TILE_BASE_RES).astype(np.int32)) % wn
        w_noise = warp_tile[np.ix_(wy_i, wx_i)] * np.float32(9.5)
        gxr = gx + w_noise
        gyr = gy - w_noise * np.float32(0.82)

        # Gather active pacemaker mound centers
        ax_arr = getattr(sim, "_pacemaker_anchor_x", None)
        ay_arr = getattr(sim, "_pacemaker_anchor_y", None)
        centers: list[tuple[float, float, float]] = []
        if ax_arr is not None and len(ax_arr) > 0:
            periods = getattr(sim, "_pulse_periods", np.full(len(ax_arr), 10.0))
            for i in range(len(ax_arr)):
                centers.append((float(ax_arr[i]), float(ay_arr[i]), float(periods[i])))

        if not centers:
            z = np.zeros((h, w), dtype=np.float32)
            return z, z

        n_c = len(centers)
        dists = np.empty((n_c, hh, hw), dtype=np.float32)
        angles = np.empty((n_c, hh, hw), dtype=np.float32)
        for k_i, (sx, sy, _) in enumerate(centers):
            dx = gxr - np.float32(sx)
            dy = gyr - np.float32(sy)
            dists[k_i] = np.hypot(dx, dy)
            angles[k_i] = np.arctan2(dy, dx)

        # Smooth Voronoi territory assignment (waves cleanly annihilate at borders!)
        if n_c == 1:
            terr = np.ones((1, hh, hw), dtype=np.float32)
            min_d = dists[0]
        else:
            d2 = dists * dists
            temp = np.float32((sim.width / 16.0) ** 2)
            scaled = -d2 / temp
            scaled -= scaled.max(axis=0, keepdims=True)
            exps = np.exp(np.clip(scaled, -40.0, 0.0))
            terr = exps / np.maximum(exps.sum(axis=0, keepdims=True), 1e-6)
            min_d = dists.min(axis=0)

        # Causal outward-expanding wave envelope: grows smoothly from mounds as sim._time advances
        t_now = float(sim._time)
        # Wavelength ~ 42 world px -> 4-5 crisp organic concentric darkfield bands per territory
        lam_w = np.float32(42.0)
        k_wave = np.float32(2.0 * np.pi / float(lam_w))
        max_reach = np.float32(max(30.0, 22.0 + t_now * float(sim._wave_speed) * 0.60))
        onset = np.float32(np.clip(0.38 + t_now / 14.0, 0.38, 1.0))

        band_half = np.zeros((hh, hw), dtype=np.float32)
        for k_i, (_, _, per) in enumerate(centers):
            d_k = dists[k_i]
            omega = np.float32(2.0 * np.pi / max(float(per) * 0.55, 3.0))
            chir = np.float32(0.45 if (k_i % 2 == 1) else -0.18)
            phase = k_wave * d_k - omega * np.float32(t_now) + chir * angles[k_i]
            raw_w = np.float32(0.5) + np.float32(0.5) * np.cos(phase)
            sharp_w = np.power(raw_w, np.float32(1.30))

            reach = np.clip((max_reach - d_k) / np.float32(30.0), 0.0, 1.0)
            outer_fade = np.exp(-np.square(d_k / np.float32(sim.width * 0.44)))
            core_clear = np.clip((d_k - np.float32(15.0)) / np.float32(18.0), 0.0, 1.0)
            band_half += terr[k_i] * sharp_w * reach * outer_fade * core_clear

        band_half *= onset

        # Include SLM optogenetic cAMP deposit if active
        if (sim._slm_mask is not None) and float(np.max(sim._camp)) > 1e-4:
            camp_src = cv2.GaussianBlur(
                sim._camp.astype(np.float32), (0, 0), 1.25, borderType=cv2.BORDER_REFLECT
            )
            fs = float(sim._field_scale)
            map_x = (wx / fs - 0.5).astype(np.float32)[None, :].repeat(hh, axis=0)
            map_y = (wy / fs - 0.5).astype(np.float32)[:, None].repeat(hw, axis=1)
            camp_vp = cv2.remap(
                camp_src, map_x, map_y,
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT,
            )
            camp_norm = 1.0 - np.exp(-np.maximum(camp_vp, 0.0) / 5.0)
            band_half = np.maximum(band_half, camp_norm * np.float32(0.95))

        mound_prox_half = np.exp(-np.square(min_d / np.float32(160.0))).astype(np.float32)
        band_vp = cv2.resize(band_half, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        prox_vp = cv2.resize(mound_prox_half, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        return np.clip(band_vp, 0.0, 1.0), np.clip(prox_vp, 0.0, 1.0)

    def compute_wave_field_viewport(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        h: int,
        w: int,
        include_precursor: bool = False,
    ) -> np.ndarray:
        """Backwards-compatible causal cAMP wave field accessor."""
        band, _ = self._eval_darkfield_wave_bands(sim, origin_x, origin_y, scale, h, w)
        return band

    # ── Lacy Radial Dendritic Stream Skeleton (anchored to mounds) ────────────

    def _get_mound_dendrites(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        h: int,
        w: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cached fine branching dendritic stream network + granular aligned amoebae."""
        ax_arr = getattr(sim, "_pacemaker_anchor_x", None)
        ay_arr = getattr(sim, "_pacemaker_anchor_y", None)
        if ax_arr is None or len(ax_arr) == 0:
            z = np.zeros((h, w), dtype=np.float32)
            return z, z

        centers_key = tuple((round(float(ax_arr[i]), 1), round(float(ay_arr[i]), 1)) for i in range(len(ax_arr)))
        key = (centers_key, round(origin_x, 2), round(origin_y, 2), round(scale, 3), h, w)
        cached = self._dendrite_cache.get(key)
        if cached is not None:
            return cached

        canvas = np.zeros((h, w), dtype=np.float32)
        specks = np.zeros((h, w), dtype=np.float32)
        rng = np.random.default_rng(self._seed + 88211)
        all_cx = np.asarray(ax_arr, dtype=np.float32)
        all_cy = np.asarray(ay_arr, dtype=np.float32)

        for mi in range(len(ax_arr)):
            mx, my = float(ax_arr[mi]), float(ay_arr[mi])
            n_trunks = 20
            base_angs = np.linspace(0.0, 2.0 * np.pi, n_trunks, endpoint=False)
            base_angs += rng.uniform(-0.14, 0.14, n_trunks)

            queue: list[tuple[float, float, float, float, float, int]] = []
            for ang in base_angs:
                max_len = float(rng.uniform(125.0, 220.0))
                queue.append((mx, my, float(ang), max_len, 1.0, 0))

            while queue:
                x0, y0, ang, seg_total, strength, depth = queue.pop()
                steps = max(8, int(seg_total / 6.5))
                ds = seg_total / steps
                pts = [(x0, y0)]
                cx_p, cy_p, cur_a = x0, y0, ang
                for st in range(1, steps + 1):
                    cur_a += float(rng.normal(0.0, 0.15))
                    cx_p += float(np.cos(cur_a)) * ds
                    cy_p += float(np.sin(cur_a)) * ds
                    if len(ax_arr) > 1:
                        d_self = float(np.hypot(cx_p - mx, cy_p - my))
                        d_all = np.hypot(all_cx - cx_p, all_cy - cy_p)
                        d_all[mi] = 1e9
                        if d_self > float(d_all.min()) + 14.0:
                            break
                    pts.append((cx_p, cy_p))
                    if depth < 2 and st > 2 and st < steps - 2 and rng.random() < (0.28 if depth == 0 else 0.18):
                        fork_sgn = 1.0 if rng.random() < 0.5 else -1.0
                        fork_ang = cur_a + fork_sgn * float(rng.uniform(0.32, 0.72))
                        rem = max(24.0, (seg_total - st * ds) * float(rng.uniform(0.55, 0.88)))
                        queue.append((cx_p, cy_p, fork_ang, rem, strength * 0.72, depth + 1))

                if len(pts) < 2:
                    continue
                pts_a = np.asarray(pts, dtype=np.float32)
                vp = np.empty_like(pts_a)
                vp[:, 0] = (pts_a[:, 0] - origin_x) * scale
                vp[:, 1] = (pts_a[:, 1] - origin_y) * scale
                if (vp[:, 0].max() < -6 or vp[:, 0].min() > w + 6
                        or vp[:, 1].max() < -6 or vp[:, 1].min() > h + 6):
                    continue

                n_s = len(vp) - 1
                for k_s in range(n_s):
                    frac = k_s / max(n_s, 1)
                    val = float(strength * (1.0 - 0.62 * frac))
                    th = max(1, int(round((1.45 - 0.65 * frac) * (0.78 if depth > 0 else 1.0) * min(scale, 2.0))))
                    x1f, y1f = float(vp[k_s, 0]), float(vp[k_s, 1])
                    x2f, y2f = float(vp[k_s + 1, 0]), float(vp[k_s + 1, 1])
                    cv2.line(
                        canvas,
                        (int(round(x1f)), int(round(y1f))),
                        (int(round(x2f)), int(round(y2f))),
                        val, th, lineType=cv2.LINE_AA,
                    )
                    # Sprinkle crisp individual bright-speckled elongated amoebae along branch
                    seg_ang = float(np.degrees(np.arctan2(y2f - y1f, x2f - x1f)))
                    n_sp = 2 if depth == 0 else 1
                    for _ in range(n_sp):
                        u_t = float(rng.random())
                        j_lat = float(rng.normal(0.0, (1.4 + 2.0 * frac) * scale))
                        nx_v = -(y2f - y1f)
                        ny_v = (x2f - x1f)
                        nl = float(np.hypot(nx_v, ny_v)) + 1e-5
                        sx_p = x1f + u_t * (x2f - x1f) + (nx_v / nl) * j_lat
                        sy_p = y1f + u_t * (y2f - y1f) + (ny_v / nl) * j_lat
                        if 1.0 <= sx_p < w - 1.0 and 1.0 <= sy_p < h - 1.0:
                            sp_amp = float(val * rng.uniform(0.55, 1.35))
                            a1 = max(1, int(round(rng.uniform(1.1, 2.1) * scale)))
                            a2 = max(1, int(round(rng.uniform(0.55, 0.95) * scale)))
                            cv2.ellipse(
                                specks,
                                (int(round(sx_p)), int(round(sy_p))),
                                (a1, a2),
                                seg_ang + float(rng.normal(0.0, 14.0)),
                                0, 360, sp_amp, -1, lineType=cv2.LINE_AA,
                            )

        # Soft faint background agar chemotactic trails (never frozen fake cells!)
        canvas = fast_blur(canvas, max(0.85, 1.10 * scale))
        specks = fast_blur(specks, max(0.65, 0.72 * scale))
        entry = (canvas, specks)
        if len(self._dendrite_cache) > 6:
            self._dendrite_cache.clear()
        self._dendrite_cache[key] = entry
        return entry

    # ── Vectorized organic polarized amoeboid contours ────────────────────────

    def _compute_contours(
        self,
        sim,
        idx: np.ndarray,
        origin_x: float,
        origin_y: float,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized polarized amoeboid contours in viewport pixel coords."""
        cx_vp = ((sim._cell_x[idx] - origin_x) * scale).astype(np.float32)
        cy_vp = ((sim._cell_y[idx] - origin_y) * scale).astype(np.float32)

        elong = sim._cell_elongation[idx].astype(np.float32)
        angle = sim._cell_orient[idx].astype(np.float32)
        phase = sim._pseudo_phase[idx].astype(np.float32)
        # Authentic micro-scale amoeba size: crisp elongated cells at 10x,
        # rich resolvable polarized amoeboid silhouettes at 20x/40x
        size_scale = 0.62 if scale <= 1.25 else 0.86
        base_r = (sim._cell_size[idx] * sim._cell_body_scale[idx] * size_scale).astype(np.float32)

        major_w = base_r * (0.94 + 0.65 * elong)
        minor_w = base_r * (0.74 - 0.28 * elong)
        major_vp = major_w * float(scale)
        minor_vp = minor_w * float(scale)

        amp2 = sim._cell_amp2[idx].astype(np.float32)[:, None]
        amp3 = sim._cell_amp3[idx].astype(np.float32)[:, None]
        ph2 = sim._cell_ph2[idx].astype(np.float32)[:, None]
        ph3 = sim._cell_ph3[idx].astype(np.float32)[:, None]

        e = elong[:, None]
        ph = phase[:, None]
        th = self._THETA[None, :]
        c = self._COS_T[None, :]
        s = self._SIN_T[None, :]
        fmask = self._FRONT_MASK[None, :]
        tmask = self._TIP_MASK[None, :]
        flare = self._FLARE_MASK[None, :]

        width_prof = (
            1.0
            + e * (0.24 * flare + 0.14 * c - 0.24 * np.clip(-c, 0.0, 1.0) ** 1.4)
        )
        scallop = fmask * e * (
            0.10 * np.sin(4.0 * th + ph)
            + 0.06 * np.cos(6.0 * th - 0.8 * ph)
        )
        tip_blunt = 1.0 - 0.10 * e * tmask
        veg_w = 1.0 - 0.65 * e
        veg_lobes = veg_w * (
            amp2 * np.cos(2.0 * th + ph2 + 0.35 * ph)
            + amp3 * np.cos(3.0 * th + ph3 - 0.45 * ph)
        )
        rear_ext = np.clip(-c, 0.0, 1.0) ** 2 * e * 0.10

        u = major_vp[:, None] * (c * (tip_blunt + scallop + veg_lobes + rear_ext))
        v = minor_vp[:, None] * (s * width_prof * (1.0 + 0.50 * veg_lobes + 0.55 * scallop))

        cos_a = np.cos(angle)[:, None]
        sin_a = np.sin(angle)[:, None]
        px = cx_vp[:, None] + (u * cos_a - v * sin_a)
        py = cy_vp[:, None] + (u * sin_a + v * sin_a * 0.0 + u * 0.0)
        py = cy_vp[:, None] + (u * sin_a + v * cos_a)

        pts = np.stack([px, py], axis=-1)
        return pts, cx_vp, cy_vp, major_vp, minor_vp

    @staticmethod
    def _visible_indices(
        sim, origin_x: float, origin_y: float, scale: float, h: int, w: int, margin_w: float = 24.0
    ) -> np.ndarray:
        fov_w = w / float(scale)
        fov_h = h / float(scale)
        mask = (
            (sim._cell_x >= origin_x - margin_w)
            & (sim._cell_x <= origin_x + fov_w + margin_w)
            & (sim._cell_y >= origin_y - margin_w)
            & (sim._cell_y <= origin_y + fov_h + margin_w)
        )
        return np.flatnonzero(mask)

    # ── Fast Vectorized Companion Amoebae Scatter ─────────────────────────────

    def _scatter_companion_amoebae(
        self,
        sim,
        vis_idx: np.ndarray,
        origin_x: float,
        origin_y: float,
        scale: float,
        buf: np.ndarray,
        base_amp: float = 110.0,
        weights: np.ndarray | None = None,
        darkfield_rim: bool = False,
    ) -> None:
        """Moving polarized companion amoebae riding smoothly along live streams."""
        if len(vis_idx) == 0:
            return
        h, w = buf.shape
        du, dv, camp = self._get_companion_offsets(sim.n_cells)
        du_v = du[vis_idx]
        dv_v = dv[vis_idx]
        amp_v = camp[vis_idx] * np.float32(base_amp)
        if weights is not None:
            amp_v = amp_v * weights[:, None]

        ori = sim._cell_orient[vis_idx].astype(np.float32)[:, None]
        elong = sim._cell_elongation[vis_idx].astype(np.float32)[:, None]
        # Subtle living undulation of companion offsets along stream axis
        ph = sim._pseudo_phase[vis_idx].astype(np.float32)[:, None]
        dv_live = dv_v * (1.0 - 0.30 * elong) + 0.45 * np.sin(ph + du_v * 0.6)
        ca = np.cos(ori)
        sa = np.sin(ori)
        wx = sim._cell_x[vis_idx].astype(np.float32)[:, None] + ca * du_v - sa * dv_live
        wy = sim._cell_y[vis_idx].astype(np.float32)[:, None] + sa * du_v + ca * dv_live

        px = np.rint((wx - np.float32(origin_x)) * np.float32(scale)).astype(np.int32).ravel()
        py = np.rint((wy - np.float32(origin_y)) * np.float32(scale)).astype(np.int32).ravel()
        av = amp_v.ravel()
        ori_deg = np.degrees(np.broadcast_to(ori, du_v.shape)).ravel()
        el_flat = np.broadcast_to(elong, du_v.shape).ravel()
        ok = (px >= 2) & (px < w - 2) & (py >= 2) & (py < h - 2)
        if not np.any(ok):
            return
        px = px[ok]
        py = py[ok]
        av = av[ok]
        ori_deg = ori_deg[ok]
        el_flat = el_flat[ok]

        if scale > 1.25:
            # At 20x/40x draw real elongated moving companion amoebae (bright cortical rim in DF!)
            for x_i, y_i, a_i, d_i, e_i in zip(px, py, av, ori_deg, el_flat):
                a1 = max(2, int(round((1.5 + 1.5 * float(e_i)) * scale)))
                a2 = max(1, int(round((1.05 - 0.30 * float(e_i)) * scale)))
                if darkfield_rim:
                    cv2.ellipse(buf, (int(x_i), int(y_i)), (a1, a2), float(d_i),
                                0, 360, float(a_i * 0.52), -1, lineType=cv2.LINE_AA)
                    cv2.ellipse(buf, (int(x_i), int(y_i)), (a1, a2), float(d_i),
                                0, 360, float(a_i * 0.96), 1, lineType=cv2.LINE_AA)
                else:
                    cv2.ellipse(buf, (int(x_i), int(y_i)), (a1, a2), float(d_i),
                                0, 360, float(a_i * 0.90), -1, lineType=cv2.LINE_AA)
        else:
            # 10x overview: crisp aligned micro-amoeba speckles
            np.maximum.at(buf, (py, px), av)
            np.maximum.at(buf, (py, px + 1), av * np.float32(0.58))
            np.maximum.at(buf, (py + 1, px), av * np.float32(0.58))

    # ── Fine Head-to-Tail Dendritic Stream Threads ────────────────────────────

    def _draw_stream_chains(
        self,
        sim,
        vis_idx: np.ndarray,
        origin_x: float,
        origin_y: float,
        scale: float,
        body_buf: np.ndarray,
        mode: str = "darkfield",
        camp_gain: float = 1.0,
    ) -> None:
        """Draw fine lacy head-to-tail cytoplasmic threads between streaming cells."""
        stream_mask = (sim._cell_state[vis_idx] >= sim.STATE_STREAMING) & sim._has_source[vis_idx]
        s_idx = vis_idx[stream_mask]
        if len(s_idx) < 2:
            return

        sx = sim._cell_x[s_idx]
        sy = sim._cell_y[s_idx]
        src_x = sim._wave_source_x[s_idx]
        src_y = sim._wave_source_y[s_idx]
        d_src = np.hypot(sx - src_x, sy - src_y)

        dx = sx[None, :] - sx[:, None]
        dy = sy[None, :] - sy[:, None]
        dist = np.hypot(dx, dy)
        same_src = (
            np.hypot(src_x[None, :] - src_x[:, None], src_y[None, :] - src_y[:, None]) < 55.0
        )

        ori = sim._cell_orient[s_idx]
        cos_o = np.cos(ori)[:, None]
        sin_o = np.sin(ori)[:, None]
        inv_d = 1.0 / np.maximum(dist, 1e-4)
        align = (dx * cos_o + dy * sin_o) * inv_d

        max_link = 24.0
        valid = (
            (dist > 2.4)
            & (dist < max_link)
            & same_src
            & (d_src[None, :] < d_src[:, None] - 0.5)
            & (align > 0.42)
        )
        masked_d = np.where(valid, dist, 1e9)
        best_j = np.argmin(masked_d, axis=1)
        best_d = masked_d[np.arange(len(s_idx)), best_j]
        has_link = best_d < max_link
        if not np.any(has_link):
            return

        th = max(1, int(round(0.90 * scale)))
        for li in np.flatnonzero(has_link):
            lj = int(best_j[li])
            ci = int(s_idx[li])
            cj = int(s_idx[lj])
            if mode == "gfp" and not (sim._cell_gfp[ci] and sim._cell_gfp[cj]):
                continue
            p1 = (int(round((sx[li] - origin_x) * scale)), int(round((sy[li] - origin_y) * scale)))
            p2 = (int(round((sx[lj] - origin_x) * scale)), int(round((sy[lj] - origin_y) * scale)))
            fade = float(np.clip(1.0 - (best_d[li] - 10.0) / 14.0, 0.25, 1.0))

            if mode == "darkfield":
                c_lv = 0.5 * float(sim._cell_camp_level[ci] + sim._cell_camp_level[cj])
                val = float((42.0 + 20.0 * c_lv) * fade)
            elif mode == "gfp":
                expr = 0.5 * float(sim._cell_gfp_expr[ci] + sim._cell_gfp_expr[cj])
                val = float(38.0 * expr * fade)
            else:
                expr = 0.5 * float(sim._cell_camp_expr[ci] + sim._cell_camp_expr[cj])
                c_lv = 0.5 * float(sim._cell_camp_level[ci] + sim._cell_camp_level[cj])
                val = float((18.0 + 92.0 * camp_gain * min(c_lv, 1.25)) * expr * fade)

            cv2.line(body_buf, p1, p2, val, th, lineType=cv2.LINE_AA)

    def _draw_mound_cores(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        buf: np.ndarray,
        lawn: np.ndarray,
        mode: str = "darkfield",
        camp_gain: float = 1.0,
    ) -> None:
        """Luminous multi-layered granular cellular aggregate mounds at active pacemakers."""
        if len(sim._pacemaker_indices) == 0:
            return
        h, w = buf.shape
        ax_arr = getattr(sim, "_pacemaker_anchor_x", sim._cell_x[sim._pacemaker_indices])
        ay_arr = getattr(sim, "_pacemaker_anchor_y", sim._cell_y[sim._pacemaker_indices])
        rng = np.random.default_rng(self._seed + 5119)

        for i in range(len(sim._pacemaker_indices)):
            mx = float(ax_arr[i])
            my = float(ay_arr[i])
            d_cells = np.hypot(sim._cell_x - mx, sim._cell_y - my)
            near = d_cells < 36.0
            n_near = int(np.count_nonzero(near))
            # Even early in aggregation, pacemakers seed a developing aggregate core
            eff_n = max(n_near, int(round(3 + min(float(sim._time) * 0.45, 16.0))))

            r_world = float(np.clip(10.5 + 2.0 * np.sqrt(eff_n), 11.5, 24.0))
            cx_vp = (mx - origin_x) * scale
            cy_vp = (my - origin_y) * scale
            r_vp = r_world * scale
            if cx_vp < -r_vp * 3 or cx_vp > w + r_vp * 3 or cy_vp < -r_vp * 3 or cy_vp > h + r_vp * 3:
                continue

            mound_camp = float(np.mean(sim._cell_camp_level[near])) if n_near > 0 else 0.35
            density_f = float(np.clip((eff_n - 1) / 13.0, 0.55, 1.0))

            rad_i = max(4, int(np.ceil(r_vp * 2.8)))
            x0 = max(0, int(np.floor(cx_vp)) - rad_i)
            x1 = min(w, int(np.ceil(cx_vp)) + rad_i + 1)
            y0 = max(0, int(np.floor(cy_vp)) - rad_i)
            y1 = min(h, int(np.ceil(cy_vp)) + rad_i + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx_vp)
            ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy_vp)
            r2 = (xs[None, :] ** 2 + ys[:, None] ** 2) / max(float(r_vp * r_vp), 1.0)
            taper = np.clip(1.0 - r2 / np.float32(2.6 * 2.6), 0.0, 1.0) ** 2
            core_dome = (np.exp(-1.45 * r2) * taper).astype(np.float32)
            rim_halo = (np.exp(-0.48 * r2) * taper).astype(np.float32)
            gran = np.float32(0.42) + np.float32(0.95) * lawn[y0:y1, x0:x1]

            if mode == "darkfield":
                # Structured granular cobblestone cellular mound (never a clipped flat white flare!)
                amp_core = (118.0 + 20.0 * mound_camp) * density_f
                amp_rim = 48.0 * density_f
                buf[y0:y1, x0:x1] += core_dome * np.float32(amp_core) * (0.68 + 0.52 * lawn[y0:y1, x0:x1])
                buf[y0:y1, x0:x1] += rim_halo * gran * np.float32(amp_rim)
            elif mode == "gfp":
                amp_core = 112.0 * density_f
                buf[y0:y1, x0:x1] += core_dome * np.float32(amp_core) * (0.62 + 0.56 * lawn[y0:y1, x0:x1])
            elif mode == "camp":
                amp_core = (56.0 + 135.0 * camp_gain * min(mound_camp * 1.1 + 0.25, 1.20)) * density_f
                buf[y0:y1, x0:x1] += core_dome * np.float32(amp_core)

            # Individual packed bright-rimmed rounded amoebae forming the multicellular mound texture
            n_m = int(round((140 if scale > 1.25 else 85) * density_f))
            rr = np.sqrt(rng.uniform(0.0, 1.0, n_m)) * r_vp * 1.28
            aa = rng.uniform(0.0, 2.0 * np.pi, n_m)
            px = np.rint(cx_vp + rr * np.cos(aa)).astype(np.int32)
            py = np.rint(cy_vp + rr * np.sin(aa)).astype(np.int32)
            ok = (px >= 2) & (px < w - 2) & (py >= 2) & (py < h - 2)
            if np.any(ok):
                if mode == "darkfield" and scale > 1.25:
                    for mx_i, my_i, r_i in zip(px[ok], py[ok], rr[ok]):
                        fall = float(np.clip(1.0 - r_i / (r_vp * 1.45), 0.25, 1.0))
                        cr = max(1, int(round(rng.uniform(1.1, 1.9) * scale)))
                        cv2.circle(buf, (int(mx_i), int(my_i)), cr, float(76.0 * fall), -1, lineType=cv2.LINE_AA)
                        cv2.circle(buf, (int(mx_i), int(my_i)), cr, float(182.0 * fall), 1, lineType=cv2.LINE_AA)
                else:
                    sp_amp = np.float32(168.0 if mode == "darkfield" else (108.0 if mode == "gfp" else 125.0 * camp_gain))
                    np.maximum.at(buf, (py[ok], px[ok]), sp_amp)

    # ── Mode 0: Authentic Low-Mag Dark-Field Microscopy ───────────────────────

    def render_darkfield(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render authentic dark-field Dictyostelium chemotaxis micrograph (uint8)."""
        h, w = shape
        ox, oy = origin
        fine_t, med_t, coarse_t, lawn_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        med = _slice_tile(med_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        lawn = _slice_tile(lawn_t, period_n, ox, oy, scale, h, w)

        # 1. Charcoal dark-field agar substrate + uneven scatter + sub-resolved cell carpet
        bg = (
            self.DF_BG
            + self._oblique_gradient(h, w)
            + coarse * 2.8
            + fine * 2.0
        ).astype(np.float32)

        # 2. Concentric/spiral darkfield optical-density cAMP waves across granular cell carpet!
        wave_band, mound_prox = self._eval_darkfield_wave_bands(sim, ox, oy, scale, h, w)
        carpet_grain = np.clip(0.50 + 0.55 * lawn + 0.18 * med + 0.15 * fine, 0.18, 1.85)
        wave_contrast = (wave_band - np.float32(0.35)) * np.float32(48.0)
        bg += wave_contrast * carpet_grain + lawn * (np.float32(10.0) + np.float32(28.0) * wave_band)

        # 3. Subtle agar chemotactic trail underlayer (restrained so moving live streams dominate!)
        stream_prog = np.float32(np.clip(0.38 + float(sim._time) / 26.0, 0.38, 1.0))
        dendrites, dend_specks = self._get_mound_dendrites(sim, ox, oy, scale, h, w)
        dend_gran = np.clip(0.35 + 0.85 * lawn + 0.20 * np.maximum(fine, 0.0), 0.18, 1.85)
        trail_w = np.float32(34.0 if scale <= 1.25 else 20.0)
        speck_w = np.float32(28.0 if scale <= 1.25 else 18.0)
        stream_layer = (
            dendrites * dend_gran * stream_prog * (trail_w + np.float32(14.0) * wave_band)
            + dend_specks * (speck_w + np.float32(12.0) * wave_band)
        )

        # 4. Individual simulated amoebae + moving companion amoebae + head-to-tail links + mounds
        cell_buf = np.zeros((h, w), dtype=np.float32)
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        if len(vis_idx) > 0:
            self._draw_stream_chains(sim, vis_idx, ox, oy, scale, cell_buf, mode="darkfield")
            self._scatter_companion_amoebae(
                sim, vis_idx, ox, oy, scale, cell_buf, base_amp=105.0, darkfield_rim=True
            )
            self._draw_mound_cores(sim, ox, oy, scale, cell_buf, lawn, mode="darkfield")

            pts, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, vis_idx, ox, oy, scale
            )
            states = sim._cell_state[vis_idx]
            camp_lv = sim._cell_camp_level[vis_idx]
            scatt_var = sim._cell_scatter_var[vis_idx]
            orient = sim._cell_orient[vis_idx]

            if scale <= 1.25:
                for k in range(len(vis_idx)):
                    st = int(states[k])
                    exc = 1.0 + 0.36 * float(np.clip(camp_lv[k], 0.0, 1.15))
                    amp = (132.0 if st >= sim.STATE_STREAMING else 104.0) * float(scatt_var[k]) * exc
                    ctr = (int(round(float(cx_vp[k]))), int(round(float(cy_vp[k]))))
                    a1 = max(1, int(round(float(major_vp[k]))))
                    a2 = max(1, int(round(float(minor_vp[k]))))
                    cv2.ellipse(
                        cell_buf, ctr, (a1, a2), float(np.degrees(orient[k])),
                        0, 360, float(amp), -1, lineType=cv2.LINE_AA,
                    )
            else:
                # At 20x/40x high-mag: soft translucent amoeboid body + natural darkfield cortical scatter
                rim_th = max(1, int(round(0.50 * scale)))
                for k in range(len(vis_idx)):
                    st = int(states[k])
                    exc = 1.0 + 0.36 * float(np.clip(camp_lv[k], 0.0, 1.15))
                    sv = float(scatt_var[k])
                    body_int = (62.0 if st >= sim.STATE_STREAMING else 44.0) * sv * exc
                    rim_int = (128.0 if st >= sim.STATE_STREAMING else 98.0) * sv * exc
                    poly = np.round(pts[k]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(cell_buf, [poly], float(body_int), lineType=cv2.LINE_AA)
                    cv2.polylines(cell_buf, [poly], True, float(rim_int), rim_th, lineType=cv2.LINE_AA)

        # Gentle diffraction PSF on cell_buf so darkfield cortical edges read optically, never wireframe
        if scale > 1.25:
            cell_buf = fast_blur(cell_buf, 0.55)

        # Combine live cells, subtle trails, and restrained darkfield optical scatter
        fg = cell_buf * np.clip(0.86 + 0.24 * fine, 0.58, 1.38) + stream_layer
        scatter_near = fast_blur(fg, max(1.2, 1.8 * scale))
        scatter_wide = fast_blur(cell_buf, max(4.5, 7.5 * scale))

        img = bg + fg * 0.94 + scatter_near * 0.20 + scatter_wide * 0.12
        img *= self._vignette(h, w, 0.14)
        img = _soft_compress(img, knee=192.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Physical Optical Path Fields (Unified Transmitted Optics) ─────────────

    def render_transmitted_fields(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ):
        """Return viewport-space ``OpticalPathField`` for unified condenser optics.

        Models the granular Dictyostelium amoeba carpet on charcoal agar,
        concentric/spiral cAMP cell-rounding optical-density waves, branching
        dendritic head-to-tail streams, and multi-layered luminous aggregation mounds.
        """
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        h, w = shape
        ox, oy = origin
        fine_t, med_t, coarse_t, lawn_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        med = _slice_tile(med_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        lawn = _slice_tile(lawn_t, period_n, ox, oy, scale, h, w)

        # 1. Granular amoeba lawn carpet modulated by concentric/spiral cAMP cell-rounding waves
        wave_band, _mound_prox = self._eval_darkfield_wave_bands(sim, ox, oy, scale, h, w)
        carpet_grain = np.clip(0.48 + 0.62 * lawn + 0.18 * med + 0.14 * fine, 0.18, 1.85).astype(np.float32)

        opd = (0.015 * coarse + 0.08 * lawn + 0.24 * wave_band * carpet_grain).astype(np.float32)
        absorb = (0.02 * lawn + 0.05 * wave_band * carpet_grain).astype(np.float32)
        scatter = (0.04 * lawn + 0.36 * (wave_band ** np.float32(1.25)) * carpet_grain).astype(np.float32)

        # 2. Branching dendritic aggregation streams + solitary amoeba specks
        stream_prog = np.float32(np.clip(0.38 + float(sim._time) / 26.0, 0.38, 1.0))
        dendrites, dend_specks = self._get_mound_dendrites(sim, ox, oy, scale, h, w)
        dend_gran = np.clip(0.38 + 1.05 * lawn + 0.28 * np.maximum(fine, 0.0), 0.18, 2.2).astype(np.float32)
        stream_density = (
            dendrites * dend_gran * stream_prog * (np.float32(0.68) + np.float32(0.28) * wave_band)
            + dend_specks * (np.float32(0.46) + np.float32(0.22) * wave_band)
        )
        opd += np.float32(0.44) * stream_density
        absorb += np.float32(0.08) * stream_density
        scatter += np.float32(0.70) * stream_density

        # 3. Simulated amoebae + companion micro-amoebae + head-to-tail links + aggregation mounds
        cell_buf = np.zeros((h, w), dtype=np.float32)
        rim_buf = np.zeros((h, w), dtype=np.float32)
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        if len(vis_idx) > 0:
            self._draw_stream_chains(sim, vis_idx, ox, oy, scale, cell_buf, mode="darkfield")
            self._scatter_companion_amoebae(
                sim, vis_idx, ox, oy, scale, cell_buf, base_amp=96.0
            )
            self._draw_mound_cores(sim, ox, oy, scale, cell_buf, lawn, mode="darkfield")

            pts, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, vis_idx, ox, oy, scale
            )
            states = sim._cell_state[vis_idx]
            camp_lv = sim._cell_camp_level[vis_idx]
            scatt_var = sim._cell_scatter_var[vis_idx]
            orient = sim._cell_orient[vis_idx]

            if scale <= 1.25:
                for k in range(len(vis_idx)):
                    st = int(states[k])
                    exc = 1.0 + 0.36 * float(np.clip(camp_lv[k], 0.0, 1.15))
                    amp = (124.0 if st >= sim.STATE_STREAMING else 100.0) * float(scatt_var[k]) * exc
                    ctr = (int(round(float(cx_vp[k]))), int(round(float(cy_vp[k]))))
                    a1 = max(1, int(round(float(major_vp[k]))))
                    a2 = max(1, int(round(float(minor_vp[k]))))
                    cv2.ellipse(
                        cell_buf, ctr, (a1, a2), float(np.degrees(orient[k])),
                        0, 360, float(amp), -1, lineType=cv2.LINE_AA,
                    )
            else:
                rim_th = max(1, int(round(0.65 * scale)))
                for k in range(len(vis_idx)):
                    st = int(states[k])
                    exc = 1.0 + 0.42 * float(np.clip(camp_lv[k], 0.0, 1.15))
                    sv = float(scatt_var[k])
                    body_int = (82.0 if st >= sim.STATE_STREAMING else 62.0) * sv * exc
                    rim_int = (145.0 if st >= sim.STATE_STREAMING else 108.0) * sv * exc
                    poly = np.round(pts[k]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(cell_buf, [poly], float(body_int), lineType=cv2.LINE_AA)
                    cv2.polylines(rim_buf, [poly], True, float(rim_int), rim_th, lineType=cv2.LINE_AA)

        cell_norm = cell_buf * np.float32(1.0 / 150.0)
        rim_norm = rim_buf * np.float32(1.0 / 150.0)
        tex_mod = np.clip(np.float32(0.86) + np.float32(0.26) * fine, np.float32(0.55), np.float32(1.45))

        opd += np.float32(0.68) * np.minimum(cell_norm, np.float32(1.9)) * tex_mod + np.float32(0.22) * rim_norm
        absorb += np.float32(0.14) * np.minimum(cell_norm, np.float32(1.6)) + np.float32(0.06) * rim_norm
        scatter += (
            np.float32(1.05) * np.minimum(cell_norm, np.float32(2.2)) * tex_mod
            + np.float32(0.85) * rim_norm
        )

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    # ── Mode 1: GFP Fluorescence (Lifeact / Cytosolic GFP) ────────────────────

    def render_gfp(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render widefield Lifeact/cytosolic GFP epifluorescence (uint8)."""
        h, w = shape
        ox, oy = origin
        fine_t, _, coarse_t, lawn_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        lawn = _slice_tile(lawn_t, period_n, ox, oy, scale, h, w)

        body_buf = np.zeros((h, w), dtype=np.float32)
        actin_buf = np.zeros((h, w), dtype=np.float32)
        nuc_mask = np.zeros((h, w), dtype=np.float32)

        # Background GFP-positive amoeba lawn & subtle trail underlayer
        stream_prog = np.float32(np.clip(0.38 + float(sim._time) / 26.0, 0.38, 1.0))
        dendrites, dend_specks = self._get_mound_dendrites(sim, ox, oy, scale, h, w)
        dend_gfp = (
            dendrites * np.clip(0.28 + 0.85 * lawn, 0.12, 1.8) * stream_prog * np.float32(30.0 if scale <= 1.25 else 18.0)
            + dend_specks * np.float32(26.0 if scale <= 1.25 else 16.0)
        )
        lawn_gfp = lawn * np.float32(12.0)

        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        gfp_idx = vis_idx[sim._cell_gfp[vis_idx]]

        if len(gfp_idx) > 0:
            self._draw_stream_chains(sim, vis_idx, ox, oy, scale, body_buf, mode="gfp")
            self._scatter_companion_amoebae(
                sim, gfp_idx, ox, oy, scale, body_buf, base_amp=82.0,
                weights=sim._cell_gfp_expr[gfp_idx].astype(np.float32),
            )
            self._draw_mound_cores(sim, ox, oy, scale, body_buf, lawn, mode="gfp")

            pts, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, gfp_idx, ox, oy, scale
            )
            states = sim._cell_state[gfp_idx]
            expr = sim._cell_gfp_expr[gfp_idx]
            elong = sim._cell_elongation[gfp_idx]
            orient = sim._cell_orient[gfp_idx]
            nuc_asp = sim._cell_nuc_aspect[gfp_idx]
            nuc_aoff = sim._cell_nuc_angle_off[gfp_idx]

            if scale <= 1.25:
                for k in range(len(gfp_idx)):
                    ex = float(expr[k])
                    amp = (118.0 if int(states[k]) >= sim.STATE_STREAMING else 92.0) * ex
                    ctr = (int(round(float(cx_vp[k]))), int(round(float(cy_vp[k]))))
                    a1 = max(1, int(round(float(major_vp[k]))))
                    a2 = max(1, int(round(float(minor_vp[k]))))
                    cv2.ellipse(
                        body_buf, ctr, (a1, a2), float(np.degrees(orient[k])),
                        0, 360, float(amp), -1, lineType=cv2.LINE_AA,
                    )
            else:
                rim_th = max(1, int(round(0.70 * scale)))
                front_th = max(1, int(round(1.35 * scale)))
                arc_idx = self._FRONT_ARC_IDX
                for k in range(len(gfp_idx)):
                    ex = float(expr[k])
                    el = float(elong[k])
                    base_int = (88.0 if int(states[k]) >= sim.STATE_STREAMING else 72.0) * ex
                    poly = np.round(pts[k]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(body_buf, [poly], float(base_int), lineType=cv2.LINE_AA)

                    nr = max(1, int(round(float(minor_vp[k]) * 0.54)))
                    if nr >= 2:
                        ang = float(orient[k])
                        nox = int(round(float(cx_vp[k]) - np.cos(ang) * float(major_vp[k]) * 0.08))
                        noy = int(round(float(cy_vp[k]) - np.sin(ang) * float(major_vp[k]) * 0.08))
                        na2 = max(1, int(round(nr * float(nuc_asp[k]))))
                        cv2.ellipse(
                            nuc_mask, (nox, noy), (nr, na2),
                            float(np.degrees(ang)) + float(nuc_aoff[k]),
                            0, 360, 0.58, -1, lineType=cv2.LINE_AA,
                        )
                    cv2.polylines(actin_buf, [poly], True, float(base_int * 0.34), rim_th, lineType=cv2.LINE_AA)
                    front_pts = np.round(pts[k, arc_idx]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(actin_buf, [front_pts], False, float(base_int * (0.68 + 0.78 * el)), front_th, lineType=cv2.LINE_AA)

        cyto = (body_buf + dend_gfp + lawn_gfp) * np.clip(1.0 + 0.22 * fine, 0.60, 1.48)
        if np.any(nuc_mask > 0.01):
            nuc_soft = fast_blur(nuc_mask, max(0.8, 0.75 * scale))
            cyto *= np.clip(1.0 - nuc_soft, 0.36, 1.0)

        actin_soft = fast_blur(actin_buf, max(0.65, 0.68 * scale))
        signal = cyto + actin_soft

        in_focus = fast_blur(signal, max(0.45, 0.40 * np.sqrt(scale)))
        glow_near = fast_blur(signal, max(1.8, 2.6 * scale))

        bg = (self.GFP_BG + coarse * 0.45 + fine * 0.25).astype(np.float32)
        img = bg + in_focus + glow_near * 0.22
        img *= self._vignette(h, w, 0.10)
        img = _soft_compress(img, knee=192.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Mode 2: cAMP Biosensor Reporter (Spiral/Target Waves on Granular Lawn) ─

    def render_camp(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render Flamindo2/Epac-camps fluorescence across cellular lawn & streams."""
        h, w = shape
        ox, oy = origin
        fine_t, med_t, coarse_t, lawn_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        med = _slice_tile(med_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        lawn = _slice_tile(lawn_t, period_n, ox, oy, scale, h, w)

        gain = float(sim._camp_reporter_gain)
        wave_band, _ = self._eval_darkfield_wave_bands(sim, ox, oy, scale, h, w)

        # Wave biosensor fluorescence lives on the granular amoeba lawn & live streams
        # Smooth organic wave crests with subtle cellular modulation (no harsh pixel noise)
        carpet_grain = np.clip(0.55 + 0.58 * lawn + 0.14 * med + 0.08 * fine, 0.25, 1.65)
        wave_sig = (wave_band ** np.float32(1.22)) * carpet_grain * np.float32(126.0 * gain)

        stream_prog = np.float32(np.clip(0.38 + float(sim._time) / 26.0, 0.38, 1.0))
        dendrites, dend_specks = self._get_mound_dendrites(sim, ox, oy, scale, h, w)
        dend_sig = (
            dendrites * carpet_grain * stream_prog * (np.float32(10.0) + np.float32(42.0 * gain) * wave_band)
            + dend_specks * (np.float32(8.0) + np.float32(28.0 * gain) * wave_band)
        )

        cell_buf = np.zeros((h, w), dtype=np.float32)
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        if len(vis_idx) > 0:
            self._draw_stream_chains(sim, vis_idx, ox, oy, scale, cell_buf, mode="camp", camp_gain=gain)
            self._scatter_companion_amoebae(
                sim, vis_idx, ox, oy, scale, cell_buf, base_amp=75.0 * gain,
                weights=(0.25 + 0.95 * np.clip(sim._cell_camp_level[vis_idx], 0.0, 1.2)).astype(np.float32),
            )
            self._draw_mound_cores(sim, ox, oy, scale, cell_buf, lawn, mode="camp", camp_gain=gain)

            _, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, vis_idx, ox, oy, scale
            )
            camp_expr = sim._cell_camp_expr[vis_idx]
            camp_lv = sim._cell_camp_level[vis_idx]
            orient = sim._cell_orient[vis_idx]
            for k in range(len(vis_idx)):
                act = float(np.clip(camp_lv[k], 0.0, 1.25))
                amp = (18.0 + 135.0 * gain * (act ** 0.85)) * float(camp_expr[k])
                ctr = (int(round(float(cx_vp[k]))), int(round(float(cy_vp[k]))))
                a1 = max(1, int(round(float(major_vp[k]))))
                a2 = max(1, int(round(float(minor_vp[k]))))
                cv2.ellipse(
                    cell_buf, ctr, (a1, a2), float(np.degrees(orient[k])),
                    0, 360, float(amp), -1, lineType=cv2.LINE_AA,
                )

        signal = wave_sig + dend_sig + cell_buf * np.clip(0.85 + 0.24 * fine, 0.55, 1.45)
        in_focus = fast_blur(signal, max(0.55, 0.50 * np.sqrt(scale)))
        halo_near = fast_blur(signal, max(2.2, 3.2 * scale))

        bg = (self.CAMP_BG + coarse * 0.45 + fine * 0.28).astype(np.float32)
        img = bg + in_focus * 0.86 + halo_near * 0.24
        img *= self._vignette(h, w, 0.11)
        img = _soft_compress(img, knee=192.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
