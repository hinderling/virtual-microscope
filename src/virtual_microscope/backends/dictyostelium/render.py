"""Fast viewport-space photorealistic renderer for Dictyostelium discoideum.

Renders three authentic microscopy modalities directly into viewport pixels:
  - mode 0 (dark-field): velvety dark agar background with subtle oblique
    illumination gradient and ultra-fine grain, translucent amoeboid cells
    with flared ruffled leading pseudopodia and bright scattered-light cortical
    rims, organic head-to-tail dendritic streaming chains, and soft dark-field
    optical scatter halos around dense streams and aggregation mounds.
  - mode 1 (GFP): widefield Lifeact/cytoplasmic GFP epifluorescence with
    bright leading-edge lamellipodial actin enrichment, granular cytoplasm,
    distinct dark nuclear exclusion shadow, per-cell lognormal expression
    heterogeneity, and widefield PSF + out-of-focus glow.
  - mode 2 (cAMP reporter): Flamindo2/Epac1-camps fluorescence showing
    continuous asymmetric spiral & concentric target waves (steep rising front,
    broad diffuse refractory tail, seamless spiral arms, smooth collision
    annihilation) modulated by world-anchored cellular granularity and
    discrete responsive amoebae.

Uses only NumPy and OpenCV with pre-tiled cached periodic noise textures and
O(N) pyramid Gaussian blur so 512x512 frames render in ~8-15 ms.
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


# ── Module-level cached world-space periodic noise tiles ──────────────────────

_TILE_WORLD_PX = 256.0
_TILE_BASE_RES = 2.0  # 512x512 base periodic tiles
_BASE_TILES: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
_SCALED_TILES: dict[tuple[float, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}

_HOT_SEED = 20261215
_HOT_FRACTION = 1.4e-4
_HOT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_base_tiles() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (fine, med, coarse, warp) periodic zero-mean unit-std tiles."""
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

        # fine (~0.52 world px): cytoplasmic granules & agar micro-grain
        fine = _make_tile(0.52)
        # med (~1.05 world px bandpass): crisp cellular-monolayer grain for cAMP waves
        med = _make_tile(1.05, bandpass_lo=4.2)
        # coarse (~38 world px): ultra-smooth oblique substrate variation
        coarse = _make_tile(38.0)
        # warp (~44 world px): gentle organic wavefront curvature
        warp = _make_tile(44.0)
        _BASE_TILES = (fine, med, coarse, warp)
    return _BASE_TILES


def _get_tiled_textures(
    scale: float, h: int, w: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return pre-tiled (fine, med, coarse, period_n) for zero-copy viewport slicing."""
    key = (round(float(scale), 3), h, w)
    cached = _SCALED_TILES.get(key)
    if cached is not None:
        return cached
    fine_b, med_b, coarse_b, _ = _get_base_tiles()
    n_out = max(32, int(round(_TILE_WORLD_PX * scale)))
    interp = cv2.INTER_AREA if scale < _TILE_BASE_RES else cv2.INTER_LINEAR
    fine = cv2.resize(fine_b, (n_out, n_out), interpolation=interp).astype(np.float32)
    med = cv2.resize(med_b, (n_out, n_out), interpolation=interp).astype(np.float32)
    coarse = cv2.resize(coarse_b, (n_out, n_out), interpolation=interp).astype(np.float32)

    # Tile enough times so any offset [0, n_out) + viewport (h, w) is a single O(1) slice
    rep_y = (h + n_out - 1) // n_out + 1
    rep_x = (w + n_out - 1) // n_out + 1
    entry = (
        np.tile(fine, (rep_y, rep_x)),
        np.tile(med, (rep_y, rep_x)),
        np.tile(coarse, (rep_y, rep_x)),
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


def _soft_compress(img: np.ndarray, knee: float = 195.0, ceiling: float = 250.0) -> np.ndarray:
    """Gentle photographic highlight shoulder above `knee`."""
    over = np.maximum(img - knee, 0.0)
    span = max(ceiling - knee, 1.0)
    return np.where(img > knee, knee + span * np.tanh(over / span), img)


class DictyosteliumRenderer:
    """Photorealistic dark-field, GFP, and cAMP-reporter renderer."""

    DF_BG = 15.0
    GFP_BG = 3.0
    CAMP_BG = 4.0

    # Contour sampling angles (24 pts around cell perimeter)
    _N_PTS = 24
    _THETA = np.linspace(0.0, 2.0 * np.pi, _N_PTS, endpoint=False, dtype=np.float32)
    _COS_T = np.cos(_THETA)
    _SIN_T = np.sin(_THETA)
    # Anterior fan zone (centered on leading edge theta = 0, spans ~ +/- 55 deg)
    _FRONT_MASK = np.clip((_COS_T - 0.30) / 0.70, 0.0, 1.0) ** 1.6
    # Blunt tip flattening right at theta = 0 (creates broad paintbrush lamellipodium)
    _TIP_MASK = np.clip((_COS_T - 0.65) / 0.35, 0.0, 1.0) ** 2
    # Shoulder flare just behind the leading tip (theta ~ +/- 25..55 deg)
    _FLARE_MASK = np.exp(-0.5 * ((_COS_T - 0.62) / 0.28) ** 2)
    # Anterior lamellipodium arc indices for bright Lifeact-GFP / dark-field leading-edge rim
    _FRONT_ARC_IDX = np.array([20, 21, 22, 23, 0, 1, 2, 3, 4], dtype=np.int32)

    def __init__(self, seed: int = 42):
        self._seed = seed
        rng = np.random.default_rng(seed + 9091)
        self._vig_center = (
            float(rng.uniform(-0.14, 0.14)),
            float(rng.uniform(-0.14, 0.14)),
        )
        self._vig_cache: dict[tuple[int, int, float], np.ndarray] = {}
        self._oblique_cache: dict[tuple[int, int], np.ndarray] = {}
        self._speck_cache_seed = seed + 31337
        self._specks: np.ndarray | None = None
        self._speck_world_size = 0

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
        """Very subtle smooth oblique dark-field condenser scatter gradient."""
        key = (h, w)
        g = self._oblique_cache.get(key)
        if g is None:
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
            r2 = (xx[None, :] - self._vig_center[0]) ** 2 + (yy[:, None] - self._vig_center[1]) ** 2
            g = (1.8 * np.exp(-0.55 * r2) - 0.7 * xx[None, :] * 0.35 + 0.5 * yy[:, None] * 0.25).astype(np.float32)
            self._oblique_cache[key] = g
        return g

    def _get_agar_specks(self, world_size: int) -> np.ndarray:
        """World-anchored sparse tiny agar micro-debris specks."""
        if self._specks is None or self._speck_world_size != world_size:
            rng = np.random.default_rng(self._speck_cache_seed)
            n = max(18, int(round(36 * (world_size / 512.0) ** 2)))
            self._specks = np.column_stack([
                rng.uniform(4.0, world_size - 4.0, n),
                rng.uniform(4.0, world_size - 4.0, n),
                rng.uniform(0.35, 0.85, n),
                rng.uniform(10.0, 24.0, n),
            ]).astype(np.float32)
            self._speck_world_size = world_size
        return self._specks

    # ── Vectorized organic polarized amoeboid contours ────────────────────────

    def _compute_contours(
        self,
        sim,
        idx: np.ndarray,
        origin_x: float,
        origin_y: float,
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized polarized amoeboid contours in viewport pixel coords.

        Produces authentic Dictyostelium chemotactic morphology:
          - Broad, slightly blunted & scalloped anterior lamellipodium (flares
            outward with gentle dynamic ruffles driven by `_pseudo_phase`)
          - Elongated cell body housing the oval nucleus
          - Gently tapered, softly rounded posterior uropod tail
          - Vegetative cells: smooth irregular 2-3 lobe amoeboid shapes
        """
        cx_vp = ((sim._cell_x[idx] - origin_x) * scale).astype(np.float32)
        cy_vp = ((sim._cell_y[idx] - origin_y) * scale).astype(np.float32)

        elong = sim._cell_elongation[idx].astype(np.float32)  # [0, 1]
        angle = sim._cell_orient[idx].astype(np.float32)
        phase = sim._pseudo_phase[idx].astype(np.float32)
        base_r = (sim._cell_size[idx] * sim._cell_body_scale[idx]).astype(np.float32)

        # Polarized streaming amoebae stretch into graceful slender chemotactic bodies
        major_w = base_r * (0.94 + 0.68 * elong)
        minor_w = base_r * (0.76 - 0.28 * elong)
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

        # Classic Dictyostelium chemotactic profile (gently flared ruffled fan front,
        # smooth elongated body, softly tapered posterior uropod)
        width_prof = (
            1.0
            + e * (0.26 * flare + 0.16 * c - 0.24 * np.clip(-c, 0.0, 1.0) ** 1.4)
        )

        # Smoothly undulating scalloped lamellipodial ruffles along the leading fan
        scallop = fmask * e * (
            0.12 * np.sin(4.0 * th + ph)
            + 0.07 * np.cos(6.0 * th - 0.8 * ph)
        )

        # Blunt anterior tip (flattens the front point into a real broad lamellipodium)
        tip_blunt = 1.0 - 0.11 * e * tmask

        # Gentle bulbous pseudopod lobes (stronger in vegetative amoebae)
        veg_w = 1.0 - 0.65 * e
        veg_lobes = veg_w * (
            amp2 * np.cos(2.0 * th + ph2 + 0.35 * ph)
            + amp3 * np.cos(3.0 * th + ph3 - 0.45 * ph)
        )

        # Slight rear uropod elongation (smooth, never sharp-spiky)
        rear_ext = np.clip(-c, 0.0, 1.0) ** 2 * e * 0.10

        u = major_vp[:, None] * (c * (tip_blunt + scallop + veg_lobes + rear_ext))
        v = minor_vp[:, None] * (s * width_prof * (1.0 + 0.55 * veg_lobes + 0.65 * scallop))

        cos_a = np.cos(angle)[:, None]
        sin_a = np.sin(angle)[:, None]
        px = cx_vp[:, None] + (u * cos_a - v * sin_a)
        py = cy_vp[:, None] + (u * sin_a + v * cos_a)

        pts = np.stack([px, py], axis=-1)
        return pts, cx_vp, cy_vp, major_vp, minor_vp

    # ── Mound-Anchored Causal cAMP Wave Field (zero floating empty-agar rings) ──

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
        """Compute smooth causal cAMP wave amplitude from real mound pacemakers / SLM.

        Evaluated at quarter resolution and bicubic-upsampled (~1.5 ms).
        Always originates strictly at real aggregation mound centers (or active
        SLM illumination spots) and annihilates smoothly at territory borders.
        """
        hh, hw = max(32, h // 4), max(32, w // 4)
        fov_w = w / float(scale)
        fov_h = h / float(scale)

        wx = origin_x + (np.arange(hw, dtype=np.float32) + 0.5) * (fov_w / hw)
        wy = origin_y + (np.arange(hh, dtype=np.float32) + 0.5) * (fov_h / hh)
        gx, gy = np.meshgrid(wx, wy)

        # Gentle organic terrain warp (~ +/- 4.5 world px) so wavefronts feel biological
        _, _, _, warp_tile = _get_base_tiles()
        wn = warp_tile.shape[0]
        wx_i = (np.round(wx * _TILE_BASE_RES).astype(np.int32)) % wn
        wy_i = (np.round(wy * _TILE_BASE_RES).astype(np.int32)) % wn
        w_noise = warp_tile[np.ix_(wy_i, wx_i)] * np.float32(4.5)

        wave_half = sim.eval_pulse_wave_at(gx + w_noise, gy - w_noise * np.float32(0.7))

        # Include localized SLM optogenetic cAMP deposit when SLM is illuminating
        if (not include_precursor) and (sim._slm_mask is not None) and float(np.max(sim._camp)) > 1e-4:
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
            wave_half = np.maximum(wave_half, camp_norm * 0.92)

        return cv2.resize(wave_half, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    # ── Helper: find visible cells in viewport ────────────────────────────────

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

    # ── Helper: organic head-to-tail dendritic stream bridges ─────────────────

    def _draw_stream_chains(
        self,
        sim,
        vis_idx: np.ndarray,
        origin_x: float,
        origin_y: float,
        scale: float,
        body_buf: np.ndarray,
        rim_buf: np.ndarray | None,
        mode: str = "darkfield",
        camp_gain: float = 1.0,
        active_buf: np.ndarray | None = None,
    ) -> None:
        """Draw tight, organic head-to-tail contact necks between streaming cells."""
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

        # Require tight head-to-tail alignment along the stream (no sideways spanning)
        ori = sim._cell_orient[s_idx]
        cos_o = np.cos(ori)[:, None]
        sin_o = np.sin(ori)[:, None]
        inv_d = 1.0 / np.maximum(dist, 1e-4)
        align = (dx * cos_o + dy * sin_o) * inv_d

        max_link = 21.0
        valid = (
            (dist > 3.2)
            & (dist < max_link)
            & same_src
            & (d_src[None, :] < d_src[:, None] - 0.6)
            & (align > 0.48)
        )
        masked_d = np.where(valid, dist, 1e9)
        best_j = np.argmin(masked_d, axis=1)
        best_d = masked_d[np.arange(len(s_idx)), best_j]
        has_link = best_d < max_link
        if not np.any(has_link):
            return

        links_i = np.flatnonzero(has_link)
        for li in links_i:
            lj = int(best_j[li])
            ci = int(s_idx[li])
            cj = int(s_idx[lj])
            if mode == "gfp" and not (sim._cell_gfp[ci] and sim._cell_gfp[cj]):
                continue

            x1 = float((sx[li] - origin_x) * scale)
            y1 = float((sy[li] - origin_y) * scale)
            x2 = float((sx[lj] - origin_x) * scale)
            y2 = float((sy[lj] - origin_y) * scale)
            dd = float(best_d[li])
            fade = float(np.clip(1.0 - (dd - 10.0) / 11.5, 0.22, 1.0))

            lx = x2 - x1
            ly = y2 - y1
            ln = max(1.0, float(np.hypot(lx, ly)))
            nx = -ly / ln
            ny = lx / ln
            mx = 0.5 * (x1 + x2)
            my = 0.5 * (y1 + y2)

            # Tapered hourglass cytoplasmic contact neck (slender at 20x so individual amoebae stay crisp)
            neck_scale = 1.0 if scale <= 1.2 else 0.78
            w_end = max(1.0, 1.55 * scale * neck_scale)
            w_mid = max(0.55, 0.78 * scale * neck_scale)
            neck = np.array([
                [x1 + nx * w_end, y1 + ny * w_end],
                [mx + nx * w_mid, my + ny * w_mid],
                [x2 + nx * w_end, y2 + ny * w_end],
                [x2 - nx * w_end, y2 - ny * w_end],
                [mx - nx * w_mid, my - ny * w_mid],
                [x1 - nx * w_end, y1 - ny * w_end],
            ], dtype=np.float32)
            neck_i = np.round(neck).astype(np.int32).reshape(-1, 1, 2)

            if mode == "darkfield":
                c_lv = 0.5 * float(sim._cell_camp_level[ci] + sim._cell_camp_level[cj])
                boost = 1.0 + 0.45 * c_lv
                cv2.fillPoly(body_buf, [neck_i], float(36.0 * fade * boost), lineType=cv2.LINE_AA)
                if rim_buf is not None:
                    s1 = np.round(neck[:3]).astype(np.int32).reshape(-1, 1, 2)
                    s2 = np.round(neck[3:]).astype(np.int32).reshape(-1, 1, 2)
                    rim_th = max(1, int(round(0.70 * scale)))
                    cv2.polylines(rim_buf, [s1], False, float(56.0 * fade * boost), rim_th, lineType=cv2.LINE_AA)
                    cv2.polylines(rim_buf, [s2], False, float(56.0 * fade * boost), rim_th, lineType=cv2.LINE_AA)
            elif mode == "gfp":
                expr = 0.5 * float(sim._cell_gfp_expr[ci] + sim._cell_gfp_expr[cj])
                cv2.fillPoly(body_buf, [neck_i], float(34.0 * expr * fade), lineType=cv2.LINE_AA)
            elif mode == "camp":
                expr = 0.5 * float(sim._cell_camp_expr[ci] + sim._cell_camp_expr[cj])
                c_lv = 0.5 * float(sim._cell_camp_level[ci] + sim._cell_camp_level[cj])
                val = (14.0 + 148.0 * camp_gain * min(c_lv, 1.25)) * expr * fade
                cv2.fillPoly(body_buf, [neck_i], float(val), lineType=cv2.LINE_AA)
                if active_buf is not None and c_lv > 0.12:
                    a_val = 148.0 * camp_gain * min(c_lv, 1.25) * expr * fade
                    cv2.fillPoly(active_buf, [neck_i], float(a_val), lineType=cv2.LINE_AA)

    def _draw_mound_cores(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        buf: np.ndarray,
        mode: str = "darkfield",
        camp_gain: float = 1.0,
        active_buf: np.ndarray | None = None,
    ) -> None:
        """Add realistic dense 3D cellular aggregate mound cores around active pacemakers."""
        if len(sim._pacemaker_indices) == 0:
            return
        h, w = buf.shape
        ax_arr = getattr(sim, "_pacemaker_anchor_x", sim._cell_x[sim._pacemaker_indices])
        ay_arr = getattr(sim, "_pacemaker_anchor_y", sim._cell_y[sim._pacemaker_indices])

        for i in range(len(sim._pacemaker_indices)):
            mx = float(ax_arr[i])
            my = float(ay_arr[i])
            # Count cells actually gathered in/near this mound
            d_cells = np.hypot(sim._cell_x - mx, sim._cell_y - my)
            near = d_cells < 24.0
            n_near = int(np.count_nonzero(near))
            if n_near < 3:
                continue

            # Mound radius grows smoothly with aggregated cell count
            r_world = float(np.clip(5.5 + 1.55 * np.sqrt(n_near), 7.0, 18.0))
            cx_vp = (mx - origin_x) * scale
            cy_vp = (my - origin_y) * scale
            r_vp = r_world * scale
            if cx_vp < -r_vp * 2 or cx_vp > w + r_vp * 2 or cy_vp < -r_vp * 2 or cy_vp > h + r_vp * 2:
                continue

            mound_camp = float(np.mean(sim._cell_camp_level[near])) if n_near > 0 else 0.0
            density_f = float(np.clip((n_near - 2) / 18.0, 0.25, 1.0))

            rad_i = max(3, int(np.ceil(r_vp * 2.6)))
            x0 = max(0, int(np.floor(cx_vp)) - rad_i)
            x1 = min(w, int(np.ceil(cx_vp)) + rad_i + 1)
            y0 = max(0, int(np.floor(cy_vp)) - rad_i)
            y1 = min(h, int(np.ceil(cy_vp)) + rad_i + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx_vp)
            ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy_vp)
            r2 = (xs[None, :] ** 2 + ys[:, None] ** 2) / max(float(r_vp * r_vp), 1.0)
            # Smooth compactly supported radial dome (reaches exact 0 before patch edge)
            taper = np.clip(1.0 - r2 / np.float32(2.5 * 2.5), 0.0, 1.0) ** 2
            dome = (np.exp(-1.15 * r2) * taper).astype(np.float32)

            if mode == "darkfield":
                amp = (72.0 + 48.0 * mound_camp) * density_f
                buf[y0:y1, x0:x1] += dome * np.float32(amp)
            elif mode == "gfp":
                amp = 48.0 * density_f
                buf[y0:y1, x0:x1] += dome * np.float32(amp)
            elif mode == "camp":
                # Mound center stays warmly visible and flashes brightly when launching a pulse
                amp = (28.0 + 185.0 * camp_gain * min(mound_camp * 1.15, 1.25)) * density_f
                buf[y0:y1, x0:x1] += dome * np.float32(amp)
                if active_buf is not None and mound_camp > 0.08:
                    a_amp = 195.0 * camp_gain * min(mound_camp * 1.15, 1.25) * density_f
                    active_buf[y0:y1, x0:x1] += dome * np.float32(a_amp)

    # ── Mode 0: Dark-Field Microscopy ─────────────────────────────────────────

    def render_darkfield(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render dark-field Dictyostelium aggregation micrograph (uint8).

        Optical-density wave scatter rides strictly ON the amoebae, streams,
        and dense aggregation mounds — never painted across empty agar.
        """
        h, w = shape
        ox, oy = origin
        fine_t, _, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)

        # 1. Clean velvety dark agar substrate: subtle oblique condenser scatter + fine grain
        bg = (
            self.DF_BG
            + self._oblique_gradient(h, w)
            + coarse * 1.05
            + fine * 0.80
        ).astype(np.float32)

        specks = self._get_agar_specks(sim.width)
        spx = (specks[:, 0] - ox) * scale
        spy = (specks[:, 1] - oy) * scale
        vis_sp = (spx >= -3) & (spx < w + 3) & (spy >= -3) & (spy < h + 3)
        for x_p, y_p, r_w, amp in zip(
            spx[vis_sp], spy[vis_sp], specks[vis_sp, 2], specks[vis_sp, 3]
        ):
            r_px = max(1, int(round(float(r_w) * scale)))
            cv2.circle(
                bg,
                (int(round(float(x_p))), int(round(float(y_p)))),
                r_px,
                float(self.DF_BG + amp),
                -1,
                lineType=cv2.LINE_AA,
            )

        # 2. Translucent amoeboid bodies, cohesive dendritic streams & mound cores
        body_buf = np.zeros((h, w), dtype=np.float32)
        rim_buf = np.zeros((h, w), dtype=np.float32)
        nuc_mask = np.zeros((h, w), dtype=np.float32)

        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        if len(vis_idx) > 0:
            self._draw_stream_chains(sim, vis_idx, ox, oy, scale, body_buf, rim_buf, mode="darkfield")
            self._draw_mound_cores(sim, ox, oy, scale, body_buf, mode="darkfield")

            pts, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, vis_idx, ox, oy, scale
            )

            states = sim._cell_state[vis_idx]
            camp_lv = sim._cell_camp_level[vis_idx]
            elong = sim._cell_elongation[vis_idx]
            orient = sim._cell_orient[vis_idx]
            nuc_asp = sim._cell_nuc_aspect[vis_idx]
            nuc_aoff = sim._cell_nuc_angle_off[vis_idx]
            scatt_var = sim._cell_scatter_var[vis_idx]

            rim_th = max(1, int(round(0.68 * scale)))
            front_th = max(1, int(round(0.95 * scale)))
            arc_idx = self._FRONT_ARC_IDX

            for k in range(len(vis_idx)):
                st = int(states[k])
                sv = float(scatt_var[k])
                # Authentic dark-field optical-density modulation as cAMP wave sweeps cell
                exc_boost = 1.0 + 0.48 * float(np.clip(camp_lv[k], 0.0, 1.15))

                if st == sim.STATE_AGGREGATED:
                    body_int = 62.0 * sv * exc_boost
                    rim_int = 112.0 * sv * exc_boost
                elif st == sim.STATE_STREAMING:
                    body_int = 46.0 * sv * exc_boost
                    rim_int = 94.0 * sv * exc_boost
                else:
                    body_int = 34.0 * sv * exc_boost
                    rim_int = 72.0 * sv * exc_boost

                poly = np.round(pts[k]).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(body_buf, [poly], float(body_int), lineType=cv2.LINE_AA)

                # Soft darker nuclear interior
                nr = max(1, int(round(float(minor_vp[k]) * 0.46)))
                if nr >= 2:
                    ang = float(orient[k])
                    nox = int(round(float(cx_vp[k]) - np.cos(ang) * float(major_vp[k]) * 0.10))
                    noy = int(round(float(cy_vp[k]) - np.sin(ang) * float(major_vp[k]) * 0.10))
                    na2 = max(1, int(round(nr * float(nuc_asp[k]))))
                    ang_deg = float(np.degrees(ang)) + float(nuc_aoff[k])
                    cv2.ellipse(
                        nuc_mask, (nox, noy), (nr, na2), ang_deg, 0, 360, 0.44, -1, lineType=cv2.LINE_AA
                    )

                cv2.polylines(
                    rim_buf, [poly], True, float(rim_int), rim_th, lineType=cv2.LINE_AA
                )

                # Brighter leading-edge lamellipodium ruffle scatter
                if float(elong[k]) > 0.25:
                    front_pts = np.round(pts[k, arc_idx]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(
                        rim_buf,
                        [front_pts],
                        False,
                        float(min(210.0, rim_int * 1.24)),
                        front_th,
                        lineType=cv2.LINE_AA,
                    )

                # Delicate trailing retraction wisp on polarized streaming amoebae
                if st == sim.STATE_STREAMING and float(elong[k]) > 0.58 and scale >= 1.2:
                    ang = float(orient[k])
                    tail_p = pts[k, self._N_PTS // 2]
                    tx = tail_p[0] - np.cos(ang) * float(major_vp[k]) * 0.42
                    ty = tail_p[1] - np.sin(ang) * float(major_vp[k]) * 0.42
                    cv2.line(
                        rim_buf,
                        (int(round(float(tail_p[0]))), int(round(float(tail_p[1])))),
                        (int(round(float(tx))), int(round(float(ty)))),
                        float(rim_int * 0.30),
                        1,
                        lineType=cv2.LINE_AA,
                    )

        body_tex = body_buf * np.clip(1.0 + 0.28 * fine, 0.54, 1.56)
        if np.any(nuc_mask > 0.01):
            nuc_soft = fast_blur(nuc_mask, max(0.8, 0.72 * scale))
            body_tex *= np.clip(1.0 - nuc_soft, 0.46, 1.0)

        # Silky dark-field optical scatter halos strictly around cells, streams & dense mounds
        rim_soft = fast_blur(rim_buf, max(0.55, 0.48 * scale))
        scatter_near = fast_blur(rim_buf * 0.65 + body_buf * 0.65, max(1.8, 2.8 * scale))
        scatter_wide = fast_blur(rim_buf * 0.40 + body_buf * 0.90, max(6.0, 11.5 * scale))

        img = bg + body_tex + rim_soft * 0.86 + scatter_near * 0.34 + scatter_wide * 0.28
        img *= self._vignette(h, w, 0.11)
        img = _soft_compress(img, knee=186.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Mode 1: GFP Fluorescence (Lifeact / Cytosolic GFP) ────────────────────

    def render_gfp(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render widefield Lifeact/cytoplasmic GFP epifluorescence (uint8)."""
        h, w = shape
        ox, oy = origin
        fine_t, _, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)

        body_buf = np.zeros((h, w), dtype=np.float32)
        actin_buf = np.zeros((h, w), dtype=np.float32)
        nuc_mask = np.zeros((h, w), dtype=np.float32)

        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        gfp_idx = vis_idx[sim._cell_gfp[vis_idx]]

        if len(gfp_idx) > 0:
            self._draw_stream_chains(sim, vis_idx, ox, oy, scale, body_buf, None, mode="gfp")
            self._draw_mound_cores(sim, ox, oy, scale, body_buf, mode="gfp")

            pts, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, gfp_idx, ox, oy, scale
            )

            states = sim._cell_state[gfp_idx]
            expr = sim._cell_gfp_expr[gfp_idx]
            elong = sim._cell_elongation[gfp_idx]
            orient = sim._cell_orient[gfp_idx]
            nuc_asp = sim._cell_nuc_aspect[gfp_idx]
            nuc_aoff = sim._cell_nuc_angle_off[gfp_idx]

            rim_th = max(1, int(round(0.75 * scale)))
            front_th = max(1, int(round(1.55 * scale)))
            arc_idx = self._FRONT_ARC_IDX

            cell_tmp = np.zeros((h, w), dtype=np.float32)

            for k in range(len(gfp_idx)):
                st = int(states[k])
                ex = float(expr[k])
                el = float(elong[k])

                if st == sim.STATE_AGGREGATED:
                    base_int = 68.0 * ex
                elif st == sim.STATE_STREAMING:
                    base_int = 64.0 * ex
                else:
                    base_int = 56.0 * ex

                poly = np.round(pts[k]).astype(np.int32).reshape(-1, 1, 2)
                x0 = max(0, int(np.floor(pts[k, :, 0].min())) - 3)
                y0 = max(0, int(np.floor(pts[k, :, 1].min())) - 3)
                x1 = min(w, int(np.ceil(pts[k, :, 0].max())) + 4)
                y1 = min(h, int(np.ceil(pts[k, :, 1].max())) + 4)
                if x1 <= x0 or y1 <= y0:
                    continue

                roi_tmp = cell_tmp[y0:y1, x0:x1]
                roi_tmp.fill(0.0)
                local_poly = poly.copy()
                local_poly[:, 0, 0] -= x0
                local_poly[:, 0, 1] -= y0
                cv2.fillPoly(roi_tmp, [local_poly], float(base_int), lineType=cv2.LINE_AA)

                roi_dst = body_buf[y0:y1, x0:x1]
                roi_dst[:] = np.maximum(roi_dst, roi_tmp) + 0.38 * np.minimum(roi_dst, roi_tmp)

                # Distinct soft dark nuclear exclusion shadow (matching ref_gfp.jpg)
                nr = max(1, int(round(float(minor_vp[k]) * 0.56)))
                if nr >= 2:
                    ang = float(orient[k])
                    nox = int(round(float(cx_vp[k]) - np.cos(ang) * float(major_vp[k]) * 0.08))
                    noy = int(round(float(cy_vp[k]) - np.sin(ang) * float(major_vp[k]) * 0.08))
                    na2 = max(1, int(round(nr * float(nuc_asp[k]))))
                    ang_deg = float(np.degrees(ang)) + float(nuc_aoff[k])
                    cv2.ellipse(
                        nuc_mask, (nox, noy), (nr, na2), ang_deg, 0, 360, 0.64, -1, lineType=cv2.LINE_AA
                    )

                # Faint cortical rim + intense Lifeact-GFP actin crescent on ruffled front fan
                cv2.polylines(
                    actin_buf, [poly], True, float(base_int * 0.36), rim_th, lineType=cv2.LINE_AA
                )
                front_pts = np.round(pts[k, arc_idx]).astype(np.int32).reshape(-1, 1, 2)
                front_boost = 0.72 + 0.82 * el
                cv2.polylines(
                    actin_buf,
                    [front_pts],
                    False,
                    float(base_int * front_boost),
                    front_th,
                    lineType=cv2.LINE_AA,
                )

                # Delicate trailing retraction filament on polarized migrating amoebae
                if st == sim.STATE_STREAMING and el > 0.55 and scale >= 1.2:
                    ang = float(orient[k])
                    tail_p = pts[k, self._N_PTS // 2]
                    tx = tail_p[0] - np.cos(ang) * float(major_vp[k]) * 0.55
                    ty = tail_p[1] - np.sin(ang) * float(major_vp[k]) * 0.55
                    cv2.line(
                        actin_buf,
                        (int(round(float(tail_p[0]))), int(round(float(tail_p[1])))),
                        (int(round(float(tx))), int(round(float(ty)))),
                        float(base_int * 0.25),
                        1,
                        lineType=cv2.LINE_AA,
                    )

        cyto = body_buf * np.clip(1.0 + 0.25 * fine, 0.55, 1.52)
        if np.any(nuc_mask > 0.01):
            nuc_soft = fast_blur(nuc_mask, max(0.85, 0.80 * scale))
            cyto *= np.clip(1.0 - nuc_soft, 0.32, 1.0)

        actin_soft = fast_blur(actin_buf, max(0.68, 0.70 * scale)) * np.clip(1.0 + 0.20 * fine, 0.70, 1.35)
        signal = cyto + actin_soft

        # Widefield diffraction PSF + authentic soft out-of-focus widefield glow
        in_focus = fast_blur(signal, max(0.48, 0.42 * np.sqrt(scale)))
        glow_near = fast_blur(signal, max(1.8, 2.8 * scale))
        glow_wide = fast_blur(signal, max(6.5, 12.5 * scale))

        bg = (self.GFP_BG + coarse * 0.50 + fine * 0.28).astype(np.float32)
        img = bg + in_focus + glow_near * 0.28 + glow_wide * 0.16
        img *= self._vignette(h, w, 0.10)
        img = _soft_compress(img, knee=192.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Mode 2: cAMP Biosensor Reporter (Cell-Localized Mound-to-Stream Relay) ─

    def render_camp(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render intracellular cAMP biosensor fluorescence (Flamindo2 / Epac-camps).

        cAMP fluorescence lives strictly INSIDE the amoebae, dendritic streams,
        and pulsing aggregation mounds (plus a tight soft optical/extracellular
        glow radiating directly from relaying cells and mounds). Empty cell-free
        agar stays clean dark microscopy background — making the outward
        mound-to-stream relay wave and inward chemotaxis immediately intuitive.
        """
        h, w = shape
        ox, oy = origin
        fine_t, _, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)

        gain = float(sim._camp_reporter_gain)

        cell_buf = np.zeros((h, w), dtype=np.float32)
        active_buf = np.zeros((h, w), dtype=np.float32)
        nuc_mask = np.zeros((h, w), dtype=np.float32)

        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=24.0)
        if len(vis_idx) > 0:
            # 1. Dendritic stream contact necks & pulsing dense mound centers
            self._draw_stream_chains(
                sim, vis_idx, ox, oy, scale, cell_buf, None,
                mode="camp", camp_gain=gain, active_buf=active_buf,
            )
            self._draw_mound_cores(
                sim, ox, oy, scale, cell_buf,
                mode="camp", camp_gain=gain, active_buf=active_buf,
            )

            # 2. Every amoeba expresses intracellular cAMP biosensor:
            #    dim constitutive trough fluorescence -> bright surge as wave sweeps cell
            pts, cx_vp, cy_vp, major_vp, minor_vp = self._compute_contours(
                sim, vis_idx, ox, oy, scale
            )
            camp_expr = sim._cell_camp_expr[vis_idx]
            camp_lv = sim._cell_camp_level[vis_idx]
            states = sim._cell_state[vis_idx]
            orient = sim._cell_orient[vis_idx]
            nuc_asp = sim._cell_nuc_aspect[vis_idx]
            nuc_aoff = sim._cell_nuc_angle_off[vis_idx]

            cell_tmp = np.zeros((h, w), dtype=np.float32)

            for k in range(len(vis_idx)):
                ex = float(camp_expr[k])
                act = float(np.clip(camp_lv[k], 0.0, 1.25))
                st = int(states[k])

                # Basal biosensor level (softly delineates all streams even in trough)
                base_c = (20.0 if st >= sim.STATE_STREAMING else 13.0) * ex
                # Strong nonlinear biosensor surge when cAMP wave hits the cell
                pulse_c = (178.0 * gain * (act ** 0.85)) * ex
                c_int = base_c + pulse_c

                poly = np.round(pts[k]).astype(np.int32).reshape(-1, 1, 2)
                x0 = max(0, int(np.floor(pts[k, :, 0].min())) - 2)
                y0 = max(0, int(np.floor(pts[k, :, 1].min())) - 2)
                x1 = min(w, int(np.ceil(pts[k, :, 0].max())) + 3)
                y1 = min(h, int(np.ceil(pts[k, :, 1].max())) + 3)
                if x1 <= x0 or y1 <= y0:
                    continue

                roi_tmp = cell_tmp[y0:y1, x0:x1]
                roi_tmp.fill(0.0)
                local_poly = poly.copy()
                local_poly[:, 0, 0] -= x0
                local_poly[:, 0, 1] -= y0
                cv2.fillPoly(roi_tmp, [local_poly], float(c_int), lineType=cv2.LINE_AA)

                roi_dst = cell_buf[y0:y1, x0:x1]
                roi_dst[:] = np.maximum(roi_dst, roi_tmp) + 0.34 * np.minimum(roi_dst, roi_tmp)

                if pulse_c > 12.0:
                    roi_act = active_buf[y0:y1, x0:x1]
                    roi_act[:] = np.maximum(roi_act, roi_tmp * np.float32(pulse_c / max(c_int, 1.0)))

                nr = max(1, int(round(float(minor_vp[k]) * 0.44)))
                if nr >= 2:
                    ang = float(orient[k])
                    nox = int(round(float(cx_vp[k]) - np.cos(ang) * float(major_vp[k]) * 0.08))
                    noy = int(round(float(cy_vp[k]) - np.sin(ang) * float(major_vp[k]) * 0.08))
                    na2 = max(1, int(round(nr * float(nuc_asp[k]))))
                    ang_deg = float(np.degrees(ang)) + float(nuc_aoff[k])
                    cv2.ellipse(
                        nuc_mask, (nox, noy), (nr, na2), ang_deg, 0, 360, 0.36, -1, lineType=cv2.LINE_AA
                    )

        # 3. Localized extracellular cAMP glow ONLY when SLM optogenetics is actively illuminating
        slm_glow = np.zeros((h, w), dtype=np.float32)
        if sim._slm_mask is not None and float(np.max(sim._camp)) > 1e-4:
            fov_w = w / float(scale)
            fov_h = h / float(scale)
            hh, hw = max(32, h // 4), max(32, w // 4)
            wx = ox + (np.arange(hw, dtype=np.float32) + 0.5) * (fov_w / hw)
            wy = oy + (np.arange(hh, dtype=np.float32) + 0.5) * (fov_h / hh)
            fs = float(sim._field_scale)
            camp_src = cv2.GaussianBlur(
                sim._camp.astype(np.float32), (0, 0), 1.2, borderType=cv2.BORDER_REFLECT
            )
            map_x = (wx / fs - 0.5).astype(np.float32)[None, :].repeat(hh, axis=0)
            map_y = (wy / fs - 0.5).astype(np.float32)[:, None].repeat(hw, axis=1)
            camp_vp = cv2.remap(
                camp_src, map_x, map_y,
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT,
            )
            slm_half = (1.0 - np.exp(-np.maximum(camp_vp, 0.0) / 5.0)) * np.float32(115.0 * gain)
            slm_glow = cv2.resize(slm_half, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        # Apply fine cytoplasmic biosensor granularity and subtle nuclear shadow
        cell_tex = cell_buf * np.clip(1.0 + 0.24 * fine, 0.62, 1.44)
        if np.any(nuc_mask > 0.01):
            nuc_soft = fast_blur(nuc_mask, max(0.8, 0.78 * scale))
            cell_tex *= np.clip(1.0 - nuc_soft, 0.54, 1.0)

        # Optical PSF + soft localized extracellular diffusion glow radiating ONLY off active cells & mounds
        in_focus = fast_blur(cell_tex, max(0.48, 0.44 * np.sqrt(scale)))
        halo_near = fast_blur(active_buf * 0.90 + cell_tex * 0.25, max(2.2, 3.2 * scale))
        halo_wide = fast_blur(active_buf * 0.85, max(7.0, 11.0 * scale))

        bg = (self.CAMP_BG + coarse * 0.45 + fine * 0.28).astype(np.float32)
        img = bg + in_focus + halo_near * 0.42 + halo_wide * 0.28 + slm_glow
        img *= self._vignette(h, w, 0.11)
        img = _soft_compress(img, knee=192.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
