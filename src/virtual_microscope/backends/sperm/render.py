"""Fast viewport-space CASA phase-contrast & DAPI renderer for SpermSim.

Draws visible spermatozoa, background fluid texture, uneven illumination,
and non-motile semen preparation artifacts (round cells, micro-debris)
directly into camera viewport pixels.

Optical model
-------------
* **Mode 0 (phase-contrast, 10×–100× CASA wet-mount)**:
  - Mid-light neutral gray fluid background (~166 ADU) with subtle
    world-anchored fluid micro-texture and mild off-center Köhler
    illumination / vignetting so bright halos have ample headroom.
  - Pyriform/pear-shaped mammalian sperm heads with distinct optical
    zones: translucent lighter anterior **acrosomal cap** bounded by a
    crisp membrane rim, darker chromatin-dense **post-acrosomal base**,
    and longitudinal **3D roll** modulation (narrowing + increased
    refractile "head flashing" when tumbling edge-on).
  - Physical gradient-derived **phase-contrast halo**
    ``np.clip(blur(extra, sigma) - extra, 0, None)`` that hugs the outside
    of refractile heads and flanks the mitochondrial midpiece without
    washing out interior contrast.
  - Smoothly tapered flagellum: sleeker, darker **midpiece** behind the
    neck tapering seamlessly into a fine sinuous **principal piece** and
    fading, delicate **end piece** (sub-pixel area-attenuated at low mag,
    anti-aliased tapered ribbon polygons at high mag).
  - Sparse, subtly defocused background **round cells** and tiny
    **micro-debris** specks anchored to the chamber floor (cached per
    stage/objective viewport for multi-hundred-FPS rendering).

* **Mode 1 (DAPI epifluorescence)**:
  - Oval chromatin nuclei shifted slightly posteriorly inside each head
    (authentic **acrosomal exclusion**), dome-shaped 3D intensity profile,
    per-cell staining heterogeneity, subtle chromatin texture at high
    magnification, and faint widefield haze on a clean dark background.
"""

from __future__ import annotations

import cv2
import numpy as np

# Fixed-point subpixel shift for OpenCV anti-aliased drawing (8x precision)
_SHIFT = 3
_SHIFT_MUL = float(1 << _SHIFT)

# Precomputed local head templates (u along heading [-0.5, 0.5], v lateral)
_N_HEAD_PTS = 24
_THETA = np.linspace(0.0, 2.0 * np.pi, _N_HEAD_PTS, endpoint=False)
_CT = np.cos(_THETA)
_ST = np.sin(_THETA)

# Pear / pyriform human sperm head contour: fuller anteriorly, gently
# tapering toward the posterior basal plate / neck junction.
_HEAD_TAPER = 1.0 + 0.11 * _CT - 0.05 * (_CT ** 2)
_HEAD_U = 0.50 * _CT
_HEAD_V = 0.50 * _ST * _HEAD_TAPER

# Posterior post-acrosomal / nuclear base (~posterior 58% of head, darker)
_POST_U = -0.17 + 0.29 * _CT
_POST_V = 0.39 * _ST * (1.0 + 0.10 * _CT)

# Equatorial / anterior refractile core (brightens when head rolls edge-on)
_GLINT_U = 0.06 + 0.22 * _CT
_GLINT_V = 0.25 * _ST

# DAPI chromatin nucleus (posteriorly offset: acrosomal exclusion)
_NUC_U = -0.13 + 0.32 * _CT
_NUC_V = 0.39 * _ST * (1.0 + 0.08 * _CT)
_NUC_CORE_U = -0.14 + 0.19 * _CT
_NUC_CORE_V = 0.23 * _ST

# Flagellum discretization: 28 points from neck (0) to tip (1)
_N_TAIL_PTS = 28
_TAIL_U = np.linspace(0.0, 1.0, _N_TAIL_PTS, dtype=np.float32)
_TAIL_ENV = (_TAIL_U ** 1.25).astype(np.float32)
_TAIL_U2 = (_TAIL_U ** 2).astype(np.float32)

# Tapered flagellum bands drawn back-to-front (faint tip -> sleek midpiece)
# (i0, i1, half_width_start_wpx, half_width_end_wpx, dark_val_u8, halo_val_u8)
_TAIL_BANDS = (
    (23, 27, 0.09, 0.04, 42, 0),     # end piece (tip)
    (19, 24, 0.14, 0.09, 78, 0),     # end piece (proximal)
    (14, 20, 0.18, 0.14, 118, 16),   # distal principal piece
    (9, 15, 0.23, 0.18, 152, 32),    # mid principal piece
    (5, 10, 0.28, 0.23, 182, 54),    # proximal principal piece
    (0, 6, 0.38, 0.28, 224, 118),    # mitochondrial midpiece
)

# Precomputed normalized half-width ramps for each band
_BAND_RAMPS = tuple(
    np.linspace(hw0, hw1, i1 - i0 + 1, dtype=np.float32)
    for i0, i1, hw0, hw1, _, _ in _TAIL_BANDS
)

_TEX_WORLD = 256.0
_TEX_PX_PER_WORLD = 2.0


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 images using power-of-two downsampling
    for large sigmas (matching vmteach.optics.blur)."""
    if sigma <= 0.3:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _ribbon_poly(pts: np.ndarray, normals: np.ndarray,
                 hw: np.ndarray) -> np.ndarray:
    """Build a fixed-point (shift=_SHIFT) tapered ribbon polygon around pts."""
    off = normals * hw[:, None]
    poly = np.empty((len(pts) * 2, 2), dtype=np.float32)
    poly[:len(pts)] = pts + off
    poly[len(pts):] = (pts - off)[::-1]
    return np.rint(poly * _SHIFT_MUL).astype(np.int32)


class SpermRenderer:
    """Viewport-space phase-contrast and DAPI renderer for SpermSim."""

    # Phase-contrast optical constants (8-bit gray scale, nominal exposure=50ms)
    PHASE_BG = 166.0
    PHASE_DARK_MAX = 82.0       # peak darkness (post-acrosomal base / rim)
    PHASE_LIGHT_MAX = 48.0      # peak interior refractile brightness (edge-on)
    PHASE_HALO_GAIN = 225.0     # bright white phase-contrast halo gain

    # DAPI fluorescence constants (pre-_apply_exposure; nominal exp=50 -> 0.5x)
    DAPI_BG = 4.0
    DAPI_PEAK = 230.0

    def __init__(self, seed: int = 42):
        self._seed = int(seed)
        rng = np.random.default_rng(self._seed + 918273)

        # High-res periodic fluid micro-texture tile (stays fine even at 40x)
        n = int(_TEX_WORLD * _TEX_PX_PER_WORLD)  # 512x512
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        white = np.fft.fft2(rng.standard_normal((n, n)))
        g_fine = np.exp(-2.0 * (np.pi * 1.6) ** 2 * k2)
        g_mid = np.exp(-2.0 * (np.pi * 5.0) ** 2 * k2)
        tile = (0.65 * np.real(np.fft.ifft2(white * g_fine))
                + 0.35 * np.real(np.fft.ifft2(white * g_mid)))
        tile = (tile - tile.mean()) / (tile.std() + 1e-6)
        self._fluid_tile = tile.astype(np.float32)

        # Finer chromatin / round-cell granularity tile
        g_chr = np.exp(-2.0 * (np.pi * 1.1) ** 2 * k2)
        chr_tile = np.real(np.fft.ifft2(
            np.fft.fft2(rng.standard_normal((n, n))) * g_chr
        ))
        chr_tile = (chr_tile - chr_tile.mean()) / (chr_tile.std() + 1e-6)
        self._chromatin_tile = chr_tile.astype(np.float32)

        self._tile_cache: dict[tuple[str, float], np.ndarray] = {}
        self._illum_cache: dict[tuple[int, int], np.ndarray] = {}
        self._hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._bg_cache: tuple | None = None

        # Subtle off-center Köhler illumination hotspot (deterministic per seed)
        self._illum_cx = float(rng.uniform(-0.14, 0.14))
        self._illum_cy = float(rng.uniform(-0.14, 0.14))

    # ── Cached optical maps ──────────────────────────────────────────────

    def _get_illum_map(self, shape: tuple[int, int]) -> np.ndarray:
        """Mild uneven Köhler illumination + corner vignetting."""
        cached = self._illum_cache.get(shape)
        if cached is not None:
            return cached
        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - w * 0.5) / (w * 0.5)
        yn = (yy - h * 0.5) / (h * 0.5)
        r2 = (xn - self._illum_cx) ** 2 + (yn - self._illum_cy) ** 2
        illum = (1.03 - 0.085 * r2 + 0.016 * (xn * 0.7 - yn * 0.5)).astype(np.float32)
        self._illum_cache[shape] = illum
        return illum

    def _get_resampled_tile(self, name: str, scale: float) -> np.ndarray:
        key = (name, round(scale, 3))
        tile = self._tile_cache.get(key)
        if tile is None:
            src = self._fluid_tile if name == "fluid" else self._chromatin_tile
            n = max(32, min(1024, int(round(_TEX_WORLD * scale))))
            interp = cv2.INTER_AREA if n < src.shape[0] else cv2.INTER_LINEAR
            tile = cv2.resize(src, (n, n), interpolation=interp)
            self._tile_cache[key] = tile
        return tile

    def _sample_world_tile(
        self, name: str, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Tile a world-anchored texture cleanly into the viewport."""
        h, w = shape
        tile = self._get_resampled_tile(name, scale)
        n = tile.shape[0]
        ox = int(round(origin[0] * scale)) % n
        oy = int(round(origin[1] * scale)) % n
        ix = (np.arange(w) + ox) % n
        iy = (np.arange(h) + oy) % n
        return tile[iy[:, None], ix[None, :]]

    def get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic camera sensor hot pixels (for fluorescence mode)."""
        cached = self._hot_cache.get(shape)
        if cached is None:
            rng = np.random.default_rng(self._seed + 55123 + shape[0])
            n = max(1, int(1.0e-4 * shape[0] * shape[1]))
            idx = rng.choice(shape[0] * shape[1], n, replace=False)
            amp = rng.uniform(10.0, 28.0, n).astype(np.float32)
            cached = (idx, amp)
            self._hot_cache[shape] = cached
        return cached

    def _get_phase_background(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return cached (bg_img, bg_extra) containing fluid texture, round
        cells, and micro-debris anchored to the chamber floor for this FOV."""
        key = (round(origin[0], 3), round(origin[1], 3), round(scale, 4), shape)
        if self._bg_cache is not None and self._bg_cache[0] == key:
            return self._bg_cache[1], self._bg_cache[2]

        h, w = shape
        ox, oy = origin
        fluid = self._sample_world_tile("fluid", origin, scale, shape)
        img = (self.PHASE_BG + 1.5 * fluid).astype(np.float32)
        extra = np.zeros((h, w), dtype=np.float32)

        # 1. Background round cells (immature germ cells / leukocytes):
        #    slightly defocused circular bodies with granular pale center,
        #    darker rim, and soft phase halo.
        rc = getattr(sim, "_round_cells", None)
        if rc is not None and len(rc):
            rc_dark = np.zeros((h, w), np.uint8)
            rc_core = np.zeros((h, w), np.uint8)
            rc_extra = np.zeros((h, w), np.uint8)
            any_rc = False
            for x, y, r, alpha in rc:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3 and rp >= 1.0:
                    any_rc = True
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad_o = max(1, int(round(rp * _SHIFT_MUL)))
                    rad_i = max(1, int(round(rp * 0.66 * _SHIFT_MUL)))
                    cv2.circle(rc_dark, ctr, rad_o, int(round(205 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.circle(rc_core, ctr, rad_i, int(round(235 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.circle(rc_extra, ctr, rad_o, int(round(190 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            if any_rc:
                tex = self._sample_world_tile("chromatin", origin, scale, shape)
                sig_rc = max(0.8, 0.80 * scale)
                d_f = blur(rc_dark.astype(np.float32) * (1.0 / 255.0), sig_rc)
                c_f = blur(rc_core.astype(np.float32) * (1.0 / 255.0), sig_rc * 0.72)
                e_f = blur(rc_extra.astype(np.float32) * (1.0 / 255.0), sig_rc * 0.60)
                img -= 36.0 * d_f
                img += 50.0 * c_f * (1.0 + 0.16 * tex)
                extra += 0.58 * e_f

        # 2. Tiny micro-debris specks (sharp dark dust + soft defocused specks)
        debris = getattr(sim, "_debris", None)
        if debris is not None and len(debris):
            sharp = np.zeros((h, w), np.uint8)
            soft = np.zeros((h, w), np.uint8)
            any_sharp = False
            any_soft = False
            for x, y, r, darkness, is_soft in debris:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3:
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad = max(2, int(round(max(rp, 0.45) * _SHIFT_MUL)))
                    val = int(np.clip(round(darkness * 255.0), 30, 255))
                    if is_soft > 0.5:
                        cv2.circle(soft, ctr, rad, val, -1,
                                   lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_soft = True
                    else:
                        cv2.circle(sharp, ctr, rad, val, -1,
                                   lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_sharp = True
            if any_sharp:
                sf = blur(sharp.astype(np.float32) * (1.0 / 255.0), max(0.35, 0.28 * scale))
                img -= 44.0 * sf
                extra += 0.35 * sf
            if any_soft:
                df = blur(soft.astype(np.float32) * (1.0 / 255.0), max(0.9, 1.0 * scale))
                img -= 24.0 * df
                extra += 0.25 * df

        self._bg_cache = (key, img, extra)
        return img, extra

    # ── Geometry helpers ─────────────────────────────────────────────────

    @staticmethod
    def _transform_poly(
        u_tmpl: np.ndarray, v_tmpl: np.ndarray,
        cx: float, cy: float, cos_h: float, sin_h: float,
        length_px: float, width_px: float,
    ) -> np.ndarray:
        """Map local (u, v) contour into fixed-point viewport int32 polygon."""
        lu = u_tmpl * length_px
        lv = v_tmpl * width_px
        px = cx + cos_h * lu - sin_h * lv
        py = cy + sin_h * lu + cos_h * lv
        pts = np.empty((len(u_tmpl), 2), dtype=np.int32)
        pts[:, 0] = np.rint(px * _SHIFT_MUL).astype(np.int32)
        pts[:, 1] = np.rint(py * _SHIFT_MUL).astype(np.int32)
        return pts

    @staticmethod
    def _tail_centerline(
        base_x: float, base_y: float, cos_h: float, sin_h: float,
        tail_len: float, wave_lam: float, wave_amp: float,
        beat_phase: float, curve_omega: float,
        origin: tuple[float, float], scale: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute flagellum centerline (N, 2) and unit normals (N, 2) in
        viewport pixel coordinates, with fast finite-difference tangents."""
        s = _TAIL_U * tail_len
        theta_w = (2.0 * np.pi / wave_lam) * s - beat_phase
        disp = (
            wave_amp * _TAIL_ENV * (
                np.sin(theta_w) + 0.15 * np.sin(2.0 * theta_w + 0.35)
            )
            - curve_omega * 52.0 * _TAIL_U2
        )

        # Fast central/forward finite difference for arc-length foreshortening
        inv_ds = (_N_TAIL_PTS - 1) / tail_len
        ddisp = np.empty_like(disp)
        ddisp[0] = (disp[1] - disp[0]) * inv_ds
        ddisp[-1] = (disp[-1] - disp[-2]) * inv_ds
        ddisp[1:-1] = (disp[2:] - disp[:-2]) * (0.5 * inv_ds)
        slope_cos = 1.0 / np.sqrt(1.0 + ddisp * ddisp)
        ds = tail_len / (_N_TAIL_PTS - 1)
        s_eff = np.empty_like(s)
        s_eff[0] = 0.0
        s_eff[1:] = np.cumsum(0.5 * (slope_cos[:-1] + slope_cos[1:]) * ds)

        tx, ty = -cos_h, -sin_h
        px_u, py_u = -ty, tx
        wx = base_x + tx * s_eff + px_u * disp
        wy = base_y + ty * s_eff + py_u * disp

        pts = np.empty((_N_TAIL_PTS, 2), dtype=np.float32)
        pts[:, 0] = (wx - origin[0]) * scale
        pts[:, 1] = (wy - origin[1]) * scale

        dx = np.empty(_N_TAIL_PTS, dtype=np.float32)
        dy = np.empty(_N_TAIL_PTS, dtype=np.float32)
        dx[0] = pts[1, 0] - pts[0, 0]
        dy[0] = pts[1, 1] - pts[0, 1]
        dx[-1] = pts[-1, 0] - pts[-2, 0]
        dy[-1] = pts[-1, 1] - pts[-2, 1]
        dx[1:-1] = pts[2:, 0] - pts[:-2, 0]
        dy[1:-1] = pts[2:, 1] - pts[:-2, 1]
        inv_n = 1.0 / (np.hypot(dx, dy) + 1e-6)
        normals = np.empty_like(pts)
        normals[:, 0] = -dy * inv_n
        normals[:, 1] = dx * inv_n
        return pts, normals

    @staticmethod
    def _visible_indices(sim, origin: tuple[float, float], scale: float,
                         shape: tuple[int, int]) -> list[int]:
        """Indices of sperm whose head or tail could touch the viewport."""
        h, w = shape
        ox, oy = origin
        margin = (sim._tail_length * 1.25 + sim._head_length + 8.0) * scale
        xs = (sim._head_x - ox) * scale
        ys = (sim._head_y - oy) * scale
        mask = (xs >= -margin) & (xs <= w + margin) & (ys >= -margin) & (ys <= h + margin)
        return np.flatnonzero(mask).tolist()

    # ── Phase-contrast rendering (mode 0) ────────────────────────────────

    def _draw_sperm_layer_phase(
        self, sim, indices: list[int],
        origin: tuple[float, float], scale: float, shape: tuple[int, int],
        blur_sigma: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render a focus-layer of sperm into (delta_img, extra_phase) using
        only 3 compact uint8 canvases and at most 1 blur pass."""
        h, w = shape
        ox, oy = origin

        dark_u8 = np.zeros((h, w), np.uint8)
        light_u8 = np.zeros((h, w), np.uint8)
        extra_u8 = np.zeros((h, w), np.uint8)
        rim_thick = max(1, int(round(0.32 * scale)))

        for i in indices:
            heading = float(sim._heading[i])
            cos_h = float(np.cos(heading))
            sin_h = float(np.sin(heading))
            hx = float(sim._head_x[i])
            hy = float(sim._head_y[i])

            hlen = sim._head_length * float(sim._head_len_scale[i])
            hwid = sim._head_width * float(sim._head_wid_scale[i])
            tlen = sim._tail_length * float(sim._tail_len_scale[i])

            # Longitudinal 3D roll: narrows apparent width & boosts refractility
            c_roll = abs(float(np.cos(sim._roll_phase[i])))
            edge = 1.0 - c_roll
            w_roll = 0.68 + 0.32 * c_roll

            cx = (hx - ox) * scale
            cy = (hy - oy) * scale
            hlen_px = hlen * scale
            hwid_px = hwid * w_roll * scale

            # 1. Flagellum drawn back-to-front (faint tip -> sleek midpiece)
            base_x = hx - cos_h * (0.43 * hlen)
            base_y = hy - sin_h * (0.43 * hlen)
            pts, normals = self._tail_centerline(
                base_x, base_y, cos_h, sin_h,
                tlen, sim._wave_lam, sim._wave_amp,
                float(sim._beat_phase[i]), float(sim._curve_omega[i]),
                origin, scale,
            )

            for b_idx, (i0, i1, hw0, hw1, d_val, h_val) in enumerate(_TAIL_BANDS):
                seg = pts[i0:i1 + 1]
                avg_w_px = (hw0 + hw1) * scale
                if avg_w_px >= 1.35:
                    nseg = normals[i0:i1 + 1]
                    poly = _ribbon_poly(seg, nseg, _BAND_RAMPS[b_idx] * scale)
                    cv2.fillPoly(dark_u8, [poly], d_val,
                                 lineType=cv2.LINE_AA, shift=_SHIFT)
                    if h_val > 0:
                        cv2.fillPoly(extra_u8, [poly], h_val,
                                     lineType=cv2.LINE_AA, shift=_SHIFT)
                else:
                    cov = min(1.0, avg_w_px / 1.10)
                    eff_d = max(14, int(round(d_val * cov)))
                    seg_i = np.rint(seg * _SHIFT_MUL).astype(np.int32)
                    cv2.polylines(dark_u8, [seg_i], False, eff_d,
                                  thickness=1, lineType=cv2.LINE_AA,
                                  shift=_SHIFT)
                    if h_val > 0:
                        eff_h = int(round(h_val * cov))
                        if eff_h > 4:
                            cv2.polylines(extra_u8, [seg_i], False, eff_h,
                                          thickness=1, lineType=cv2.LINE_AA,
                                          shift=_SHIFT)

            # 2. Pyriform head: translucent anterior acrosomal cap, crisp dark
            #    membrane rim, dark chromatin-dense post-acrosomal base, and
            #    edge-on refractile sheen (drawn over neck so zero overlap blob)
            body_poly = self._transform_poly(
                _HEAD_U, _HEAD_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            post_poly = self._transform_poly(
                _POST_U, _POST_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            glint_poly = self._transform_poly(
                _GLINT_U, _GLINT_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )

            # Lighter translucent anterior fill (overwrites neck base cleanly)
            acro_dark = int(round(88.0 - 24.0 * edge))
            # Crisp darker membrane outline around entire head (like real phase!)
            rim_dark = int(round(192.0 - 20.0 * edge))
            # Dense dark post-acrosomal / nuclear cup
            post_dark = int(round(238.0 - 38.0 * edge))
            # Refractile phase-halo source (stronger when tumbling edge-on)
            extra_val = int(np.clip(round(192.0 + 63.0 * edge), 0, 255))
            # Interior refractile sheen: subtle anterior gloss flat-on, strong
            # bright "head flashing" when tumbling edge-on
            glint_val = int(np.clip(round(255.0 * (0.16 + 0.84 * (edge ** 1.25))), 0, 255))

            cv2.fillPoly(dark_u8, [body_poly], acro_dark,
                         lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(dark_u8, [body_poly], True, rim_dark,
                          thickness=rim_thick, lineType=cv2.LINE_AA,
                          shift=_SHIFT)
            cv2.fillPoly(dark_u8, [post_poly], post_dark,
                         lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(light_u8, [glint_poly], glint_val,
                         lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(extra_u8, [body_poly], extra_val,
                         lineType=cv2.LINE_AA, shift=_SHIFT)

        # Combine linearly BEFORE a single blur pass (5x fewer GaussianBlurs!)
        delta = (
            (self.PHASE_LIGHT_MAX / 255.0) * light_u8.astype(np.float32)
            - (self.PHASE_DARK_MAX / 255.0) * dark_u8.astype(np.float32)
        )
        extra = extra_u8.astype(np.float32) * (1.0 / 255.0)

        if blur_sigma > 0.3:
            delta = blur(delta, blur_sigma)
            extra = blur(extra, blur_sigma * 0.65)
        return delta, extra

    def render_phase_contrast(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render a realistic phase-contrast CASA frame (uint8, viewport-sized)."""
        bg_img, bg_extra = self._get_phase_background(sim, origin, scale, shape)
        img = bg_img.copy()
        extra = bg_extra.copy()

        vis = self._visible_indices(sim, origin, scale, shape)
        if vis:
            sharp_idx = [i for i in vis if sim._z_layer[i] < 0.5]
            defoc_idx = [i for i in vis if sim._z_layer[i] >= 0.5]

            if defoc_idx:
                sig_z = max(0.85, 0.72 * scale)
                d_delta, d_extra = self._draw_sperm_layer_phase(
                    sim, defoc_idx, origin, scale, shape, blur_sigma=sig_z
                )
                img += 0.85 * d_delta
                extra = np.maximum(extra, 0.82 * d_extra)

            if sharp_idx:
                # Subtle optical softness for in-focus cells; OpticalPipeline
                # adds the final camera PSF on top.
                sig_s = 0.42 if scale >= 2.0 else 0.0
                s_delta, s_extra = self._draw_sperm_layer_phase(
                    sim, sharp_idx, origin, scale, shape, blur_sigma=sig_s
                )
                img += s_delta
                extra = np.maximum(extra, s_extra)

        # Physical gradient-derived bright white phase-contrast halo:
        # strictly positive outside refractile edges, zero inside heads
        if vis or len(getattr(sim, "_round_cells", ())):
            halo_sig = max(1.20, 1.65 * scale)
            halo = np.clip(blur(extra, halo_sig) - extra, 0.0, None)
            img += self.PHASE_HALO_GAIN * halo

        # Apply smooth off-center illumination & gentle corner vignetting
        img *= self._get_illum_map(shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── DAPI fluorescence rendering (mode 1) ─────────────────────────────

    def render_dapi(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render DAPI chromatin fluorescence (uint8, viewport-sized)."""
        h, w = shape
        ox, oy = origin
        vis = self._visible_indices(sim, origin, scale, shape)
        if not vis:
            return np.full((h, w), int(self.DAPI_BG), dtype=np.uint8)

        nuc_sharp = np.zeros((h, w), np.uint8)
        nuc_defoc = np.zeros((h, w), np.uint8)
        has_sharp = False
        has_defoc = False

        for i in vis:
            heading = float(sim._heading[i])
            cos_h = float(np.cos(heading))
            sin_h = float(np.sin(heading))
            hx = float(sim._head_x[i])
            hy = float(sim._head_y[i])

            hlen = sim._head_length * float(sim._head_len_scale[i])
            hwid = sim._head_width * float(sim._head_wid_scale[i])
            c_roll = abs(float(np.cos(sim._roll_phase[i])))
            w_roll = 0.72 + 0.28 * c_roll

            cx = (hx - ox) * scale
            cy = (hy - oy) * scale
            hlen_px = hlen * scale
            hwid_px = hwid * w_roll * scale

            expr = float(sim._dapi_expr[i])
            outer_v = int(np.clip(round(0.68 * expr / 1.35 * 255.0), 1, 255))
            core_v = int(np.clip(round(1.00 * expr / 1.35 * 255.0), 1, 255))

            outer_poly = self._transform_poly(
                _NUC_U, _NUC_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            core_poly = self._transform_poly(
                _NUC_CORE_U, _NUC_CORE_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )

            if sim._z_layer[i] >= 0.5:
                has_defoc = True
                target = nuc_defoc
            else:
                has_sharp = True
                target = nuc_sharp
            cv2.fillPoly(target, [outer_poly], outer_v,
                         lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(target, [core_poly], core_v,
                         lineType=cv2.LINE_AA, shift=_SHIFT)

        sig_base = max(0.42, 0.45 * min(scale, 3.0))
        field = np.zeros((h, w), dtype=np.float32)
        if has_sharp:
            field += blur(nuc_sharp.astype(np.float32) * (1.0 / 255.0), sig_base)
        if has_defoc:
            field += 0.82 * blur(
                nuc_defoc.astype(np.float32) * (1.0 / 255.0), max(0.95, 0.85 * scale)
            )

        sig = field * (self.DAPI_PEAK * 1.15)

        if scale >= 1.5:
            chr_tex = self._sample_world_tile("chromatin", origin, scale, shape)
            sig *= (1.0 + 0.08 * chr_tex)

        # Subtle widefield out-of-focus fluorescence haze
        sig += 0.055 * blur(sig, max(2.0, 2.8 * scale))

        # Apply epi-illumination falloff ONLY to fluorescence emission (not dark
        # camera baseline!) so background never shows uint8 quantization rings.
        img = self.DAPI_BG + sig * self._get_illum_map(shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
