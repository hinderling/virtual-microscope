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

# Pear / pyriform human sperm head contour: smoothly rounded anteriorly,
# gently tapering toward the posterior basal plate / neck junction.
_HEAD_TAPER = 1.0 + 0.13 * _CT - 0.06 * (_CT ** 2)
_HEAD_U = 0.50 * _CT
_HEAD_V = 0.50 * _ST * _HEAD_TAPER

# Anterior acrosomal cap (~anterior 48% of head: bright phase-light crescent)
_ACRO_U = 0.16 + 0.27 * _CT
_ACRO_V = 0.37 * _ST * (1.0 - 0.12 * _CT)

# Posterior post-acrosomal / chromatin base (~posterior 54% of head: phase-dark)
_POST_U = -0.17 + 0.29 * _CT
_POST_V = 0.40 * _ST * (1.0 + 0.12 * _CT)

# Subtle equatorial / anterior refractile core (brightens when head rolls edge-on)
_GLINT_U = 0.12 + 0.20 * _CT
_GLINT_V = 0.24 * _ST

# DAPI chromatin nucleus (posteriorly offset: authentic acrosomal exclusion)
_NUC_U = -0.14 + 0.31 * _CT
_NUC_V = 0.38 * _ST * (1.0 + 0.08 * _CT)
_NUC_CORE_U = -0.15 + 0.18 * _CT
_NUC_CORE_V = 0.22 * _ST

# Flagellum discretization: 40 points from neck (0) to tip (1) for silky traveling wave
_N_TAIL_PTS = 40
_TAIL_U = np.linspace(0.0, 1.0, _N_TAIL_PTS, dtype=np.float32)
# Fluid proximal-to-distal wave amplitude envelope: begins gently behind the
# stiff neck/midpiece and sweeps into graceful distal S-curves (matching real CASA)
_TAIL_ENV = (0.12 * _TAIL_U + 0.88 * (_TAIL_U ** 1.18)).astype(np.float32)
_TAIL_U2 = (_TAIL_U ** 2).astype(np.float32)

# Smoothly graded 12-band tapered flagellum drawn tip-to-midpiece
# Eliminates any discrete width/contrast jump between midpiece and principal piece
# (i0, i1, half_width_start_wpx, half_width_end_wpx, dark_val_u8, halo_val_u8)
_TAIL_BANDS = (
    (36, 39, 0.065, 0.030, 34, 0),    # delicate translucent end piece tip
    (32, 37, 0.095, 0.065, 58, 4),    # proximal end piece
    (28, 33, 0.125, 0.095, 82, 9),    # far distal principal piece
    (24, 29, 0.155, 0.125, 106, 15),  # distal principal piece
    (20, 25, 0.185, 0.155, 128, 23),  # mid-distal principal piece
    (16, 21, 0.215, 0.185, 148, 32),  # mid principal piece
    (12, 17, 0.245, 0.215, 166, 44),  # mid-proximal principal piece
    (8, 13, 0.280, 0.245, 182, 62),   # proximal principal piece
    (5, 9, 0.325, 0.280, 196, 88),    # annulus transition (midpiece -> principal)
    (3, 6, 0.375, 0.325, 208, 118),   # distal mitochondrial midpiece
    (1, 4, 0.415, 0.375, 216, 145),   # mid mitochondrial midpiece
    (0, 2, 0.435, 0.415, 220, 160),   # neck / proximal mitochondrial sheath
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

    # Authentic positive phase-contrast optical constants (mid-gray ~138 ADU)
    PHASE_BG = 138.0
    PHASE_DARK_MAX = 78.0       # peak darkness (post-acrosomal base / rim / midpiece)
    PHASE_LIGHT_MAX = 72.0      # peak interior acrosomal cap & refractile head flash
    PHASE_HALO_GAIN = 225.0     # crisp bright white Zernike phase-contrast halo gain

    # DAPI fluorescence constants (pre-_apply_exposure; nominal exp=50 -> 0.5x)
    DAPI_BG = 3.5
    DAPI_PEAK = 220.0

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
        self._opt_bg_cache: tuple | None = None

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
        illum = (1.015 - 0.045 * r2 + 0.010 * (xn * 0.7 - yn * 0.5)).astype(np.float32)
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
        img = (self.PHASE_BG + 1.0 * fluid).astype(np.float32)
        extra = np.zeros((h, w), dtype=np.float32)

        # 1. Sparse faint out-of-focus seminal specs (subtle low-contrast, never cartoon rings)
        rc = getattr(sim, "_round_cells", None)
        if rc is not None and len(rc):
            rc_dark = np.zeros((h, w), np.uint8)
            rc_extra = np.zeros((h, w), np.uint8)
            any_rc = False
            for x, y, r, alpha in rc:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3 and rp >= 0.8:
                    any_rc = True
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad_o = max(1, int(round(rp * _SHIFT_MUL)))
                    cv2.circle(rc_dark, ctr, rad_o, int(round(160 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.circle(rc_extra, ctr, rad_o, int(round(130 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            if any_rc:
                sig_rc = max(1.5, 1.8 * scale)
                d_f = blur(rc_dark.astype(np.float32) * (1.0 / 255.0), sig_rc)
                e_f = blur(rc_extra.astype(np.float32) * (1.0 / 255.0), sig_rc * 0.85)
                img -= 20.0 * d_f
                extra += 0.32 * e_f

        # 2. Tiny seminal micro-debris specks (sharp dark dust, soft specs, & few refractile bright dots)
        debris = getattr(sim, "_debris", None)
        if debris is not None and len(debris):
            sharp = np.zeros((h, w), np.uint8)
            soft = np.zeros((h, w), np.uint8)
            bright = np.zeros((h, w), np.uint8)
            any_sharp = False
            any_soft = False
            any_bright = False
            for idx_d, (x, y, r, darkness, is_soft) in enumerate(debris):
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3:
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad = max(2, int(round(max(rp, 0.35) * _SHIFT_MUL)))
                    val = int(np.clip(round(darkness * 255.0), 30, 255))
                    if idx_d % 7 == 0:
                        cv2.circle(bright, ctr, rad, val, -1,
                                   lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_bright = True
                    elif is_soft > 0.5:
                        cv2.circle(soft, ctr, rad, val, -1,
                                   lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_soft = True
                    else:
                        cv2.circle(sharp, ctr, rad, val, -1,
                                   lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_sharp = True
            if any_sharp:
                sf = blur(sharp.astype(np.float32) * (1.0 / 255.0), max(0.32, 0.25 * scale))
                img -= 48.0 * sf
                extra += 0.30 * sf
            if any_soft:
                df = blur(soft.astype(np.float32) * (1.0 / 255.0), max(1.0, 1.15 * scale))
                img -= 22.0 * df
                extra += 0.20 * df
            if any_bright:
                bf = blur(bright.astype(np.float32) * (1.0 / 255.0), max(0.40, 0.35 * scale))
                img += 68.0 * bf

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
        neck_yaw: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute flagellum centerline (N, 2) and unit normals (N, 2) in
        viewport pixel coordinates, with arc-length preserving traveling S-wave."""
        s = _TAIL_U * tail_len
        theta_w = (2.0 * np.pi / wave_lam) * s - beat_phase
        # Smooth neck tangent continuity: proximal tail starts aligned with head yaw
        # and transitions seamlessly into the traveling bending wave
        prox_blend = np.exp(-(_TAIL_U / 0.14) ** 2)
        disp_wave = wave_amp * _TAIL_ENV * (
            np.sin(theta_w) + 0.18 * np.sin(2.0 * theta_w + 0.40)
        )
        # Remove zero-offset at neck so tail attaches seamlessly to basal plate
        disp = (
            disp_wave * (1.0 - 0.85 * prox_blend)
            - neck_yaw * (tail_len * 0.16) * _TAIL_U * np.exp(-(_TAIL_U / 0.35))
            - curve_omega * 62.0 * _TAIL_U2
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
            # Wave-coupled instantaneous head yaw (authentic ALH rocking)
            yaw_i = (
                float(sim._head_yaw_amp[i]) * float(np.sin(sim._beat_phase[i]))
                if hasattr(sim, "_head_yaw_amp") else 0.0
            )
            heading = float(sim._heading[i])
            head_ang = heading + yaw_i
            cos_p = float(np.cos(heading))
            sin_p = float(np.sin(heading))
            cos_h = float(np.cos(head_ang))
            sin_h = float(np.sin(head_ang))
            hx = float(sim._head_x[i])
            hy = float(sim._head_y[i])

            hlen = sim._head_length * float(sim._head_len_scale[i])
            hwid = sim._head_width * float(sim._head_wid_scale[i])
            tlen = sim._tail_length * float(sim._tail_len_scale[i])
            w_amp = sim._wave_amp * (
                float(sim._wave_amp_scale[i]) if hasattr(sim, "_wave_amp_scale") else 1.0
            )
            w_lam = sim._wave_lam * (
                float(sim._wave_lam_scale[i]) if hasattr(sim, "_wave_lam_scale") else 1.0
            )

            # Longitudinal 3D roll: narrows apparent width & boosts refractility
            c_roll = abs(float(np.cos(sim._roll_phase[i])))
            edge = 1.0 - c_roll
            w_roll = 0.66 + 0.34 * c_roll

            cx = (hx - ox) * scale
            cy = (hy - oy) * scale
            hlen_px = hlen * scale
            hwid_px = hwid * w_roll * scale

            # 1. Flagellum drawn back-to-front (faint tip -> sleek midpiece)
            base_x = hx - cos_h * (0.43 * hlen)
            base_y = hy - sin_h * (0.43 * hlen)
            pts, normals = self._tail_centerline(
                base_x, base_y, cos_p, sin_p,
                tlen, w_lam, w_amp,
                float(sim._beat_phase[i]), float(sim._curve_omega[i]),
                origin, scale, neck_yaw=yaw_i,
            )

            for b_idx, (i0, i1, hw0, hw1, d_val, h_val) in enumerate(_TAIL_BANDS):
                seg = pts[i0:i1 + 1]
                avg_w_px = (hw0 + hw1) * scale
                if avg_w_px >= 1.25:
                    nseg = normals[i0:i1 + 1]
                    poly = _ribbon_poly(seg, nseg, _BAND_RAMPS[b_idx] * scale)
                    cv2.fillPoly(dark_u8, [poly], d_val,
                                 lineType=cv2.LINE_AA, shift=_SHIFT)
                    if h_val > 0:
                        cv2.fillPoly(extra_u8, [poly], h_val,
                                     lineType=cv2.LINE_AA, shift=_SHIFT)
                else:
                    cov = min(1.0, avg_w_px / 1.05)
                    eff_d = max(12, int(round(d_val * cov)))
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

            # 2. Pyriform head: softly graded translucent acrosomal cap,
            #    natural optical membrane boundary (never harsh ink outline),
            #    phase-dark chromatin base, and refractile 3D roll flash
            body_poly = self._transform_poly(
                _HEAD_U, _HEAD_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            acro_poly = self._transform_poly(
                _ACRO_U, _ACRO_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            post_poly = self._transform_poly(
                _POST_U, _POST_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            glint_poly = self._transform_poly(
                _GLINT_U, _GLINT_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )

            # Translucent anterior head interior so acrosomal cap glows softly
            acro_dark = int(round(36.0 - 16.0 * edge))
            # Soft refractive membrane contour (avoids hard drawn black ink outline)
            rim_dark = int(round(134.0 - 22.0 * edge))
            # Dense phase-dark post-acrosomal / chromatin cup (rear half of head)
            post_dark = int(round(188.0 - 30.0 * edge))
            # Refractile phase-halo source (head + midpiece get crisp bright halo)
            extra_val = int(np.clip(round(205.0 + 50.0 * edge), 0, 255))
            # Bright anterior acrosomal cap + edge-on refractile head flash
            acro_light = int(np.clip(round(142.0 + 78.0 * edge), 0, 255))
            glint_val = int(np.clip(round(255.0 * (0.54 + 0.46 * (edge ** 1.15))), 0, 255))

            cv2.fillPoly(dark_u8, [body_poly], acro_dark,
                         lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(dark_u8, [post_poly], post_dark,
                         lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(dark_u8, [body_poly], True, rim_dark,
                          thickness=rim_thick, lineType=cv2.LINE_AA,
                          shift=_SHIFT)
            cv2.fillPoly(light_u8, [acro_poly], acro_light,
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
            z_d = getattr(sim, "_z_depth", None)
            if z_d is not None:
                z_ph = getattr(sim, "_z_drift_phase", None)
                z_eff = np.clip(
                    z_d + (0.08 * np.sin(z_ph) if z_ph is not None else 0.0), 0.0, 1.0
                )
                sharp_idx = [i for i in vis if z_eff[i] < 0.35]
                mid_idx = [i for i in vis if 0.35 <= z_eff[i] < 0.72]
                deep_idx = [i for i in vis if z_eff[i] >= 0.72]
            else:
                sharp_idx = [i for i in vis if sim._z_layer[i] < 0.5]
                mid_idx = [i for i in vis if sim._z_layer[i] >= 0.5]
                deep_idx = []

            if deep_idx:
                sig_deep = max(1.35, 1.15 * scale)
                dd_delta, dd_extra = self._draw_sperm_layer_phase(
                    sim, deep_idx, origin, scale, shape, blur_sigma=sig_deep
                )
                img += 0.72 * dd_delta
                extra = np.maximum(extra, 0.65 * dd_extra)

            if mid_idx:
                sig_z = max(0.82, 0.68 * scale)
                d_delta, d_extra = self._draw_sperm_layer_phase(
                    sim, mid_idx, origin, scale, shape, blur_sigma=sig_z
                )
                img += 0.86 * d_delta
                extra = np.maximum(extra, 0.82 * d_extra)

            if sharp_idx:
                # Subtle optical softness blends internal head zones seamlessly
                sig_s = 0.52 if scale >= 2.0 else 0.34
                s_delta, s_extra = self._draw_sperm_layer_phase(
                    sim, sharp_idx, origin, scale, shape, blur_sigma=sig_s
                )
                img += s_delta
                extra = np.maximum(extra, s_extra)

        # Physical gradient-derived tight bright white Zernike phase-contrast halo:
        # hugs head & midpiece cleanly without foggy bloat
        if vis or len(getattr(sim, "_round_cells", ())):
            halo_sig = max(1.05, 1.38 * scale)
            halo = np.clip(blur(extra, halo_sig) - extra, 0.0, None)
            img += self.PHASE_HALO_GAIN * halo

        # Apply smooth off-center illumination & gentle corner vignetting
        img *= self._get_illum_map(shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Physical Optical Path Fields (Unified Transmitted Optics) ────────

    def _get_optical_background(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached (opd, absorb, scatter) for fluid + sparse round cells & seminal debris."""
        key = (round(origin[0], 3), round(origin[1], 3), round(scale, 4), shape)
        if self._opt_bg_cache is not None and self._opt_bg_cache[0] == key:
            return self._opt_bg_cache[1], self._opt_bg_cache[2], self._opt_bg_cache[3]

        h, w = shape
        ox, oy = origin
        fluid = self._sample_world_tile("fluid", origin, scale, shape)
        opd = (0.008 * fluid).astype(np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        rc = getattr(sim, "_round_cells", None)
        if rc is not None and len(rc):
            rc_u8 = np.zeros((h, w), np.uint8)
            any_rc = False
            for x, y, r, alpha in rc:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3 and rp >= 0.8:
                    any_rc = True
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad_o = max(1, int(round(rp * _SHIFT_MUL)))
                    cv2.circle(rc_u8, ctr, rad_o, int(round(200 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            if any_rc:
                rc_f = blur(rc_u8.astype(np.float32) * (1.0 / 255.0), max(1.4, 1.6 * scale))
                opd += 0.26 * rc_f
                absorb += 0.04 * rc_f
                scatter += 0.24 * rc_f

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
                    rad = max(2, int(round(max(rp, 0.35) * _SHIFT_MUL)))
                    val = int(np.clip(round(darkness * 255.0), 30, 255))
                    if is_soft > 0.5:
                        cv2.circle(soft, ctr, rad, val, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_soft = True
                    else:
                        cv2.circle(sharp, ctr, rad, val, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_sharp = True
            if any_sharp:
                sf = blur(sharp.astype(np.float32) * (1.0 / 255.0), max(0.32, 0.24 * scale))
                opd += 0.20 * sf
                absorb += 0.05 * sf
                scatter += 0.36 * sf
            if any_soft:
                df = blur(soft.astype(np.float32) * (1.0 / 255.0), max(1.0, 1.10 * scale))
                opd += 0.12 * df
                absorb += 0.02 * df
                scatter += 0.16 * df

        self._opt_bg_cache = (key, opd, absorb, scatter)
        return opd, absorb, scatter

    def _draw_sperm_layer_optical(
        self, sim, indices: list[int],
        origin: tuple[float, float], scale: float, shape: tuple[int, int],
        blur_sigma: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render a focus layer of spermatozoa into physical (opd, absorb, scatter)."""
        h, w = shape
        ox, oy = origin

        opd_u8 = np.zeros((h, w), np.uint8)
        abs_u8 = np.zeros((h, w), np.uint8)
        scat_u8 = np.zeros((h, w), np.uint8)
        rim_thick = max(1, int(round(0.30 * scale)))

        # Tail band optical strengths: (opd_u8, abs_u8, scat_u8) matching 12-band smooth taper
        band_opt = (
            (22, 5, 48),     # end piece tip
            (30, 7, 66),     # proximal end piece
            (38, 9, 82),     # far distal principal
            (46, 11, 98),    # distal principal
            (54, 14, 114),   # mid-distal principal
            (62, 16, 128),   # mid principal
            (70, 19, 142),   # mid-proximal principal
            (80, 22, 156),   # proximal principal
            (92, 26, 168),   # annulus transition
            (104, 31, 178),  # distal midpiece
            (114, 36, 186),  # mid midpiece
            (122, 40, 192),  # proximal midpiece
        )

        for i in indices:
            yaw_i = (
                float(sim._head_yaw_amp[i]) * float(np.sin(sim._beat_phase[i]))
                if hasattr(sim, "_head_yaw_amp") else 0.0
            )
            heading = float(sim._heading[i])
            head_ang = heading + yaw_i
            cos_p = float(np.cos(heading))
            sin_p = float(np.sin(heading))
            cos_h = float(np.cos(head_ang))
            sin_h = float(np.sin(head_ang))
            hx = float(sim._head_x[i])
            hy = float(sim._head_y[i])

            hlen = sim._head_length * float(sim._head_len_scale[i])
            hwid = sim._head_width * float(sim._head_wid_scale[i])
            tlen = sim._tail_length * float(sim._tail_len_scale[i])
            w_amp = sim._wave_amp * (
                float(sim._wave_amp_scale[i]) if hasattr(sim, "_wave_amp_scale") else 1.0
            )
            w_lam = sim._wave_lam * (
                float(sim._wave_lam_scale[i]) if hasattr(sim, "_wave_lam_scale") else 1.0
            )

            c_roll = abs(float(np.cos(sim._roll_phase[i])))
            edge = 1.0 - c_roll
            w_roll = 0.66 + 0.34 * c_roll

            cx = (hx - ox) * scale
            cy = (hy - oy) * scale
            hlen_px = hlen * scale
            hwid_px = hwid * w_roll * scale

            # 1. Undulating flagellum (drawn tip-to-midpiece)
            base_x = hx - cos_h * (0.43 * hlen)
            base_y = hy - sin_h * (0.43 * hlen)
            pts, normals = self._tail_centerline(
                base_x, base_y, cos_p, sin_p,
                tlen, w_lam, w_amp,
                float(sim._beat_phase[i]), float(sim._curve_omega[i]),
                origin, scale, neck_yaw=yaw_i,
            )
            for b_idx, (i0, i1, hw0, hw1, _d, _h) in enumerate(_TAIL_BANDS):
                seg = pts[i0:i1 + 1]
                avg_w_px = (hw0 + hw1) * scale
                o_val, a_val, s_val = band_opt[b_idx]
                if avg_w_px >= 1.30:
                    nseg = normals[i0:i1 + 1]
                    poly = _ribbon_poly(seg, nseg, _BAND_RAMPS[b_idx] * scale)
                    cv2.fillPoly(opd_u8, [poly], o_val, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.fillPoly(abs_u8, [poly], a_val, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.fillPoly(scat_u8, [poly], s_val, lineType=cv2.LINE_AA, shift=_SHIFT)
                else:
                    cov = min(1.0, avg_w_px / 1.05)
                    seg_i = np.rint(seg * _SHIFT_MUL).astype(np.int32)
                    cv2.polylines(opd_u8, [seg_i], False, max(12, int(round(o_val * cov))),
                                  thickness=1, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.polylines(abs_u8, [seg_i], False, max(4, int(round(a_val * cov))),
                                  thickness=1, lineType=cv2.LINE_AA, shift=_SHIFT)
                    cv2.polylines(scat_u8, [seg_i], False, max(24, int(round(s_val * max(0.45, cov)))),
                                  thickness=1, lineType=cv2.LINE_AA, shift=_SHIFT)

            # 2. Pyriform sperm head: lighter translucent anterior acrosomal cap
            #    vs denser posterior chromatin cup + crisp refractive membrane rim
            body_poly = self._transform_poly(
                _HEAD_U, _HEAD_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            acro_poly = self._transform_poly(
                _ACRO_U, _ACRO_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            post_poly = self._transform_poly(
                _POST_U, _POST_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )

            # Scale u8=255 -> opd=0.82, absorb=0.14, scatter=0.90
            body_opd = int(round(138.0 + 22.0 * edge))   # ~0.46 (translucent head body)
            acro_opd = int(round(108.0 + 18.0 * edge))   # ~0.36 (lighter acrosomal cap)
            post_opd = int(round(205.0 + 30.0 * edge))   # ~0.68 (dense posterior chromatin cup)
            rim_opd = int(round(225.0 + 20.0 * edge))    # crisp refractive head contour

            cv2.fillPoly(opd_u8, [body_poly], body_opd, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(opd_u8, [acro_poly], acro_opd, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(opd_u8, [post_poly], post_opd, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(opd_u8, [body_poly], True, rim_opd,
                          thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

            cv2.fillPoly(abs_u8, [body_poly], 48, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(abs_u8, [acro_poly], 24, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(abs_u8, [post_poly], 155, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(abs_u8, [body_poly], True, 130,
                          thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

            cv2.fillPoly(scat_u8, [body_poly], 86, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(scat_u8, [post_poly], 128, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(scat_u8, [body_poly], True, 235,
                          thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

        opd_f = opd_u8.astype(np.float32) * np.float32(0.82 / 255.0)
        abs_f = abs_u8.astype(np.float32) * np.float32(0.14 / 255.0)
        scat_f = scat_u8.astype(np.float32) * np.float32(0.90 / 255.0)

        if blur_sigma > 0.3:
            opd_f = blur(opd_f, blur_sigma)
            abs_f = blur(abs_f, blur_sigma)
            scat_f = blur(scat_f, blur_sigma * 0.85)
        return opd_f, abs_f, scat_f

    def render_transmitted_fields(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ):
        """Return viewport-space ``OpticalPathField`` for unified condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        bg_opd, bg_abs, bg_scat = self._get_optical_background(sim, origin, scale, shape)
        opd = bg_opd.copy()
        absorb = bg_abs.copy()
        scatter = bg_scat.copy()

        vis = self._visible_indices(sim, origin, scale, shape)
        if vis:
            sharp_idx = [i for i in vis if sim._z_layer[i] < 0.5]
            defoc_idx = [i for i in vis if sim._z_layer[i] >= 0.5]

            if defoc_idx:
                sig_z = max(0.85, 0.70 * scale)
                d_opd, d_abs, d_scat = self._draw_sperm_layer_optical(
                    sim, defoc_idx, origin, scale, shape, blur_sigma=sig_z
                )
                opd += 0.85 * d_opd
                absorb += 0.85 * d_abs
                scatter += 0.85 * d_scat

            if sharp_idx:
                sig_s = 0.38 if scale >= 2.0 else 0.0
                s_opd, s_abs, s_scat = self._draw_sperm_layer_optical(
                    sim, sharp_idx, origin, scale, shape, blur_sigma=sig_s
                )
                opd += s_opd
                absorb += s_abs
                scatter += s_scat

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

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
            yaw_i = (
                float(sim._head_yaw_amp[i]) * float(np.sin(sim._beat_phase[i]))
                if hasattr(sim, "_head_yaw_amp") else 0.0
            )
            heading = float(sim._heading[i]) + yaw_i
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

        sig_base = max(0.38, 0.38 * min(scale, 3.0))
        field = np.zeros((h, w), dtype=np.float32)
        if has_sharp:
            field += blur(nuc_sharp.astype(np.float32) * (1.0 / 255.0), sig_base)
        if has_defoc:
            field += 0.80 * blur(
                nuc_defoc.astype(np.float32) * (1.0 / 255.0), max(0.90, 0.80 * scale)
            )

        sig = field * (self.DAPI_PEAK * 1.12)

        if scale >= 1.5:
            chr_tex = self._sample_world_tile("chromatin", origin, scale, shape)
            sig *= (1.0 + 0.08 * chr_tex)

        # Subtle tight widefield fluorescence halo (no bloated smudge!)
        sig += 0.032 * blur(sig, max(1.8, 2.2 * scale))

        # Apply epi-illumination falloff ONLY to fluorescence emission (not dark
        # camera baseline!) so background never shows uint8 quantization rings.
        img = self.DAPI_BG + sig * self._get_illum_map(shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
