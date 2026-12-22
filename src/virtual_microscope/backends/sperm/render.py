"""Photorealistic CASA negative phase-contrast, DAPI & OpticalPathField renderer.

Draws 3D elastohydrodynamic spermatozoa directly from their 24-node RFT flagellar
centerlines into camera viewport pixels with:

  * **Mode 0 (20x/40x CASA Negative Phase-Contrast)**:
    - Deep charcoal-slate background (~48 ADU) with subtle world-anchored fluid
      micro-grain and smooth off-center Köhler vignetting.
    - Luminous refractile pyriform heads: translucent anterior acrosomal cap,
      brighter glowing posterior nuclear dome, soft outer refractive glint,
      tight dark negative-phase-contrast outer halo, and dramatic 3D roll
      narrowing + crisp bright white refractile head flash every half-roll.
    - Distinct thicker luminous mitochondrial midpiece sheath tapering
      organically into a sleek principal piece and whisper-thin end piece.
    - Continuous 5-bin 3D Z-depth PSF defocus relative to ``sim.focal_plane``
      with authentic above/below-focus phase-halo contrast inversion.
    - Gently drifting sparse seminal micro-debris (faint specks + pinprick
      refractile micro-vesicles) and out-of-focus round cells.

  * **Mode 1 (Hoechst / DAPI Chromatin Epifluorescence)**:
    - Crisp cup/dome-shaped posterior sperm nucleus exhibiting authentic
      acrosomal exclusion (~posterior 58% of head), rotating and narrowing in
      3D with head roll, with Z-dependent PSF defocus and chromatin grain.

  * **Physical OpticalPathField (`render_transmitted_fields`)**:
    - Unified (opd, absorb, scatter) fields for MicroscopeRig Brightfield,
      Positive Phase-Contrast, Nomarski DIC, and Darkfield using the exact
      same 3D elastohydrodynamic flagellum, head roll, and Z-depth defocus.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.sperm.physics import (
    N_RENDER_PTS,
    upsample_tail_viewport_numba,
)

# Fixed-point subpixel shift for OpenCV anti-aliased drawing (8x precision)
_SHIFT = 3
_SHIFT_MUL = float(1 << _SHIFT)

# ── Local Pyriform Head & Posterior Nucleus Templates ────────────────────────
# u along heading [-0.5, +0.5] (+0.5 = anterior acrosomal tip, -0.5 = basal plate)
# v lateral [-0.5, +0.5]
_N_HEAD_PTS = 28
_THETA = np.linspace(0.0, 2.0 * np.pi, _N_HEAD_PTS, endpoint=False)
_CT = np.cos(_THETA)
_ST = np.sin(_THETA)

# Classic mammalian pyriform / paddle-teardrop head contour:
# smoothly rounded broad anterior, gently tapering toward basal plate / neck
_HEAD_TAPER = 1.0 + 0.14 * _CT - 0.08 * (_CT ** 2)
_HEAD_U = 0.50 * _CT
_HEAD_V = 0.50 * _ST * _HEAD_TAPER

# Anterior translucent acrosomal cap (~anterior 45% of head)
_ACRO_U = 0.15 + 0.30 * _CT
_ACRO_V = 0.41 * _ST * (1.0 - 0.14 * _CT)

# Posterior condensed nuclear hemisphere (~posterior 58% of head, flat/curved equatorial border)
# Build explicit anatomical D-cup / dome polygon so equatorial border is clean!
def _build_posterior_nucleus_contour(
    u_ant: float, u_post: float, v_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build authentic sperm posterior nuclear cup with softly curved equatorial border."""
    # Posterior arch around the tapering rear of the pyriform head
    ang_post = np.linspace(0.32 * np.pi, 1.68 * np.pi, 18)
    u_arch = 0.50 * np.cos(ang_post)
    # Map cosine span into [u_post, u_ant]
    u_min_raw = float(np.min(u_arch))
    u_max_raw = float(np.max(u_arch))
    u_p = u_post + (u_arch - u_min_raw) / max(u_max_raw - u_min_raw, 1e-6) * (u_ant - u_post)
    taper_p = 1.0 + 0.14 * np.cos(ang_post) - 0.08 * (np.cos(ang_post) ** 2)
    v_p = 0.50 * np.sin(ang_post) * taper_p * v_scale

    # Gently anteriorly-convex equatorial segment connecting bottom back to top
    t_eq = np.linspace(-1.0, 1.0, 8)[1:-1]
    v_top = float(v_p[0])
    v_bot = float(v_p[-1])
    v_eq = 0.5 * (v_bot + v_top) + 0.5 * (v_top - v_bot) * t_eq
    u_eq = u_ant + 0.035 * (1.0 - t_eq * t_eq)

    u_all = np.concatenate([u_p, u_eq]).astype(np.float64)
    v_all = np.concatenate([v_p, v_eq]).astype(np.float64)
    return u_all, v_all


_NUC_U, _NUC_V = _build_posterior_nucleus_contour(u_ant=0.07, u_post=-0.46, v_scale=0.88)
_NUC_CORE_U, _NUC_CORE_V = _build_posterior_nucleus_contour(u_ant=-0.02, u_post=-0.39, v_scale=0.58)

# Edge-on luminous core glint (centered through nuclear/equatorial axis)
_GLINT_U = -0.02 + 0.34 * _CT
_GLINT_V = 0.25 * _ST

# ── Continuous C-infinity Tapered Flagellum Width Profile (47 pts) ───────────
# Single analytical half-width profile eliminates ALL discrete band-seam bumps!
# u in [0, 1]: 0..0.15 thicker mitochondrial midpiece -> 0.15..0.84 principal piece
# -> 0.84..1.0 delicate whisper-thin end piece.
_U_RENDER = np.linspace(0.0, 1.0, N_RENDER_PTS, dtype=np.float32)
# Smooth logistic annulus taper from thicker midpiece (0.48 wpx) to principal piece
_MID_BUMP = (0.20 / (1.0 + np.exp((_U_RENDER - 0.145) / 0.028))).astype(np.float32)
# Subtle connecting-piece taper right at the basal plate (u=0)
_NECK_TAPER = (1.0 - 0.14 * np.exp(-(_U_RENDER / 0.035) ** 2)).astype(np.float32)
_TAIL_HW_FULL = (
    (0.028 + 0.295 * ((1.0 - _U_RENDER) ** 1.18) + _MID_BUMP) * _NECK_TAPER
).astype(np.float32)

# Nested progressive luminance passes (all sharing the EXACT same _TAIL_HW_FULL
# silhouette so edges are 100% seamless with zero stair-step seams!):
# Tuple: (end_idx_inclusive, neg_bright_u8, halo_src_u8, opd_u8, abs_u8, scat_u8)
_TAIL_PASSES = (
    (46, 46, 0, 24, 4, 52),       # full length through whisper-thin end piece tip
    (40, 70, 0, 34, 7, 72),       # proximal end piece -> neck
    (34, 94, 12, 46, 10, 92),     # distal principal piece -> neck
    (27, 118, 24, 60, 14, 114),   # mid principal piece -> neck
    (20, 140, 38, 74, 18, 138),   # mid-proximal principal piece -> neck
    (13, 162, 62, 92, 24, 162),   # annulus transition -> neck
    (8, 188, 114, 120, 38, 190),  # mitochondrial midpiece sheath -> neck
    (6, 204, 146, 138, 46, 206),  # bright midpiece core -> neck
)

_TEX_WORLD = 256.0
_TEX_PX_PER_WORLD = 2.0


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast separable Gaussian blur for float32 images with dyadic downsampling."""
    if sigma <= 0.28:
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


def _ribbon_poly(pts: np.ndarray, normals: np.ndarray, hw: np.ndarray) -> np.ndarray:
    """Build fixed-point (shift=_SHIFT) tapered ribbon polygon around pts."""
    off = normals * hw[:, None]
    n = len(pts)
    poly = np.empty((n * 2, 2), dtype=np.float32)
    poly[:n] = pts + off
    poly[n:] = (pts - off)[::-1]
    return np.rint(poly * _SHIFT_MUL).astype(np.int32)


class SpermRenderer:
    """Photorealistic CASA negative phase-contrast, DAPI, and OpticalPathField renderer."""

    # Authentic CASA 20x negative phase-contrast constants (matching sperm_negphase ref)
    PHASE_BG = 48.0              # rich charcoal-slate dark-medium background
    NEG_BRIGHT_MAX = 192.0       # peak luminous intensity above PHASE_BG
    NEG_HALO_DARK = 66.0         # crisp dark negative-phase outer halo gain

    # DAPI epifluorescence constants
    DAPI_BG = 3.2
    DAPI_PEAK = 228.0

    def __init__(self, seed: int = 42):
        self._seed = int(seed)
        rng = np.random.default_rng(self._seed + 918273)

        # World-anchored fluid optical grain tile (periodic 512x512)
        n = int(_TEX_WORLD * _TEX_PX_PER_WORLD)
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        white = np.fft.fft2(rng.standard_normal((n, n)))
        g_fine = np.exp(-2.0 * (np.pi * 1.4) ** 2 * k2)
        g_mid = np.exp(-2.0 * (np.pi * 4.5) ** 2 * k2)
        tile = (
            0.68 * np.real(np.fft.ifft2(white * g_fine))
            + 0.32 * np.real(np.fft.ifft2(white * g_mid))
        )
        tile = (tile - tile.mean()) / (tile.std() + 1e-6)
        self._fluid_tile = tile.astype(np.float32)

        # Fine chromatin texture tile (for 40x+ DAPI nuclei)
        g_chr = np.exp(-2.0 * (np.pi * 1.0) ** 2 * k2)
        chr_tile = np.real(np.fft.ifft2(
            np.fft.fft2(rng.standard_normal((n, n))) * g_chr
        ))
        chr_tile = (chr_tile - chr_tile.mean()) / (chr_tile.std() + 1e-6)
        self._chromatin_tile = chr_tile.astype(np.float32)

        self._tile_cache: dict[tuple[str, float], np.ndarray] = {}
        self._illum_cache: dict[tuple[int, int], np.ndarray] = {}
        self._hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

        # Subtle off-center Köhler illumination hotspot
        self._illum_cx = float(rng.uniform(-0.12, 0.12))
        self._illum_cy = float(rng.uniform(-0.12, 0.12))

        # Reusable small scratch buffers for Catmull-Rom tail upsampling
        self._pts_buf = np.empty((N_RENDER_PTS, 2), dtype=np.float32)
        self._norm_buf = np.empty((N_RENDER_PTS, 2), dtype=np.float32)

    # ── Cached Optical Maps ──────────────────────────────────────────────

    def _get_illum_map(self, shape: tuple[int, int]) -> np.ndarray:
        cached = self._illum_cache.get(shape)
        if cached is not None:
            return cached
        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - w * 0.5) / (w * 0.5)
        yn = (yy - h * 0.5) / (h * 0.5)
        r2 = (xn - self._illum_cx) ** 2 + (yn - self._illum_cy) ** 2
        illum = (1.03 - 0.065 * r2 + 0.012 * (xn * 0.6 - yn * 0.5)).astype(np.float32)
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
        h, w = shape
        tile = self._get_resampled_tile(name, scale)
        n = tile.shape[0]
        ox = int(round(origin[0] * scale)) % n
        oy = int(round(origin[1] * scale)) % n
        ix = (np.arange(w) + ox) % n
        iy = (np.arange(h) + oy) % n
        return tile[iy[:, None], ix[None, :]]

    def get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        cached = self._hot_cache.get(shape)
        if cached is None:
            rng = np.random.default_rng(self._seed + 55123 + shape[0])
            n = max(1, int(9.0e-5 * shape[0] * shape[1]))
            idx = rng.choice(shape[0] * shape[1], n, replace=False)
            amp = rng.uniform(10.0, 26.0, n).astype(np.float32)
            cached = (idx, amp)
            self._hot_cache[shape] = cached
        return cached

    # ── Geometry & Depth-Binning Helpers ─────────────────────────────────

    @staticmethod
    def _transform_poly(
        u_tmpl: np.ndarray, v_tmpl: np.ndarray,
        cx: float, cy: float, cos_h: float, sin_h: float,
        length_px: float, width_px: float,
    ) -> np.ndarray:
        lu = u_tmpl * length_px
        lv = v_tmpl * width_px
        px = cx + cos_h * lu - sin_h * lv
        py = cy + sin_h * lu + cos_h * lv
        pts = np.empty((len(u_tmpl), 2), dtype=np.int32)
        pts[:, 0] = np.rint(px * _SHIFT_MUL).astype(np.int32)
        pts[:, 1] = np.rint(py * _SHIFT_MUL).astype(np.int32)
        return pts

    @staticmethod
    def _visible_indices(
        sim, origin: tuple[float, float], scale: float, shape: tuple[int, int],
    ) -> list[int]:
        h, w = shape
        ox, oy = origin
        margin = (sim._tail_length * 1.25 + sim._head_length + 10.0) * scale
        xs = (sim._head_x - ox) * scale
        ys = (sim._head_y - oy) * scale
        mask = (xs >= -margin) & (xs <= w + margin) & (ys >= -margin) & (ys <= h + margin)
        return np.flatnonzero(mask).tolist()

    @staticmethod
    def _bin_by_defocus(
        sim, vis: list[int], scale: float,
    ) -> list[tuple[list[int], float, float]]:
        """Group visible sperm into 5 signed Z-defocus bins relative to focal_plane.

        Returns list of ``(indices, blur_sigma, signed_mean_dz)`` ordered from
        furthest-out-of-focus to sharpest-in-focus (painter's order).
        """
        fp = float(getattr(sim, "focal_plane", 0.0))
        half_dof = max(0.35, float(getattr(sim, "_dof", 4.0)) * 0.5)
        sqrt_s = float(np.sqrt(max(scale, 0.5)))

        # Thresholds in um relative to half_dof
        t_in = max(0.65, 0.60 * half_dof)
        t_mid = max(2.2, 1.85 * half_dof)

        bins: dict[int, list[int]] = {-2: [], -1: [], 0: [], 1: [], 2: []}
        for i in vis:
            dz = float(sim._head_z[i]) - fp
            if dz < -t_mid:
                bins[-2].append(i)
            elif dz < -t_in:
                bins[-1].append(i)
            elif dz <= t_in:
                bins[0].append(i)
            elif dz <= t_mid:
                bins[1].append(i)
            else:
                bins[2].append(i)

        # Render back-to-front: far out-of-focus first, razor-sharp in-focus last
        order = (-2, 2, -1, 1, 0)
        result: list[tuple[list[int], float, float]] = []
        psf_base = 0.44 if scale >= 1.5 else 0.34
        for b_key in order:
            idxs = bins[b_key]
            if not idxs:
                continue
            dz_vals = [float(sim._head_z[i]) - fp for i in idxs]
            mean_dz = float(np.mean(dz_vals))
            mean_abs = float(np.mean(np.abs(dz_vals)))
            excess = max(0.0, mean_abs - 0.45 * half_dof)
            # Smooth physical defocus PSF sigma scaling with |dz| and objective NA/mag
            sig = float(np.hypot(psf_base, min(14.0, 0.27 * excess * sqrt_s * (0.75 + 0.22 * scale))))
            result.append((idxs, sig, mean_dz))
        return result

    # ── Mode 0: CASA Negative Phase-Contrast ─────────────────────────────

    def _draw_debris_neg_phase(
        self, sim, img: np.ndarray, halo_src: np.ndarray,
        origin: tuple[float, float], scale: float, shape: tuple[int, int],
    ) -> None:
        """Draw gently drifting seminal round cells & micro-debris with Z-defocus."""
        h, w = shape
        ox, oy = origin
        fp = float(getattr(sim, "focal_plane", 0.0))
        sqrt_s = float(np.sqrt(max(scale, 0.5)))

        # 1. Sparse faint round cells (soft defocused luminous-ring blobs)
        rc = getattr(sim, "_round_cells", None)
        if rc is not None and len(rc):
            rc_u8 = np.zeros((h, w), np.uint8)
            any_rc = False
            dz_sum = 0.0
            n_vis_rc = 0
            for x, y, z_um, r, alpha in rc:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3 and rp >= 0.7:
                    any_rc = True
                    dz_sum += abs(z_um - fp)
                    n_vis_rc += 1
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad_o = max(1, int(round(rp * _SHIFT_MUL)))
                    cv2.circle(rc_u8, ctr, rad_o, int(round(135 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            if any_rc:
                mean_dz = dz_sum / max(n_vis_rc, 1)
                sig_rc = max(1.4, (0.9 + 0.28 * mean_dz) * sqrt_s)
                rc_f = blur(rc_u8.astype(np.float32) * (1.0 / 255.0), sig_rc)
                img += 26.0 * rc_f
                halo_src += 0.28 * rc_f

        # 2. Tiny seminal micro-debris specks (soft faint gray specks + crisp refractile pinpricks)
        debris = getattr(sim, "_debris", None)
        if debris is not None and len(debris):
            soft_u8 = np.zeros((h, w), np.uint8)
            bright_u8 = np.zeros((h, w), np.uint8)
            any_soft = False
            any_bright = False
            dz_b = 0.0
            n_b = 0
            for x, y, z_um, r, strength, is_bright in debris:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 4 < px < w + rp * 4 and -rp * 4 < py < h + rp * 4:
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad = max(2, int(round(max(rp, 0.35) * _SHIFT_MUL)))
                    dz_i = abs(z_um - fp)
                    atten = 1.0 / (1.0 + 0.14 * dz_i)
                    val = int(np.clip(round(strength * atten * 255.0), 18, 255))
                    if is_bright > 0.5 and dz_i < 4.5:
                        cv2.circle(bright_u8, ctr, rad, val, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_bright = True
                        dz_b += dz_i
                        n_b += 1
                    else:
                        cv2.circle(soft_u8, ctr, rad, val, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                        any_soft = True
            if any_soft:
                sf = blur(soft_u8.astype(np.float32) * (1.0 / 255.0), max(0.68, 0.65 * sqrt_s))
                img += 46.0 * sf
                halo_src += 0.22 * sf
            if any_bright:
                sig_b = max(0.42, (0.36 + 0.15 * (dz_b / max(n_b, 1))) * sqrt_s)
                bf = blur(bright_u8.astype(np.float32) * (1.0 / 255.0), sig_b)
                img += 178.0 * bf
                halo_src += 0.65 * bf

    def _draw_sperm_layer_neg_phase(
        self, sim, indices: list[int],
        origin: tuple[float, float], scale: float, shape: tuple[int, int],
        blur_sigma: float, signed_dz: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render a depth-bin of spermatozoa in CASA negative phase-contrast.

        Returns ``(delta_bright, halo_source)`` float32 arrays.
        """
        h, w = shape
        ox, oy = origin

        bright_u8 = np.zeros((h, w), np.uint8)
        flash_u8 = np.zeros((h, w), np.uint8)
        halo_u8 = np.zeros((h, w), np.uint8)
        rim_thick = max(1, int(round(0.28 * scale)))

        pts_buf = self._pts_buf
        norm_buf = self._norm_buf

        for i in indices:
            hx = float(sim._head_x[i])
            hy = float(sim._head_y[i])
            heading = float(sim._heading[i])
            cos_h = float(np.cos(heading))
            sin_h = float(np.sin(heading))

            hlen = float(sim._head_len_arr[i])
            hwid = float(sim._head_wid_arr[i])

            # 3D longitudinal roll: flattened pyriform head narrows to sleek lancet
            # edge-on and flashes intensely luminous white!
            c_roll = abs(float(np.cos(sim._roll_phase[i])))
            edge = 1.0 - c_roll
            w_roll = 0.38 + 0.62 * c_roll

            cx = (hx - ox) * scale
            cy = (hy - oy) * scale
            hlen_px = hlen * scale
            hwid_px = hwid * w_roll * scale

            # 1. 47-point elastohydrodynamic flagellum (seamless continuous taper!)
            upsample_tail_viewport_numba(
                sim._tail_x[i], sim._tail_y[i], ox, oy, scale, pts_buf, norm_buf
            )
            hw_px = _TAIL_HW_FULL * np.float32(scale)
            # Draw sub-pixel fine distal filament first so tip dissolves softly
            if float(hw_px[32]) < 0.55:
                seg_tip = np.rint(pts_buf[24:] * _SHIFT_MUL).astype(np.int32)
                cv2.polylines(
                    bright_u8, [seg_tip], False, 52,
                    thickness=1, lineType=cv2.LINE_AA, shift=_SHIFT,
                )
            for end_i, b_val, h_val, _o, _a, _s in _TAIL_PASSES:
                seg = pts_buf[:end_i + 1]
                nseg = norm_buf[:end_i + 1]
                hw_seg = np.maximum(hw_px[:end_i + 1], np.float32(0.32))
                poly = _ribbon_poly(seg, nseg, hw_seg)
                cv2.fillPoly(bright_u8, [poly], b_val, lineType=cv2.LINE_AA, shift=_SHIFT)
                if h_val > 0:
                    cv2.fillPoly(halo_u8, [poly], h_val, lineType=cv2.LINE_AA, shift=_SHIFT)

            # 2. Luminous pyriform head with soft acrosomal/nuclear shading,
            #    natural optical contour, and dramatic edge-on 3D roll flash!
            body_poly = self._transform_poly(
                _HEAD_U, _HEAD_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            acro_poly = self._transform_poly(
                _ACRO_U, _ACRO_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            nuc_poly = self._transform_poly(
                _NUC_U, _NUC_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            core_poly = self._transform_poly(
                _NUC_CORE_U, _NUC_CORE_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )

            # Soft organic luminance gradation across acrosome -> equatorial band -> nuclear dome
            body_v = int(np.clip(round(162.0 + 72.0 * (edge ** 1.10)), 0, 255))
            acro_v = int(np.clip(round(146.0 + 84.0 * (edge ** 1.10)), 0, 255))
            nuc_v = int(np.clip(round(198.0 + 52.0 * (edge ** 0.95)), 0, 255))
            core_v = int(np.clip(round(230.0 + 25.0 * edge), 0, 255))
            rim_v = int(np.clip(round(192.0 + 55.0 * edge), 0, 255))
            halo_v = int(np.clip(round(208.0 + 47.0 * edge), 0, 255))

            cv2.fillPoly(bright_u8, [body_poly], body_v, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(bright_u8, [acro_poly], acro_v, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(bright_u8, [nuc_poly], nuc_v, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(bright_u8, [core_poly], core_v, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(
                bright_u8, [body_poly], True, rim_v,
                thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT,
            )
            cv2.fillPoly(halo_u8, [body_poly], halo_v, lineType=cv2.LINE_AA, shift=_SHIFT)

            # Edge-on optical flash glare (triggers strongly when edge > 0.25)
            if edge > 0.25:
                flash_strength = ((edge - 0.25) / 0.75) ** 1.30
                glint_poly = self._transform_poly(
                    _GLINT_U, _GLINT_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
                )
                cv2.fillPoly(
                    flash_u8, [glint_poly],
                    int(np.clip(round(255.0 * flash_strength), 1, 255)),
                    lineType=cv2.LINE_AA, shift=_SHIFT,
                )

        bright_f = bright_u8.astype(np.float32) * (self.NEG_BRIGHT_MAX / 255.0)
        halo_f = halo_u8.astype(np.float32) * (1.0 / 255.0)

        # Add intense luminous optical flash bloom on edge-on heads
        if np.any(flash_u8):
            fl_raw = flash_u8.astype(np.float32) * (1.0 / 255.0)
            bright_f += 88.0 * blur(fl_raw, max(0.75, 0.75 * scale)) + 42.0 * blur(fl_raw, max(2.0, 1.8 * scale))

        # Apply Z-depth PSF blur & subtle above/below-focus contrast attenuation
        # At 40x+, ensure gentle optical PSF (sigma >= 0.65) so internal head zones blend organically
        eff_sig = max(blur_sigma, 0.62 if scale >= 3.0 else 0.44)
        abs_dz = abs(signed_dz)
        contrast_atten = 1.0 / (1.0 + 0.055 * abs_dz)
        bright_f = blur(bright_f, eff_sig)
        halo_f = blur(halo_f, max(0.45, eff_sig * 0.75))

        bright_f *= float(contrast_atten)

        # Authentic above/below-focus phase-halo polarity modulation:
        # Below focus (dz < 0): dark outer negative-phase ring strengthens & softens;
        # Above focus (dz > 0): slight bright diffraction bloom weakens dark halo.
        if signed_dz > 1.2:
            halo_f *= max(0.30, 1.0 - 0.09 * signed_dz)
            bright_f += 0.14 * min(1.0, (signed_dz - 1.2) / 5.0) * blur(bright_f, max(1.6, 1.5 * scale))
        elif signed_dz < -1.2:
            halo_f *= min(1.45, 1.0 + 0.07 * (-signed_dz))

        return bright_f, halo_f

    def render_phase_contrast(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render photorealistic CASA negative phase-contrast frame (uint8)."""
        h, w = shape
        fluid = self._sample_world_tile("fluid", origin, scale, shape)
        img = (self.PHASE_BG + 1.45 * fluid).astype(np.float32)
        halo_src = np.zeros((h, w), dtype=np.float32)

        # Drifting wet-mount round cells & seminal micro-debris
        self._draw_debris_neg_phase(sim, img, halo_src, origin, scale, shape)

        vis = self._visible_indices(sim, origin, scale, shape)
        if vis:
            depth_bins = self._bin_by_defocus(sim, vis, scale)
            for idxs, sig, mean_dz in depth_bins:
                b_delta, h_src = self._draw_sperm_layer_neg_phase(
                    sim, idxs, origin, scale, shape,
                    blur_sigma=sig, signed_dz=mean_dz,
                )
                img += b_delta
                halo_src = np.maximum(halo_src, h_src)

        # Physical gradient-derived tight dark negative-phase-contrast outer halo
        # hugs the outside of luminous heads & midpieces (zero interior washout!)
        halo_sig = max(1.15, 1.45 * np.sqrt(max(scale, 0.5)) * (0.75 + 0.18 * scale))
        dark_halo = np.clip(blur(halo_src, halo_sig) - halo_src, 0.0, None)
        img -= self.NEG_HALO_DARK * dark_halo

        # Smooth off-center Köhler illumination & gentle corner vignetting
        img *= self._get_illum_map(shape)

        # Gentle highlight shoulder so flashing edge-on heads bloom softly without harsh clip
        over = np.maximum(img - 236.0, 0.0)
        img = np.minimum(img, 236.0) + 19.0 * (1.0 - np.exp(-over / 28.0))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Physical OpticalPathField (Modular MicroscopeRig Optics) ─────────

    def _draw_debris_optical(
        self, sim, opd: np.ndarray, absorb: np.ndarray, scatter: np.ndarray,
        origin: tuple[float, float], scale: float, shape: tuple[int, int],
    ) -> None:
        h, w = shape
        ox, oy = origin
        fp = float(getattr(sim, "focal_plane", 0.0))
        sqrt_s = float(np.sqrt(max(scale, 0.5)))

        rc = getattr(sim, "_round_cells", None)
        if rc is not None and len(rc):
            rc_u8 = np.zeros((h, w), np.uint8)
            any_rc = False
            for x, y, z_um, r, alpha in rc:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3 and rp >= 0.7:
                    any_rc = True
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad_o = max(1, int(round(rp * _SHIFT_MUL)))
                    cv2.circle(rc_u8, ctr, rad_o, int(round(190 * alpha)),
                               -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            if any_rc:
                rc_f = blur(rc_u8.astype(np.float32) * (1.0 / 255.0), max(1.4, 1.5 * sqrt_s))
                opd += 0.25 * rc_f
                absorb += 0.04 * rc_f
                scatter += 0.22 * rc_f

        debris = getattr(sim, "_debris", None)
        if debris is not None and len(debris):
            deb_u8 = np.zeros((h, w), np.uint8)
            any_deb = False
            for x, y, z_um, r, strength, _is_b in debris:
                px = (x - ox) * scale
                py = (y - oy) * scale
                rp = r * scale
                if -rp * 3 < px < w + rp * 3 and -rp * 3 < py < h + rp * 3:
                    any_deb = True
                    ctr = (int(round(px * _SHIFT_MUL)), int(round(py * _SHIFT_MUL)))
                    rad = max(2, int(round(max(rp, 0.35) * _SHIFT_MUL)))
                    atten = 1.0 / (1.0 + 0.14 * abs(z_um - fp))
                    val = int(np.clip(round(strength * atten * 255.0), 20, 255))
                    cv2.circle(deb_u8, ctr, rad, val, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            if any_deb:
                df = blur(deb_u8.astype(np.float32) * (1.0 / 255.0), max(0.55, 0.55 * sqrt_s))
                opd += 0.18 * df
                absorb += 0.04 * df
                scatter += 0.34 * df

    def _draw_sperm_layer_optical(
        self, sim, indices: list[int],
        origin: tuple[float, float], scale: float, shape: tuple[int, int],
        blur_sigma: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render a depth-bin of spermatozoa into physical (opd, absorb, scatter)."""
        h, w = shape
        ox, oy = origin

        opd_u8 = np.zeros((h, w), np.uint8)
        abs_u8 = np.zeros((h, w), np.uint8)
        scat_u8 = np.zeros((h, w), np.uint8)
        rim_thick = max(1, int(round(0.30 * scale)))

        pts_buf = self._pts_buf
        norm_buf = self._norm_buf

        for i in indices:
            hx = float(sim._head_x[i])
            hy = float(sim._head_y[i])
            heading = float(sim._heading[i])
            cos_h = float(np.cos(heading))
            sin_h = float(np.sin(heading))

            hlen = float(sim._head_len_arr[i])
            hwid = float(sim._head_wid_arr[i])

            c_roll = abs(float(np.cos(sim._roll_phase[i])))
            edge = 1.0 - c_roll
            w_roll = 0.38 + 0.62 * c_roll

            cx = (hx - ox) * scale
            cy = (hy - oy) * scale
            hlen_px = hlen * scale
            hwid_px = hwid * w_roll * scale

            # 1. Elastohydrodynamic flagellum (seamless continuous taper!)
            upsample_tail_viewport_numba(
                sim._tail_x[i], sim._tail_y[i], ox, oy, scale, pts_buf, norm_buf
            )
            hw_px = _TAIL_HW_FULL * np.float32(scale)
            for end_i, _b, _h, o_val, a_val, s_val in _TAIL_PASSES:
                seg = pts_buf[:end_i + 1]
                nseg = norm_buf[:end_i + 1]
                hw_seg = np.maximum(hw_px[:end_i + 1], np.float32(0.32))
                poly = _ribbon_poly(seg, nseg, hw_seg)
                cv2.fillPoly(opd_u8, [poly], o_val, lineType=cv2.LINE_AA, shift=_SHIFT)
                cv2.fillPoly(abs_u8, [poly], a_val, lineType=cv2.LINE_AA, shift=_SHIFT)
                cv2.fillPoly(scat_u8, [poly], s_val, lineType=cv2.LINE_AA, shift=_SHIFT)

            # 2. Pyriform head: translucent anterior acrosomal cap vs high-OPD
            #    posterior nuclear dome + crisp refractive outer membrane
            body_poly = self._transform_poly(
                _HEAD_U, _HEAD_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            acro_poly = self._transform_poly(
                _ACRO_U, _ACRO_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )
            nuc_poly = self._transform_poly(
                _NUC_U, _NUC_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
            )

            # Edge-on increases optical path thickness through the flattened head!
            body_opd = int(np.clip(round(135.0 + 48.0 * edge), 0, 255))
            acro_opd = int(np.clip(round(102.0 + 44.0 * edge), 0, 255))
            nuc_opd = int(np.clip(round(202.0 + 48.0 * edge), 0, 255))
            rim_opd = int(np.clip(round(224.0 + 30.0 * edge), 0, 255))

            cv2.fillPoly(opd_u8, [body_poly], body_opd, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(opd_u8, [acro_poly], acro_opd, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(opd_u8, [nuc_poly], nuc_opd, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(opd_u8, [body_poly], True, rim_opd,
                          thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

            cv2.fillPoly(abs_u8, [body_poly], 46, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(abs_u8, [acro_poly], 22, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(abs_u8, [nuc_poly], int(round(145 + 45 * edge)), lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(abs_u8, [body_poly], True, 138,
                          thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

            cv2.fillPoly(scat_u8, [body_poly], int(round(90 + 45 * edge)), lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(scat_u8, [nuc_poly], int(round(140 + 60 * edge)), lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.polylines(scat_u8, [body_poly], True, 240,
                          thickness=rim_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

        opd_f = opd_u8.astype(np.float32) * np.float32(0.86 / 255.0)
        abs_f = abs_u8.astype(np.float32) * np.float32(0.16 / 255.0)
        scat_f = scat_u8.astype(np.float32) * np.float32(0.95 / 255.0)

        if blur_sigma > 0.28:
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

        h, w = shape
        fluid = self._sample_world_tile("fluid", origin, scale, shape)
        opd = (0.008 * fluid).astype(np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        self._draw_debris_optical(sim, opd, absorb, scatter, origin, scale, shape)

        vis = self._visible_indices(sim, origin, scale, shape)
        if vis:
            for idxs, sig, mean_dz in self._bin_by_defocus(sim, vis, scale):
                atten = float(1.0 / (1.0 + 0.05 * abs(mean_dz)))
                l_opd, l_abs, l_scat = self._draw_sperm_layer_optical(
                    sim, idxs, origin, scale, shape, blur_sigma=sig
                )
                opd += atten * l_opd
                absorb += atten * l_abs
                scatter += atten * l_scat

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    # ── Mode 1: Hoechst / DAPI Posterior Nuclear Chromatin ───────────────

    def render_dapi(
        self, sim, origin: tuple[float, float], scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render crisp Hoechst/DAPI posterior nuclear chromatin (uint8)."""
        h, w = shape
        ox, oy = origin
        vis = self._visible_indices(sim, origin, scale, shape)
        if not vis:
            return np.full((h, w), int(self.DAPI_BG), dtype=np.uint8)

        field = np.zeros((h, w), dtype=np.float32)
        depth_bins = self._bin_by_defocus(sim, vis, scale)

        for idxs, sig, mean_dz in depth_bins:
            nuc_u8 = np.zeros((h, w), np.uint8)
            for i in idxs:
                hx = float(sim._head_x[i])
                hy = float(sim._head_y[i])
                heading = float(sim._heading[i])
                cos_h = float(np.cos(heading))
                sin_h = float(np.sin(heading))

                hlen = float(sim._head_len_arr[i])
                hwid = float(sim._head_wid_arr[i])
                c_roll = abs(float(np.cos(sim._roll_phase[i])))
                edge = 1.0 - c_roll
                # Posterior nucleus narrows cleanly in 3D when head rolls edge-on!
                w_roll = 0.38 + 0.62 * c_roll

                cx = (hx - ox) * scale
                cy = (hy - oy) * scale
                hlen_px = hlen * scale
                hwid_px = hwid * w_roll * scale

                # Optical-path depth boost when condensed chromatin is viewed edge-on
                expr = float(sim._dapi_expr[i]) * (1.0 + 0.24 * edge)
                outer_v = int(np.clip(round(0.72 * expr / 1.38 * 255.0), 1, 255))
                core_v = int(np.clip(round(1.00 * expr / 1.38 * 255.0), 1, 255))

                outer_poly = self._transform_poly(
                    _NUC_U, _NUC_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
                )
                core_poly = self._transform_poly(
                    _NUC_CORE_U, _NUC_CORE_V, cx, cy, cos_h, sin_h, hlen_px, hwid_px
                )
                cv2.fillPoly(nuc_u8, [outer_poly], outer_v, lineType=cv2.LINE_AA, shift=_SHIFT)
                cv2.fillPoly(nuc_u8, [core_poly], core_v, lineType=cv2.LINE_AA, shift=_SHIFT)

            sig_dapi = max(sig, 0.38 * min(scale, 3.0))
            atten = float(1.0 / (1.0 + 0.06 * abs(mean_dz)))
            layer = blur(nuc_u8.astype(np.float32) * (1.0 / 255.0), sig_dapi)
            field += atten * layer

        sig_out = field * (self.DAPI_PEAK * 1.18)

        if scale >= 1.5:
            chr_tex = self._sample_world_tile("chromatin", origin, scale, shape)
            sig_out *= (1.0 + 0.09 * chr_tex)

        # Subtle tight widefield fluorescence halo
        sig_out += 0.036 * blur(sig_out, max(1.6, 2.0 * scale))

        img = self.DAPI_BG + sig_out * self._get_illum_map(shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
