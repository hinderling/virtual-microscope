"""Fast viewport-space photorealistic renderer for Dictyostelium discoideum.

Renders three authentic microscopy modalities directly into viewport pixels:
  - mode 0 (dark-field / phase-contrast): authentic charcoal-agar streaming
    microscopy of starving D. discoideum — hundreds of individually resolved,
    irregularly shaped dark-bodied translucent amoebae outlined by crisp thin
    bright phase-contrast rims and internal refractile granules, aligned
    head-to-tail into fine branching dendritic rivulets converging onto finely
    granular cobblestone aggregation mounds (zero chunky solid-white ribbons).
  - mode 1 (GFP): widefield Lifeact/cytosolic GFP epifluorescence resolving the
    same individual polarized streaming amoebae with bright anterior actin
    crescents, nuclear exclusion, fine branching streams, and granular mounds.
  - mode 2 (cAMP reporter): Flamindo2/Epac-camps widefield fluorescence showing
    smooth Voronoi-annihilating concentric/spiral cAMP biosensor waves sweeping
    across the individual amoebae, fine dendritic streams, mounds, and SLM
    optogenetic stimulation spots.
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    from numba import njit as _njit
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def _njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap


@_njit(cache=True)
def _stamp_phase_jit(
    img, px, py, shape_idx, ang_idx, rim_mult, dark_add, has_dark_add,
    inv_bank, dark_bank, rim_bank, half
):
    h, w = img.shape
    size = 2 * half + 1
    n = px.shape[0]
    for i in range(n):
        cx = px[i]
        cy = py[i]
        x0 = cx - half
        y0 = cy - half
        x1 = x0 + size
        y1 = y0 + size
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            continue
        sx0 = 0 if x0 >= 0 else -x0
        sy0 = 0 if y0 >= 0 else -y0
        dx0 = x0 if x0 >= 0 else 0
        dy0 = y0 if y0 >= 0 else 0
        dx1 = x1 if x1 <= w else w
        dy1 = y1 if y1 <= h else h
        si = shape_idx[i]
        ai = ang_idx[i]
        rm = rim_mult[i]
        da = dark_add[i] if has_dark_add else np.float32(0.0)
        hh = dy1 - dy0
        ww = dx1 - dx0
        if has_dark_add:
            for r in range(hh):
                sr = sy0 + r
                dr = dy0 + r
                for c in range(ww):
                    sc = sx0 + c
                    dc = dx0 + c
                    ia = inv_bank[si, ai, sr, sc]
                    img[dr, dc] = (
                        img[dr, dc] * ia
                        + dark_bank[si, ai, sr, sc]
                        + (np.float32(1.0) - ia) * da
                        + rim_bank[si, ai, sr, sc] * rm
                    )
        else:
            for r in range(hh):
                sr = sy0 + r
                dr = dy0 + r
                for c in range(ww):
                    sc = sx0 + c
                    dc = dx0 + c
                    img[dr, dc] = (
                        img[dr, dc] * inv_bank[si, ai, sr, sc]
                        + dark_bank[si, ai, sr, sc]
                        + rim_bank[si, ai, sr, sc] * rm
                    )


@_njit(cache=True)
def _stamp_add_jit(buf, px, py, shape_idx, ang_idx, amps, bank, half, use_max):
    h, w = buf.shape
    size = 2 * half + 1
    n = px.shape[0]
    for i in range(n):
        cx = px[i]
        cy = py[i]
        x0 = cx - half
        y0 = cy - half
        x1 = x0 + size
        y1 = y0 + size
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            continue
        sx0 = 0 if x0 >= 0 else -x0
        sy0 = 0 if y0 >= 0 else -y0
        dx0 = x0 if x0 >= 0 else 0
        dy0 = y0 if y0 >= 0 else 0
        dx1 = x1 if x1 <= w else w
        dy1 = y1 if y1 <= h else h
        si = shape_idx[i]
        ai = ang_idx[i]
        amp = amps[i]
        hh = dy1 - dy0
        ww = dx1 - dx0
        if use_max:
            for r in range(hh):
                sr = sy0 + r
                dr = dy0 + r
                for c in range(ww):
                    v = bank[si, ai, sr, sx0 + c] * amp
                    if v > buf[dr, dx0 + c]:
                        buf[dr, dx0 + c] = v
        else:
            for r in range(hh):
                sr = sy0 + r
                dr = dy0 + r
                for c in range(ww):
                    buf[dr, dx0 + c] += bank[si, ai, sr, sx0 + c] * amp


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


# ── Module-level cached periodic substrate & warp tiles ───────────────────────

_TILE_WORLD_PX = 256.0
_TILE_BASE_RES = 2.0  # 512x512 base periodic tiles
_BASE_TILES: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
_SCALED_TILES: dict[
    tuple[float, int, int],
    tuple[np.ndarray, np.ndarray, np.ndarray, int],
] = {}

_HOT_SEED = 20261215
_HOT_FRACTION = 1.4e-4
_HOT_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

# Module-level cached organic amoeba sprite banks keyed by quantized scale
_SPRITE_BANK_CACHE: dict[float, dict[str, np.ndarray]] = {}


def _get_base_tiles() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (fine, med, coarse, warp) periodic float32 noise tiles."""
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

        fine = _make_tile(0.48)
        med = _make_tile(1.60, bandpass_lo=7.0)
        coarse = _make_tile(38.0)
        warp = _make_tile(44.0)
        _BASE_TILES = (fine, med, coarse, warp)
    return _BASE_TILES


def _get_tiled_textures(
    scale: float, h: int, w: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return pre-tiled (fine, med, coarse, period_n) for O(1) viewport slicing."""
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


def _soft_compress(img: np.ndarray, knee: float = 205.0, ceiling: float = 248.0) -> np.ndarray:
    """Gentle photographic highlight shoulder above ``knee``."""
    over = np.maximum(img - knee, 0.0)
    span = max(ceiling - knee, 1.0)
    return np.where(img > knee, knee + span * np.tanh(over / span), img)


# ── Pre-baked Organic Phase-Contrast & GFP Amoeba Sprite Banks ────────────────

def _build_single_amoeba_sprite(
    size: int,
    maj_px: float,
    min_px: float,
    angle_rad: float,
    bend: float,
    rng: np.random.Generator,
    is_elongated: bool = True,
    is_mound: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize one supersampled organic amoeboid cell sprite.

    Returns ``(inv_alpha, dark_p, rim_p, gfp_p, opd_p)`` each of shape ``(size, size)``
    in float32:
      - ``inv_alpha = 1 - alpha`` (for alpha-over compositing so overlapping cells
        NEVER pile up into solid white ribbons!)
      - ``dark_p = alpha * dark_cytoplasm`` (dark translucent cell interior ~34-46)
      - ``rim_p = alpha * (bright_phase_rim + refractile_granules)`` (crisp 1-1.4 px halo)
      - ``gfp_p``: polarized Lifeact-GFP brightness profile (leading-edge enrichment +
        dark nuclear exclusion)
      - ``opd_p``: optical path thickness mask for unified condenser optics
    """
    ss = 4
    hi = size * ss
    c0 = (hi - 1) * 0.5
    maj = maj_px * ss
    mn = min_px * ss

    # Organic amoeboid silhouette with pseudopodia lobes & subtle spine bend
    n_pts = 36
    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float32)
    ct = np.cos(th)
    st = np.sin(th)

    if is_mound:
        # Compact slightly polygonal/rounded packed mound amoeba
        a2 = float(rng.uniform(0.06, 0.16))
        a3 = float(rng.uniform(0.05, 0.14))
        a4 = float(rng.uniform(0.03, 0.10))
        p2, p3, p4 = rng.uniform(0.0, 2.0 * np.pi, 3)
        rad_mod = (
            1.0
            + a2 * np.cos(2.0 * th + p2)
            + a3 * np.cos(3.0 * th + p3)
            + a4 * np.cos(4.0 * th + p4)
        )
        u = maj * ct * rad_mod
        v = mn * st * rad_mod
    elif is_elongated:
        # Streaming chemotactic amoeba: ruffled anterior pseudopod + slender tail + slight curve
        front = np.clip((ct - 0.15) / 0.85, 0.0, 1.0) ** 1.3
        rear = np.clip((-ct - 0.10) / 0.90, 0.0, 1.0) ** 1.2
        p_lobe1 = float(rng.uniform(-0.85, 0.85))
        p_lobe2 = float(rng.uniform(-1.1, 1.1))
        w_lobe1 = float(rng.uniform(0.14, 0.34))
        w_lobe2 = float(rng.uniform(0.08, 0.22))
        lobe = (
            w_lobe1 * np.exp(-0.5 * ((th - p_lobe1) / 0.36) ** 2)
            + w_lobe2 * np.exp(-0.5 * ((th - (p_lobe2 % (2.0 * np.pi))) / 0.42) ** 2)
        )
        ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
        ph3 = float(rng.uniform(0.0, 2.0 * np.pi))
        scallop = (
            0.10 * np.cos(2.0 * th + ph2)
            + 0.09 * np.sin(3.0 * th + ph3)
            + 0.07 * front * np.sin(5.0 * th + ph2)
        )
        width_prof = 1.0 + 0.30 * front - 0.42 * rear + 0.55 * lobe
        u = maj * ct * (1.0 + 0.14 * rear + 0.18 * lobe + 0.45 * scallop)
        v = mn * st * np.clip(width_prof, 0.30, 1.75) * (1.0 + 0.35 * scallop)
        # Organic C-bend along longitudinal axis
        u_norm = u / max(maj, 1.0)
        v = v + bend * mn * (u_norm * u_norm - 0.35)
    else:
        # Irregular solitary/vegetative amoeba with 2-4 distinct pseudopodia
        a2 = float(rng.uniform(0.10, 0.26))
        a3 = float(rng.uniform(0.10, 0.25))
        a4 = float(rng.uniform(0.06, 0.18))
        p2, p3, p4 = rng.uniform(0.0, 2.0 * np.pi, 3)
        rad_mod = (
            1.0
            + a2 * np.cos(2.0 * th + p2)
            + a3 * np.cos(3.0 * th + p3)
            + a4 * np.cos(4.0 * th + p4)
        )
        u = maj * ct * rad_mod
        v = mn * st * rad_mod

    ca, sa = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    px = c0 + u * ca - v * sa
    py = c0 + u * sa + v * ca
    poly = np.round(np.stack([px, py], axis=-1)).astype(np.int32).reshape(-1, 1, 2)

    body_hi = np.zeros((hi, hi), dtype=np.float32)
    cv2.fillPoly(body_hi, [poly], 1.0, lineType=cv2.LINE_AA)

    # Optional delicate protruding filopodium / anterior pseudopod tip for streaming cells
    if is_elongated and not is_mound and rng.random() < 0.72:
        tip_ang = angle_rad + float(rng.uniform(-0.32, 0.32))
        tx0 = c0 + float(np.cos(angle_rad)) * maj * 0.72
        ty0 = c0 + float(np.sin(angle_rad)) * maj * 0.72
        tip_len = maj * float(rng.uniform(0.32, 0.56))
        tx1 = tx0 + float(np.cos(tip_ang)) * tip_len
        ty1 = ty0 + float(np.sin(tip_ang)) * tip_len
        t_th = max(2, int(round(mn * 0.38)))
        cv2.line(
            body_hi,
            (int(round(tx0)), int(round(ty0))),
            (int(round(tx1)), int(round(ty1))),
            1.0,
            t_th,
            lineType=cv2.LINE_AA,
        )

    # Optical Zernike phase-contrast bright rim right along the exact cell perimeter
    # Slightly softer optical halo + crisp core rim (avoids harsh etched wireframe look!)
    rim_stroke = max(3, int(round(ss * (1.05 if is_mound else 1.18))))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_stroke, rim_stroke))
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, rim_stroke - 1), max(3, rim_stroke - 1)))
    dil = cv2.dilate(body_hi, k_dil)
    ero = cv2.erode(body_hi, k_ero)
    rim_core = np.clip(dil - ero, 0.0, 1.0)
    rim_sharp = cv2.GaussianBlur(rim_core, (0, 0), sigmaX=ss * (0.48 if is_mound else 0.44))
    rim_halo = cv2.GaussianBlur(rim_core, (0, 0), sigmaX=ss * (0.85 if is_mound else 0.95))
    rim_hi = rim_sharp * 0.78 + rim_halo * 0.34
    rim_hi = np.clip(rim_hi / max(float(rim_hi.max()), 1e-4), 0.0, 1.0)

    # Subtle natural directional phase modulation around the rim
    yy_hi, xx_hi = np.mgrid[0:hi, 0:hi].astype(np.float32)
    dx_hi = (xx_hi - c0) / max(maj, 1.0)
    dy_hi = (yy_hi - c0) / max(maj, 1.0)
    along = dx_hi * ca + dy_hi * sa
    cross = -dx_hi * sa + dy_hi * ca
    rim_mod = np.clip(0.72 + 0.28 * along + 0.18 * np.sin(2.8 * cross + float(rng.uniform(0, 6.28))), 0.40, 1.18)
    rim_hi *= rim_mod

    # Total alpha coverage includes dark translucent body + optical phase halo
    alpha_hi = np.clip(np.maximum(body_hi, rim_hi * 0.88), 0.0, 1.0)

    # Internal refractile granules / contractile vacuoles inside the dark translucent cell body
    gran_hi = np.zeros((hi, hi), dtype=np.float32)
    n_gran = 2 if is_mound else int(rng.integers(1, 4))
    for _ in range(n_gran):
        gu = float(rng.uniform(-0.44, 0.38)) * maj
        gv = float(rng.uniform(-0.34, 0.34)) * mn
        gx = int(round(c0 + gu * ca - gv * sa))
        gy = int(round(c0 + gu * sa + gv * ca))
        gr = max(2, int(round(ss * float(rng.uniform(0.62, 1.15)))))
        gamp = float(rng.uniform(0.48, 0.92))
        cv2.circle(gran_hi, (gx, gy), gr, gamp, -1, lineType=cv2.LINE_AA)
    gran_hi = cv2.GaussianBlur(gran_hi, (0, 0), sigmaX=ss * 0.36) * np.clip(body_hi, 0.0, 1.0)

    # Rich translucent dark-slate cytoplasm (darker than charcoal agar background!)
    cyto_base = float(rng.uniform(28.0, 40.0)) if not is_mound else float(rng.uniform(62.0, 84.0))
    inner_dark = np.clip(ero - cv2.erode(ero, k_ero), 0.0, 1.0)
    dark_val_hi = np.clip(cyto_base - inner_dark * 6.5 + 3.5 * np.sin(2.5 * along), 18.0, 96.0)

    # Combined bright phase halo + refractile granule excess above dark interior
    rim_amp = float(rng.uniform(115.0, 152.0)) if not is_mound else float(rng.uniform(102.0, 136.0))
    bright_hi = np.clip(rim_hi * rim_amp + gran_hi * (145.0 if is_mound else 135.0), 0.0, 195.0)

    # Premultiplied alpha components (downsample via INTER_AREA for exact optical anti-aliasing)
    dark_premul_hi = alpha_hi * dark_val_hi
    rim_premul_hi = alpha_hi * bright_hi

    # GFP profile: cytosolic fill + bright anterior Lifeact crescent - nuclear exclusion
    gfp_cyto = body_hi * (0.48 + 0.24 * np.clip(along + 0.3, 0.0, 1.2))
    front_crescent = rim_hi * np.clip((along - 0.15) / 0.85, 0.0, 1.0) * (0.78 if is_elongated else 0.35)
    # Nuclear exclusion hole slightly behind center
    nx = c0 - 0.10 * maj * ca
    ny = c0 - 0.10 * maj * sa
    nr2 = max((mn * 0.50) ** 2, 1.0)
    nuc = np.exp(-((xx_hi - nx) ** 2 + (yy_hi - ny) ** 2) / (2.0 * nr2)) * (0.48 if not is_mound else 0.25)
    gfp_hi = np.clip(gfp_cyto * (1.0 - nuc) + front_crescent + rim_hi * 0.16, 0.0, 1.45)

    # OPD thickness dome for unified condenser optics (Phase/DIC/BF/DF)
    dist_in = cv2.distanceTransform((body_hi > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
    dmax = max(float(dist_in.max()), 1.0)
    opd_hi = np.sqrt(np.clip(dist_in / dmax, 0.0, 1.0)) * body_hi

    def _down(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)

    alpha = np.clip(_down(alpha_hi), 0.0, 1.0)
    inv_alpha = (1.0 - alpha).astype(np.float32)
    dark_p = _down(dark_premul_hi)
    rim_p = _down(rim_premul_hi)
    gfp_p = _down(gfp_hi)
    opd_p = _down(opd_hi)
    return inv_alpha, dark_p, rim_p, gfp_p, opd_p


def _get_sprite_bank(scale: float) -> dict[str, np.ndarray]:
    """Return cached organic amoeba sprite bank tailored to viewport ``scale``."""
    # Quantize scale cleanly (0.5, 1.0, 2.0, 4.0, 8.0)
    q_scale = round(float(np.clip(scale, 0.5, 6.0)), 1)
    cached = _SPRITE_BANK_CACHE.get(q_scale)
    if cached is not None:
        return cached

    rng = np.random.default_rng(20261221)

    # 1. Elongated streaming amoebae: 10 shapes x 24 orientation bins
    n_el_shapes = 10
    n_el_ang = 24
    # World half-major ~ 3.2..5.0 world px -> at 20x (scale=2.0), 6.4..10.0 px half-len (13..20 px long)
    el_half = max(6, int(round(6.0 * q_scale)))
    el_size = 2 * el_half + 1
    el_inv = np.empty((n_el_shapes, n_el_ang, el_size, el_size), dtype=np.float32)
    el_dark = np.empty_like(el_inv)
    el_rim = np.empty_like(el_inv)
    el_gfp = np.empty_like(el_inv)
    el_opd = np.empty_like(el_inv)

    for si in range(n_el_shapes):
        maj_w = float(rng.uniform(3.1, 4.7))
        min_w = float(rng.uniform(1.05, 1.55))
        bend = float(rng.uniform(-0.62, 0.62))
        s_seed = int(rng.integers(0, 1_000_000))
        for ai in range(n_el_ang):
            ang = (2.0 * np.pi * ai) / n_el_ang
            srng = np.random.default_rng(s_seed)
            ia, dp, rp, gp, op = _build_single_amoeba_sprite(
                el_size, maj_w * q_scale, min_w * q_scale, ang, bend, srng,
                is_elongated=True, is_mound=False,
            )
            el_inv[si, ai] = ia
            el_dark[si, ai] = dp
            el_rim[si, ai] = rp
            el_gfp[si, ai] = gp
            el_opd[si, ai] = op

    # 2. Irregular solitary / vegetative amoebae: 8 shapes x 8 orientation bins
    n_veg_shapes = 8
    n_veg_ang = 8
    veg_half = max(5, int(round(4.0 * q_scale)))
    veg_size = 2 * veg_half + 1
    veg_inv = np.empty((n_veg_shapes, n_veg_ang, veg_size, veg_size), dtype=np.float32)
    veg_dark = np.empty_like(veg_inv)
    veg_rim = np.empty_like(veg_inv)
    veg_gfp = np.empty_like(veg_inv)
    veg_opd = np.empty_like(veg_inv)

    for si in range(n_veg_shapes):
        maj_w = float(rng.uniform(1.8, 2.7))
        min_w = float(rng.uniform(1.25, 1.95))
        s_seed = int(rng.integers(0, 1_000_000))
        for ai in range(n_veg_ang):
            ang = (2.0 * np.pi * ai) / n_veg_ang
            srng = np.random.default_rng(s_seed)
            ia, dp, rp, gp, op = _build_single_amoeba_sprite(
                veg_size, maj_w * q_scale, min_w * q_scale, ang, 0.0, srng,
                is_elongated=False, is_mound=False,
            )
            veg_inv[si, ai] = ia
            veg_dark[si, ai] = dp
            veg_rim[si, ai] = rp
            veg_gfp[si, ai] = gp
            veg_opd[si, ai] = op

    # 3. Compact cobblestone mound amoebae: 8 shapes x 4 orientation bins
    n_md_shapes = 8
    n_md_ang = 4
    md_half = max(3, int(round(2.8 * q_scale)))
    md_size = 2 * md_half + 1
    md_inv = np.empty((n_md_shapes, n_md_ang, md_size, md_size), dtype=np.float32)
    md_dark = np.empty_like(md_inv)
    md_rim = np.empty_like(md_inv)
    md_gfp = np.empty_like(md_inv)
    md_opd = np.empty_like(md_inv)

    for si in range(n_md_shapes):
        maj_w = float(rng.uniform(1.25, 2.05))
        min_w = maj_w * float(rng.uniform(0.75, 0.96))
        s_seed = int(rng.integers(0, 1_000_000))
        for ai in range(n_md_ang):
            ang = (2.0 * np.pi * ai) / n_md_ang
            srng = np.random.default_rng(s_seed)
            ia, dp, rp, gp, op = _build_single_amoeba_sprite(
                md_size, maj_w * q_scale, min_w * q_scale, ang, 0.0, srng,
                is_elongated=False, is_mound=True,
            )
            md_inv[si, ai] = ia
            md_dark[si, ai] = dp
            md_rim[si, ai] = rp
            md_gfp[si, ai] = gp
            md_opd[si, ai] = op

    bank = {
        "el_half": el_half, "el_ang": n_el_ang,
        "el_inv": el_inv, "el_dark": el_dark, "el_rim": el_rim, "el_gfp": el_gfp, "el_opd": el_opd,
        "veg_half": veg_half, "veg_ang": n_veg_ang,
        "veg_inv": veg_inv, "veg_dark": veg_dark, "veg_rim": veg_rim, "veg_gfp": veg_gfp, "veg_opd": veg_opd,
        "md_half": md_half, "md_ang": n_md_ang,
        "md_inv": md_inv, "md_dark": md_dark, "md_rim": md_rim, "md_gfp": md_gfp, "md_opd": md_opd,
    }
    if len(_SPRITE_BANK_CACHE) > 6:
        _SPRITE_BANK_CACHE.clear()
    _SPRITE_BANK_CACHE[q_scale] = bank
    return bank


def _stamp_phase_sprites(
    img: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    shape_idx: np.ndarray,
    ang_idx: np.ndarray,
    rim_mult: np.ndarray,
    dark_add: np.ndarray | None,
    inv_bank: np.ndarray,
    dark_bank: np.ndarray,
    rim_bank: np.ndarray,
    half: int,
) -> None:
    """Alpha-over composite organic phase-contrast amoeba sprites into ``img``."""
    if len(px) == 0:
        return
    if _HAS_NUMBA:
        dummy = np.zeros(1, dtype=np.float32) if dark_add is None else dark_add
        _stamp_phase_jit(
            img, px, py, shape_idx, ang_idx, rim_mult, dummy, dark_add is not None,
            inv_bank, dark_bank, rim_bank, half,
        )
        return
    h, w = img.shape
    size = 2 * half + 1
    for i in range(len(px)):
        cx = int(px[i])
        cy = int(py[i])
        x0 = cx - half
        y0 = cy - half
        x1 = x0 + size
        y1 = y0 + size
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            continue
        sx0 = 0 if x0 >= 0 else -x0
        sy0 = 0 if y0 >= 0 else -y0
        sx1 = size if x1 <= w else size - (x1 - w)
        sy1 = size if y1 <= h else size - (y1 - h)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(w, x1)
        dy1 = min(h, y1)
        si = int(shape_idx[i])
        ai = int(ang_idx[i])
        ia = inv_bank[si, ai, sy0:sy1, sx0:sx1]
        roi = img[dy0:dy1, dx0:dx1]
        roi *= ia
        if dark_add is None:
            roi += dark_bank[si, ai, sy0:sy1, sx0:sx1] + rim_bank[si, ai, sy0:sy1, sx0:sx1] * rim_mult[i]
        else:
            roi += (
                dark_bank[si, ai, sy0:sy1, sx0:sx1]
                + (1.0 - ia) * dark_add[i]
                + rim_bank[si, ai, sy0:sy1, sx0:sx1] * rim_mult[i]
            )


def _stamp_additive_sprites(
    buf: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    shape_idx: np.ndarray,
    ang_idx: np.ndarray,
    amps: np.ndarray,
    bank: np.ndarray,
    half: int,
    use_max: bool = False,
) -> None:
    """Stamp float32 fluorescence / OPD amoeba sprites into ``buf``."""
    if len(px) == 0:
        return
    if _HAS_NUMBA:
        _stamp_add_jit(buf, px, py, shape_idx, ang_idx, amps, bank, half, use_max)
        return
    h, w = buf.shape
    size = 2 * half + 1
    for i in range(len(px)):
        cx = int(px[i])
        cy = int(py[i])
        x0 = cx - half
        y0 = cy - half
        x1 = x0 + size
        y1 = y0 + size
        if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
            continue
        sx0 = 0 if x0 >= 0 else -x0
        sy0 = 0 if y0 >= 0 else -y0
        sx1 = size if x1 <= w else size - (x1 - w)
        sy1 = size if y1 <= h else size - (y1 - h)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        dx1 = min(w, x1)
        dy1 = min(h, y1)
        patch = bank[int(shape_idx[i]), int(ang_idx[i]), sy0:sy1, sx0:sx1] * amps[i]
        roi = buf[dy0:dy1, dx0:dx1]
        if use_max:
            np.maximum(roi, patch, out=roi)
        else:
            roi += patch


class DictyosteliumRenderer:
    """Photorealistic phase/dark-field, GFP, and cAMP-reporter renderer."""

    DF_BG = 52.0
    GFP_BG = 3.5
    CAMP_BG = 4.0

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._init_caches(seed)

    def _init_caches(self, seed: int) -> None:
        rng = np.random.default_rng(seed + 9091)
        self._vig_center = (
            float(rng.uniform(-0.12, 0.12)),
            float(rng.uniform(-0.12, 0.12)),
        )
        self._vig_cache: dict[tuple[int, int, float], np.ndarray] = {}
        self._stream_net_cache: dict[tuple, dict[str, np.ndarray]] = {}
        self._mound_cells_cache: dict[tuple, list[dict[str, np.ndarray]]] = {}

    def reset(self, new_seed: int) -> None:
        """Clear geometry caches after ``sim.reset_sample()``."""
        self._seed = int(new_seed)
        self._init_caches(self._seed)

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
            v = np.clip(1.0 - strength * r2, 0.78, 1.03).astype(np.float32)
            self._vig_cache[key] = v
        return v

    # ── Causal Multi-Band Optical-Density & Biosensor cAMP Wave Field ─────────

    def _eval_darkfield_wave_bands(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        h: int,
        w: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Voronoi-annihilating concentric/spiral cAMP wave bands.

        Returns ``(wave_band, mound_prox)`` in [0, 1] at viewport resolution (~1.5 ms).
        Wave rings originate at real pacemaker mound centers (and active SLM
        optogenetic spots), travel smoothly outward with ``sim._time``, and
        annihilate seamlessly along Voronoi territory boundaries.
        """
        hh, hw = max(48, h // 4), max(48, w // 4)
        fov_w = w / float(scale)
        fov_h = h / float(scale)

        wx = origin_x + (np.arange(hw, dtype=np.float32) + 0.5) * (fov_w / hw)
        wy = origin_y + (np.arange(hh, dtype=np.float32) + 0.5) * (fov_h / hh)
        gx, gy = np.meshgrid(wx, wy)

        _, _, _, warp_tile = _get_base_tiles()
        wn = warp_tile.shape[0]
        wx_i = (np.round(wx * _TILE_BASE_RES).astype(np.int32)) % wn
        wy_i = (np.round(wy * _TILE_BASE_RES).astype(np.int32)) % wn
        w_noise = warp_tile[np.ix_(wy_i, wx_i)] * np.float32(9.0)
        gxr = gx + w_noise
        gyr = gy - w_noise * np.float32(0.82)

        ax_arr = getattr(sim, "_pacemaker_anchor_x", None)
        ay_arr = getattr(sim, "_pacemaker_anchor_y", None)
        centers: list[tuple[float, float, float]] = []
        if ax_arr is not None and len(ax_arr) > 0:
            periods = getattr(sim, "_pulse_periods", np.full(len(ax_arr), 10.0))
            for i in range(len(ax_arr)):
                centers.append((float(ax_arr[i]), float(ay_arr[i]), float(periods[i])))

        # Also include active SLM optogenetic centroid as a live wave center!
        if sim._slm_mask is not None and np.any(sim._slm_mask):
            ys_s, xs_s = np.where(sim._slm_mask)
            if len(xs_s) > 0:
                centers.append((float(np.mean(xs_s)), float(np.mean(ys_s)), max(5.5, float(sim._pulse_period) * 0.75)))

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

        t_now = float(sim._time)
        lam_w = np.float32(42.0)
        k_wave = np.float32(2.0 * np.pi / float(lam_w))
        max_reach = np.float32(max(30.0, 22.0 + t_now * float(sim._wave_speed) * 0.62))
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
            outer_fade = np.exp(-np.square(d_k / np.float32(sim.width * 0.46)))
            core_clear = np.clip((d_k - np.float32(14.0)) / np.float32(16.0), 0.0, 1.0)
            band_half += terr[k_i] * sharp_w * reach * outer_fade * core_clear

        band_half *= onset

        # Include direct SLM PDE cAMP deposit so optogenetic spots glow brightly immediately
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
            camp_norm = 1.0 - np.exp(-np.maximum(camp_vp, 0.0) / 3.5)
            band_half = np.maximum(band_half, camp_norm * np.float32(0.98))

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

    # ── Branching Dendritic Rivulet Tree & Individual Streaming Amoebae ───────

    def _get_dendritic_population(self, sim) -> dict[str, np.ndarray]:
        """Build & cache branching radial dendritic stream splines populated with
        thousands of individually resolved streaming & solitary amoebae.

        Each stream amoeba marches continuously inward along its branch spline
        as ``sim._time`` advances — zero static painted ribbons!
        """
        ax_arr = getattr(sim, "_pacemaker_anchor_x", None)
        ay_arr = getattr(sim, "_pacemaker_anchor_y", None)
        if ax_arr is None or len(ax_arr) == 0:
            centers: list[tuple[float, float]] = [(sim.width * 0.5, sim.height * 0.5)]
        else:
            centers = [(float(ax_arr[i]), float(ay_arr[i])) for i in range(len(ax_arr))]

        key = (
            tuple((round(cx, 1), round(cy, 1)) for cx, cy in centers),
            sim.width,
            sim.height,
            self._seed,
        )
        cached = self._stream_net_cache.get(key)
        if cached is not None:
            return cached

        rng = np.random.default_rng(self._seed + 71317)
        all_cx = np.array([c[0] for c in centers], dtype=np.float32)
        all_cy = np.array([c[1] for c in centers], dtype=np.float32)
        n_mounds = len(centers)

        # Build dense fine branching dendritic rivulets radiating evenly 360° from every mound
        branches: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, int]] = []
        n_trunks = 36 if n_mounds <= 3 else 26

        for mi, (mx, my) in enumerate(centers):
            base_angs = np.linspace(0.0, 2.0 * np.pi, n_trunks, endpoint=False)
            base_angs += rng.uniform(-0.052, 0.052, n_trunks)

            # Queue items: (x0, y0, ang_out, seg_len, depth)
            queue: list[tuple[float, float, float, float, int]] = []
            for ti, ang in enumerate(base_angs):
                r_start = float(rng.uniform(16.5, 22.0))
                x_st = mx + float(np.cos(ang)) * r_start
                y_st = my + float(np.sin(ang)) * r_start
                max_len = float(rng.uniform(130.0, 225.0)) if (ti % 2 == 0) else float(rng.uniform(95.0, 175.0))
                queue.append((x_st, y_st, float(ang), max_len, 0))

            while queue:
                x0, y0, ang, seg_total, depth = queue.pop()
                ds = 4.0
                steps = max(5, int(seg_total / ds))
                xs_b = [x0]
                ys_b = [y0]
                cx_p, cy_p, cur_a = x0, y0, ang
                for st in range(1, steps + 1):
                    # Gentle meandering curvature biased mildly outward from mound
                    rad_a = float(np.arctan2(cy_p - my, cx_p - mx))
                    da_rad = float(np.arctan2(np.sin(rad_a - cur_a), np.cos(rad_a - cur_a)))
                    cur_a += float(rng.normal(0.0, 0.13)) + 0.10 * da_rad
                    cx_p += float(np.cos(cur_a)) * ds
                    cy_p += float(np.sin(cur_a)) * ds
                    if cx_p < -28.0 or cx_p > sim.width + 28.0 or cy_p < -28.0 or cy_p > sim.height + 28.0:
                        break
                    if n_mounds > 1:
                        d_self = float(np.hypot(cx_p - mx, cy_p - my))
                        d_all = np.hypot(all_cx - cx_p, all_cy - cy_p)
                        d_all[mi] = 1e9
                        if d_self > float(d_all.min()) + 6.0:
                            break
                    xs_b.append(cx_p)
                    ys_b.append(cy_p)

                    # Organic dendritic bifurcations leaving clean teardrop dark-substrate lagoons!
                    if depth < 2 and st >= 3 and st <= steps - 3:
                        p_fork = 0.21 if depth == 0 else 0.12
                        if rng.random() < p_fork:
                            fork_sgn = 1.0 if rng.random() < 0.5 else -1.0
                            fork_ang = cur_a + fork_sgn * float(rng.uniform(0.28, 0.62))
                            rem = max(24.0, (seg_total - st * ds) * float(rng.uniform(0.55, 0.90)))
                            queue.append((cx_p, cy_p, fork_ang, rem, depth + 1))

                if len(xs_b) < 3:
                    continue
                bx = np.asarray(xs_b, dtype=np.float32)
                by = np.asarray(ys_b, dtype=np.float32)
                dx = np.gradient(bx)
                dy = np.gradient(by)
                # Inward streaming direction points back toward mound (opposite outward branch!)
                ang_in = np.arctan2(-dy, -dx).astype(np.float32)
                seglen = float(np.sum(np.hypot(np.diff(bx), np.diff(by))))
                branches.append((bx, by, ang_in, seglen, depth))

        # Populate every dendritic branch with dense head-to-tail individual amoebae!
        # Flat arrays for O(N) vectorized evaluation at any sim._time
        p_branch_offset: list[int] = []
        p_branch_len: list[int] = []
        all_bx: list[np.ndarray] = []
        all_by: list[np.ndarray] = []
        all_ba: list[np.ndarray] = []

        cell_bi: list[int] = []
        cell_u0: list[float] = []       # normalized [0, 1) position along branch
        cell_lat: list[float] = []      # signed lateral offset (world px)
        cell_spd: list[float] = []      # normalized inward speed (branch-fractions / sim-s)
        cell_sh: list[int] = []
        cell_ang_jit: list[float] = []
        cell_rim_v: list[float] = []
        cell_gfp_on: list[bool] = []
        cell_gfp_ex: list[float] = []
        cell_depth: list[int] = []

        cursor = 0
        for bi, (bx, by, ba, seglen, depth) in enumerate(branches):
            nb = len(bx)
            p_branch_offset.append(cursor)
            p_branch_len.append(nb)
            all_bx.append(bx)
            all_by.append(by)
            all_ba.append(ba)
            cursor += nb

            # Spacing ~ 3.4–6.2 world px head-to-tail -> delicate 1-2 cell-wide rivulets
            density_spacing = 3.4 if depth == 0 else (4.6 if depth == 1 else 6.0)
            n_on_b = max(2, int(round(seglen / density_spacing)))
            u_vals = (np.arange(n_on_b, dtype=np.float32) + rng.uniform(0.05, 0.95, n_on_b)) / n_on_b
            for uv in u_vals:
                # Tighter lateral alignment keeps rivulets fine & separates clean dark lagoons!
                lat_sig = (1.15 - 0.35 * float(uv)) if depth == 0 else (0.85 - 0.25 * float(uv))
                lat = float(rng.normal(0.0, max(0.55, lat_sig)))
                # Linear world speed ~ 2.4 world px / sim-s -> smooth visible streaming in movies
                spd_w = float(rng.uniform(1.85, 2.95))
                cell_bi.append(bi)
                cell_u0.append(float(uv))
                cell_lat.append(lat)
                cell_spd.append(spd_w / max(seglen, 12.0))
                cell_sh.append(int(rng.integers(0, 10)))
                cell_ang_jit.append(float(rng.normal(0.0, 0.22)))
                cell_rim_v.append(float(rng.uniform(0.84, 1.18)))
                cell_gfp_on.append(bool(rng.random() < 0.72))
                cell_gfp_ex.append(float(np.clip(rng.lognormal(0.0, 0.34), 0.42, 1.75)))
                cell_depth.append(depth)

        # Also scatter ~340 solitary / outer recruiting amoebae across substrate lagoons
        n_sol = 340
        sol_x = rng.uniform(10.0, sim.width - 10.0, n_sol).astype(np.float32)
        sol_y = rng.uniform(10.0, sim.height - 10.0, n_sol).astype(np.float32)
        # Keep solitary cells outside mound cores
        d_m = np.min(np.hypot(sol_x[:, None] - all_cx[None, :], sol_y[:, None] - all_cy[None, :]), axis=1)
        keep_s = d_m > 28.0
        sol_x = sol_x[keep_s]
        sol_y = sol_y[keep_s]
        n_sol = len(sol_x)
        # Orient solitary cells roughly toward nearest mound with organic scatter
        nearest_m = np.argmin(
            np.hypot(sol_x[:, None] - all_cx[None, :], sol_y[:, None] - all_cy[None, :]),
            axis=1,
        )
        sol_ang = (
            np.arctan2(all_cy[nearest_m] - sol_y, all_cx[nearest_m] - sol_x)
            + rng.normal(0.0, 0.95, n_sol)
        ).astype(np.float32)
        sol_sh = rng.integers(0, 8, n_sol).astype(np.int32)
        sol_rim_v = rng.uniform(0.75, 1.12, n_sol).astype(np.float32)
        sol_gfp_on = rng.random(n_sol) < 0.68
        sol_gfp_ex = np.clip(rng.lognormal(-0.08, 0.34, n_sol), 0.35, 1.55).astype(np.float32)
        sol_phase = rng.uniform(0.0, 2.0 * np.pi, n_sol).astype(np.float32)

        pop = {
            "bx": np.concatenate(all_bx) if all_bx else np.zeros(1, dtype=np.float32),
            "by": np.concatenate(all_by) if all_by else np.zeros(1, dtype=np.float32),
            "ba": np.concatenate(all_ba) if all_ba else np.zeros(1, dtype=np.float32),
            "b_off": np.asarray(p_branch_offset, dtype=np.int32),
            "b_len": np.asarray(p_branch_len, dtype=np.int32),
            "c_bi": np.asarray(cell_bi, dtype=np.int32),
            "c_u0": np.asarray(cell_u0, dtype=np.float32),
            "c_lat": np.asarray(cell_lat, dtype=np.float32),
            "c_spd": np.asarray(cell_spd, dtype=np.float32),
            "c_sh": np.asarray(cell_sh, dtype=np.int32),
            "c_ajit": np.asarray(cell_ang_jit, dtype=np.float32),
            "c_rim": np.asarray(cell_rim_v, dtype=np.float32),
            "c_gfp": np.asarray(cell_gfp_on, dtype=bool),
            "c_gex": np.asarray(cell_gfp_ex, dtype=np.float32),
            "sol_x": sol_x,
            "sol_y": sol_y,
            "sol_ang": sol_ang,
            "sol_sh": sol_sh,
            "sol_rim": sol_rim_v,
            "sol_gfp": sol_gfp_on,
            "sol_gex": sol_gfp_ex,
            "sol_ph": sol_phase,
        }
        if len(self._stream_net_cache) > 4:
            self._stream_net_cache.clear()
        self._stream_net_cache[key] = pop
        return pop

    def _eval_live_stream_cells(
        self, sim, origin_x: float, origin_y: float, scale: float, h: int, w: int
    ) -> dict[str, np.ndarray]:
        """Evaluate live time-advected positions & orientations of visible dendritic stream cells."""
        pop = self._get_dendritic_population(sim)
        n = len(pop["c_bi"])
        if n == 0:
            empty_f = np.zeros(0, dtype=np.float32)
            empty_i = np.zeros(0, dtype=np.int32)
            return {
                "px": empty_i, "py": empty_i, "ang": empty_f, "sh": empty_i,
                "rim": empty_f, "gfp": np.zeros(0, dtype=bool), "gex": empty_f,
                "wx": empty_f, "wy": empty_f,
            }

        t_now = float(sim._time)
        # Smooth continuous inward flow with subtle periodic chemotactic surge
        surge = t_now + 0.18 * float(np.sin(t_now * 0.72))
        u_live = (pop["c_u0"] - surge * pop["c_spd"]) % np.float32(1.0)

        b_off = pop["b_off"][pop["c_bi"]]
        b_len = pop["b_len"][pop["c_bi"]]
        f_idx = u_live * (b_len - 1).astype(np.float32)
        i0 = np.floor(f_idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, b_len - 1)
        frac = f_idx - i0.astype(np.float32)

        g0 = b_off + i0
        g1 = b_off + i1
        bx = pop["bx"]
        by = pop["by"]
        ba = pop["ba"]

        wx = bx[g0] * (1.0 - frac) + bx[g1] * frac
        wy = by[g0] * (1.0 - frac) + by[g1] * frac
        # Smooth circular interpolation of branch tangent angle
        a0 = ba[g0]
        a1 = ba[g1]
        da = np.arctan2(np.sin(a1 - a0), np.cos(a1 - a0))
        ang = a0 + da * frac + pop["c_ajit"]

        # Apply subtle living lateral undulation along perpendicular to branch tangent
        lat_live = pop["c_lat"] + np.float32(0.45) * np.sin(np.float32(t_now * 0.65) + pop["c_u0"] * np.float32(19.0))
        wx = wx - np.sin(ang) * lat_live
        wy = wy + np.cos(ang) * lat_live

        # Cull strictly to visible viewport + sprite margin
        fov_w = w / float(scale)
        fov_h = h / float(scale)
        margin_w = 14.0
        vis = (
            (wx >= origin_x - margin_w)
            & (wx <= origin_x + fov_w + margin_w)
            & (wy >= origin_y - margin_w)
            & (wy <= origin_y + fov_h + margin_w)
        )
        if not np.any(vis):
            empty_f = np.zeros(0, dtype=np.float32)
            empty_i = np.zeros(0, dtype=np.int32)
            return {
                "px": empty_i, "py": empty_i, "ang": empty_f, "sh": empty_i,
                "rim": empty_f, "gfp": np.zeros(0, dtype=bool), "gex": empty_f,
                "wx": empty_f, "wy": empty_f,
            }

        wx_v = wx[vis]
        wy_v = wy[vis]
        px = np.rint((wx_v - np.float32(origin_x)) * np.float32(scale)).astype(np.int32)
        py = np.rint((wy_v - np.float32(origin_y)) * np.float32(scale)).astype(np.int32)
        return {
            "px": px,
            "py": py,
            "ang": ang[vis],
            "sh": pop["c_sh"][vis],
            "rim": pop["c_rim"][vis],
            "gfp": pop["c_gfp"][vis],
            "gex": pop["c_gex"][vis],
            "wx": wx_v,
            "wy": wy_v,
        }

    # ── Finely Granular Cobblestone Aggregation Mounds ────────────────────────

    def _get_mound_cobblestones(self, sim) -> list[dict[str, np.ndarray]]:
        """Precompute finely packed individual cobblestone cells for each mound."""
        ax_arr = getattr(sim, "_pacemaker_anchor_x", None)
        ay_arr = getattr(sim, "_pacemaker_anchor_y", None)
        if ax_arr is None or len(ax_arr) == 0:
            return []

        centers = [(float(ax_arr[i]), float(ay_arr[i])) for i in range(len(ax_arr))]
        key = (tuple((round(cx, 1), round(cy, 1)) for cx, cy in centers), self._seed)
        cached = self._mound_cells_cache.get(key)
        if cached is not None:
            return cached

        rng = np.random.default_rng(self._seed + 99131)
        mounds: list[dict[str, np.ndarray]] = []
        for mx, my in centers:
            # ~340 tightly packed individual rounded/polygonal cells sorted outer -> inner
            # so inner apex cobblestone cells naturally layer on top!
            n_m = 340
            # Golden-angle phyllotaxis with organic jitter -> authentic cobblestone packing
            idx_a = np.arange(n_m, dtype=np.float32)
            r_norm = np.sqrt((idx_a + 0.5) / n_m)
            # Irregular organic mound perimeter wobble
            theta = idx_a * np.float32(2.39996323) + rng.normal(0.0, 0.22, n_m).astype(np.float32)
            perim_wob = (
                1.0
                + 0.08 * np.cos(3.0 * theta + float(rng.uniform(0, 6.28)))
                + 0.06 * np.sin(5.0 * theta + float(rng.uniform(0, 6.28)))
            ).astype(np.float32)
            r_eff = r_norm * perim_wob * rng.uniform(0.90, 1.08, n_m).astype(np.float32)

            # Sort outer -> inner for natural 3D mound height layering
            order = np.argsort(-r_eff)
            r_eff = r_eff[order]
            theta = theta[order]
            mounds.append({
                "mx": np.float32(mx),
                "my": np.float32(my),
                "ux": (r_eff * np.cos(theta)).astype(np.float32),
                "uy": (r_eff * np.sin(theta)).astype(np.float32),
                "r_n": np.clip(r_eff, 0.0, 1.25).astype(np.float32),
                "sh": rng.integers(0, 8, n_m).astype(np.int32),
                "ai": rng.integers(0, 4, n_m).astype(np.int32),
                "rim": rng.uniform(0.86, 1.22, n_m).astype(np.float32),
                "gfp": rng.random(n_m) < 0.78,
                "gex": np.clip(rng.lognormal(0.0, 0.30, n_m), 0.48, 1.65).astype(np.float32),
            })

        if len(self._mound_cells_cache) > 4:
            self._mound_cells_cache.clear()
        self._mound_cells_cache[key] = mounds
        return mounds

    def _mound_radius_world(self, sim, mx: float, my: float) -> tuple[float, float, float]:
        """Compute mound world radius, density factor, and mean local cAMP level."""
        d_cells = np.hypot(sim._cell_x - mx, sim._cell_y - my)
        near = d_cells < 36.0
        n_near = int(np.count_nonzero(near))
        eff_n = max(n_near, int(round(5 + min(float(sim._time) * 0.55, 22.0))))
        # At 20x (256 world px FOV), r_world ~ 24..29 -> diameter ~ 96..116 px (matches ref!)
        r_world = float(np.clip(17.0 + 2.3 * np.sqrt(eff_n), 18.0, 29.0))
        density_f = float(np.clip((eff_n - 1) / 14.0, 0.65, 1.0))
        mound_camp = float(np.mean(sim._cell_camp_level[near])) if n_near > 0 else 0.35
        return r_world, density_f, mound_camp

    def _draw_mounds_phase(
        self,
        sim,
        origin_x: float,
        origin_y: float,
        scale: float,
        img: np.ndarray,
        bank: dict[str, np.ndarray],
    ) -> None:
        """Render finely granular cobblestone 3D multicellular mounds in mode 0."""
        mounds = self._get_mound_cobblestones(sim)
        if not mounds:
            return
        h, w = img.shape
        t_now = float(sim._time)
        md_half = bank["md_half"]

        for md in mounds:
            mx = float(md["mx"])
            my = float(md["my"])
            r_world, density_f, mound_camp = self._mound_radius_world(sim, mx, my)
            cx_vp = (mx - origin_x) * scale
            cy_vp = (my - origin_y) * scale
            r_vp = r_world * scale
            if cx_vp < -r_vp * 1.6 or cx_vp > w + r_vp * 1.6 or cy_vp < -r_vp * 1.6 or cy_vp > h + r_vp * 1.6:
                continue

            # 1. Gentle translucent multicellular scattering bed STRICTLY inside mound radius
            rad_i = max(4, int(np.ceil(r_vp * 1.30)))
            x0 = max(0, int(np.floor(cx_vp)) - rad_i)
            x1 = min(w, int(np.ceil(cx_vp)) + rad_i + 1)
            y0 = max(0, int(np.floor(cy_vp)) - rad_i)
            y1 = min(h, int(np.ceil(cy_vp)) + rad_i + 1)
            if x1 > x0 and y1 > y0:
                xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx_vp)
                ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy_vp)
                r2 = (xs[None, :] ** 2 + ys[:, None] ** 2) / max(float(r_vp * r_vp), 1.0)
                dome = np.clip(1.0 - r2 / np.float32(1.22), 0.0, 1.0) ** np.float32(1.45)
                # Raises mound under-bed softly from ~52 up to ~144 (luminous finely granular core!)
                img[y0:y1, x0:x1] += dome * np.float32((86.0 + 16.0 * mound_camp) * density_f)

            # 2. Tightly packed individual cobblestone amoebae (subtle swirling motion)
            swirl = np.float32(0.04 * t_now)
            cs, sn = np.float32(np.cos(swirl)), np.float32(np.sin(swirl))
            ux = md["ux"] * cs - md["uy"] * sn
            uy = md["ux"] * sn + md["uy"] * cs
            px = np.rint(np.float32(cx_vp) + ux * np.float32(r_vp)).astype(np.int32)
            py = np.rint(np.float32(cy_vp) + uy * np.float32(r_vp)).astype(np.int32)

            # Outer mound skirt cells have darker cores blending into streams, inner apex cells luminous granular
            r_n = md["r_n"]
            height_f = np.clip(1.0 - r_n * np.float32(0.85), 0.0, 1.0)
            dark_add = (np.float32(16.0) + np.float32(82.0 * density_f) * (height_f ** np.float32(1.05))).astype(np.float32)
            rim_mult = (md["rim"] * (np.float32(0.76) + np.float32(0.32) * height_f) * np.float32(0.92 + 0.14 * mound_camp)).astype(np.float32)

            _stamp_phase_sprites(
                img, px, py, md["sh"], md["ai"], rim_mult, dark_add,
                bank["md_inv"], bank["md_dark"], bank["md_rim"], md_half,
            )

    @staticmethod
    def _visible_indices(
        sim, origin_x: float, origin_y: float, scale: float, h: int, w: int, margin_w: float = 18.0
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

    @staticmethod
    def _angle_to_bin(angle: np.ndarray, n_bins: int) -> np.ndarray:
        return np.floor(((angle % (2.0 * np.pi)) / (2.0 * np.pi)) * n_bins + 0.5).astype(np.int32) % n_bins

    # ── Mode 0: Authentic Phase/Dark-Field Individually Resolved Amoebae ──────

    def render_darkfield(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render individually resolved streaming amoebae on charcoal agar (uint8)."""
        h, w = shape
        ox, oy = origin
        fine_t, med_t, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        med = _slice_tile(med_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        bank = _get_sprite_bank(scale)

        # 1. Clean medium-dark charcoal-gray agar substrate (~56-60 ADU, matching ref!)
        wave_band, _ = self._eval_darkfield_wave_bands(sim, ox, oy, scale, h, w)
        img = (
            np.float32(self.DF_BG)
            + coarse * np.float32(2.2)
            + med * np.float32(1.0)
            + fine * np.float32(1.2)
            + (wave_band - np.float32(0.42)) * np.float32(6.5)
        ).astype(np.float32)

        # 2. Solitary / recruiting irregular amoebae scattered in substrate lagoons
        pop = self._get_dendritic_population(sim)
        t_now = float(sim._time)
        sol_x = pop["sol_x"] + np.float32(1.2) * np.cos(pop["sol_ph"] + np.float32(t_now * 0.25))
        sol_y = pop["sol_y"] + np.float32(1.2) * np.sin(pop["sol_ph"] + np.float32(t_now * 0.25))
        fov_w = w / float(scale)
        fov_h = h / float(scale)
        svis = (
            (sol_x >= ox - 12.0) & (sol_x <= ox + fov_w + 12.0)
            & (sol_y >= oy - 12.0) & (sol_y <= oy + fov_h + 12.0)
        )
        if np.any(svis):
            spx = np.rint((sol_x[svis] - np.float32(ox)) * np.float32(scale)).astype(np.int32)
            spy = np.rint((sol_y[svis] - np.float32(oy)) * np.float32(scale)).astype(np.int32)
            s_ai = self._angle_to_bin(pop["sol_ang"][svis], bank["veg_ang"])
            cpx = np.clip(spx, 0, w - 1)
            cpy = np.clip(spy, 0, h - 1)
            s_rim = pop["sol_rim"][svis] * (np.float32(0.86) + np.float32(0.28) * wave_band[cpy, cpx])
            _stamp_phase_sprites(
                img, spx, spy, pop["sol_sh"][svis], s_ai, s_rim, None,
                bank["veg_inv"], bank["veg_dark"], bank["veg_rim"], bank["veg_half"],
            )

        # 3. Hundreds of individually resolved head-to-tail streaming amoebae along fine dendritic rivulets
        live = self._eval_live_stream_cells(sim, ox, oy, scale, h, w)
        if len(live["px"]) > 0:
            l_ai = self._angle_to_bin(live["ang"], bank["el_ang"])
            cpx = np.clip(live["px"], 0, w - 1)
            cpy = np.clip(live["py"], 0, h - 1)
            # Subtle optical-density wave brightening as cAMP wave sweeps over amoebae
            l_rim = live["rim"] * (np.float32(0.84) + np.float32(0.32) * wave_band[cpy, cpx])
            _stamp_phase_sprites(
                img, live["px"], live["py"], live["sh"], l_ai, l_rim, None,
                bank["el_inv"], bank["el_dark"], bank["el_rim"], bank["el_half"],
            )

        # 4. Real simulated agents (including SLM-redirected & vegetative/streaming cells!)
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=16.0)
        if len(vis_idx) > 0:
            cx_vp = np.rint((sim._cell_x[vis_idx] - ox) * scale).astype(np.int32)
            cy_vp = np.rint((sim._cell_y[vis_idx] - oy) * scale).astype(np.int32)
            elong = sim._cell_elongation[vis_idx]
            camp_lv = np.clip(sim._cell_camp_level[vis_idx], 0.0, 1.2).astype(np.float32)
            sv = sim._cell_scatter_var[vis_idx].astype(np.float32)
            ori = sim._cell_orient[vis_idx].astype(np.float32)
            r_mult = sv * (np.float32(0.90) + np.float32(0.32) * camp_lv)

            is_el = elong >= 0.42
            if np.any(~is_el):
                m = ~is_el
                v_sh = (vis_idx[m] % 8).astype(np.int32)
                v_ai = self._angle_to_bin(ori[m], bank["veg_ang"])
                _stamp_phase_sprites(
                    img, cx_vp[m], cy_vp[m], v_sh, v_ai, r_mult[m], None,
                    bank["veg_inv"], bank["veg_dark"], bank["veg_rim"], bank["veg_half"],
                )
            if np.any(is_el):
                m = is_el
                e_sh = (vis_idx[m] % 10).astype(np.int32)
                e_ai = self._angle_to_bin(ori[m], bank["el_ang"])
                _stamp_phase_sprites(
                    img, cx_vp[m], cy_vp[m], e_sh, e_ai, r_mult[m], None,
                    bank["el_inv"], bank["el_dark"], bank["el_rim"], bank["el_half"],
                )

        # 5. Finely granular cobblestone aggregation mounds at active pacemakers
        self._draw_mounds_phase(sim, ox, oy, scale, img, bank)

        # Subtle optical PSF + gentle agar texture + subtle vignette (ZERO milky ribbon bloom!)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.58, borderType=cv2.BORDER_REFLECT)
        img += fine * np.float32(1.5)
        img *= self._vignette(h, w, 0.13)
        img = _soft_compress(img, knee=212.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Physical Optical Path Fields (Unified Transmitted Optics) ─────────────

    def render_transmitted_fields(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ):
        """Return viewport-space ``OpticalPathField`` with individually resolved amoebae."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        h, w = shape
        ox, oy = origin
        fine_t, _, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        bank = _get_sprite_bank(scale)

        wave_band, _ = self._eval_darkfield_wave_bands(sim, ox, oy, scale, h, w)

        opd = (np.float32(0.012) * coarse + np.float32(0.04) * wave_band).astype(np.float32)
        absorb = (np.float32(0.015) * wave_band).astype(np.float32)
        scatter = (np.float32(0.03) * (wave_band ** np.float32(1.4))).astype(np.float32)

        cell_opd = np.zeros((h, w), dtype=np.float32)
        cell_sct = np.zeros((h, w), dtype=np.float32)

        # 1. Solitary amoebae
        pop = self._get_dendritic_population(sim)
        t_now = float(sim._time)
        sol_x = pop["sol_x"] + np.float32(1.2) * np.cos(pop["sol_ph"] + np.float32(t_now * 0.25))
        sol_y = pop["sol_y"] + np.float32(1.2) * np.sin(pop["sol_ph"] + np.float32(t_now * 0.25))
        fov_w = w / float(scale)
        fov_h = h / float(scale)
        svis = (
            (sol_x >= ox - 12.0) & (sol_x <= ox + fov_w + 12.0)
            & (sol_y >= oy - 12.0) & (sol_y <= oy + fov_h + 12.0)
        )
        if np.any(svis):
            spx = np.rint((sol_x[svis] - np.float32(ox)) * np.float32(scale)).astype(np.int32)
            spy = np.rint((sol_y[svis] - np.float32(oy)) * np.float32(scale)).astype(np.int32)
            s_ai = self._angle_to_bin(pop["sol_ang"][svis], bank["veg_ang"])
            amps = np.full(len(spx), 0.72, dtype=np.float32)
            _stamp_additive_sprites(cell_opd, spx, spy, pop["sol_sh"][svis], s_ai, amps, bank["veg_opd"], bank["veg_half"], use_max=True)
            _stamp_additive_sprites(cell_sct, spx, spy, pop["sol_sh"][svis], s_ai, amps * np.float32(0.0085), bank["veg_rim"], bank["veg_half"], use_max=True)

        # 2. Individual streaming amoebae
        live = self._eval_live_stream_cells(sim, ox, oy, scale, h, w)
        if len(live["px"]) > 0:
            l_ai = self._angle_to_bin(live["ang"], bank["el_ang"])
            amps = (live["rim"] * np.float32(0.85)).astype(np.float32)
            _stamp_additive_sprites(cell_opd, live["px"], live["py"], live["sh"], l_ai, amps, bank["el_opd"], bank["el_half"], use_max=True)
            _stamp_additive_sprites(cell_sct, live["px"], live["py"], live["sh"], l_ai, amps * np.float32(0.0095), bank["el_rim"], bank["el_half"], use_max=True)

        # 3. Real agents
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=16.0)
        if len(vis_idx) > 0:
            cx_vp = np.rint((sim._cell_x[vis_idx] - ox) * scale).astype(np.int32)
            cy_vp = np.rint((sim._cell_y[vis_idx] - oy) * scale).astype(np.int32)
            ori = sim._cell_orient[vis_idx].astype(np.float32)
            e_sh = (vis_idx % 10).astype(np.int32)
            e_ai = self._angle_to_bin(ori, bank["el_ang"])
            amps = np.full(len(vis_idx), 0.92, dtype=np.float32)
            _stamp_additive_sprites(cell_opd, cx_vp, cy_vp, e_sh, e_ai, amps, bank["el_opd"], bank["el_half"], use_max=True)
            _stamp_additive_sprites(cell_sct, cx_vp, cy_vp, e_sh, e_ai, amps * np.float32(0.010), bank["el_rim"], bank["el_half"], use_max=True)

        # 4. Cobblestone mounds
        for md in self._get_mound_cobblestones(sim):
            mx, my = float(md["mx"]), float(md["my"])
            r_world, density_f, _ = self._mound_radius_world(sim, mx, my)
            cx_vp = (mx - ox) * scale
            cy_vp = (my - oy) * scale
            r_vp = r_world * scale
            if cx_vp < -r_vp * 1.5 or cx_vp > w + r_vp * 1.5 or cy_vp < -r_vp * 1.5 or cy_vp > h + r_vp * 1.5:
                continue
            px = np.rint(np.float32(cx_vp) + md["ux"] * np.float32(r_vp)).astype(np.int32)
            py = np.rint(np.float32(cy_vp) + md["uy"] * np.float32(r_vp)).astype(np.int32)
            amps = (np.float32(0.95 * density_f) * (np.float32(1.15) - np.float32(0.35) * md["r_n"])).astype(np.float32)
            _stamp_additive_sprites(cell_opd, px, py, md["sh"], md["ai"], amps, bank["md_opd"], bank["md_half"], use_max=True)
            _stamp_additive_sprites(cell_sct, px, py, md["sh"], md["ai"], amps * np.float32(0.011), bank["md_rim"], bank["md_half"], use_max=True)

        tex_mod = np.clip(np.float32(0.92) + np.float32(0.14) * fine, np.float32(0.68), np.float32(1.26))
        opd += cell_opd * np.float32(0.62) * tex_mod
        absorb += cell_opd * np.float32(0.14) + cell_sct * np.float32(0.05)
        scatter += cell_sct * np.float32(0.36) + cell_opd * np.float32(0.08)

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    # ── Mode 1: GFP Fluorescence (Individually Resolved Lifeact-GFP Amoebae) ──

    def render_gfp(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render widefield Lifeact/cytosolic GFP epifluorescence (uint8)."""
        h, w = shape
        ox, oy = origin
        fine_t, _, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        bank = _get_sprite_bank(scale)

        sig = np.zeros((h, w), dtype=np.float32)
        pop = self._get_dendritic_population(sim)
        t_now = float(sim._time)

        # 1. Solitary GFP-positive amoebae
        sol_x = pop["sol_x"] + np.float32(1.2) * np.cos(pop["sol_ph"] + np.float32(t_now * 0.25))
        sol_y = pop["sol_y"] + np.float32(1.2) * np.sin(pop["sol_ph"] + np.float32(t_now * 0.25))
        fov_w = w / float(scale)
        fov_h = h / float(scale)
        svis = (
            pop["sol_gfp"]
            & (sol_x >= ox - 12.0) & (sol_x <= ox + fov_w + 12.0)
            & (sol_y >= oy - 12.0) & (sol_y <= oy + fov_h + 12.0)
        )
        if np.any(svis):
            spx = np.rint((sol_x[svis] - np.float32(ox)) * np.float32(scale)).astype(np.int32)
            spy = np.rint((sol_y[svis] - np.float32(oy)) * np.float32(scale)).astype(np.int32)
            s_ai = self._angle_to_bin(pop["sol_ang"][svis], bank["veg_ang"])
            amps = (pop["sol_gex"][svis] * np.float32(82.0)).astype(np.float32)
            _stamp_additive_sprites(sig, spx, spy, pop["sol_sh"][svis], s_ai, amps, bank["veg_gfp"], bank["veg_half"], use_max=True)

        # 2. Individual streaming GFP-positive amoebae (use max-compositing so individual cells stay crisp!)
        live = self._eval_live_stream_cells(sim, ox, oy, scale, h, w)
        if len(live["px"]) > 0:
            gm = live["gfp"]
            if np.any(gm):
                l_ai = self._angle_to_bin(live["ang"][gm], bank["el_ang"])
                amps = (live["gex"][gm] * np.float32(112.0)).astype(np.float32)
                _stamp_additive_sprites(sig, live["px"][gm], live["py"][gm], live["sh"][gm], l_ai, amps, bank["el_gfp"], bank["el_half"], use_max=True)

        # 3. Real GFP-positive simulated agents
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=16.0)
        gfp_idx = vis_idx[sim._cell_gfp[vis_idx]]
        if len(gfp_idx) > 0:
            cx_vp = np.rint((sim._cell_x[gfp_idx] - ox) * scale).astype(np.int32)
            cy_vp = np.rint((sim._cell_y[gfp_idx] - oy) * scale).astype(np.int32)
            ori = sim._cell_orient[gfp_idx].astype(np.float32)
            amps = (sim._cell_gfp_expr[gfp_idx] * 124.0).astype(np.float32)
            is_el = sim._cell_elongation[gfp_idx] >= 0.42
            if np.any(~is_el):
                m = ~is_el
                _stamp_additive_sprites(sig, cx_vp[m], cy_vp[m], (gfp_idx[m] % 8).astype(np.int32),
                                        self._angle_to_bin(ori[m], bank["veg_ang"]), amps[m],
                                        bank["veg_gfp"], bank["veg_half"], use_max=True)
            if np.any(is_el):
                m = is_el
                _stamp_additive_sprites(sig, cx_vp[m], cy_vp[m], (gfp_idx[m] % 10).astype(np.int32),
                                        self._angle_to_bin(ori[m], bank["el_ang"]), amps[m],
                                        bank["el_gfp"], bank["el_half"], use_max=True)

        # 4. Granular multicellular GFP mound cores
        for md in self._get_mound_cobblestones(sim):
            mx, my = float(md["mx"]), float(md["my"])
            r_world, density_f, _ = self._mound_radius_world(sim, mx, my)
            cx_vp = (mx - ox) * scale
            cy_vp = (my - oy) * scale
            r_vp = r_world * scale
            if cx_vp < -r_vp * 1.5 or cx_vp > w + r_vp * 1.5 or cy_vp < -r_vp * 1.5 or cy_vp > h + r_vp * 1.5:
                continue
            rad_i = max(4, int(np.ceil(r_vp * 1.25)))
            x0 = max(0, int(np.floor(cx_vp)) - rad_i)
            x1 = min(w, int(np.ceil(cx_vp)) + rad_i + 1)
            y0 = max(0, int(np.floor(cy_vp)) - rad_i)
            y1 = min(h, int(np.ceil(cy_vp)) + rad_i + 1)
            if x1 > x0 and y1 > y0:
                xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx_vp)
                ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy_vp)
                r2 = (xs[None, :] ** 2 + ys[:, None] ** 2) / max(float(r_vp * r_vp), 1.0)
                dome = np.clip(1.0 - r2 / np.float32(1.25), 0.0, 1.0) ** np.float32(1.5)
                sig[y0:y1, x0:x1] += dome * np.float32(58.0 * density_f)

            gm = md["gfp"]
            px = np.rint(np.float32(cx_vp) + md["ux"][gm] * np.float32(r_vp)).astype(np.int32)
            py = np.rint(np.float32(cy_vp) + md["uy"][gm] * np.float32(r_vp)).astype(np.int32)
            amps = (md["gex"][gm] * np.float32(105.0 * density_f) * (np.float32(1.22) - np.float32(0.35) * md["r_n"][gm])).astype(np.float32)
            _stamp_additive_sprites(sig, px, py, md["sh"][gm], md["ai"][gm], amps, bank["md_gfp"], bank["md_half"], use_max=True)

        sig *= np.clip(np.float32(1.0) + np.float32(0.18) * fine, np.float32(0.65), np.float32(1.38))
        in_focus = fast_blur(sig, max(0.42, 0.36 * np.sqrt(scale)))
        glow_near = fast_blur(sig, max(1.6, 2.2 * scale))

        bg = (np.float32(self.GFP_BG) + coarse * np.float32(0.45) + fine * np.float32(0.25)).astype(np.float32)
        img = bg + in_focus + glow_near * np.float32(0.18)
        img *= self._vignette(h, w, 0.10)
        img = _soft_compress(img, knee=196.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Mode 2: cAMP Biosensor Reporter (Spiral/Target Waves on Amoebae) ──────

    def render_camp(
        self, sim, origin: tuple[float, float], scale: float, shape: tuple[int, int]
    ) -> np.ndarray:
        """Render Flamindo2/Epac-camps biosensor waves across individual amoebae & streams."""
        h, w = shape
        ox, oy = origin
        fine_t, med_t, coarse_t, period_n = _get_tiled_textures(scale, h, w)
        fine = _slice_tile(fine_t, period_n, ox, oy, scale, h, w)
        med = _slice_tile(med_t, period_n, ox, oy, scale, h, w)
        coarse = _slice_tile(coarse_t, period_n, ox, oy, scale, h, w)
        bank = _get_sprite_bank(scale)

        gain = float(sim._camp_reporter_gain)
        wave_band, _ = self._eval_darkfield_wave_bands(sim, ox, oy, scale, h, w)

        # Smooth concentric/spiral cAMP waves across granular background cell lawn
        carpet_grain = np.clip(np.float32(0.72) + np.float32(0.22) * med + np.float32(0.14) * fine, np.float32(0.32), np.float32(1.45))
        wave_sig = (wave_band ** np.float32(1.25)) * carpet_grain * np.float32(124.0 * gain)

        # Individual streaming amoebae modulated strongly by local cAMP wave crest!
        cell_buf = np.zeros((h, w), dtype=np.float32)
        live = self._eval_live_stream_cells(sim, ox, oy, scale, h, w)
        if len(live["px"]) > 0:
            cpx = np.clip(live["px"], 0, w - 1)
            cpy = np.clip(live["py"], 0, h - 1)
            wb_c = wave_band[cpy, cpx]
            l_ai = self._angle_to_bin(live["ang"], bank["el_ang"])
            amps = ((np.float32(14.0) + np.float32(105.0 * gain) * wb_c) * live["rim"]).astype(np.float32)
            _stamp_additive_sprites(cell_buf, live["px"], live["py"], live["sh"], l_ai, amps, bank["el_gfp"], bank["el_half"], use_max=True)

        # Real simulated agents (including SLM-excited cells!)
        vis_idx = self._visible_indices(sim, ox, oy, scale, h, w, margin_w=16.0)
        if len(vis_idx) > 0:
            cx_vp = np.rint((sim._cell_x[vis_idx] - ox) * scale).astype(np.int32)
            cy_vp = np.rint((sim._cell_y[vis_idx] - oy) * scale).astype(np.int32)
            ori = sim._cell_orient[vis_idx].astype(np.float32)
            act = np.clip(sim._cell_camp_level[vis_idx], 0.0, 1.25).astype(np.float32)
            amps = ((np.float32(16.0) + np.float32(130.0 * gain) * (act ** np.float32(0.85))) * sim._cell_camp_expr[vis_idx].astype(np.float32)).astype(np.float32)
            _stamp_additive_sprites(cell_buf, cx_vp, cy_vp, (vis_idx % 10).astype(np.int32),
                                    self._angle_to_bin(ori, bank["el_ang"]), amps, bank["el_gfp"], bank["el_half"], use_max=True)

        # Pulsing granular mound cores
        for md in self._get_mound_cobblestones(sim):
            mx, my = float(md["mx"]), float(md["my"])
            r_world, density_f, mound_camp = self._mound_radius_world(sim, mx, my)
            cx_vp = (mx - ox) * scale
            cy_vp = (my - oy) * scale
            r_vp = r_world * scale
            if cx_vp < -r_vp * 1.5 or cx_vp > w + r_vp * 1.5 or cy_vp < -r_vp * 1.5 or cy_vp > h + r_vp * 1.5:
                continue
            px = np.rint(np.float32(cx_vp) + md["ux"] * np.float32(r_vp)).astype(np.int32)
            py = np.rint(np.float32(cy_vp) + md["uy"] * np.float32(r_vp)).astype(np.int32)
            amps = (md["rim"] * np.float32((36.0 + 108.0 * gain * min(mound_camp + 0.25, 1.2)) * density_f)).astype(np.float32)
            _stamp_additive_sprites(cell_buf, px, py, md["sh"], md["ai"], amps, bank["md_gfp"], bank["md_half"], use_max=True)

        signal = wave_sig + cell_buf * np.clip(np.float32(0.88) + np.float32(0.20) * fine, np.float32(0.58), np.float32(1.38))
        in_focus = fast_blur(signal, max(0.50, 0.46 * np.sqrt(scale)))
        halo_near = fast_blur(signal, max(2.0, 2.8 * scale))

        bg = (np.float32(self.CAMP_BG) + coarse * np.float32(0.45) + fine * np.float32(0.26)).astype(np.float32)
        img = bg + in_focus * np.float32(0.86) + halo_near * np.float32(0.22)
        img *= self._vignette(h, w, 0.11)
        img = _soft_compress(img, knee=196.0, ceiling=248.0)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)
