"""Photorealistic 96-well microplate showcase images for the plate_reader backend.

Renders pure optical overhead photographs of ANSI/SLAS (SBS) 96-well microplates
directly from live ``PlateReaderSim`` readings — zero text, zero labels, zero
synthetic annotations:
  1. MTT formazan viability assay (royal violet-purple → orchid → clear on backlit clear plate)
  2. TMB/HRP ELISA assay (golden-amber → sunshine yellow → clear on backlit clear plate)
  3. Coomassie Bradford protein assay (royal cobalt-blue ↔ slate ↔ warm amber-brown on clear plate)
  4. Black-walled optical-bottom fluorescence/luminescence plate (glowing emerald-cyan wells + bloom)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope._showcase_utils import snap_channel

# Standard ANSI/SLAS 1-2004 (SBS) 96-well microplate proportions mapped into 512x512:
# Footprint 127.76 mm x 85.48 mm (1.4946:1), square 9.0 mm well pitch.
_SIZE = 512
_CX = 256.0
_CY = 256.0
_PLATE_W = 472.0
_PLATE_H = 316.0
_PITCH = 33.25
_R_INNER = 12.25
_R_WALL = 13.85
_R_COLLAR = 15.20

# Cached static geometry fields (shared across all renders at 512x512)
_GEOM_CACHE: dict[str, object] | None = None


def _smax(a: np.ndarray, b: np.ndarray, k: float = 2.0) -> np.ndarray:
    """Smooth maximum for molded plastic fillets at chamfer corners."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return a * (1.0 - h) + b * h + k * h * (1.0 - h)


def _chamfered_box_sdf(
    X: np.ndarray,
    Y: np.ndarray,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    rc: float,
    chamfer: float,
) -> np.ndarray:
    """Signed distance to a rounded rectangle with a 45-degree A1 (top-left) chamfer."""
    dx = np.abs(X - cx) - (hx - rc)
    dy = np.abs(Y - cy) - (hy - rc)
    sd_box = (
        np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        + np.minimum(np.maximum(dx, dy), 0.0)
        - rc
    )
    x0 = cx - hx
    y0 = cy - hy
    sd_ch = ((x0 + y0 + chamfer) - (X + Y)) * 0.70710678
    return _smax(sd_box, sd_ch, k=2.0)


def _get_plate_geometry() -> dict[str, object]:
    """Precompute static 512x512 SBS microplate SDFs, ribs, dimples, and well coords."""
    global _GEOM_CACHE
    if _GEOM_CACHE is not None:
        return _GEOM_CACHE

    coords = np.arange(_SIZE, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords)

    hx = _PLATE_W * 0.5
    hy = _PLATE_H * 0.5
    x0, x1 = _CX - hx, _CX + hx
    y0, y1 = _CY - hy, _CY + hy

    # Outer molded skirt & inner recessed deck flange (both with A1 top-left chamfer)
    sd_outer = _chamfered_box_sdf(X, Y, _CX, _CY, hx, hy, rc=7.0, chamfer=14.0)
    sd_inner = _chamfered_box_sdf(X, Y, _CX, _CY, hx - 8.5, hy - 8.5, rc=4.0, chamfer=22.0)
    sd_shadow = _chamfered_box_sdf(
        X - 1.4, Y - 2.0, _CX, _CY, hx, hy, rc=7.0, chamfer=14.0
    )

    def _grad_light(sd: np.ndarray) -> np.ndarray:
        gy, gx = np.gradient(sd)
        mag = np.hypot(gx, gy) + 1e-5
        return (-gx * 0.65 - gy * 0.76) / mag

    outer_light = _grad_light(sd_outer)
    inner_light = _grad_light(sd_inner)

    # Molded structural ribs spanning the 8.5 px perimeter skirt channel
    in_channel = (sd_outer <= -0.5) & (sd_inner >= 0.5)
    rib_field = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    rib_edge = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    rib_w = 2.3
    for rx in (x0 + 104.0, _CX, x1 - 104.0):
        d = np.abs(X - rx)
        m = in_channel & ((Y < y0 + 10.5) | (Y > y1 - 10.5))
        rib_field = np.maximum(rib_field, np.where(m, np.clip(1.0 - d / rib_w, 0.0, 1.0), 0.0))
        rib_edge = np.maximum(
            rib_edge, np.where(m, np.exp(-((d - rib_w * 0.9) / 0.65) ** 2), 0.0)
        )
    for ry in (y0 + 70.0, y1 - 70.0):
        d = np.abs(Y - ry)
        m = in_channel & ((X < x0 + 10.5) | (X > x1 - 10.5))
        rib_field = np.maximum(rib_field, np.where(m, np.clip(1.0 - d / rib_w, 0.0, 1.0), 0.0))
        rib_edge = np.maximum(
            rib_edge, np.where(m, np.exp(-((d - rib_w * 0.9) / 0.65) ** 2), 0.0)
        )

    # Subtle interstitial mold ejector/spacer dimples between every 2x2 well group
    dimple_ring = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    dimple_fill = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    for r in range(7):
        dy_c = _CY + (r - 3.0) * _PITCH
        iy0 = max(0, int(dy_c - 8))
        iy1 = min(_SIZE, int(dy_c + 9))
        for c in range(11):
            dx_c = _CX + (c - 5.0) * _PITCH
            ix0 = max(0, int(dx_c - 8))
            ix1 = min(_SIZE, int(dx_c + 9))
            rr = np.hypot(X[iy0:iy1, ix0:ix1] - dx_c, Y[iy0:iy1, ix0:ix1] - dy_c)
            dimple_ring[iy0:iy1, ix0:ix1] = np.maximum(
                dimple_ring[iy0:iy1, ix0:ix1],
                np.exp(-((rr - 4.3) / 0.75) ** 2),
            )
            dimple_fill[iy0:iy1, ix0:ix1] = np.maximum(
                dimple_fill[iy0:iy1, ix0:ix1],
                np.clip((4.3 - rr) / 1.1, 0.0, 1.0),
            )

    rn2 = ((X - _CX) / 360.0) ** 2 + ((Y - _CY) / 360.0) ** 2
    well_cx = np.array([_CX + (c - 5.5) * _PITCH for c in range(12)], dtype=np.float32)
    well_cy = np.array([_CY + (r - 3.5) * _PITCH for r in range(8)], dtype=np.float32)

    _GEOM_CACHE = {
        "X": X,
        "Y": Y,
        "sd_outer": sd_outer,
        "sd_inner": sd_inner,
        "sd_shadow": sd_shadow,
        "outer_light": outer_light,
        "inner_light": inner_light,
        "rib_field": rib_field,
        "rib_edge": rib_edge,
        "dimple_ring": dimple_ring,
        "dimple_fill": dimple_fill,
        "rn2": rn2,
        "well_cx": well_cx,
        "well_cy": well_cy,
    }
    return _GEOM_CACHE


def _render_clear_plate(
    well_data: np.ndarray,
    assay_style: str = "viability",
    seed: int = 0,
) -> np.ndarray:
    """Render a backlit translucent clear polystyrene 96-well microplate.

    Uses physically based Beer-Lambert spectral attenuation, true concave
    aqueous meniscus optics, fine refractive polystyrene well walls, subtle
    camera radial parallax, and high-key studio lightbox illumination.
    """
    g = _get_plate_geometry()
    X = g["X"]
    Y = g["Y"]
    sd_outer = g["sd_outer"]
    sd_inner = g["sd_inner"]
    sd_shadow = g["sd_shadow"]
    outer_light = g["outer_light"]
    inner_light = g["inner_light"]
    rib_field = g["rib_field"]
    rib_edge = g["rib_edge"]
    dimple_ring = g["dimple_ring"]
    dimple_fill = g["dimple_fill"]
    rn2 = g["rn2"]
    well_cx = g["well_cx"]
    well_cy = g["well_cy"]

    # 1. High-key diffused white laboratory light-box background
    bg_lum = 1.0 - 0.048 * rn2
    dir_grad = 1.0 - 0.012 * ((X - _CX) / 256.0 + (Y - _CY) / 256.0)
    base_rgb = np.array([245.0, 246.5, 249.0], dtype=np.float32)
    img = (bg_lum * dir_grad)[..., None] * base_rgb[None, None, :]

    # 2. Delicate contact shadow around outer plate skirt on the light-box
    outside = np.clip(sd_outer, 0.0, None)
    shadow = np.exp(-np.clip(sd_shadow, 0.0, None) / 3.2) * np.clip(outside / 1.1, 0.0, 1.0)
    img *= (1.0 - 0.085 * shadow)[..., None]

    # 3. Crystal-clear polystyrene deck transmission (very subtle cool tint)
    plate_mask = np.clip(0.5 - sd_outer, 0.0, 1.0)
    deck_mask = np.clip(0.5 - sd_inner, 0.0, 1.0)
    ps_atten = 1.0 - 0.028 * plate_mask - 0.015 * (plate_mask - deck_mask)
    img[:, :, 0] *= ps_atten * (1.0 - 0.005 * plate_mask)
    img[:, :, 1] *= ps_atten * (1.0 - 0.002 * plate_mask)
    img[:, :, 2] *= ps_atten

    # 4. Crisp fine refractive double lines along outer skirt & A1 chamfer flange
    outer_dark = np.exp(-((sd_outer + 0.65) / 0.72) ** 2)
    outer_inner_edge = np.exp(-((sd_outer + 2.4) / 0.65) ** 2)
    outer_bright = np.exp(-((sd_outer + 1.55) / 0.62) ** 2)

    inner_dark = np.exp(-((sd_inner + 0.45) / 0.72) ** 2)
    inner_bright = np.exp(-((sd_inner + 1.7) / 0.65) ** 2)
    inner_outer_edge = np.exp(-((sd_inner - 0.95) / 0.62) ** 2)

    refract_mul = (
        1.0
        - 0.18 * outer_dark
        - 0.095 * outer_inner_edge
        - 0.16 * inner_dark
        - 0.075 * inner_outer_edge
        - 0.095 * rib_edge
        - 0.018 * rib_field
        - 0.024 * dimple_ring * deck_mask
        - 0.009 * dimple_fill * deck_mask
    )
    img *= refract_mul[..., None]

    spec_add = (
        11.0 * outer_bright * (0.65 + 0.35 * outer_light)
        + 9.5 * inner_bright * (0.65 + 0.35 * inner_light)
        + 5.0 * rib_field
    )
    img += spec_add[..., None]

    # 5. Convert well_data (uint16 OD*10000 or float OD) to effective visual OD
    arr = well_data.astype(np.float32)
    od_grid = arr / 10000.0 if arr.max() > 50.0 else arr

    # Optical Beer-Lambert extinction vectors (natural-log basis) + baseline offset
    # Baseline offset accounts for clear plastic/media blank OD so blank wells
    # read as crystal-clear water (for MTT/ELISA) or pure reagent (for Bradford).
    if assay_style == "elisa":
        # Luminous acid-stopped TMB/HRP: crystal-clear -> pale straw -> sunshine yellow -> golden amber
        k_rgb = np.array([0.030, 0.175, 1.72], dtype=np.float32)
        od_base = 0.045
        od_scale = 1.02
    elif assay_style == "bradford":
        # Coomassie Brilliant Blue G-250 metachromatic shift (warm amber-brown <-> royal cobalt blue)
        k_unbound = np.array([0.21, 0.52, 0.96], dtype=np.float32)
        k_bound = np.array([1.72, 0.78, 0.10], dtype=np.float32)
        od_base = 0.0
        od_scale = 1.0
    else:
        # MTT formazan: crystal-clear -> pale lavender -> vivid orchid -> deep royal violet-purple
        k_rgb = np.array([0.60, 1.48, 0.25], dtype=np.float32)
        od_base = 0.070
        od_scale = 1.18

    # 6. Render each of the 96 wells with tight local ROI slicing
    half_roi = 21
    for r in range(8):
        cy = float(well_cy[r])
        iy0 = max(0, int(cy) - half_roi)
        iy1 = min(_SIZE, int(cy) + half_roi + 1)
        for c in range(12):
            cx = float(well_cx[c])
            ix0 = max(0, int(cx) - half_roi)
            ix1 = min(_SIZE, int(cx) + half_roi + 1)

            rx = X[iy0:iy1, ix0:ix1] - cx
            ry = Y[iy0:iy1, ix0:ix1] - cy
            r_top = np.hypot(rx, ry)

            # Subtle camera radial lens parallax (well bottom shifts slightly toward center)
            px_s = -0.0085 * (cx - _CX)
            py_s = -0.0085 * (cy - _CY)
            bx = rx - px_s
            by = ry - py_s
            r_bot = np.hypot(bx, by)

            # Studio overhead light direction (-0.65, -0.76)
            cos_top = (-0.65 * rx - 0.76 * ry) / (r_top + 1e-4)
            cos_bot = (-0.65 * bx - 0.76 * by) / (r_bot + 1e-4)

            roi = img[iy0:iy1, ix0:ix1]
            bg_roi = roi.copy()

            # Concave aqueous meniscus path length inside well
            u = r_bot / _R_INNER
            u_clamped = np.clip(u, 0.0, 1.0)
            meniscus_climb = np.clip((u_clamped - 0.62) / 0.38, 0.0, 1.0)
            # Flat bright pool at center (0.85), curving up smoothly at wall (1.36)
            path = 0.85 + 0.11 * (u_clamped ** 2) + 0.40 * (meniscus_climb ** 2.0)

            od = max(0.0, float(od_grid[r, c]))
            if assay_style == "bradford":
                f_bound = float(np.clip((od - 0.12) / 1.45, 0.0, 1.0))
                k_mix = (1.0 - f_bound) * k_unbound + f_bound * k_bound
                c_dye = 0.86 + 0.56 * f_bound
                trans = np.exp(-c_dye * path[..., None] * k_mix[None, None, :])
            else:
                od_eff = max(0.0, od - od_base) * od_scale
                trans = np.exp(-od_eff * path[..., None] * k_rgb[None, None, :])

            # TRUE CONCAVE liquid optics (brightest on opposite side of concave curvature!)
            concave_grad = 1.02 - 0.040 * cos_bot * (u_clamped ** 1.3) - 0.03 * (u_clamped ** 2)
            # Fine dark total-internal-reflection meniscus edge at wall contact (u ~ 0.91)
            men_dark = np.exp(-((u_clamped - 0.91) / 0.062) ** 2)
            # Delicate thin translucent inner meniscus inflection ring (u ~ 0.79)
            men_ring = np.exp(-((u_clamped - 0.79) / 0.052) ** 2)
            # Concave specular catchlight sits on lower-right (-cos_bot) and upper-left crescent
            men_spec_dir = 0.40 + 0.60 * np.clip(-cos_bot, 0.0, 1.0) ** 1.5

            liq = bg_roi * trans * (concave_grad * (1.0 - 0.19 * men_dark))[..., None]
            # Subtle Fresnel reflection on concave meniscus ring (keeps dye color rich, not plastic!)
            spec_f = np.clip(0.15 * men_ring * men_spec_dir, 0.0, 0.30)
            liq = liq * (1.0 - spec_f[..., None]) + 252.0 * spec_f[..., None]

            m_liq = np.clip((_R_INNER + 0.30 - r_bot) / 0.85, 0.0, 1.0) * np.clip(
                (_R_INNER + 0.80 - r_top) / 0.95, 0.0, 1.0
            )
            roi[:] = roi * (1.0 - m_liq[..., None]) + liq * m_liq[..., None]

            # Parallax inner cylindrical wall tinted crescent on outer wells
            m_crescent = (
                np.clip((_R_INNER + 0.45 - r_top) / 0.85, 0.0, 1.0)
                * np.clip((r_bot - (_R_INNER - 0.35)) / 0.85, 0.0, 1.0)
            )
            if np.any(m_crescent > 0.01):
                wall_tint = bg_roi * (0.62 + 0.38 * trans) * 0.84
                roi[:] = roi * (1.0 - m_crescent[..., None]) + wall_tint * m_crescent[..., None]

            # Delicate jewel-like concentric refractive rings of clear cylindrical polystyrene wall
            ring_outer = np.exp(-((r_top - _R_COLLAR) / 0.62) ** 2)
            ring_mid = np.exp(-((r_top - _R_WALL) / 0.68) ** 2)
            ring_inner = np.exp(-((r_top - (_R_INNER + 0.25)) / 0.58) ** 2)

            # Modulate wall refraction by light angle so clear rims look optically alive
            wall_mul = (
                1.0
                - 0.16 * ring_outer * (0.85 - 0.30 * cos_top)
                - 0.26 * ring_inner * (0.90 - 0.25 * cos_top)
            )
            roi *= wall_mul[..., None]

            lip_spec = (10.0 + 13.0 * np.clip(cos_top, 0.0, 1.0) ** 1.6) * ring_mid
            roi += lip_spec[..., None]

    # 7. Subtle optical camera sensor grain
    rng = np.random.default_rng(seed + 7100)
    img += rng.normal(0.0, 0.95, img.shape).astype(np.float32)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _render_black_fluorescence_plate(
    well_data: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """Render a matte black-walled 96-well optical-bottom fluorescence/luminescence plate.

    Features matte charcoal-black molded SBS deck with chamfered A1 corner,
    subtle rim catchlights, richly saturated luminous emerald-cyan wells with
    crisp concave meniscus TIR rings, inner cylindrical wall glow, and
    saturated emerald optical bloom onto adjacent black plastic ridges.
    """
    g = _get_plate_geometry()
    X = g["X"]
    Y = g["Y"]
    sd_outer = g["sd_outer"]
    sd_inner = g["sd_inner"]
    sd_shadow = g["sd_shadow"]
    outer_light = g["outer_light"]
    inner_light = g["inner_light"]
    rib_field = g["rib_field"]
    rib_edge = g["rib_edge"]
    dimple_ring = g["dimple_ring"]
    rn2 = g["rn2"]
    well_cx = g["well_cx"]
    well_cy = g["well_cy"]

    # 1. Deep matte-black optical imager stage
    stage = (6.5 - 2.5 * rn2)[..., None] * np.array([0.92, 0.97, 1.0], dtype=np.float32)
    img = stage.astype(np.float32)

    # 2. Matte charcoal-black molded polystyrene SBS plate body
    plate_mask = np.clip(0.5 - sd_outer, 0.0, 1.0)
    deck_mask = np.clip(0.5 - sd_inner, 0.0, 1.0)

    dir_sheen = 1.0 - 0.14 * ((X - _CX) / 256.0 + (Y - _CY) / 256.0)
    deck_rgb = (20.0 * dir_sheen)[..., None] * np.array([0.94, 0.98, 1.02], dtype=np.float32)
    channel_rgb = (15.5 * dir_sheen)[..., None] * np.array([0.94, 0.98, 1.02], dtype=np.float32)

    plate_surface = deck_rgb * deck_mask[..., None] + channel_rgb * (1.0 - deck_mask[..., None])
    img = img * (1.0 - plate_mask[..., None]) + plate_surface * plate_mask[..., None]

    # Soft contact shadow around outer skirt
    outside = np.clip(sd_outer, 0.0, None)
    shadow = np.exp(-np.clip(sd_shadow, 0.0, None) / 3.8) * np.clip(outside / 1.0, 0.0, 1.0)
    img *= (1.0 - 0.50 * shadow)[..., None]

    # 3. Bevelled skirt ridges & A1 chamfer specular catchlights
    outer_groove = np.exp(-((sd_outer + 0.45) / 0.78) ** 2)
    outer_ridge = np.exp(-((sd_outer + 1.85) / 0.78) ** 2)
    inner_groove = np.exp(-((sd_inner - 0.60) / 0.78) ** 2)
    inner_ridge = np.exp(-((sd_inner + 1.00) / 0.78) ** 2)

    img -= (9.5 * outer_groove + 8.5 * inner_groove + 3.5 * rib_edge)[..., None]
    ridge_hi = (
        outer_ridge * (10.0 + 16.0 * np.clip(outer_light, -0.3, 1.0))
        + inner_ridge * (8.5 + 13.5 * np.clip(inner_light, -0.3, 1.0))
        + 4.5 * rib_field
        - 1.8 * dimple_ring * deck_mask
    )
    img += ridge_hi[..., None] * np.array([0.93, 0.98, 1.03], dtype=np.float32)

    # 4. Normalize fluorescence/luminescence signal smoothly to [0, 1.0]
    arr = well_data.astype(np.float32)
    lo = float(np.percentile(arr, 3))
    hi = float(np.percentile(arr, 99.5))
    span = max(hi - lo, 1.0)
    sig_norm = np.clip((arr - lo * 0.90) / span, 0.0, 1.05)

    # Separate saturated emission buffer for crisp colored optical bloom
    emit_buf = np.zeros((_SIZE, _SIZE, 3), dtype=np.float32)

    # 5. Render each of the 96 black-walled optical-bottom wells
    half_roi = 21
    for r in range(8):
        cy = float(well_cy[r])
        iy0 = max(0, int(cy) - half_roi)
        iy1 = min(_SIZE, int(cy) + half_roi + 1)
        for c in range(12):
            cx = float(well_cx[c])
            ix0 = max(0, int(cx) - half_roi)
            ix1 = min(_SIZE, int(cx) + half_roi + 1)

            rx = X[iy0:iy1, ix0:ix1] - cx
            ry = Y[iy0:iy1, ix0:ix1] - cy
            r_top = np.hypot(rx, ry)

            px_s = -0.0085 * (cx - _CX)
            py_s = -0.0085 * (cy - _CY)
            bx = rx - px_s
            by = ry - py_s
            r_bot = np.hypot(bx, by)

            cos_top = (-0.65 * rx - 0.76 * ry) / (r_top + 1e-4)
            cos_bot = (-0.65 * bx - 0.76 * by) / (r_bot + 1e-4)

            roi = img[iy0:iy1, ix0:ix1]
            eroi = emit_buf[iy0:iy1, ix0:ix1]

            # Deep matte-black cylindrical well cup
            m_aperture = np.clip((_R_INNER + 0.60 - r_top) / 0.95, 0.0, 1.0)
            dark_cup = np.array([5.5, 7.0, 8.0], dtype=np.float32)
            roi[:] = roi * (1.0 - m_aperture[..., None]) + dark_cup * m_aperture[..., None]

            # Crisp bevelled matte-black top collar with fine directional catchlight
            ring_outer = np.exp(-((r_top - _R_COLLAR) / 0.72) ** 2)
            ring_lip = np.exp(-((r_top - _R_WALL) / 0.72) ** 2)
            ring_inner = np.exp(-((r_top - (_R_INNER + 0.30)) / 0.65) ** 2)

            roi -= (9.0 * ring_outer + 6.5 * ring_inner)[..., None]
            lip_val = (6.5 + 19.0 * np.clip(cos_top, 0.0, 1.0) ** 1.7) * ring_lip
            roi += lip_val[..., None] * np.array([0.92, 0.97, 1.02], dtype=np.float32)

            # Well liquid geometry & subtle dark-well meniscus contour
            u = r_bot / _R_INNER
            u_clamped = np.clip(u, 0.0, 1.0)
            m_liq = np.clip((_R_INNER + 0.20 - r_bot) / 0.85, 0.0, 1.0) * m_aperture

            dark_men = np.exp(-((u_clamped - 0.79) / 0.068) ** 2) * (
                0.35 + 0.65 * np.clip(-cos_bot, 0.0, 1.0)
            )
            roi += (m_liq * dark_men * 8.5)[..., None] * np.array([0.70, 0.95, 0.92], dtype=np.float32)

            # Richly saturated luminous emerald-cyan fluorescence emission (never blown out!)
            s = float(sig_norm[r, c])
            if s > 0.005:
                # Realistic optical-bottom well emission profile (matches real fluorescence imagers):
                #  - Crisp bright curved meniscus TIR ring at u ~ 0.81
                #  - Thin dark optical refraction trough right outside meniscus (u ~ 0.92)
                #  - Luminous slightly concave-shaded liquid pool in center (u < 0.70)
                men_tir = np.exp(-((u_clamped - 0.80) / 0.068) ** 2)
                men_trough = np.exp(-((u_clamped - 0.93) / 0.055) ** 2)
                core_pool = (
                    0.82
                    + 0.10 * (1.0 - 0.30 * (u_clamped ** 2))
                    - 0.05 * cos_bot * u_clamped
                )
                spatial = (
                    core_pool * (1.0 - 0.38 * men_trough)
                    + 0.36 * men_tir * (0.65 + 0.35 * np.clip(-cos_bot, -0.2, 1.0))
                )

                # Rich emerald-green to aqua-cyan emission curve (keeps vivid jewel color even at max!)
                s_loc = np.clip(s * spatial, 0.0, 1.35)
                # Subtle mint highlight only at peak meniscus TIR ring; red stays low so wells never bleach white
                em_r = 255.0 * (0.025 * s_loc + 0.24 * (np.clip(s_loc, 0.0, 1.3) ** 2.6))
                em_g = 255.0 * (0.86 * (s_loc ** 0.78) + 0.08 * (s_loc ** 1.8))
                em_b = 255.0 * (0.58 * (s_loc ** 0.86) + 0.14 * (s_loc ** 2.1))

                em_rgb = np.stack([em_r, em_g, em_b], axis=-1) * m_liq[..., None]
                roi += em_rgb

                # Saturated green-cyan component into bloom buffer (no milky gray fog!)
                bloom_rgb = np.stack([em_r * 0.35, em_g * 0.95, em_b * 0.80], axis=-1) * m_liq[..., None]
                eroi += bloom_rgb

                # Cylindrical matte-black inner wall emerald reflection (parallax crescent)
                m_crescent = m_aperture * np.clip((r_bot - (_R_INNER - 0.45)) / 0.95, 0.0, 1.0)
                wall_glow = np.array([
                    255.0 * (0.015 * s + 0.06 * (s ** 2.4)),
                    255.0 * (0.42 * (s ** 0.85)),
                    255.0 * (0.30 * (s ** 0.92)),
                ], dtype=np.float32)
                roi += m_crescent[..., None] * wall_glow[None, None, :]

                # Colored catchlight along the well's own bevelled black rim
                roi += (ring_lip * 0.26)[..., None] * wall_glow[None, None, :]

    # 6. Crisp saturated emerald optical bloom onto adjacent black ridges & walls
    bloom_tight = cv2.GaussianBlur(emit_buf, (0, 0), sigmaX=2.8)
    bloom_wide = cv2.GaussianBlur(emit_buf, (0, 0), sigmaX=9.0)
    # Weight bloom slightly stronger on raised bevel ridges (realistic surface reflection)
    img += 0.20 * bloom_tight + 0.065 * bloom_wide

    # Gentle highlight rolloff preserving deep emerald-cyan saturation
    img = 255.0 * (1.0 - np.exp(-np.clip(img, 0.0, None) / 260.0)) / (1.0 - np.exp(-255.0 / 260.0))

    # 7. Subtle sCMOS imager read noise
    rng = np.random.default_rng(seed + 7200)
    img += rng.normal(0.0, 1.15, img.shape).astype(np.float32)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _plate_to_512(
    well_data: np.ndarray,
    cmap_name: str = "viability",
    seed: int = 0,
) -> np.ndarray:
    """Render an 8x12 well grid as a photorealistic 512x512 RGB microplate photograph.

    Parameters
    ----------
    well_data : np.ndarray
        8x12 plate reader detector array (OD*10000 or RLU/RFU).
    cmap_name : str
        Assay visual preset: ``'viability'`` (MTT purple), ``'elisa'`` (TMB yellow),
        ``'bradford'`` (Coomassie blue/brown), or ``'fluorescence'`` / ``'kinase'``
        (black-walled plate with glowing emerald-cyan wells). Any legacy matplotlib
        name defaults to ``'viability'``.
    seed : int
        Random seed for subtle optical sensor grain.
    """
    style = str(cmap_name).lower()
    if style in ("fluorescence", "luminescence", "kinase", "black"):
        return _render_black_fluorescence_plate(well_data, seed=seed)
    if style not in ("viability", "elisa", "bradford"):
        style = "viability"
    return _render_clear_plate(well_data, assay_style=style, seed=seed)


def create_showcase_images(seed: int = 0) -> list[np.ndarray]:
    """Return 4 photorealistic 512x512 RGB overhead photographs of 96-well microplates.

    Pure optical imagery with zero text or synthetic overlays:
      1. MTT viability assay (royal purple → orchid → clear, backlit clear SBS plate)
      2. TMB/HRP ELISA assay (golden-amber → yellow → clear, backlit clear SBS plate)
      3. Coomassie Bradford protein assay (royal cobalt blue ↔ warm amber-brown, clear plate)
      4. Fluorescence/luminescence assay (black-walled plate, glowing emerald-cyan wells + bloom)
    """
    from virtual_microscope.backends.plate_reader import create_sim

    # 1 — MTT viability assay on backlit clear polystyrene 96-well plate
    sim_v = create_sim(assay_type="viability", seed=seed)
    v1 = snap_channel(sim_v, mode=0, exposure=50.0, intensity=1.0)
    img1 = _plate_to_512(v1, cmap_name="viability", seed=seed)

    # 2 — TMB/HRP ELISA assay on backlit clear polystyrene 96-well plate
    sim_e = create_sim(assay_type="elisa", seed=seed + 1)
    e1 = snap_channel(sim_e, mode=0, exposure=50.0, intensity=1.0)
    img2 = _plate_to_512(e1, cmap_name="elisa", seed=seed + 1)

    # 3 — Coomassie Bradford protein assay on backlit clear polystyrene 96-well plate
    sim_b = create_sim(assay_type="bradford", seed=seed + 2)
    b1 = snap_channel(sim_b, mode=0, exposure=50.0, intensity=1.0)
    img3 = _plate_to_512(b1, cmap_name="bradford", seed=seed + 2)

    # 4 — Black-walled optical-bottom fluorescence/luminescence microplate
    # Use fluorogenic kinase preset for rich, unsaturated dynamic range across all 8 dilutions
    sim_f = create_sim(assay_type="kinase", seed=seed + 3)
    f1 = snap_channel(sim_f, mode=0, exposure=50.0, intensity=1.0)
    img4 = _plate_to_512(f1, cmap_name="fluorescence", seed=seed + 3)

    del sim_v, sim_e, sim_b, sim_f
    return [img1, img2, img3, img4]
