"""Photorealistic 96-well microplate showcase images for the plate_reader backend.

Renders pure optical overhead photographs of ANSI/SLAS (SBS) 96-well microplates
directly from live ``PlateReaderSim`` readings — zero text, zero labels, zero
synthetic annotations:
  1. MTT formazan viability assay (translucent amethyst-violet → orchid → clear)
  2. TMB/HRP ELISA assay (luminous golden-amber → sunshine yellow → clear)
  3. Coomassie Bradford protein assay (translucent cobalt-blue ↔ slate ↔ warm amber)
  4. Black-walled optical-bottom fluorescence/luminescence plate (glowing emerald-cyan)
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
_PLATE_W = 474.0
_PLATE_H = 318.0
_PITCH = 33.40
_R_INNER = 11.20    # Inner liquid well aperture (leaves crisp visible 3D plastic wall thickness)
_R_WALL = 13.70     # Polystyrene cylindrical rim crest
_R_COLLAR = 15.65   # Outer molded cylindrical well base

# Cached static geometry & precomputed 96-well ROI optical fields (512x512)
_GEOM_CACHE: dict[str, object] | None = None

# Live sCMOS camera noise RNG (advances per frame when noise_seed is None)
_LIVE_CAM_RNG = np.random.default_rng(20261216)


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
    return _smax(sd_box, sd_ch, k=1.8)


def _get_plate_geometry() -> dict[str, object]:
    """Precompute static 512x512 SBS microplate base images, ribs, dimples, and 96 well ROIs."""
    global _GEOM_CACHE
    if _GEOM_CACHE is not None:
        return _GEOM_CACHE

    coords = np.arange(_SIZE, dtype=np.float32)
    X, Y = np.meshgrid(coords, coords)

    hx = _PLATE_W * 0.5
    hy = _PLATE_H * 0.5
    x0, x1 = _CX - hx, _CX + hx
    y0, y1 = _CY - hy, _CY + hy

    # Outer molded skirt, stepped flange, & inner recessed well deck (all with A1 chamfer)
    sd_outer = _chamfered_box_sdf(X, Y, _CX, _CY, hx, hy, rc=7.5, chamfer=16.0)
    sd_step = _chamfered_box_sdf(X, Y, _CX, _CY, hx - 3.6, hy - 3.6, rc=6.0, chamfer=18.5)
    sd_inner = _chamfered_box_sdf(X, Y, _CX, _CY, hx - 9.2, hy - 9.2, rc=4.2, chamfer=23.5)
    sd_shadow = _chamfered_box_sdf(
        X - 1.6, Y - 2.2, _CX, _CY, hx, hy, rc=7.5, chamfer=16.0
    )

    def _grad_light(sd: np.ndarray) -> np.ndarray:
        gy, gx = np.gradient(sd)
        mag = np.hypot(gx, gy) + 1e-5
        return (-gx * 0.64 - gy * 0.77) / mag

    outer_light = _grad_light(sd_outer)
    inner_light = _grad_light(sd_inner)

    # Molded structural reinforcing ribs spanning the perimeter skirt channel
    in_channel = (sd_outer <= -0.6) & (sd_inner >= 0.4)
    rib_field = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    rib_edge = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    rib_w = 2.6
    # Top/bottom longitudinal skirt ribs (matching real Corning/Greiner 96-well plates)
    for rx in (x0 + 95.0, _CX, x1 - 95.0):
        d = np.abs(X - rx)
        m = in_channel & ((Y < y0 + 13.0) | (Y > y1 - 13.0))
        rib_field = np.maximum(rib_field, np.where(m, np.clip(1.0 - d / rib_w, 0.0, 1.0), 0.0))
        rib_edge = np.maximum(
            rib_edge, np.where(m, np.exp(-((d - rib_w * 0.88) / 0.65) ** 2), 0.0)
        )
    # Left/right end skirt ribs spanning the perimeter skirt channel cleanly
    for ry in (y0 + 64.0, y1 - 64.0):
        d = np.abs(Y - ry)
        m_rib = in_channel & ((X < x0 + 13.0) | (X > x1 - 13.0))
        rib_field = np.maximum(rib_field, np.where(m_rib, np.clip(1.0 - d / rib_w, 0.0, 1.0), 0.0))
        rib_edge = np.maximum(
            rib_edge, np.where(m_rib, np.exp(-((d - rib_w * 0.88) / 0.65) ** 2), 0.0)
        )

    well_cx = np.array([_CX + (c - 5.5) * _PITCH for c in range(12)], dtype=np.float32)
    well_cy = np.array([_CY + (r - 3.5) * _PITCH for r in range(8)], dtype=np.float32)

    # Mask strictly outside all 96 well collars so interstitial features never bleed into clear wells
    outside_wells = np.ones((_SIZE, _SIZE), dtype=np.float32)
    for r in range(8):
        cy_w = float(well_cy[r])
        iy0 = max(0, int(cy_w - _R_COLLAR - 2))
        iy1 = min(_SIZE, int(cy_w + _R_COLLAR + 3))
        for c in range(12):
            cx_w = float(well_cx[c])
            ix0 = max(0, int(cx_w - _R_COLLAR - 2))
            ix1 = min(_SIZE, int(cx_w + _R_COLLAR + 3))
            rr_w = np.hypot(X[iy0:iy1, ix0:ix1] - cx_w, Y[iy0:iy1, ix0:ix1] - cy_w)
            outside_wells[iy0:iy1, ix0:ix1] = np.minimum(
                outside_wells[iy0:iy1, ix0:ix1],
                np.clip((rr_w - (_R_COLLAR - 0.3)) / 1.0, 0.0, 1.0),
            )

    # Molded interstitial circular ejector/spacer dimples between every 2x2 well group
    dimple_ring = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    dimple_hi = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    dimple_fill = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    for r in range(7):
        dy_c = _CY + (r - 3.0) * _PITCH
        iy0 = max(0, int(dy_c - 9))
        iy1 = min(_SIZE, int(dy_c + 10))
        for c in range(11):
            dx_c = _CX + (c - 5.0) * _PITCH
            ix0 = max(0, int(dx_c - 9))
            ix1 = min(_SIZE, int(dx_c + 10))
            rx_d = X[iy0:iy1, ix0:ix1] - dx_c
            ry_d = Y[iy0:iy1, ix0:ix1] - dy_c
            rr = np.hypot(rx_d, ry_d)
            cos_d = (-0.64 * rx_d - 0.77 * ry_d) / (rr + 1e-4)
            ring = np.exp(-((rr - 4.1) / 0.75) ** 2)
            dimple_ring[iy0:iy1, ix0:ix1] = np.maximum(dimple_ring[iy0:iy1, ix0:ix1], ring)
            dimple_hi[iy0:iy1, ix0:ix1] = np.maximum(
                dimple_hi[iy0:iy1, ix0:ix1],
                np.exp(-((rr - 3.4) / 0.68) ** 2) * np.clip(0.35 + 0.65 * cos_d, 0.0, 1.0),
            )
            dimple_fill[iy0:iy1, ix0:ix1] = np.maximum(
                dimple_fill[iy0:iy1, ix0:ix1],
                np.clip((3.9 - rr) / 1.1, 0.0, 1.0),
            )
    dimple_ring *= outside_wells
    dimple_hi *= outside_wells
    dimple_fill *= outside_wells

    # Subtle molded inter-well connecting plastic bridges ONLY in gaps between adjacent collars
    web_field = np.zeros((_SIZE, _SIZE), dtype=np.float32)
    for r in range(8):
        cy_w = float(well_cy[r])
        d_row = np.abs(Y - cy_w)
        in_x = (X >= well_cx[0] + _R_COLLAR) & (X <= well_cx[-1] - _R_COLLAR)
        web_field = np.maximum(web_field, np.where(in_x, np.exp(-((d_row - 1.5) / 0.68) ** 2), 0.0))
    for c in range(12):
        cx_w = float(well_cx[c])
        d_col = np.abs(X - cx_w)
        in_y = (Y >= well_cy[0] + _R_COLLAR) & (Y <= well_cy[-1] - _R_COLLAR)
        web_field = np.maximum(web_field, np.where(in_y, np.exp(-((d_col - 1.5) / 0.68) ** 2), 0.0))
    web_field *= outside_wells

    # Subtle frosted-polystyrene surface micro-texture (fixed molded deck grain)
    tex_rng = np.random.default_rng(1987042)
    low_t = cv2.resize(
        tex_rng.normal(0.0, 1.0, (16, 16)).astype(np.float32),
        (_SIZE, _SIZE), interpolation=cv2.INTER_CUBIC,
    )
    fine_t = cv2.GaussianBlur(
        tex_rng.normal(0.0, 1.0, (_SIZE, _SIZE)).astype(np.float32), (0, 0), 0.85
    )
    deck_frost = (0.75 * low_t + 0.55 * fine_t).astype(np.float32)

    rn2 = ((X - _CX) / 350.0) ** 2 + ((Y - _CY) / 350.0) ** 2

    # ── Pre-render static CLEAR polystyrene plate deck base ──
    bg_lum = 1.0 - 0.068 * rn2
    dir_grad = 1.0 - 0.020 * ((X - _CX) / 256.0 + (Y - _CY) / 256.0)
    base_rgb = np.array([241.0, 243.0, 244.5], dtype=np.float32)
    clear_base = (bg_lum * dir_grad)[..., None] * base_rgb[None, None, :]

    # Soft contact shadow around outer plate skirt on the backlit diffuser
    outside = np.clip(sd_outer, 0.0, None)
    shadow = np.exp(-np.clip(sd_shadow, 0.0, None) / 4.2) * np.clip(outside / 1.0, 0.0, 1.0)
    clear_base *= (1.0 - 0.125 * shadow)[..., None]

    # Clear crystal polystyrene deck optical transmission (crisp glossy acrylic feel)
    plate_mask = np.clip(0.5 - sd_outer, 0.0, 1.0)
    deck_mask = np.clip(0.5 - sd_inner, 0.0, 1.0)
    skirt_trough = np.clip(plate_mask - deck_mask, 0.0, 1.0)

    ps_atten = 1.0 - 0.044 * plate_mask - 0.028 * skirt_trough
    clear_base[:, :, 0] *= ps_atten * (1.0 - 0.008 * plate_mask)
    clear_base[:, :, 1] *= ps_atten * (1.0 - 0.002 * plate_mask)
    clear_base[:, :, 2] *= ps_atten
    clear_base += (deck_frost * 1.10 * plate_mask)[..., None]

    # Crisp multi-line refractive skirt, step flange, A1 chamfer, ribs, dimples & webs
    outer_dark = np.exp(-((sd_outer + 0.55) / 0.62) ** 2)
    outer_bright = np.exp(-((sd_outer + 1.65) / 0.56) ** 2)
    step_dark = np.exp(-((sd_step + 0.40) / 0.65) ** 2)
    step_bright = np.exp(-((sd_step + 1.45) / 0.56) ** 2)
    inner_dark = np.exp(-((sd_inner + 0.40) / 0.65) ** 2)
    inner_bright = np.exp(-((sd_inner + 1.65) / 0.56) ** 2)
    inner_outer_edge = np.exp(-((sd_inner - 0.90) / 0.58) ** 2)

    refract_mul = (
        1.0
        - 0.27 * outer_dark
        - 0.16 * step_dark
        - 0.22 * inner_dark
        - 0.10 * inner_outer_edge
        - 0.15 * rib_edge
        - 0.030 * rib_field
        - 0.082 * dimple_ring * deck_mask
        - 0.022 * dimple_fill * deck_mask
        - 0.032 * web_field * deck_mask
    )
    clear_base *= refract_mul[..., None]

    spec_add = (
        22.0 * outer_bright * (0.55 + 0.45 * outer_light)
        + 12.0 * step_bright * (0.55 + 0.45 * outer_light)
        + 18.0 * inner_bright * (0.55 + 0.45 * inner_light)
        + 9.5 * rib_field
        + 12.0 * dimple_hi * deck_mask
    )
    clear_base += spec_add[..., None]

    # ── Pre-render static BLACK fluorescence plate deck base ──
    black_base = (5.0 - 2.6 * rn2)[..., None] * np.array([0.92, 0.97, 1.0], dtype=np.float32)
    dir_sheen = (1.0 - 0.14 * ((X - _CX) / 256.0 + (Y - _CY) / 256.0)) * (1.0 - 0.12 * rn2)
    deck_rgb = (23.0 * dir_sheen)[..., None] * np.array([0.94, 0.98, 1.02], dtype=np.float32)
    channel_rgb = (16.0 * dir_sheen)[..., None] * np.array([0.94, 0.98, 1.02], dtype=np.float32)
    plate_surface = deck_rgb * deck_mask[..., None] + channel_rgb * (1.0 - deck_mask[..., None])
    plate_surface += (deck_frost * 0.55)[..., None]
    black_base = black_base * (1.0 - plate_mask[..., None]) + plate_surface * plate_mask[..., None]
    black_base *= (1.0 - 0.52 * shadow)[..., None]

    outer_groove = np.exp(-((sd_outer + 0.45) / 0.78) ** 2)
    outer_ridge = np.exp(-((sd_outer + 1.85) / 0.78) ** 2)
    inner_groove = np.exp(-((sd_inner - 0.60) / 0.78) ** 2)
    inner_ridge = np.exp(-((sd_inner + 1.00) / 0.78) ** 2)
    black_base -= (10.0 * outer_groove + 8.8 * inner_groove + 4.2 * rib_edge)[..., None]
    ridge_hi = (
        outer_ridge * (10.5 + 17.0 * np.clip(outer_light, -0.3, 1.0))
        + inner_ridge * (8.5 + 14.0 * np.clip(inner_light, -0.3, 1.0))
        + 5.2 * rib_field
        - 2.4 * dimple_ring * deck_mask
        + 2.2 * dimple_hi * deck_mask
    )
    black_base += ridge_hi[..., None] * np.array([0.93, 0.98, 1.03], dtype=np.float32)

    # ── Precompute tight 41x41 optical geometry patches for all 96 wells ──
    # Eliminates per-frame hypot/exp/trig loops -> <10 ms/frame render time!
    half_roi = 20
    wells: list[dict[str, object]] = []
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

            # Realistic camera radial perspective parallax (bottom shifts toward optical center,
            # exposing slanted translucent clear polystyrene cylinder walls on outer wells!)
            px_s = -0.0175 * (cx - _CX)
            py_s = -0.0175 * (cy - _CY)
            bx = rx - px_s
            by = ry - py_s
            r_bot = np.hypot(bx, by)

            # Directional overhead diffuser lighting vector (-0.64, -0.77)
            cos_top = (-0.64 * rx - 0.77 * ry) / (r_top + 1e-4)
            cos_bot = (-0.64 * bx - 0.77 * by) / (r_bot + 1e-4)

            # Concave aqueous meniscus optical path length inside well
            u = r_bot / _R_INNER
            u_c = np.clip(u, 0.0, 1.0)
            men_climb = np.clip((u_c - 0.54) / 0.46, 0.0, 1.0)
            # Luminous backlit center pool (0.72), deepening steeply up concave climbing meniscus wall (1.56)
            path = (0.72 + 0.16 * (u_c ** 2) + 0.68 * (men_climb ** 2.2)).astype(np.float32)

            # Concave liquid optics: directional illumination + TIR dark contact ring + jewel-like crescent
            concave_grad = (1.06 - 0.062 * cos_bot * (u_c ** 1.2) - 0.040 * (u_c ** 2)).astype(np.float32)
            men_dark = np.exp(-((u_c - 0.935) / 0.055) ** 2).astype(np.float32)
            men_inner_ring = np.exp(-((u_c - 0.62) / 0.062) ** 2).astype(np.float32)
            men_ring = np.exp(-((u_c - 0.81) / 0.050) ** 2).astype(np.float32)
            men_spec_dir = (0.38 + 0.62 * (np.clip(-cos_bot, 0.0, 1.0) ** 1.35)).astype(np.float32)
            # Secondary crisp specular glint on opposite top-left meniscus edge + inner caustic
            men_spec_opp = (0.48 * (np.clip(cos_bot, 0.0, 1.0) ** 2.6) * np.exp(-((u_c - 0.84) / 0.042) ** 2)).astype(np.float32)
            men_center_glint = (0.16 * np.exp(-((u_c - 0.24) / 0.16) ** 2) * np.clip(0.4 + 0.6 * cos_bot, 0.0, 1.0)).astype(np.float32)

            # Masks: liquid pool, top aperture, translucent clear plastic wall sleeve, parallax crescent
            m_aperture = np.clip((_R_INNER + 0.65 - r_top) / 0.95, 0.0, 1.0).astype(np.float32)
            m_liq = (
                np.clip((_R_INNER + 0.28 - r_bot) / 0.82, 0.0, 1.0)
                * np.clip((_R_INNER + 1.15 - r_top) / 0.95, 0.0, 1.0)
            ).astype(np.float32)
            # Clear cylindrical wall sleeve between inner liquid and outer collar
            m_wall_sleeve = (
                np.clip((_R_COLLAR + 0.2 - r_top) / 1.0, 0.0, 1.0)
                * np.clip((r_bot - (_R_INNER - 0.45)) / 1.05, 0.0, 1.0)
            ).astype(np.float32)
            # Parallax-visible inner cylinder wall crescent
            m_crescent = (
                np.clip((_R_INNER + 0.60 - r_top) / 0.85, 0.0, 1.0)
                * np.clip((r_bot - (_R_INNER - 0.35)) / 0.85, 0.0, 1.0)
            ).astype(np.float32)

            # Multi-ring clear polystyrene cylindrical wall refraction optics
            ring_collar_out = np.exp(-((r_top - _R_COLLAR) / 0.62) ** 2).astype(np.float32)
            ring_collar_hi = np.exp(-((r_top - (_R_COLLAR - 1.15)) / 0.62) ** 2).astype(np.float32)
            ring_wall_step = np.exp(-((r_top - (_R_WALL - 0.35)) / 0.58) ** 2).astype(np.float32)
            ring_lip_hi = np.exp(-((r_top - (_R_INNER + 1.15)) / 0.62) ** 2).astype(np.float32)
            ring_inner_dark = np.exp(-((r_top - (_R_INNER + 0.18)) / 0.55) ** 2).astype(np.float32)

            # Precombined static clear-wall multiplicative attenuation & glassy rim highlights
            clear_wall_mul = (
                1.0
                - 0.215 * ring_collar_out * (0.85 - 0.30 * cos_top)
                - 0.125 * ring_wall_step * (0.88 - 0.25 * cos_top)
                - 0.280 * ring_inner_dark * (0.88 - 0.24 * cos_top)
                - 0.030 * m_wall_sleeve
            ).astype(np.float32)
            clear_lip_spec = (
                (14.0 + 24.0 * (np.clip(cos_top, 0.0, 1.0) ** 1.7)) * ring_collar_hi
                + (18.0 + 30.0 * (np.clip(cos_top, 0.0, 1.0) ** 1.8)) * ring_lip_hi
            ).astype(np.float32)

            # Black-plate collar rings & concentric 3D aqueous meniscus fluorescence profile
            b_ring_outer = np.exp(-((r_top - _R_COLLAR) / 0.72) ** 2).astype(np.float32)
            b_ring_lip = np.exp(-((r_top - _R_WALL) / 0.66) ** 2).astype(np.float32)
            b_ring_inner = np.exp(-((r_top - (_R_INNER + 0.30)) / 0.65) ** 2).astype(np.float32)
            b_lip_val = ((7.5 + 24.0 * (np.clip(cos_top, 0.0, 1.0) ** 1.8)) * b_ring_lip).astype(np.float32)
            b_dark_men = (
                m_liq * np.exp(-((u_c - 0.80) / 0.062) ** 2)
                * (0.32 + 0.68 * np.clip(-cos_bot, 0.0, 1.0)) * 9.5
            ).astype(np.float32)

            # Authentic concentric 3D concave meniscus TIR fluorescence profile
            # (bright climbing outer meniscus ring + subtle dark inner refraction groove + luminous center pool!)
            f_men_tir = np.exp(-((u_c - 0.82) / 0.062) ** 2)
            f_men_trough = np.exp(-((u_c - 0.94) / 0.052) ** 2)
            f_mid_groove = np.exp(-((u_c - 0.58) / 0.075) ** 2)
            f_center_ring = np.exp(-((u_c - 0.32) / 0.085) ** 2)
            f_core_pool = 0.80 + 0.14 * (1.0 - 0.35 * (u_c ** 2)) - 0.06 * cos_bot * u_c
            f_spatial = (
                f_core_pool * (1.0 - 0.44 * f_men_trough - 0.18 * f_mid_groove)
                + 0.44 * f_men_tir * (0.62 + 0.38 * np.clip(-cos_bot, -0.2, 1.0))
                + 0.12 * f_center_ring
            ).astype(np.float32)

            # Liquid reflection fade across plastic wall thickness (refracted color inside clear cup)
            wall_ref_weight = (
                m_wall_sleeve * (0.48 + 0.28 * np.clip(-cos_top, 0.0, 1.0))
                * np.exp(-np.maximum(0.0, r_top - _R_INNER) / 3.8)
            ).astype(np.float32)

            # Clear-plate static bg slice for this well (clean optical bottom, zero deck artifacts)
            bg_clear_roi = clear_base[iy0:iy1, ix0:ix1].copy()
            has_crescent = bool(np.any(m_crescent > 0.01))
            liq_shade_factor = (concave_grad * (1.0 - 0.25 * men_dark - 0.065 * men_inner_ring)).astype(np.float32)
            spec_f = np.clip(0.26 * men_ring * men_spec_dir + 0.22 * men_spec_opp + men_center_glint, 0.0, 0.48).astype(np.float32)

            # Pre-bake matte-black well cup & collar directly into black_base!
            b_roi = black_base[iy0:iy1, ix0:ix1]
            dark_cup = np.array([5.2, 6.6, 7.6], dtype=np.float32)
            b_roi[:] = b_roi * (1.0 - m_aperture[..., None]) + dark_cup * m_aperture[..., None]
            b_roi -= (9.2 * b_ring_outer + 6.8 * b_ring_inner)[..., None]
            b_roi += b_lip_val[..., None] * np.array([0.92, 0.97, 1.02], dtype=np.float32)
            b_roi += b_dark_men[..., None] * np.array([0.70, 0.95, 0.92], dtype=np.float32)

            wells.append({
                "r": r,
                "c": c,
                "iy0": iy0,
                "iy1": iy1,
                "ix0": ix0,
                "ix1": ix1,
                "bx": bx.astype(np.float32),
                "by": by.astype(np.float32),
                "path": path,
                "liq_shade_factor": liq_shade_factor,
                "spec_f": spec_f,
                "m_liq": m_liq,
                "m_crescent": m_crescent,
                "has_crescent": has_crescent,
                "m_aperture": m_aperture,
                "wall_ref_weight": wall_ref_weight,
                "clear_wall_mul": clear_wall_mul,
                "clear_lip_spec": clear_lip_spec,
                "bg_clear_roi": bg_clear_roi,
                "b_ring_lip": b_ring_lip,
                "f_spatial": f_spatial,
            })

    _GEOM_CACHE = {
        "clear_base": clear_base.astype(np.float32),
        "black_base": black_base.astype(np.float32),
        "wells": wells,
    }
    return _GEOM_CACHE


def _sample_micro_bubbles(seed: int) -> dict[tuple[int, int], list[tuple[float, float, float]]]:
    """Deterministically place delicate realistic air micro-bubbles in ~5-8 random wells."""
    rng = np.random.default_rng(int(seed) * 9973 + 42421)
    n_bub_wells = int(rng.integers(5, 9))
    chosen = rng.choice(96, size=n_bub_wells, replace=False)
    bubbles: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for idx in chosen:
        r, c = divmod(int(idx), 12)
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        if rng.random() < 0.65:
            rad_pos = float(rng.uniform(0.45, 0.72) * _R_INNER)
        else:
            rad_pos = float(rng.uniform(0.06, 0.36) * _R_INNER)
        rb = float(rng.uniform(0.85, 1.50))
        bubbles[(r, c)] = [(rad_pos * float(np.cos(ang)), rad_pos * float(np.sin(ang)), rb)]
    return bubbles


def _draw_micro_bubbles(
    roi: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    blist: list[tuple[float, float, float]],
    dark_plate: bool = False,
) -> None:
    """Render tiny refractive air micro-bubbles inside a well ROI."""
    for ox, oy, rb in blist:
        db = np.hypot(bx - ox, by - oy)
        ring = np.exp(-((db - rb) / 0.44) ** 2)
        inner = np.clip((rb - db) / max(0.55, rb * 0.7), 0.0, 1.0)
        d_glint = np.hypot(bx - (ox - 0.34 * rb), by - (oy - 0.34 * rb))
        glint = np.exp(-(d_glint / max(0.38, 0.34 * rb)) ** 2)
        if dark_plate:
            roi *= (1.0 - 0.25 * ring)[..., None]
            roi += (14.0 * glint)[..., None]
        else:
            roi *= (1.0 - 0.31 * ring + 0.06 * inner)[..., None]
            roi += (22.0 * glint)[..., None]


def _render_clear_plate(
    well_data: np.ndarray,
    assay_style: str = "viability",
    seed: int = 0,
    noise_seed: int | None = None,
) -> np.ndarray:
    """Render a backlit translucent clear polystyrene 96-well microplate.

    Uses physically based Beer-Lambert spectral attenuation, true concave
    aqueous meniscus optics, 3D cylindrical polystyrene wall refraction with
    internal liquid color reflection, radial camera parallax, micro-bubbles,
    and live sCMOS shot + read noise.
    """
    g = _get_plate_geometry()
    img = g["clear_base"].copy()
    wells = g["wells"]

    # Convert well_data (uint16 OD*10000 or float OD) to effective visual OD
    arr = well_data.astype(np.float32)
    od_grid = arr / 10000.0 if arr.max() > 50.0 else arr

    # Optical Beer-Lambert extinction vectors (natural-log basis)
    # Tuned so high-OD wells remain richly translucent like real backlit liquid,
    # never flat opaque vector disks.
    if assay_style == "elisa":
        # Luminous acid-stopped TMB/HRP: crystal-clear -> pale straw -> sunshine yellow -> golden amber
        k_rgb = np.array([0.042, 0.24, 1.62], dtype=np.float32)
        od_base = 0.045
        od_scale = 0.96
    elif assay_style == "emerald":
        # Emerald-green / cyan colorimetric assay (e.g., ABTS / malachite green)
        k_rgb = np.array([1.22, 0.26, 0.72], dtype=np.float32)
        od_base = 0.045
        od_scale = 0.92
    elif assay_style == "cyan":
        # Pale cyan / TMB unstopped blue colorimetric assay
        k_rgb = np.array([1.35, 0.38, 0.14], dtype=np.float32)
        od_base = 0.045
        od_scale = 0.85
    elif assay_style == "bradford":
        # Coomassie Brilliant Blue G-250 metachromatic shift (warm translucent amber-brown <-> jewel sapphire-blue)
        k_unbound = np.array([0.18, 0.50, 1.04], dtype=np.float32)
        k_bound = np.array([1.62, 0.70, 0.10], dtype=np.float32)
        od_base = 0.0
        od_scale = 1.0
    else:
        # MTT formazan in DMSO: crystal-clear -> pale rose-orchid -> luminous plum -> deep royal ruby-violet
        k_rgb = np.array([0.39, 1.56, 0.40], dtype=np.float32)
        od_base = 0.065
        od_scale = 0.98

    bubbles = _sample_micro_bubbles(seed)
    # Subtle deterministic well-to-well pipetting meniscus depth variation (±3.5%)
    vol_rng = np.random.default_rng(int(seed) * 7919 + 1337)
    vol_jitter = vol_rng.uniform(0.955, 1.045, (8, 12)).astype(np.float32)

    # Render all 96 wells from precomputed tight ROI geometry patches
    for w in wells:
        r = w["r"]
        c = w["c"]
        iy0, iy1, ix0, ix1 = w["iy0"], w["iy1"], w["ix0"], w["ix1"]
        roi = img[iy0:iy1, ix0:ix1]
        bg_roi = w["bg_clear_roi"]
        path = w["path"] * vol_jitter[r, c]

        od = max(0.0, float(od_grid[r, c]))
        if assay_style == "bradford":
            f_bound = float(np.clip((od - 0.12) / 1.45, 0.0, 1.0))
            k_mix = (1.0 - f_bound) * k_unbound + f_bound * k_bound
            c_dye = 0.78 + 0.50 * f_bound
            trans = np.exp(-c_dye * path[..., None] * k_mix[None, None, :])
            trans_mean = np.exp(-c_dye * 0.95 * k_mix)
        else:
            od_eff = max(0.0, od - od_base) * od_scale
            # Subtle soft-knee Beer-Lambert stray light (0.045) preserves backlit translucency
            # even at very high OD so wells always show meniscus depth & specular optics
            raw_t = np.exp(-od_eff * path[..., None] * k_rgb[None, None, :])
            trans = 0.045 + 0.955 * raw_t
            trans_mean = 0.045 + 0.955 * np.exp(-od_eff * 0.95 * k_rgb)

        # 1. Translucent internal reflection of the liquid's color inside the clear plastic cylinder wall!
        w_ref = w["wall_ref_weight"]
        wall_tint = bg_roi * (1.0 - w_ref[..., None] * (1.0 - trans_mean[None, None, :]))
        roi[:] = wall_tint

        # 2. Concave aqueous liquid core with TIR dark meniscus ring & crisp inner specular crescent
        liq = bg_roi * trans * w["liq_shade_factor"][..., None]
        spec_f = w["spec_f"]
        liq = liq * (1.0 - spec_f[..., None]) + 251.0 * spec_f[..., None]

        m_liq = w["m_liq"]
        roi[:] = roi * (1.0 - m_liq[..., None]) + liq * m_liq[..., None]

        # 3. Parallax-exposed inner cylindrical wall crescent (refracted colored plastic)
        if w["has_crescent"]:
            m_cr = w["m_crescent"]
            cr_col = bg_roi * (0.48 + 0.52 * trans_mean[None, None, :]) * 0.86
            roi[:] = roi * (1.0 - m_cr[..., None]) + cr_col * m_cr[..., None]

        # 4. Tiny realistic micro-bubbles inside selected wells
        blist = bubbles.get((r, c))
        if blist:
            _draw_micro_bubbles(roi, w["bx"], w["by"], blist, dark_plate=False)

        # 5. Crisp jewel-like double-ring clear polystyrene cylindrical rim refraction
        roi *= w["clear_wall_mul"][..., None]
        roi += w["clear_lip_spec"][..., None]

    # Live per-frame sCMOS sensor read + photon shot noise (fast in-place)
    rng_n = _LIVE_CAM_RNG if noise_seed is None else np.random.default_rng(int(noise_seed) + 7100)
    noise = rng_n.standard_normal(img.shape, dtype=np.float32)
    noise *= (0.72 + 0.048 * np.sqrt(np.maximum(img, 0.0)))
    img += noise

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _render_black_fluorescence_plate(
    well_data: np.ndarray,
    seed: int = 0,
    noise_seed: int | None = None,
) -> np.ndarray:
    """Render a matte black-walled 96-well optical-bottom fluorescence/luminescence plate.

    Features matte charcoal-black molded SBS deck with chamfered A1 corner,
    interstitial dimples, crisp rim catchlights, richly saturated luminous
    emerald-cyan wells with concave meniscus TIR rings, inner cylindrical wall
    glow, subtle micro-bubbles, optical bloom, and live sCMOS read+shot noise.
    """
    g = _get_plate_geometry()
    img = g["black_base"].copy()
    wells = g["wells"]

    # Normalize fluorescence/luminescence signal smoothly to [0, 1.05]
    arr = well_data.astype(np.float32)
    lo = float(np.percentile(arr, 3))
    hi = float(np.percentile(arr, 99.5))
    span = max(hi - lo, 1.0)
    sig_norm = np.clip((arr - lo * 0.90) / span, 0.0, 1.05)

    emit_buf = np.zeros((_SIZE, _SIZE, 3), dtype=np.float32)
    bubbles = _sample_micro_bubbles(seed + 19)

    for w in wells:
        r = w["r"]
        c = w["c"]
        s = float(sig_norm[r, c])
        if s <= 0.005:
            continue

        iy0, iy1, ix0, ix1 = w["iy0"], w["iy1"], w["ix0"], w["ix1"]
        roi = img[iy0:iy1, ix0:ix1]
        eroi = emit_buf[iy0:iy1, ix0:ix1]
        m_liq = w["m_liq"]

        s_loc = np.clip(s * w["f_spatial"], 0.0, 1.40)
        # Wide-dynamic-range fluorogenic emission curve:
        # deep cool teal-emerald (low) -> vibrant aqua-emerald (mid) -> luminous chartreuse-mint core (high)
        em_r = 255.0 * (0.020 * s_loc + 0.42 * (np.clip(s_loc - 0.18, 0.0, 1.3) ** 2.25))
        em_g = 255.0 * (0.88 * (s_loc ** 0.76) + 0.10 * (s_loc ** 1.75))
        em_b = 255.0 * (0.64 * (s_loc ** 0.82) * (1.0 - 0.26 * np.clip(s_loc - 0.68, 0.0, 1.0)) + 0.12 * (s_loc ** 2.0))

        em_rgb = np.stack([em_r, em_g, em_b], axis=-1) * m_liq[..., None]
        roi += em_rgb

        blist = bubbles.get((r, c))
        if blist:
            _draw_micro_bubbles(roi, w["bx"], w["by"], blist, dark_plate=True)

        bloom_rgb = np.stack([em_r * 0.40, em_g * 0.95, em_b * 0.80], axis=-1) * m_liq[..., None]
        eroi += bloom_rgb

        # Cylindrical matte-black inner wall emerald reflection (parallax crescent)
        m_cr = w["m_crescent"]
        wall_glow = np.array([
            255.0 * (0.015 * s + 0.12 * (s ** 2.3)),
            255.0 * (0.48 * (s ** 0.84)),
            255.0 * (0.34 * (s ** 0.90)),
        ], dtype=np.float32)
        roi += m_cr[..., None] * wall_glow[None, None, :]

        # Colored catchlight along the well's own bevelled black rim
        roi += (w["b_ring_lip"] * 0.34)[..., None] * wall_glow[None, None, :]

    # Crisp saturated emerald optical bloom onto adjacent black ridges & walls
    bloom_tight = cv2.GaussianBlur(emit_buf, (0, 0), sigmaX=2.8)
    bloom_wide = cv2.GaussianBlur(emit_buf, (0, 0), sigmaX=9.0)
    img += 0.20 * bloom_tight + 0.065 * bloom_wide

    # Gentle highlight rolloff preserving deep emerald-cyan saturation
    img = 255.0 * (1.0 - np.exp(-np.clip(img, 0.0, None) / 260.0)) / (1.0 - np.exp(-255.0 / 260.0))

    # Live sCMOS imager read + shot noise
    rng_n = _LIVE_CAM_RNG if noise_seed is None else np.random.default_rng(int(noise_seed) + 7200)
    shot_std = 1.05 + 0.095 * np.sqrt(np.maximum(img, 0.0))
    img += rng_n.standard_normal(img.shape, dtype=np.float32) * shot_std

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _plate_to_512(
    well_data: np.ndarray,
    cmap_name: str = "viability",
    seed: int = 0,
    noise_seed: int | None = None,
) -> np.ndarray:
    """Render an 8x12 well grid as a photorealistic 512x512 RGB microplate photograph.

    Parameters
    ----------
    well_data : np.ndarray
        8x12 plate reader detector array (OD*10000 or RLU/RFU).
    cmap_name : str
        Assay visual preset: ``'viability'`` (MTT purple), ``'elisa'`` (TMB yellow),
        ``'bradford'`` (Coomassie blue/brown), ``'emerald'``, ``'cyan'``, or
        ``'fluorescence'`` / ``'kinase'`` (black-walled plate with glowing emerald-cyan).
    seed : int
        Random seed for deterministic plate micro-bubbles.
    noise_seed : int or None
        Fixed sensor noise seed (for reproducible stills) or ``None`` for live
        per-frame sCMOS shot + read noise.
    """
    style = str(cmap_name).lower()
    if style in ("fluorescence", "luminescence", "kinase", "black"):
        return _render_black_fluorescence_plate(well_data, seed=seed, noise_seed=noise_seed)
    if style not in ("viability", "elisa", "bradford", "emerald", "cyan"):
        style = "viability"
    return _render_clear_plate(well_data, assay_style=style, seed=seed, noise_seed=noise_seed)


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
    img1 = _plate_to_512(v1, cmap_name="viability", seed=seed, noise_seed=seed)

    # 2 — TMB/HRP ELISA assay on backlit clear polystyrene 96-well plate
    sim_e = create_sim(assay_type="elisa", seed=seed + 1)
    e1 = snap_channel(sim_e, mode=0, exposure=50.0, intensity=1.0)
    img2 = _plate_to_512(e1, cmap_name="elisa", seed=seed + 1, noise_seed=seed + 1)

    # 3 — Coomassie Bradford protein assay on backlit clear polystyrene 96-well plate
    sim_b = create_sim(assay_type="bradford", seed=seed + 2)
    b1 = snap_channel(sim_b, mode=0, exposure=50.0, intensity=1.0)
    img3 = _plate_to_512(b1, cmap_name="bradford", seed=seed + 2, noise_seed=seed + 2)

    # 4 — Black-walled optical-bottom fluorescence/luminescence microplate
    sim_f = create_sim(assay_type="kinase", seed=seed + 3)
    f1 = snap_channel(sim_f, mode=0, exposure=50.0, intensity=1.0)
    img4 = _plate_to_512(f1, cmap_name="fluorescence", seed=seed + 3, noise_seed=seed + 3)

    del sim_v, sim_e, sim_b, sim_f
    return [img1, img2, img3, img4]
