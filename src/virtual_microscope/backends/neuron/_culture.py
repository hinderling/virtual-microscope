"""Hippocampal neuronal culture morphology, astrocyte feeder carpet, and field baking.

Builds an authentic DIV 14 primary hippocampal culture on a flat protoplasmic
astrocyte monolayer:
  - Domain-warped Voronoi cobblestone astrocyte feeder carpet with scalloped
    membranes, intercellular clefts, stippled cytoplasm, and faint flat nuclei.
  - Plump pyramidal, multipolar (stellate), and bipolar hippocampal neurons
    with smooth-union 3D soma domes, translucent oval nuclei, prominent 3D
    nucleoli, and perinuclear Golgi/organelle granularity.
  - Smooth C1-continuous Catmull-Rom tapering dendrites studded with mushroom,
    thin, and stubby dendritic spines (with live actin-driven motility subset).
  - Long winding axons + crossing background axonal fascicles.
  - Tightly apposed dendritic/perisomatic and en passant axonal synaptophysin
    presynaptic boutons.
"""

from __future__ import annotations

import math
import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.threading_utils import parallel_ranges


def wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle difference to [-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ── Numba-accelerated organic astrocyte feeder carpet kernel ────────────────


@njit(nogil=True, cache=True)
def _astrocyte_carpet_strip(
    y0: int,
    y1: int,
    width: int,
    scale: float,
    cx: np.ndarray,
    cy: np.ndarray,
    weight: np.ndarray,
    opacity: np.ndarray,
    nuc_x: np.ndarray,
    nuc_y: np.ndarray,
    nuc_rx: np.ndarray,
    nuc_ry: np.ndarray,
    nuc_ca: np.ndarray,
    nuc_sa: np.ndarray,
    nucl_x: np.ndarray,
    nucl_y: np.ndarray,
    nucl_r: np.ndarray,
    nucl_n: np.ndarray,
    warp_x: np.ndarray,
    warp_y: np.ndarray,
    gran: np.ndarray,
    out_opd: np.ndarray,
    out_abs: np.ndarray,
    out_scat: np.ndarray,
) -> None:
    """Compute flat protoplasmic astrocyte cobblestone monolayer over rows [y0, y1)."""
    n_cells = cx.shape[0]
    inv_s = 1.0 / scale

    for y in range(y0, y1):
        wy_base = (y + 0.5) * inv_s
        for x in range(width):
            wx_base = (x + 0.5) * inv_s
            wx = wx_base + warp_x[y, x]
            wy = wy_base + warp_y[y, x]

            # Find closest and second-closest weighted Voronoi astrocyte centers
            d1 = 1e12
            d2 = 1e12
            i1 = 0
            for k in range(n_cells):
                dx = wx - cx[k]
                dy = wy - cy[k]
                # Power-diagram-like radial weight creates natural size diversity
                d = math.sqrt(dx * dx + dy * dy) * weight[k]
                if d < d1:
                    d2 = d1
                    d1 = d
                    i1 = k
                elif d < d2:
                    d2 = d

            # Distance to Voronoi boundary & outer radius cap (leaves organic cell-free clefts!)
            edge_d = 0.5 * (d2 - d1)
            # Cleft width ~ 2.8 - 6.0 world px; max reach caps cells to leave open channels
            max_reach = 56.0
            rad_margin = max_reach - d1
            signed_in = edge_d - 3.6
            if rad_margin < signed_in:
                signed_in = rad_margin

            if signed_in <= -2.2:
                continue

            # Smooth membrane mask [0, 1]
            t = (signed_in + 1.4) / 2.8
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            mask = t * t * (3.0 - 2.0 * t)

            op_cell = opacity[i1]
            if op_cell <= 0.02:
                continue

            # Thin ruffled plasma membrane edge ridge (authentic scalloped phase outline)
            e_dist = signed_in - 0.6
            edge_ridge = math.exp(-0.5 * (e_dist / 1.35) * (e_dist / 1.35))

            # Subtle stippled glial cytoplasm (concentrated slightly toward cell body)
            g_val = gran[y, x]
            g_pos = g_val if g_val > 0.0 else 0.0
            body_falloff = math.exp(-0.5 * (d1 / 42.0) * (d1 / 42.0))

            # Flat thin astrocyte optical path + scalloped rim + delicate cytoplasmic granularity
            # Kept subtle so 3D hippocampal neurons & dendrites pop crisply overhead!
            opd_v = mask * op_cell * (
                0.056 * (0.68 + 0.32 * body_falloff)
                + 0.044 * edge_ridge
                + 0.021 * g_val * (0.45 + 0.55 * body_falloff)
            )
            abs_v = mask * op_cell * (
                0.018 * (0.60 + 0.40 * body_falloff)
                + 0.032 * edge_ridge
                + 0.022 * g_pos * (0.35 + 0.65 * body_falloff)
            )
            scat_v = mask * op_cell * (
                0.014
                + 0.036 * edge_ridge
                + 0.088 * g_pos * (0.35 + 0.65 * body_falloff)
            )

            # Faint flattened oval astrocyte nucleus + 1-2 tiny soft nucleoli
            ndx = wx_base - nuc_x[i1]
            ndy = wy_base - nuc_y[i1]
            lu = ndx * nuc_ca[i1] + ndy * nuc_sa[i1]
            lv = -ndx * nuc_sa[i1] + ndy * nuc_ca[i1]
            nr2 = (lu / nuc_rx[i1]) ** 2 + (lv / nuc_ry[i1]) ** 2
            if nr2 < 1.35:
                nr_val = math.sqrt(nr2)
                if nr2 < 1.0:
                    nuc_prof = (1.0 - nr2) ** 0.55
                    opd_v += mask * op_cell * 0.028 * nuc_prof
                    abs_v += mask * op_cell * 0.016 * nuc_prof
                n_rim = math.exp(-0.5 * ((nr_val - 0.96) / 0.11) ** 2)
                opd_v += mask * op_cell * 0.030 * n_rim
                abs_v += mask * op_cell * 0.030 * n_rim
                scat_v += mask * op_cell * 0.035 * n_rim

                # Tiny dark glial nucleoli
                n_cnt = nucl_n[i1]
                for m in range(n_cnt):
                    idx_n = i1 * 2 + m
                    ddx = wx_base - nucl_x[idx_n]
                    ddy = wy_base - nucl_y[idx_n]
                    rr = nucl_r[idx_n]
                    d2n = ddx * ddx + ddy * ddy
                    if d2n < rr * rr * 5.0:
                        spot = math.exp(-0.5 * d2n / (rr * rr))
                        opd_v += mask * op_cell * 0.072 * spot
                        abs_v += mask * op_cell * 0.072 * spot
                        scat_v += mask * op_cell * 0.105 * spot

            if opd_v > 0.0:
                out_opd[y, x] = opd_v
            if abs_v > 0.0:
                out_abs[y, x] = abs_v
            if scat_v > 0.0:
                out_scat[y, x] = scat_v


def build_astrocyte_carpet(
    width: int,
    height: int,
    render_scale: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a realistic flat protoplasmic astrocyte cobblestone feeder carpet.

    Returns ``(astro_opd, astro_abs, astro_scat)`` float32 arrays of shape
    ``(height * render_scale, width * render_scale)``.
    """
    rng = np.random.default_rng(seed + 7103)
    rh = height * render_scale
    rw = width * render_scale

    # Number of glial sheets scales with culture area (~24 in 512x512)
    area_factor = (width * height) / float(512 * 512)
    n_cells = max(14, int(round(24.0 * area_factor)))
    n_grid = max(3, int(math.ceil(math.sqrt(n_cells))))
    cell_w = float(width) / n_grid
    cell_h = float(height) / n_grid

    cxs, cys = [], []
    grid_cells = [(gx, gy) for gy in range(n_grid) for gx in range(n_grid)]
    rng.shuffle(grid_cells)
    for k in range(min(n_cells, len(grid_cells))):
        gx, gy = grid_cells[k]
        cxs.append((gx + rng.uniform(0.12, 0.88)) * cell_w)
        cys.append((gy + rng.uniform(0.12, 0.88)) * cell_h)
    while len(cxs) < n_cells:
        cxs.append(float(rng.uniform(12.0, width - 12.0)))
        cys.append(float(rng.uniform(12.0, height - 12.0)))

    cx = np.array(cxs, dtype=np.float32)
    cy = np.array(cys, dtype=np.float32)
    weight = rng.uniform(0.76, 1.24, size=n_cells).astype(np.float32)
    # ~18% of Voronoi cells become open substrate clefts (authentic ~82% feeder confluence)
    opacity = np.where(
        rng.random(n_cells) < 0.82,
        rng.uniform(0.65, 1.02, size=n_cells),
        0.0,
    ).astype(np.float32)

    nuc_x = (cx + rng.uniform(-11.0, 11.0, size=n_cells)).astype(np.float32)
    nuc_y = (cy + rng.uniform(-11.0, 11.0, size=n_cells)).astype(np.float32)
    nuc_rx = rng.uniform(11.5, 17.5, size=n_cells).astype(np.float32)
    nuc_ry = (nuc_rx * rng.uniform(0.62, 0.86, size=n_cells)).astype(np.float32)
    nuc_ang = rng.uniform(0.0, np.pi, size=n_cells)
    nuc_ca = np.cos(nuc_ang).astype(np.float32)
    nuc_sa = np.sin(nuc_ang).astype(np.float32)

    nucl_n = rng.integers(1, 3, size=n_cells).astype(np.int32)
    nucl_x = np.zeros(n_cells * 2, dtype=np.float32)
    nucl_y = np.zeros(n_cells * 2, dtype=np.float32)
    nucl_r = np.zeros(n_cells * 2, dtype=np.float32)
    for i in range(n_cells):
        for m in range(int(nucl_n[i])):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            frac = float(rng.uniform(0.12, 0.45))
            nucl_x[i * 2 + m] = nuc_x[i] + math.cos(ang) * frac * nuc_rx[i]
            nucl_y[i * 2 + m] = nuc_y[i] + math.sin(ang) * frac * nuc_ry[i]
            nucl_r[i * 2 + m] = float(rng.uniform(1.3, 2.2))

    # Multi-scale smooth domain warp makes Voronoi membranes organically scalloped
    ch1 = max(8, rh // (26 * render_scale))
    cw1 = max(8, rw // (26 * render_scale))
    wx1 = cv2.resize(
        rng.normal(0.0, 10.5, (ch1, cw1)).astype(np.float32),
        (rw, rh),
        interpolation=cv2.INTER_CUBIC,
    )
    wy1 = cv2.resize(
        rng.normal(0.0, 10.5, (ch1, cw1)).astype(np.float32),
        (rw, rh),
        interpolation=cv2.INTER_CUBIC,
    )
    ch2 = max(16, rh // (10 * render_scale))
    cw2 = max(16, rw // (10 * render_scale))
    wx2 = cv2.resize(
        rng.normal(0.0, 3.8, (ch2, cw2)).astype(np.float32),
        (rw, rh),
        interpolation=cv2.INTER_CUBIC,
    )
    wy2 = cv2.resize(
        rng.normal(0.0, 3.8, (ch2, cw2)).astype(np.float32),
        (rw, rh),
        interpolation=cv2.INTER_CUBIC,
    )
    warp_x = (wx1 + wx2).astype(np.float32)
    warp_y = (wy1 + wy2).astype(np.float32)

    # Fine organellar / vesicular salt-and-pepper stipple inside flat astrocytes
    gh = max(32, rh // max(1, render_scale))
    gw = max(32, rw // max(1, render_scale))
    g_raw = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
    g_fine = cv2.GaussianBlur(g_raw, (0, 0), 0.72)
    g_med = cv2.GaussianBlur(g_raw, (0, 0), 2.4)
    g_comb = 0.70 * (g_fine / (float(g_fine.std()) + 1e-6)) + 0.45 * (
        g_med / (float(g_med.std()) + 1e-6)
    )
    # Add sparse punctate glial lysosomes/vesicles
    g_speck = np.where(rng.random((gh, gw)) < 0.012, rng.uniform(1.6, 3.2, (gh, gw)), 0.0).astype(
        np.float32
    )
    g_speck = cv2.GaussianBlur(g_speck, (0, 0), 0.75)
    gran_low = (g_comb + g_speck).astype(np.float32)
    gran = (
        cv2.resize(gran_low, (rw, rh), interpolation=cv2.INTER_LINEAR)
        if (gh, gw) != (rh, rw)
        else gran_low
    )

    out_opd = np.zeros((rh, rw), dtype=np.float32)
    out_abs = np.zeros((rh, rw), dtype=np.float32)
    out_scat = np.zeros((rh, rw), dtype=np.float32)

    parallel_ranges(
        rh,
        _astrocyte_carpet_strip,
        rw,
        float(render_scale),
        cx,
        cy,
        weight,
        opacity,
        nuc_x,
        nuc_y,
        nuc_rx,
        nuc_ry,
        nuc_ca,
        nuc_sa,
        nucl_x,
        nucl_y,
        nucl_r,
        nucl_n,
        warp_x,
        warp_y,
        gran,
        out_opd,
        out_abs,
        out_scat,
        min_per_worker=64,
        align=16,
    )

    # Subtle physiological softness (astrocyte feeder sheet sits ~1.6 um below neuronal plane)
    blur_sig = max(0.55, 0.52 * render_scale)
    out_opd = fast_blur(out_opd, blur_sig)
    out_abs = fast_blur(out_abs, blur_sig)
    out_scat = fast_blur(out_scat, blur_sig * 0.85)

    return out_opd, out_abs, out_scat


# ── Fast smooth-minimum SDF & point splatting helpers ───────────────────────


def smin_poly(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """C1-continuous polynomial smooth-minimum of two float32 SDF arrays."""
    kf = np.float32(k)
    h = np.clip(np.float32(0.5) + np.float32(0.5) * (b - a) / kf, np.float32(0.0), np.float32(1.0))
    return b * (np.float32(1.0) - h) + a * h - kf * h * (np.float32(1.0) - h)


def splat_points(canvas: np.ndarray, xs: np.ndarray, ys: np.ndarray, amps: np.ndarray) -> None:
    """Fast vectorized bilinear sub-pixel splat of points onto float32 canvas."""
    if len(xs) == 0:
        return
    h, w = canvas.shape
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    if not np.any(valid):
        return
    x0 = x0[valid]
    y0 = y0[valid]
    fx = (xs[valid] - x0).astype(np.float32)
    fy = (ys[valid] - y0).astype(np.float32)
    a = amps[valid].astype(np.float32)
    np.add.at(canvas, (y0, x0), a * (1.0 - fx) * (1.0 - fy))
    np.add.at(canvas, (y0, x0 + 1), a * fx * (1.0 - fy))
    np.add.at(canvas, (y0 + 1, x0), a * (1.0 - fx) * fy)
    np.add.at(canvas, (y0 + 1, x0 + 1), a * fx * fy)


def stamp_gaussian_spot(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    sigma: float,
    amp: float,
    mode: str = "add",
) -> None:
    """Stamp a crisp sub-pixel 2D Gaussian spot onto a float32 canvas."""
    h, w = canvas.shape
    rad = max(2, int(math.ceil(sigma * 2.8)))
    ix = int(round(cx))
    iy = int(round(cy))
    x0 = max(0, ix - rad)
    x1 = min(w, ix + rad + 1)
    y0 = max(0, iy - rad)
    y1 = min(h, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy)
    inv2s2 = np.float32(-0.5 / max(sigma * sigma, 1e-4))
    gx = np.exp(xs * xs * inv2s2)
    gy = np.exp(ys * ys * inv2s2)
    patch = (np.float32(amp) * gy[:, None] * gx[None, :]).astype(np.float32)
    if mode == "max":
        np.maximum(canvas[y0:y1, x0:x1], patch, out=canvas[y0:y1, x0:x1])
    else:
        canvas[y0:y1, x0:x1] += patch


def draw_tapered_polyline(
    canvas: np.ndarray,
    pts_world: np.ndarray,
    widths_world: np.ndarray,
    intensities: np.ndarray,
    scale: float,
    width_scale: float = 1.0,
) -> None:
    """Draw a smoothly tapering polyline with per-sub-segment width & intensity."""
    scaled = np.rint(pts_world * scale).astype(np.int32)
    n = len(scaled)
    if n < 2:
        return
    w_min = float(widths_world.min()) * width_scale * scale
    w_max = float(widths_world.max()) * width_scale * scale
    i_span = float(intensities.max() - intensities.min())
    if (w_max - w_min) < 0.75 and i_span < 0.04:
        t = max(1, int(round(0.5 * (w_min + w_max))))
        val = float(0.5 * (intensities[0] + intensities[-1]))
        cv2.polylines(
            canvas,
            [scaled.reshape(-1, 1, 2)],
            False,
            val,
            t,
            cv2.LINE_AA,
        )
        return
    for i in range(n - 1):
        w_avg = 0.5 * (float(widths_world[i]) + float(widths_world[i + 1])) * width_scale
        t = max(1, int(round(w_avg * scale)))
        val = float(0.5 * (intensities[i] + intensities[i + 1]))
        cv2.line(
            canvas,
            (int(scaled[i, 0]), int(scaled[i, 1])),
            (int(scaled[i + 1, 0]), int(scaled[i + 1, 1])),
            val,
            t,
            cv2.LINE_AA,
        )
