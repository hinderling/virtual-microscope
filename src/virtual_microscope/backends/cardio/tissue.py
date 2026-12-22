"""High-resolution organic branching cardiomyocyte syncytium geometry & atlas.

Generates a swirling, anastomosing monolayer of elongated human iPSC-derived
cardiomyocytes aligned to a smooth multi-domain myofibrillar flow field:
  - Flow-curved strap/ribbon myocytes (aspect ratio 4.5-8.0) with ~22%
    Y-branching arms and natural narrow interstitial ECM clefts between
    diverging fiber streams.
  - Analytical oval & binucleate (~28%) nuclei with smooth translucent
    nucleoplasm, crisp nuclear envelope rim, 1-3 dark circular nucleoli
    per nuclear lobe, and smooth deflection of longitudinal myofibril
    sub-bundles around each nucleus.
  - Dense perinuclear mitochondrial / organelle granules and glistening
    refractile micro-vesicles concentrated at the nuclear poles.
  - Discrete pinpoint Connexin-43 (Cx43) gap-junctional plaque puncta
    arranged in stepped transverse bands along end-to-end intercalated discs,
    plus sparse faint lateral puncta.

Sarcomere Z-disc striations are NOT baked statically into pixel intensity;
instead, the atlas stores exact deformed longitudinal/transverse coordinates
(u_par, u_perp_defl) so render.py evaluates sarcomere periodicity LIVE with
real systolic Z-disc shortening!
"""

from __future__ import annotations

import math
import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast pyramid Gaussian blur for float32 2D images."""
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(math.log2(sigma / 1.8))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _smoothstep(edge0, edge1, x: np.ndarray) -> np.ndarray:
    denom = edge1 - edge0
    if np.isscalar(denom):
        denom = denom if abs(denom) > 1e-6 else 1e-6
    else:
        denom = np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


@njit(nogil=True, cache=True)
def _assign_cells_rows(
    y_start: int,
    y_end: int,
    A: int,
    xw_um: np.ndarray,
    yw_um: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cos_c: np.ndarray,
    sin_c: np.ndarray,
    inv_l: np.ndarray,
    inv_w: np.ndarray,
    curv: np.ndarray,
    has_branch: np.ndarray,
    br_side: np.ndarray,
    br_cos: np.ndarray,
    br_sin: np.ndarray,
    br_off_par: np.ndarray,
    cell_grid_head: np.ndarray,
    cell_grid_next: np.ndarray,
    grid_n: int,
    grid_inv_cell: float,
    labels: np.ndarray,
    d1_map: np.ndarray,
    d2_map: np.ndarray,
    u_par_map: np.ndarray,
    u_perp_map: np.ndarray,
) -> None:
    """Assign each atlas pixel to its nearest flow-curved / branching cardiomyocyte."""
    for y in range(y_start, y_end):
        for x in range(A):
            px = xw_um[y, x]
            py = yw_um[y, x]

            gx = int(px * grid_inv_cell)
            gy = int(py * grid_inv_cell)
            if gx < 0:
                gx = 0
            elif gx >= grid_n:
                gx = grid_n - 1
            if gy < 0:
                gy = 0
            elif gy >= grid_n:
                gy = grid_n - 1

            best1_sq = 1e12
            best2_sq = 1e12
            best1_id = 0
            best1_up = 0.0
            best1_un = 0.0

            gy0 = gy - 2 if gy >= 2 else 0
            gy1 = gy + 2 if gy + 2 < grid_n else grid_n - 1
            gx0 = gx - 2 if gx >= 2 else 0
            gx1 = gx + 2 if gx + 2 < grid_n else grid_n - 1

            for by in range(gy0, gy1 + 1):
                for bx in range(gx0, gx1 + 1):
                    cid = cell_grid_head[by, bx]
                    while cid != -1:
                        tx = px - cx[cid]
                        ty = py - cy[cid]
                        cc = cos_c[cid]
                        ss = sin_c[cid]
                        up = tx * cc + ty * ss
                        # Curved ribbon following local streamline bend
                        un = -tx * ss + ty * cc + curv[cid] * up * up

                        # Gentle natural spindle tapering toward cell poles
                        # (1.0 at soma belly, narrowing slightly toward ends)
                        u_norm = up * inv_l[cid]
                        taper = 1.0 + 0.18 * (u_norm * u_norm)
                        v_norm = un * inv_w[cid] * taper
                        dsq = u_norm * u_norm + v_norm * v_norm

                        # Optional Y-branching anastomosing arm for ~22% of myocytes
                        if has_branch[cid] != 0:
                            # Branch originates at +br_off_par (or -br_off_par) along long axis
                            op = br_off_par[cid]
                            s_dir = br_side[cid]
                            # Project onto forked arm axis
                            bx_o = cx[cid] + cc * op
                            by_o = cy[cid] + ss * op
                            btx = px - bx_o
                            bty = py - by_o
                            bcc = br_cos[cid]
                            bss = br_sin[cid]
                            bup = (btx * bcc + bty * bss) * s_dir
                            if bup > -3.0:
                                bun = -btx * bss + bty * bcc
                                # Arm length ~ 0.62 of main half-length, width ~ 0.68 of main width
                                bu_n = (bup - 0.32 / inv_l[cid]) * (inv_l[cid] * 1.45)
                                bv_n = bun * (inv_w[cid] * 1.42)
                                b_dsq = bu_n * bu_n + bv_n * bv_n + 0.04
                                if b_dsq < dsq:
                                    dsq = b_dsq
                                    up = op + bup * s_dir
                                    un = bun

                        if dsq < best1_sq:
                            best2_sq = best1_sq
                            best1_sq = dsq
                            best1_id = cid
                            best1_up = up
                            best1_un = un
                        elif dsq < best2_sq:
                            best2_sq = dsq

                        cid = cell_grid_next[cid]

            labels[y, x] = best1_id
            d1_map[y, x] = math.sqrt(best1_sq) if best1_sq < 1e11 else 4.0
            d2_map[y, x] = math.sqrt(best2_sq) if best2_sq < 1e11 else 4.5
            u_par_map[y, x] = best1_up
            u_perp_map[y, x] = best1_un


@njit(nogil=True, cache=True)
def _splat_cx43_puncta(
    atlas: np.ndarray,
    px_arr: np.ndarray,
    py_arr: np.ndarray,
    rad_arr: np.ndarray,
    amp_arr: np.ndarray,
) -> None:
    """Stamp crisp Gaussian Cx43 gap-junctional plaque puncta into atlas."""
    H, W = atlas.shape
    n = px_arr.shape[0]
    for k in range(n):
        cx = px_arr[k]
        cy = py_arr[k]
        r = rad_arr[k]
        amp = amp_arr[k]
        ir = int(math.ceil(r * 3.0))
        y0 = int(cy) - ir
        y1 = int(cy) + ir + 1
        x0 = int(cx) - ir
        x1 = int(cx) + ir + 1
        if y0 < 0:
            y0 = 0
        if y1 > H:
            y1 = H
        if x0 < 0:
            x0 = 0
        if x1 > W:
            x1 = W
        inv_2r2 = 0.5 / (r * r)
        for y in range(y0, y1):
            dy = y - cy
            dy2 = dy * dy
            for x in range(x0, x1):
                dx = x - cx
                val = amp * math.exp(-(dx * dx + dy2) * inv_2r2)
                if val > atlas[y, x]:
                    atlas[y, x] = val
                else:
                    atlas[y, x] += 0.35 * val


def build_director_field(atlas_size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth sweeping nematic orientation field for myofibrillar streams."""
    A = atlas_size
    rng = np.random.default_rng(seed + 101)
    # Broad, cohesive sweeping fans/whorls (matching real iPSC-CM syncytial sheets)
    g = 8
    q1_lo = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
    q2_lo = rng.normal(0.0, 1.0, (g, g)).astype(np.float32)
    bias_angle = rng.uniform(0.0, math.pi)
    # Gentle directional bias so streams form sweeping curving fans/domains across 30-60 deg
    q1_lo += 0.26 * math.cos(2.0 * bias_angle)
    q2_lo += 0.26 * math.sin(2.0 * bias_angle)
    q1_lo = cv2.GaussianBlur(q1_lo, (5, 5), 1.15)
    q2_lo = cv2.GaussianBlur(q2_lo, (5, 5), 1.15)

    q1 = cv2.resize(q1_lo, (A, A), interpolation=cv2.INTER_CUBIC)
    q2 = cv2.resize(q2_lo, (A, A), interpolation=cv2.INTER_CUBIC)
    mag = np.hypot(q1, q2) + 1e-6
    q1_n = (q1 / mag).astype(np.float32)
    q2_n = (q2 / mag).astype(np.float32)
    theta = (0.5 * np.arctan2(q2_n, q1_n)).astype(np.float32)
    return q1_n, q2_n, theta


def generate_cells(
    n_cells: int,
    grid_size: int,
    theta_atlas: np.ndarray,
    rng: np.random.Generator,
    seed: int,
) -> dict:
    """Generate flow-aligned elongated/branching cardiomyocyte centroids and traits."""
    area_per_cell = (grid_size * grid_size) / max(1, n_cells)
    spacing_y = math.sqrt(area_per_cell * math.sqrt(3.0) / 2.0)
    spacing_x = area_per_cell / spacing_y
    cell_radius = math.sqrt(area_per_cell / math.pi) * 0.92

    n_rows = max(2, int(math.ceil(grid_size / spacing_y)))
    n_cols = max(2, int(math.ceil(grid_size / spacing_x)))
    dy = grid_size / n_rows
    dx = grid_size / n_cols

    candidates = []
    for r in range(n_rows):
        x_off = 0.5 * dx if (r % 2 == 1) else 0.0
        for c in range(n_cols):
            x = (c + 0.5) * dx + x_off + rng.uniform(-0.38 * dx, 0.38 * dx)
            y = (r + 0.5) * dy + rng.uniform(-0.38 * dy, 0.38 * dy)
            x = float(np.clip(x % grid_size, 4.0, grid_size - 4.0))
            y = float(np.clip(y, 4.0, grid_size - 4.0))
            candidates.append([x, y])

    candidates = np.asarray(candidates, dtype=np.float64)
    if len(candidates) > n_cells:
        idx = rng.choice(len(candidates), n_cells, replace=False)
        centers = candidates[idx]
    else:
        centers = candidates
        n_cells = len(centers)

    A = theta_atlas.shape[0]
    scale_a = A / float(grid_size)
    ix = np.clip((centers[:, 0] * scale_a).astype(int), 0, A - 1)
    iy = np.clip((centers[:, 1] * scale_a).astype(int), 0, A - 1)
    base_orient = theta_atlas[iy, ix]

    # Compute local streamline curvature kappa = f . grad(theta) via finite difference
    step_px = max(2, int(round(6.0 * scale_a)))
    c0 = np.cos(base_orient)
    s0 = np.sin(base_orient)
    ix_p = np.clip((ix + c0 * step_px).astype(int), 0, A - 1)
    iy_p = np.clip((iy + s0 * step_px).astype(int), 0, A - 1)
    ix_m = np.clip((ix - c0 * step_px).astype(int), 0, A - 1)
    iy_m = np.clip((iy - s0 * step_px).astype(int), 0, A - 1)
    d_th = theta_atlas[iy_p, ix_p] - theta_atlas[iy_m, ix_m]
    # Wrap angle difference to [-pi/2, pi/2] (nematic director)
    d_th = ((d_th + 0.5 * math.pi) % math.pi) - 0.5 * math.pi
    flow_curv = np.clip(d_th / (2.0 * 6.0), -0.012, 0.012).astype(np.float32)

    trait_rng = np.random.default_rng(seed + 202)
    cell_orientation = (base_orient + trait_rng.normal(0.0, 0.085, n_cells)).astype(np.float32)
    cell_cos = np.cos(cell_orientation).astype(np.float32)
    cell_sin = np.sin(cell_orientation).astype(np.float32)

    # Slender elongated spindle/strap cardiomyocytes (aspect ratio 4.6 to 7.8)
    cell_aspect = trait_rng.uniform(4.6, 7.8, n_cells).astype(np.float32)
    r_perp_base = math.sqrt(area_per_cell / (math.pi * 5.6)) * 1.12
    cell_width = (r_perp_base * trait_rng.uniform(0.76, 1.24, n_cells)).astype(np.float32)
    # Match local flow curvature so neighboring myocytes bend together cleanly
    cell_curv = np.clip(
        -0.55 * flow_curv + trait_rng.normal(0.0, 0.0022, n_cells),
        -0.0085, 0.0085,
    ).astype(np.float32)

    # ~22% anastomosing Y-branched myocytes
    has_branch = (trait_rng.random(n_cells) < 0.22).astype(np.int8)
    br_side = np.where(trait_rng.random(n_cells) < 0.5, 1.0, -1.0).astype(np.float32)
    br_angle_off = (
        trait_rng.uniform(0.24, 0.44, n_cells)
        * np.where(trait_rng.random(n_cells) < 0.5, 1.0, -1.0)
    ).astype(np.float32)
    br_orient = cell_orientation + br_angle_off
    br_cos = np.cos(br_orient).astype(np.float32)
    br_sin = np.sin(br_orient).astype(np.float32)
    br_off_par = (br_side * cell_aspect * cell_width * trait_rng.uniform(0.18, 0.38, n_cells)).astype(np.float32)

    # Biological heterogeneity
    expr = trait_rng.lognormal(mean=0.0, sigma=0.28, size=n_cells)
    cell_expr_gcamp = np.clip(expr, 0.45, 1.55).astype(np.float32)
    cell_phase_den = trait_rng.normal(0.0, 1.0, n_cells).astype(np.float32)
    # Mature sarcomeric cross-striations across majority of iPSC-CMs
    cell_sarc_vis = np.clip(trait_rng.beta(3.4, 1.2, n_cells), 0.35, 1.0).astype(np.float32)
    # Physiological resting sarcomere length: ~2.05 - 2.30 um
    cell_sarc_period = (2.16 * (1.0 + 0.065 * trait_rng.normal(0.0, 1.0, n_cells))).astype(np.float32)
    cell_sarc_phase = trait_rng.uniform(0.0, 2.0 * math.pi, n_cells).astype(np.float32)
    # Longitudinal myofibril sub-bundle width (~1.5 - 2.2 um)
    cell_myo_period = trait_rng.uniform(1.45, 2.15, n_cells).astype(np.float32)
    cell_myo_phase = trait_rng.uniform(0.0, 2.0 * math.pi, n_cells).astype(np.float32)

    # Nuclei: ~28% binucleate tandem pairs, clear oval proportions matching cardio_phase
    cell_binucleate = trait_rng.random(n_cells) < 0.28
    nuc_off_par = trait_rng.normal(0.0, 2.4, n_cells).astype(np.float32)
    nuc_off_perp = trait_rng.normal(0.0, 0.42, n_cells).astype(np.float32)
    nuc_rx = (cell_width * trait_rng.uniform(0.95, 1.26, n_cells)).astype(np.float32)
    nuc_ry = (cell_width * trait_rng.uniform(0.46, 0.62, n_cells)).astype(np.float32)

    # Up to 3 crisp dark circular nucleoli per nuclear lobe (independent for lobe 1 & lobe 2)
    def _nucl_coords():
        u1 = trait_rng.uniform(-0.42, 0.42, n_cells).astype(np.float32)
        v1 = trait_rng.uniform(-0.34, 0.34, n_cells).astype(np.float32)
        # Keep nucleolus 2 separated from nucleolus 1
        ang2 = trait_rng.uniform(0.0, 2.0 * math.pi, n_cells)
        rad2 = trait_rng.uniform(0.28, 0.52, n_cells)
        u2 = np.clip(u1 + rad2 * np.cos(ang2), -0.52, 0.52).astype(np.float32)
        v2 = np.clip(v1 + rad2 * np.sin(ang2) * 0.75, -0.42, 0.42).astype(np.float32)
        has2 = (trait_rng.random(n_cells) < 0.68).astype(np.float32)
        u3 = trait_rng.uniform(-0.45, 0.45, n_cells).astype(np.float32)
        v3 = trait_rng.uniform(-0.35, 0.35, n_cells).astype(np.float32)
        has3 = (trait_rng.random(n_cells) < 0.24).astype(np.float32)
        return u1, v1, u2, v2, has2, u3, v3, has3

    nucl_a = _nucl_coords()
    nucl_b = _nucl_coords()

    cell_cx43_expr = np.clip(
        trait_rng.lognormal(0.0, 0.26, n_cells), 0.52, 1.65
    ).astype(np.float32)

    return {
        "n_cells": n_cells,
        "centers": centers,
        "cell_radius": float(cell_radius),
        "r_perp_base": float(r_perp_base),
        "orientation": cell_orientation,
        "cos": cell_cos,
        "sin": cell_sin,
        "aspect": cell_aspect,
        "width": cell_width,
        "curv": cell_curv,
        "has_branch": has_branch,
        "br_side": br_side,
        "br_cos": br_cos,
        "br_sin": br_sin,
        "br_off_par": br_off_par,
        "expr_gcamp": cell_expr_gcamp,
        "phase_den": cell_phase_den,
        "sarc_vis": cell_sarc_vis,
        "sarc_period": cell_sarc_period,
        "sarc_phase": cell_sarc_phase,
        "myo_period": cell_myo_period,
        "myo_phase": cell_myo_phase,
        "binucleate": cell_binucleate,
        "nuc_off_par": nuc_off_par,
        "nuc_off_perp": nuc_off_perp,
        "nuc_rx": nuc_rx,
        "nuc_ry": nuc_ry,
        "nucl_a": nucl_a,
        "nucl_b": nucl_b,
        "cx43_expr": cell_cx43_expr,
    }


def build_tissue_atlas(
    atlas_size: int,
    world_size: float,
    cells: dict,
    seed: int,
) -> dict[str, np.ndarray]:
    """Build 1024x1024 geometric & structural cardiomyocyte syncytium atlas.

    Sarcomeric Z-discs are NOT baked into static intensity; instead, the atlas
    stores exact myofibril coordinates (u_par, u_perp_defl) and structural
    masks so render.py evaluates dynamic live sarcomere shortening & Z-depth
    sectioning directly into OpticalPathField and GCaMP6f!
    """
    A = atlas_size
    W = float(world_size)
    px_per_um = A / W
    n_cells = cells["n_cells"]

    # ── 1. Multi-scale curvilinear warp field (world um) ──
    warp_rng = np.random.default_rng(seed + 222)

    def _octave(ng: int, sig: float) -> np.ndarray:
        n = warp_rng.normal(0.0, 1.0, (ng, ng)).astype(np.float32)
        n = cv2.GaussianBlur(n, (5, 5), sig)
        return cv2.resize(n, (A, A), interpolation=cv2.INTER_CUBIC)

    wx = _octave(7, 1.1) * 1.0 + _octave(16, 1.1) * 0.45 + _octave(36, 1.0) * 0.18
    wy = _octave(7, 1.1) * 1.0 + _octave(16, 1.1) * 0.45 + _octave(36, 1.0) * 0.18
    warp_amp_um = 2.8
    wx *= warp_amp_um / (float(np.std(wx)) + 1e-6)
    wy *= warp_amp_um / (float(np.std(wy)) + 1e-6)

    coords_1d = (np.arange(A, dtype=np.float32) + 0.5) / px_per_um
    yy_um, xx_um = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    xw_um = (xx_um + wx).astype(np.float32)
    yw_um = (yy_um + wy).astype(np.float32)

    # ── 2. Spatial hash grid + fast Numba multi-core curved cell assignment ──
    cx = cells["centers"][:, 0].astype(np.float32)
    cy = cells["centers"][:, 1].astype(np.float32)
    inv_l = (1.0 / (cells["aspect"] * cells["width"])).astype(np.float32)
    inv_w = (1.0 / cells["width"]).astype(np.float32)

    grid_n = 12
    grid_inv_cell = float(grid_n) / W
    cell_grid_head = np.full((grid_n, grid_n), -1, dtype=np.int32)
    cell_grid_next = np.full(n_cells, -1, dtype=np.int32)
    for cid in range(n_cells):
        gx = min(grid_n - 1, max(0, int(cx[cid] * grid_inv_cell)))
        gy = min(grid_n - 1, max(0, int(cy[cid] * grid_inv_cell)))
        cell_grid_next[cid] = cell_grid_head[gy, gx]
        cell_grid_head[gy, gx] = cid

    labels = np.empty((A, A), dtype=np.int16)
    d1_map = np.empty((A, A), dtype=np.float32)
    d2_map = np.empty((A, A), dtype=np.float32)
    u_par_map = np.empty((A, A), dtype=np.float32)
    u_perp_map = np.empty((A, A), dtype=np.float32)

    parallel_ranges(
        A,
        _assign_cells_rows,
        A, xw_um, yw_um,
        cx, cy, cells["cos"], cells["sin"], inv_l, inv_w, cells["curv"],
        cells["has_branch"], cells["br_side"], cells["br_cos"], cells["br_sin"], cells["br_off_par"],
        cell_grid_head, cell_grid_next, grid_n, grid_inv_cell,
        labels, d1_map, d2_map, u_par_map, u_perp_map,
        min_per_worker=64,
        align=16,
    )

    gap = np.maximum(d2_map - d1_map, 0.0).astype(np.float32)

    # ── 3. Multi-scale biological noise textures ──
    tex_rng = np.random.default_rng(seed + 333)
    fine_noise = cv2.GaussianBlur(
        cv2.resize(tex_rng.normal(0.0, 1.0, (384, 384)).astype(np.float32),
                   (A, A), interpolation=cv2.INTER_CUBIC),
        (0, 0), 0.75,
    )
    med_noise = cv2.GaussianBlur(
        cv2.resize(tex_rng.normal(0.0, 1.0, (112, 112)).astype(np.float32),
                   (A, A), interpolation=cv2.INTER_CUBIC),
        (0, 0), 1.4,
    )
    coarse_noise = _octave(22, 1.2)
    fine_noise /= float(np.std(fine_noise)) + 1e-6
    med_noise /= float(np.std(med_noise)) + 1e-6
    coarse_noise /= float(np.std(coarse_noise)) + 1e-6

    # ── 4. Organic strap/ribbon margins + narrow interstitial ECM clefts ──
    # Realistic ~10% narrow interstitial clefts where diverging bundles part
    # (gives genuine elongated branching myocyte silhouettes in GCaMP & phase,
    #  NOT a flat sealed Voronoi tile wall!)
    seam_w = np.clip(0.080 + 0.032 * med_noise, 0.042, 0.135)
    cleft_bf = _smoothstep(0.0, seam_w, gap)
    cleft_gc = _smoothstep(0.0, seam_w * 0.85, gap)

    pocket_thresh = 1.62 + 0.24 * np.tanh(coarse_noise * 0.90 + 0.35 * med_noise)
    reach = _smoothstep(pocket_thresh, pocket_thresh - 0.24, d1_map)

    cell_mask_bf = (cleft_bf * reach).astype(np.float32)
    # In widefield GCaMP, tightly apposed intra-bundle cell seams stay soft (~62% floor,
    # eliminating harsh black Voronoi ink lines) while true interstitial clefts go dark!
    cell_mask_gc = ((0.62 + 0.38 * cleft_gc) * reach).astype(np.float32)

    # Cell soma dome thickness + subtle per-cell refractive thickness diversity
    soma_dome = np.exp(-0.42 * (d1_map ** 1.45)).astype(np.float32)
    per_cell_den = cells["phase_den"][labels]
    cell_opl = np.clip(0.96 + 0.19 * per_cell_den, 0.62, 1.38).astype(np.float32)
    T_body = (0.80 + 0.20 * cleft_bf) * reach * (0.58 + 0.42 * soma_dome) * cell_opl

    # ── 5. Oval & binucleate nuclei, nuclear rim, 1-3 crisp nucleoli & myofibril deflection ──
    is_bi = cells["binucleate"][labels]
    rx_map = np.where(is_bi, cells["nuc_rx"][labels] * 0.80, cells["nuc_rx"][labels])
    ry_map = np.where(is_bi, cells["nuc_ry"][labels] * 0.86, cells["nuc_ry"][labels])
    off_p = cells["nuc_off_par"][labels]
    off_n = cells["nuc_off_perp"][labels]
    bi_shift = cells["nuc_rx"][labels] * 1.12

    du_single = (u_par_map - off_p) / np.maximum(rx_map, 1.6)
    dv_single = (u_perp_map - off_n) / np.maximum(ry_map, 1.1)
    r2_single = du_single * du_single + dv_single * dv_single

    du_bi1 = (u_par_map - (off_p - bi_shift)) / np.maximum(rx_map, 1.6)
    du_bi2 = (u_par_map - (off_p + bi_shift)) / np.maximum(rx_map, 1.6)
    r2_bi1 = du_bi1 * du_bi1 + dv_single * dv_single
    r2_bi2 = du_bi2 * du_bi2 + dv_single * dv_single
    use_lobe2 = is_bi & (r2_bi2 < r2_bi1)
    r2_bi = np.minimum(r2_bi1, r2_bi2)
    du_bi = np.where(r2_bi2 < r2_bi1, du_bi2, du_bi1)

    nuc_r2 = np.where(is_bi, r2_bi, r2_single)
    nuc_du = np.where(is_bi, du_bi, du_single)
    nuc_dv = dv_single
    nuc_r = (np.sqrt(np.maximum(nuc_r2, 0.0)) + 0.042 * fine_noise).astype(np.float32)

    inner_safe = _smoothstep(0.03, 0.16, gap) * reach
    nuc_bf = (_smoothstep(1.03, 0.78, nuc_r) * inner_safe).astype(np.float32)
    # Soft widefield oval nuclear exclusion for GCaMP6f
    nuc_gcamp = cv2.GaussianBlur(
        (_smoothstep(1.16, 0.56, nuc_r) * inner_safe).astype(np.float32), (0, 0), 1.5
    )
    # Delicate, sharp nuclear envelope membrane rim (authentic phase contrast, not thick black marker)
    nuc_rim = (np.exp(-((nuc_r - 0.98) / 0.065) ** 2) * inner_safe).astype(np.float32)

    # 1-3 sharp circular dark nucleoli per nuclear lobe (independent for binucleate lobes!)
    na = cells["nucl_a"]
    nb = cells["nucl_b"]
    n1_u = np.where(use_lobe2, nb[0][labels], na[0][labels])
    n1_v = np.where(use_lobe2, nb[1][labels], na[1][labels])
    n2_u = np.where(use_lobe2, nb[2][labels], na[2][labels])
    n2_v = np.where(use_lobe2, nb[3][labels], na[3][labels])
    has2 = np.where(use_lobe2, nb[4][labels], na[4][labels])
    n3_u = np.where(use_lobe2, nb[5][labels], na[5][labels])
    n3_v = np.where(use_lobe2, nb[6][labels], na[6][labels])
    has3 = np.where(use_lobe2, nb[7][labels], na[7][labels])

    # Circular in physical world coordinates (scale by rx/ry aspect ratio)
    asp_n = np.maximum(rx_map / np.maximum(ry_map, 0.5), 1.0)
    d_n1 = ((nuc_du - n1_u) * asp_n) ** 2 + (nuc_dv - n1_v) ** 2
    d_n2 = ((nuc_du - n2_u) * asp_n) ** 2 + (nuc_dv - n2_v) ** 2
    d_n3 = ((nuc_du - n3_u) * asp_n) ** 2 + (nuc_dv - n3_v) ** 2
    nucl1 = np.exp(-d_n1 / 0.068)
    nucl2 = np.exp(-d_n2 / 0.052) * has2
    nucl3 = np.exp(-d_n3 / 0.042) * has3
    nucleolus = (np.maximum(np.maximum(nucl1, nucl2), nucl3) * nuc_bf).astype(np.float32)

    # Smooth deflection of myofibril bundles around the oval nucleus!
    # Myofibrils naturally bow outward around the nucleus and rejoin at the poles.
    sign_v = np.where(u_perp_map >= off_n, 1.0, -1.0).astype(np.float32)
    deflect = sign_v * (0.48 * ry_map) * np.exp(-0.78 * np.minimum(nuc_r2, 12.0))
    u_perp_defl = (u_perp_map - deflect + 0.55 * med_noise).astype(np.float32)

    # ── 6. Perinuclear mitochondrial granules, refractile micro-vesicles & interstitial ECM ──
    # Dense clusters tucked at longitudinal nuclear poles & narrow inter-bundle channels
    perinuc_zone = (
        _smoothstep(0.86, 1.12, nuc_r)
        * _smoothstep(3.40, 1.45, nuc_r)
        * _smoothstep(1.65, 0.70, np.abs(nuc_dv))
        * cell_mask_bf
    ).astype(np.float32)
    inter_zone = ((1.0 - reach) * 0.85 + (1.0 - cleft_bf) * reach * 0.55).astype(np.float32)

    gran_rng = np.random.default_rng(seed + 5151)
    gran_hi = gran_rng.normal(0.0, 1.0, (A, A)).astype(np.float32)
    gran_hi = cv2.GaussianBlur(gran_hi, (3, 3), 0.68)
    gran_hi /= float(np.std(gran_hi)) + 1e-6

    gran_med = cv2.resize(
        gran_rng.normal(0.0, 1.0, (A // 2, A // 2)).astype(np.float32),
        (A, A), interpolation=cv2.INTER_LINEAR,
    )
    gran_med = cv2.GaussianBlur(gran_med, (3, 3), 0.72)
    gran_med /= float(np.std(gran_med)) + 1e-6

    gran_dark = (
        _smoothstep(0.55, 1.85, gran_hi) * perinuc_zone * 1.15
        + _smoothstep(0.90, 2.15, gran_hi) * inter_zone * 0.90
        + _smoothstep(1.15, 2.35, gran_hi) * cell_mask_bf * (1.0 - nuc_bf) * 0.42
        + _smoothstep(1.05, 2.25, gran_med) * perinuc_zone * 0.55
    ).astype(np.float32)

    gran_bright = (
        _smoothstep(1.35, 2.45, -gran_hi) * perinuc_zone * 1.10
        + _smoothstep(1.45, 2.55, -gran_hi) * inter_zone * 0.85
        + _smoothstep(1.85, 2.85, -gran_hi) * cell_mask_bf * (1.0 - nuc_bf) * 0.35
    ).astype(np.float32)

    # Sparse bright phase-refractile apical droplets / culture micro-blebs
    blebs = np.zeros((A, A), dtype=np.float32)
    for _ in range(16):
        bx = int(gran_rng.integers(16, A - 16))
        by = int(gran_rng.integers(16, A - 16))
        br = int(gran_rng.integers(2, 4))
        cv2.circle(blebs, (bx, by), br, float(gran_rng.uniform(0.55, 1.0)), -1, cv2.LINE_AA)
    blebs = cv2.GaussianBlur(blebs, (0, 0), 0.85)

    # ── 7. Longitudinal myofibril bundles & sarcomere parameters (per pixel) ──
    # Longitudinal myofibril tracks are precomputed using deflected u_perp_defl;
    # transverse Z-disc sarcomeres are evaluated LIVE in render.py with real
    # dynamic systolic shortening!
    myo_per = cells["myo_period"][labels]
    myo_ph = cells["myo_phase"][labels]
    myo_strands = (
        0.62 * np.sin((2.0 * math.pi / myo_per) * u_perp_defl + myo_ph)
        + 0.38 * np.sin((2.0 * math.pi / (myo_per * 1.61)) * u_perp_defl + 1.7 * myo_ph)
    ).astype(np.float32)

    bundle_env = np.clip(0.78 + 0.42 * np.tanh(med_noise * 0.85), 0.30, 1.25).astype(np.float32)
    cyto_no_nuc = (cell_mask_bf * (1.0 - 0.92 * nuc_bf)).astype(np.float32)
    myofibrils = (myo_strands * bundle_env * cyto_no_nuc).astype(np.float32)
    myo_ridge = np.clip(0.55 + 0.45 * myo_strands, 0.05, 1.0).astype(np.float32)

    # Sarcomere amplitude envelope & slight lateral sub-bundle register stagger
    # (adjacent myofibril sub-bundles have realistic subtle Z-disc stagger)
    sarc_amp = (cells["sarc_vis"][labels] * bundle_env * myo_ridge * cyto_no_nuc).astype(np.float32)
    sarc_u_eff = (u_par_map + 0.24 * fine_noise + 0.16 * myo_strands).astype(np.float32)
    sarc_inv_period = (1.0 / cells["sarc_period"][labels]).astype(np.float32)
    sarc_phase_map = cells["sarc_phase"][labels].astype(np.float32)

    # Soft intercellular seam & elevated fiber-margin rim
    soft_seam = (np.exp(-((gap / 0.055) ** 2)) * reach * (0.55 + 0.45 * np.tanh(med_noise))).astype(np.float32)
    dT_x = cv2.Sobel(T_body, cv2.CV_32F, 1, 0, ksize=3)
    dT_y = cv2.Sobel(T_body, cv2.CV_32F, 0, 1, ksize=3)
    edge_glint = (
        np.exp(-((gap / 0.075) ** 2))
        * reach
        * _smoothstep(0.10, 0.85, np.hypot(dT_x, dT_y) * 2.4 + 0.38 * med_noise + 0.30 * per_cell_den)
    ).astype(np.float32)

    # ── 8. Base static OPD / Absorb / Scatter layers (sarcomeres added LIVE in render.py) ──
    # Calibrated specifically for TransmittedOpticsEngine ("phase", "dic", "brightfield", "darkfield")
    # so phase-contrast matches cardio_phase reference!
    #
    # Key physical balance in Zernike positive phase contrast:
    #   - Interstitial ECM stays close to monolayer baseline (~0.38) with granular texture
    #     so narrow inter-bundle channels look organic mid-gray rather than glowing white cracks.
    #   - Nuclei are smooth translucent mid-gray (very gentle -0.035 OPD shift vs soma) with
    #     a thin delicate nuclear envelope rim and crisp phase-dark circular nucleoli.
    #   - Transverse Z-disc striations (computed live in render.py) dominate fine myofibril relief!
    opd_base = (
        0.38 * (1.0 - reach) * (1.0 + 0.18 * fine_noise + 0.14 * med_noise)
        + 0.54 * T_body
        - 0.075 * soft_seam
        + 0.065 * myofibrils
        - 0.038 * nuc_bf  # smooth slightly lighter mid-gray nucleoplasm (never chalk-white!)
        + 0.022 * nuc_bf * fine_noise
        + 0.088 * nuc_rim
        + 0.42 * nucleolus
        + 0.22 * gran_dark
        - 0.16 * gran_bright
        + 0.13 * edge_glint
        + 0.36 * blebs
        + cyto_no_nuc * (0.024 * med_noise + 0.016 * fine_noise)
    ).astype(np.float32)
    np.clip(opd_base, 0.0, None, out=opd_base)

    # Basal myofibril layer (peaking at z = -0.7 um) and apical granule/bleb layer (z = +1.0 um)
    # stored separately for fine Z-stage optical sectioning!
    opd_apical = (0.14 * gran_dark - 0.12 * gran_bright + 0.34 * blebs).astype(np.float32)

    abs_base = (
        0.045 * T_body
        + 0.072 * soft_seam
        + 0.068 * nuc_rim
        + 0.44 * nucleolus
        + 0.22 * gran_dark
        + 0.07 * blebs
    ).astype(np.float32)
    np.clip(abs_base, 0.0, None, out=abs_base)

    scat_base = (
        0.14 * soft_seam
        + 0.12 * nuc_rim
        + 0.42 * nucleolus
        + 0.38 * gran_dark
        + 0.48 * gran_bright
        + 0.24 * edge_glint
        + 0.52 * blebs
        + 0.14 * inter_zone * np.clip(fine_noise, 0.0, 2.0)
    ).astype(np.float32)
    np.clip(scat_base, 0.0, None, out=scat_base)

    # ── 9. Base GCaMP6f cytoplasmic mask (live sarcomeres added in render.py) ──
    expr_map = cells["expr_gcamp"][labels]
    cyto_profile = (0.58 + 0.42 * soma_dome) * cell_mask_gc
    cyto_tex = np.clip(
        1.0
        + 0.18 * myo_strands * (1.0 - 0.85 * nuc_gcamp)
        + 0.12 * med_noise
        + 0.05 * fine_noise
        - 0.08 * gran_dark,
        0.42,
        1.58,
    )
    # Clear soft oval nuclear exclusion (~68% dimmer inside nucleus, never a hard pinhole)
    nuc_excl = 1.0 - (0.68 + 0.05 * np.tanh(fine_noise * 0.6)) * nuc_gcamp
    gcamp_cyto = (cyto_profile * expr_map * cyto_tex * nuc_excl).astype(np.float32)
    gcamp_sarc_gain = (
        cyto_profile * expr_map * nuc_excl * cells["sarc_vis"][labels] * bundle_env * myo_ridge
    ).astype(np.float32)

    # ── 10. Discrete pinpoint stepped Cx43 intercalated disc plaques (Mode 2) ──
    # Compute boundary normal alignment with cell long axis -> end-to-end intercalated discs!
    gx = cv2.Sobel(gap, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gap, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy) + 1e-6
    nx = gx / gmag
    ny = gy / gmag
    cell_dir_x = cells["cos"][labels]
    cell_dir_y = cells["sin"][labels]
    end_align = np.abs(nx * cell_dir_x + ny * cell_dir_y).astype(np.float32)

    mem_rng = np.random.default_rng(seed + 444)
    cx_expr = cells["cx43_expr"][labels]

    # Locate candidate pixels strictly ON true curved end-to-end intercalated disc seams
    idisc_mask = (gap < 0.055) & (reach > 0.50) & (end_align > 0.52)
    lat_mask = (gap < 0.045) & (reach > 0.58) & (end_align <= 0.46)

    id_ys, id_xs = np.nonzero(idisc_mask)
    lt_ys, lt_xs = np.nonzero(lat_mask)

    px_list = []
    py_list = []
    rad_list = []
    amp_list = []

    # Sample tiny razor-sharp pinpoint Cx43 gap-junction plaques strictly along
    # the actual stepped curved intercalated disc boundaries (matching cardio_fluo!).
    if len(id_xs) > 0:
        n_id_dots = min(2200, max(700, len(id_xs) // 6))
        id_idx = mem_rng.choice(len(id_xs), size=n_id_dots, replace=False)
        for idx_a in id_idx:
            qx = float(id_xs[idx_a]) + float(mem_rng.normal(0.0, 0.55))
            qy = float(id_ys[idx_a]) + float(mem_rng.normal(0.0, 0.55))
            expr_v = float(cx_expr[id_ys[idx_a], id_xs[idx_a]])
            if 2.0 <= qx < A - 2.0 and 2.0 <= qy < A - 2.0:
                px_list.append(qx)
                py_list.append(qy)
                # Tiny pinpoint plaques (0.65 - 1.10 atlas px = 0.32 - 0.55 um sigma!)
                rad_list.append(float(mem_rng.uniform(0.65, 1.12)))
                amp_list.append(float(mem_rng.uniform(125.0, 245.0)) * expr_v)

    # Sparse delicate lateral Cx43 puncta along side borders
    if len(lt_xs) > 0:
        n_lat = min(650, max(200, len(lt_xs) // 40))
        lat_idx = mem_rng.choice(len(lt_xs), size=n_lat, replace=False)
        for idx_l in lat_idx:
            qx = float(lt_xs[idx_l]) + float(mem_rng.normal(0.0, 0.50))
            qy = float(lt_ys[idx_l]) + float(mem_rng.normal(0.0, 0.50))
            expr_v = float(cx_expr[lt_ys[idx_l], lt_xs[idx_l]])
            if 2.0 <= qx < A - 2.0 and 2.0 <= qy < A - 2.0:
                px_list.append(qx)
                py_list.append(qy)
                rad_list.append(float(mem_rng.uniform(0.55, 0.92)))
                amp_list.append(float(mem_rng.uniform(45.0, 115.0)) * expr_v)

    # Rare tiny intracellular trafficking puncta
    n_ves = max(100, int(n_cells * 0.8))
    vys = mem_rng.integers(4, A - 4, n_ves)
    vxs = mem_rng.integers(4, A - 4, n_ves)
    for vy, vx in zip(vys, vxs):
        if cell_mask_bf[vy, vx] > 0.5 and nuc_bf[vy, vx] < 0.25:
            px_list.append(float(vx))
            py_list.append(float(vy))
            rad_list.append(float(mem_rng.uniform(0.55, 0.88)))
            amp_list.append(float(mem_rng.uniform(28.0, 65.0)) * float(cx_expr[vy, vx]))

    cx43_puncta = np.zeros((A, A), dtype=np.float32)
    if px_list:
        _splat_cx43_puncta(
            cx43_puncta,
            np.asarray(px_list, dtype=np.float32),
            np.asarray(py_list, dtype=np.float32),
            np.asarray(rad_list, dtype=np.float32),
            np.asarray(amp_list, dtype=np.float32),
        )

    # Very faint N-cadherin seam trace strictly at end-to-end discs (no glowing outlines!)
    lateral_seam = (
        np.exp(-((gap / 0.045) ** 2))
        * reach
        * (0.06 + 0.22 * _smoothstep(0.52, 0.86, end_align))
        * (0.45 + 0.55 * _smoothstep(0.1, 1.3, fine_noise))
    ).astype(np.float32)

    mem_atlas = (
        cx43_puncta
        + lateral_seam * cx_expr * 16.0
        + cell_mask_bf * cx_expr * 1.4 * (1.0 - 0.55 * nuc_gcamp)
    ).astype(np.float32)
    # Delicate diffraction halo strictly around pinpoint plaques (keeps dots crisp & discrete!)
    mem_atlas = mem_atlas + 0.08 * _blur(mem_atlas, 0.9 * px_per_um)
    mem_atlas = np.clip(4.0 + mem_atlas, 0.0, 250.0).astype(np.float32)

    # ── 11. Local intracellular axial shortening vector (pulls cell ends toward soma) ──
    # Combined with the 2D continuum viscoelastic mesh (ux, uy) in render.py!
    pull_mag = np.clip(
        u_par_map / (cells["aspect"][labels] * cells["width"][labels] + 1e-4),
        -1.0, 1.0,
    ).astype(np.float32)
    pull_x = _blur(pull_mag * cell_dir_x * cell_mask_bf, 2.4 * px_per_um).astype(np.float32)
    pull_y = _blur(pull_mag * cell_dir_y * cell_mask_bf, 2.4 * px_per_um).astype(np.float32)

    return {
        "labels": labels,
        "opd_base": opd_base,
        "opd_apical": opd_apical,
        "abs_base": abs_base,
        "scat_base": scat_base,
        "sarc_amp": sarc_amp,
        "sarc_u_eff": sarc_u_eff,
        "sarc_inv_period": sarc_inv_period,
        "sarc_phase": sarc_phase_map,
        "perinuc_zone": perinuc_zone,
        "gran_dark": gran_dark,
        "gran_bright": gran_bright,
        "gcamp_cyto": gcamp_cyto,
        "gcamp_sarc_gain": gcamp_sarc_gain,
        "mem_atlas": mem_atlas,
        "pull_x": pull_x,
        "pull_y": pull_y,
    }
