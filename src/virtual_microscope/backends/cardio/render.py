"""Fast live viewport compositor for beating cardiomyocytes.

Evaluates live mechanical pullback (2D continuum viscoelastic displacement
+ local intracellular axial shortening), live dynamic Z-disc sarcomere
shortening during systole, subtle cytoplasmic organelle/mitochondrial
shimmer, and fine Z-stage optical sectioning across all channels in exact
mechanical registration:
  - OpticalPathField(opd, absorb, scatter) -> Phase, DIC, Brightfield, Darkfield
  - Mode 1 (GCaMP6f) -> striated cytoplasmic Ca2+ waves + oval nuclear exclusion
  - Mode 2 (Cx43) -> discrete pinpoint stepped intercalated disc plaques

All Numba kernels use @njit(nogil=True, cache=True) and dispatch across CPU
cores via virtual_microscope.pipeline.threading_utils.parallel_ranges.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges


@njit(nogil=True, cache=True)
def _reflect_coord(v: float, lim: float) -> tuple[float, float]:
    """Triangle-wave mirror reflection into [0, lim], returning (val, sign)."""
    if lim <= 1e-6:
        return 0.0, 1.0
    period = 2.0 * lim
    m = v - math.floor(v / period) * period
    if m <= lim:
        return m, 1.0
    return period - m, -1.0


@njit(nogil=True, cache=True)
def _sample_bilinear(arr: np.ndarray, fx: float, fy: float) -> float:
    """Clamped bilinear interpolation on a 2D float32 array."""
    H, W = arr.shape
    if fx <= 0.0:
        fx = 0.0
    elif fx >= W - 1.0001:
        fx = W - 1.0001
    if fy <= 0.0:
        fy = 0.0
    elif fy >= H - 1.0001:
        fy = H - 1.0001
    x0 = int(fx)
    y0 = int(fy)
    tx = fx - x0
    ty = fy - y0
    v00 = arr[y0, x0]
    v10 = arr[y0, x0 + 1]
    v01 = arr[y0 + 1, x0]
    v11 = arr[y0 + 1, x0 + 1]
    return (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty


@njit(nogil=True, cache=True)
def _sample_same_cell_u(
    u_arr: np.ndarray, labels: np.ndarray, fx: float, fy: float
) -> tuple[float, int, int]:
    """Smooth bilinear sample of u_par within the same cell (zero 40x staircasing)."""
    H, W = u_arr.shape
    if fx <= 0.0:
        fx = 0.0
    elif fx >= W - 1.0001:
        fx = W - 1.0001
    if fy <= 0.0:
        fy = 0.0
    elif fy >= H - 1.0001:
        fy = H - 1.0001
    x0 = int(fx)
    y0 = int(fy)
    tx = fx - x0
    ty = fy - y0
    iy_n = y0 + 1 if ty >= 0.5 else y0
    ix_n = x0 + 1 if tx >= 0.5 else x0
    c00 = labels[y0, x0]
    if (
        labels[y0, x0 + 1] == c00
        and labels[y0 + 1, x0] == c00
        and labels[y0 + 1, x0 + 1] == c00
    ):
        v00 = u_arr[y0, x0]
        v10 = u_arr[y0, x0 + 1]
        v01 = u_arr[y0 + 1, x0]
        v11 = u_arr[y0 + 1, x0 + 1]
        val = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
        return val, iy_n, ix_n
    return u_arr[iy_n, ix_n], iy_n, ix_n


@njit(nogil=True, cache=True)
def _compose_transmitted_rows(
    y_start: int,
    y_end: int,
    out_w: int,
    x0: float,
    y0: float,
    inv_scale: float,
    world_size: float,
    px_per_um: float,
    mirror_tile: bool,
    sim_time: float,
    dz_focus: float,
    ux_vp: np.ndarray,
    uy_vp: np.ndarray,
    tension_vp: np.ndarray,
    eps_par_vp: np.ndarray,
    labels: np.ndarray,
    opd_base: np.ndarray,
    opd_apical: np.ndarray,
    abs_base: np.ndarray,
    scat_base: np.ndarray,
    sarc_amp: np.ndarray,
    sarc_u_eff: np.ndarray,
    sarc_inv_period: np.ndarray,
    sarc_phase: np.ndarray,
    perinuc_zone: np.ndarray,
    pull_x: np.ndarray,
    pull_y: np.ndarray,
    out_opd: np.ndarray,
    out_abs: np.ndarray,
    out_scat: np.ndarray,
) -> None:
    """Compose live mechanically deformed OpticalPathField with dynamic sarcomere shortening."""
    A_lim = float(opd_base.shape[0] - 1)
    # Fine Z-depth axial sectioning weights (monolayer thickness ~4 um)
    # Mid-plane (sarcomeres, nuclei) peaks at z = 0.0 um; apical granules peak at z = +1.0 um
    w_mid = math.exp(-0.09 * dz_focus * dz_focus)
    w_apical = math.exp(-0.14 * (dz_focus - 1.0) * (dz_focus - 1.0)) - math.exp(-0.14)
    # Subtle continuous cytoplasmic organelle micro-shimmer phase
    t_j1 = sim_time * 3.7
    t_j2 = sim_time * 5.1

    TWO_PI = 6.283185307179586

    for r in range(y_start, y_end):
        wy_raw = y0 + (r + 0.5) * inv_scale
        if mirror_tile:
            wy_base, sy_sgn = _reflect_coord(wy_raw, world_size)
        else:
            wy_base = wy_raw
            sy_sgn = 1.0

        for c in range(out_w):
            wx_raw = x0 + (c + 0.5) * inv_scale
            if mirror_tile:
                wx_base, sx_sgn = _reflect_coord(wx_raw, world_size)
            else:
                wx_base = wx_raw
                sx_sgn = 1.0

            # Mechanical state at viewport pixel
            ten = tension_vp[r, c]
            ep = eps_par_vp[r, c]

            # 1. Continuum viscoelastic tissue pullback (world um):
            #    Lagrangian material point at current position x came from x - u(x, t)
            dux = ux_vp[r, c] * sx_sgn
            duy = uy_vp[r, c] * sy_sgn

            # Initial lookup to get local intracellular axial pull vector
            ax0 = (wx_base - dux) * px_per_um
            ay0 = (wy_base - duy) * px_per_um
            if ax0 < 0.0:
                ax0 = 0.0
            elif ax0 > A_lim:
                ax0 = A_lim
            if ay0 < 0.0:
                ay0 = 0.0
            elif ay0 > A_lim:
                ay0 = A_lim

            # 2. Local intracellular axial shortening toward cell center (~1.35 um at full systole)
            if ten > 0.008:
                plx = _sample_bilinear(pull_x, ax0, ay0)
                ply = _sample_bilinear(pull_y, ax0, ay0)
                ax = ax0 + (ten * 2.15 * plx) * px_per_um
                ay = ay0 + (ten * 2.15 * ply) * px_per_um
            else:
                ax = ax0
                ay = ay0

            # 3. Subtle live cytoplasmic organelle/mitochondrial jitter in perinuclear zones
            p_zone = _sample_bilinear(perinuc_zone, ax, ay)
            if p_zone > 0.05:
                jx = 0.22 * p_zone * math.sin(t_j1 + 0.31 * ax + 0.19 * ay)
                jy = 0.22 * p_zone * math.cos(t_j2 - 0.23 * ax + 0.29 * ay)
                ax += jx
                ay += jy

            if ax < 0.0:
                ax = 0.0
            elif ax > A_lim:
                ax = A_lim
            if ay < 0.0:
                ay = 0.0
            elif ay > A_lim:
                ay = A_lim

            # Sample static structural fields at mechanically deformed atlas point
            opd = _sample_bilinear(opd_base, ax, ay)
            ab = _sample_bilinear(abs_base, ax, ay)
            sc = _sample_bilinear(scat_base, ax, ay)

            # Fine Z-focus apical vesicle / bleb prominence shift
            if abs(w_apical) > 0.005:
                opd += w_apical * _sample_bilinear(opd_apical, ax, ay)

            # 4. LIVE dynamic sarcomeric Z-disc striations with real systolic shortening!
            #    Resting sarcomere length L0 ~ 2.16 um; shortens by up to ~15% during systole
            #    (and passively pre-stretches slightly ahead of incoming wave where ep > 0).
            sa = _sample_bilinear(sarc_amp, ax, ay)
            if sa > 0.01:
                sarc_len_mult = 1.0 - 0.14 * ten + 0.16 * ep
                if sarc_len_mult < 0.78:
                    sarc_len_mult = 0.78
                elif sarc_len_mult > 1.12:
                    sarc_len_mult = 1.12

                # Smooth bilinear u_par within the same cell (laser-crisp at 20x/40x/100x!)
                u_loc, iy_n, ix_n = _sample_same_cell_u(sarc_u_eff, labels, ax, ay)
                inv_p = sarc_inv_period[iy_n, ix_n] / sarc_len_mult
                ph0 = sarc_phase[iy_n, ix_n]
                arg = TWO_PI * u_loc * inv_p + ph0

                # Crisp multi-harmonic Z-disc profile: narrow high-OPD dark Z-lines + I-band relief
                z_wave = (
                    0.64 * math.sin(arg)
                    + 0.27 * math.sin(2.0 * arg - 0.35)
                    + 0.09 * math.sin(3.0 * arg)
                )
                # Enhanced Z-disc optical density as myofibrils thicken during systole
                sarc_gain = (1.0 + 0.24 * ten) * w_mid
                s_val = sa * z_wave * sarc_gain
                opd += 0.205 * s_val + 0.055 * ten * sa
                if s_val > 0.0:
                    ab += 0.088 * s_val
                    sc += 0.095 * s_val

            # Systolic cell thickening (incompressibility: shortening axially thickens z-OPL slightly)
            if ten > 0.008:
                opd *= 1.0 + 0.09 * ten

            if opd < 0.0:
                opd = 0.0
            if ab < 0.0:
                ab = 0.0
            if sc < 0.0:
                sc = 0.0

            out_opd[r, c] = opd
            out_abs[r, c] = ab
            out_scat[r, c] = sc


@njit(nogil=True, cache=True)
def _compose_gcamp_rows(
    y_start: int,
    y_end: int,
    out_w: int,
    x0: float,
    y0: float,
    inv_scale: float,
    world_size: float,
    px_per_um: float,
    mirror_tile: bool,
    amp_mult: float,
    ux_vp: np.ndarray,
    uy_vp: np.ndarray,
    tension_vp: np.ndarray,
    eps_par_vp: np.ndarray,
    ca_vp: np.ndarray,
    cell_ca_arr: np.ndarray,
    labels: np.ndarray,
    gcamp_cyto: np.ndarray,
    gcamp_sarc_gain: np.ndarray,
    sarc_u_eff: np.ndarray,
    sarc_inv_period: np.ndarray,
    sarc_phase: np.ndarray,
    pull_x: np.ndarray,
    pull_y: np.ndarray,
    out_sig: np.ndarray,
) -> None:
    """Compose live mechanically deformed GCaMP6f photon field with dynamic sarcomeres."""
    A_lim = float(gcamp_cyto.shape[0] - 1)
    H_a, W_a = labels.shape
    TWO_PI = 6.283185307179586

    for r in range(y_start, y_end):
        wy_raw = y0 + (r + 0.5) * inv_scale
        if mirror_tile:
            wy_base, sy_sgn = _reflect_coord(wy_raw, world_size)
        else:
            wy_base = wy_raw
            sy_sgn = 1.0

        for c in range(out_w):
            wx_raw = x0 + (c + 0.5) * inv_scale
            if mirror_tile:
                wx_base, sx_sgn = _reflect_coord(wx_raw, world_size)
            else:
                wx_base = wx_raw
                sx_sgn = 1.0

            ten = tension_vp[r, c]
            ep = eps_par_vp[r, c]
            dux = ux_vp[r, c] * sx_sgn
            duy = uy_vp[r, c] * sy_sgn

            ax0 = (wx_base - dux) * px_per_um
            ay0 = (wy_base - duy) * px_per_um
            if ax0 < 0.0:
                ax0 = 0.0
            elif ax0 > A_lim:
                ax0 = A_lim
            if ay0 < 0.0:
                ay0 = 0.0
            elif ay0 > A_lim:
                ay0 = A_lim

            if ten > 0.008:
                plx = _sample_bilinear(pull_x, ax0, ay0)
                ply = _sample_bilinear(pull_y, ax0, ay0)
                ax = ax0 + (ten * 2.15 * plx) * px_per_um
                ay = ay0 + (ten * 2.15 * ply) * px_per_um
                if ax < 0.0:
                    ax = 0.0
                elif ax > A_lim:
                    ax = A_lim
                if ay < 0.0:
                    ay = 0.0
                elif ay > A_lim:
                    ay = A_lim
            else:
                ax = ax0
                ay = ay0

            iy_n = int(ay + 0.5)
            ix_n = int(ax + 0.5)
            if iy_n < 0:
                iy_n = 0
            elif iy_n >= H_a:
                iy_n = H_a - 1
            if ix_n < 0:
                ix_n = 0
            elif ix_n >= W_a:
                ix_n = W_a - 1

            cid = labels[iy_n, ix_n]
            # Smooth continuous wave blended with subtle cell-coherent soma average
            wave = 0.80 * ca_vp[r, c] + 0.20 * cell_ca_arr[cid]
            # Visible resting baseline F0 (~14% of peak) + vivid systolic transient
            ca_level = 0.14 + 1.08 * wave * amp_mult

            cyto = _sample_bilinear(gcamp_cyto, ax, ay)
            sg = _sample_bilinear(gcamp_sarc_gain, ax, ay)
            if sg > 0.005:
                sarc_len_mult = 1.0 - 0.14 * ten + 0.16 * ep
                if sarc_len_mult < 0.78:
                    sarc_len_mult = 0.78
                elif sarc_len_mult > 1.12:
                    sarc_len_mult = 1.12
                u_loc, _, _ = _sample_same_cell_u(sarc_u_eff, labels, ax, ay)
                inv_p = sarc_inv_period[iy_n, ix_n] / sarc_len_mult
                ph0 = sarc_phase[iy_n, ix_n]
                arg = TWO_PI * u_loc * inv_p + ph0
                z_wave = 0.72 * math.sin(arg) + 0.28 * math.sin(2.0 * arg - 0.35)
                cyto += 0.38 * sg * z_wave

            if cyto < 0.0:
                cyto = 0.0
            out_sig[r, c] = cyto * ca_level


@njit(nogil=True, cache=True)
def _compose_cx43_rows(
    y_start: int,
    y_end: int,
    out_w: int,
    x0: float,
    y0: float,
    inv_scale: float,
    world_size: float,
    px_per_um: float,
    mirror_tile: bool,
    ux_vp: np.ndarray,
    uy_vp: np.ndarray,
    tension_vp: np.ndarray,
    mem_atlas: np.ndarray,
    pull_x: np.ndarray,
    pull_y: np.ndarray,
    out_mem: np.ndarray,
) -> None:
    """Compose mechanically deformed Cx43 intercalated disc fluorescence."""
    A_lim = float(mem_atlas.shape[0] - 1)

    for r in range(y_start, y_end):
        wy_raw = y0 + (r + 0.5) * inv_scale
        if mirror_tile:
            wy_base, sy_sgn = _reflect_coord(wy_raw, world_size)
        else:
            wy_base = wy_raw
            sy_sgn = 1.0

        for c in range(out_w):
            wx_raw = x0 + (c + 0.5) * inv_scale
            if mirror_tile:
                wx_base, sx_sgn = _reflect_coord(wx_raw, world_size)
            else:
                wx_base = wx_raw
                sx_sgn = 1.0

            ten = tension_vp[r, c]
            dux = ux_vp[r, c] * sx_sgn
            duy = uy_vp[r, c] * sy_sgn

            ax0 = (wx_base - dux) * px_per_um
            ay0 = (wy_base - duy) * px_per_um
            if ax0 < 0.0:
                ax0 = 0.0
            elif ax0 > A_lim:
                ax0 = A_lim
            if ay0 < 0.0:
                ay0 = 0.0
            elif ay0 > A_lim:
                ay0 = A_lim

            if ten > 0.008:
                plx = _sample_bilinear(pull_x, ax0, ay0)
                ply = _sample_bilinear(pull_y, ax0, ay0)
                ax = ax0 + (ten * 2.15 * plx) * px_per_um
                ay = ay0 + (ten * 2.15 * ply) * px_per_um
                if ax < 0.0:
                    ax = 0.0
                elif ax > A_lim:
                    ax = A_lim
                if ay < 0.0:
                    ay = 0.0
                elif ay > A_lim:
                    ay = A_lim
            else:
                ax = ax0
                ay = ay0

            out_mem[r, c] = _sample_bilinear(mem_atlas, ax, ay)


def compose_transmitted_fields(
    out_h: int,
    out_w: int,
    x0: float,
    y0: float,
    scale: float,
    world_size: float,
    atlas_size: int,
    mirror_tile: bool,
    sim_time: float,
    dz_focus: float,
    ux_vp: np.ndarray,
    uy_vp: np.ndarray,
    tension_vp: np.ndarray,
    eps_par_vp: np.ndarray,
    atlas: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch multi-core transmitted OpticalPathField composition."""
    opd = np.empty((out_h, out_w), dtype=np.float32)
    absorb = np.empty((out_h, out_w), dtype=np.float32)
    scatter = np.empty((out_h, out_w), dtype=np.float32)
    inv_scale = 1.0 / float(scale)
    px_per_um = float(atlas_size) / float(world_size)

    parallel_ranges(
        out_h,
        _compose_transmitted_rows,
        out_w, float(x0), float(y0), inv_scale, float(world_size), px_per_um,
        bool(mirror_tile), float(sim_time), float(dz_focus),
        ux_vp, uy_vp, tension_vp, eps_par_vp,
        atlas["labels"],
        atlas["opd_base"], atlas["opd_apical"], atlas["abs_base"], atlas["scat_base"],
        atlas["sarc_amp"], atlas["sarc_u_eff"], atlas["sarc_inv_period"], atlas["sarc_phase"],
        atlas["perinuc_zone"], atlas["pull_x"], atlas["pull_y"],
        opd, absorb, scatter,
        min_per_worker=64,
        align=16,
    )
    return opd, absorb, scatter


def compose_gcamp_field(
    out_h: int,
    out_w: int,
    x0: float,
    y0: float,
    scale: float,
    world_size: float,
    atlas_size: int,
    mirror_tile: bool,
    amp_mult: float,
    ux_vp: np.ndarray,
    uy_vp: np.ndarray,
    tension_vp: np.ndarray,
    eps_par_vp: np.ndarray,
    ca_vp: np.ndarray,
    cell_ca_arr: np.ndarray,
    atlas: dict[str, np.ndarray],
) -> np.ndarray:
    """Dispatch multi-core GCaMP6f viewport photon field composition."""
    sig = np.empty((out_h, out_w), dtype=np.float32)
    inv_scale = 1.0 / float(scale)
    px_per_um = float(atlas_size) / float(world_size)

    parallel_ranges(
        out_h,
        _compose_gcamp_rows,
        out_w, float(x0), float(y0), inv_scale, float(world_size), px_per_um,
        bool(mirror_tile), float(amp_mult),
        ux_vp, uy_vp, tension_vp, eps_par_vp, ca_vp, cell_ca_arr,
        atlas["labels"], atlas["gcamp_cyto"], atlas["gcamp_sarc_gain"],
        atlas["sarc_u_eff"], atlas["sarc_inv_period"], atlas["sarc_phase"],
        atlas["pull_x"], atlas["pull_y"],
        sig,
        min_per_worker=64,
        align=16,
    )
    return sig


def compose_cx43_field(
    out_h: int,
    out_w: int,
    x0: float,
    y0: float,
    scale: float,
    world_size: float,
    atlas_size: int,
    mirror_tile: bool,
    ux_vp: np.ndarray,
    uy_vp: np.ndarray,
    tension_vp: np.ndarray,
    atlas: dict[str, np.ndarray],
) -> np.ndarray:
    """Dispatch multi-core Cx43 intercalated disc fluorescence composition."""
    mem = np.empty((out_h, out_w), dtype=np.float32)
    inv_scale = 1.0 / float(scale)
    px_per_um = float(atlas_size) / float(world_size)

    parallel_ranges(
        out_h,
        _compose_cx43_rows,
        out_w, float(x0), float(y0), inv_scale, float(world_size), px_per_um,
        bool(mirror_tile),
        ux_vp, uy_vp, tension_vp,
        atlas["mem_atlas"], atlas["pull_x"], atlas["pull_y"],
        mem,
        min_per_worker=64,
        align=16,
    )
    return mem
