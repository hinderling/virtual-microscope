"""Distance-field rasteriser for rod-shaped cells.

Every pixel gets its exact depth inside the rod outline, so edges stay smooth at
any sub-pixel position. (Polygon filling rounds corners to a fraction of a pixel,
which shows as trembling edges once cells move slowly.) The same pass yields
coordinates in the body frame, which is where septum, nucleoids and cytoplasm
texture belong: they travel, turn and bend with the cell.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges

# Columns of the per-cell geometry table, in viewport pixels and radians
CX, CY, ANGLE, HALF_LEN, HALF_WID, BEND, PINCH, SEPTUM = range(8)
# Columns of the per-cell value table
V_BODY, V_RIM, V_TEX_SHIFT, V_TEX_PHASE, V_DNA, V_NUC_SEP, V_NUC_LEN, V_NUC_SKEW, V_COLD = range(9)


@njit(cache=True, nogil=True, inline="always")
def _cover(depth):
    """Fraction of a pixel covered by a shape whose edge is ``depth`` pixels away."""
    return min(max(depth + 0.5, 0.0), 1.0)


@njit(cache=True, nogil=True, inline="always")
def _tile(tile, u, v):
    """Bilinear sample of a square periodic tile whose side is a power of two."""
    n = tile.shape[0] - 1
    iu = int(np.floor(u))
    iv = int(np.floor(v))
    fu = u - iu
    fv = v - iv
    a = tile[iv & n, iu & n] * (1.0 - fu) + tile[iv & n, (iu + 1) & n] * fu
    b = tile[(iv + 1) & n, iu & n] * (1.0 - fu) + tile[(iv + 1) & n, (iu + 1) & n] * fu
    return a * (1.0 - fv) + b * fv


@njit(cache=True, nogil=True, inline="always")
def _lobe(u, v, uc, vc, half_len, half_wid):
    """Depth inside a small capsule lying along the body axis."""
    du = max(abs(u - uc) - max(half_len - half_wid, 0.0), 0.0)
    dv = v - vc
    return half_wid - np.sqrt(du * du + dv * dv)


@njit(cache=True, nogil=True)
def _raster_rows(
    row0, row1, geom, val, scale, rim_half, sep_half, tile_a, tile_b, tile_per_px, tex_on, nuclei,
    body, core, rim, septum, tex, nuc,
):
    h, w = body.shape
    cap = 2.0
    for c in range(geom.shape[0]):
        r0 = geom[c, HALF_WID]
        hl = geom[c, HALF_LEN]
        cx = geom[c, CX]
        cy = geom[c, CY]
        ca = np.cos(geom[c, ANGLE])
        sa = np.sin(geom[c, ANGLE])
        bh = max(hl - r0, 0.0)
        bend = geom[c, BEND]
        # The arc carries the whole length; its middle is the cell position
        curved = abs(bend) > 1e-3
        radius = 2.0 * hl / bend if curved else 0.0
        pinch = geom[c, PINCH]
        sept = geom[c, SEPTUM]
        wide = rim_half + cap
        sag = abs(hl * bend) * 0.25
        ex = abs(ca) * hl + abs(sa) * (r0 + sag) + wide
        ey = abs(sa) * hl + abs(ca) * (r0 + sag) + wide
        y0 = max(row0, int(np.floor(cy - ey)))
        y1 = min(row1, int(np.ceil(cy + ey)) + 1)
        x0 = max(0, int(np.floor(cx - ex)))
        x1 = min(w, int(np.ceil(cx + ex)) + 1)
        v_body = val[c, V_BODY]
        v_rim = val[c, V_RIM]
        mix_a = np.cos(val[c, V_TEX_PHASE])
        mix_b = np.sin(val[c, V_TEX_PHASE])
        # Inner shells only exist where the camera can resolve them
        has_mid = r0 >= 1.1
        has_core = r0 >= 1.6
        cold = val[c, V_COLD]
        blend = min(max(cold / 1.5, 0.0), 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        for py in range(y0, y1):
            for px in range(x0, x1):
                dx = px - cx
                dy = py - cy
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                if curved:
                    # Unroll the arc: u along it, v across it
                    s = 1.0 if radius > 0.0 else -1.0
                    q = radius - v
                    v = radius - s * np.sqrt(u * u + q * q)
                    u = radius * np.arctan(u / q)
                au = abs(u)
                over = max(au - bh, 0.0)
                depth = r0 - np.sqrt(over * over + v * v)
                if pinch > 0.0 and au < r0:
                    # Two daughter poles facing each other at the middle
                    e = r0 - au
                    poles = r0 - np.sqrt(e * e + v * v)
                    depth = depth + pinch * (min(poles, depth) - depth)
                if depth < -wide:
                    continue
                edge = v_rim * _cover(rim_half - abs(depth))
                if edge > rim[py, px]:
                    rim[py, px] = edge
                a = _cover(depth)
                if a <= 0.0:
                    continue
                inner = _cover(depth - 0.50 * r0) if has_core else 0.0
                t = 0.52 * a
                if has_mid:
                    t += 0.30 * _cover(depth - 0.22 * r0)
                t += 0.18 * inner
                t *= v_body
                first = t > body[py, px]
                if first:
                    body[py, px] = t
                if inner * v_body > core[py, px]:
                    core[py, px] = inner * v_body
                if sept > 0.0:
                    g = sept * _cover(sep_half - au) * a
                    if g > septum[py, px]:
                        septum[py, px] = g
                if tex_on and first:
                    tu = (u / scale + val[c, V_TEX_SHIFT]) * tile_per_px
                    tv = (v / scale) * tile_per_px
                    tex[py, px] = mix_a * _tile(tile_a, tu, tv) + mix_b * _tile(tile_b, tu, tv)
                if nuclei:
                    dna = val[c, V_DNA]
                    hw = max(0.85, 0.74 * r0)
                    ln = max(0.95, hl * val[c, V_NUC_LEN])
                    skew = val[c, V_NUC_SKEW]
                    g = 0.0
                    if blend < 1.0:
                        for side in (-1.0, 1.0):
                            uc = (side * val[c, V_NUC_SEP] + 0.025 * skew) * hl
                            vc = side * 0.08 * skew * r0
                            d = _lobe(u, v, uc, vc, ln, hw)
                            g = max(g, 0.55 * _cover(d) + 0.52 * _cover(d - 0.38 * hw))
                    if blend > 0.0:
                        # A filament keeps replicating its DNA without dividing: a row of
                        # nucleoids. Neighbouring counts are cross-faded while it grows.
                        want = 2.0 + cold
                        k0 = int(np.floor(want))
                        f = want - k0
                        row = 0.0
                        for m in range(2):
                            k = k0 + m
                            pitch = 1.56 * hl / k
                            slot = np.floor((u + 0.78 * hl) / pitch)
                            if slot >= 0 and slot < k:
                                uc = -0.78 * hl + (slot + 0.5) * pitch
                                lk = 0.36 * pitch
                                d = _lobe(u, v, uc, 0.0, lk, hw)
                                share = f if m == 1 else 1.0 - f
                                row += share * (0.55 * _cover(d) + 0.52 * _cover(d - 0.38 * hw))
                        g = (1.0 - blend) * g + blend * row
                    g *= dna
                    if g > nuc[py, px]:
                        nuc[py, px] = g


def rasterize(geom, val, scale, shape, rim_px, septum_px, tiles=None, tile_per_um=4.0, nuclei=False):
    """Paint all rods. Returns dict of float32 maps: body, core, rim, septum, tex, nuc."""
    h, w = shape
    maps = [np.zeros((h, w), dtype=np.float32) for _ in range(5)]
    nuc = np.zeros((h, w) if nuclei else (1, 1), dtype=np.float32)
    tex_on = tiles is not None
    tile_a, tile_b = tiles if tex_on else (np.zeros((2, 2), np.float32),) * 2
    if len(geom):
        parallel_ranges(
            h, _raster_rows, geom, val, float(scale), 0.5 * rim_px, 0.5 * septum_px,
            tile_a, tile_b, float(tile_per_um), tex_on, nuclei, *maps, nuc,
            min_per_worker=128,
        )
    body, core, rim, septum, tex = maps
    return {"body": body, "core": core, "rim": rim, "septum": septum, "tex": tex, "nuc": nuc}
