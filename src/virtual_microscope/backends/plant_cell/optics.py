"""How a living leaf looks through the microscope: sprites, splats and shading.

Transmitted light is composed in log space.  Every object adds to two fields:

* ``od``  chlorophyll optical density (coloured by the stain's RGB extinction),
* ``g``   colourless log-gain from refraction: dark rims, bright lens centres,
          Becke fringes that flip sign through focus.

Because light passes *through* the leaf, overlapping chloroplasts simply add up
and get darker, whatever their depth.  Defocus is part of every object: each one
is drawn with the blur that belongs to its own height, from a bank of sprites
pre-blurred to increasing radii.  Strongly blurred objects go to coarser buffers
(they have no detail to lose), which keeps the second cell layer cheap.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from numba import njit

N_CHLORO_SHAPES = 28
N_NUCLEUS_SHAPES = 6

# Sprite pyramid: blur (in units of the disc radius), texture size
_LEVEL_BLUR = np.array([0.0, 0.035, 0.07, 0.13, 0.24, 0.42, 0.75, 1.3, 2.2, 3.6])
_LEVEL_SIZE = np.array([168, 120, 80, 56, 44, 40, 36, 36, 36, 36])
_LEVEL_EXT = 1.30 + 2.7 * _LEVEL_BLUR


# ── Sprite bank ──────────────────────────────────────────────────────────────


def _outline(rng: np.random.Generator, uu: np.ndarray, vv: np.ndarray, kind: str) -> np.ndarray:
    """Relative radius field (1 on the rim) of an irregular, not quite round disc."""
    if kind == "dividing":
        # Dumb-bell: a chloroplast in binary fission, common in growing leaves
        bend = rng.uniform(-0.12, 0.12)
        size = rng.uniform(0.60, 0.70, 2)
        lobes = [np.hypot(uu - sgn * 0.46, vv - bend * sgn) / q for sgn, q in zip((-1.0, 1.0), size)]
        return -np.log(np.exp(-9.0 * lobes[0]) + np.exp(-9.0 * lobes[1])) / 9.0 + 0.02
    stretch = 1.0 + (abs(rng.normal(0.0, 0.17)) if kind == "chloroplast" else 0.05)
    a = rng.uniform(0.0, np.pi)
    x, y = uu * np.cos(a) + vv * np.sin(a), -uu * np.sin(a) + vv * np.cos(a)
    x, y = x / stretch ** 0.5, y * stretch ** 0.5
    phi = np.arctan2(y, x)
    r = np.ones_like(uu)
    for k in range(2, 7):
        r += rng.normal(0.0, 0.15 / k ** 1.6) * np.cos(k * phi + rng.uniform(0.0, 2.0 * np.pi))
    return np.hypot(x, y) / np.maximum(r, 0.4)


def _dots(shape: tuple[int, int], xy: np.ndarray, amp: np.ndarray, sigma: float) -> np.ndarray:
    """Many small Gaussian spots: sub-pixel impulses followed by one blur."""
    img = np.zeros(shape, dtype=np.float32)
    x0, y0 = np.floor(xy[:, 0]).astype(int), np.floor(xy[:, 1]).astype(int)
    fx, fy = xy[:, 0] - x0, xy[:, 1] - y0
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            ok = (x0 + dx >= 0) & (x0 + dx < shape[1]) & (y0 + dy >= 0) & (y0 + dy < shape[0])
            np.add.at(img, (y0[ok] + dy, x0[ok] + dx), (amp * wx * wy)[ok])
    s = max(sigma, 0.35)
    return cv2.GaussianBlur(img, (0, 0), s) * np.float32(2.0 * np.pi * s * s)


def _scatter_points(rng: np.random.Generator, n: int, radius: float, spacing: float) -> np.ndarray:
    pts: list[np.ndarray] = []
    for _ in range(n * 12):
        q = rng.uniform(-radius, radius, 2)
        if np.hypot(*q) < radius and all(np.hypot(*(q - p)) > spacing for p in pts):
            pts.append(q)
            if len(pts) >= n:
                break
    return np.array(pts)


@lru_cache(maxsize=1)
def sprite_bank() -> tuple[np.ndarray, np.ndarray]:
    """All sprites, flattened: ``(texels[N, 3], level_offset)``.

    Texel channels are ``(density, rim, lens)``: density is chlorophyll (or
    chromatin) seen through the disc, rim the refraction loss at its edge and
    granules, lens the focus-dependent phase term.
    """
    rng = np.random.default_rng(20260731)
    chunks: list[np.ndarray] = []
    offs = np.zeros((N_CHLORO_SHAPES + N_NUCLEUS_SHAPES, len(_LEVEL_BLUR)), dtype=np.int64)
    total = 0
    for v in range(N_CHLORO_SHAPES + N_NUCLEUS_SHAPES):
        nucleus = v >= N_CHLORO_SHAPES
        kind = "nucleus" if nucleus else ("dividing" if v == 3 else "chloroplast")
        seed = int(rng.integers(1 << 31))
        n_dots = int(rng.integers(26, 40)) if nucleus else int(rng.integers(38, 62))
        pts = _scatter_points(rng, n_dots, 0.80, 0.10 if nucleus else 0.135)
        dot_amp = rng.uniform(0.45, 1.0, len(pts))
        dot_size = rng.uniform(0.045, 0.078, len(pts)) * (1.5 if nucleus else 1.0)
        starch = rng.uniform(-0.45, 0.45, (int(rng.choice([0, 0, 0, 0, 1, 2])), 2)) if not nucleus else np.empty((0, 2))
        starch_r = rng.uniform(0.10, 0.20, len(starch))
        contrast = rng.uniform(0.50, 0.95)
        cloud_p = rng.uniform(0.0, 2.0 * np.pi, (5, 3))
        cloud_k = rng.normal(0.0, 3.0, (5, 2))
        for lv, (blur, size, ext) in enumerate(zip(_LEVEL_BLUR, _LEVEL_SIZE, _LEVEL_EXT)):
            px = size / (2.0 * ext)                      # texels per radius
            axis = (np.arange(size) + 0.5) / px - ext
            uu, vv = np.meshgrid(axis, axis)
            rho = _outline(np.random.default_rng(seed), uu, vv, kind)
            soft = np.clip((1.0 - rho) * px * 0.9 + 0.5, 0.0, 1.0)
            body = np.clip(1.0 - rho * rho, 0.0, 1.0)
            cloud = sum(np.sin(uu * k[0] + vv * k[1] + p[0]) for k, p in zip(cloud_k, cloud_p)) / 5.0
            spots = np.zeros((size, size), dtype=np.float32)
            for lo, hi in ((0.0, 0.062), (0.062, 0.09), (0.09, 1.0)):
                sel = (dot_size >= lo) & (dot_size < hi)
                if sel.any():
                    spots += _dots((size, size), (pts[sel] + ext) * px - 0.5, dot_amp[sel], dot_size[sel].mean() * px)
            if nucleus:
                # Reticulate plant chromatin: fine chromocentres on a cloudy ground
                dens = body ** 0.45 * soft * (0.55 + 0.20 * cloud + 0.75 * np.clip(spots, 0.0, 1.0))
                rim = -0.34 * np.exp(-((rho - 0.95) / 0.080) ** 2) + 0.12 * np.exp(-((rho - 1.12) / 0.08) ** 2) - 0.16 * body ** 0.5 * (1.0 + 0.5 * cloud) - 0.14 * spots * soft
                lens = 0.55 * body ** 0.7
            else:
                # Grana: stacks of thylakoids, the dark grains in the green disc
                # The rounded margin bends light outwards: a soft dark edge that takes
                # its colour from the disc, and a thin bright line around it.
                dens = body ** 0.42 * soft * (0.62 + 0.13 * cloud + contrast * np.clip(spots, 0.0, 1.15))
                dens += 0.10 * soft * np.exp(-((rho - 0.92) / 0.10) ** 2)
                rim = -0.58 * np.exp(-((rho - 0.955) / 0.080) ** 2) + 0.20 * body - 0.10 * spots * soft
                rim += 0.26 * np.exp(-((rho - 1.13) / 0.075) ** 2)
                for q, r in zip(starch, starch_r):
                    d = np.hypot((uu - q[0]) * 1.25, vv - q[1]) / r
                    hole = 1.0 / (1.0 + d ** 6)
                    dens *= 1.0 - 0.45 * hole
                    rim += 0.12 * np.exp(-(d / 0.7) ** 2) - 0.16 * np.exp(-((d - 1.0) / 0.25) ** 2)
                lens = body ** 0.7
            wide = max(0.16, 0.6 * blur)
            tex = np.stack([dens, rim, lens], axis=-1).astype(np.float32)
            broad = cv2.GaussianBlur(tex[..., 2], (0, 0), max(0.5, wide * px))
            tex[..., 2] = tex[..., 2] - broad            # band-passed: light is only redistributed
            if blur > 0.0:
                tex = cv2.GaussianBlur(tex, (0, 0), max(0.3, blur * px))
            # Fade to zero at the sprite border so no square is ever visible
            edge = np.clip((ext - np.hypot(uu, vv)) / (0.12 * ext), 0.0, 1.0)
            tex *= edge[..., None].astype(np.float32)
            offs[v, lv] = total
            total += size * size
            chunks.append(tex.reshape(-1, 3))
    return np.concatenate(chunks).astype(np.float32), offs


# ── Splatting kernels ────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def splat_discs(
    od, g, scale, x0, y0, pos, height, rad, thk, nrm3, psi, strain, shape_id, amp_od, amp_g,
    focus, psf, slope, dof, lens_gain, lo_px, hi_px, bank, offs, l_blur, l_size, l_ext,
):
    """Draw lens-shaped bodies of any orientation into ``od`` and ``g``.

    A flat ellipsoid tilted against the optical axis projects to an ellipse whose
    light path grows as it turns edge-on; blur is folded into the ellipse axes so
    that the total absorption is conserved at every tilt and focus.  Only bodies
    whose blur (in full-resolution pixels) lies in ``[lo_px, hi_px)`` are drawn.
    ``lo_px``/``hi_px`` are given for this buffer's own ``scale``.
    """
    h, w = od.shape
    n_lev = l_blur.shape[0]
    for i in range(pos.shape[0]):
        if amp_od[i] == 0.0 and amp_g[i] == 0.0:
            continue
        a, c = rad[i], thk[i]
        cx, cy = (pos[i, 0] - x0) * scale - 0.5, (pos[i, 1] - y0) * scale - 0.5
        dz = height[i] - focus
        far = slope * (math.sqrt(dz * dz + dof * dof) - dof)
        sig2 = psf * psf + far * far
        sig_px = math.sqrt(sig2) * scale
        if sig_px < lo_px or sig_px >= hi_px:
            continue
        reach = (1.4 * a + 3.2 * math.sqrt(sig2)) * scale + 2.0
        if cx < -reach or cy < -reach or cx > w + reach or cy > h + reach:
            continue
        m2 = nrm3[i, 0] ** 2 + nrm3[i, 1] ** 2
        b2 = a * a * (1.0 - m2) + c * c * m2
        b = math.sqrt((0.2 * b2 + sig2) / (0.2 + sig2 / (a * a)))
        ml = math.sqrt(m2) + 1e-9
        ux, uy = nrm3[i, 0] / ml, nrm3[i, 1] / ml
        k = (b - a)
        s00, s01, s11 = a + k * ux * ux, k * ux * uy, a + k * uy * uy
        q0, q1 = strain[i, 0], strain[i, 1]
        t00 = s00 * (1.0 + q0) + s01 * q1
        t01 = s00 * q1 + s01 * (1.0 - q0)
        t10 = s01 * (1.0 + q0) + s11 * q1
        t11 = s01 * q1 + s11 * (1.0 - q0)
        cs, sn = math.cos(psi[i]), math.sin(psi[i])
        m00, m01 = (t00 * cs + t01 * sn) * scale, (-t00 * sn + t01 * cs) * scale
        m10, m11 = (t10 * cs + t11 * sn) * scale, (-t10 * sn + t11 * cs) * scale
        det = m00 * m11 - m01 * m10
        if abs(det) < 1e-9:
            continue
        i00, i01, i10, i11 = m11 / det, -m01 / det, -m10 / det, m00 / det
        # Neighbouring blur levels are mixed, so focusing never steps
        s = math.sqrt(sig2) / a
        lv = 0
        while lv < n_lev - 2 and s > l_blur[lv + 1]:
            lv += 1
        f = (s - l_blur[lv]) / (l_blur[lv + 1] - l_blur[lv])
        f = 0.0 if f < 0.0 else (1.0 if f > 1.0 else f)
        ext = l_ext[lv + 1] if f > 0.0 else l_ext[lv]
        hx = ext * math.sqrt(m00 * m00 + m01 * m01)
        hy = ext * math.sqrt(m10 * m10 + m11 * m11)
        px0, px1 = max(0, int(cx - hx)), min(w - 1, int(cx + hx) + 1)
        py0, py1 = max(0, int(cy - hy)), min(h - 1, int(cy + hy) + 1)
        path = (a * c / b) / 2.4
        k_od = amp_od[i] * path
        k_g = amp_g[i] * (0.65 + 0.35 * a / b)
        tilt = 0.50 / (a * scale)
        k_l = amp_g[i] * lens_gain * (dz / (abs(dz) + 5.0)) * (0.6 + 0.4 * a / b)
        for py in range(py0, py1 + 1):
            dy = py - cy
            for px in range(px0, px1 + 1):
                dx = px - cx
                u = i00 * dx + i01 * dy
                v = i10 * dx + i11 * dy
                if u * u + v * v >= ext * ext:
                    continue
                d = 0.0
                r = 0.0
                q = 0.0
                for z in range(2):
                    wl = (1.0 - f) if z == 0 else f
                    if wl <= 0.0:
                        continue
                    L = lv + z
                    sz = l_size[L]
                    e = l_ext[L]
                    tu = (u + e) * sz / (2.0 * e) - 0.5
                    tv = (v + e) * sz / (2.0 * e) - 0.5
                    if tu < 0.0 or tv < 0.0 or tu >= sz - 1.001 or tv >= sz - 1.001:
                        continue
                    iu, iv = int(tu), int(tv)
                    fu, fv = tu - iu, tv - iv
                    o = offs[shape_id[i], L] + iv * sz + iu
                    w0, w1 = wl * (1.0 - fu) * (1.0 - fv), wl * fu * (1.0 - fv)
                    w2, w3 = wl * (1.0 - fu) * fv, wl * fu * fv
                    d += w0 * bank[o, 0] + w1 * bank[o + 1, 0] + w2 * bank[o + sz, 0] + w3 * bank[o + sz + 1, 0]
                    r += w0 * bank[o, 1] + w1 * bank[o + 1, 1] + w2 * bank[o + sz, 1] + w3 * bank[o + sz + 1, 1]
                    q += w0 * bank[o, 2] + w1 * bank[o + 1, 2] + w2 * bank[o + sz, 2] + w3 * bank[o + sz + 1, 2]
                od[py, px] += k_od * d
                # Slightly oblique illumination: the rim facing the lamp is brighter
                g[py, px] += k_g * (r + abs(r) * tilt * -(0.55 * dx + 0.83 * dy)) + k_l * q


@njit(cache=True, nogil=True, fastmath=True)
def splat_dots(out, scale, x0, y0, xyz, size, amp, focus, psf, slope, dof):
    """Tiny round bodies; out of focus they spread out and fade."""
    h, w = out.shape
    for i in range(xyz.shape[0]):
        if amp[i] == 0.0 or size[i] <= 0.0:
            continue
        cx, cy = (xyz[i, 0] - x0) * scale - 0.5, (xyz[i, 1] - y0) * scale - 0.5
        dz = xyz[i, 2] - focus
        far = slope * (math.sqrt(dz * dz + dof * dof) - dof)
        s2 = size[i] * size[i] * 0.36
        sig2 = s2 + psf * psf + far * far
        a = amp[i] * s2 / sig2
        if abs(a) < 0.0015:
            continue
        sp = math.sqrt(sig2) * scale
        r = 2.8 * sp
        if cx < -r or cy < -r or cx > w + r or cy > h + r:
            continue
        inv = 0.5 / (sp * sp)
        for y in range(max(0, int(cy - r) + 1), min(h - 1, int(cy + r)) + 1):
            for x in range(max(0, int(cx - r) + 1), min(w - 1, int(cx + r)) + 1):
                q = ((x - cx) ** 2 + (y - cy) ** 2) * inv
                if q < 3.92:
                    out[y, x] += a * (math.exp(-q) - 0.0198)


@njit(cache=True, nogil=True, fastmath=True)
def splat_lines(out, scale, x0, y0, a, b, amp_a, amp_b, sigma):
    """Soft lines, combined with ``max`` so that joints of a polyline do not add up."""
    h, w = out.shape
    for i in range(a.shape[0]):
        if amp_a[i] <= 0.002 and amp_b[i] <= 0.002:
            continue
        ax, ay = (a[i, 0] - x0) * scale - 0.5, (a[i, 1] - y0) * scale - 0.5
        bx, by = (b[i, 0] - x0) * scale - 0.5, (b[i, 1] - y0) * scale - 0.5
        s = sigma[i] * scale
        r = 2.7 * s
        px0, px1 = max(0, int(min(ax, bx) - r) + 1), min(w - 1, int(max(ax, bx) + r))
        py0, py1 = max(0, int(min(ay, by) - r) + 1), min(h - 1, int(max(ay, by) + r))
        if px0 > px1 or py0 > py1:
            continue
        ex, ey = bx - ax, by - ay
        ll = ex * ex + ey * ey + 1e-9
        inv = 0.5 / (s * s)
        # Only walk the band around a slanting line, not its whole bounding box
        slant = abs(ey) > 2.0
        slope = ex / ey if slant else 0.0
        half = r * math.sqrt(ll) / abs(ey) if slant else 0.0
        for y in range(py0, py1 + 1):
            xa, xb = px0, px1
            if slant:
                xm = ax + (y - ay) * slope
                xa, xb = max(px0, int(xm - half)), min(px1, int(xm + half) + 1)
            for x in range(xa, xb + 1):
                qx, qy = x - ax, y - ay
                t = (qx * ex + qy * ey) / ll
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                dx, dy = qx - t * ex, qy - t * ey
                q = (dx * dx + dy * dy) * inv
                if q < 3.65:
                    # (1 - q/8)^8: a bell without the cost of exp()
                    e = 1.0 - 0.125 * q
                    e *= e
                    e *= e
                    v = (amp_a[i] + (amp_b[i] - amp_a[i]) * t) * (e * e - 0.0077)
                    if v > out[y, x]:
                        out[y, x] = v


# ── Static structure: walls ──────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def _taps(first, step, n, size, wrap):
    """Catmull-Rom weights and source samples for ``n`` positions ``first + i * step``."""
    at, wt = np.empty((n, 4), np.int64), np.empty((n, 4), np.float32)
    for i in range(n):
        p = first + i * step
        j = math.floor(p)
        f = p - j
        wt[i, 0] = ((-0.5 * f + 1.0) * f - 0.5) * f
        wt[i, 1] = (1.5 * f - 2.5) * f * f + 1.0
        wt[i, 2] = ((-1.5 * f + 2.0) * f + 0.5) * f
        wt[i, 3] = (0.5 * f - 0.5) * f * f
        for k in range(4):
            q = j - 1 + k
            at[i, k] = q % size if wrap else min(max(q, 0), size - 1)
    return at, wt


@njit(cache=True, nogil=True, fastmath=True)
def enlarge(src, x0, y0, step, h, w, wrap=False):
    """Smoothly enlarged part of a map: ``out[i, j] = src(y0 + i * step, x0 + j * step)``.

    Unlike the cubic filter of OpenCV this one keeps straight slopes straight.
    The shading of the walls follows the slope of the distance map, where the
    ripples of the other filter show up as a grid of map pixels.
    """
    ax, wx = _taps(x0, step, w, src.shape[1], wrap)
    ay, wy = _taps(y0, step, h, src.shape[0], wrap)
    out = np.empty((h, w), np.float32)
    rows = np.empty((4, w), np.float32)
    held = np.full(4, -1, np.int64)                    # source rows already enlarged sideways
    for i in range(h):
        for k in range(4):
            r = ay[i, k]
            if held[r & 3] != r:
                held[r & 3] = r
                for j in range(w):
                    rows[r & 3, j] = (wx[j, 0] * src[r, ax[j, 0]] + wx[j, 1] * src[r, ax[j, 1]]
                                      + wx[j, 2] * src[r, ax[j, 2]] + wx[j, 3] * src[r, ax[j, 3]])
        a, b, c, d = rows[ay[i, 0] & 3], rows[ay[i, 1] & 3], rows[ay[i, 2] & 3], rows[ay[i, 3] & 3]
        for j in range(w):
            out[i, j] = wy[i, 0] * a[j] + wy[i, 1] * b[j] + wy[i, 2] * c[j] + wy[i, 3] * d[j]
    return out


@njit(cache=True, nogil=True, fastmath=True)
def shade_walls(out, sdf, lean, lam2, lo, hi, gain, scale, sig, wall_tint, cell_tint, strength, gas_depth):
    """Log-transmission of one sheet of cell walls and the empty cells between.

    ``sdf`` is the distance to the inner wall face (>0 inside a cell), ``lean`` the
    same seen a little higher up in the leaf (walls are never exactly vertical),
    ``lam2`` the squared distance to the middle lamella, ``lo``/``hi`` slow and fine noise.
    Where three cells meet, the wall can split and hold a little gas: such
    intercellular spaces (deeper than ``gas_depth`` in the wall) look black.
    """
    h, w = sdf.shape
    w1, w2, w3 = 0.62, 0.85, 1.0
    s1, s2, s3 = math.sqrt(w1 * w1 + sig * sig), math.sqrt(w2 * w2 + sig * sig), math.sqrt(w3 * w3 + sig * sig)
    a1, a2, a3 = 0.40 * w1 / s1, 0.17 * w2 / s2, 0.075 * w3 / s3
    s4 = math.sqrt(1.5 * 1.5 + sig * sig)
    a4 = 0.13 * 1.5 / s4
    s5 = math.sqrt(0.45 * 0.45 + sig * sig)
    a5 = 0.13 * 0.45 / s5
    edge = 1.0 + sig
    for y in range(h):
        ya, yb = max(0, y - 1), min(h - 1, y + 1)
        for x in range(w):
            d = sdf[y, x]
            u = d / edge
            wall = 1.0 if u < -1.0 else (0.0 if u > 1.0 else 0.5 - 0.75 * u + 0.25 * u * u * u)
            v = 0.012 * lo[y, x] + 0.010 * hi[y, x]
            if abs(d) < 12.0:
                xa, xb = max(0, x - 1), min(w - 1, x + 1)
                # Slightly oblique illumination: one side of every wall is darker
                rel = ((sdf[y, xb] - sdf[y, xa]) * 0.55 + (sdf[yb, x] - sdf[ya, x]) * 0.83) * 0.5 * scale
                rel = -1.0 if rel < -1.0 else (1.0 if rel > 1.0 else rel)
                m = 1.0 + 0.34 * lo[y, x] + 0.10 * hi[y, x]
                m = 0.25 if m < 0.25 else m
                q = (d - 0.25) / s1
                if q * q < 12.0:
                    v -= a1 * m * (1.0 + 0.42 * rel) * math.exp(-0.5 * q * q)
                q = (d + 1.25) / s2
                if q * q < 12.0:
                    v += a2 * (1.0 - 0.50 * rel) * math.exp(-0.5 * q * q)
                q = (d - 2.1) / s3
                if q * q < 12.0:
                    v += a3 * m * (1.0 - 0.6 * rel) * math.exp(-0.5 * q * q)
                q = lean[y, x] / s4
                if q * q < 12.0:
                    v -= a4 * m * math.exp(-0.5 * q * q)
                q = max(lam2[y, x], 0.0) / (s5 * s5)
                if q < 12.0:
                    v -= a5 * (0.7 + 0.6 * lo[y, x]) * math.exp(-0.5 * q)
                if d > 0.0:
                    v -= 0.085 * math.exp(-d / 4.5)
            gas = (-d - gas_depth) / (0.7 + sig)
            if gas > 0.0 and lo[y, x] > 0.15:
                gas = min(gas, 1.0) * min((lo[y, x] - 0.15) * 3.0, 1.0)
                v -= 1.05 * gas * gas * (3.0 - 2.0 * gas) * 0.7 / (0.7 + sig)
            v *= strength
            cg = gain[y, x]
            for c in range(3):
                out[y, x, c] = v - strength * (wall * wall_tint[c] + (1.0 - wall) * cell_tint[c] * cg)


@njit(cache=True, nogil=True, fastmath=True)
def shade_calcofluor(out, sdf, lean, lam2, lo, hi, fib, sig):
    """Cellulose brightness: walls seen on edge glow, the flat cell faces barely do.

    ``fib`` is noise drawn out along the cell files, like the microfibrils; dye
    uptake is patchy, and primary pit fields leave thin dark gaps.
    """
    h, w = sdf.shape
    edge = 0.75 + sig
    for y in range(h):
        for x in range(w):
            d = sdf[y, x]
            u = (d + 0.1) / edge
            wall = 1.0 if u < -1.0 else (0.0 if u > 1.0 else 0.5 - 0.75 * u + 0.25 * u * u * u)
            ul = lean[y, x] / (edge + 1.3)
            soft = 1.0 if ul < -1.0 else (0.0 if ul > 1.0 else 0.5 - 0.75 * ul + 0.25 * ul * ul * ul)
            q = max(lam2[y, x], 0.0) / (0.5 + sig) ** 2
            mid = 0.24 * math.exp(-0.5 * q) if q < 16.0 else 0.0
            m = 1.0 + 0.24 * lo[y, x] + 0.10 * hi[y, x] + 0.13 * fib[y, x]
            pit = (hi[y, x] - 0.9) / 1.9
            pit = 0.0 if pit < 0.0 else (1.0 if pit > 1.0 else pit)
            m *= 1.0 - 0.60 * pit * pit * (3.0 - 2.0 * pit) / (1.0 + sig)
            m = 0.15 if m < 0.15 else m
            face = 0.052 + 0.016 * lo[y, x] + 0.010 * hi[y, x] + 0.020 * fib[y, x]
            glow = 0.11 * math.exp(-d / 4.0) if d > 0.0 else 0.11
            out[y, x] = wall * (0.80 - mid) * m + 0.22 * soft * m + face + glow


# ── Final composition ────────────────────────────────────────────────────────


def _exp_table() -> np.ndarray:
    return np.exp(-np.arange(4096, dtype=np.float32) / 512.0).astype(np.float32)


EXP_TABLE = _exp_table()


@njit(cache=True, nogil=True, fastmath=True)
def compose_transmitted(out, base, illum, od, g, stain, has_stain, eps, eps_stain, disp, table):
    """RGB image = illumination x static leaf x exp(-dyes) x refraction."""
    h, w = od.shape
    n = table.shape[0] - 1
    for y in range(h):
        for x in range(w):
            o = od[y, x]
            o = o / (1.0 + 0.10 * o)            # broadband light: absorption saturates
            q = g[y, x]
            q = q if q > -1.6 else -1.6
            for c in range(3):
                e = eps[c] * o - disp[c] * q - base[y, x, c]
                if has_stain:
                    e += eps_stain[c] * stain[y, x]
                k = int((e + 1.0) * 512.0)
                k = 0 if k < 0 else (n if k > n else k)
                v = illum[y, x, c] * 2.7182818 * table[k]
                # Gentle shoulder of the camera's tone curve
                if v > 205.0:
                    v = 205.0 + 45.0 * (1.0 - math.exp(-(v - 205.0) / 45.0))
                out[y, x, c] = np.uint8(v + 0.5)


@njit(cache=True, nogil=True, fastmath=True)
def add_camera_noise(img, pool, starts, read, shot, chroma):
    """Photon and read noise from a pool of normal deviates; fresh offsets every frame."""
    h, w, nc = img.shape
    s0, s1, s2, s3 = starts[0], starts[1], starts[2], starts[3]
    j = 0
    for y in range(h):
        for x in range(w):
            common = pool[s0 + j]
            for c in range(nc):
                v = float(img[y, x, c])
                z = common
                if chroma > 0.0:
                    z = 0.72 * common + chroma * pool[(s1 if c == 0 else (s2 if c == 1 else s3)) + j]
                v += z * math.sqrt(read * read + shot * v) + 0.5
                img[y, x, c] = 0 if v < 0.0 else (255 if v > 255.0 else np.uint8(v))
            j += 1


# ── Things that do not belong to the leaf ────────────────────────────────────


def _fractal(rng: np.random.Generator, n: int, scales: tuple[float, ...]) -> np.ndarray:
    out = np.zeros((n, n), dtype=np.float32)
    for s in scales:
        t = cv2.GaussianBlur(rng.standard_normal((n, n)).astype(np.float32), (0, 0), s)
        out += t / t.std() * s ** 0.5
    return out / out.std()


def debris_patch(rng: np.random.Generator, kind: str, n: int = 128) -> np.ndarray:
    """Log-transmission patch ``(n, n, 3)`` spanning [-1.3, 1.3] body radii."""
    ax = (np.arange(n) + 0.5) / n * 2.6 - 1.3
    uu, vv = np.meshgrid(ax, ax)
    out = np.zeros((n, n, 3), dtype=np.float32)
    if kind == "flake":
        f = _fractal(rng, n, (3.0, 7.0, 16.0))
        r = np.hypot(uu, vv * rng.uniform(1.0, 1.9))
        body = np.clip((0.62 + 0.20 * f - r) * 6.0, 0.0, 1.0)
        grain = np.clip(_fractal(rng, n, (1.2, 2.5)) - 0.4, 0.0, 2.0)
        edge = body - cv2.GaussianBlur(body, (0, 0), 2.2)
        tone = np.array([0.22, 0.34, 0.62]) * rng.uniform(0.55, 1.1)
        for c in range(3):
            out[..., c] = -body * tone[c] * (0.7 + 0.35 * grain + 0.25 * f) - 0.45 * np.abs(edge)
    elif kind == "cocconeis":
        # Flat oval diatom that sits glued to water plants
        r = np.hypot(uu, vv / 0.64)
        body = np.clip((0.96 - r) * 18.0, 0.0, 1.0)
        rim = np.exp(-((r - 0.95) / 0.045) ** 2)
        raphe = np.exp(-(vv / 0.022) ** 2) * (np.abs(uu) < 0.78)
        stria = 0.5 + 0.5 * np.cos(uu * 46.0 + 5.0 * vv * vv * np.sign(uu))
        plastid = np.clip((0.70 - np.hypot(uu + 0.06, vv / 0.60)) * 7.0, 0.0, 1.0)
        for c, t in enumerate((0.16, 0.30, 0.95)):
            out[..., c] = -0.34 * rim - body * (0.03 + 0.05 * stria) - 0.13 * raphe - plastid * t * 0.75
    elif kind == "navicula":
        # Boat-shaped diatom, two golden plastids along the girdle, gliding on its raphe
        half = 0.23 * np.clip(1.0 - np.abs(uu / 0.98) ** 2.3, 0.0, 1.0) ** 0.9
        d = (np.abs(vv) - half)
        body = np.clip(-d * 26.0 + 0.5, 0.0, 1.0) * (np.abs(uu) < 0.98)
        rim = np.exp(-(d / 0.020) ** 2) * (np.abs(uu) < 0.99)
        plastid = body * np.clip((np.abs(vv) - 0.045) * 22.0, 0.0, 1.0) * np.clip((0.72 - np.abs(uu)) * 8.0, 0.0, 1.0)
        drop = np.exp(-(((np.abs(uu) - 0.42) / 0.055) ** 2 + (vv / 0.05) ** 2))
        for c, t in enumerate((0.20, 0.42, 1.25)):
            out[..., c] = -0.42 * rim - 0.05 * body - plastid * t + 0.16 * drop
    elif kind == "filament":
        yy = vv - 0.28 * np.sin(uu * 1.7 + rng.uniform(0, 6)) - 0.1 * np.sin(uu * 4.1 + rng.uniform(0, 6))
        core = np.exp(-(yy / 0.028) ** 2) * np.clip((1.18 - np.abs(uu)) * 6.0, 0.0, 1.0)
        halo = np.exp(-(yy / 0.075) ** 2) * np.clip((1.18 - np.abs(uu)) * 6.0, 0.0, 1.0)
        for c in range(3):
            out[..., c] = 0.10 * core - 0.20 * (halo - core)
    elif kind == "bubble":
        # Trapped air: almost all light is refracted out of the objective except in
        # the middle, hence the notorious thick black ring
        wob = 1.0 + 0.012 * np.cos(2.0 * np.arctan2(vv, uu) + 1.0)
        r = np.hypot(uu, vv) / wob
        ring = np.clip((r - 0.70) / 0.17, 0.0, 1.0) * np.clip((1.0 - r) / 0.022, 0.0, 1.0)
        ring = ring * ring * (3.0 - 2.0 * ring)
        inner = np.exp(-((r - 0.665) / 0.030) ** 2)
        halo = np.exp(-((r - 1.035) / 0.030) ** 2)
        glint = np.exp(-((uu + 0.30) ** 2 + (vv + 0.34) ** 2) / 0.012)
        for c, t in enumerate((1.0, 1.03, 1.08)):
            out[..., c] = -3.1 * ring * t + 0.10 * inner + 0.16 * halo + 0.05 * glint * (r < 0.6)
    edge = np.clip((1.3 - np.maximum(np.abs(uu), np.abs(vv))) / 0.08, 0.0, 1.0)
    return (out * edge[..., None]).astype(np.float32)


def stamp_patch(
    out: np.ndarray, patch: np.ndarray, scale: float, x0: float, y0: float,
    x: float, y: float, radius: float, angle: float, sigma: float, gain: float = 1.0,
) -> None:
    """Add a debris patch (world position, radius, blur) to a log-transmission field."""
    h, w = out.shape[:2]
    n = patch.shape[0]
    k = radius * 2.6 / n * scale                       # output pixels per texel
    blur = sigma * scale / max(k, 1e-6)
    pre = 0.42 / k if k < 1.0 else 0.0                 # anti-aliasing when minified
    s = math.hypot(blur, pre)
    pad = int(min(3.0 * s, 1.5 * n)) + 1
    src = cv2.copyMakeBorder(patch, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    if s > 0.3:
        src = cv2.GaussianBlur(src, (0, 0), s)
    c, si = math.cos(angle) * k, math.sin(angle) * k
    m = 0.5 * src.shape[0] - 0.5
    px, py = (x - x0) * scale - 0.5, (y - y0) * scale - 0.5
    r = int(math.ceil(1.42 * (m + 1.0) * k)) + 2
    bx0, bx1 = max(0, int(px) - r), min(w, int(px) + r + 1)
    by0, by1 = max(0, int(py) - r), min(h, int(py) + r + 1)
    if bx0 >= bx1 or by0 >= by1:
        return
    mat = np.array([[c, -si, px - bx0 - c * m + si * m], [si, c, py - by0 - si * m - c * m]], dtype=np.float64)
    warped = cv2.warpAffine(
        src, mat, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    out[by0:by1, bx0:bx1] += gain * warped
