"""From anatomy to image: deformation field, layered sampling, refraction, dirt and noise.

A transmitted-light image of an unstained larva is mostly refraction. The shading kernel
therefore works on the optical path of three depth planes:

* steep slopes throw light out of the aperture (dark outlines, black swim-bladder rim),
* slightly oblique illumination turns slopes into relief,
* curvature focuses or spreads light out of focus (fringes that flip through focus),
* pigments, yolk and blood absorb with their own colour.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.zebrafish.anatomy import EYE, S, X0, Y0
from virtual_microscope.backends.zebrafish.textures import N, sstep, tex, tiles

# Deformation parameters (index into the vector passed to the kernels)
D_BEAT, D_GUT, D_GUT_PH, D_TAIL, D_SHORT, D_JAW, D_EYE, D_EDEMA, D_DX, D_DY, D_TAIL2 = range(11)
N_DEF = 11


# ── Living deformation of the whole body ─────────────────────────────────────

@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def displacement(x, y, p):
    """Smooth displacement (world units) of the tissue that rests at ``(x, y)``."""
    ux, uy = p[D_DX], p[D_DY]
    # Every heartbeat nudges throat, yolk front and gill region
    dx, dy = x - 223.0, y - 305.0
    g = np.exp(-(dx * dx + dy * dy) / 1500.0)
    ux += p[D_BEAT] * g * dx / 24.0
    uy += p[D_BEAT] * g * dy / 24.0
    # Fluid around the heart pushes the yolk back and the throat forward
    if p[D_EDEMA] != 0.0:
        ux += p[D_EDEMA] * 3.2 * np.exp(-(dx * dx + dy * dy) / 2600.0) * np.tanh(dx / 18.0)
    # Peristaltic waves run down the gut
    if 280.0 < x < 575.0:
        v = (y - 277.5) / 9.0
        w = np.exp(-v * v) * sstep(280.0, 310.0, x) * sstep(575.0, 540.0, x)
        arg = 0.105 * x - p[D_GUT_PH]
        uy += p[D_GUT] * w * np.sin(arg) * v
        ux += p[D_GUT] * 0.6 * w * np.cos(arg)
    # Tail flick: it swings towards us, so it looks shorter and shifts a little
    if x > 330.0:
        b = (x - 330.0) / 560.0
        b2 = b * b
        ux -= p[D_SHORT] * b2
        uy += p[D_TAIL] * b2 + p[D_TAIL2] * b2 * np.sin(4.2 * b)
    # Lower jaw swings about its joint below the eye
    if x < 200.0 and y > 252.0:
        w = sstep(166.0, 128.0, x) * sstep(256.0, 261.0, y)
        uy += p[D_JAW] * w * (150.0 - x) / 40.0
        ux += p[D_JAW] * 0.25 * w
        uy += p[D_JAW] * 0.35 * np.exp(-((x - 178.0) / 16.0) ** 2) * sstep(262.0, 282.0, y)
    # Eye turning in its socket
    ex, ey = x - EYE[0], y - EYE[1]
    r = np.sqrt(ex * ex + ey * ey)
    if r < 29.0:
        w = p[D_EYE] * sstep(29.0, 22.0, r)
        ux -= w * ey
        uy += w * ex
        ux += 9.0 * w * np.exp(-(r / 12.0) ** 2)
    return ux, uy


@njit(cache=True, nogil=True, error_model="numpy")
def rest_maps(x0, y0, scale, ca, sa, p, rx, ry):
    """Resting-pose coordinate of every view pixel (deformation on a coarse grid, then bilinear)."""
    h, w = rx.shape
    st = 8
    gh, gw = h // st + 2, w // st + 2
    gx = np.empty((gh, gw), np.float32)
    gy = np.empty((gh, gw), np.float32)
    for j in range(gh):
        for i in range(gw):
            vx = i * st + 0.5 - 0.5 * w
            vy = j * st + 0.5 - 0.5 * h
            x = x0 + (ca * vx - sa * vy + 0.5 * w) / scale
            y = y0 + (sa * vx + ca * vy + 0.5 * h) / scale
            qx, qy = x, y
            for _ in range(3):      # invert the displacement by fixed-point iteration
                ux, uy = displacement(qx, qy, p)
                qx, qy = x - ux, y - uy
            gx[j, i] = qx
            gy[j, i] = qy
    f = 1.0 / st
    for iy in range(h):
        j = iy // st
        ty = (iy - j * st) * f
        for ix in range(w):
            i = ix // st
            tx = (ix - i * st) * f
            a = gx[j, i] * (1 - tx) + gx[j, i + 1] * tx
            b = gx[j + 1, i] * (1 - tx) + gx[j + 1, i + 1] * tx
            rx[iy, ix] = a * (1 - ty) + b * ty
            a = gy[j, i] * (1 - tx) + gy[j, i + 1] * tx
            b = gy[j + 1, i] * (1 - tx) + gy[j + 1, i + 1] * tx
            ry[iy, ix] = a * (1 - ty) + b * ty


@njit(cache=True, nogil=True, error_model="numpy")
def displace_points(pos, p, out):
    for i in range(pos.shape[0]):
        ux, uy = displacement(pos[i, 0], pos[i, 1], p)
        out[i, 0] = pos[i, 0] + ux
        out[i, 1] = pos[i, 1] + uy
        out[i, 2] = pos[i, 2]


@njit(cache=True, nogil=True, error_model="numpy")
def paint_pectoral_fin(rx, ry, angle, fold, phi, near, tan, fibre, cloud, near_tile):
    """Paddle-shaped fin on the near flank; ``fold`` is how far it is swung away from the body (rad)."""
    h, w = rx.shape
    bx, by, length = 250.0, 266.0, 47.0
    ca, sa = np.cos(angle), np.sin(angle)
    cf = np.cos(fold)
    for iy in range(h):
        for ix in range(w):
            dx, dy = rx[iy, ix] - bx, ry[iy, ix] - by
            if dx < -12.0 or dx > 60.0 or dy < -44.0 or dy > 36.0:
                continue
            u = (dx * ca + dy * sa) / (cf * length)
            v = (-dx * sa + dy * ca) / length
            if u < -0.12 or u > 1.02:
                continue
            uu = max(u, 0.0)
            v -= 0.10 * uu * uu - 0.03 * np.sin(5.0 * uu)                       # the blade is slightly cambered
            half = (0.115 + 0.150 * sstep(0.05, 0.60, uu)) * np.sqrt(max(0.0, 1.0 - max(0.0, (uu - 0.62) / 0.40) ** 2))
            half *= 1.0 + 0.030 * tex(cloud, u * 60.0, (3.0 if v > 0.0 else 90.0))
            if half <= 0.0:
                continue
            edge = (half - abs(v)) * length
            if edge <= 0.0:
                continue
            on = sstep(-0.12, 0.10, u)
            sheet = 1.0 - np.exp(-edge / 0.8)
            muscle = sstep(0.42, 0.16, uu) * np.sqrt(max(0.0, 1.0 - (v / (half * 0.86)) ** 2)) if abs(v) < half * 0.86 else 0.0
            ray = tex(fibre, u * 95.0, np.arctan2(v, u + 0.55) * 230.0)
            phi[iy, ix] += on * (0.55 * sheet / max(cf, 0.45) + 0.42 * np.exp(-((edge - 0.8) / 0.6) ** 2)
                                 + 1.5 * muscle * (1.0 + 0.10 * ray) + 0.075 * ray * sheet * sstep(0.22, 0.55, uu)
                                 + 0.10 * (0.5 - tex(near_tile, u * 330.0, v * 330.0)) * sheet)
            tan[iy, ix] += on * (0.035 * sheet / max(cf, 0.45) + 0.13 * muscle + 0.06 * np.exp(-((edge - 0.6) / 0.6) ** 2))


# ── Sampling the atlas ───────────────────────────────────────────────────────

@njit(cache=True, nogil=True, error_model="numpy")
def sample_light(phi, ink, tops, level, rx, ry, scale, thr, churn,
                 pn, pm, pf, near, mid, far, scat, fine, fibre, ctile):
    """Atlas -> view for transmitted light.

    near: (pigment, iridophores, blood)  mid: (tissue, yolk, xanthophores, blood)  far: pigment.
    ``thr`` is the melanosome threshold: raising it draws the pigment towards the cell centres.
    """
    h, w = rx.shape
    ah, aw = phi.shape[0], phi.shape[1]
    k = S / (1 << level)
    detail = sstep(3.0, 8.0, scale)
    for iy in range(h):
        for ix in range(w):
            x, y = rx[iy, ix], ry[iy, ix]
            fx = (x - X0) * k - 0.5 * (1.0 - k / S)
            fy = (y - Y0) * k - 0.5 * (1.0 - k / S)
            i, j = int(np.floor(fx)), int(np.floor(fy))
            for c in range(3):
                near[iy, ix, c] = 0.0
            for c in range(4):
                mid[iy, ix, c] = 0.0
            if i < 0 or j < 0 or i >= aw - 1 or j >= ah - 1:
                pn[iy, ix] = pm[iy, ix] = pf[iy, ix] = far[iy, ix] = scat[iy, ix] = 0.0
                continue
            tx, ty = fx - i, fy - j
            a, b, c_, d = (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty
            v0 = a * phi[j, i, 0] + b * phi[j, i + 1, 0] + c_ * phi[j + 1, i, 0] + d * phi[j + 1, i + 1, 0]
            v1 = a * phi[j, i, 1] + b * phi[j, i + 1, 1] + c_ * phi[j + 1, i, 1] + d * phi[j + 1, i + 1, 1]
            v2 = a * phi[j, i, 2] + b * phi[j, i + 1, 2] + c_ * phi[j + 1, i, 2] + d * phi[j + 1, i + 1, 2]
            pn[iy, ix], pm[iy, ix], pf[iy, ix] = v0 / 1500.0, v1 / 1500.0, v2 / 1500.0
            q0 = (a * ink[j, i, 0] + b * ink[j, i + 1, 0] + c_ * ink[j + 1, i, 0] + d * ink[j + 1, i + 1, 0]) * tops[0]
            q1 = (a * ink[j, i, 1] + b * ink[j, i + 1, 1] + c_ * ink[j + 1, i, 1] + d * ink[j + 1, i + 1, 1]) * tops[1]
            q2 = (a * ink[j, i, 2] + b * ink[j, i + 1, 2] + c_ * ink[j + 1, i, 2] + d * ink[j + 1, i + 1, 2]) * tops[2]
            q3 = (a * ink[j, i, 3] + b * ink[j, i + 1, 3] + c_ * ink[j + 1, i, 3] + d * ink[j + 1, i + 1, 3]) * tops[3]
            q4 = (a * ink[j, i, 4] + b * ink[j, i + 1, 4] + c_ * ink[j + 1, i, 4] + d * ink[j + 1, i + 1, 4]) * tops[4]
            q5 = (a * ink[j, i, 5] + b * ink[j, i + 1, 5] + c_ * ink[j + 1, i, 5] + d * ink[j + 1, i + 1, 5]) * tops[5]
            q6 = (a * ink[j, i, 6] + b * ink[j, i + 1, 6] + c_ * ink[j + 1, i, 6] + d * ink[j + 1, i + 1, 6]) * tops[6]
            q7 = (a * ink[j, i, 7] + b * ink[j, i + 1, 7] + c_ * ink[j + 1, i, 7] + d * ink[j + 1, i + 1, 7]) * tops[7]
            pig = 0.0
            if q2 > 0.02:
                grain = 0.0
                if detail > 0.0:
                    # single melanosomes jostle inside the cell
                    grain = detail * (0.055 * tex(fine, x * 7.0 + churn, y * 7.0) + 0.055 * tex(fine, x * 7.0, y * 7.0 - 0.8 * churn + 90.0))
                m = sstep(thr - 0.10, thr + 0.20, q2 + grain)
                pig = m * (0.62 + 1.70 * sstep(thr, thr + 0.52, q2))
            near[iy, ix, 0] = pig + 3.6 * q4
            near[iy, ix, 1] = q5
            if detail > 0.0 and q0 > 0.03:
                # beyond the atlas resolution: cytoplasmic grain that shimmers (Brownian motion)
                g = tex(fine, x * 5.5 + churn, y * 5.5 + 31.0) + tex(fine, x * 5.5 + 200.0, y * 5.5 - churn)
                pm[iy, ix] += detail * 0.016 * g
            mid[iy, ix, 0] = q0
            mid[iy, ix, 1] = q1
            mid[iy, ix, 2] = q6
            far[iy, ix] = 1.3 * sstep(thr - 0.10, thr + 0.25, q3)
            scat[iy, ix] = q7


@njit(cache=True, nogil=True, error_model="numpy")
def sample_gfp(gfp, level, rx, ry, isv_len, gn, gm, gf, auto):
    """Atlas -> view for flk1:GFP. Segmental vessels show only up to their current length."""
    h, w = rx.shape
    ah, aw = gfp.shape[0], gfp.shape[1]
    k = S / (1 << level)
    u = 1.6 / 255.0
    for iy in range(h):
        for ix in range(w):
            fx = (rx[iy, ix] - X0) * k - 0.5 * (1.0 - k / S)
            fy = (ry[iy, ix] - Y0) * k - 0.5 * (1.0 - k / S)
            i, j = int(np.floor(fx)), int(np.floor(fy))
            if i < 0 or j < 0 or i >= aw - 1 or j >= ah - 1:
                gn[iy, ix] = gm[iy, ix] = gf[iy, ix] = auto[iy, ix] = 0.0
                continue
            tx, ty = fx - i, fy - j
            a, b, c, d = (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty
            v0 = a * gfp[j, i, 0] + b * gfp[j, i + 1, 0] + c * gfp[j + 1, i, 0] + d * gfp[j + 1, i + 1, 0]
            v1 = a * gfp[j, i, 1] + b * gfp[j, i + 1, 1] + c * gfp[j + 1, i, 1] + d * gfp[j + 1, i + 1, 1]
            v2 = a * gfp[j, i, 2] + b * gfp[j, i + 1, 2] + c * gfp[j + 1, i, 2] + d * gfp[j + 1, i + 1, 2]
            v3 = a * gfp[j, i, 3] + b * gfp[j, i + 1, 3] + c * gfp[j + 1, i, 3] + d * gfp[j + 1, i + 1, 3]
            jn, in_ = min(int(fy + 0.5), ah - 1), min(int(fx + 0.5), aw - 1)
            for side in range(2):
                q = gfp[jn, in_, 4 + 2 * side]
                if q > 0 and isv_len[q - 1] < 0.999:
                    ln = isv_len[q - 1]
                    # a retracting sprout tapers off instead of ending in a cut
                    keep = sstep(ln + 0.02, ln - 0.06, gfp[jn, in_, 5 + 2 * side] / 255.0)
                    if side == 0:
                        v0 *= keep
                    else:
                        v2 *= keep
            gn[iy, ix], gm[iy, ix], gf[iy, ix], auto[iy, ix] = v0 * u, v1 * u, v2 * u, v3 / 255.0


# ── Transmitted-light shading ────────────────────────────────────────────────

@njit(cache=True, nogil=True, error_model="numpy")
def shade(pn, pm, pf, near, mid, far, scat, dn, dm, df, scale, light, out):
    """Refraction plus absorption -> linear RGB (0..255), warm halogen light."""
    h, w = pm.shape
    g = 0.5 * scale
    kl = scale * scale
    for iy in range(h):
        u, d = max(iy - 1, 0), min(iy + 1, h - 1)
        for ix in range(w):
            l, r = max(ix - 1, 0), min(ix + 1, w - 1)
            gx = g * (pn[iy, r] + pm[iy, r] + pf[iy, r] - pn[iy, l] - pm[iy, l] - pf[iy, l])
            gy = g * (pn[d, ix] + pm[d, ix] + pf[d, ix] - pn[u, ix] - pm[u, ix] - pf[u, ix])
            e = gx * gx + gy * gy
            ln = pn[iy, l] + pn[iy, r] + pn[u, ix] + pn[d, ix] - 4.0 * pn[iy, ix]
            lm = pm[iy, l] + pm[iy, r] + pm[u, ix] + pm[d, ix] - 4.0 * pm[iy, ix]
            lf = pf[iy, l] + pf[iy, r] + pf[u, ix] + pf[d, ix] - 4.0 * pf[iy, ix]
            lens = -kl * (dn * ln + dm * lm + df * lf)
            lens = 0.42 * lens / (1.0 + abs(lens))
            s = -0.55 * gx - 0.84 * gy
            relief = 0.42 * s / (3.4 + abs(s))
            loss = 0.80 * e / (e + 11.0) + 0.095 * min(scat[iy, ix], 2.0)
            t = (1.0 - loss) * (1.0 + relief) * (1.0 + lens) * light[iy, ix]
            tan, yolk, xan = mid[iy, ix, 0], mid[iy, ix, 1], mid[iy, ix, 2]
            blood = mid[iy, ix, 3] + near[iy, ix, 2]
            od = near[iy, ix, 0] + far[iy, ix]
            irid = near[iy, ix, 1]
            od += 0.35 * irid
            sheen = irid * light[iy, ix]
            out[iy, ix, 0] = 232.0 * t * np.exp(-(0.40 * tan + 0.70 * yolk + 0.02 * xan + 0.17 * blood + 0.84 * od)) + 25.0 * sheen
            out[iy, ix, 1] = 225.0 * t * np.exp(-(0.50 * tan + 0.92 * yolk + 0.05 * xan + 0.50 * blood + 1.00 * od)) + 29.0 * sheen
            out[iy, ix, 2] = 210.0 * t * np.exp(-(0.68 * tan + 1.38 * yolk + 0.34 * xan + 0.68 * blood + 1.18 * od)) + 31.0 * sheen


@njit(cache=True, nogil=True, error_model="numpy")
def add_camera_noise(img, tile, ox, oy, a, b, chroma):
    """Shot and read noise from a large pre-drawn tile at a random offset; returns uint8 RGB."""
    h, w = img.shape[0], img.shape[1]
    n = tile.shape[0]
    out = np.empty((h, w, 3), np.uint8)
    for iy in range(h):
        r = (iy + oy) % n
        r2 = (iy + oy + 311) % n
        for ix in range(w):
            z = tile[r, (ix + ox) % n]
            for c in range(3):
                v = img[iy, ix, c]
                q = tile[r2, (ix * 1 + ox + 197 * (c + 1)) % n]
                v += (z + chroma * q) * np.sqrt(max(v, 0.0) * a + b)
                out[iy, ix, c] = 0 if v < 0.0 else (255 if v > 255.0 else int(v + 0.5))
    return out


@lru_cache(maxsize=1)
def noise_tile() -> np.ndarray:
    return np.random.default_rng(5150).standard_normal((1024, 1024)).astype(np.float32)


# ── The medium: agarose, debris, bubbles; and dirt on the optics ─────────────

@njit(cache=True, nogil=True, error_model="numpy")
def _specks(field, sx, sy, r, amp, ring, scale, x0, y0, ca, sa):
    """Small particles as defocused discs with diffraction rings (multiplicative)."""
    h, w = field.shape
    for i in range(sx.shape[0]):
        wx = (sx[i] - x0) * scale - 0.5 * w
        wy = (sy[i] - y0) * scale - 0.5 * h
        px = ca * wx + sa * wy + 0.5 * w
        py = -sa * wx + ca * wy + 0.5 * h
        rad = r[i] * scale
        ext = rad * 2.6 + 2.0
        if px < -ext or py < -ext or px > w + ext or py > h + ext:
            continue
        soft = max(0.75, 0.22 * rad)
        for iy in range(max(0, int(py - ext)), min(h, int(py + ext) + 2)):
            for ix in range(max(0, int(px - ext)), min(w, int(px + ext) + 2)):
                d = np.sqrt((ix + 0.5 - px) ** 2 + (iy + 0.5 - py) ** 2)
                core = 1.0 / (1.0 + np.exp((d - rad) / (0.45 * soft)))
                val = core * (1.0 - 0.55 * ring[i] * np.exp(-(d / (0.55 * rad + 0.3)) ** 2))
                halo = np.exp(-((d - rad - 1.5 * soft) / (0.8 * soft)) ** 2)
                field[iy, ix] *= 1.0 - amp[i] * val + 0.40 * amp[i] * halo * (0.4 + ring[i])


class Medium:
    """What surrounds the larva and what sits on the microscope, for one seed."""

    def __init__(self, seed: int, width: float, height: float):
        rng = np.random.default_rng([seed, 733])
        n = 230
        self.x = rng.uniform(-60, width + 60, n)
        self.y = rng.uniform(-60, height + 60, n)
        # crumbs gather in loose patches, not evenly
        k = n // 2
        cx, cy = rng.uniform(0, width, 7), rng.uniform(0, height, 7)
        w = rng.integers(0, 7, k)
        self.x[:k] = cx[w] + rng.normal(0, 46, k)
        self.y[:k] = cy[w] + rng.normal(0, 30, k)
        self.r = 0.28 + 0.9 * rng.beta(1.1, 6.0, n)
        self.z = rng.normal(0, 150, n)
        self.amp = rng.uniform(0.10, 0.55, n)
        # flocs: ragged clumps of small grains (old medium, skin mucus, leftover chorion)
        for _ in range(16):
            m = int(rng.integers(5, 22))
            fx, fy, fz, spread = rng.uniform(0, width), rng.uniform(0, height), rng.normal(0, 110), rng.uniform(0.7, 2.6)
            a, st = rng.uniform(0, np.pi), rng.uniform(0.35, 1.0)
            q = rng.normal(0, spread, (m, 2)) * [1.0, st]
            self.x = np.r_[self.x, fx + q[:, 0] * np.cos(a) - q[:, 1] * np.sin(a)]
            self.y = np.r_[self.y, fy + q[:, 0] * np.sin(a) + q[:, 1] * np.cos(a)]
            self.r = np.r_[self.r, rng.uniform(0.25, 1.0, m)]
            self.z = np.r_[self.z, fz + rng.normal(0, 6, m)]
            self.amp = np.r_[self.amp, rng.uniform(0.10, 0.36, m)]
        # nothing large floats right over the heart, the one spot everybody looks at
        big = (np.hypot(self.x - 224.0, self.y - 296.0) < 52.0) & (self.r * self.amp > 0.12)
        self.amp[big] *= 0.25
        # fibres and shreds: short curved threads
        self.threads = []
        for _ in range(9):
            m = 14
            a, p = rng.uniform(0, 6.28), np.array([rng.uniform(0, width), rng.uniform(0, height)])
            step, turn = rng.uniform(0.9, 4.2), rng.normal(0, 0.12)
            pts = [p.copy()]
            for _ in range(m):
                a += turn + rng.normal(0, 0.16)
                p = p + step * np.array([np.cos(a), np.sin(a)])
                pts.append(p.copy())
            self.threads.append((np.array(pts), rng.uniform(0.20, 0.42), rng.normal(0, 90), rng.uniform(0.18, 0.45)))
        # a few air bubbles caught in the agarose, away from the animal
        self.bubbles = [(rng.uniform(560, width - 30), rng.choice([rng.uniform(30, 140), rng.uniform(350, 480)]), rng.uniform(3.5, 9.5), rng.uniform(-60, 60)) for _ in range(2)]
        self.bubbles.append((rng.uniform(60, 420), rng.uniform(410, 490), rng.uniform(2.0, 11.0), rng.uniform(-120, 60)))
        # dust on camera window and tube lens: fixed on the picture
        m = 9
        self.dust = (rng.uniform(0, 512, m), rng.uniform(0, 512, m), rng.uniform(2.0, 9.0, m), rng.uniform(0.012, 0.040, m))
        self.tilt = rng.uniform(-1, 1, 2)
        self.cloud_off = rng.uniform(0, 512, 2)
        self._lamp = {}

    def lamp(self, h, w, obj) -> np.ndarray:
        """Illumination of the empty field: mirror tilt, vignetting, dust in the light path."""
        key = (h, w, obj)
        if key not in self._lamp:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            u, v = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
            tx, ty = self.tilt
            f = 1.0 - 0.055 * ((u - 0.25 * tx) ** 2 + (v - 0.25 * ty) ** 2) + 0.028 * (tx * u + ty * v)
            t = tiles()["cloud"]
            f += 0.006 * cv2.resize(t[:128, :128], (w, h), interpolation=cv2.INTER_CUBIC)
            f = f.astype(np.float32)
            dx, dy, dr, da = self.dust
            s = w / 512.0
            _specks(f, dx * s, dy * s, dr * s, da, np.full(len(dr), 0.9), 1.0, 0.0, 0.0, 1.0, 0.0)
            self._lamp[key] = f
        return self._lamp[key]

    def view(self, x0, y0, scale, ca, sa, h, w, focus, na, body: np.ndarray) -> np.ndarray:
        """Transmission of the gel around the larva. Light first crosses it, then the animal."""
        f = np.ones((h, w), np.float32)
        coc = np.abs(self.z - focus) * na / 5.0
        r = np.hypot(self.r, 0.55 * coc)
        amp = self.amp * (self.r / r) ** 1.35
        keep = amp > 0.012
        _specks(f, self.x[keep], self.y[keep], r[keep], amp[keep], np.clip(coc[keep] / 1.5, 0, 1), scale, x0, y0, ca, sa)

        def to_view(p):
            q = (np.asarray(p, float) - [x0, y0]) * scale - [w / 2, h / 2]
            return np.column_stack([ca * q[:, 0] + sa * q[:, 1] + w / 2, -sa * q[:, 0] + ca * q[:, 1] + h / 2])

        for pts, rad, z, a in self.threads:
            v = to_view(pts)
            blur = np.hypot(0.6, abs(z - focus) * na / 5.0 * 0.5 * scale)
            pad = 4 * blur + 4 * rad * scale + 3
            lo, hi = np.floor(v.min(0) - pad).astype(int), np.ceil(v.max(0) + pad).astype(int)
            a0, b0, a1, b1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], w), min(hi[1], h)
            if a1 - a0 < 2 or b1 - b0 < 2:
                continue
            m = np.zeros((b1 - b0, a1 - a0), np.float32)
            cv2.polylines(m, [np.round((v - [a0, b0]) * 16).astype(np.int32)], False, 1.0, max(1, int(round(2 * rad * scale))), cv2.LINE_AA, 4)
            m = cv2.GaussianBlur(m, (0, 0), min(blur, 25.0)) - 0.55 * cv2.GaussianBlur(m, (0, 0), min(2.2 * blur, 50.0))
            f[b0:b1, a0:a1] *= np.exp(-a * m)
        for bx, by, br, z in self.bubbles:
            v = to_view([[bx, by]])[0]
            R = br * scale
            if v[0] < -2 * R or v[1] < -2 * R or v[0] > w + 2 * R or v[1] > h + 2 * R:
                continue
            blur = max(0.8, abs(z - focus) * na / 5.0 * 0.5 * scale)
            e = int(1.5 * R + 3 * blur + 3)
            a0, b0, a1, b1 = max(int(v[0]) - e, 0), max(int(v[1]) - e, 0), min(int(v[0]) + e, w), min(int(v[1]) + e, h)
            if a1 - a0 < 2 or b1 - b0 < 2:
                continue
            yy, xx = np.mgrid[b0:b1, a0:a1].astype(np.float32)
            q = np.hypot(xx - v[0], (yy - v[1]) * 1.03) / R
            shell = np.clip((q - 0.62) / 0.36, 0, 1) ** 1.6 * (q < 1.0)
            bright = 0.10 * np.exp(-((q - 1.07) / 0.05) ** 2) + 0.12 * np.exp(-(q / 0.35) ** 2)
            f[b0:b1, a0:a1] *= cv2.GaussianBlur((1.0 - 0.86 * shell + bright).astype(np.float32), (0, 0), min(blur, 30.0))
        # gel is not perfectly clear
        t = tiles()["cloud"]
        cx, cy = self.cloud_off
        gx = np.float32((np.arange(0, w + 8, 8) / scale + x0) * 1.1 + cx) % N
        gy = np.float32((np.arange(0, h + 8, 8) / scale + y0) * 1.1 + cy) % N
        big = cv2.copyMakeBorder(t, 0, 1, 0, 1, cv2.BORDER_WRAP)
        m = cv2.remap(big, np.tile(gx, (len(gy), 1)), np.tile(gy[:, None], (1, len(gx))), cv2.INTER_LINEAR)
        f *= 1.0 + 0.0065 * cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return f
