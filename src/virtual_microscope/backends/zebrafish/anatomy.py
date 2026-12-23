"""Static anatomy of the larva, painted once per seed into a high-resolution atlas.

The larva (about 4 days old, lying on its right side, head to the left) is described by
smooth curves over the body axis plus a few organic outlines. Painting turns that into
physical maps in the resting pose, at ``S`` pixels per world unit (1 unit = 5 um):

* ``phi``  - optical path of three depth planes (near side, midplane, far side). All
  outlines, membranes, fibres and vacuoles are thickness changes here; the renderer
  derives edges, relief and focus fringes from them, so nothing is "drawn".
* ``ink``  - what absorbs or reflects: tissue haze, yolk, pigments, unresolved scatter.
* ``gfp``  - flk1:GFP endothelium per depth plane, autofluorescence, and for the
  intersegmental vessels an index and a height so that they can grow or retract.

Coarser copies (mip levels) are averaged from the fine one; the refraction that is lost
by averaging is kept as scatter, which is what an unresolved texture does to light.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.zebrafish.textures import catmull_rom, sstep, tex, tiles, tube_distance

S = 4                                        # atlas pixels per world unit
X0, Y0, X1, Y1 = 84.0, 148.0, 948.0, 396.0   # atlas window in world units
W, H = int((X1 - X0) * S), int((Y1 - Y0) * S)

# ink channels
TAN, YOLK, MEL, MEL_FAR, DARK, IRID, XANTH, SCAT = range(8)
# gfp channels
G_NEAR, G_MID, G_FAR, G_AUTO, ISV_ID, ISV_F = range(6)     # + a second (id, fraction) pair for the far side
PHI_SCALE = 1500.0                           # phi is stored as int16

# Depth of the three planes and of the organs (um above the midplane, + = towards the objective)
Z_NEAR, Z_MID, Z_FAR = 28.0, 0.0, -30.0


# ── Curves along the body axis ───────────────────────────────────────────────

def _curve(ctrl, xs):
    c = catmull_rom(ctrl, 16)
    return np.interp(xs, c[:, 0], c[:, 1])


@dataclass
class Curves:
    """Body axis tables, one value per atlas column (index with :meth:`at`)."""

    xs: np.ndarray
    dorsal: np.ndarray
    ventral: np.ndarray
    axis: np.ndarray        # notochord centre line
    noto: np.ndarray        # notochord half height
    cord: np.ndarray        # spinal cord height
    belly: np.ndarray       # ventral edge of the muscle
    fin_top: np.ndarray
    fin_bottom: np.ndarray
    aorta: np.ndarray
    vein: np.ndarray
    dlav: np.ndarray

    def at(self, name: str, x):
        return np.interp(x, self.xs, getattr(self, name))


NOTO_X0, NOTO_X1 = 226.0, 886.0
VENT_X = 566.0


def make_curves(rng: np.random.Generator) -> Curves:
    xs = X0 + np.arange(W) / S
    sag = catmull_rom(np.column_stack([np.linspace(X0, X1, 9), rng.normal(0.0, 1.1, 9)]), 12)
    sway = np.interp(xs, sag[:, 0], sag[:, 1])  # no two animals lie equally straight
    dorsal = _curve([[100, 247], [103, 233], [112, 217], [128, 203], [148, 192], [170, 186.5], [188, 187.5],
                     [202, 191.5], [222, 193.5], [250, 196], [290, 198], [350, 199.5], [430, 202], [520, 207],
                     [610, 214], [700, 222.5], [780, 230.5], [840, 237], [872, 240.6], [890, 242.2]], xs) + sway
    ventral = _curve([[100, 247], [101, 258], [106, 267], [118, 276], [138, 284.5], [160, 291], [186, 294],
                      [214, 293], [240, 291], [262, 288.5], [300, 287], [360, 287.5], [440, 287], [520, 286], [552, 283.5],
                      [572, 275], [590, 269], [640, 266.5], [720, 264], [790, 260.5], [842, 256], [872, 252.4], [890, 249.6]], xs) + sway
    axis = _curve([[206, 246], [226, 243.5], [262, 240.5], [330, 237.5], [430, 237.5], [540, 240], [640, 243],
                   [740, 246], [820, 247.5], [860, 247], [889, 244.5]], xs) + sway
    noto = _curve([[206, 3.0], [226, 5.4], [262, 7.2], [340, 7.6], [480, 7.4], [600, 6.6], [700, 5.6], [780, 4.4],
                   [840, 3.3], [874, 2.4], [889, 1.7]], xs)
    cord = _curve([[206, 15], [250, 11.5], [300, 9.8], [440, 9.2], [600, 8.0], [740, 6.0], [840, 3.8], [889, 1.4]], xs)
    belly = np.minimum(ventral, _curve([[206, 282], [240, 272], [300, 268], [360, 267], [450, 268], [540, 269],
                                        [572, 269], [600, 268], [889, 268]], xs) + sway)
    bump = catmull_rom(np.column_stack([np.linspace(X0, X1, 26), rng.normal(0.0, 1.0, 26)]), 8)
    wav = np.interp(xs, bump[:, 0], bump[:, 1])
    fin_top = _curve([[300, 199], [330, 194], [380, 189], [460, 185.5], [560, 185], [660, 189], [750, 197], [820, 206.5],
                      [862, 212], [932, 216]], xs) + sway + 0.55 * wav
    fin_bottom = _curve([[540, 281], [562, 289], [580, 292], [620, 296], [690, 298.5], [760, 296], [820, 288.5],
                         [862, 283], [932, 279]], xs) + sway - 0.6 * np.roll(wav, 300)
    # Rounded ends: the trunk stops bluntly, the tail fin is a paddle
    mid = 246.0 + sway
    for top, low, x_a, x_b in ((dorsal, ventral, 878.0, 891.0), (fin_top, fin_bottom, 856.0, 929.0)):
        k = np.sqrt(np.clip(1.0 - (np.maximum(xs - x_a, 0.0) / (x_b - x_a)) ** 2, 0.0, 1.0))
        top[:] = mid + (top - mid) * k
        low[:] = mid + (low - mid) * k
    # vessels are soft tubes squeezed between muscle blocks: never ruler-straight
    k = np.arange(X0, X1 + 30.0, 13.0)
    ripple = [np.interp(xs, *catmull_rom(np.column_stack([k, rng.normal(0, 1, len(k))]), 8).T) for _ in range(2)]
    aorta = axis + noto + 3.6 + 0.30 * ripple[0]
    vein = aorta + np.interp(xs, [230, 300, 540, 600, 760, 850], [6.8, 6.6, 6.6, 7.6, 6.2, 3.0]) + 0.38 * ripple[1]
    dlav = axis - noto - cord - np.interp(xs, [230, 300, 850], [3.0, 2.4, 1.2])
    return Curves(xs, dorsal, ventral, axis, noto, cord, belly, fin_top, fin_bottom, aorta, vein, dlav)


def somite_borders(rng: np.random.Generator) -> np.ndarray:
    """Apex positions of the vertical myosepta: wide in the trunk, narrower towards the tail."""
    x, out = 236.0, []
    while x < 872.0:
        out.append(x)
        base = np.interp(x, [236, 330, 520, 700, 870], [19.5, 23.0, 21.5, 16.5, 8.5])
        x += base * rng.uniform(0.92, 1.08)
    return np.array(out)


# ── Painting kernels ─────────────────────────────────────────────────────────

@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _chevron(v, up, down):
    """Posterior shift of a myoseptum at height ``v`` from the axis: a rounded '<'."""
    a = np.sqrt(v * v + 12.0) - 3.46
    if v < 0.0:
        r = min(-v / up, 1.0)
        return 0.82 * a * (1.0 - 0.30 * r * r)
    r = min(v / down, 1.0)
    return 0.98 * a * (1.0 - 0.22 * r * r)


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_trunk(pn, pm, pf, tan, xan, dorsal, ventral, axis, noto, cord, belly, som, som_w, soff,
                 fine, mid, cloud, fibre, edge, near):
    """Silhouette, muscle segments, spinal cord and tissue haze (all but organs)."""
    h, w = pm.shape
    for iy in range(h):
        y = Y0 + iy / S
        for ix in range(w):
            x = X0 + ix / S
            d, v = dorsal[ix], ventral[ix]
            if y < d - 1.0 or y > v + 1.0 or v - d < 0.6:
                continue
            rough = 0.30 * tex(cloud, x * 1.9, y * 1.9)
            half = 0.5 * (v - d) + rough
            u = (y - 0.5 * (v + d)) / half
            if u <= -1.0 or u >= 1.0:
                continue
            cover = min(1.0, (1.0 - abs(u)) * half * S)
            # the throat floor thins out to a membrane where it closes over the pericardium
            throat = sstep(172.0, 204.0, x) * sstep(276.0, 246.0, x) * sstep(v - 30.0, v - 1.5, y + 1.6 * tex(cloud, x * 2.2, 77.0))
            hb = np.sqrt(1.0 - u * u) * (1.0 - 0.94 * throat)
            cl = tex(cloud, x * 1.7 + 40.0, y * 1.7)
            # The body is a flattened cylinder; its tapering rim refracts light out of the lens.
            depth = hb * min(1.0, half / 22.0) ** 0.6
            pm[iy, ix] += 9.0 * depth * (1.0 + 0.02 * cl)
            haze = 0.24 + 0.50 * depth * (1.0 + 0.18 * cl) + 0.040 * tex(mid, x * 1.1, y * 1.1)
            # Skin: large flat periderm cells with raised borders, facing us
            e = tex(edge, x * 3.9 + 1.6 * tex(mid, x, y), y * 4.3)
            pn[iy, ix] -= 0.050 * np.exp(-(e / 0.07) ** 2)
            pn[iy, ix] += 0.030 * tex(fine, x * 3.0 + 11.0, y * 3.0)

            rel = y - axis[ix]
            hn = noto[ix]
            up = axis[ix] - d
            down = max(belly[ix] - axis[ix], 1.0)
            muscle = sstep(228.0, 262.0, x + 0.35 * rel) * sstep(d + 0.6, d + 4.0, y) * (1.0 - sstep(belly[ix] - 3.0, belly[ix] + 0.5, y))
            muscle *= 1.0 - sstep(868.0, 886.0, x)
            if muscle > 0.0:
                for side in range(2):
                    # Left and right segments never project exactly onto each other
                    sx = x + (0.0 if side == 0 else soff) + 0.55 * tex(cloud, x * 0.9 + 200.0 * side, y * 1.3 + 77.0)
                    s = sx - _chevron(rel + (0.0 if side == 0 else 1.4), up, down)
                    k = (s - X0) * S
                    if k < 0.0 or k >= w - 1:
                        continue
                    ki = int(k)
                    fj = som[ki] + (som[ki + 1] - som[ki]) * (k - ki)
                    if fj < 0.0:
                        continue
                    j = np.floor(fj)
                    f = fj - j
                    dist = min(f, 1.0 - f) * som_w[int(j)]
                    seg = int(j) * (1 if side == 0 else 3) + 1
                    # fibres run from septum to septum, slightly oblique and mirrored across the axis
                    tilt = (0.13 if rel < 0.0 else -0.15) * (1.0 if side == 0 else -1.0) + 0.05 * tex(cloud, seg * 57.0, side * 91.0 + (0.0 if rel < 0 else 50.0))
                    fx = (x + y * tilt) * 2.6 + seg * 83.0
                    fy = (y - x * tilt) * 2.6 + seg * 47.0
                    fib = tex(fibre, fx, fy)
                    bulge = np.sqrt(max(0.0, 4.0 * f * (1.0 - f)))
                    tone = 0.10 * tex(cloud, seg * 131.0, 9.0)
                    val = 0.70 * bulge - 0.20 * np.exp(-(dist / 0.95) ** 2) + 0.155 * fib * min(1.0, dist / 1.2) + tone
                    # the horizontal septum splits each segment into a dorsal and a ventral half
                    val -= 0.16 * np.exp(-(rel / 0.8) ** 2)
                    if side == 0:
                        pn[iy, ix] += muscle * val
                        haze += muscle * (0.06 + 0.050 * np.exp(-(dist / 0.9) ** 2) + 0.026 * fib + 0.05 * tone)
                    else:
                        pf[iy, ix] += muscle * val
            if x > 210.0 and rel < -hn and rel > -hn - cord[ix] - 1.5 and x < 884.0:
                # Spinal cord: axon tracts run lengthwise, cell bodies sit above them
                on = sstep(210.0, 250.0, x)
                t = (-hn - rel) / cord[ix]
                pm[iy, ix] += on * 0.9 * np.sqrt(max(0.0, 1.0 - (2.0 * t - 1.0) ** 2))
                pm[iy, ix] += on * 0.10 * tex(fibre, x * 2.2, y * 5.0) * (1.2 - t)
                pm[iy, ix] += on * 0.16 * (0.5 - tex(near, x * 12.0, y * 12.0)) * sstep(0.3, 0.7, t)
                pm[iy, ix] -= on * 0.12 * np.exp(-((t - 0.52) * cord[ix] / 0.55) ** 2)
                haze += on * 0.075
            # Dense small cells of brain, head mesenchyme and pharynx
            head = 1.0 - sstep(214.0, 262.0, x + 0.3 * rel)
            if head > 0.0:
                pm[iy, ix] += head * 0.30 * (0.5 - tex(near, x * 11.0 + 5.0, y * 11.0))
                pn[iy, ix] += head * 0.15 * (0.5 - tex(near, x * 8.0 + 300.0, y * 8.0 + 100.0))
                pm[iy, ix] += head * 0.34 * tex(mid, x * 1.4, y * 1.4)
                haze += head * (0.20 + 0.07 * tex(cloud, x * 3.1, y * 3.1))
            tan[iy, ix] += haze * cover * (1.0 - 0.90 * throat)
            # Yellow pigment cells tint head and back
            back = sstep(d + 30.0, d - 6.0, y) * (0.50 + 0.40 * head) * sstep(880.0, 640.0, x)
            xan[iy, ix] += back * max(0.0, 0.50 + 0.10 * tex(mid, x * 1.6 + 60.0, y * 1.6) + 0.10 * cl)


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_notochord(pm, tan, axis, noto, sx, sy, sw, cloud, fibre):
    """Rod of large fluid-filled cells inside a stiff sheath: packed soap bubbles, not bricks."""
    h, w = pm.shape
    n = sx.shape[0]
    first = 0
    for ix in range(int((NOTO_X0 - X0) * S), int((NOTO_X1 - X0) * S)):
        x = X0 + ix / S
        hn = noto[ix]
        while first < n - 1 and sx[first] < x - 24.0:
            first += 1
        fade = sstep(NOTO_X0, NOTO_X0 + 14.0, x)
        for iy in range(int((axis[ix] - hn - 2.0 - Y0) * S), int((axis[ix] + hn + 2.0 - Y0) * S) + 1):
            if iy < 0 or iy >= h:
                continue
            v = Y0 + iy / S - axis[ix]
            r = abs(v) / hn
            if r < 1.0:
                f1, f2 = 1e9, 1e9
                # turgid cells bulge into their softer neighbours, so no wall is straight
                qx = x + 1.2 * tex(cloud, x * 1.9, v * 1.9 + 40.0)
                qy = v / hn * 7.0 + 1.2 * tex(cloud, x * 1.9 + 130.0, v * 1.9 + 210.0)
                k = first
                while k < n and sx[k] < x + 24.0:
                    dx = (sx[k] - qx) * 7.0 / hn
                    dy = sy[k] - qy
                    dd = np.sqrt(dx * dx + dy * dy) - sw[k]
                    if dd < f1:
                        f2 = f1
                        f1 = dd
                    elif dd < f2:
                        f2 = dd
                    k += 1
                wall = f2 - f1
                scale = hn / 7.0
                lens = np.sqrt(min(1.0, wall / 4.5)) * sstep(1.0, 0.80, r)
                pm[iy, ix] += fade * (1.25 * lens * scale - 0.16 * np.exp(-(wall / 0.9) ** 2))
                pm[iy, ix] += fade * (1.0 * np.sqrt(1.0 - r * r) * scale)
                # Vacuoles are clear: the rod is the brightest band of the trunk
                tan[iy, ix] -= fade * 0.20 * np.sqrt(1.0 - r * r) * lens
                tan[iy, ix] += fade * 0.05 * np.exp(-(wall / 0.9) ** 2)
            rim = abs(abs(v) - hn)
            pm[iy, ix] += fade * 0.55 * np.exp(-(rim / 0.55) ** 2) * (1.0 + 0.2 * tex(fibre, x * 3.0, v * 4.0))
            tan[iy, ix] += fade * 0.055 * np.exp(-(rim / 0.6) ** 2)


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_fin(pm, tan, dorsal, ventral, axis, top, bottom, fine, mid, cloud, fibre):
    """Median fin fold: a clear two-layered skin with a thin margin and fine collagen rays."""
    h, w = pm.shape
    for iy in range(h):
        y = Y0 + iy / S
        for ix in range(w):
            x = X0 + ix / S
            t, b = top[ix], bottom[ix]
            if b - t < 1.0:
                continue
            up = x > 300.0 and y > t and y < min(axis[ix], b)
            lo = x > 541.0 and y < b and y >= axis[ix]
            if not (up or lo):
                continue
            # distance to the margin, measured across it (it turns vertical at the tail tip)
            edge = top if up else bottom
            slope = (edge[min(ix + 2, w - 1)] - edge[max(ix - 2, 0)]) * S / 4.0
            rim = abs(y - edge[ix]) / np.sqrt(1.0 + slope * slope)
            on = sstep(300.0, 345.0, x) if up else sstep(541.0, 566.0, x)
            inside = 1.0 if (y > dorsal[ix] + 1.5 and y < ventral[ix] - 1.5 and x < 886.0) else 0.0
            f = on * (1.0 - inside)
            if f <= 0.0:
                continue
            sheet = 1.0 - np.exp(-rim / 1.1)
            wr = tex(cloud, x * 1.3 + 9.0, y * 2.2)
            pm[iy, ix] += f * (0.42 * sheet + 0.05 * wr + 0.42 * np.exp(-((rim - 0.9) / 0.65) ** 2))
            pm[iy, ix] += f * 0.012 * tex(fine, x * 4.0, y * 4.0)
            # Rays leave the body at a slant and fan out around the tail tip
            if x > 850.0:
                ang = np.arctan2(y - 247.0, x - 838.0)
                ray = tex(fibre, np.hypot(x - 838.0, y - 247.0) * 1.3, ang * 150.0 + 0.7 * wr)
            else:
                slant = 0.55 if up else -0.55
                ray = tex(fibre, y * 1.4, (x + slant * (y - axis[ix])) * 2.1 + 0.8 * wr)
            pm[iy, ix] += f * (0.105 if x > 780.0 else 0.075) * ray * np.exp(-rim / 24.0) * sstep(0.6, 2.5, rim)
            tan[iy, ix] += f * (0.050 + 0.018 * tex(mid, x * 1.1, y * 1.1) + 0.012 * wr + 0.05 * np.exp(-((rim - 0.7) / 0.6) ** 2))


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_blob(field, cx, cy, rx, ry, ang, amp, wob, wall, seed, cloud):
    """An ellipsoidal lump of tissue with an irregular outline and an optional membrane."""
    h, w = field.shape
    r = max(rx, ry) * 1.35 + 1.0
    ca, sa = np.cos(ang), np.sin(ang)
    for iy in range(max(0, int((cy - r - Y0) * S)), min(h, int((cy + r - Y0) * S) + 1)):
        for ix in range(max(0, int((cx - r - X0) * S)), min(w, int((cx + r - X0) * S) + 1)):
            dx = X0 + ix / S - cx
            dy = Y0 + iy / S - cy
            a = (dx * ca + dy * sa) / rx
            b = (-dx * sa + dy * ca) / ry
            q = np.sqrt(a * a + b * b)
            if q > 1.35:
                continue
            q *= 1.0 + wob * tex(cloud, a * 26.0 + seed * 71.0, b * 26.0 + seed * 37.0)
            if q < 1.0:
                field[iy, ix] += amp * np.sqrt(1.0 - q * q)
            if wall != 0.0:
                field[iy, ix] += wall * np.exp(-((q - 1.0) * min(rx, ry) / 0.55) ** 2)


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_eye(pn, dark, irid, cx, cy, rx, ry, fine, mid, cloud):
    """Black pigment epithelium, silvery iridophores broken up by radial melanin, glassy lens."""
    r = max(rx, ry) * 1.3
    for iy in range(int((cy - r - Y0) * S), int((cy + r - Y0) * S) + 1):
        for ix in range(int((cx - r - X0) * S), int((cx + r - X0) * S) + 1):
            dx = X0 + ix / S - cx
            dy = Y0 + iy / S - cy
            a, b = dx / rx, dy / ry
            th = np.arctan2(b, a)
            q = np.sqrt(a * a + b * b)
            q *= 1.0 + 0.012 * tex(cloud, 60.0 * np.cos(th) + 9.0, 60.0 * np.sin(th)) + 0.012 * np.cos(2.0 * th + 0.7)
            # The optic fissure leaves a shallow notch in the lower rim
            q += 0.075 * np.exp(-((th - 1.95) / 0.13) ** 2) * sstep(0.7, 1.0, q)
            if q > 1.28:
                continue
            m = tex(mid, dx * 2.4, dy * 2.4)
            g = tex(fine, dx * 4.0, dy * 4.0)
            # rim of the eye cup: the pigment sheet is seen edge-on and is densest there
            body = 1.0 - sstep(0.965, 1.035, q + 0.006 * g)
            shell = 0.30 * np.exp(-((q - 0.93) / 0.07) ** 2)
            pupil = 1.0 - sstep(0.33, 0.41, q + 0.012 * m)
            dark[iy, ix] = max(dark[iy, ix], body * (0.66 + shell + 0.05 * m + 0.035 * g + 0.10 * pupil))
            pn[iy, ix] += 1.5 * np.sqrt(max(0.0, 1.0 - (q / 1.10) ** 2))
            # clear cornea and conjunctiva around the pigmented cup
            pn[iy, ix] += 0.30 * np.exp(-((q - 1.09) / 0.022) ** 2)
            spokes = tex(mid, th * 34.0 + 0.6 * m, q * 13.0) + 0.55 * tex(fine, th * 46.0, q * 26.0)
            plate = sstep(0.36, 0.45, q) * (1.0 - sstep(0.86, 1.0, q))
            sil = plate * sstep(-0.35, 1.5, spokes + 0.45 * np.exp(-((q - 0.45) / 0.06) ** 2))
            irid[iy, ix] = max(irid[iy, ix], sil * (0.45 + 0.55 * max(0.0, min(1.0, 0.6 + 0.4 * g))))
            lens = q / 0.36
            if lens < 1.0:
                pn[iy, ix] += 2.0 * np.sqrt(1.0 - lens * lens)


@njit(cache=True, nogil=True, error_model="numpy")
def _add_tube(field, q, amp, power, x0, y0, x1, y1):
    for iy in range(y0, y1):
        for ix in range(x0, x1):
            if q[iy, ix] < 1.0:
                field[iy, ix] += amp * (1.0 - q[iy, ix] ** 2) ** power
            q[iy, ix] = 1e9


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_pigment(val, q, along, lo, hi, x0, y0, x1, y1):
    """Melanosome arrival map: high near the cell centre, falling off along each arm.

    The renderer shows pigment where the value exceeds a threshold, so moving the
    threshold concentrates or spreads the pigment the way a living melanophore does.
    """
    for iy in range(y0, y1):
        for ix in range(x0, x1):
            d = q[iy, ix]
            if d < 1.0:
                a = (hi + (lo - hi) * along[iy, ix]) * (1.0 - 0.55 * d * d)
                if a > val[iy, ix]:
                    val[iy, ix] = a
            q[iy, ix] = 1e9


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_vessel(img, q, along, amp, wall, seed, fine, cloud, idx, from_top, isv_id, isv_f, x0, y0, x1, y1):
    """Endothelial tube: brighter where the wall is seen edge-on, uneven from cell to cell."""
    for iy in range(y0, y1):
        for ix in range(x0, x1):
            d = q[iy, ix]
            if d < 1.0:
                inner = 1.0 - wall
                shell = np.sqrt(1.0 - d * d)
                if d < inner:
                    shell -= 0.86 * np.sqrt(inner * inner - d * d)
                a = along[iy, ix]
                patch = 1.0 + 0.20 * tex(cloud, ix * 0.62 + seed * 57.0, iy * 0.62 + seed * 31.0) + 0.09 * tex(fine, ix * 0.8, iy * 0.8)
                val = amp * shell * max(patch, 0.35)
                if idx >= 0:
                    if val > img[iy, ix]:
                        isv_id[iy, ix] = idx + 1
                        isv_f[iy, ix] = 1.0 - a if from_top else a      # sprouts always grow upwards
                img[iy, ix] = max(img[iy, ix], val) + 0.35 * min(img[iy, ix], val)
            q[iy, ix] = 1e9


class Painter:
    """Accumulates tubes, blobs and outlines on the atlas canvases."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng([seed, 4001])
        self.t = tiles()
        z = lambda: np.zeros((H, W), np.float32)
        self.pn, self.pm, self.pf = z(), z(), z()
        self.tan, self.yolk, self.mel, self.melf = z(), z(), z(), z()
        self.dark, self.irid, self.xan = z(), z(), z()
        self._q, self._along = np.full((H, W), 1e9, np.float32), z()

    def tube(self, field, pts, amp, power=0.5):
        box = tube_distance(self._q, self._along, np.asarray(pts, np.float64), X0, Y0, S)
        _add_tube(field, self._q, amp, power, *box)

    def blob(self, field, cx, cy, rx, ry, ang=0.0, amp=1.0, wob=0.05, wall=0.0):
        _paint_blob(field, cx, cy, rx, ry, np.radians(ang), amp, wob, wall, float(self.rng.integers(1, 90)),
                    self.t["cloud"])

    def outline(self, ctrl, depth, wobble=0.6):
        """Filled organic outline -> (thickness 0..1 rising from the rim over ``depth`` units, mask)."""
        c = catmull_rom(np.asarray(ctrl, float), 14, closed=True)
        n = len(c)
        ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
        w = sum(self.rng.normal() / k * np.cos(k * ph + self.rng.uniform(0, 6.28)) for k in range(2, 11))
        d = np.roll(c, -1, 0) - np.roll(c, 1, 0)
        nrm = np.column_stack([-d[:, 1], d[:, 0]]) / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
        c = c + nrm * (wobble * w)[:, None]
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round((c - [X0, Y0]) * S * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        dist = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5) / S
        # the distance field has a crease along its middle; a smoothed copy takes over inside
        soft = cv2.GaussianBlur(dist, (0, 0), 0.22 * depth * S)
        k = np.clip((dist - 0.08 * depth) / (1.1 * depth), 0.0, 1.0)
        dist = dist + (soft - dist) * k * k * k * (k * (6 * k - 15) + 10)
        # no kink anywhere inside: the optics show the curvature of this map, and a kink is a visible ring
        return np.sqrt(1.0 - np.exp(-2.6 * dist / depth)).astype(np.float32), m.astype(np.float32) / 255.0

    def noise(self, name, scale, ox=0.0, oy=0.0, sy=None):
        """Tile ``name`` sampled over the whole atlas at ``scale`` tile pixels per world unit."""
        xs = ((X0 + np.arange(W, dtype=np.float32) / S) * scale + ox) % 512.0
        ys = ((Y0 + np.arange(H, dtype=np.float32) / S) * (sy or scale) + oy) % 512.0
        big = cv2.copyMakeBorder(self.t[name], 0, 1, 0, 1, cv2.BORDER_WRAP)
        return cv2.remap(big, np.broadcast_to(xs, (H, W)).astype(np.float32),
                         np.broadcast_to(ys[:, None], (H, W)).astype(np.float32), cv2.INTER_LINEAR)


EYE = (152.0, 238.0, 27.0, 25.2)
OTIC = (217.0, 226.5)
SWIM_BLADDER = (352.0, 262.5, 27.5, 9.6)
YOLK_CTRL = [[247, 306], [251, 291], [270, 283], [306, 281], [345, 283], [402, 283.5], [470, 282], [528, 281], [556, 283.5],
             [552, 287.5], [520, 291], [474, 295.5], [434, 302], [402, 314], [378, 333], [344, 352], [306, 358],
             [271, 347], [252, 328]]


def _paint_fin_cells(p: Painter, c: Curves):
    """Branched mesenchymal cells crawling between the two skins of the fin fold, and a few soft creases."""
    rng = p.rng
    for _ in range(230):
        x = rng.uniform(420, 918) if rng.random() < 0.55 else rng.uniform(840, 922)
        up = rng.random() < 0.5
        inner = c.at("dorsal" if up else "ventral", min(x, 884.0)) if x < 884 else 246.0
        outer = c.at("fin_top" if up else "fin_bottom", x)
        if not up and x < 600:
            continue
        y = inner + (outer - inner) * rng.beta(1.1, 2.0) * 0.9
        a = np.arctan2(y - 247.0, 46.0) + rng.normal(0, 0.35)
        for _ in range(int(rng.integers(2, 5))):
            b, L = a + rng.choice([0, np.pi]) + rng.normal(0, 0.5), rng.uniform(1.2, 4.2)
            p.tube(p.pm, [[x, y, 0.55], [x + 0.5 * L * np.cos(b), y + 0.5 * L * np.sin(b), 0.32], [x + L * np.cos(b + 0.3), y + L * np.sin(b + 0.3), 0.2]], 0.16)
    for _ in range(9):
        x, up = rng.uniform(430, 860), rng.random() < 0.5
        if not up and x < 610:
            continue
        a, b = c.at("dorsal" if up else "ventral", x), c.at("fin_top" if up else "fin_bottom", x)
        L, f0 = rng.uniform(14, 46), rng.uniform(0.3, 0.75)
        y = a + (b - a) * f0
        p.tube(p.pm, catmull_rom([[x - L, y + rng.normal(0, 2), 0.5], [x, y, 1.3], [x + L, y + rng.normal(0, 3), 0.5]], 8), 0.10)


def _paint_head(p: Painter, c: Curves):
    """Brain lobes, nose, ear, jaw and gill arches."""
    before = [q.copy() for q in (p.pn, p.pm, p.tan)]
    # Brain: forebrain, optic tectum, cerebellum, hindbrain. Lobes press against each other.
    for a in ((127, 217, 15, 11, -35, 1.3), (143, 206, 15, 11, -12, 1.2), (171, 203, 23, 14.5, 6, 1.8),
              (198, 206, 9, 12.5, 14, 1.3), (222, 213, 25, 12.5, 9, 1.5), (247, 221, 20, 9.5, 10, 1.0)):
        p.blob(p.pm, *a[:4], ang=a[4], amp=1.7 * a[5], wob=0.045, wall=0.14)
        p.blob(p.tan, *a[:4], ang=a[4], amp=0.13, wob=0.045)
    # Fluid-filled ventricles are clearer than tissue
    p.blob(p.pm, 224, 199.5, 21, 4.4, 5, -0.9, 0.08)
    p.blob(p.tan, 224, 199.5, 21, 4.6, 5, -0.16, 0.08)
    p.blob(p.pm, 158, 214, 17, 2.4, 8, -0.5, 0.10)
    p.tube(p.pm, catmull_rom([[190.5, 189, 0.8], [192, 198, 1.1], [190, 208, 0.9], [185, 216, 0.6]]), -0.8)
    # Olfactory pit
    p.blob(p.pn, 114.5, 233.5, 5.6, 4.6, 40, 0.7, 0.05, 0.42)
    p.blob(p.pn, 114.2, 233.5, 2.7, 2.1, 40, -0.6, 0.05, 0.12)
    # Ear: a clear pocket with canal pillars and two calcium carbonate stones
    ox, oy = OTIC
    p.blob(p.pn, ox, oy, 18.0, 12.4, 4, -1.15, 0.03, 0.62)
    p.blob(p.tan, ox, oy, 17.0, 11.6, 4, -0.24, 0.03)
    for pts in ([[ox - 2.5, oy - 11.5, 1.2], [ox - 1.0, oy - 5.5, 0.8], [ox - 2.0, oy - 1.5, 1.1]],
                [[ox + 7.0, oy - 9.0, 1.1], [ox + 5.0, oy - 4.0, 0.8], [ox + 8.5, oy + 1.0, 1.0]],
                [[ox - 9.0, oy - 8.0, 1.0], [ox - 6.5, oy - 3.0, 0.8], [ox - 8.5, oy + 1.5, 1.0]]):
        p.tube(p.pn, catmull_rom(pts), 0.55)
    # Jaw and gill skeleton: glassy cartilage rods, stacked in depth
    rods = [
        (p.pn, [[106, 262, 1.4], [117, 266, 1.8], [131, 269, 2.0], [146, 269.5, 2.1]], 0.8),          # Meckel's
        (p.pn, [[146, 270.5, 2.6], [152, 266, 2.2], [155, 261, 1.8]], 0.8),                             # palatoquadrate
        (p.pn, [[126, 274, 1.5], [141, 278, 2.1], [158, 279.5, 2.4], [172, 275, 2.1]], 0.7),              # ceratohyal
        (p.pn, [[172, 276, 2.4], [181, 266, 2.6], [189, 256, 2.0]], 0.8),                               # hyosymplectic
    ]
    for k in range(5):                                                                                  # gill arches
        x = 178.0 + 9.4 * k
        rods.append((p.pm if k % 2 else p.pn, [[x - 12, 288.5 - 1.0 * k, 1.1], [x - 2, 284 - 1.2 * k, 1.6],
                                               [x + 5, 275 - 1.0 * k, 1.8], [x + 7.5, 262 - 0.6 * k, 1.3]], 0.75))
        # filament buds along each arch
        for q in np.linspace(0.25, 0.9, 6):
            fx, fy = x - 9 + 15 * q, 287 - 1.1 * k - 20 * q * q
            p.tube(p.pn, [[fx, fy, 0.9], [fx + 3.0, fy + 2.2 + p.rng.normal(0, 0.4), 0.7]], 0.30)
    for field, pts, amp in rods:
        j = np.asarray(pts, float)
        j[:, :2] += p.rng.normal(0, 0.45, (len(j), 2))
        p.tube(field, catmull_rom(j), amp)
        p.tube(p.tan, catmull_rom(j), 0.05)
    # Operculum margin and the cleithrum, the first bone, behind the gills
    p.tube(p.pn, catmull_rom([[190, 246, 0.6], [203, 256, 0.8], [208, 270, 0.9], [201, 284, 0.8], [186, 291, 0.5]]), 0.40)
    p.tube(p.pn, catmull_rom([[239, 243, 0.6], [246, 254, 0.8], [246, 268, 0.9], [239, 281, 0.7]]), 0.62)
    # Mouth: a narrow dark cleft that runs back below the eye
    p.tube(p.pm, catmull_rom([[99.5, 255.5, 1.3], [108, 257.5, 1.1], [118, 260.5, 0.8], [128, 262.5, 0.4]]), -1.3)
    p.tube(p.tan, catmull_rom([[100, 255.5, 1.1], [108, 257.5, 0.9], [120, 261, 0.5]]), 0.18)
    # Everything above lies under the skin, whatever the body curve of this animal is
    yy = Y0 + np.arange(H, dtype=np.float32)[:, None] / S
    inside = np.clip((yy - c.dorsal - 1.0) / 3.5, 0, 1) * np.clip((c.ventral - 0.5 - yy) / 3.0, 0, 1)
    inside = (inside * inside * (3 - 2 * inside)).astype(np.float32)
    for q, old in zip((p.pn, p.pm, p.tan), before):
        q[:] = old + (q - old) * inside


def _paint_viscera(p: Painter):
    """Yolk, liver, gut and swim bladder."""
    rng, xx = p.rng, X0 + np.arange(W, dtype=np.float32)[None, :] / S
    # Yolk: strongly scattering amber platelets in a thin syncytial skin. The bulk is a deep ball,
    # so it darkens towards its rim, where light leaves it at a steep angle.
    thick, mask = p.outline(YOLK_CTRL, 27.0, 0.75)
    grain = 0.55 * p.noise("mid", 1.5, 5, 9) + 0.45 * p.noise("mid", 3.4, 90, 40) + 0.35 * p.noise("fine", 3.0)
    patchy = p.noise("cloud", 2.1, 80, 3)
    p.yolk += mask * (0.36 + 0.34 * thick) * (1.0 + 0.13 * patchy + 0.060 * grain)
    p.pm += mask * (9.0 * thick + (0.24 * grain + 0.30 * patchy) * thick)
    # Oil droplets of very different size, mostly crowded near the top
    for _ in range(90):
        x = rng.uniform(262, 500)
        frac = rng.beta(1.4, 2.4)
        lo = np.interp(x, [258, 300, 350, 400, 440, 500], [336, 350, 346, 312, 299, 291])
        y = 287 + (lo - 287) * frac
        r = 0.6 + 3.0 * rng.beta(1.0, 5.5)
        p.blob(p.pm if rng.random() < 0.6 else p.pn, x, y, r, r * rng.uniform(0.85, 1.05), rng.uniform(0, 180), 0.85 * r, 0.05, -0.10)
    # Liver lobe in front, wedged between heart, yolk and gut
    lt, lm = p.outline([[246, 279], [256, 271], [276, 270], [300, 274], [312, 281], [296, 288], [270, 290], [252, 288]], 9.0, 0.5)
    p.tan += lm * lt * (0.20 + 0.03 * p.noise("mid", 3.0, 7, 7))
    p.pn += lm * (0.9 * lt + 0.12 * (0.5 - p.noise("near", 9.0, 3, 50)) + 0.05 * p.noise("fine", 3.4))
    p.xan += lm * lt * 0.20
    # Gut: a wide folded bulb that narrows into a straight tube down to the vent
    gut = catmull_rom([[262, 270, 4.0], [286, 272, 5.6], [310, 274.5, 7.6], [345, 277, 7.4], [390, 277.5, 6.0], [440, 277, 5.0], [500, 276.5, 4.4],
                       [545, 277.5, 3.6], [560, 280.5, 2.6], [568, 285.5, 1.5]])
    # its front end disappears behind liver and pectoral fin
    clear = np.clip((xx - 272.0) / 44.0, 0.0, 1.0)
    clear = clear * clear * (3 - 2 * clear)
    phase, dye = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    p.tube(phase, gut, 2.3)
    p.tube(dye, gut, 0.15)
    for k in range(3):                      # mucosal folds and lumen
        g = gut.copy()
        g[:, 1] += g[:, 2] * (0.52 * (k - 1)) + 0.5 * np.sin(g[:, 0] * (0.16 + 0.05 * k) + k)
        g[:, 2] *= 0.16
        p.tube(phase, g, -0.55 if k == 1 else 0.35)
    p.pm += phase * clear
    p.tan += dye * clear
    # Swim bladder: gas next to water bends light so strongly that its rim is black and its middle clear.
    x, y, rx, ry = SWIM_BLADDER
    ctrl = [[x - rx, y + 0.8], [x - rx * 0.82, y - ry * 0.62], [x - rx * 0.35, y - ry * 1.0], [x + rx * 0.25, y - ry * 0.95],
            [x + rx * 0.80, y - ry * 0.50], [x + rx * 1.03, y + 1.4], [x + rx * 0.72, y + ry * 0.72], [x + rx * 0.1, y + ry * 1.0],
            [x - rx * 0.55, y + ry * 0.82]]
    st, sm = p.outline(ctrl, 8.8, 0.35)
    p.pm -= sm * 21.0 * st
    p.tan *= 1.0 - 0.55 * sm * st
    p.irid += sm * 0.16 * np.clip(0.4 + 0.5 * p.noise("mid", 2.0, 60, 9), 0, 1.4) * st      # silvery gas-gland lining


def _paint_pigment_cells(p: Painter, c: Curves):
    """Melanophores of the four body stripes, the head and the yolk, plus their silvery neighbours."""
    rng = p.rng
    spots = []

    def cell(x, y, size, flat, ang, far=False, arms=None):
        """One melanophore: ragged centre plus branching arms, squeezed by ``flat`` across ``ang``."""
        field = p.melf if far else p.mel
        ca, sa = np.cos(ang), np.sin(ang)

        def put(pts, lo, hi):
            pts = np.asarray(pts, float)
            lx, ly = pts[:, 0], pts[:, 1] * flat
            world = np.column_stack([x + lx * ca - ly * sa, y + lx * sa + ly * ca, np.maximum(pts[:, 2] * np.sqrt(flat), 0.33)])
            box = tube_distance(p._q, p._along, world, X0, Y0, S)
            _paint_pigment(field, p._q, p._along, lo, hi, *box)

        for _ in range(3):
            o = rng.normal(0, 0.22 * size, 2)
            a = rng.uniform(0, np.pi)
            L = size * rng.uniform(0.15, 0.4)
            put([[o[0] - L * np.cos(a), o[1] - L * np.sin(a), size * 0.30], [o[0] + L * np.cos(a), o[1] + L * np.sin(a), size * 0.34]], 0.86, 1.0)
        spread = rng.uniform(-0.10, 0.26)               # contracted ... fully dispersed
        n = arms or int(rng.integers(5, 10))
        a0 = rng.uniform(0, 2 * np.pi)
        for k in range(n):
            a = a0 + 2 * np.pi * (k + rng.normal(0, 0.28)) / n
            L = size * rng.uniform(0.8, 2.0)
            m, pts, r = 6, [[0.0, 0.0, size * 0.26]], size * rng.uniform(0.15, 0.24)
            for q in range(1, m + 1):
                a += rng.normal(0, 0.24)
                pts.append([pts[-1][0] + L / m * np.cos(a), pts[-1][1] + L / m * np.sin(a), max(0.12, r * (1.0 - 0.62 * q / m) * rng.uniform(0.75, 1.3))])
                if q in (2, 4) and rng.random() < 0.55:
                    b = a + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
                    l2 = L * rng.uniform(0.18, 0.42)
                    put([pts[-1], [pts[-1][0] + 0.5 * l2 * np.cos(b), pts[-1][1] + 0.5 * l2 * np.sin(b), r * 0.55],
                         [pts[-1][0] + l2 * np.cos(b + 0.2), pts[-1][1] + l2 * np.sin(b + 0.2), r * 0.3]], 0.30 + spread, 0.60 + 0.5 * spread)
            put(catmull_rom(pts, 4), 0.26 + spread, 0.86)
        if rng.random() < 0.6:
            a, o = rng.uniform(0, np.pi), rng.normal(0, 0.12 * size, 2)
            p.blob(field, x + o[0] * ca - o[1] * flat * sa, y + o[0] * sa + o[1] * flat * ca, 0.24 * size, 0.24 * size * max(flat, 0.35), np.degrees(ang), -0.62, 0.10)
        spots.append((x, y, size))

    slope = lambda name, x: np.arctan(np.gradient(getattr(c, name), 1.0 / S)[int((x - X0) * S)])
    # Dorsal stripe: two rows of cells wrapped over the back, seen nearly edge-on
    for far in (False, True):
        x = 232.0 + rng.uniform(0, 14)
        while x < 866:
            tail = np.interp(x, [240, 866], [1.0, 0.55])
            cell(x, c.at("dorsal", x) + rng.uniform(1.2, 4.2) * tail, rng.uniform(3.2, 6.6) * tail, rng.uniform(0.26, 0.48), slope("dorsal", x), far)
            x += rng.gamma(5.0, 3.6) * (0.6 + 0.4 * tail)
    # Lateral stripe: sparse cells strung along the horizontal septum
    x = 300.0 + rng.uniform(0, 20)
    while x < 800:
        cell(x, c.at("axis", x) + rng.normal(0.4, 1.0), rng.uniform(2.2, 4.4), rng.uniform(0.30, 0.6), slope("axis", x) + rng.normal(0, 0.1))
        x += rng.gamma(3.2, 9.5)
    # Ventral stripe: dense above the gut, then along the lower edge of the tail
    for far in (False, True):
        x = 300.0 + rng.uniform(0, 12)
        while x < 868:
            tail = np.interp(x, [300, 868], [1.0, 0.5])
            y = c.at("belly", x) - rng.uniform(0.2, 2.6) * tail - (2.0 if x < 560 else 0.6)
            if 322 < x < 386:
                y = SWIM_BLADDER[1] - SWIM_BLADDER[3] * np.sqrt(max(0.05, 1 - ((x - SWIM_BLADDER[0]) / 30.0) ** 2)) + rng.uniform(-1.5, 2.5)
            cell(x, y, rng.uniform(2.8, 5.6) * tail, rng.uniform(0.28, 0.6), slope("axis", x) + rng.normal(0, 0.12), far)
            x += rng.gamma(4.2, 3.2) * (0.55 + 0.45 * tail) * (0.62 if 322 < x < 386 else 1.0)
    # Yolk: big flat cells spread over the ball, foreshortened towards its rim
    for x, y in ((275, 336), (299, 349), (331, 345), (362, 329), (318, 318), (288, 309), (396, 303), (352, 303), (428, 293), (462, 290), (498, 287), (532, 285)):
        x, y = x + rng.normal(0, 4.5), y + rng.normal(0, 3.0)
        cell(x, y, rng.uniform(4.2, 7.4) * (0.72 if x > 415 else 1.0), rng.uniform(0.5, 0.95) * (0.6 if x > 415 else 1.0), rng.uniform(-0.5, 0.5), rng.random() < 0.3)
    # Head: a few very large cells over the brain, some on its far side
    for x, y in ((128, 211), (150, 199), (168, 193.5), (182, 199), (197, 195), (212, 197), (229, 203), (240, 198), (204, 209), (121, 224), (186, 288), (160, 286)):
        x, y = x + rng.normal(0, 3.0), y + rng.normal(0, 1.6)
        if np.hypot((x - EYE[0]) / EYE[2], (y - EYE[1]) / EYE[3]) < 1.30:
            continue                         # none sits on the eyeball
        near_rim = np.clip((y - c.at("dorsal", x)) / 14.0, 0.25, 1.0)
        cell(x, max(y, c.at("dorsal", x) + 2.0), rng.uniform(4.0, 7.2), 0.32 + 0.6 * near_rim * rng.uniform(0.7, 1.0), slope("dorsal", x), rng.random() < 0.25)
    # Ragged edges: pigment granules do not stop at a clean line
    rag = 0.10 * p.noise("fine", 3.4, 17, 3) + 0.10 * p.noise("mid", 4.6, 71, 9) + 0.07 * p.noise("mid", 2.1, 5, 40)
    # Arms lie in the skin: they follow it around the rim instead of reaching into the medium
    skin = cv2.GaussianBlur((p.tan + p.yolk > 0.17).astype(np.float32), (0, 0), 0.35 * S)
    skin = np.clip(2.4 * skin - 1.1, 0.0, 1.0)
    for f in (p.mel, p.melf):
        np.maximum((f + rag * (f > 0.05)) * skin, 0.0, out=f)
    # Iridophores: shiny plates hugging the dorsal, ventral and yolk stripes
    for _ in range(150):
        x = rng.uniform(245, 850)
        which = rng.random()
        y = c.at("dorsal", x) + rng.uniform(1.0, 5.0) if which < 0.4 else c.at("belly", x) - rng.uniform(-1.0, 4.0)
        r = rng.uniform(0.6, 2.4)
        p.blob(p.irid, x, y, r * 1.7, r * 0.7, np.degrees(slope("axis", x)) + rng.normal(0, 12), rng.uniform(0.15, 0.55), 0.18)
    return np.array(spots)


def _paint_blood_sites(p: Painter, c: Curves):
    """Vessel walls in transmitted light and the lumpy blood-forming tissue below the tail aorta."""
    for name, r, x0, x1 in (("aorta", 2.3, 236, 846), ("vein", 2.9, 246, 800)):
        x = np.linspace(x0, x1, 160)
        taper = np.interp(x, [x0, 600, x1], [1.0, 0.95, 0.45])
        pts = np.column_stack([x, c.at(name, x), r * taper])
        p.tube(p.pm, pts, -0.42)
        for side in (-1, 1):
            wall = pts.copy()
            wall[:, 1] += side * pts[:, 2]
            wall[:, 2] = 0.42
            p.tube(p.pm, wall, 0.34)
    for _ in range(420):
        x = 566 + 230 * p.rng.beta(1.2, 1.7)
        top, bot = c.at("aorta", x) + 2.4, c.at("belly", x) - 1.0
        if bot > top:
            r = p.rng.uniform(0.7, 1.15)
            p.blob(p.pm, x, p.rng.uniform(top, bot), r, r * p.rng.uniform(0.8, 1.0), 0, 0.42, 0.06, -0.05)


# ── Vessels ──────────────────────────────────────────────────────────────────

@dataclass
class Vessel:
    """One blood vessel: centre line with radius, depth, brightness and place in the circuit."""

    name: str
    pts: np.ndarray          # (n, 3) x, y, radius
    z: float                 # um
    speed: float             # mean flow, world units / s (0 = no blood cells)
    pulse: float             # 0 steady ... 1 strongly pulsatile
    amp: float = 0.8         # GFP brightness
    isv: int = -1
    next: tuple = ()         # names of downstream vessels
    weight: float = 1.0      # share of the flow entering from upstream


def make_vessels(rng: np.random.Generator, c: Curves, som: np.ndarray) -> tuple[list[Vessel], int]:
    """Closed circuit: heart - gill arches - aorta - tail loop, segmentals and head - veins - heart."""
    out: list[Vessel] = []

    def add(name, ctrl, z, speed=0.0, pulse=0.2, amp=0.8, wob=0.5, nxt=(), weight=1.0, isv=-1, smooth=8, tort=0.0):
        """Vessel through control points; ``tort`` adds the small irregular bends and bulges of capillaries."""
        k = np.asarray(ctrl, float).copy()
        k[1:-1, :2] += rng.normal(0, wob, (len(k) - 2, 2))
        c_ = catmull_rom(k, smooth)
        if tort > 0.0 and len(c_) > 8:
            u = np.linspace(0.0, 1.0, len(c_))
            size = np.hypot(*np.ptp(c_[:, :2], axis=0))
            hold = np.sin(np.pi * u) ** 0.5               # ends stay on their parent vessels
            for q in range(3):
                w = sum(rng.normal() / k_ * np.sin(2 * np.pi * k_ * u * max(1.0, size / 28.0) + rng.uniform(0, 6.28)) for k_ in (1, 2, 3))
                if q < 2:
                    c_[:, q] += tort * 0.75 * min(1.0, size / 14.0) * hold * w
                else:
                    c_[:, 2] *= (1.0 + 0.16 * w).clip(0.6, 1.6)
        out.append(Vessel(name, c_, z, speed, pulse, amp, isv, tuple(nxt), weight))

    # Trunk axis. The tail end of the artery bends round into the vein.
    x = np.linspace(236, 820, 74)
    art = np.column_stack([x, c.at("aorta", x) + 0.35 * np.sin(x * 0.045 + rng.uniform(0, 6)), np.interp(x, [236, 560, 820], [2.5, 2.2, 1.35])])
    tail_y = c.at("vein", 820)
    loop = [[832, c.at("aorta", 832) + 0.3, 1.2], [839, c.at("aorta", 836) + 1.7, 1.15], [834, tail_y + 0.4, 1.3], [820, tail_y, 1.6]]
    root = catmull_rom([[203, 244.6, 1.3], [214, 245.4, 1.6], [225, 246.6, 2.0], [*art[0, :2], 2.4]], 6)[:-1]
    out.append(Vessel("aorta", np.vstack([root, art, catmull_rom(loop, 6)]), 4.0, 62.0, 0.85, 1.0, -1, ("vein",), 1.0))
    x = np.linspace(820, 250, 74)
    ven = np.column_stack([x, c.at("vein", x) + 0.45 * np.sin(x * 0.06 + rng.uniform(0, 6)), np.interp(x, [250, 560, 640, 820], [3.1, 2.8, 2.5, 1.6])])
    bend = catmull_rom([[*ven[-1, :2], 3.1], [247.2, 257, 3.2], [246, 263, 3.3]], 6)[1:]
    out.append(Vessel("vein", np.vstack([ven, bend]), 0.0, 40.0, 0.28, 0.80, -1, ("ccv",), 1.0))
    # Duct over the front of the yolk back to the atrium
    add("ccv", [[246.5, 259, 3.2], [246, 266, 3.5], [249.5, 277, 3.7], [253.5, 288, 3.6], [252, 296, 3.4], [249, 301, 3.2]], 10.0, 34.0, 0.35, 0.62, 0.4, ("heart",))
    add("heart", [[249, 301, 2.8], [232, 301, 2.8], [220, 306, 2.4], [208, 309, 2.4], [203, 299, 1.9], [199, 291, 1.5]], 16.0, 0.0, 1.0, 0.0, 0.0,
        ("arch3", "arch4", "arch5", "arch6"))
    # Gill arch arteries into the paired roots of the aorta; the front one feeds the head
    for k, wgt in zip(range(4), (1.2, 1.0, 1.0, 0.8)):
        x = 186 + 9.5 * k
        add(f"arch{3 + k}", [[199, 291, 1.4], [x - 4, 287 - 1.3 * k, 1.1], [x + 5, 276, 1.05], [x + 9, 262, 1.05], [x + 12 - 2.4 * k, 251, 1.2], [(206, 212, 220, 229)[k], (245, 245.6, 246.3, 247)[k], 1.4]],
            20.0 - 7 * k, 44.0, 0.9, 0.62, 0.7, ("ica",) if k == 0 else ("aorta",), wgt)
    # Head: internal carotid under the brain, hindbrain channels, drained by the head sinus
    add("ica", [[206, 245, 1.5], [194, 246, 1.4], [180, 250, 1.3], [167, 245, 1.2], [160, 228, 1.1], [160, 216, 1.1]], 6.0, 36.0, 0.7, 0.70, 0.6, ("pcs", "bca", "eye"), tort=0.35)
    add("pcs", [[160, 216, 1.1], [150, 214, 1.0], [138, 210, 1.0], [126, 212, 0.9], [117, 221, 0.8], [117, 235, 0.8], [124, 248, 0.9], [134, 258, 1.0], [150, 265, 1.1], [168, 260, 1.4]], 26.0, 26.0, 0.4, 0.60, 0.8, ("phs",), tort=0.7)
    add("bca", [[160, 216, 1.1], [172, 218, 1.1], [184, 222, 1.1], [198, 220, 1.2], [214, 224, 1.2], [230, 229, 1.0], [246, 229.5, 0.8], [262, c.at("axis", 262) - 9.5, 0.7], [280, c.at("axis", 280) - 9, 0.65],
                [287, c.at("axis", 287) - 4, 0.65], [289, c.at("vein", 289), 0.9]], 2.0, 30.0, 0.5, 0.60, 0.4, ("vein",), tort=0.6)
    add("eye", [[160, 216, 0.9], [159, 227, 0.8], [158, 238, 0.7], [152, 245, 0.7], [146, 240, 0.7], [148, 232, 0.6], [156, 230, 0.6], [163, 238, 0.7], [168, 252, 0.9], [170, 259, 1.0]], 30.0, 16.0, 0.3, 0.42, 0.3, ("phs",), 0.5, tort=0.4)
    sinus = np.array([[168, 260, 1.4], [180, 254, 1.6], [192, 244, 1.7], [202, 240, 1.7], [216, 241, 1.8], [232, 243, 2.0], [244, 246, 2.2], [250, c.at("vein", 250), 2.4]])
    for k in range(7):          # central arteries loop through the hindbrain
        x = 177 + 11.0 * k + rng.uniform(-3.5, 3.5)
        lift = rng.uniform(-3.0, 4.5)
        add(f"cta{k}", [[x, 220 + 0.9 * k, 0.8], [x + rng.normal(0, 2), 212 + 0.8 * k, 0.65], [x + rng.normal(1, 1.5), 205 + 0.6 * k + lift, 0.6], [x + rng.uniform(2, 6), 200 + 0.6 * k + lift, 0.6], [x + rng.uniform(6, 11), 202 + 0.7 * k + lift, 0.6], [x + rng.uniform(6, 13), 208 + 0.8 * k, 0.65], [x + 13, 215 + 0.8 * k, 0.75], [min(x + 16, 250), 232, 0.85], [min(x + 18, 250), np.interp(min(x + 18, 250), sinus[:, 0], sinus[:, 1]), 0.9]],
            rng.uniform(-22, 26), 18.0 if k in (1, 3, 5) else 0.0, 0.3, rng.uniform(0.38, 0.62), 1.3, ("phs",), 0.5, tort=0.7)
    add("phs", sinus, 20.0, 32.0, 0.25, 0.66, 0.5, ("ccv",), tort=0.5)
    add("mcev", [[196, 189.5, 0.9], [193, 197, 1.0], [191, 207, 1.0], [190, 219, 1.1], [188, 232, 1.2], [190, 243, 1.4]], 28.0, 0.0, 0.2, 0.62, 0.9, tort=0.6)
    add("dlv", [[118, 222, 0.6], [131, 206, 0.8], [150, 195, 0.8], [172, 190, 0.9], [196, 192.5, 1.0], [222, 196, 0.9], [248, 200, 0.8], [270, 203, 0.7]], 8.0, 0.0, 0.2, 0.50, 0.9, tort=0.7)
    for a0, r in ((0.0, 0), (1.1, 1), (2.2, 2), (3.3, 3), (4.4, 4), (5.4, 5)):  # radial vessels on the eye cup
        a = a0 + rng.normal(0, 0.15)
        add(f"eye{r}", [[EYE[0] + 0.36 * EYE[2] * np.cos(a), EYE[1] + 0.36 * EYE[3] * np.sin(a), 0.6], [EYE[0] + 0.7 * EYE[2] * np.cos(a + 0.12), EYE[1] + 0.7 * EYE[3] * np.sin(a + 0.12), 0.55],
                        [EYE[0] + 1.03 * EYE[2] * np.cos(a + 0.05), EYE[1] + 1.03 * EYE[3] * np.sin(a + 0.05), 0.6]], 34.0, amp=0.30, wob=0.7, tort=0.4)
    th = np.linspace(0, 2 * np.pi, 15)
    ring = np.column_stack([EYE[0] + EYE[2] * (0.37 + 0.02 * np.cos(3 * th)) * np.cos(th), EYE[1] + EYE[3] * (0.37 + 0.015 * np.sin(2 * th)) * np.sin(th), np.full(15, 0.65)])
    add("eyering", ring, 34.0, amp=0.34, wob=0.12, tort=0.3)
    ring[:, :2] = np.column_stack([EYE[0] + 1.03 * EYE[2] * np.cos(th), EYE[1] + 1.03 * EYE[3] * np.sin(th)])
    add("eyerim", ring, 34.0, amp=0.32, wob=0.15, tort=0.5)
    # Brain capillaries: a loose web between the big vessels, at all depths
    knots = np.array([[128, 208], [140, 204], [152, 200], [164, 196], [177, 196], [189, 201], [170, 208], [183, 212], [197, 209], [208, 204], [220, 206],
                      [232, 210], [158, 209], [146, 212], [205, 216], [219, 217], [175, 222], [190, 226], [240, 218], [128, 219]], float)
    knots += rng.normal(0, 2.2, knots.shape)
    for i in range(len(knots)):
        near = np.argsort(np.hypot(*(knots - knots[i]).T))[1:5]
        for j_ in near[rng.random(4) < 0.30]:
            a, b = knots[i], knots[j_]
            bend = rng.normal(0, 0.28, 2)[:, None] * np.array([[b[1] - a[1], a[0] - b[0]]])
            r = rng.uniform(0.5, 0.85)
            add(f"cap{len(out)}", [[*a, r], [*(a + (b - a) * 0.35 + bend[0]), r * 0.85], [*(a + (b - a) * 0.7 + bend[1]), r * 0.85], [*b, r]],
                rng.uniform(-34, 34), amp=rng.uniform(0.28, 0.55), wob=0.2, tort=0.8)
    # Lower jaw and pectoral fin loops
    add("jaw", [[184, 287.6, 0.9], [170, 288, 0.8], [150, 283, 0.7], [132, 278, 0.7], [118, 272, 0.6], [112, 265, 0.6], [122, 263, 0.6], [140, 268, 0.7], [160, 267, 0.8], [176, 258, 1.0]], 12.0, 14.0, 0.4, 0.40, 0.6, ("phs",), tort=0.6)
    add("fin", [[250, 262, 0.9], [262, 257, 0.8], [280, 250, 0.7], [297, 247.5, 0.65], [303, 252, 0.6], [292, 260, 0.6], [272, 265, 0.7], [254, 266, 0.8]], 48.0, 0.0, 0.3, 0.42, 0.5, tort=0.5)

    # Intersegmental vessels: follow the myosepta from aorta (or vein) to the dorsal vessel, left and right
    n_isv = 0
    borders = som[(som > 252) & (som < 822)]
    for j, xs in enumerate(borders):
        for far in (False, True):
            dx = (0.0 if not far else -3.0) + rng.normal(0, 0.5)
            arterial = rng.random() < 0.5
            pts = []
            for f in np.linspace(0, 1, 9):
                base = c.at("aorta" if arterial else "vein", xs)
                top = c.at("dlav", xs + 8)
                y = base + (top - base) * f
                rel = y - c.at("axis", xs)
                up, down = c.at("axis", xs) - c.at("dorsal", xs), c.at("belly", xs) - c.at("axis", xs)
                pts.append([xs + dx + _chevron(rel, up, down), y, 0.82 + 0.10 * rng.normal()])
            pts = np.array(pts)
            pts[1:-1, 0] += rng.normal(0, 0.42, 7)
            pts[0, 2] = pts[-1, 2] = 1.0
            r = catmull_rom(pts, 5)
            r = r if arterial else r[::-1]       # venous vessels carry blood back down
            out.append(Vessel(f"isv{j}{'f' if far else 'n'}", r, -26.0 if far else 26.0, rng.uniform(13, 22), 0.45, (0.42 if far else 0.72) * rng.uniform(0.8, 1.15),
                              2 * j + int(far), ("dlav" if arterial else "vein",), 0.10))
            n_isv = max(n_isv, 2 * j + 2)
    for far in (False, True):
        x = np.linspace(258, 836, 130)
        wav = np.interp(x, np.linspace(258, 836, 46), rng.normal(0, 0.75, 46))
        line = np.column_stack([x, c.at("dlav", x) + wav + (0.0 if not far else 1.3), np.interp(x, [258, 836], [0.95, 0.65])])
        turn = catmull_rom([line[-1], [842, 0.5 * (line[-1, 1] + c.at("vein", 836)), 0.7], [834, c.at("vein", 828) - 0.6, 0.8], [824, c.at("vein", 820), 0.9]], 6)[1:]
        out.append(Vessel("dlav" if not far else "dlavf", np.vstack([line, turn]),
                          14.0 if not far else -14.0, 12.0 if not far else 0.0, 0.25, 0.62 if not far else 0.36, -1, ("vein",), 1.0))
    # Tail vein plexus: a braided net below the vein that is still being pruned
    nodes = []
    x = 574.0
    while x < 762:
        gap = c.at("belly", x) - c.at("vein", x)
        nodes.append([[x + rng.normal(0, 1.2), c.at("vein", x) + gap * f + rng.normal(0, 0.3 + 0.9 * f)] for f in (0.0, 0.42, 0.82)])
        x += rng.uniform(7.5, 12.5)
    for a, b in zip(nodes[:-1], nodes[1:]):
        for (i, k) in ((0, 1), (1, 1), (1, 2), (2, 2), (2, 1), (1, 0)):
            if rng.random() < (0.9 if i == k else 0.72):
                m = [0.5 * (a[i][0] + b[k][0]), 0.5 * (a[i][1] + b[k][1]) + rng.normal(0, 1.1)]
                r = rng.uniform(0.85, 1.7)
                name = f"cvp{len(out)}"
                add(name, [[*b[k], r], [*m, r * rng.uniform(0.8, 1.2)], [*a[i], r]], rng.uniform(-8, 8), amp=rng.uniform(0.45, 0.70), wob=0.0)
    # Flow channels through that net: each runs forward along a row, then rises into the vein
    for q, (row, last) in enumerate(((1, 2), (1, 9), (2, 5), (2, 11))):
        first = min(len(nodes) - 1, last + int(rng.integers(5, 9)))
        path = [[*nodes[first][0], 0.9]] + [[*nodes[i][row], 1.0] for i in range(first - 1, last, -1)] + [[*nodes[last][1], 1.0], [*nodes[last - 1][0], 0.9]]
        add(f"cvp_lane{q}", path, 0.0, 15.0, 0.2, 0.0, 0.0, ("vein",), 0.05)
    # Subintestinal basket draped over the yolk
    top = [[254, 280.5, 1.0]] + [[x, 283 + rng.normal(0, 0.5), 0.85] for x in np.linspace(268, 470, 12)]
    # fed by an artery that leaves the aorta behind the swim bladder and crosses the gut
    feed = [[482, c.at("aorta", 482), 1.1], [483, 257, 1.0], [480, 268, 0.95], [477, 279, 0.9]]
    add("siv", feed + top[::-1], 24.0, 11.0, 0.2, 0.55, 0.0, ("ccv",), 0.2, tort=0.7)
    lowest = [[x, 283 + (21 + rng.normal(0, 3.2)) * np.sin(np.pi * np.clip((x - 262) / 190, 0, 1)) ** 0.8, 0.8] for x in np.linspace(268, 446, 12)]
    add("siv2", lowest[::-1], 24.0, 9.0, 0.2, 0.52, 0.0, ("siv",), 0.1, tort=0.7)
    for a, b in zip(top[2:10], lowest[1:9]):
        if rng.random() < 0.18:
            continue
        a = [a[0] + rng.normal(0, 4.0), a[1], a[2]]
        mx, my = 0.5 * (a[0] + b[0]) + rng.normal(0, 4), 0.5 * (a[1] + b[1]) + rng.normal(0, 2)
        add(f"siv{len(out)}", [a, [mx, my, 0.65], b], 35.0, amp=rng.uniform(0.35, 0.55), wob=0.4, tort=0.6)
    return out, n_isv


# ── Atlas assembly ───────────────────────────────────────────────────────────

@dataclass
class Atlas:
    phi: list            # mip levels, int16 (h, w, 3)
    ink: list            # mip levels, uint8 (h, w, 8)
    gfp: list            # mip levels, uint8 (h, w, 8)
    curves: Curves
    vessels: list
    n_isv: int
    melanophores: np.ndarray


def _to_u8(a, top):
    return np.clip(a * (255.0 / top), 0, 255).astype(np.uint8)


INK_TOP = (1.4, 1.4, 1.2, 1.2, 1.1, 1.0, 1.0, 2.0)   # value stored as 255 in each ink channel


def _mips(planes, tops, dtype):
    levels = []
    for lv in range(3):
        if lv:
            planes = [cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2), interpolation=cv2.INTER_AREA) for p in planes]
        if dtype is np.int16:
            levels.append(np.dstack([np.clip(p * t, -32767, 32767).astype(np.int16) for p, t in zip(planes, tops)]))
        else:
            levels.append(np.dstack([_to_u8(p, t) for p, t in zip(planes, tops)]))
    return levels


@lru_cache(maxsize=3)
def get_atlas(seed: int) -> Atlas:
    """Paint the larva for ``seed`` (about a second; kept for the last few animals)."""
    p = Painter(seed)
    rng = p.rng
    c = make_curves(rng)
    som = somite_borders(rng)
    idx = np.interp(c.xs, som, np.arange(len(som)), left=-1.0, right=len(som) - 1.001)
    f32 = lambda a: np.asarray(a, np.float32)
    t = p.t
    _paint_fin(p.pm, p.tan, c.dorsal, c.ventral, c.axis, c.fin_top, c.fin_bottom, t["fine"], t["mid"], t["cloud"], t["fibre"])
    _paint_trunk(p.pn, p.pm, p.pf, p.tan, p.xan, c.dorsal, c.ventral, c.axis, c.noto, c.cord, c.belly, idx,
                 np.append(np.diff(som), 8.0), float(rng.uniform(3.0, 5.5) * rng.choice([-1, 1])),
                 t["fine"], t["mid"], t["cloud"], t["fibre"], t["edge"], t["near"])
    # Staggered seeds, two or three across the rod
    vx, vy, vw, x = [], [], [], NOTO_X0
    while x < NOTO_X1 + 6:
        hn = c.at("noto", x)
        vx.append(x + rng.normal(0, 1.0))
        # mostly two staggered rows, now and then one big cell that fills the whole rod
        vy.append(rng.uniform(-1.6, 1.6) if rng.random() < 0.22 else (1 if len(vy) % 2 else -1) * rng.uniform(1.6, 5.4))
        vw.append(rng.uniform(0.0, 3.6))
        x += hn * rng.uniform(0.46, 1.10)
    order = np.argsort(vx)
    _paint_notochord(p.pm, p.tan, c.axis, c.noto, np.array(vx)[order], np.array(vy)[order], np.array(vw)[order], t["cloud"], t["fibre"])
    _paint_fin_cells(p, c)
    _paint_head(p, c)
    _paint_viscera(p)
    _paint_blood_sites(p, c)
    spots = _paint_pigment_cells(p, c)
    # The far eye peeks out from behind the near one because no larva lies perfectly level
    dummy = np.zeros_like(p.irid)
    far = np.zeros_like(p.dark)
    _paint_eye(p.pf, far, dummy, EYE[0] - 5.0, EYE[1] - 4.0, EYE[2] * 0.97, EYE[3] * 0.97, t["fine"], t["mid"], t["cloud"])
    p.melf += 0.9 * far
    _paint_eye(p.pn, p.dark, p.irid, *EYE, t["fine"], t["mid"], t["cloud"])
    # Ear stones on top of everything else in the head
    for ox, oy, r in ((OTIC[0] - 7.5, OTIC[1] + 5.2, 2.3), (OTIC[0] + 6.5, OTIC[1] + 3.6, 3.5)):
        p.blob(p.pn, ox, oy, r * 1.08, r * 0.95, rng.uniform(0, 180), 5.0, 0.05, 0.5)
        p.blob(p.tan, ox, oy, r * 1.0, r * 0.9, 0, 0.35, 0.05)

    # Unresolved refraction: gradient energy of the fine map that coarser views cannot show
    phi = [f32(p.pn), f32(p.pm), f32(p.pf)]
    tot = phi[0] + phi[1] + phi[2]
    gx, gy = cv2.Sobel(tot, cv2.CV_32F, 1, 0, scale=S / 8), cv2.Sobel(tot, cv2.CV_32F, 0, 1, scale=S / 8)
    big = cv2.GaussianBlur(tot, (0, 0), 5.0)
    bx, by = cv2.Sobel(big, cv2.CV_32F, 1, 0, scale=S / 8), cv2.Sobel(big, cv2.CV_32F, 0, 1, scale=S / 8)
    rough = cv2.GaussianBlur((gx - bx) ** 2 + (gy - by) ** 2, (0, 0), 4.0)
    scat = np.minimum(rough, 2.0)

    vessels, n_isv = make_vessels(rng, c, som)
    gfp = [np.zeros((H, W), np.float32) for _ in range(8)]
    # The plexus is one connected cavity with pillars of tissue in it, so its tubes are merged first
    x0, y0, x1, y1 = W, H, 0, 0
    for v in vessels:
        if v.name.startswith("cvp") and v.amp > 0.0:
            b = tube_distance(p._q, p._along, np.asarray(v.pts, np.float64), X0, Y0, S)
            x0, y0, x1, y1 = min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3])
    _paint_vessel(gfp[1], p._q, p._along, 0.62, 0.40, 1.0, t["fine"], t["cloud"], -1, False, gfp[ISV_ID], gfp[ISV_F], x0, y0, x1, y1)
    for k, v in enumerate(vessels):
        if v.amp <= 0.0 or v.name.startswith("cvp"):
            continue
        layer = 0 if v.z > 12 else (1 if v.z > -12 else 2)
        box = tube_distance(p._q, p._along, np.asarray(v.pts, np.float64), X0, Y0, S)
        _paint_vessel(gfp[layer], p._q, p._along, v.amp, min(0.85, 0.62 / v.pts[:, 2].mean()), float(k + 1), t["fine"], t["cloud"],
                      v.isv, v.next == ("vein",), gfp[ISV_ID + 2 * (layer == 2)], gfp[ISV_F + 2 * (layer == 2)], *box)
        # endothelial nuclei bulge out of the wall and are the brightest spots of the vessel
        length = np.hypot(*np.diff(v.pts[:, :2], axis=0).T).sum()
        for _ in range(int(length / 9.0) if v.isv < 0 else rng.integers(1, 3)):
            i = int(rng.integers(2, max(3, len(v.pts) - 2)))
            d = v.pts[min(i + 1, len(v.pts) - 1), :2] - v.pts[i - 1, :2]
            off = rng.choice([-1, 1]) * v.pts[i, 2] * 0.75
            nn = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
            p.blob(gfp[layer], v.pts[i, 0] + nn[0] * off, v.pts[i, 1] + nn[1] * off, 1.5, 0.75, np.degrees(np.arctan2(d[1], d[0])), 0.42 * v.amp, 0.05)
    # Which segmental vessel a pixel belongs to, with a margin so that a retracting vessel leaves nothing behind
    for q in (ISV_ID, ISV_ID + 2):
        for _ in range(3):
            wide, empty = cv2.dilate(gfp[q], np.ones((3, 3), np.uint8)), gfp[q] == 0
            gfp[q + 1] = np.where(empty, cv2.dilate(gfp[q + 1], np.ones((3, 3), np.uint8)), gfp[q + 1])
            gfp[q] = np.where(empty, wide, gfp[q])
    # Autofluorescence: yolk above all, a little from skin, gut and pigment cells
    auto = 0.42 * p.yolk + 0.17 * p.tan + 0.10 * p.xan + 0.05 * (p.dark > 0.3)
    auto *= 1.0 - 0.55 * np.clip(p.mel, 0, 1)
    levels = []
    planes = gfp[:3] + [auto]
    for lv in range(3):
        k = 1 << lv
        if lv:
            planes = [cv2.resize(q, (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA) for q in planes]
        levels.append(np.dstack([_to_u8(q, 1.6) for q in planes[:3]] + [_to_u8(planes[3], 1.0)]
                                + [f(gfp[q + i][k // 2::k, k // 2::k]) for q in (ISV_ID, ISV_ID + 2) for i, f in enumerate((lambda a: a.astype(np.uint8), lambda a: _to_u8(a, 1.0)))]))

    ink = [p.tan, p.yolk, p.mel, p.melf, p.dark, p.irid, p.xan, scat]
    return Atlas(_mips(phi, (PHI_SCALE,) * 3, np.int16), _mips(ink, INK_TOP, np.uint8), levels, c, vessels, n_isv, spots)
