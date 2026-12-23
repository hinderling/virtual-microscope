"""Camera view of the plate: Nomarski DIC, myo-2::GFP and myo-3::mCherry.

Everything is painted at camera resolution, only for what is in view, from one
state (``Colony`` + ``Substrate``), so all channels agree at any magnification:

1. ``optical_layers`` paints optical path and absorption into four depth layers -
   things embedded in the agar, the agar surface with lawn and tracks, the middle
   of the animals, and their skin - and blurs each by its distance from focus.
2. DIC is the derivative of the summed optical path along the shear direction.
3. Fluorescence adds the emitting structures in the same way: muscle quadrants
   facing the objective, pharynx and gut in the middle, far quadrants behind.
4. The camera adds uneven illumination, dirt on the optics and noise.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.celegans import anatomy as A
from virtual_microscope.backends.celegans import body as B
from virtual_microscope.backends.celegans import colony as C
from virtual_microscope.backends.celegans.embryo import (
    AGE_BODY, AGE_CELLS_END, N_TEMPLATES, N_TIMES, all_lineages, folded_body,
)
from virtual_microscope.backends.celegans.substrate import periodic_noise
from virtual_microscope.pipeline.image_utils import vignette_map

BG_MEAN = 142.0

# Height of the layers above the middle of a worm (um of focus travel).  Worms are
# flattened by the cover slip, so front and back are closer than their width.
Z_DEEP, Z_AGAR, Z_MID, Z_TOP, Z_FAR = -11.0, -1.0, 0.0, 1.3, -2.4


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large sigmas are done on a reduced image."""
    if sigma < 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 1.7))
    k = min(k, max(1, min(h, w) // 16))
    small = cv2.resize(img, (max(4, w // k), max(4, h // k)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@njit(cache=True, nogil=True, fastmath=True)
def _nomarski(phi, absb, shade, gain, bg):
    """Intensity from the optical path difference between two sheared beams."""
    h, w = phi.shape
    out = np.empty((h, w), np.float32)
    for y in range(h):
        y0 = max(0, y - 1); y1 = min(h - 1, y + 1)
        Y0 = max(0, y - 3); Y1 = min(h - 1, y + 3)
        for x in range(w):
            x0 = max(0, x - 1); x1 = min(w - 1, x + 1)
            X0 = max(0, x - 3); X1 = min(w - 1, x + 3)
            g = (phi[y1, x1] - phi[y0, x0]) * 0.354 + 0.42 * (phi[Y1, X1] - phi[Y0, X0]) * 0.118
            s = math.tanh(gain * g)
            # bright side saturates later than the dark side can go
            v = bg * (1.0 + (0.62 if s > 0 else 0.68) * s) * math.exp(-0.62 * absb[y, x])
            out[y, x] = v * shade[y, x]
    return out


class View:
    """Geometry of one camera frame."""

    def __init__(self, x0, y0, scale, w, h, objective, focus, dof, blur_per_um):
        self.x0, self.y0, self.scale = float(x0), float(y0), float(scale)
        self.w, self.h, self.objective = int(w), int(h), int(objective)
        self.focus, self.dof, self.blur_per_um = float(focus), float(dof), float(blur_per_um)

    def sigma(self, z: float) -> float:
        """Blur of something at height z, in camera pixels."""
        return min(26.0, max(0.0, abs(self.focus - z) - 0.5 * self.dof) * self.blur_per_um)


class Renderer:
    def __init__(self, seed: int):
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed + 31415)
        tile = 0.75 * periodic_noise(rng, 512, 1.35) + 0.65 * periodic_noise(rng, 512, 2.4)
        self.tile = (tile / tile.std()).astype(np.float32)
        self.noise = rng.standard_normal((1024, 1024), dtype=np.float32)
        self._cam_rng = np.random.default_rng(self.seed + 9001)
        self._parts: dict[float, np.ndarray] = {}
        self._buf = [np.zeros(1, np.int64)] * 4
        self._shade_cache: dict[tuple, np.ndarray] = {}

    def reset_camera(self) -> None:
        self._cam_rng = np.random.default_rng(self.seed + 9001)

    # ── who is in view ───────────────────────────────────────────────────

    def _particles(self, key: float, vs: float) -> np.ndarray:
        p = self._parts.get(key)
        if p is None:
            p = A.particle_table(int(key * 1e4) % (2 ** 31), vs)
            if len(self._parts) > 120:
                self._parts.clear()
            self._parts[key] = p
        return p

    def _bodies(self, col, view: View):
        """Visible bodies as (ribbon, half-width px, plump, params, curvature, particle key)."""
        sc = view.scale
        sub = 2 if sc < 1.5 else 4 if sc < 3 else 6 if sc < 6 else 10
        out = []
        for m in col.active:
            w = col.W[m]
            X = (col.X[m] - view.x0) * sc - 0.5
            Y = (col.Y[m] - view.y0) * sc - 0.5
            pad = 2.0 * w[B.RAD] * sc + 4
            if X.max() < -pad or Y.max() < -pad or X.min() > view.w + pad or Y.min() > view.h + pad:
                continue
            k = col.scale[m]
            b = col.brain[m]
            # out of the egg the coils no longer cover each other
            opa = 1.0 - 0.38 * math.exp(-max(0.0, col.time - b["born"]) / 2.5)
            P = np.array([w[B.LEN] * w[B.SHORT], w[B.RAD] / math.sqrt(w[B.SHORT]), sc,
                          A.pharynx_fraction(k), w[B.VENTRAL], w[B.PUMP], col.time, w[B.SEED],
                          min(1.0, max(0.0, (k - 0.80) / 0.10)), b["ov"][0], b["ov"][1], opa, k])
            out.append((A.ribbon(X, Y, sub), P[1] * sc, float(col.plump[m]), P, col.KAP[m],
                        w[B.SEED], float(col.depth[m]), opa))
        return out

    def _eggs(self, col, view: View):
        E = col.eggs
        sc = view.scale
        for e in np.flatnonzero(E[:, C.ELIVE] > 0):
            cx, cy = (E[e, C.EX] - view.x0) * sc - 0.5, (E[e, C.EY] - view.y0) * sc - 0.5
            r = 1.5 * E[e, C.EA] * sc + 3
            if -r < cx < view.w + r and -r < cy < view.h + r:
                yield e, cx, cy

    def _folded(self, col, view: View, e: int, cx: float, cy: float):
        """The coiled embryo in a late egg, as a body like any other."""
        E = col.eggs
        age, sc, seed = E[e, C.EAGE], view.scale, E[e, C.ESEED]
        op = min(1.0, max(0.0, (age - AGE_BODY) / (AGE_CELLS_END - AGE_BODY)))
        if op <= 0.0 or E[e, C.EFADE] > 0:
            return None
        xy, _z, rad = folded_body(age, col.time, seed, E[e, C.EA], E[e, C.EB], B.N_NODES)
        ca, sa = math.cos(E[e, C.EANG]), math.sin(E[e, C.EANG])
        X = cx + sc * (ca * xy[:, 0] - sa * xy[:, 1])
        Y = cy + sc * (sa * xy[:, 0] + ca * xy[:, 1])
        L = float(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])).sum())
        k = L / col.sim.worm_length
        P = np.array([L, rad, sc, A.pharynx_fraction(k), 1.0, 0.0, col.time, seed, 0.0, 0.0, 0.0, op, k])
        return (A.ribbon(X, Y, 2 if sc < 3 else 4), rad * sc, 0.0, P, np.zeros(B.N_NODES), seed, 0.0, op)

    def _map(self, rib, r0: float, plump: float, pad: float, view: View) -> int:
        need = view.w * view.h * 2
        if len(self._buf[0]) != need:
            self._buf = [np.empty(need, np.int64)] + [np.empty(need, np.float32) for _ in range(3)]
        return A.map_body(*rib, r0, plump, pad, view.w, view.h, *self._buf)

    # ── transmitted light ────────────────────────────────────────────────

    def optical_layers(self, col, sub, view: View):
        """Unblurred layers: dict of optical path per depth, absorption, coverage."""
        shape = (view.h, view.w)
        mid, top, deep, absb, cover = (np.zeros(shape, np.float32) for _ in range(5))
        agar, lawn, trench = sub.view(view.x0, view.y0, view.scale, view.w, view.h)
        absb += 0.045 * lawn * (1.0 - 0.7 * np.clip(trench, 0, 1))
        self._scratches(sub, agar, view)
        A.shade_dirt(sub.dirt, agar, deep, absb, view.x0, view.y0, view.scale, self.tile, 0.0)
        self._fibres(sub, agar, absb, view)

        for e, cx, cy in self._eggs(col, view):               # laid eggs lie under the worms
            if col.eggs[e, C.EFREE] > 0:
                self._draw_egg(col, view, e, cx, cy, mid, top, absb, cover, 0)
        for rib, r0, plump, P, _k, key, depth, opa in self._bodies(col, view):
            for layer, op in ((mid, (1.0 - depth) ** 2), (deep, 2.0 * depth * (1.0 - depth))):
                if op <= 0.0:
                    continue
                P[11] = op * opa
                n = self._map(rib, r0, plump, 1.0 + 1.1 * r0, view)
                A.shade_transmitted(n, *self._buf, layer, top if layer is mid else layer, absb, cover, self.tile, P)
                frac = min(1.0, 0.30 + 0.75 * P[12])
                A.splat_particles(self._particles(key, P[4]), frac, *rib, r0, plump, P, 0,
                                  layer, top if layer is mid else layer, absb)
        for e, cx, cy in self._eggs(col, view):               # eggs in the uterus
            if col.eggs[e, C.EFREE] == 0:
                fade = 1.0 - col.depth[int(col.eggs[e, C.EHOST])]
                self._draw_egg(col, view, e, cx, cy, mid, top, absb, cover, 1, fade)
        return {"mid": mid, "top": top, "deep": deep, "agar": agar}, absb, cover

    def _pressed(self, col, view, e, cx, cy) -> np.ndarray:
        """Contact planes (nx, ny, distance) of an egg with its neighbours in the uterus."""
        E, sc = col.eggs, view.scale
        rows = []
        for o in col.uterus(int(E[e, C.EHOST])):
            dx, dy = (E[o, C.EX] - view.x0) * sc - 0.5 - cx, (E[o, C.EY] - view.y0) * sc - 0.5 - cy
            d = math.hypot(dx, dy)
            if o == e or d < 1e-3 or d > 2.2 * E[e, C.EA] * sc:
                continue
            # an egg being laid slips past the others, a fresh one is still soft
            loose = min(1.0, 3.0 * max(E[e, C.ELAY], E[o, C.ELAY])) + max(0.0, 1.0 - min(E[e, C.EAGE], E[o, C.EAGE]) / 0.01)
            rows.append((dx / d, dy / d, 0.5 * d + 1.5 * loose * E[e, C.EA] * sc))
        return np.array(rows, np.float64).reshape(-1, 3)

    def _draw_egg(self, col, view, e, cx, cy, mid, top, absb, cover, inside, fade=1.0):
        E = col.eggs
        age, sc, seed = E[e, C.EAGE], view.scale, float(E[e, C.ESEED])
        a, b = E[e, C.EA] * sc, E[e, C.EB] * sc
        cells, count = all_lineages()
        t = int(seed) % N_TEMPLATES
        p = min(N_TIMES - 1.001, age / (AGE_CELLS_END + 0.02) * (N_TIMES - 1))
        i = int(p)
        n = int(count[t, i + 1])
        now = cells[t, i, :n] * (1.0 - (p - i)) + cells[t, i + 1, :n] * (p - i)
        now = now.astype(np.float64)
        if int(seed) & 8:
            now[:, 1] *= -1.0
        wc = 1.0 - min(1.0, max(0.0, (age - AGE_BODY) / (AGE_CELLS_END - AGE_BODY)))
        shell = min(1.0, 0.25 + age / 0.03) * fade
        gone = E[e, C.EFADE]
        planes = self._pressed(col, view, e, cx, cy) if inside else np.zeros((0, 3))
        if gone > 0.0:                                        # hatched: only the shell is left
            f = min(1.0, gone / 6.0)
            keep = max(0.0, 1.0 - gone / 150.0)
            if f < 1.0:
                A.shade_egg(mid, absb, cover, cx, cy, E[e, C.EANG], a, b, sc, seed, now, 0, 0.0,
                            1.0 - f, inside, self.tile, 0.0, 1.0, planes)
            A.shade_egg(mid, absb, cover, cx, cy, E[e, C.EANG], a, b * (1 - 0.14 * f), sc, seed, now, 0, 0.0,
                        0.0, inside, self.tile, f * keep, 1.0, planes)
            return
        A.shade_egg(mid, absb, cover, cx, cy, E[e, C.EANG], a, b, sc, seed, now, n, wc * fade,
                    shell, inside, self.tile, 0.0, 1.0, planes)
        rib = self._folded(col, view, e, cx, cy)
        if rib is not None:
            r, r0, plump, P, _k, key, _d, _op = rib
            P[11] *= 0.62
            m = self._map(r, r0, plump, 0.8, view)
            A.shade_transmitted(m, *self._buf, mid, top, absb, cover, self.tile, P)
            A.splat_particles(self._particles(key, 1.0), min(1.0, 0.30 + 0.75 * P[12]), *r, r0, plump, P, 0, mid, top, absb)

    def _scratches(self, sub, agar: np.ndarray, view: View) -> None:
        sc = view.scale
        for p, strength, width in sub.scratches:
            q = (p - (view.x0, view.y0)) * sc
            if q[:, 0].max() < -5 or q[:, 1].max() < -5 or q[:, 0].min() > view.w + 5 or q[:, 1].min() > view.h + 5:
                continue
            tmp = np.zeros_like(agar)
            t = np.linspace(0, len(q) - 1, len(q) * 4)
            i = np.arange(len(q))
            q = np.column_stack([np.interp(t, i, q[:, 0]), np.interp(t, i, q[:, 1])])
            s = np.interp(t, i, strength)
            for k in range(len(q) - 1):
                cv2.line(tmp, tuple(int(v * 16) for v in q[k]), tuple(int(v * 16) for v in q[k + 1]),
                         float(s[k]), max(1, int(round(width * sc))), cv2.LINE_AA, 4)
            agar -= 0.085 * cv2.GaussianBlur(tmp, (0, 0), 0.7 + 0.35 * width * sc)

    def _fibres(self, sub, agar: np.ndarray, absb: np.ndarray, view: View) -> None:
        """Lint: thin, smoothly bent threads."""
        sc = view.scale
        for x, y, kind, size, ang, seed, _z in sub.dirt:
            if kind != 3:
                continue
            q = np.array([(x - view.x0) * sc, (y - view.y0) * sc])
            if (q < -size * sc).any() or q[0] > view.w + size * sc or q[1] > view.h + size * sc:
                continue
            s = np.linspace(-1, 1, 40)
            th = ang + 0.9 * np.sin(1.7 * s + seed) + 0.5 * np.sin(4.1 * s + 2 * seed)
            pts = np.cumsum(np.column_stack([np.cos(th), np.sin(th)]), axis=0) * size * sc / 40
            pts = ((pts - pts.mean(0) + q) * 16).astype(np.int32).reshape(-1, 1, 2)
            tmp = np.zeros_like(agar)
            cv2.polylines(tmp, [pts], False, 1.0, max(1, int(round(0.7 * sc))), cv2.LINE_AA, 4)
            tmp = cv2.GaussianBlur(tmp, (0, 0), 0.6 + 0.12 * sc)
            agar += 0.16 * tmp
            absb += 0.22 * tmp

    def focus_sum(self, layers, cover, view: View, psf: float) -> np.ndarray:
        """Optical path as focused: every layer blurred by its own distance."""
        agar = layers["agar"]
        agar = agar * (1.0 - 0.82 * np.clip(cover, 0.0, 1.0))  # animals hide the lawn beneath them
        zs = {"agar": Z_AGAR, "mid": Z_MID, "top": Z_TOP, "deep": Z_DEEP}
        groups: dict[float, np.ndarray] = {}
        for name, z in zs.items():
            f = agar if name == "agar" else layers[name]
            if name == "deep" and not f.any():
                continue
            s = round(math.hypot(psf, view.sigma(z)), 2)
            groups[s] = f if s not in groups else groups[s] + f
        total = None
        for s, f in groups.items():
            g = fast_blur(f, s)
            total = g if total is None else total + g
        return total

    def render_dic(self, col, sub, view: View) -> np.ndarray:
        layers, absb, cover = self.optical_layers(col, sub, view)
        psf = 0.62 if view.scale < 3 else 0.80 if view.scale < 6 else 1.15
        phi = self.focus_sum(layers, cover, view, psf)
        absb = fast_blur(absb, math.hypot(psf, view.sigma(Z_MID)))
        gain = 4.4 * view.scale ** 0.66
        return _nomarski(phi, absb, self._lamp(view, "dic"), gain, BG_MEAN)

    # ── fluorescence ─────────────────────────────────────────────────────

    def render_fluo(self, col, sub, view: View, mode: int) -> np.ndarray:
        """Photon image of myo-2::GFP (mode 1) or myo-3::mCherry (mode 2)."""
        shape = (view.h, view.w)
        near, far = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        bodies = [(b, 1.0) for b in self._bodies(col, view)]
        for b, _on in bodies:
            b[3][11] = 1.0                                    # crossing coils hide nothing here
        first = 0.70 if mode == 1 else 0.62                   # promoters switch on in the egg
        for e, cx, cy in self._eggs(col, view):
            on = min(1.0, max(0.0, (col.eggs[e, C.EAGE] - first) / 0.12))
            f = self._folded(col, view, e, cx, cy)
            if f is not None:
                bodies.append((f, on))
        for (rib, r0, plump, P, kap, key, depth, _op), on in bodies:
            P[11] *= (1.0 - depth) ** 1.5
            n = self._map(rib, r0, plump, 0.6, view)
            if mode == 1:
                A.shade_pharynx_gfp(n, *self._buf, near, self.tile, P, on)
                A.splat_particles(self._particles(key, P[4]), min(1.0, 0.30 + 0.75 * P[12]), *rib, r0, plump,
                                  P, 1, near, near, near)
            else:
                A.shade_muscle(n, *self._buf, near, far, self.tile, P, kap, on)
        psf = 0.70 if view.scale < 3 else 0.95 if view.scale < 6 else 1.5
        if mode == 1:
            img = fast_blur(near, math.hypot(psf, view.sigma(Z_MID)))
        else:
            img = fast_blur(near, math.hypot(psf, view.sigma(Z_TOP))) \
                + fast_blur(far, math.hypot(psf, view.sigma(Z_FAR)))
        # light from above and below the focal plane, scattered in the animal
        glow = 0.13 * fast_blur(img, 3.2 * view.scale ** 0.7) + 0.07 * fast_blur(img, 13.0 * view.scale ** 0.6)
        lawn = sub.view_lawn(view.x0, view.y0, view.scale, view.w, view.h)
        back = (2.2 if mode == 1 else 0.9) * fast_blur(lawn, 2.0 * view.scale) + 1.2
        return (img * 0.92 + glow + back) * self._lamp(view, "epi")

    # ── lamp, optics, camera ─────────────────────────────────────────────

    def _lamp(self, view: View, kind: str) -> np.ndarray:
        """Uneven illumination and dirt on the optics; fixed to the camera."""
        key = (kind, view.h, view.w, view.objective)
        m = self._shade_cache.get(key)
        if m is not None:
            return m
        rng = np.random.default_rng(self.seed + 77 + view.objective)
        yy, xx = np.mgrid[0:view.h, 0:view.w].astype(np.float32)
        nx, ny = xx / view.w - 0.5, yy / view.h - 0.5
        if kind == "dic":
            # sheared light never extinguishes evenly: a slope across the field
            m = 1.0 + 0.055 * nx - 0.075 * ny - 0.16 * ((nx - 0.06) ** 2 + (ny + 0.04) ** 2)
            for _ in range(7):                                # dust near a field plane
                x, y, r = rng.uniform(0, view.w), rng.uniform(0, view.h), rng.uniform(5, 17)
                d = np.hypot(xx - x, yy - y)
                m -= rng.uniform(0.006, 0.02) * (np.exp(-(d / r) ** 4) - 0.6 * np.exp(-((d - r) / 2.2) ** 2))
        else:
            m = 1.04 * vignette_map((view.h, view.w), 0.16) * (1.0 + 0.05 * nx + 0.03 * ny)
        self._shade_cache[key] = m = m.astype(np.float32)
        return m

    def camera(self, img: np.ndarray, mode: int, gain: float) -> np.ndarray:
        """Exposure, photon noise and read noise."""
        if gain <= 0.0:
            return np.zeros(img.shape[:2], np.uint8)
        h, w = img.shape[:2]
        oy, ox = (int(v) for v in self._cam_rng.integers(0, 1024 - 512, 2)) if max(h, w) <= 512 else (0, 0)
        n = self.noise[oy:oy + h, ox:ox + w]
        if n.shape != (h, w):
            n = np.resize(self.noise, (h, w))
        if self._cam_rng.random() < 0.5:
            n = n[:, ::-1]
        return _expose(img.astype(np.float32, copy=False), np.ascontiguousarray(n), float(gain),
                       0.0 if mode == 0 else 4.4, 0.85 if mode == 0 else 1.45, 0.022 if mode == 0 else 0.075)


@njit(cache=True, nogil=True, fastmath=True)
def _expose(img, noise, gain, offset, read, shot):
    h, w = img.shape
    out = np.empty((h, w), np.uint8)
    for y in range(h):
        for x in range(w):
            v = max(0.0, img[y, x] * gain)
            v = v + offset + noise[y, x] * math.sqrt(read * read + shot * v) + 0.5
            out[y, x] = 0 if v < 0 else (255 if v > 255 else int(v))
    return out
