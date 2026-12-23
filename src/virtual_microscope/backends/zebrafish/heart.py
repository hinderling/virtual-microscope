"""The beating heart: two coupled muscular chambers, outflow bulb and pericardial sac.

One cardiac phase drives everything. The atrium squeezes first, starting at the vein;
after a short pause at the valve the ventricle contracts from the valve towards its apex
and wrings slightly; the elastic bulb swells while the ventricle ejects and recoils
afterwards. The muscle keeps its volume, so walls thicken as chambers shrink, and the two
chambers share a junction: when the ventricle shortens it pulls the junction down and
stretches the atrium. All waveforms are smooth and periodic, so no frame ever jumps.

Shapes are closed curves around moving centres. The renderer maps each pixel back to the
relaxed muscle ("material" coordinates), which makes cell borders and trabeculae travel
and compress with the wall instead of sliding over it.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from virtual_microscope.backends.zebrafish.textures import sstep, tex

NTH = 128
_TH = np.linspace(0.0, 2.0 * np.pi, NTH, endpoint=False)
CENTRE = (223.0, 305.0)     # middle of the pericardial sac, world units
Z_HEART = 16.0              # um


def _pulse(c, start, peak, end):
    """Smooth periodic bump in the cardiac phase ``c`` (cycles): 0 -> 1 at ``peak`` -> 0."""
    x = np.mod(np.asarray(c, float) - start, 1.0)
    up, down = peak - start, end - peak
    t = np.where(x < up, x / up, np.where(x < up + down, 1.0 - (x - up) / down, 0.0))
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def atrial_squeeze(c):
    return _pulse(c, 0.00, 0.17, 0.40)


def ventricular_squeeze(c):
    return _pulse(c, 0.23, 0.47, 0.86)


def ejection(c):
    """Outflow through the ventriculo-bulbar valve (peaks while the ventricle shortens fastest)."""
    return _pulse(c, 0.24, 0.36, 0.60)


class Heart:
    """Resting geometry of one animal and its deformation at a given phase."""

    def __init__(self, rng: np.random.Generator):
        ph = rng.uniform(-0.25, 0.25, 6)
        am = 1.0 + rng.uniform(-0.25, 0.25, 6)
        t = _TH
        # Ventricle: blunt cone with its apex towards the tail and belly; atrium: a wider, softer sac
        self.rv0 = 12.0 * (1.0 + 0.13 * am[0] * np.cos(2 * (t - 0.55)) + 0.055 * am[1] * np.cos(3 * (t - 0.5) + ph[0])
                           + 0.018 * np.cos(5 * t + 9 * ph[1]))
        self.ra0 = 12.2 * (1.0 + 0.09 * am[2] * np.cos(2 * (t + 1.0)) + 0.05 * am[3] * np.cos(3 * t + 1.3 + ph[2])
                           + 0.030 * np.cos(4 * t + 8 * ph[3]) + 0.018 * np.cos(7 * t + 9 * ph[4]))
        self.v0 = np.array([212.5, 306.0]) + rng.uniform(-0.8, 0.8, 2)
        self.a0 = np.array([233.5, 303.0]) + rng.uniform(-0.8, 0.8, 2)
        self.b0 = np.array([202.0, 295.0])
        self.vein = np.array([249.0, 301.0])      # where the big yolk veins join
        # Sac outline relative to CENTRE: a taut line from throat to yolk
        self.sac0 = np.interp(t, np.linspace(0, 2 * np.pi, 13),
                              [27, 30, 24.5, 18.6, 18.4, 22.5, 31, 38, 27, 18, 18, 22, 27])
        f = np.fft.rfft(self.sac0)
        self.sac0 = np.fft.irfft(f * np.exp(-0.5 * (np.arange(len(f)) / 5.0) ** 2), NTH)
        self.wall_v = 0.70          # inner / outer radius when relaxed
        self.wall_a = 0.90

    def state(self, c: float, strength: float = 1.0, edema: float = 0.0) -> dict:
        """Curves and positions at phase ``c`` (cycles). ``strength`` scales the contraction."""
        t = _TH
        s = strength
        # Conduction: atrium from the vein (rear) to the valve (front); ventricle from the valve to the apex
        act_a = atrial_squeeze(c - 0.045 * (1.0 - np.cos(t)) * 0.5)
        act_v = ventricular_squeeze(c - 0.050 * (1.0 + np.cos(t - 0.55)) * 0.5)
        fill_v = float(_pulse(c, 0.06, 0.24, 0.36))
        fill_a = float(_pulse(c, 0.34, 0.72, 1.06))
        amp_v = 0.27 * s * (1.0 + 0.16 * np.cos(2 * (t - 0.9)))
        rv = self.rv0 * (1.0 - amp_v * act_v + 0.045 * s * fill_v)
        ra = self.ra0 * (1.0 - 0.31 * s * (1.0 + 0.12 * np.cos(t + 0.6)) * act_a + 0.050 * s * fill_a)
        vm, am = float(ventricular_squeeze(c)) * s, float(atrial_squeeze(c)) * s
        # Muscle volume is conserved: the cavity gives way, the wall thickens
        rv_in = np.sqrt(np.maximum(rv**2 - self.rv0**2 * (1 - self.wall_v**2) * (1 - 0.18 * act_v), (0.16 * self.rv0) ** 2))
        ra_in = np.sqrt(np.maximum(ra**2 - self.ra0**2 * (1 - self.wall_a**2), (0.25 * self.ra0) ** 2))
        swell = 1.0 - 0.10 * min(edema, 2.0)
        vc = self.v0 + np.array([1.5, 0.9]) * vm + np.array([-0.5, 0.0]) * am
        ac = self.a0 + np.array([-2.0, 0.6]) * vm + np.array([-1.1, -0.2]) * am
        if edema:       # a fluid-filled sac stretches the heart into a string
            vc = vc + np.array([-1.5, 3.5]) * edema
            ac = ac + np.array([1.5, 1.5]) * edema
        bulb = 1.0 + 0.30 * s * float(_pulse(c, 0.27, 0.52, 1.10))
        sac = self.sac0 * (1.0 + edema * (0.10 + 0.34 * np.exp(-0.5 * ((t - 1.75) / 0.75) ** 2)))
        links = self._links(ac, vc, ra * swell, rv * swell, bulb)
        return dict(links=links, rv=rv * swell, rv_in=rv_in * swell, ra=ra * swell, ra_in=ra_in * swell, vc=vc, ac=ac,
                    twist=-0.12 * vm, bulb=bulb, sac=sac, squeeze_v=vm, squeeze_a=am)

    def _links(self, ac, vc, ra, rv, bulb):
        """Necks between the parts: x0, y0, x1, y1, r0, r1, muscle and endothelial brightness."""
        def rim(c, r, target, inset):
            d = np.asarray(target) - c
            th = np.arctan2(d[1], d[0]) % (2 * np.pi)
            k = np.interp(th, np.append(_TH, 2 * np.pi), np.append(r, r[0])) - inset
            return c + np.array([np.cos(th), np.sin(th)]) * k

        a1, v1 = rim(ac, ra, vc, 4.0), rim(vc, rv, ac, 6.5)
        a2, v2 = rim(ac, ra, self.vein, 3.5), rim(vc, rv, self.b0, 6.5)
        return np.array([[*a1, *v1, 5.2, 5.6, 0.70, 0.75], [*a2, *self.vein, 4.4, 3.4, 0.16, 0.7],
                         [*v2, *(self.b0 + [1.0, 1.6]), 4.2, 3.4 * bulb, 0.40, 0.7]])

    def lumen_path(self, st: dict):
        """Centre line and half width of the blood path: atrium - valve - ventricle - bulb."""
        a, v = st["ac"], st["vc"]
        ra, rv = float(st["ra_in"].mean()), float(st["rv_in"].mean())
        valve = 0.5 * (a + v) + np.array([0.0, 1.0])
        bulb = self.b0
        pts = np.array([
            [a[0] + ra * 0.95, a[1] + 2.0, 2.6], [a[0] + 0.25 * ra, a[1] + 0.5, 0.74 * ra], [a[0] - 0.45 * ra, a[1] + 0.8, 0.62 * ra],
            [valve[0], valve[1], 1.9], [v[0] + 0.40 * rv, v[1] + 0.25 * rv, 0.60 * rv], [v[0] - 0.12 * rv, v[1], 0.66 * rv],
            [v[0] - 0.62 * rv, v[1] - 0.60 * rv, 0.32 * rv + 0.4], [bulb[0] + 1.0, bulb[1] + 1.5, 2.5 * st["bulb"]], [bulb[0] - 1.5, bulb[1] - 3.0, 1.5]])
        return pts


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _polar(tab, th):
    """Periodic linear lookup in a table over the angle."""
    f = th * (NTH / (2.0 * np.pi))
    fl = np.floor(f)
    i = int(fl) % NTH
    t = f - fl
    return tab[i] * (1.0 - t) + tab[(i + 1) % NTH] * t


@njit(cache=True, nogil=True, error_model="numpy")
def paint_heart(rx, ry, x0, y0, x1, y1, phi, haze, blood, myo, endo, light,
                cx, cy, rv, rvi, ra, rai, rv0, ra0, vx, vy, ax, ay, twist, bx, by, bulb, sac,
                links, mid, fine, edge, cell, cloud):
    """Add the heart to the view between pixel rows ``y0:y1`` and columns ``x0:x1``.

    ``light`` selects transmitted light (phi, haze, blood) or fluorescence (myo, endo).
    """
    for iy in range(y0, y1):
        for ix in range(x0, x1):
            px = rx[iy, ix]
            py = ry[iy, ix]
            dx, dy = px - cx, py - cy
            r = np.sqrt(dx * dx + dy * dy)
            if r > 62.0:
                continue
            p_phi = 0.0
            p_haze = 0.0
            p_blood = 0.0
            p_myo = 0.0
            p_endo = 0.0
            open_ = 1.0         # 0 inside a chamber: necks end where the chamber wall begins
            open_in = 1.0       # the same for the inner lining
            if light:
                rs = _polar(sac, np.arctan2(dy, dx))
                q = r / rs
                if q < 1.25:
                    # the sac wall shows below the throat and in front of the yolk only
                    free = sstep(-21.0, -13.0, dy) * sstep(30.0, 22.0, dx)
                    p_phi += free * 0.55 * np.exp(-((r - rs) / 0.60) ** 2)
                    p_haze += free * 0.09 * np.exp(-((r - rs) / 0.8) ** 2)
                    if q < 1.0:
                        p_phi += 1.5 * np.sqrt(1.0 - q * q)
                        p_haze += 0.24 * free * np.sqrt(1.0 - q * q)
            for ch in range(2):
                ox, oy = (ax, ay) if ch == 0 else (vx, vy)
                ex, ey = px - ox, py - oy
                e = np.sqrt(ex * ex + ey * ey)
                if e > 21.0:
                    continue
                th = np.arctan2(ey, ex) - (0.0 if ch == 0 else twist)
                if ch == 0:
                    ro, ri, r0 = _polar(ra, th), _polar(rai, th), _polar(ra0, th)
                else:
                    ro, ri, r0 = _polar(rv, th), _polar(rvi, th), _polar(rv0, th)
                q = e / ro
                if q >= 1.0:
                    continue
                open_ *= sstep(0.80, 1.0, q)
                # Same point on the relaxed muscle
                mx = np.cos(th) * q * r0
                my = np.sin(th) * q * r0
                outer = np.sqrt(1.0 - q * q)
                qi = e / ri
                inner = np.sqrt(1.0 - qi * qi) * ri / ro if qi < 1.0 else 0.0
                open_in *= sstep(0.80, 1.05, qi)
                wall = max(outer - inner, 0.0)
                if light:
                    grain = tex(mid, mx * 5.0 + 90.0 * ch, my * 5.0)
                    if ch == 0:
                        p_phi += 1.7 * outer + 0.30 * wall * grain
                        p_haze += 0.085 * wall + 0.018 * outer
                        p_blood += 0.27 * inner * (1.0 + 0.20 * grain)
                    else:
                        band = tex(cloud, mx * 9.0, my * 9.0)
                        p_phi += 2.7 * wall + 1.0 * outer + 0.45 * wall * grain + 0.30 * inner * band
                        p_haze += 0.21 * wall * (1.0 + 0.10 * grain) + 0.03 * outer
                        p_blood += 0.21 * inner * (1.0 + 0.22 * grain)
                    p_phi -= 0.45 * np.exp(-((e - ri) / 0.6) ** 2)
                else:
                    c = tex(cell, mx * 6.2 + 40.0 * ch, my * 6.2 + 7.0)
                    b = tex(edge, mx * 6.2 + 40.0 * ch, my * 6.2 + 7.0)
                    f = tex(cell, mx * 5.6 + 200.0, my * 5.6 + 120.0)      # far wall, other cells
                    seam = np.exp(-(b / 0.09) ** 2)
                    g = tex(fine, mx * 9.0, my * 9.0)
                    if ch == 0:
                        p_myo += (1.55 * wall + 0.07 * outer) * (0.52 + 0.62 * c + 0.30 * f) * (1.0 - 0.26 * seam) * (1.0 + 0.05 * g)
                    else:
                        # compact outer wall plus muscular ridges (trabeculae) reaching into the cavity
                        a1 = tex(mid, mx * 3.1 + 11.0, my * 3.1 + 70.0)
                        a2 = tex(mid, mx * 4.7 + 260.0, my * 4.7 + 33.0)
                        ridge = np.exp(-(a1 / 0.34) ** 2) + 0.7 * np.exp(-(a2 / 0.30) ** 2)
                        p_myo += wall * (0.80 + 0.30 * c + 0.14 * f) * (1.0 - 0.16 * seam) * (1.0 + 0.05 * g)
                        p_myo += 0.34 * ridge * sstep(1.06, 0.72, qi) * sstep(0.0, 0.35, qi + 0.25)
                    # endocardium lines the cavity as a thin glowing sheet
                    lin = np.exp(-((e - ri + 0.5) / 0.75) ** 2)
                    p_endo += (0.60 * lin + 0.16 * inner) * (0.8 + 0.4 * f) * (0.8 if ch == 0 else 1.0)
            # Elastic necks: vein - atrium, atrium - ventricle (the valve), ventricle - bulb
            for k in range(links.shape[0]):
                tx, ty = links[k, 2] - links[k, 0], links[k, 3] - links[k, 1]
                l2 = tx * tx + ty * ty + 1e-6
                s = ((px - links[k, 0]) * tx + (py - links[k, 1]) * ty) / l2
                if s <= 0.0 or s >= 1.0 or open_in <= 0.0:
                    continue
                wx = px - links[k, 0] - s * tx
                wy = py - links[k, 1] - s * ty
                q = np.sqrt(wx * wx + wy * wy) / (links[k, 4] * (1 - s) + links[k, 5] * s)
                if q < 1.0:
                    fade = sstep(1.0, 0.75, s) if k > 0 else sstep(0.0, 0.2, s) * sstep(1.0, 0.8, s)
                    c = np.sqrt(1.0 - q * q) * fade
                    o = c * open_
                    if light:
                        p_phi += 0.8 * o * (1.0 - o * 0.4)
                        p_haze += 0.05 * o
                        p_blood += 0.10 * o
                    else:
                        p_myo += links[k, 6] * (o - 0.55 * o * o) * ((1.0 - s) ** 2 if k == 1 else 1.0)
                        p_endo += links[k, 7] * open_in * (c - 0.55 * c * c)
            # Outflow: pear-shaped elastic bulb, dim in the muscle channel
            ex = px - bx
            ey = py - by
            u = 0.62 * ex - 0.78 * ey
            v = 0.78 * ex + 0.62 * ey
            q = np.sqrt((u / 7.2) ** 2 + (v / (max(3.9 - 0.16 * u, 0.8) * bulb)) ** 2)
            if q < 1.0:
                o = np.sqrt(1.0 - q * q)
                shell = o - (np.sqrt(0.55 - q * q) if q * q < 0.55 else 0.0)
                if light:
                    p_phi += 1.3 * o
                    p_haze += 0.10 * shell
                    p_blood += 0.12 * (o - shell)
                else:
                    p_myo += 0.20 * shell
                    p_endo += 0.55 * shell
            if light:
                phi[iy, ix] += p_phi
                haze[iy, ix] += p_haze
                blood[iy, ix] += p_blood
            else:
                myo[iy, ix] += p_myo
                endo[iy, ix] += p_endo
