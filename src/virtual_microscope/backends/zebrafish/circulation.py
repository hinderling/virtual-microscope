"""Blood cells advected through the closed vessel network.

Every cell carries its vessel, the distance travelled along it and its place in the cross
section. Flow is a pressure wave that starts at the ventricle and arrives later further
down the body; it is strongly pulsatile in arteries and almost steady in veins. Cells in
the middle of a vessel run faster than those at the wall, queue behind each other where
the vessel is only one cell wide, and push aside where it is wider. Changing vessels keeps
the position on screen: the remaining offset decays while the cell travels on.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from virtual_microscope.backends.zebrafish.heart import ejection, ventricular_squeeze

_NP = 256        # samples of the flow waveform over one beat
_c = np.arange(_NP) / _NP
# Arterial flow: sharp ejection, elastic run-off, nearly still before the next beat
_wave = 1.0 * ejection(_c) + 0.42 * np.roll(ventricular_squeeze(_c), int(0.12 * _NP)) + 0.10
FLOW_WAVE = (_wave / _wave.mean()).astype(np.float64)
CELL_LEN = 2.0   # world units


class Circulation:
    """Vessel network tables plus the state of all circulating cells."""

    def __init__(self, vessels, n_cells: int, rng: np.random.Generator):
        self.vessels = vessels
        names = {v.name: i for i, v in enumerate(vessels)}
        pts, start = [], [0]
        for v in vessels:
            d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(v.pts[:, :2], axis=0).T))]
            n = max(3, int(np.ceil(d[-1])) + 1)
            s = np.linspace(0, d[-1], n)
            pts.append(np.column_stack([np.interp(s, d, v.pts[:, k]) for k in range(3)]))
            start.append(start[-1] + n)
        self.pts = np.vstack(pts)
        self.start = np.array(start, np.int64)
        self.length = np.array([np.hypot(*np.diff(v.pts[:, :2], axis=0).T).sum() for v in vessels])
        self.speed = np.array([v.speed for v in vessels])
        self.pulse = np.array([v.pulse for v in vessels])
        self.z = np.array([v.z for v in vessels])
        self.isv = np.array([v.isv for v in vessels], np.int64)
        self.heart = names["heart"]
        # Pulse delay (in seconds per unit) grows with the distance from the heart
        self.dist = np.array([abs(v.pts[0, 0] - 205.0) for v in vessels])

        def nearest(target, x, y):
            p = self.pts[self.start[target]:self.start[target + 1]]
            k = int(np.argmin(np.hypot(p[:, 0] - x, p[:, 1] - y)))
            return k / (len(p) - 1) * self.length[target]

        # Exits at the end of each vessel: (vessel, entry position, cumulative weight)
        rows, self.exit0 = [], [0]
        for v in vessels:
            opts = [names[n] for n in v.next if n in names and (vessels[names[n]].speed > 0 or n == "heart")]
            w = np.array([vessels[o].weight for o in opts], float)
            for o, c in zip(opts, np.cumsum(w / w.sum()) if len(opts) else ()):
                rows.append((o, nearest(o, *v.pts[-1, :2]), c))
            self.exit0.append(len(rows))
        self.exits = np.array(rows, float).reshape(-1, 3)
        self.exit0 = np.array(self.exit0, np.int64)
        # Side branches passed on the way: (parent, position, branch vessel, probability)
        side = []
        aorta, dlav, vein = names["aorta"], names["dlav"], names["vein"]
        for i, v in enumerate(vessels):
            if v.speed <= 0:
                continue
            if v.isv >= 0:
                parent, prob = (aorta, 0.035) if v.next == ("dlav",) else (dlav, 0.35)
                side.append((parent, nearest(parent, *v.pts[0, :2]), i, prob))
            elif v.name.startswith("cvp_lane"):
                side.append((vein, nearest(vein, *v.pts[0, :2]), i, 0.05))
            elif v.name == "siv":
                side.append((aorta, nearest(aorta, *v.pts[0, :2]), i, 0.03))
            elif v.name == "siv2":
                side.append((names["siv"], nearest(names["siv"], *v.pts[0, :2]), i, 0.30))
            elif v.name == "jaw":
                side.append((names["arch3"], nearest(names["arch3"], *v.pts[0, :2]), i, 0.12))
            elif v.name.startswith("cta"):
                side.append((names["bca"], nearest(names["bca"], *v.pts[0, :2]), i, 0.25))
        self.side = np.array(sorted(side), float).reshape(-1, 4)

        n = int(n_cells)
        self.n = n
        open_v = np.flatnonzero(self.speed > 0)
        share = self.length[open_v] * np.array([vessels[i].pts[:, 2].mean() ** 1.4 for i in open_v])
        self.vessel = rng.choice(open_v, n, p=share / share.sum()).astype(np.int64)
        self.s = rng.random(n) * self.length[self.vessel]
        a, r = rng.uniform(0, 2 * np.pi, n), np.sqrt(rng.random(n))
        self.r1, self.r2 = r * np.cos(a), r * np.sin(a)
        self.size = rng.normal(1.0, 0.07, n).clip(0.8, 1.2)
        self.tumble = rng.uniform(0, 2 * np.pi, n)
        self.spin = rng.normal(0, 1.0, n)
        self.off = np.zeros((n, 2))
        self.pos = np.zeros((n, 3))
        self.vel = np.zeros((n, 2))
        self.lcg = rng.integers(1, 2**31, n).astype(np.uint64)

    def step(self, dt: float, phase0: float, phase1: float, drive: float, isv_open: np.ndarray, hpath: np.ndarray, hlen: float):
        """Advance all cells by ``dt`` while the cardiac phase runs from ``phase0`` to ``phase1``."""
        _advect(dt, phase0, phase1, drive, self.vessel, self.s, self.r1, self.r2, self.tumble, self.spin, self.off, self.pos, self.vel,
                self.lcg, self.pts, self.start, self.length, self.speed, self.pulse, self.z, self.isv, self.dist, self.exit0, self.exits,
                self.side, isv_open, FLOW_WAVE, self.heart, hpath, hlen)


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _rand(lcg, i):
    lcg[i] = (lcg[i] * np.uint64(1103515245) + np.uint64(12345)) & np.uint64(0x7FFFFFFF)
    return (lcg[i] >> np.uint64(8)) / 8388608.0


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _row(pts, a, n, f):
    """Position, half width and normal at fraction ``f`` of a uniformly sampled polyline."""
    g = min(max(f, 0.0), 1.0) * (n - 1)
    k = min(int(g), n - 2)
    t = g - k
    x = pts[a + k, 0] * (1 - t) + pts[a + k + 1, 0] * t
    y = pts[a + k, 1] * (1 - t) + pts[a + k + 1, 1] * t
    r = pts[a + k, 2] * (1 - t) + pts[a + k + 1, 2] * t
    # normals are blended between vertices, so a cell never kicks sideways at one
    k0, k1 = max(k - 1, 0), min(k + 2, n - 1)
    ax = (pts[a + k + 1, 0] - pts[a + k0, 0]) * (1 - t) + (pts[a + k1, 0] - pts[a + k, 0]) * t
    ay = (pts[a + k + 1, 1] - pts[a + k0, 1]) * (1 - t) + (pts[a + k1, 1] - pts[a + k, 1]) * t
    m = np.sqrt(ax * ax + ay * ay) + 1e-9
    return x, y, r, ax / m, ay / m


@njit(cache=True, nogil=True, error_model="numpy", inline="always")
def _wave_at(wave, c):
    f = (c - np.floor(c)) * wave.shape[0]
    k = int(f) % wave.shape[0]
    t = f - np.floor(f)
    return wave[k] * (1 - t) + wave[(k + 1) % wave.shape[0]] * t


@njit(cache=True, nogil=True, error_model="numpy")
def _advect(dt, phase0, phase1, drive, vessel, s, r1, r2, tumble, spin, off, pos, vel, lcg, pts, start, length, speed, pulse, z, isv, dist,
            exit0, exits, side, isv_open, wave, heart, hpath, hlen):
    n = s.shape[0]
    c = 0.5 * (phase0 + phase1)
    key = np.empty(n)
    for i in range(n):
        key[i] = vessel[i] * 4096.0 + s[i]
    order = np.argsort(key)
    slow = np.ones(n)
    # Crowding: followers brake, and neighbours in wide vessels slide past each other
    for a in range(n):
        i = order[a]
        rad = pts[start[vessel[i]] + 1, 2]
        for b in range(a + 1, min(a + 6, n)):
            j = order[b]
            if vessel[j] != vessel[i]:
                break
            ds = s[j] - s[i]
            if ds > 1.25 * CELL_LEN:
                break
            d1, d2 = (r1[j] - r1[i]) * rad, (r2[j] - r2[i]) * rad
            lat = np.sqrt(d1 * d1 + d2 * d2)
            if lat < 1.4:
                press = (1.0 - lat / 1.4) * (1.0 - ds / (1.25 * CELL_LEN))
                slow[i] *= 1.0 - 0.85 * press
                push = 1.6 * dt * press * (d1 / (lat + 0.05))
                r1[j] += push
                r1[i] -= push
    hr = drive
    for i in range(n):
        v = vessel[i]
        r = np.sqrt(r1[i] ** 2 + r2[i] ** 2)
        if r > 1.0:
            r1[i] /= r
            r2[i] /= r
            r = 1.0
        if v == heart:
            # Valves gate the flow: into the atrium, through the canal, out into the bulb
            f = s[i] / length[v]
            cc = c - np.floor(c)
            fill = max(0.0, np.sin(np.pi * min(max((cc - 0.34) / 0.66, 0.0), 1.0)))
            kick = max(0.0, np.sin(np.pi * min(max((cc - 0.02) / 0.30, 0.0), 1.0)))
            eject = max(0.0, np.sin(np.pi * min(max((cc - 0.24) / 0.30, 0.0), 1.0)))
            wa = np.exp(-((f - 0.05) / 0.17) ** 2)
            wv = np.exp(-((f - 0.38) / 0.15) ** 2)
            wo = np.exp(-((f - 0.84) / 0.22) ** 2)
            u = 55.0 * (wa * (0.25 + fill) + 2.1 * wv * kick + 2.3 * wo * eject + 0.05)
            ds = u * hr * dt
            # blood swirls in the chambers
            w = (2.4 + 3.0 * (kick + eject)) * hr * dt * (1.0 if f < 0.4 else -1.0)
            ca, sa = np.cos(w), np.sin(w)
            r1[i], r2[i] = r1[i] * ca - r2[i] * sa, r1[i] * sa + r2[i] * ca
        else:
            lag = (dist[v] + 0.4 * s[i]) * 0.00045
            u = (1.0 - pulse[v]) + pulse[v] * _wave_at(wave, c - lag * 2.5 * hr)
            ds = speed[v] * u * hr * (1.12 - 0.62 * r * r) * slow[i] * dt
        s0 = s[i]
        s[i] += ds
        moved = ds
        # Side branches are taken with a fixed probability when a cell passes their mouth
        hop = -1
        entry = 0.0
        for k in range(side.shape[0]):
            if side[k, 0] == v and s0 < side[k, 1] <= s[i]:
                b = int(side[k, 2])
                if (isv[b] < 0 or isv_open[isv[b]] > 0.97) and _rand(lcg, i) < side[k, 3]:
                    hop = b
                    entry = 0.0
                    break
        if hop < 0 and s[i] >= length[v]:
            e0, e1 = exit0[v], exit0[v + 1]
            if e1 > e0:
                pick = _rand(lcg, i)
                for k in range(e0, e1):
                    if pick <= exits[k, 2] or k == e1 - 1:
                        hop = int(exits[k, 0])
                        entry = exits[k, 1]
                        break
        # current screen position with the old vessel
        if v == heart:
            x, y, rad, tx, ty = _row(hpath, 0, hpath.shape[0], s[i] / length[v])
        else:
            x, y, rad, tx, ty = _row(pts, start[v], start[v + 1] - start[v], s[i] / length[v])
        lane = max(rad - 0.75, 0.12)
        x = x - ty * r1[i] * lane + off[i, 0]
        y = y + tx * r1[i] * lane + off[i, 1]
        if hop >= 0:
            v = hop
            vessel[i] = v
            s[i] = entry
            if v == heart:
                xx, yy, rad, tx, ty = _row(hpath, 0, hpath.shape[0], s[i] / length[v])
            else:
                xx, yy, rad, tx, ty = _row(pts, start[v], start[v + 1] - start[v], s[i] / length[v])
            lane = max(rad - 0.75, 0.12)
            off[i, 0] = x - (xx - ty * r1[i] * lane)
            off[i, 1] = y - (yy + tx * r1[i] * lane)
        k = np.exp(-moved / 3.5 - dt * 0.4)
        off[i, 0] *= k
        off[i, 1] *= k
        if dt > 0.0:
            vel[i, 0] = tx * moved / dt
            vel[i, 1] = ty * moved / dt
        pos[i, 0], pos[i, 1] = x, y
        pos[i, 2] += (z[v] + 5.0 * r2[i] * lane - pos[i, 2]) * (1.0 - np.exp(-moved / 5.0 - dt))
        tumble[i] += spin[i] * (0.4 + 0.03 * moved / max(dt, 1e-6)) * dt


@njit(cache=True, nogil=True, error_model="numpy")
def splat_cells(pos, vel, size, tumble, x0, y0, scale, ca, sa, smear, phi_n, phi_m, blood_n, blood_m, dphi, dens):
    """Draw cells as nucleated ellipsoids, drawn out along their path by the exposure time."""
    h, w = phi_m.shape
    for i in range(pos.shape[0]):
        # world -> view (the view may be rotated about its centre)
        wx = (pos[i, 0] - x0) * scale - 0.5 * w
        wy = (pos[i, 1] - y0) * scale - 0.5 * h
        px = ca * wx + sa * wy + 0.5 * w
        py = -sa * wx + ca * wy + 0.5 * h
        ux = ca * vel[i, 0] + sa * vel[i, 1]
        uy = -sa * vel[i, 0] + ca * vel[i, 1]
        sp = np.sqrt(ux * ux + uy * uy)
        half = 0.5 * min(sp * smear, 5.0) * scale
        wob = 0.35 * np.sin(tumble[i])
        if sp > 1e-6:
            tx, ty = ux / sp, uy / sp
        else:
            tx, ty = 1.0, 0.0
        cw, sw = np.cos(wob), np.sin(wob)
        tx, ty = tx * cw - ty * sw, tx * sw + ty * cw
        a = 1.06 * size[i] * scale
        b = (0.52 + 0.22 * np.cos(tumble[i] * 0.7) ** 2) * size[i] * scale
        # never thinner than about a pixel: small cells become faint, not aliased
        aa, bb = max(a, 1.05), max(b, 1.0)
        gain = (a * b) / (aa * bb) * aa / (aa + 0.8 * half)
        ext = int(aa + half + 2.0)
        cx, cy = int(np.floor(px)), int(np.floor(py))
        if cx < -ext or cy < -ext or cx > w + ext or cy > h + ext:
            continue
        near = pos[i, 2] > 12.0
        phi = phi_n if near else phi_m
        blood = blood_n if near else blood_m
        for iy in range(max(0, cy - ext), min(h, cy + ext + 1)):
            for ix in range(max(0, cx - ext), min(w, cx + ext + 1)):
                dx, dy = ix + 0.5 - px, iy + 0.5 - py
                u = abs(dx * tx + dy * ty) - half
                u = max(u, 0.0) / aa
                v = (-dx * ty + dy * tx) / bb
                q = u * u + v * v
                if q < 1.0:
                    m = 1.0 - q
                    phi[iy, ix] += dphi * gain * np.sqrt(m)
                    blood[iy, ix] += dens * gain * m
