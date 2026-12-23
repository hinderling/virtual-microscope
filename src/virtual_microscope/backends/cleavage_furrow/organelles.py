"""Organelles as individual moving bodies: vesicles, mitochondria, nucleoli, stress fibres.

* **Vesicles** jiggle in place and now and then ride a microtubule: smooth runs towards or
  away from the nucleus, separated by pauses.
* **Mitochondria** are flexible worms that wander, turn and bend.
* **Nucleoli** are lobed, unequal, and sit at individual depths in the nucleus.
* **Stress fibres** (myosin channel) are tied to the glass.  They never glide with the cell;
  they assemble, live for a while and dissolve.

Positions are stored as ``(angle, fraction)``, where the fraction runs from the nuclear
envelope (0) to the cell border (1).  Organelles are therefore squeezed and carried along by
every change of the cell's outline and never cross an envelope or a border.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import _sway

N_VES, N_MITO, MAX_NUCL = 84, 26, 6
N_PTS = 5                     # polyline points of a mitochondrion

# Vesicles
JIG_SD, JIG_TAU = 0.16, 1.6   # rattling in the cytoskeletal cage (world px, steps)
RUN_RATE, STOP_RATE = 0.045, 0.24     # switching of motile vesicles (1 / step)
RUN_SPEED = 1.3, 3.2          # world px / step
RUN_TAU = 0.55                # a cargo speeds up and slows down over this time (steps)
# Mitochondria: wandering of the position (world px), of the orientation and of the bends (rad)
MITO_SD = np.array([1.9, 1.9, 0.38, 0.48, 0.40], np.float32)
MITO_TAU = np.array([70.0, 70.0, 45.0, 26.0, 19.0], np.float32)
# Nucleoli
NUCL_SD, NUCL_TAU, DEPTH_SD, DEPTH_TAU = 0.045, 45.0, 0.22, 80.0
# Stress fibres
N_FIBRES = 16


class Organelles:
    """Organelle population of every cell slot of the tissue."""

    def __init__(self, cap: int, seed: int):
        self.rng = rng = np.random.default_rng(int(seed) * 7703 + 11)
        f32 = np.float32
        # angle, fraction, radius, optical path, depth (um), motility
        self.ves = np.zeros((cap, N_VES, 6), f32)
        self.run = np.zeros((cap, N_VES, 2), f32)              # speed, speed it is heading for
        self.jig = rng.standard_normal((cap, N_VES, 2), dtype=f32)
        # angle, fraction, length, half width, optical path, depth, orientation, taper
        self.mito = np.zeros((cap, N_MITO, 8), f32)
        self.worm = rng.standard_normal((cap, N_MITO, 5), dtype=f32)
        # Organelles inherited from the mother are visible from birth, others are made
        # while the daughter grows.
        self.ves_new = np.zeros((cap, N_VES), f32)
        self.mito_new = np.zeros((cap, N_MITO), f32)
        # Position inside the mother (units of her radius) when the cell was formed
        self.ves_from = np.zeros((cap, N_VES, 2), f32)
        self.mito_from = np.zeros((cap, N_MITO, 2), f32)
        # u, v (fraction of the nuclear axes), radius, depth, lobes (cos2, sin2, cos3, sin3)
        self.nucl = np.zeros((cap, MAX_NUCL, 8), f32)
        self.nucl_walk = rng.standard_normal((cap, MAX_NUCL, 3), dtype=f32)
        # Normalised rates of change of the random motions above
        self.jig_v, self.worm_v, self.nucl_walk_v = (
            rng.standard_normal(a.shape, dtype=f32) for a in (self.jig, self.worm, self.nucl_walk))

    # ── Birth ──

    def fill(self, i: int) -> None:
        """Draw a fresh set of organelles for cell ``i``; cells differ in how loaded they are."""
        rng = self.rng
        v, m = self.ves[i], self.mito[i]
        n = N_VES
        v[:, 0] = rng.uniform(0.0, 2.0 * math.pi, n)
        v[:, 1] = np.clip(rng.beta(1.0, 2.1, n), 0.015, 0.93)
        v[:, 2] = np.clip(rng.lognormal(math.log(0.46), 0.33, n), 0.24, 1.0)
        v[:, 3] = rng.uniform(0.30, 0.95, n) * np.clip(rng.lognormal(0.0, 0.35), 0.5, 1.5)
        v[:, 4] = rng.normal(0.0, 0.75, n)
        v[:, 5] = rng.random(n) < 0.42
        # Lipid droplets: large, bright, clustered beside the nucleus.  Many cells have none.
        fat = int(rng.choice([0, 0, 1, 2, 4, 9], p=[0.25, 0.2, 0.2, 0.17, 0.12, 0.06]))
        at = rng.uniform(0.0, 2.0 * math.pi)
        v[:fat, 0] = at + rng.normal(0.0, 0.55, fat)
        v[:fat, 1] = np.clip(rng.beta(1.4, 4.0, fat), 0.05, 0.8)
        v[:fat, 2] = rng.uniform(0.75, 1.55, fat)
        v[:fat, 3] = rng.uniform(1.0, 1.7, fat)
        v[:fat, 5] = 0.0
        # Fluid-filled vacuoles have a lower index than the cytosol: inverted relief
        void = slice(fat, fat + int(rng.integers(0, 4)))
        v[void, 2] = rng.uniform(0.8, 1.5, len(v[void]))
        v[void, 3] = -rng.uniform(0.25, 0.55, len(v[void]))

        n = N_MITO
        m[:, 0] = rng.uniform(0.0, 2.0 * math.pi, n)
        m[:, 1] = np.clip(rng.beta(1.2, 2.9, n), 0.03, 0.70)
        m[:, 2] = np.clip(rng.lognormal(math.log(5.8), 0.48, n), 1.8, 15.0)
        m[:, 3] = rng.uniform(0.30, 0.46, n)
        m[:, 4] = rng.uniform(0.35, 0.85, n) * (1.0 - 0.75 * m[:, 1])   # few and thin in the lamella
        m[:, 5] = rng.normal(0.0, 0.7, n)
        m[:, 6] = m[:, 0] + rng.normal(0.0, 0.75, n)      # mostly along the radial microtubules
        self.run[i] = 0.0
        self.ves_new[i] = self.mito_new[i] = 0.0
        self.ves_from[i] = self.mito_from[i] = 0.0
        self._fill_nucleoli(i)

    def _fill_nucleoli(self, i: int) -> None:
        rng = self.rng
        g = self.nucl[i]
        g[:] = 0.0
        placed: list[tuple[float, float, float]] = []
        for k in range(int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.24, 0.28, 0.22, 0.14, 0.08, 0.04]))):
            # One dominant nucleolus and smaller companions
            r = float(rng.uniform(0.17, 0.30) if k == 0 else rng.uniform(0.065, 0.19))
            for _ in range(20):
                a, q = rng.uniform(0.0, 2.0 * math.pi), math.sqrt(rng.random()) * 0.80
                x, y = q * math.cos(a), q * math.sin(a)
                if q + r < 0.93 and all(math.hypot(x - u, y - w) > 0.75 * (r + s) + 0.05 for u, w, s in placed):
                    placed.append((x, y, r))
                    a2, a3 = rng.uniform(0.0, 2.0 * math.pi, 2)
                    s2, s3 = rng.uniform(0.04, 0.26), rng.uniform(0.02, 0.13)
                    g[k] = (x, y, r, rng.uniform(-0.9, 0.9), s2 * math.cos(a2), s2 * math.sin(a2),
                            s3 * math.cos(a3), s3 * math.sin(a3))
                    break

    def inherit(self, kid: int, mother: int, side: float, axis: tuple[float, float]) -> None:
        """Give ``kid`` the organelles that lie on its side of the mother's equator.

        Half of the mother's disc maps onto a whole daughter, so nothing has to be faded in
        or out during the division itself.
        """
        ax, ay = axis
        for name in ("ves", "mito"):
            src, dst = getattr(self, name)[mother], getattr(self, name)[kid]
            rad = src[:, 1]
            x, y = rad * np.cos(src[:, 0]), rad * np.sin(src[:, 0])
            s, t = x * ax + y * ay, -x * ay + y * ax
            mine = s * side > 0.0
            own = dst.copy()
            dst[mine] = src[mine]
            chord = np.sqrt(np.maximum(1.0 - t * t, 0.0))
            s2 = side * (2.0 * np.abs(s) - chord)
            x2, y2 = s2 * ax - t * ay, s2 * ay + t * ax
            dst[mine, 0] = np.arctan2(y2, x2)[mine]
            dst[mine, 1] = np.clip(np.hypot(x2, y2), 0.0, 0.95)[mine]
            dst[~mine] = own[~mine]
            getattr(self, name + "_new")[kid] = ~mine
            fro = getattr(self, name + "_from")[kid]
            fro[:, 0], fro[:, 1] = x, y
        for state in (self.jig, self.jig_v, self.run, self.worm, self.worm_v):
            state[kid] = state[mother]
        # The kid's own (still invisible) organelles start from a neutral pose
        self.run[kid][self.ves_new[kid] > 0.5] = 0.0

    # ── Motion ──

    def step(self, dt: float, active: np.ndarray, calm: np.ndarray, length: np.ndarray) -> None:
        """Advance all organelles of the ``active`` cells.

        ``calm`` (0..1) switches microtubule transport off (mitosis), ``length`` is the
        distance from envelope to border that a fraction of 1 stands for.
        """
        if dt <= 0.0 or len(active) == 0:
            return
        _sway(self.jig, self.jig_v, JIG_TAU, dt, self.rng)
        _sway(self.worm, self.worm_v, MITO_TAU, dt, self.rng)
        _sway(self.nucl_walk, self.nucl_walk_v, (NUCL_TAU, NUCL_TAU, DEPTH_TAU), dt, self.rng)
        _transport(self.ves, self.run, active, calm.astype(np.float32), length.astype(np.float32), float(dt), self.rng)

    def nucleolus_pose(self, ids) -> np.ndarray:
        """Nucleoli including their momentary position and depth."""
        out = self.nucl[ids].copy()
        q = self.nucl_walk[ids]
        out[..., :2] += NUCL_SD * q[..., :2]
        out[..., 3] = np.clip(out[..., 3] + DEPTH_SD * q[..., 2], -1.2, 1.2)
        return out


@njit(cache=True, fastmath=True)
def _transport(ves, run, active, calm, length, dt, rng):
    """Saltatory transport: a two-state (run / pause) process with smooth speed changes."""
    ease = 1.0 - math.exp(-dt / RUN_TAU)
    go = 1.0 - math.exp(-dt * RUN_RATE)
    halt = 1.0 - math.exp(-dt * STOP_RATE)
    for a in active:
        for k in range(ves.shape[1]):
            if ves[a, k, 5] < 0.5:
                continue
            goal = run[a, k, 1]
            if goal == 0.0:
                if rng.random() < go:
                    goal = RUN_SPEED[0] + (RUN_SPEED[1] - RUN_SPEED[0]) * rng.random()
                    if rng.random() < 0.3 + 0.4 * ves[a, k, 1]:
                        goal = -goal
            elif rng.random() < halt:
                goal = 0.0
            f = ves[a, k, 1] + run[a, k, 0] * dt * (1.0 - calm[a]) / max(length[a], 4.0)
            # Cargo is handed over at the ends of its track
            if f > 0.90 and goal > 0.0 or f < 0.04 and goal < 0.0:
                goal = 0.0
            run[a, k, 0] += (goal - run[a, k, 0]) * ease
            run[a, k, 1] = goal
            ves[a, k, 1] = min(max(f, 0.0), 0.96)


# ── Placement ────────────────────────────────────────────────────────────────

# Columns of the host table: everything needed to turn (angle, fraction) into a position
(H_X, H_Y, H_C, H_S, H_RX, H_RY, H_NVIS, H_GID, H_CELL, H_LIFT,
 H_MX, H_MY, H_MR, H_MIX, H_AX, H_AY, H_SPL, H_SPW, H_SPC, H_Z, H_NEW, H_NCOL) = range(22)


@njit(cache=True, fastmath=True, inline="always")
def _locate(th, f, host, ext, j):
    """World offset from the host centre of a point at angle ``th`` and fraction ``f``."""
    m = ext.shape[1]
    u = th * (m / (2.0 * math.pi))
    k = int(math.floor(u))
    w = u - k
    k %= m
    e = ext[j, k] * (1.0 - w) + ext[j, k + 1 if k + 1 < m else 0] * w
    ct, st = math.cos(th), math.sin(th)
    inner = 0.0
    if host[j, H_NVIS] > 0.0:
        a = (ct * host[j, H_C] + st * host[j, H_S]) / host[j, H_RX]
        b = (st * host[j, H_C] - ct * host[j, H_S]) / host[j, H_RY]
        inner = (1.06 / math.sqrt(a * a + b * b) + 0.7) * host[j, H_NVIS]
    r = inner + f * max(e - 0.8 - inner, 0.5)
    return r * ct, r * st


@njit(cache=True, fastmath=True, inline="always")
def _host_position(th, f, fx, fy, host, ext, j):
    """Position and visibility of an organelle, also while its cell is being divided."""
    x, y = _locate(th, f, host, ext, j)
    x += host[j, H_X]
    y += host[j, H_Y]
    mix = host[j, H_MIX]
    if mix < 1.0:
        x = mix * x + (1.0 - mix) * (host[j, H_MX] + fx * host[j, H_MR])
        y = mix * y + (1.0 - mix) * (host[j, H_MY] + fy * host[j, H_MR])
    clear = 0.0
    if host[j, H_SPL] > 0.0:
        # Large organelles are kept out of the spindle
        dx, dy = x - host[j, H_MX], y - host[j, H_MY]
        s = (dx * host[j, H_AX] + dy * host[j, H_AY]) / host[j, H_SPL]
        t = (dy * host[j, H_AX] - dx * host[j, H_AY]) / host[j, H_SPW]
        clear = host[j, H_SPC] * min(max(1.6 * (1.15 - s * s - t * t), 0.0), 1.0)
    return x, y, 1.0 - clear


@njit(cache=True, fastmath=True)
def place_vesicles(ves, jig, new, fro, host, ext, ox, oy, scale, focus, depth_scale):
    """Flat table ``(x, y, radius, amplitude, softness, gid)`` in output pixels."""
    n = host.shape[0]
    out = np.empty((n * ves.shape[1], 6), np.float32)
    q = 0
    for j in range(n):
        i = int(host[j, H_CELL])
        for k in range(ves.shape[1]):
            amp = ves[i, k, 3]
            if new[i, k] > 0.5:
                amp *= host[j, H_NEW]
            if abs(amp) < 0.02:
                continue
            x, y, clear = _host_position(ves[i, k, 0], ves[i, k, 1], fro[i, k, 0], fro[i, k, 1], host, ext, j)
            z = ves[i, k, 4] * (1.0 + 1.6 * host[j, H_LIFT]) + host[j, H_Z] - focus
            blur = min(abs(z) * depth_scale, 1.4)
            wide = 1.0 + 0.9 * blur
            out[q, 0] = (x + JIG_SD * jig[i, k, 0] - ox) * scale
            out[q, 1] = (y + JIG_SD * jig[i, k, 1] - oy) * scale
            out[q, 2] = ves[i, k, 2] * wide * scale
            out[q, 3] = amp * clear / (wide * wide) * min(ves[i, k, 2] * 1.6, 1.3)
            out[q, 4] = min(blur, 1.0)
            out[q, 5] = host[j, H_GID]
            q += 1
    return out[:q]


@njit(cache=True, fastmath=True)
def place_mitochondria(mito, worm, new, fro, host, ext, ox, oy, scale, focus, depth_scale):
    """Polylines ``(n, N_PTS, 2)`` and ``(half width, amplitude, gid)`` in output pixels."""
    n = host.shape[0]
    cap = n * mito.shape[1]
    pts = np.empty((cap, N_PTS, 2), np.float32)
    par = np.empty((cap, 3), np.float32)
    q = 0
    mid = N_PTS // 2
    for j in range(n):
        i = int(host[j, H_CELL])
        for k in range(mito.shape[1]):
            amp = mito[i, k, 4]
            if new[i, k] > 0.5:
                amp *= host[j, H_NEW]
            if amp < 0.02:
                continue
            x, y, clear = _host_position(mito[i, k, 0], mito[i, k, 1], fro[i, k, 0], fro[i, k, 1], host, ext, j)
            z = mito[i, k, 5] * (1.0 + 1.6 * host[j, H_LIFT]) + host[j, H_Z] - focus
            blur = min(abs(z) * depth_scale, 1.4)
            wide = 1.0 + 0.8 * blur
            calm = 1.0 - 0.6 * host[j, H_LIFT]
            x += calm * MITO_SD[0] * worm[i, k, 0]
            y += calm * MITO_SD[1] * worm[i, k, 1]
            # The network fragments in mitosis
            seg = mito[i, k, 2] * (1.0 - 0.45 * host[j, H_LIFT]) * scale / (N_PTS - 1)
            ang = mito[i, k, 6] + MITO_SD[2] * worm[i, k, 2]
            b1, b2 = MITO_SD[3] * worm[i, k, 3], MITO_SD[4] * worm[i, k, 4]
            pts[q, mid, 0] = (x - ox) * scale
            pts[q, mid, 1] = (y - oy) * scale
            for side in (1, -1):
                h = ang
                for a in range(1, mid + 1):
                    h += (b1 if side == 1 else b2) * (0.55 if a == 1 else 1.0)
                    pts[q, mid + side * a, 0] = pts[q, mid + side * (a - 1), 0] + side * seg * math.cos(h)
                    pts[q, mid + side * a, 1] = pts[q, mid + side * (a - 1), 1] + side * seg * math.sin(h)
            par[q, 0] = mito[i, k, 3] * wide * scale
            par[q, 1] = amp * clear / wide
            par[q, 2] = host[j, H_GID]
            q += 1
    return pts[:q], par[:q]


# ── Stamps ───────────────────────────────────────────────────────────────────

@njit(cache=True, fastmath=True)
def stamp_dots(out, own, edge, dots):
    """Add round bodies ``(x, y, radius, amplitude, softness, gid)``; gid < 0 ignores borders."""
    f32 = np.float32
    H, W = out.shape
    one, zero = f32(1.0), f32(0.0)
    for k in range(dots.shape[0]):
        r0 = dots[k, 2]
        r = r0 + f32(0.6)
        amp = dots[k, 3] * min(one, f32(1.9) * r0 * r0 / (r * r))   # sub-pixel bodies keep their path
        if abs(amp) < f32(0.004):
            continue
        gx, gy, soft, gid = dots[k, 0], dots[k, 1], dots[k, 4], int(dots[k, 5])
        x0, x1 = max(0, int(math.floor(gx - r))), min(W, int(math.ceil(gx + r)) + 1)
        y0, y1 = max(0, int(math.floor(gy - r))), min(H, int(math.ceil(gy + r)) + 1)
        ir2 = one / (r * r)
        for y in range(y0, y1):
            dy = f32(y) + f32(0.5) - gy
            for x in range(x0, x1):
                if gid >= 0 and own[y, x] != gid:
                    continue
                dx = f32(x) + f32(0.5) - gx
                q = one - (dx * dx + dy * dy) * ir2
                if q <= zero:
                    continue
                z = (one - soft) * math.sqrt(q) * min(one, f32(3.0) * q) + soft * q * q
                if gid >= 0:
                    z *= min(one, edge[y, x] * f32(0.5))
                out[y, x] += amp * z


@njit(cache=True, fastmath=True)
def stamp_lines(out, own, edge, pts, par, beads, cover):
    """Add polylines with parameters ``(half width, amplitude, gid)``.

    ``beads[k] = (wave number per px, phase, depth)`` modulates a line along its length.
    gid < 0 draws everywhere, but only with weight ``cover`` underneath cells.
    """
    f32 = np.float32
    H, W = out.shape
    one, zero = f32(1.0), f32(0.0)
    m = pts.shape[1]
    for k in range(pts.shape[0]):
        hw0 = par[k, 0]
        hw = hw0 + f32(0.6)
        amp = par[k, 1] * min(one, f32(1.35) * hw0 / hw)
        if abs(amp) < f32(0.004):
            continue
        gid = int(par[k, 2])
        wave = beads.shape[0] > 0 and beads[k, 2] > zero
        run = zero
        if wave:
            total = zero
            for a in range(m - 1):
                total += math.hypot(pts[k, a + 1, 0] - pts[k, a, 0], pts[k, a + 1, 1] - pts[k, a, 1])
            end = f32(4.0) / max(total, one)
        for a in range(m - 1):
            ax, ay = pts[k, a, 0], pts[k, a, 1]
            ex, ey = pts[k, a + 1, 0] - ax, pts[k, a + 1, 1] - ay
            ln = math.sqrt(ex * ex + ey * ey) + f32(1e-3)
            ex /= ln
            ey /= ln
            x0 = max(0, int(math.floor(min(ax, ax + ex * ln) - hw)))
            x1 = min(W, int(math.ceil(max(ax, ax + ex * ln) + hw)) + 1)
            y0 = max(0, int(math.floor(min(ay, ay + ey * ln) - hw)))
            y1 = min(H, int(math.ceil(max(ay, ay + ey * ln) + hw)) + 1)
            for y in range(y0, y1):
                dy = f32(y) + f32(0.5) - ay
                for x in range(x0, x1):
                    dx = f32(x) + f32(0.5) - ax
                    v = dx * ey - dy * ex
                    if v > hw or v < -hw:
                        continue
                    if gid >= 0 and own[y, x] != gid:
                        continue
                    u = dx * ex + dy * ey
                    q = v * v
                    if u < zero:
                        if a > 0:
                            continue
                        q += u * u
                    elif u >= ln:
                        if a < m - 2:
                            continue
                        q += (u - ln) * (u - ln)
                    q = one - q / (hw * hw)
                    if q <= zero:
                        continue
                    z = amp * q
                    if wave:
                        # Uneven beads (sarcomere-like units), fading towards both ends
                        p = (run + u) * beads[k, 0] + beads[k, 1]
                        z *= one + beads[k, 2] * f32(0.5) * (math.cos(p) + math.cos(f32(0.618) * p + f32(1.3)))
                        p = (run + u) * end
                        z *= min(max(min(p, f32(4.0) - p), zero), one)
                    if gid >= 0:
                        z *= min(one, edge[y, x] * f32(0.5))
                    elif own[y, x] >= 0:
                        z *= cover
                    out[y, x] += z
            run += ln


@njit(cache=True, fastmath=True)
def stamp_nucleoli(out, own, nuc, nucl, ox, oy, scale, focus, depth_scale):
    """Lobed nucleoli of the nuclei ``nuc`` (table of :func:`.sheet.stamp_nuclei`).

    Away from the focal plane a nucleolus gets wider, softer and fainter while its optical
    path is conserved.
    """
    f32 = np.float32
    H, W = out.shape
    one, zero = f32(1.0), f32(0.0)
    for k in range(nuc.shape[0]):
        vis = nuc[k, 6] * nuc[k, 6]
        if vis <= f32(0.01):
            continue
        cx, cy, c, s, rx, ry = nuc[k, 0], nuc[k, 1], nuc[k, 2], nuc[k, 3], nuc[k, 4], nuc[k, 5]
        gid = int(nuc[k, 7])
        for a in range(nucl.shape[1]):
            r0 = nucl[k, a, 2] * f32(0.5) * (rx + ry) * scale
            if r0 <= f32(0.05):
                continue
            blur = min(abs(nucl[k, a, 3] - focus) * depth_scale, 1.3)
            wide = one + f32(0.55) * f32(blur)
            r = r0 * wide + f32(0.5)
            soft = min(f32(blur), one)
            amp = vis * min(one, f32(1.5) * r0 * r0 / (r * r)) / wide
            u, v = nucl[k, a, 0] * rx, nucl[k, a, 1] * ry
            gx = (cx + u * c - v * s - f32(ox)) * scale
            gy = (cy + u * s + v * c - f32(oy)) * scale
            c2, s2, c3, s3 = nucl[k, a, 4], nucl[k, a, 5], nucl[k, a, 6], nucl[k, a, 7]
            rad = r * f32(1.4)
            x0, x1 = max(0, int(math.floor(gx - rad))), min(W, int(math.ceil(gx + rad)) + 1)
            y0, y1 = max(0, int(math.floor(gy - rad))), min(H, int(math.ceil(gy + rad)) + 1)
            for y in range(y0, y1):
                dy = f32(y) + f32(0.5) - gy
                for x in range(x0, x1):
                    if own[y, x] != gid:
                        continue
                    dx = f32(x) + f32(0.5) - gx
                    d = math.sqrt(dx * dx + dy * dy) + f32(1e-3)
                    ex, ey = dx / d, dy / d
                    e2, f2 = ex * ex - ey * ey, f32(2.0) * ex * ey
                    e3, f3 = e2 * ex - f2 * ey, f2 * ex + e2 * ey
                    q = d / (r * (one + c2 * e2 + s2 * f2 + c3 * e3 + s3 * f3))
                    q = one - q * q
                    if q > zero:
                        out[y, x] += amp * ((one - soft) * math.sqrt(q) + soft * q * q)


# ── Stress fibres ────────────────────────────────────────────────────────────

class StressFibres:
    """Ventral actomyosin bundles: anchored to the glass, assembled and dissolved in place."""

    def __init__(self, cap: int, seed: int):
        self.rng = np.random.default_rng(int(seed) * 911 + 3)
        self.geo = np.zeros((cap, N_FIBRES, 5), np.float32)      # x, y, angle, length, bow
        self.age = self.rng.uniform(0.0, 1.0, (cap, N_FIBRES)).astype(np.float32)   # fraction of its life
        self.life = np.full((cap, N_FIBRES), 1.0, np.float32)
        self.amp = np.zeros((cap, N_FIBRES), np.float32)
        self.phase = self.rng.uniform(0.0, 2.0 * math.pi, (cap, N_FIBRES)).astype(np.float32)
        self._born = np.zeros(cap, bool)

    def _renew(self, i: np.ndarray, k: np.ndarray, x, y, r, ang) -> None:
        rng = self.rng
        n = len(i)
        if n == 0:
            return
        off = r[i] * np.sqrt(rng.random(n)) * 0.66
        a = rng.uniform(0.0, 2.0 * math.pi, n)
        # Central bundles follow the long axis, peripheral ones run along the border
        arc = rng.random(n) < 0.45
        direction = np.where(arc, a + 0.5 * math.pi, ang[i]) + rng.normal(0.0, 0.13, n)
        off = np.where(arc, r[i] * rng.uniform(0.55, 0.85, n), off)
        self.geo[i, k] = np.column_stack([
            x[i] + off * np.cos(a), y[i] + off * np.sin(a), direction,
            r[i] * rng.uniform(0.5, 1.3, n), np.where(arc, 0.16, 0.0) + rng.normal(0.0, 0.045, n)])
        self.life[i, k] = rng.uniform(70.0, 190.0, n)
        self.amp[i, k] = np.clip(rng.lognormal(-0.25, 0.6, n), 0.15, 2.2)

    def step(self, dt: float, alive: np.ndarray, x, y, r, ang) -> None:
        fresh = alive & ~self._born
        self._born = alive.copy()
        self.age += dt / self.life
        gone = (self.age >= 1.0) & alive[:, None]
        gone |= fresh[:, None]
        i, k = np.nonzero(gone)
        self._renew(i, k, x, y, r, ang)
        self.age[i, k] = np.where(fresh[i] & (self.age[i, k] < 1.0), self.age[i, k], 0.0)

    def lines(self, ids: np.ndarray, gids: np.ndarray, weight: np.ndarray, ox, oy, scale):
        """Polylines, line parameters and beading of all fibres of the cells ``ids``."""
        g = self.geo[ids]
        env = np.sin(math.pi * np.clip(self.age[ids], 0.0, 1.0)) ** 2 * self.amp[ids] * weight[:, None]
        u = np.linspace(-1.0, 1.0, 5, dtype=np.float32)
        c, s = np.cos(g[..., 2])[..., None], np.sin(g[..., 2])[..., None]
        along, bow = 0.5 * g[..., 3:4] * u, g[..., 4:5] * g[..., 3:4] * (1.0 - u * u)
        px = (g[..., 0:1] + along * c + bow * s - ox) * scale
        py = (g[..., 1:2] + along * s - bow * c - oy) * scale
        pts = np.stack([px, py], axis=-1).reshape(-1, 5, 2).astype(np.float32)
        n = env.size
        par = np.column_stack([np.full(n, 0.34 * scale), env.ravel(), np.repeat(gids, N_FIBRES)]).astype(np.float32)
        beads = np.column_stack([np.full(n, 2.0 * math.pi / (2.7 * scale)), self.phase[ids].ravel(), np.full(n, 0.42)])
        keep = par[:, 1] > 0.05
        return np.ascontiguousarray(pts[keep]), np.ascontiguousarray(par[keep]), np.ascontiguousarray(beads[keep].astype(np.float32))
