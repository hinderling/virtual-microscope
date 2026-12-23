"""What drifts in the medium or lies on the floor besides the living cells.

* **Debris**: fine grit, platelets and small aggregates that follow the laminar flow. The
  flow is parabolic across the width *and* across the depth, so particles near floor or
  roof lag behind those in the middle, and are out of focus by their own height.
* **Red cells** left over from the isolation. They tumble in the shear (slowly while flat,
  fast while edge-on), sink, and lie on the glass, where crawling cells push them aside.
* **Remains** of one or two dead cells: a heap of blebs with a condensed nucleus.

Without flow everything only shows Brownian motion and settles.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.microfluidics.chip import CHANNEL_DEPTH_UM
from virtual_microscope.backends.microfluidics.membrane import bilinear, bilinear_fluid, depth_inside

GRIT, AGGREGATE = 0, 1
RED_FLATNESS = 0.30     # thickness / diameter of a red cell


@njit(cache=True, nogil=True)
def _off_wall(x, y, lim, sdf, origin, per_px):
    """Shift (limited) that keeps a body of size ``lim`` clear of the wall."""
    sx = (x - origin) * per_px
    sy = (y - origin) * per_px
    d = bilinear(sdf, sx, sy)
    if d >= lim:
        return 0.0, 0.0
    wx = bilinear(sdf, sx + 1.0, sy) - bilinear(sdf, sx - 1.0, sy)
    wy = bilinear(sdf, sx, sy + 1.0) - bilinear(sdf, sx, sy - 1.0)
    f = (lim - d) / (math.sqrt(wx * wx + wy * wy) + 1e-9)
    return f * wx, f * wy


@njit(cache=True, nogil=True)
def _off_cells(x, y, r, nodes_x, nodes_y, centre, on_glass, reach):
    """Shift that takes a body of radius ``r`` out of the cells it touches."""
    dx = 0.0
    dy = 0.0
    m = nodes_x.shape[1]
    nx = np.empty(m)
    ny = np.empty(m)
    for i in range(nodes_x.shape[0]):
        if not on_glass[i]:
            continue
        lim = reach[i] + r + 1.0
        if (x - centre[i, 0]) ** 2 + (y - centre[i, 1]) ** 2 > lim * lim:
            continue
        for k in range(m):
            a = k + 1 if k + 1 < m else 0
            b = k - 1 if k > 0 else m - 1
            tx = nodes_x[i, a] - nodes_x[i, b]
            ty = nodes_y[i, a] - nodes_y[i, b]
            ln = math.sqrt(tx * tx + ty * ty) + 1e-9
            nx[k] = ty / ln
            ny[k] = -tx / ln
        d, k = depth_inside(x, y, nodes_x[i], nodes_y[i], nx, ny)
        if d > -r:
            dx += (d + r) * nx[k]
            dy += (d + r) * ny[k]
    return dx, dy


@njit(cache=True, nogil=True)
def _drift(n_sub, h, x, y, z, r, wait, spin, vel, u, v, fluid, grid_dx,
           sdf, origin, per_px, flow, diffusion, nodes_x, nodes_y, centre, on_glass, reach, rng):
    """Debris: advection, Brownian motion, slow settling."""
    sq = math.sqrt(h)
    for k in range(x.shape[0]):
        if wait[k] > 0.0:
            wait[k] -= n_sub * h * flow
            continue
        uf = 0.0
        vf = 0.0
        for _ in range(n_sub):
            gx = x[k] / grid_dx - 0.5
            gy = y[k] / grid_dx - 0.5
            prof = 6.0 * z[k] * (1.0 - z[k])
            uf = prof * bilinear_fluid(u, fluid, gx, gy, 0.0)
            vf = prof * bilinear_fluid(v, fluid, gx, gy, 0.0)
            s = 0.42 * diffusion / math.sqrt(r[k])
            x[k] += h * uf + s * sq * rng.normal(0.0, 1.0)
            y[k] += h * vf + s * sq * rng.normal(0.0, 1.0)
            z[k] += (0.03 * s * sq * rng.normal(0.0, 1.0)
                     - h * 0.0012 * r[k] * max(0.0, 1.0 - 0.5 * flow))
            if z[k] < 0.03:
                z[k] = 0.06 - z[k]
            elif z[k] > 0.97:
                z[k] = 1.94 - z[k]
            z[k] = min(0.97, max(0.03, z[k]))
            dx, dy = _off_wall(x[k], y[k], r[k] + 3.0, sdf, origin, per_px)
            if z[k] * CHANNEL_DEPTH_UM < 5.0:
                ex, ey = _off_cells(x[k], y[k], r[k], nodes_x, nodes_y, centre, on_glass, reach)
                dx += ex
                dy += ey
            f = min(1.0, 8.0 * h / (math.sqrt(dx * dx + dy * dy) + 1e-9), 12.0 * h)
            x[k] += f * dx
            y[k] += f * dy
        vel[k, 0] = uf
        vel[k, 1] = vf
        spin[k] += n_sub * h * 0.02 * math.hypot(uf, vf) + 0.3 * math.sqrt(n_sub * h) * rng.normal(0.0, 1.0)


@njit(cache=True, nogil=True)
def _red_cells(n_sub, h, x, y, z, r, wait, tilt, axis, slip, stuck, vel, u, v, fluid, grid_dx,
               sdf, origin, per_px, flow, x_lo, nodes_x, nodes_y, centre, on_glass, reach, rng):
    n = x.shape[0]
    lam2 = RED_FLATNESS**2
    for _ in range(n_sub):
        for k in range(n):
            if wait[k] > 0.0:
                continue
            gx = x[k] / grid_dx - 0.5
            gy = y[k] / grid_dx - 0.5
            zc = min(0.96, (z[k] + 1.3) / CHANNEL_DEPTH_UM)
            um = bilinear_fluid(u, fluid, gx, gy, 0.0)
            vm = bilinear_fluid(v, fluid, gx, gy, 0.0)
            speed = math.hypot(um, vm)
            prof = 6.0 * zc * (1.0 - zc)
            low = math.exp(-z[k] / 0.8)
            # On the glass: some stick by a point of their membrane, others slide along
            if stuck[k] > 0.5:
                slip[k] *= math.exp(-h / 0.6)
                if rng.random() < h * (0.004 + 0.05 * max(0.0, speed / 55.0 - 1.0)):
                    stuck[k] = 0.0
            else:
                slip[k] += (1.0 - 0.72 * low - slip[k]) * (1.0 - math.exp(-h / 0.5))
                if low > 0.8 and x[k] > x_lo and rng.random() < h * 0.10 / (1.0 + (speed / 50.0) ** 2):
                    stuck[k] = 1.0
            vel[k, 0] = slip[k] * prof * um
            vel[k, 1] = slip[k] * prof * vm
            x[k] += h * vel[k, 0] + 0.10 * math.sqrt(h) * (0.3 + slip[k]) * rng.normal(0.0, 1.0)
            y[k] += h * vel[k, 1] + 0.10 * math.sqrt(h) * (0.3 + slip[k]) * rng.normal(0.0, 1.0)
            lift = 0.5 * max(0.0, speed / 60.0 - 1.0) * (1.0 - stuck[k])
            z[k] = max(0.0, z[k] + h * (lift - 0.62))
            # Jeffery orbit of a flat body: long phases lying in the flow, quick flips
            shear = speed * 6.0 * abs(1.0 - 2.0 * zc) / CHANNEL_DEPTH_UM * (1.0 - low)
            c = math.cos(tilt[k])
            tilt[k] += h * shear / (1.0 + lam2) * (lam2 * c * c + 1.0 - c * c)
            tilt[k] -= h * low * 1.6 * math.sin(2.0 * tilt[k])
            if speed > 1.0:
                want = math.atan2(vm, um)
                axis[k] += h * 0.8 * (1.0 - low) * math.sin(want - axis[k])
            axis[k] += 0.05 * math.sqrt(h) * rng.normal(0.0, 1.0)

            dx, dy = _off_wall(x[k], y[k], r[k] + 2.4, sdf, origin, per_px)
            if z[k] < 5.0:
                ex, ey = _off_cells(x[k], y[k], r[k] * 0.92, nodes_x, nodes_y, centre, on_glass, reach)
                dx += ex
                dy += ey
            for j in range(n):
                if j == k or wait[j] > 0.0 or abs(z[j] - z[k]) > 2.5:
                    continue
                ex = x[k] - x[j]
                ey = y[k] - y[j]
                d = math.sqrt(ex * ex + ey * ey) + 1e-6
                lim = 0.96 * (r[k] + r[j])
                if d < lim:
                    dx += 0.5 * (lim - d) * ex / d
                    dy += 0.5 * (lim - d) * ey / d
            f = min(8.0 * h, 5.0 * h / (math.sqrt(dx * dx + dy * dy) + 1e-9), 1.0)
            x[k] += f * dx
            y[k] += f * dy
    for k in range(n):
        if wait[k] > 0.0:
            wait[k] -= n_sub * h * flow


class SuspendedParticles:
    """Debris, red cells and remains. What leaves the field re-enters later at an inlet."""

    MARGIN = 14.0

    def __init__(self, geometry, rng, sdf, origin, per_px, n_grit=52, n_aggregates=4, n_red=15,
                 n_remains=2):
        self.geom = geometry
        self._sdf = (sdf.astype(np.float64), float(origin), float(per_px))
        n = n_grit + n_aggregates
        self.kind = np.array([GRIT] * n_grit + [AGGREGATE] * n_aggregates)
        self.radius = np.concatenate([
            np.clip(rng.lognormal(math.log(0.55), 0.42, n_grit), 0.28, 1.35),
            rng.uniform(1.2, 2.2, n_aggregates),
        ])
        self.strength = rng.uniform(0.35, 1.0, n)
        # Some grains are precipitated dye and glow in the fluorescein channel
        self.shine = np.where(rng.random(n) < 0.16, rng.uniform(0.3, 1.0, n), 0.0)
        self.x, self.y = self._anywhere(rng, self.radius + 2.0)
        self.z = rng.uniform(0.05, 0.95, n)
        self.spin = rng.uniform(0, 2 * np.pi, n)
        self.wait = np.zeros(n)
        self.velocity = np.zeros((n, 2))

        self.red_r = rng.normal(3.62, 0.24, n_red).clip(3.0, 4.1)
        self.red_x, self.red_y = self._anywhere(rng, self.red_r + 4.0)
        self.red_z = np.where(rng.random(n_red) < 0.55, 0.0, rng.uniform(1.0, 20.0, n_red))
        self.red_tilt = rng.uniform(0, np.pi, n_red) * (self.red_z > 0)
        self.red_axis = rng.uniform(-np.pi, np.pi, n_red)
        self.red_slip = np.zeros(n_red)
        self.red_stuck = (self.red_z == 0.0).astype(np.float64)
        self.red_wait = np.zeros(n_red)
        self.red_v = np.zeros((n_red, 2))
        # Individual dimple: some are deep cups, a few almost flat
        self.red_dimple = rng.uniform(0.35, 1.0, n_red)
        # In buffer some shrink and get a scalloped rim (crenation)
        self.red_crumple = np.where(rng.random(n_red) < 0.3, rng.uniform(0.08, 0.17, n_red), 0.0)
        self.red_spikes = rng.integers(8, 12, n_red).astype(np.float64)
        self.red_r *= np.where(self.red_crumple > 0.0, 0.92, 1.0)

        self._make_remains(rng, n_remains)

    def _anywhere(self, rng, clear, x_min=0.0):
        g = self.geom
        x, y = np.zeros(len(clear)), np.zeros(len(clear))
        for k, c in enumerate(clear):
            for _ in range(300):
                x[k] = rng.uniform(x_min, g.world_size)
                y[k] = rng.uniform(4.0, g.world_size - 4.0)
                if self._wall(x[k], y[k]) > c:
                    break
        return x, y

    def _wall(self, x, y):
        sdf, origin, per_px = self._sdf
        return bilinear(sdf, (x - origin) * per_px, (y - origin) * per_px)

    def _make_remains(self, rng, n):
        """Blebs (x, y, r, height) of dead cells, and the fragments of their nuclei."""
        self.remains = []
        x, y = self._anywhere(rng, np.full(n, 9.0), x_min=self.geom.chamber_x_min)
        for cx, cy in zip(x, y):
            count = int(rng.integers(6, 11))
            a, d = rng.uniform(0, 2 * np.pi, count), rng.uniform(1.5, 5.0, count)
            blebs = np.stack([cx + d * np.cos(a), cy + d * np.sin(a),
                              rng.uniform(0.9, 2.6, count), rng.uniform(0.5, 1.0, count)], 1)
            blebs[0] = (cx, cy, rng.uniform(3.0, 3.9), 0.8)
            m = int(rng.integers(2, 5))
            bits = np.stack([cx + rng.normal(0, 1.6, m), cy + rng.normal(0, 1.6, m),
                             rng.uniform(0.7, 1.7, m), rng.uniform(0.8, 1.3, m)], 1)
            self.remains.append({"x": float(cx), "y": float(cy), "blebs": blebs, "chromatin": bits})
        self.sway = np.zeros((n, 2))      # they are held at one point and tremble

    def _enter(self, k, rng, top_share):
        g = self.geom
        x = -self.MARGIN + 1.0
        yc = g.top_arm_center_y(x) if rng.random() < top_share else g.bot_arm_center_y(x)
        spread = 0.86 * g.h_arm / g.cos_a - 4.0
        return x, yc + rng.uniform(-spread, spread)

    def step(self, dt, rng, u, v, fluid, grid_dx, q_top, q_bot, diffusion, cells):
        q = q_top + q_bot
        # The fastest particle must not cross more than a few px per sub-step
        speed = 1.5 * float(max(np.abs(u).max(), np.abs(v).max()))
        n_sub = int(np.clip(math.ceil(max(speed * dt / 3.0, dt / 0.1)), 1, 120))
        flow = min(q / 3.6, 2.5)
        centre = cells.centre
        reach = np.sqrt(((cells.nodes_x - centre[:, :1]) ** 2
                         + (cells.nodes_y - centre[:, 1:]) ** 2).max(axis=1))
        on_glass = cells.present & (cells.state.height < 4.0)
        around = (cells.nodes_x, cells.nodes_y, centre, on_glass, reach, rng)
        _drift(n_sub, dt / n_sub, self.x, self.y, self.z, self.radius, self.wait, self.spin,
               self.velocity, u, v, fluid, grid_dx, *self._sdf, flow, diffusion, *around)
        _red_cells(n_sub, dt / n_sub, self.red_x, self.red_y, self.red_z, self.red_r, self.red_wait,
                   self.red_tilt, self.red_axis, self.red_slip, self.red_stuck, self.red_v,
                   u, v, fluid, grid_dx, *self._sdf, flow, float(self.geom.x_nose + 20.0), *around)

        share = q_top / q if q > 1e-6 else 0.5
        edge = self.geom.world_size + self.MARGIN
        for k in np.flatnonzero((self.x > edge) | (self.x < -self.MARGIN)):
            self.x[k], self.y[k] = self._enter(k, rng, share)
            self.wait[k] = rng.exponential(1.2) + 1e-6
            self.z[k] = rng.uniform(0.05, 0.95)
        for k in np.flatnonzero((self.red_x > edge) | (self.red_x < -self.MARGIN)):
            self.red_x[k], self.red_y[k] = self._enter(k, rng, share)
            self.red_wait[k] = rng.exponential(6.0) + 1e-6
            self.red_z[k] = rng.uniform(2.0, 22.0)
            self.red_stuck[k] = 0.0
            self.red_slip[k] = 1.0
        keep = math.exp(-dt / 0.6)
        self.sway *= keep
        self.sway += math.sqrt(1.0 - keep * keep) * 0.11 * rng.standard_normal(self.sway.shape)

    def present(self):
        return np.flatnonzero(self.wait <= 0.0)

    def red_present(self):
        return np.flatnonzero(self.red_wait <= 0.0)
