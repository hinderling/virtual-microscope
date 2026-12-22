"""What drifts in the medium: fine debris, small aggregates, now and then a dead cell.

Particles follow the laminar flow. The flow is parabolic across the width *and* across
the depth of the channel, so particles near floor or roof lag behind those in the
middle, and they are out of focus by their own height. Without flow they only show
Brownian motion and settle slowly.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.microfluidics.cells import _bilinear, _bilinear_fluid

GRIT, AGGREGATE, DEAD_CELL = 0, 1, 2


@njit(cache=True, nogil=True)
def _drift(n_sub, h, x, y, z, r, wait, spin, u, v, fluid, grid_dx,
           sdf, origin, per_px, flow, diffusion, rng):
    sq = math.sqrt(h)
    for k in range(x.shape[0]):
        if wait[k] > 0.0:
            wait[k] -= n_sub * h * flow
            continue
        for _ in range(n_sub):
            gx = x[k] / grid_dx - 0.5
            gy = y[k] / grid_dx - 0.5
            prof = 6.0 * z[k] * (1.0 - z[k])
            uf = prof * _bilinear_fluid(u, fluid, gx, gy, 0.0)
            vf = prof * _bilinear_fluid(v, fluid, gx, gy, 0.0)
            s = 0.42 * diffusion / math.sqrt(r[k])
            x[k] += h * uf + s * sq * rng.normal(0.0, 1.0)
            y[k] += h * vf + s * sq * rng.normal(0.0, 1.0)
            z[k] += (0.03 * s * sq * rng.normal(0.0, 1.0)
                     - h * 0.0012 * r[k] * max(0.0, 1.0 - 0.5 * flow))
            if z[k] < 0.06:
                z[k] = 0.12 - z[k]
            elif z[k] > 0.94:
                z[k] = 1.88 - z[k]
            z[k] = min(0.94, max(0.06, z[k]))
            sx = (x[k] - origin) * per_px
            sy = (y[k] - origin) * per_px
            d = _bilinear(sdf, sx, sy)
            lim = r[k] + 3.0
            if d < lim:
                wx = _bilinear(sdf, sx + 1.0, sy) - _bilinear(sdf, sx - 1.0, sy)
                wy = _bilinear(sdf, sx, sy + 1.0) - _bilinear(sdf, sx, sy - 1.0)
                ln = math.sqrt(wx * wx + wy * wy) + 1e-9
                x[k] += min(1.0, lim - d) * wx / ln
                y[k] += min(1.0, lim - d) * wy / ln
        spin[k] += n_sub * h * 0.02 * math.hypot(uf, vf) + 0.3 * math.sqrt(n_sub * h) * rng.normal(0.0, 1.0)


class SuspendedParticles:
    """Debris carried by the medium. Off-screen particles wait and re-enter at an inlet."""

    MARGIN = 14.0

    def __init__(self, geometry, rng, sdf, origin, per_px, n_grit=20, n_aggregates=3, n_dead=2):
        self.geom = geometry
        self._sdf = (sdf.astype(np.float64), float(origin), float(per_px))
        n = n_grit + n_aggregates + n_dead
        self.kind = np.array([GRIT] * n_grit + [AGGREGATE] * n_aggregates + [DEAD_CELL] * n_dead)
        self.radius = np.concatenate([
            np.clip(rng.lognormal(math.log(0.62), 0.32, n_grit), 0.35, 1.3),
            rng.uniform(1.3, 2.3, n_aggregates),
            rng.uniform(4.4, 5.6, n_dead),
        ])
        self.strength = rng.uniform(0.35, 1.0, n)
        self.x = np.zeros(n)
        self.y = np.zeros(n)
        self.z = rng.uniform(0.08, 0.92, n)
        self.z[self.kind == DEAD_CELL] = rng.uniform(0.16, 0.45, n_dead)
        self.spin = rng.uniform(0, 2 * np.pi, n)
        self.wait = np.zeros(n)
        for k in range(n):
            for _ in range(200):
                self.x[k] = rng.uniform(0.0, geometry.world_size)
                self.y[k] = rng.uniform(4.0, geometry.world_size - 4.0)
                if geometry.sdf_scalar(self.x[k], self.y[k]) > self.radius[k] + 2.0:
                    break
        # A loose cell is an occasional visitor, not a permanent resident
        self.wait[self.kind == DEAD_CELL] = rng.uniform(4.0, 45.0, n_dead)
        for k in np.flatnonzero(self.wait > 0.0):
            self._enter(k, rng, 0.5)

    def _enter(self, k, rng, top_share):
        g = self.geom
        self.x[k] = -self.MARGIN + 1.0
        yc = g.top_arm_center_y(self.x[k]) if rng.random() < top_share else g.bot_arm_center_y(self.x[k])
        spread = 0.86 * g.h_arm / g.cos_a - self.radius[k]
        self.y[k] = yc + rng.uniform(-spread, spread)

    def step(self, dt, rng, u, v, fluid, grid_dx, q_top, q_bot, diffusion):
        q = q_top + q_bot
        # The fastest particle must not cross more than a few px per sub-step
        speed = 1.5 * float(max(np.abs(u).max(), np.abs(v).max()))
        n_sub = int(np.clip(math.ceil(max(speed * dt / 3.0, dt / 0.25)), 1, 120))
        _drift(n_sub, dt / n_sub, self.x, self.y, self.z, self.radius, self.wait, self.spin,
               u, v, fluid, grid_dx, *self._sdf, min(q / 3.6, 2.5), diffusion, rng)
        out = (self.x > self.geom.world_size + self.MARGIN) | (self.x < -self.MARGIN)
        for k in np.flatnonzero(out):
            self._enter(k, rng, q_top / q if q > 1e-6 else 0.5)
            self.wait[k] = rng.exponential(35.0 if self.kind[k] == DEAD_CELL else 1.0) + 1e-6
            self.z[k] = rng.uniform(0.16, 0.45) if self.kind[k] == DEAD_CELL else rng.uniform(0.08, 0.92)

    def present(self):
        return np.flatnonzero(self.wait <= 0.0)
