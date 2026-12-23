"""Air bubbles that stayed behind in the channel when the chip was filled.

Some chips have none, others one or two. A bubble clings to a side wall with a contact
line that is pinned at rough spots, so it is never a circle: it is spread along the wall,
uneven, and the medium that streams past leans it downstream. PDMS is permeable to air,
so it shrinks slowly, and now and then its contact line lets go and it creeps a little.

One shape serves everything: medium, dye, cells and debris go around the same outline
that the camera shows.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

SHRINK_S = 1500.0       # time constant of the loss of air through the elastomer
SMALL_UM = 6.0          # below this radius surface tension presses the air out faster
GONE_UM = 0.8
LEAN_LAG_S = 2.0        # the outline follows a change of the flow with this delay

# Entries of the shape vector
CX, CY, TX, TY, NX, NY, R, SPREAD, LEAN, E3, P3, E5, P5, HX, HY = range(15)


@njit(cache=True, nogil=True)
def air_depth(x, y, b):
    """How deep (x, y) lies inside the bubble with shape vector ``b``; negative outside."""
    dx = x - b[CX]
    dy = y - b[CY]
    rho = math.sqrt(dx * dx + dy * dy)
    if rho > 1.6 * b[R] + 40.0:
        return b[R] - rho
    a = math.atan2(dx * b[NX] + dy * b[NY], dx * b[TX] + dy * b[TY])
    edge = b[R] * (1.0 + b[SPREAD] * math.cos(2.0 * a) + b[LEAN] * math.cos(a - 0.35)
                   + b[E3] * math.cos(3.0 * a + b[P3]) + b[E5] * math.cos(5.0 * a + b[P5]))
    return edge - rho


@njit(cache=True, nogil=True)
def air_depth_map(x, y, b):
    out = np.empty(x.shape, np.float32)
    for j in range(x.shape[0]):
        for i in range(x.shape[1]):
            out[j, i] = air_depth(x[j, i], y[j, i], b)
    return out


class AirBubble:
    """One bubble: where its foot sits on the wall, its size and its uneven outline."""

    def __init__(self, geometry, rng, radius):
        self._geom = geometry
        self.r = float(radius)
        self.foot = self._find_wall(rng)
        # Centre above or below the wall line: contact angle of the plasma-treated surface
        self.lift = rng.uniform(-0.15, 0.55)
        self.spread = rng.uniform(0.05, 0.13)
        self.uneven = (rng.uniform(0.025, 0.06), rng.uniform(0, 6.28),
                       rng.uniform(0.008, 0.022), rng.uniform(0, 6.28))
        a, d = rng.uniform(0, 6.28), rng.uniform(0.12, 0.26)
        self.glint = (d * math.cos(a), d * math.sin(a))
        self.lean = 0.05
        self.slide = 0.0            # µm/s along the wall; zero while the line is pinned
        self._noise = rng.normal()

    def _find_wall(self, rng):
        """A place on a side wall, away from the edges of the field and the inlets' ends."""
        g = self._geom
        for _ in range(500):
            x, y = rng.uniform(48.0, g.world_size - 45.0), rng.uniform(40.0, g.world_size - 40.0)
            d, nx, ny = g.sdf_and_normal(x, y)
            if 4.0 < d < 26.0 and math.hypot(x - g.x_nose, y - g.cy) > 45.0:
                return self._to_wall(x, y)
        return self._to_wall(g.x_merge + 60.0, g.y_bot - 8.0)

    def _to_wall(self, x, y):
        for _ in range(4):
            d, nx, ny = self._geom.wall_and_normal(x, y)
            x, y = x - d * nx, y - d * ny
        return float(x), float(y)

    @property
    def shape(self) -> np.ndarray:
        """Shape vector for :func:`air_depth`."""
        x, y = self.foot
        _, nx, ny = self._geom.wall_and_normal(x, y)
        tx, ty = (-ny, nx) if ny < 0.0 else (ny, -nx)    # along the wall, downstream
        up = self.lift * self.r
        e3, p3, e5, p5 = self.uneven
        return np.array([x + up * nx, y + up * ny, tx, ty, nx, ny, self.r, self.spread, self.lean,
                         e3, p3, e5, p5, *self.glint])

    def step(self, dt, speed, rng):
        """``speed`` is that of the medium in the channel (µm/s)."""
        self.r *= math.exp(-dt / SHRINK_S * (1.0 + (SMALL_UM / self.r) ** 4))
        want = 0.02 + 0.11 * math.tanh(speed / 70.0)
        self.lean += (want - self.lean) * (1.0 - math.exp(-dt / LEAN_LAG_S))
        # Mostly pinned; when a slow random load exceeds a threshold the line gives way
        keep = math.exp(-dt / 9.0)
        self._noise = keep * self._noise + math.sqrt(1.0 - keep * keep) * rng.standard_normal()
        self.slide = 0.35 * max(0.0, self._noise - 0.7) * min(1.0, speed / 60.0)
        x, y = self.foot
        if self.slide > 0.0 and x < self._geom.world_size - 30.0:
            s = self.shape
            self.foot = self._to_wall(x + self.slide * dt * s[TX], y + self.slide * dt * s[TY])


def trap_bubbles(geometry, rng) -> list[AirBubble]:
    """None, one or two bubbles, of clearly different size."""
    count = int(rng.choice([0, 1, 1, 2]))
    bubbles = []
    for k in range(count):
        for _ in range(30):
            b = AirBubble(geometry, rng, rng.uniform(9.0, 15.0) if k == 0 else rng.uniform(5.5, 8.5))
            if all(math.dist(b.foot, o.foot) > 60.0 for o in bubbles):
                bubbles.append(b)
                break
    return bubbles
