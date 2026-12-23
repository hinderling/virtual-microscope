"""Everything in the dish that is not a neuron but gives the sample its story.

* ``Microglia``: small amoeboid cells that crawl over the carpet, squeeze past somata, push
  neurites aside and clear debris.
* ``GrowthCones``: tips of axons still looking for partners; they advance, stall, spread,
  retract, and probe with filopodia.
* ``Debris``: fragments left over from dissociation and from dead cells.  New pieces settle
  slowly out of the medium (they come into focus from above); microglia engulf them.
"""

from __future__ import annotations

import math

import numpy as np

from .dynamics import SmoothNoise
from .raster import polar_angles


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Microglia:
    """Crawling cells with a ruffling front."""

    def __init__(self, n: int, size: float, seed: int, soma_xy: np.ndarray, soma_r: np.ndarray):
        self.rng = np.random.default_rng(seed + 301)
        self.size = size
        self.n = n
        self.r = self.rng.uniform(7.4, 9.2, n)
        self.x = np.zeros(n)
        self.y = np.zeros(n)
        for i in range(n):
            for _ in range(200):
                span = 0.30 if i == 0 else 0.06
                p = self.rng.uniform(span * size, (1.0 - span) * size, 2)
                if np.min(np.hypot(*(soma_xy - p).T) - soma_r) > self.r[i] + 14.0:
                    break
            self.x[i], self.y[i] = p
        self.heading = self.rng.uniform(-math.pi, math.pi, n)
        self.speed = np.full(n, 1.6)
        self.vx, self.vy = self.speed * np.cos(self.heading), self.speed * np.sin(self.heading)
        self.goal = np.stack([self.x, self.y], 1) + 60.0 * np.stack([np.cos(self.heading), np.sin(self.heading)], 1)
        self.wander = SmoothNoise(self.rng, n, 3.5, 0.55)
        self.pace = SmoothNoise(self.rng, n, 5.0, 0.35)
        self.shape = SmoothNoise(self.rng, (n, 2, 5), 3.2)
        self.ruffle = SmoothNoise(self.rng, (n, 2, 9), 1.6)
        # A few short processes that swell, swing and are drawn in again
        self.arm_ang = self.rng.uniform(0.7, 2.6, (n, 4)) * np.array([1.0, -1.0, 1.0, -1.0])
        self.arm = SmoothNoise(self.rng, (n, 2, 4), 5.0)
        k = 74
        self.gran = SmoothNoise(self.rng, (n, 2, k), 1.2)
        self.gran_home = self.rng.uniform(-1.0, 1.0, (n, 2, k))
        self.gran_r = 0.30 * np.exp(self.rng.normal(0.0, 0.42, (n, k)))
        self.gran_w = np.where(self.rng.random((n, k)) < 0.8, 1.7, -1.1)      # phagosomes: some dark, some clear

    def step(self, h: float, soma_xy: np.ndarray, soma_r: np.ndarray, debris: "Debris") -> None:
        for s in (self.wander, self.pace, self.shape, self.ruffle, self.arm, self.gran):
            s.step(h)
        for i in range(self.n):
            x, y = self.x[i], self.y[i]
            to = self.goal[i] - (x, y)
            j = debris.nearest(x, y, 95.0)
            if j >= 0:
                to = np.array([debris.x[j] - x, debris.y[j] - y])
            elif np.hypot(*to) < 14.0:
                self.goal[i] = self.rng.uniform(0.06 * self.size, 0.94 * self.size, 2)
            want = math.atan2(to[1], to[0]) + self.wander.value[i]
            turn = float(_wrap(want - self.heading[i]))
            self.heading[i] += h * 0.65 * math.tanh(1.4 * turn)
            aim = 2.1 * max(0.12, math.cos(0.5 * turn)) * max(0.1, 1.0 + self.pace.value[i])
            self.speed[i] += (aim - self.speed[i]) * h / 1.2
            vx, vy = self.speed[i] * math.cos(self.heading[i]), self.speed[i] * math.sin(self.heading[i])
            # Cell bodies are in the way: slide along them
            for k in range(len(soma_r)):
                ex, ey = x - soma_xy[k, 0], y - soma_xy[k, 1]
                d = math.hypot(ex, ey) + 1e-9
                gap = d - 1.12 * soma_r[k] - 1.05 * self.r[i]
                if gap < 5.0:
                    ex, ey = ex / d, ey / d
                    vn = vx * ex + vy * ey
                    f = min(1.0, (5.0 - gap) / 5.0)
                    if vn < 0.0:
                        vx, vy = vx - f * vn * ex, vy - f * vn * ey
                        side = 1.0 if (-ey * math.cos(self.heading[i]) + ex * math.sin(self.heading[i])) > 0 else -1.0
                        vx, vy = vx - side * f * 1.1 * ey, vy + side * f * 1.1 * ex
                    if gap < 0.0:
                        vx, vy = vx - 1.5 * gap * ex, vy - 1.5 * gap * ey
            for k in range(self.n):
                if k != i:
                    ex, ey = x - self.x[k], y - self.y[k]
                    d = math.hypot(ex, ey) + 1e-9
                    if d < 2.6 * self.r[i]:
                        vx, vy = vx + 2.0 * ex / d * (2.6 - d / self.r[i]), vy + 2.0 * ey / d * (2.6 - d / self.r[i])
            ease = h / 0.7
            self.vx[i] += (vx - self.vx[i]) * ease
            self.vy[i] += (vy - self.vy[i]) * ease
            self.x[i] += h * self.vx[i]
            self.y[i] += h * self.vy[i]

    def outline(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Polar tables of the thin sheet (ruffled front, tail, processes) and of the thick body."""
        a = polar_angles() - self.heading[i]
        fast = min(1.0, math.hypot(self.vx[i], self.vy[i]) / 2.1)
        front = np.exp(1.5 * (np.cos(a) - 1.0))
        r = 0.84 + (0.26 + 0.50 * fast) * front - 0.14 * fast * (1.0 - np.abs(np.cos(a)))
        r = r + 0.75 * fast * np.exp(9.0 * (np.cos(a - math.pi) - 1.0))
        s, u = self.shape.value[i], self.ruffle.value[i]
        for m in range(5):
            r = r + (0.13 / (m + 1.4)) * (s[0, m] * np.cos((m + 2) * a) + s[1, m] * np.sin((m + 2) * a))
        body = 0.34 + 0.40 * r + 0.10 * np.cos(2.0 * a) * (0.4 + fast)
        for m in range(9):
            fold = u[0, m] * np.cos((m + 5) * a) + u[1, m] * np.sin((m + 5) * a)
            r = r + (0.016 + 0.026 * front) * fold
            body = body + 0.011 * fold
        for m in range(4):
            q = self.arm.value[i]
            d = _wrap(a - self.arm_ang[i, m] - 0.4 * q[0, m])
            size = 0.5 + 0.5 * math.tanh(1.5 * q[1, m])
            r = r + size * (0.62 * np.exp(-np.abs(d / 0.13) ** 1.3) + 0.12 * np.exp(-0.5 * (d / 0.40) ** 2))
        r = np.maximum(0.45, r)
        return self.r[i] * r, self.r[i] * np.minimum(body, 0.94 * r)

    def granules(self, i: int):
        """Vesicles in the cell body, kept behind the lamella and stirred as the cell moves."""
        c, s = math.cos(self.heading[i]), math.sin(self.heading[i])
        u = self.gran_home[i] + 0.35 * self.gran.value[i]
        f = 0.62 * self.r[i] / np.maximum(1.0, np.hypot(u[0], u[1]))
        a, b = f * u[0] - 0.12 * self.r[i], 0.85 * f * u[1]
        return self.x[i] + a * c - b * s, self.y[i] + a * s + b * c, self.gran_r[i]

    def bodies(self) -> np.ndarray:
        """Contact discs for the neurites: x, y, radius, stiffness."""
        return np.stack([self.x, self.y, 0.86 * self.r, np.full(self.n, 5.0)], 1)


class GrowthCones:
    """Exploring tips at the end of selected axon branches."""

    N_FILO = 8

    def __init__(self, chains: np.ndarray, length: np.ndarray, seed: int):
        self.rng = np.random.default_rng(seed + 401)
        self.chain = chains
        n = self.n = len(chains)
        self.hi = length - 4.0
        self.lo = np.maximum(26.0, 0.45 * length)
        self.tip = self.lo + self.rng.uniform(0.2, 0.7, n) * (self.hi - self.lo)
        self.v = np.zeros(n)
        self.mode = self.rng.integers(0, 2, n)             # 0 stalled, 1 advancing, 2 retracting
        self.clock = self.rng.uniform(2.0, 8.0, n)
        self.side = SmoothNoise(self.rng, n, 4.0, 1.5)     # the tip swings while it explores
        self.shape = SmoothNoise(self.rng, (n, 2, 6), 1.8)
        self.spread = np.full(n, 4.2)
        k = self.N_FILO
        self.f_ang = self.rng.uniform(-1.9, 1.9, (n, k))
        self.f_max = self.rng.uniform(5.0, 13.0, (n, k))
        self.f_len = self.rng.uniform(0.0, 1.0, (n, k)) * self.f_max
        self.f_dir = np.where(self.rng.random((n, k)) < 0.6, 1.0, -0.7)
        self.f_rate = self.rng.uniform(0.8, 2.2, (n, k))
        self.f_sweep = SmoothNoise(self.rng, (n, k), 3.0, 0.28)
        self.f_bend = SmoothNoise(self.rng, (n, k), 2.0, 0.30)

    def step(self, h: float) -> None:
        if not self.n:
            return
        for s in (self.side, self.shape, self.f_sweep, self.f_bend):
            s.step(h)
        self.clock -= h
        for i in np.flatnonzero(self.clock <= 0.0):
            u = self.rng.random()
            self.mode[i] = (1 if u < 0.7 else 2) if self.mode[i] == 0 else (0 if u < 0.7 else 3 - self.mode[i])
            self.clock[i] = (3.0, 8.0, 3.5)[self.mode[i]] * self.rng.uniform(0.6, 1.8)
        self.mode[(self.tip > self.hi - 5.0) & (self.mode == 1)] = 2
        self.mode[(self.tip < self.lo + 5.0) & (self.mode == 2)] = 1
        aim = np.array([0.0, 2.1, -1.9])[self.mode]
        self.v += (aim - self.v) * h / 0.9
        self.tip = np.clip(self.tip + h * self.v, self.lo, self.hi)
        # A stalled cone spreads out, a fast one is streamlined
        self.spread += (np.where(self.mode == 0, 5.6, np.where(self.mode == 1, 4.0, 2.7)) - self.spread) * h / 2.0
        self.f_len += h * self.f_dir * self.f_rate * np.where(self.mode[:, None] == 2, np.where(self.f_dir > 0, 0.3, 1.5), 1.0)
        self.f_dir = np.where(self.f_len > self.f_max, -0.8, self.f_dir)
        gone = self.f_len <= 0.0
        if gone.any():
            m = int(gone.sum())
            self.f_len[gone] = 0.0
            self.f_dir[gone] = 1.0
            self.f_ang[gone] = self.rng.normal(0.0, 0.85, m)
            self.f_max[gone] = self.rng.uniform(4.0, 13.0, m)
            self.f_rate[gone] = self.rng.uniform(0.8, 2.4, m)

    def outline(self, i: int, heading: float) -> np.ndarray:
        a = polar_angles() - heading
        s = self.shape.value[i]
        r = 0.60 + 0.72 * np.exp(1.1 * (np.cos(a) - 1.0)) - 0.25 * np.exp(3.0 * (np.cos(a - math.pi) - 1.0))
        for m in range(6):
            r = r + (0.16 / (m + 2)) * (s[0, m] * np.cos((m + 2) * a) + s[1, m] * np.sin((m + 2) * a))
        for k in range(self.N_FILO):                         # webbing at the base of filopodia
            d = _wrap(a - self.f_ang[i, k] - self.f_sweep.value[i, k])
            r = r + 0.34 * min(1.0, self.f_len[i, k] / 4.0) * np.exp(-0.5 * (d / 0.20) ** 2)
        return self.spread[i] * np.maximum(0.3, r)

    def filopodia(self, i: int, x: float, y: float, heading: float):
        """Four-node polylines, one per filopodium (they never vanish, they shrink to nothing)."""
        t = np.array([0.0, 0.34, 0.67, 1.0])
        a = heading + self.f_ang[i] + self.f_sweep.value[i]
        reach = 0.35 * self.spread[i] + np.outer(self.f_len[i] + 0.35 * self.spread[i], t)
        b = a[:, None] + self.f_bend.value[i][:, None] * t
        return x + reach * np.cos(b), y + reach * np.sin(b), np.minimum(1.0, self.f_len[i] / 1.5)


class Debris:
    """Clumps of blebs and membrane scraps lying on, or sinking towards, the culture."""

    N_BLEB = 6

    def __init__(self, n: int, size: float, seed: int, soma_xy: np.ndarray, soma_r: np.ndarray, corpses: int):
        self.rng = np.random.default_rng(seed + 501)
        self.size, self.n = size, n
        rng = self.rng
        self.x, self.y = rng.uniform(0.0, size, (2, n))
        self.z = np.where(rng.random(n) < 0.80, 0.0, rng.uniform(4.0, 40.0, n))
        self.scale = np.exp(rng.normal(-0.15, 0.36, n))
        # Remains of neurons that did not survive: one large clump each, with scraps around it
        for c in range(min(corpses, n // 8)):
            p = max((rng.uniform(0.06 * size, 0.94 * size, 2) for _ in range(40)),
                    key=lambda q: np.min(np.hypot(*(soma_xy - q).T) - soma_r))
            k = slice(8 * c, 8 * c + 8)
            d = rng.exponential(9.0, 8)
            f = rng.uniform(0.0, 2.0 * math.pi, 8)
            self.x[k], self.y[k] = p[0] + d * np.cos(f), p[1] + d * np.sin(f)
            self.z[k] = 0.0
            self.scale[k] = rng.uniform(0.7, 1.5, 8)
            self.scale[8 * c] = 2.3
        self.left = np.ones(n)                               # what is left of a piece being digested
        self.owner = np.full(n, -1)
        self.off = rng.normal(0.0, 2.2, (2, n))
        self.drift = SmoothNoise(rng, (2, n), 6.0)
        self.tumble = SmoothNoise(rng, n, 9.0, 0.35)
        b = self.N_BLEB
        self.bx, self.by = rng.normal(0.0, 1.35, (2, n, b))
        self.br = 0.85 * np.exp(rng.normal(0.0, 0.42, (n, b))) * (rng.random((n, b)) < np.linspace(1.3, 0.25, b))
        self.dense = rng.uniform(0.35, 1.35, n)              # dehydrated scraps are more refractile
        self.glow = np.where(rng.random(n) < 0.35, rng.uniform(0.3, 1.2, n), 0.08)

    def nearest(self, x: float, y: float, reach: float) -> int:
        ok = (self.owner < 0) & (self.z < 1.0) & (self.scale < 1.7)
        d = np.where(ok, np.hypot(self.x - x, self.y - y), 1e9)
        j = int(np.argmin(d))
        return j if d[j] < reach else -1

    def step(self, h: float, cells: Microglia) -> None:
        self.drift.step(h)
        self.tumble.step(h)
        self.z -= self.z * h / 9.0
        loose = np.minimum(1.0, self.z / 6.0) * 3.2 + 0.04
        self.x += h * loose * self.drift.value[0]
        self.y += h * loose * self.drift.value[1]
        for i in range(cells.n):
            d = np.hypot(self.x - cells.x[i], self.y - cells.y[i])
            self.owner[(d < 0.75 * cells.r[i]) & (self.owner < 0) & (self.z < 1.5) & (self.scale < 1.7)] = i
        held = np.flatnonzero(self.owner >= 0)
        if held.size:
            o = self.owner[held]
            ease = 1.0 - math.exp(-h / 0.8)
            self.x[held] += (cells.x[o] + self.off[0, held] - self.x[held]) * ease
            self.y[held] += (cells.y[o] + self.off[1, held] - self.y[held]) * ease
            self.left[held] *= math.exp(-h / 14.0)
            done = held[self.left[held] < 0.02]
            for j in done:                                   # a new piece arrives high up, far out of focus
                self.owner[j] = -1
                self.left[j] = 1.0
                self.z[j] = self.rng.uniform(55.0, 80.0)
                self.x[j], self.y[j] = self.rng.uniform(0.0, self.size, 2)

    def blebs(self):
        """x, y, radius, height, density, autofluorescence of every bleb."""
        c, s = np.cos(self.tumble.value), np.sin(self.tumble.value)
        k = (self.scale * np.cbrt(self.left))[:, None]
        x = self.x[:, None] + k * (self.bx * c[:, None] - self.by * s[:, None])
        y = self.y[:, None] + k * (self.bx * s[:, None] + self.by * c[:, None])
        shape = self.bx.shape
        full = lambda a: np.broadcast_to(a[:, None], shape).ravel()
        return x.ravel(), y.ravel(), (k * self.br).ravel(), full(self.z), full(self.dense), full(self.glow)
