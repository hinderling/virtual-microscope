"""What is never missing in a real dish: cell debris, a stray fibre, dust on the optics.

Debris lies on the cells or floats above them and moves with the stage.  Dust sits on the camera
window and stays where it is when the stage moves.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

TAU = 2.0 * math.pi


class Litter:
    """Crumbs of dead cells in the medium and one fibre of lint."""

    def __init__(self, width: float, height: float, seed: int):
        r = np.random.default_rng([int(seed), 616])
        area = width * height / 512.0 ** 2
        self.W, self.H = width, height
        n = int(round(46 * area))
        self.x, self.y = r.uniform(0, width, n), r.uniform(0, height, n)
        self.r = np.clip(r.lognormal(-0.25, 0.42, n), 0.35, 2.2)
        # Most crumbs have settled, some drift at different heights
        self.float = r.random(n) < 0.42
        self.z = np.where(self.float, r.uniform(9.0, 48.0, n), r.uniform(1.5, 6.0, n))
        self.glow = np.clip(r.lognormal(-1.5, 0.8, n), 0.02, 0.8)     # some still hold DNA
        self.stretch, self.turn = r.uniform(-0.3, 0.3, n), r.uniform(0, TAU, n)
        self.wave = r.uniform(0, TAU, (n, 4))
        self.freq = TAU / r.uniform(12.0, 40.0, (n, 4))
        self.carry = np.zeros((n, 2))
        self.t = 0.0
        # Lint: a curled fibre that came with the pipette
        m = 46
        bend = np.cumsum(r.normal(0, 0.05, m)) + 0.7 * np.sin(np.linspace(0, r.uniform(3, 6), m) + r.uniform(0, 6))
        ang = r.uniform(0, TAU) + bend
        step = r.uniform(2.6, 3.4)
        self.fx = r.uniform(0, width) + np.cumsum(step * np.cos(ang))
        self.fy = r.uniform(0, height) + np.cumsum(step * np.sin(ang))
        self.fz = 13.0 + 5.0 * np.sin(np.linspace(0, 4, m) + r.uniform(0, 6))

    def step(self, dt: float, wash: float) -> None:
        self.t += dt
        push = np.where(self.float, 9.0, 0.35) * wash * dt
        self.carry[:, 0] += push
        self.carry[:, 1] -= 0.35 * push

    def where(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Slow convection for what floats, trembling for what lies on the cells."""
        reach = np.where(self.float, 7.0, 0.45)
        s = np.sin(self.freq * self.t + self.wave) - np.sin(self.wave)
        x = (self.x + reach * (s[:, 0] + 0.5 * s[:, 1]) + self.carry[:, 0]) % self.W
        y = (self.y + reach * (s[:, 2] + 0.5 * s[:, 3]) + self.carry[:, 1]) % self.H
        return x, y, self.z


@lru_cache(maxsize=1)
def noise_pool() -> np.ndarray:
    return np.random.default_rng(4242).standard_normal(5 * 512 * 512, dtype=np.float32)


@lru_cache(maxsize=8)
def light_path(h: int, w: int, fluo: bool) -> np.ndarray:
    """What lamp, lenses and sensor do to an empty field.  Fixed to the camera."""
    r = np.random.default_rng(31 if fluo else 32)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5
    if fluo:
        out = np.exp(-0.75 * ((u + 0.06) ** 2 + (v - 0.04) ** 2) / 0.5)
    else:
        out = 1.0 - 0.07 * u + 0.05 * v - 0.26 * ((u + 0.05) ** 2 + (v - 0.08) ** 2)
        for _ in range(4):                                # sharp dust close to the sensor
            cx, cy, a = r.uniform(0, w), r.uniform(0, h), r.uniform(0.008, 0.017) * w
            d = np.hypot((x - cx) * r.uniform(0.85, 1.15), y - cy) / a
            out *= 1.0 - r.uniform(0.012, 0.028) * (np.exp(-((d - 1.0) / 0.25) ** 2) - 0.5 * np.exp(-((d / 0.6) ** 2)))
    for _ in range(4):                                    # smudges far from any image plane
        cx, cy, a = r.uniform(0, w), r.uniform(0, h), r.uniform(0.05, 0.11) * w
        out *= 1.0 - r.uniform(0.01, 0.022) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * a * a))
    out *= 1.0 + 0.0035 * r.standard_normal((h, w)) + 0.002 * r.standard_normal((1, w))
    return (out / out[h // 4:-h // 4 or None, w // 4:-w // 4 or None].mean()).astype(np.float32)
