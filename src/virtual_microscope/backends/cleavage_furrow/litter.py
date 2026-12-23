"""What a real dish and a real microscope add: debris, dead cells, dust, uneven light.

Dirt on the sample moves with the sample; particles in the medium drift by, mostly out of
focus; dust on the camera window and in the light path stays where it is when the stage
moves.  All of it is sparse on purpose, so that cells remain easy to see and to segment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from virtual_microscope.backends.cleavage_furrow.tissue import _sway

# Medium flow (world px / step) for the labels of the perfusion pump
FLOW = {"Slow": 1.0, "Medium": 2.5, "Fast": 6.0, "Drug": 2.5, "Drug_B": 2.5, "Wash": 5.0, "Probe": 1.0}
MARGIN = 60.0


class Litter:
    """Specks lying on the cells and particles floating in the medium."""

    MAX_GRAINS = 4

    def __init__(self, world: float, seed: int):
        self.world = float(world)
        self.rng = rng = np.random.default_rng(int(seed) * 5261 + 77)
        area = (self.world + 2 * MARGIN) ** 2
        n_lying, n_adrift = max(10, int(area / 14000)), max(5, int(area / 36000))
        n = n_lying + n_adrift
        self.adrift = np.arange(n) >= n_lying
        self.x, self.y = rng.uniform(-MARGIN, self.world + MARGIN, (2, n))
        self.z = np.where(self.adrift, rng.uniform(4.0, 30.0, n), rng.uniform(-0.5, 3.0, n))
        self.wander, self.wander_v = rng.standard_normal((2, n, 3), dtype=np.float32)
        self.flow = 0.0
        # Every particle is a cluster of unequal grains, seldom a sphere
        m = self.MAX_GRAINS
        size = np.clip(rng.lognormal(math.log(0.62), 0.50, n), 0.30, 2.3)
        # Of what floats, only the larger bits are noticeable: small ones are lost in the blur
        size[self.adrift] = np.clip(2.6 * size[self.adrift], 1.3, 5.0)
        count = np.where(size > 0.8, rng.integers(2, m + 1, n), rng.integers(1, 3, n))
        self.grain = np.zeros((n, m, 4))          # dx, dy, radius, optical path
        self.grain[..., 0:2] = rng.normal(0.0, 0.95, (n, m, 2)) * size[:, None, None]
        self.grain[:, 0, 0:2] = 0.0
        self.grain[..., 2] = size[:, None] * rng.uniform(0.40, 1.0, (n, m))
        self.grain[..., 3] = rng.uniform(0.35, 1.0, n)[:, None] * (np.arange(m) < count[:, None])
        self.dark = rng.random(n) < 0.35          # pigmented / dense debris also absorbs
        self.spin = rng.uniform(0.0, 2.0 * math.pi, n)
        # Lint: the odd curly textile fibre lying across the top of the layer
        m = int(rng.poisson(0.7 * area / 512.0 ** 2))
        s = np.linspace(-0.5, 0.5, 22)
        curl, wave = rng.normal(0.0, 1.6, (m, 1)), rng.uniform(3.0, 11.0, (2, m, 1))
        heading = rng.uniform(0.0, 2.0 * math.pi, (m, 1)) + curl * s
        for freq, swing in zip(wave, (0.55, 0.30)):
            heading = heading + swing * np.sin(freq * s + rng.uniform(0.0, 6.28, (m, 1)))
        length = rng.uniform(60.0, 150.0, (m, 1))
        self.lint = np.stack([
            rng.uniform(0.0, self.world, (m, 1)) + length / len(s) * np.cumsum(np.cos(heading), 1),
            rng.uniform(0.0, self.world, (m, 1)) + length / len(s) * np.cumsum(np.sin(heading), 1),
        ], -1)
        self.lint_z = rng.uniform(9.0, 18.0, m)
        self.lint_width = rng.uniform(0.6, 1.2, m)
        self.lint_twist = np.column_stack([
            rng.uniform(0.05, 0.14, m), rng.uniform(0.0, 6.28, m), rng.uniform(0.10, 0.25, m)])

    def step(self, dt: float, flow: float, move) -> None:
        """``move(x, y)`` returns the displacement of the cell layer at the given points."""
        _sway(self.wander, self.wander_v, (9.0, 9.0, 30.0), dt, self.rng)
        self.flow += (flow - self.flow) * (1.0 - math.exp(-dt / 2.5))
        a = self.adrift
        dx, dy = move(self.x[~a], self.y[~a])
        self.x[~a] += dx
        self.y[~a] += dy
        # Convection in a still dish, plus the pump; slower close to the cells
        lift = np.clip(self.z[a] / 12.0, 0.2, 1.4)
        self.x[a] += dt * lift * (0.16 + 0.30 * self.wander[a, 0] + self.flow)
        self.y[a] += dt * lift * (0.05 + 0.30 * self.wander[a, 1] + 0.12 * self.flow)
        self.spin[a] += dt * 0.05 * self.wander[a, 2]
        # What leaves the dish on one side is replaced on the other, both out of sight
        span = self.world + 2 * MARGIN
        self.x[a] = (self.x[a] + MARGIN) % span - MARGIN
        self.y[a] = (self.y[a] + MARGIN) % span - MARGIN

    def fibres(self, ox: float, oy: float, scale: float, focus: float,
               blur_per_um: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Polylines, ``(half width, optical path, -1)`` and twist of the lint, in output pixels."""
        wide = np.hypot(self.lint_width, blur_per_um * np.abs(self.lint_z - focus))
        path = 0.20 * (self.lint_width / wide) ** 0.6
        pts = ((self.lint - (ox, oy)) * scale).astype(np.float32)
        par = np.column_stack([wide * scale, path, np.full(len(wide), -1.0)]).astype(np.float32)
        return np.ascontiguousarray(pts), par, (self.lint_twist / (scale, 1.0, 1.0)).astype(np.float32)

    def dots(self, ox: float, oy: float, fov_w: float, fov_h: float, scale: float, focus: float,
             blur_per_um: float) -> tuple[np.ndarray, np.ndarray]:
        """Stamp tables for the optical path and for absorption."""
        near = (self.x > ox - 25) & (self.x < ox + fov_w + 25) & (self.y > oy - 25) & (self.y < oy + fov_h + 25)
        i = np.flatnonzero(near)
        if len(i) == 0:
            e = np.zeros((0, 6), np.float32)
            return e, e
        g = self.grain[i]
        c, s = np.cos(self.spin[i])[:, None], np.sin(self.spin[i])[:, None]
        wob = np.where(self.adrift[i], 1.2, 0.0)[:, None] * self.wander[i, 2:3]
        x = self.x[i, None] + g[..., 0] * c - g[..., 1] * s
        y = self.y[i, None] + g[..., 0] * s + g[..., 1] * c
        off = np.abs(self.z[i, None] + wob - focus)
        blur = np.minimum(blur_per_um * np.maximum(off - 1.0, 0.0), 9.0)
        rad = np.hypot(g[..., 2], blur)
        path = g[..., 3] * (g[..., 2] / rad) ** 1.25
        soft = np.clip(blur / g[..., 2], 0.0, 1.0)
        cols = [(x - ox) * scale, (y - oy) * scale, rad * scale, path, soft, np.full(x.shape, -1.0)]
        table = np.stack(cols, -1)[g[..., 3] > 0.0].astype(np.float32)
        dark = table.copy()
        dark[:, 3] *= np.broadcast_to(np.where(self.dark[i], 0.9, 0.12)[:, None], x.shape)[g[..., 3] > 0.0]
        return np.ascontiguousarray(table), np.ascontiguousarray(dark)


@dataclass
class DeadCell:
    """A cell that was squeezed out of the layer: it rests on top, then floats away."""

    x: float
    y: float
    r: float
    shape: np.ndarray
    tex_off: np.ndarray
    hold: float                 # steps before it lets go
    myosin: float = 0.0         # expression level it had when alive
    z: float = 3.0
    vx: float = 0.0
    vy: float = 0.0
    age: float = 0.0
    slot: int = 0               # its set of blebs
    drift: tuple[float, float] = field(default=(0.1, 0.0))

    Z_GONE = 75.0

    def step(self, dt: float, flow: float, rng: np.random.Generator, dx: float, dy: float) -> None:
        self.age += dt
        free = 1.0 - math.exp(-max(self.age - self.hold, 0.0) / 12.0)
        # A sticky corpse follows the layer; once free it is carried by the medium
        a = 1.0 - math.exp(-dt / 5.0)
        self.vx += a * (free * (self.drift[0] + flow) - self.vx)
        self.vy += a * (free * (self.drift[1] + 0.12 * flow) - self.vy)
        self.x += self.vx * dt + (1.0 - free) * dx
        self.y += self.vy * dt + (1.0 - free) * dy
        self.z += dt * free * (0.35 + 0.05 * self.z)

    @property
    def weight(self) -> float:
        """Contrast left before it is lost in the blur far above the focal plane."""
        u = min(max((self.Z_GONE - self.z) / 40.0, 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)


def dust_map(shape: tuple[int, int], seed: int, objective: int) -> np.ndarray:
    """Multiplicative shadows of dust on the camera window and, larger and fainter, farther away.

    Specks on the camera window are the same for every objective; those near a conjugate
    plane of the condenser change with it.
    """
    h, w = shape
    out = np.ones((h, w), np.float32)
    unit = w / 512.0
    for sub, n, radius, depth in ((0, 8, (2.4, 6.5), (0.025, 0.075)), (1 + int(objective), 3, (13.0, 30.0), (0.012, 0.026))):
        rng = np.random.default_rng((int(seed) & 0x7FFFFFFF, 4001, sub))
        for _ in range(n):
            cx, cy = rng.uniform(0.03, 0.97, 2) * (w, h)
            r, amp = rng.uniform(*radius) * unit, rng.uniform(*depth)
            ang, squash = rng.uniform(0.0, math.pi), rng.uniform(0.7, 1.0)
            x0, y0 = max(0, int(cx - 2.4 * r)), max(0, int(cy - 2.4 * r))
            part = out[y0:int(cy + 2.4 * r) + 1, x0:int(cx + 2.4 * r) + 1]
            dy, dx = np.ogrid[:part.shape[0], :part.shape[1]]
            dx, dy = dx + x0 - cx, dy + y0 - cy
            u, v = dx * math.cos(ang) + dy * math.sin(ang), (dy * math.cos(ang) - dx * math.sin(ang)) / squash
            q = np.sqrt(u * u + v * v) / r
            # Defocused speck: soft shadow inside a faint bright ring
            part -= (amp * np.exp(-(q ** 3)) - 0.42 * amp * np.exp(-((q - 1.45) / 0.28) ** 2)).astype(np.float32)
    return cv2.GaussianBlur(out, (0, 0), 0.8 * unit)


def light_field(shape: tuple[int, int], seed: int, strength: float) -> np.ndarray:
    """Uneven illumination: an off-centre falloff, a slight tilt and very broad blotches."""
    h, w = shape
    rng = np.random.default_rng((int(seed) & 0x7FFFFFFF, 4002))
    yy, xx = np.mgrid[-1:1:33j, -1:1:33j]       # smooth enough for a coarse grid
    cx, cy = rng.uniform(-0.35, 0.35, 2)
    ang = rng.uniform(0.0, 2.0 * math.pi)
    out = 1.0 - strength * (0.62 * ((xx - cx) ** 2 + (yy - cy) ** 2) - 0.25)
    out += 0.45 * strength * (xx * math.cos(ang) + yy * math.sin(ang))
    for _ in range(3):
        kx, ky = rng.normal(0.0, 1.7, 2)
        out += 0.10 * strength * np.cos(kx * xx + ky * yy + rng.uniform(0.0, 6.28))
    return cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
