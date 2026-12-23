"""The sample under the chemistry: a supported lipid bilayer as it really comes out of vesicle fusion.

Nothing here is a clean coverslip. The bilayer has lakes where it never closed, a pipette scratch, small
pinholes, islands where a second bilayer lies on top (brighter: twice the membrane), and vesicles that
stuck but never fused. Some vesicles are tethered loosely and wiggle, little protein clusters diffuse in
the membrane, and debris drifts through the buffer above. Everything is periodic with the world, so the
stage can travel for ever.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from virtual_microscope.backends.reaction_diffusion.kinetics import periodic_noise

_SS = 2  # supersampling of the hole outlines before the distance transform


def _signed_distance(mask: np.ndarray) -> np.ndarray:
    """Distance to the outline in world px (positive inside ``mask``), seamless across the world edge."""
    h, w = mask.shape
    pad = 40 * _SS
    m = cv2.copyMakeBorder(mask.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_WRAP)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    d = cv2.GaussianBlur(np.clip(d, -pad, pad), (0, 0), 0.8 * _SS)[pad:-pad, pad:-pad] / _SS   # no pixel stairs
    return cv2.resize(d, (w // _SS, h // _SS), interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(maxsize=8)
def grain_tile(objective: int) -> np.ndarray:
    """Membrane grain at camera resolution: protein density fluctuations blurred by the objective's PSF.

    Shared by all samples (each picks its own offsets). Period 512 px, padded so that every 512 px
    window is a plain slice.
    """
    rng = np.random.default_rng(9000 + objective)
    fine, soft = {10: (0.75, 2.2), 20: (0.85, 3.0), 40: (1.15, 4.5)}.get(objective, (1.9, 7.0))
    n = 512
    tile = 0.8 * periodic_noise((n, n), fine, rng) + 0.6 * periodic_noise((n, n), soft, rng)
    return np.tile(tile, (2, 2)).astype(np.float32)


class Membrane:
    """Geometry, blemishes and slowly moving bits of one bilayer."""

    def __init__(self, width: int, height: int, seed: int):
        self.w, self.h = int(width), int(height)
        self.rng = np.random.default_rng(seed + 4242)
        area = self.w * self.h / 512.0 ** 2
        self._outlines(area)
        self._specks(area)
        self._movers(area)

    # -- fixed geometry -----------------------------------------------------------------------------

    def _outlines(self, area: float) -> None:
        rng, ss = self.rng, _SS
        shape = (self.h * ss, self.w * ss)
        rough = 0.62 * periodic_noise(shape, 6.5 * ss, rng) + 0.38 * periodic_noise(shape, 2.6 * ss, rng)
        lake = periodic_noise(shape, 12 * ss, rng) + 0.75 * rough
        holes = lake > np.quantile(lake, 1.0 - 0.007)
        # Pinholes, mostly in loose groups.
        for _ in range(int(16 * area) + 2):
            y, x = rng.integers(0, shape[0]), rng.integers(0, shape[1])
            for _ in range(int(rng.integers(1, 6))):
                r = rng.uniform(0.6, 1.0) * ss * rng.lognormal(0.25, 0.45)
                yy, xx = np.ogrid[-int(r) - 1:int(r) + 2, -int(r) - 1:int(r) + 2]
                dy, dx = np.nonzero(yy ** 2 + (xx * rng.uniform(0.75, 1.3)) ** 2 <= r * r)
                holes[(y + dy) % shape[0], (x + dx) % shape[1]] = True
                y, x = y + int(rng.normal(0, 6 * ss)), x + int(rng.normal(0, 6 * ss))
        yy = (np.arange(shape[0], dtype=np.float32) / ss)[:, None]
        xx = (np.arange(shape[1], dtype=np.float32) / ss)[None]

        def wrapped(cx, cy):
            return ((xx - cx + self.w / 2) % self.w - self.w / 2,
                    (yy - cy + self.h / 2) % self.h - self.h / 2)

        # One place where the vesicles never fused: a ragged clearing.
        cx, cy = self._off_centre()
        dx, dy = wrapped(cx, cy)
        ang = rng.uniform(0, np.pi)
        a, b = dx * np.cos(ang) + dy * np.sin(ang), dy * np.cos(ang) - dx * np.sin(ang)
        r = rng.uniform(15, 24) * min(1.0, np.sqrt(area))
        holes |= np.hypot(a / 1.45, b) + 6.5 * rough < r

        # A pipette scratch: gently curved, uneven, interrupted where the lipid has healed over.
        cx, cy = self._off_centre()
        dx, dy = wrapped(cx, cy)
        ang = rng.uniform(0, np.pi)
        a, b = dx * np.cos(ang) + dy * np.sin(ang), dy * np.cos(ang) - dx * np.sin(ang)
        length = rng.uniform(70, 120) * min(1.0, np.sqrt(area))
        bow = b - rng.uniform(-1, 1) * 14 * (a / length) ** 2 - 1.6 * np.sin(a / 17 + rng.uniform(0, 6))
        width = 1.7 * (1.0 - (a / length) ** 2) + 1.9 * rough
        holes |= (np.abs(bow) < width) & (np.abs(a) < length)
        # The bilayer is a fluid with line tension: it pulls every ragged edge round.
        pad = 6 * ss
        soft = cv2.copyMakeBorder(holes.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_WRAP)
        holes = cv2.GaussianBlur(soft, (0, 0), 0.95 * ss)[pad:-pad, pad:-pad] > 0.42

        self.edge = _signed_distance(~holes)            # > 0 on the membrane, world px
        self.solid = self.edge > 0.0                    # where the chemistry runs
        isle = periodic_noise(shape, 9 * ss, rng) + 0.3 * rough
        self.island = _signed_distance((isle > np.quantile(isle, 0.968)) & ~holes)
        # Uneven lipid mix: a few per cent more or less protein, over tens of microns.
        world = (self.h, self.w)
        self.mottle = (1.0 + 0.045 * periodic_noise(world, 34, rng) + 0.022 * periodic_noise(world, 9, rng)
                       ).astype(np.float32)

    def _off_centre(self):
        """A position away from the middle: the user parked the stage on decent membrane."""
        ang, rad = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(0.27, 0.42)
        return self.w * (0.5 + rad * np.cos(ang)), self.h * (0.5 + rad * np.sin(ang))

    def _specks(self, area: float) -> None:
        """Unfused vesicles and protein aggregates; many sit in loose groups or line the holes."""
        rng = self.rng
        n = int(420 * area) + 12
        x, y = rng.uniform(0, self.w, n), rng.uniform(0, self.h, n)
        crowd = rng.random(n) < 0.35
        hub = rng.integers(0, max(2, int(22 * area)), n)
        x[crowd] = x[hub[crowd]] + rng.normal(0, 9, crowd.sum())
        y[crowd] = y[hub[crowd]] + rng.normal(0, 9, crowd.sum())
        rim_y, rim_x = np.nonzero(np.abs(self.edge) < 0.8)
        if len(rim_x):
            rim = rng.random(n) < 0.10
            pick = rng.integers(0, len(rim_x), rim.sum())
            x[rim], y[rim] = rim_x[pick], rim_y[pick]
        bare_y, bare_x = np.nonzero(self.edge < -1.0)
        if len(bare_x):                                         # vesicles that stuck to the glass and stayed
            bare = rng.random(n) < 0.09
            pick = rng.integers(0, len(bare_x), bare.sum())
            x[bare], y[bare] = bare_x[pick], bare_y[pick]
        self.speck_x, self.speck_y = x % self.w, y % self.h
        big = rng.random(n) < 0.06
        self.speck_r = np.where(big, rng.uniform(0.7, 1.7, n), rng.uniform(0.12, 0.4, n))    # um
        # Extra membrane under the spot (glows with the wave) and dead protein (always glows).
        self.speck_gain = np.where(big, rng.uniform(0.5, 1.1, n), rng.lognormal(-1.25, 0.85, n))
        self.speck_glow = np.where(rng.random(n) < 0.12, rng.lognormal(-1.0, 0.7, n), 0.03)
        self.speck_tint = rng.uniform(0.35, 1.0, (2, n))
        self.speck_phase = rng.uniform(0, 2 * np.pi, n)
        loose = rng.random(n) < 0.3
        self.speck_reach = np.where(loose, rng.uniform(0.2, 0.7, n), 0.0)                    # tether, um

    # -- things that move ---------------------------------------------------------------------------

    def _movers(self, area: float) -> None:
        rng = self.rng
        n = len(self.speck_x)
        self.wiggle = rng.normal(0, 1, (2, n))
        self.wiggle_v = np.zeros((2, n))
        # Clusters of MinD that diffuse in the bilayer; each fades in and out over its life.
        m = int(900 * area) + 8
        self.clu = np.stack([rng.uniform(0, self.w, m), rng.uniform(0, self.h, m)])
        self.clu_v = rng.normal(0, 1, (2, m))
        self.clu_age, self.clu_life = rng.random(m), rng.uniform(5, 14, m)
        self.clu_amp = rng.lognormal(-1.75, 0.5, m)
        # Debris and giant vesicles drifting in the buffer over the membrane.
        k = max(3, int(9 * area))
        self.fly = np.stack([rng.uniform(0, self.w, k), rng.uniform(0, self.h, k)])
        self.fly_v = rng.normal(0, 1, (2, k))
        self.fly_z, self.fly_zv = rng.uniform(0.3, 1.0, k), np.zeros(k)
        self.fly_r = rng.uniform(2.5, 7.0, k)
        self.fly_amp = rng.uniform(0.10, 0.30, k)
        self.flow = rng.normal(0, 0.35, 2)

    def step(self, dt: float) -> None:
        """Thermal motion with memory (Ornstein-Uhlenbeck): smooth paths, the same for any ``dt``."""
        rng = self.rng
        while dt > 0.0:
            h = min(dt, 0.25)
            dt -= h
            keep = np.exp(-h / 0.45)
            kick = np.sqrt(1.0 - keep * keep)
            for v in (self.wiggle_v, self.clu_v):
                v *= keep
                v += kick * rng.standard_normal(v.shape)
            self.wiggle += h * (1.5 * self.wiggle_v - 0.9 * self.wiggle)   # held by the tether
            self.clu += h * 0.55 * self.clu_v
            slow = np.exp(-h / 2.5)
            self.fly_v *= slow
            self.fly_v += np.sqrt(1 - slow * slow) * rng.standard_normal(self.fly_v.shape)
            self.fly += h * (0.55 * self.fly_v + self.flow[:, None])
            self.fly_zv *= slow
            self.fly_zv += np.sqrt(1 - slow * slow) * rng.standard_normal(self.fly_z.shape)
            self.fly_z += h * (0.10 * self.fly_zv - 0.08 * (self.fly_z - 0.65))
            self.clu_age += h / self.clu_life
            dead = np.nonzero(self.clu_age >= 1.0)[0]                      # invisible at both ends of life
            if len(dead):
                self.clu_age[dead] -= 1.0
                self.clu[0, dead] = rng.uniform(0, self.w, len(dead))
                self.clu[1, dead] = rng.uniform(0, self.h, len(dead))
        self.clu[0] %= self.w
        self.clu[1] %= self.h
        self.fly[0] %= self.w
        self.fly[1] %= self.h
