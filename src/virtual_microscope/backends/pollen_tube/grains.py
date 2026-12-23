"""Sculptured pollen walls: a small bank of grains seen from random directions.

Each variant is a sphere with three germ pores (tricolporate, as in tobacco) and a finely
reticulate exine.  The relief is evaluated on the sphere and projected, so it is
foreshortened towards the limb like a real one.  The front and the back of the wall are kept apart because they
come into focus at different heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit

SIZE = 224              # pixels across a variant map
SPAN = 1.10             # the maps cover [-SPAN, SPAN] grain radii
N_VARIANTS = 14
N_PORES = 3


N_GRANULE = 520         # storage granules per full grain


@dataclass(frozen=True)
class GrainBank:
    maps: np.ndarray    # (variant, 4, SIZE, SIZE): front relief, back relief, pore, furrow
    pores: np.ndarray   # (variant, N_PORES): direction in which a tube can leave
    granules: np.ndarray    # (N_GRANULE, 6): distance from the axis, height along it, angle, size, speed, starch


@njit(cache=True, nogil=True)
def _lattice(vol, x, y, z):
    """Trilinear lookup in a periodic noise volume."""
    n = vol.shape[0]
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    fx, fy, fz = x - ix, y - iy, z - iz
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    out = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w = (fx if a else 1 - fx) * (fy if b else 1 - fy) * (fz if c else 1 - fz)
                out += w * vol[(ix + a) % n, (iy + b) % n, (iz + c) % n]
    return out


@njit(cache=True, nogil=True)
def _paint(maps, vol, poles, furrow_axis, shift):
    n = maps.shape[1]
    for iy in range(n):
        v = (2.0 * (iy + 0.5) / n - 1.0) * SPAN
        for ix in range(n):
            u = (2.0 * (ix + 0.5) / n - 1.0) * SPAN
            rho2 = u * u + v * v
            # just outside the disc the maps continue smoothly, so that sampling never sees an edge
            shrink = 1.0 if rho2 < 0.985 else math.sqrt(0.985 / rho2)
            x, y = u * shrink, v * shrink
            z = math.sqrt(max(1.0 - x * x - y * y, 0.0))
            for side in range(2):
                w = z if side == 0 else -z
                p = (x, y, w)
                warp = 0.8 * _lattice(vol, x * 5.0 + 7.1, y * 5.0 + shift, w * 5.0)
                a = _lattice(vol, x * 21.0 + shift + warp, y * 21.0 + warp, w * 21.0 - warp)
                b = _lattice(vol, x * 37.0 - shift, y * 37.0 + 3.3, w * 37.0 + warp)
                ridge = math.exp(-(a / 0.24) ** 2)              # muri of the reticulum
                pore = 0.0
                for q in range(poles.shape[0]):
                    c = p[0] * poles[q, 0] + p[1] * poles[q, 1] + p[2] * poles[q, 2]
                    pore = max(pore, math.exp(-(1.0 - c) / 0.055))
                maps[side, iy, ix] = (ridge - 0.42 + 0.55 * b) * (1.0 - 0.85 * pore)
                if side == 0:
                    maps[2, iy, ix] = pore
                else:
                    maps[2, iy, ix] = max(maps[2, iy, ix], 0.6 * pore)
            # colpi: three furrows along the long axis, deep while the grain is dry
            f = 0.0
            for q in range(3):
                lon = furrow_axis + (q - 1) * 1.15
                c = math.sin(lon) * math.sqrt(max(1.0 - x * x, 0.0))
                if math.cos(lon) > 0.0:
                    f = max(f, math.exp(-((y - c) / 0.085) ** 2) * max(0.0, 1.0 - 1.15 * x * x))
            maps[3, iy, ix] = f


@lru_cache(maxsize=1)
def grain_bank() -> GrainBank:
    """The bank is shared by all simulations; it does not depend on their seed."""
    rng = np.random.default_rng(20240517)
    vol = rng.standard_normal((32, 32, 32)).astype(np.float32) * 0.55
    maps = np.zeros((N_VARIANTS, 4, SIZE, SIZE), np.float32)
    pores = np.zeros((N_VARIANTS, N_PORES))
    for v in range(N_VARIANTS):
        # the plane of the pores is tilted out of the picture by a random angle
        spin, tilt, node = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.85), rng.uniform(0, 2 * math.pi)
        poles = np.empty((N_PORES, 3))
        for q in range(N_PORES):
            a = spin + 2.0 * math.pi * q / N_PORES + rng.normal(0.0, 0.10)
            e1 = np.array([math.cos(node), math.sin(node), 0.0])
            e2 = np.array([-math.sin(node) * math.cos(tilt), math.cos(node) * math.cos(tilt), math.sin(tilt)])
            poles[q] = math.cos(a) * e1 + math.sin(a) * e2
        pores[v] = np.arctan2(poles[:, 1], poles[:, 0])
        _paint(maps[v], vol, poles, float(rng.uniform(-0.5, 0.5)), float(rng.uniform(0, 30)))
    maps.setflags(write=False)
    # storage granules fill the protoplast; they circulate slowly about an axis in the picture plane
    r = rng.random(N_GRANULE) ** (1 / 3) * 0.86
    h = rng.uniform(-1.0, 1.0, N_GRANULE)
    big = rng.random(N_GRANULE) < 0.14
    size = np.where(big, rng.uniform(0.60, 1.05, N_GRANULE), rng.uniform(0.30, 0.60, N_GRANULE))
    speed = rng.uniform(0.5, 1.3, N_GRANULE) * np.where(r > 0.5, 1.0, -0.6)
    granules = np.stack([r * np.sqrt(1.0 - h * h), r * h, rng.uniform(0, 2 * math.pi, N_GRANULE), size, speed, big], 1)
    return GrainBank(maps, pores, granules)
