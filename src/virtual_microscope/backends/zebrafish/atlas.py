"""Assembly: paint one animal into its atlas, a stack of body-fixed maps with three mip levels."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from virtual_microscope.backends.zebrafish.anatomy import PHI_SCALE, S, Curves, Painter, paint_tissue
from virtual_microscope.backends.zebrafish.vessels import make_vessels, paint_network


@dataclass
class Atlas:
    phi: list            # mip levels, int16 (h, w, 3)
    ink: list            # mip levels, uint8 (h, w, 8)
    gfp: list            # mip levels, uint8 (h, w, 8)
    curves: Curves
    vessels: list
    n_isv: int
    melanophores: np.ndarray


def _to_u8(a, top):
    return np.clip(a * (255.0 / top), 0, 255).astype(np.uint8)


INK_TOP = (1.4, 1.4, 1.2, 1.2, 1.1, 1.0, 1.0, 2.0)   # value stored as 255 in each ink channel


def _mips(planes, tops, dtype):
    levels = []
    for lv in range(3):
        if lv:
            planes = [cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2), interpolation=cv2.INTER_AREA) for p in planes]
        if dtype is np.int16:
            levels.append(np.dstack([np.clip(p * t, -32767, 32767).astype(np.int16) for p, t in zip(planes, tops)]))
        else:
            levels.append(np.dstack([_to_u8(p, t) for p, t in zip(planes, tops)]))
    return levels


@lru_cache(maxsize=3)
def get_atlas(seed: int) -> Atlas:
    """Paint the larva for ``seed`` (about a second; kept for the last few animals)."""
    p = Painter(seed)
    c, som, spots = paint_tissue(p)
    f32 = lambda a: np.asarray(a, np.float32)

    # Unresolved refraction: gradient energy of the fine map that coarser views cannot show
    phi = [f32(p.pn), f32(p.pm), f32(p.pf)]
    tot = phi[0] + phi[1] + phi[2]
    gx, gy = cv2.Sobel(tot, cv2.CV_32F, 1, 0, scale=S / 8), cv2.Sobel(tot, cv2.CV_32F, 0, 1, scale=S / 8)
    big = cv2.GaussianBlur(tot, (0, 0), 5.0)
    bx, by = cv2.Sobel(big, cv2.CV_32F, 1, 0, scale=S / 8), cv2.Sobel(big, cv2.CV_32F, 0, 1, scale=S / 8)
    rough = cv2.GaussianBlur((gx - bx) ** 2 + (gy - by) ** 2, (0, 0), 4.0)
    scat = np.minimum(rough, 2.0)

    vessels, n_isv = make_vessels(p.rng, c, som)
    gfp, ids = paint_network(p, vessels, p.rng)
    # Autofluorescence: yolk above all, a little from skin, gut and pigment cells
    auto = 0.42 * p.yolk + 0.17 * p.tan + 0.10 * p.xan + 0.05 * (p.dark > 0.3)
    auto *= 1.0 - 0.55 * np.clip(p.mel, 0, 1)
    levels = []
    planes = [*gfp, auto]
    for lv in range(3):
        k = 1 << lv
        if lv:
            planes = [cv2.resize(q, (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA) for q in planes]
        levels.append(np.dstack([_to_u8(q, 1.6) for q in planes[:3]] + [_to_u8(planes[3], 1.0)]
                                + [_to_u8(q[k // 2::k, k // 2::k], top) for q, top in zip(ids, (255.0, 1.0, 255.0, 1.0))]))

    ink = [p.tan, p.yolk, p.mel, p.melf, p.dark, p.irid, p.xan, scat]
    return Atlas(_mips(phi, (PHI_SCALE,) * 3, np.int16), _mips(ink, INK_TOP, np.uint8), levels, c, vessels, n_isv, spots)
