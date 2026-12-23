"""Gray-Scott chemistry on a real (patchy) supported lipid bilayer.

The two Gray-Scott species read naturally as the two Min proteins on a membrane:

* ``U``  free MinD on the membrane. It binds from the buffer until the membrane is full: ``F (1 - U)``.
* ``V``  MinD-MinE complex. A complex pulls more MinE onto neighbouring MinD (``U + 2V -> 3V``)
  and falls off together with its MinD (``(F + K) V``).

So MinD slowly paints the membrane, a MinE band sweeps through and strips it, and the bare membrane
fills again: a travelling Min wave. Other (F, K) give spots, stripes and labyrinths.

Both proteins live on the membrane only, so they cannot diffuse into a hole of the bilayer. Holes get
a no-flux edge through *ghost cells*: hole pixels next to the membrane are overwritten with the mean of
their membrane neighbours, which cancels the flux across the edge for the price of a short list.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

# 9-point isotropic Laplacian: fronts must not run faster along the pixel axes.
_CARD = np.float32(0.8)
_DIAG = np.float32(0.2)
_CENTRE = np.float32(4.0)


@njit(cache=True, nogil=True)
def _wrap(a):
    """Refresh the one-pixel periodic halo of a padded field."""
    h, w = a.shape
    for x in range(1, w - 1):
        a[0, x] = a[h - 2, x]
        a[h - 1, x] = a[1, x]
    for y in range(h):
        a[y, 0] = a[y, w - 2]
        a[y, w - 1] = a[y, 1]


@njit(cache=True, nogil=True, fastmath=True)
def _row(u0, u1, u2, v0, v1, v2, un, vn, f, fk, du, dv, a):
    """One grid row. Slices keep the loop free of index arithmetic, so it vectorises."""
    card, diag, centre, one = _CARD, _DIAG, _CENTRE, np.float32(1.0)
    for x in range(1, u1.shape[0] - 1):
        uc = u1[x]
        vc = v1[x]
        lu = card * (u0[x] + u2[x] + u1[x - 1] + u1[x + 1]) + diag * (
            u0[x - 1] + u0[x + 1] + u2[x - 1] + u2[x + 1]) - centre * uc
        lv = card * (v0[x] + v2[x] + v1[x - 1] + v1[x + 1]) + diag * (
            v0[x - 1] + v0[x + 1] + v2[x - 1] + v2[x + 1]) - centre * vc
        r = uc * vc * vc
        un[x] = uc + du * lu + a * (f[x - 1] * (one - uc) - r)
        vn[x] = vc + dv * lv + a * (r - fk[x - 1] * vc)


@njit(cache=True, nogil=True)
def gray_scott(u, v, ub, vb, n, du, dv, a, f_map, fk_map, ghost, near, count):
    """Advance padded fields by ``n`` substeps of reaction time ``a``; result is left in ``u, v``.

    ``du, dv`` are diffusion numbers per substep (stable below about 0.31). ``ghost`` holds flat indices
    of hole pixels at the membrane edge, ``near`` their membrane neighbours, ``count`` how many.
    """
    du, dv, a = np.float32(du), np.float32(dv), np.float32(a)
    h, w = u.shape
    src_u, src_v, dst_u, dst_v = u, v, ub, vb
    for _ in range(n):
        _wrap(src_u)
        _wrap(src_v)
        for y in range(1, h - 1):
            _row(src_u[y - 1], src_u[y], src_u[y + 1], src_v[y - 1], src_v[y], src_v[y + 1],
                 dst_u[y], dst_v[y], f_map[y - 1], fk_map[y - 1], du, dv, a)
        fu, fv = dst_u.ravel(), dst_v.ravel()
        for g in range(ghost.shape[0]):
            su = np.float32(0.0)
            sv = np.float32(0.0)
            for j in range(count[g]):
                su += fu[near[g, j]]
                sv += fv[near[g, j]]
            fu[ghost[g]] = su / count[g]
            fv[ghost[g]] = sv / count[g]
        src_u, dst_u = dst_u, src_u
        src_v, dst_v = dst_v, src_v
    if n % 2:  # the newest state sits in the buffers: copy it home so callers never juggle arrays
        for y in range(h):
            for x in range(w):
                u[y, x] = src_u[y, x]
                v[y, x] = src_v[y, x]


def ghost_cells(membrane: np.ndarray):
    """Hole pixels that touch the membrane, with their membrane neighbours (padded flat indices)."""
    h, w = membrane.shape
    pw = w + 2
    touch = cv2.dilate(cv2.copyMakeBorder(membrane.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_WRAP),
                       np.ones((3, 3), np.uint8))[1:-1, 1:-1].astype(bool)
    gy, gx = np.nonzero(touch & ~membrane)
    near = np.zeros((len(gy), 8), np.int64)
    count = np.zeros(len(gy), np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = (gy + dy) % h, (gx + dx) % w
            ok = np.nonzero(membrane[ny, nx])[0]
            near[ok, count[ok]] = (ny[ok] + 1) * pw + nx[ok] + 1
            count[ok] += 1
    return ((gy + 1) * pw + gx + 1).astype(np.int64), near, count


def periodic_noise(shape, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth, seamless Gaussian random field with unit variance (correlation length ~ sigma px)."""
    h, w = shape
    k2 = np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2
    spec = np.fft.rfft2(rng.standard_normal((h, w))) * np.exp(-2.0 * (np.pi * sigma) ** 2 * k2)
    spec[0, 0] = 0.0
    out = np.fft.irfft2(spec, s=(h, w))
    return (out / max(float(out.std()), 1e-12)).astype(np.float32)


@njit(cache=True, nogil=True, fastmath=True)
def rate_maps(feed0, kill0, wob1, wob2, c1, c2, light, df, dk, f_out, fk_out):
    """Local feed and total loss rates: fixed lipid mix, its slow drift, and the light pattern."""
    c1, c2, df, dk, one = np.float32(c1), np.float32(c2), np.float32(df), np.float32(dk), np.float32(1.0)
    h, w = feed0.shape
    for y in range(h):
        for x in range(w):
            f = feed0[y, x] + df * light[y, x]
            f_out[y, x] = f
            fk_out[y, x] = f + kill0[y, x] * (one + c1 * wob1[y, x] + c2 * wob2[y, x]) + dk * light[y, x]
