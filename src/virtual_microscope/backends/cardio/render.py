"""Optics and compositing of the beating layer.

Rendering is split by how fast things change:

* ``locate`` / ``paint_*`` describe the *relaxed* layer inside one view at full sensor
  resolution (borders, fibrils with their sarcomeres, nuclei).  They run only when the
  stage, the objective or the focus moves.
* Every frame, the relaxed picture is pulled along the current displacement field
  (``displacement_maps`` + ``cv2.remap``).  Sarcomeres therefore shorten exactly where the
  tissue shortens, and borders of neighbours can neither overlap nor gape.
* Organelles, plaques and dirt are drawn on top one by one (``splat``) because each of
  them jiggles and defocuses on its own.
* ``phase_contrast`` images the resulting optical path the way a Zernike microscope
  does: the light that passed the sample is split into the background wave and the
  diffracted wave, the background wave is dimmed and shifted by a quarter period, and
  both interfere again.  Halos, shade-off and the brightness reversal of thick, rounded
  cells follow from that without any drawing.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from .tissue import ATLAS_PX, BARE, CM, periodic_noise

TILE = 512            # noise tile edge (px), a power of two
CORR = 8.0            # correlation length of the tile (px)
CELL_REACH = 5.0      # how far (px) a sprite pass looks beyond the frame

_TILES: tuple[np.ndarray, np.ndarray] | None = None


def noise_tiles() -> tuple[np.ndarray, np.ndarray]:
    """Two fixed, independent, periodic noise tiles (texture only, never state)."""
    global _TILES
    if _TILES is None:
        rng = np.random.default_rng(90210)
        _TILES = tuple(periodic_noise(TILE, CORR / 2.0, rng).astype(np.float32) for _ in range(2))
    return _TILES


@njit(nogil=True, cache=True)
def _tile(t, u, v):
    """Bilinear tile lookup; ``u, v`` in units of the correlation length."""
    u = u * CORR
    v = v * CORR
    fu, fv = math.floor(u), math.floor(v)
    a, b = u - fu, v - fv
    j, i = int(fu) & (TILE - 1), int(fv) & (TILE - 1)
    j1, i1 = (j + 1) & (TILE - 1), (i + 1) & (TILE - 1)
    return ((t[i, j] * (1 - a) + t[i, j1] * a) * (1 - b)
            + (t[i1, j] * (1 - a) + t[i1, j1] * a) * b)


@njit(nogil=True, cache=True)
def _ramp(x, lo, hi):
    u = (x - lo) / (hi - lo)
    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
    return u * u * (3.0 - 2.0 * u)


# ── The relaxed layer ────────────────────────────────────────────────────────

@njit(nogil=True, cache=True)
def locate(i0, i1, x0, y0, px, label, depth, nuc, lab_out, dep_out, nuc_out):
    """Cell label, border distance and nuclear depth for rows ``i0:i1`` of a view.

    Labels are reconstructed between atlas pixels from the signed border distance, so
    cell edges stay smooth at 100x.
    """
    n = label.shape[0]
    w = lab_out.shape[1]
    cand = np.empty(4, np.int32)
    for i in range(i0, i1):
        fy = (y0 + (i + 0.5) * px) * ATLAS_PX - 0.5
        iy = math.floor(fy)
        ty = fy - iy
        a0 = int(iy) % n
        a1 = (a0 + 1) % n
        for j in range(w):
            fx = (x0 + (j + 0.5) * px) * ATLAS_PX - 0.5
            jx = math.floor(fx)
            tx = fx - jx
            b0 = int(jx) % n
            b1 = (b0 + 1) % n
            w00, w01 = (1 - ty) * (1 - tx), (1 - ty) * tx
            w10, w11 = ty * (1 - tx), ty * tx
            nuc_out[i, j] = (w00 * nuc[a0, b0] + w01 * nuc[a0, b1]
                             + w10 * nuc[a1, b0] + w11 * nuc[a1, b1])
            l00, l01, l10, l11 = label[a0, b0], label[a0, b1], label[a1, b0], label[a1, b1]
            dep = (w00 * depth[a0, b0] + w01 * depth[a0, b1]
                   + w10 * depth[a1, b0] + w11 * depth[a1, b1])
            if l00 == l01 and l00 == l10 and l00 == l11:
                lab_out[i, j] = l00
                dep_out[i, j] = dep
                continue
            cand[0], cand[1], cand[2], cand[3] = l00, l01, l10, l11
            best, runner, fb, fr = -1, -1, -1e9, -1e9
            for k in range(4):
                c = cand[k]
                if c == best or c == runner:
                    continue
                f = 0.0
                for q in range(4):
                    if q == 0:
                        a, b, wq = a0, b0, w00
                    elif q == 1:
                        a, b, wq = a0, b1, w01
                    elif q == 2:
                        a, b, wq = a1, b0, w10
                    else:
                        a, b, wq = a1, b1, w11
                    f += wq * (depth[a, b] if label[a, b] == c else -depth[a, b])
                if f > fb:
                    runner, fr = best, fb
                    best, fb = c, f
                elif f > fr:
                    runner, fr = c, f
            lab_out[i, j] = best
            dep_out[i, j] = fb if fb > 0.0 else 0.0


@njit(nogil=True, cache=True)
def paint_layer(i0, i1, x0, y0, px, world, band, fine, lab, dep, nuc, cells, tile1, tile2,
                opd, dye, axial):
    """Optical path (rad), dye density and position along the cell for the relaxed layer.

    ``cells`` rows: kind, cx, cy, cos, sin, thickness, fibrils, sarcomere, expression, seed.
    ``band`` / ``fine`` scale structures the objective cannot fully resolve.
    """
    h, w = lab.shape
    unit = TILE / CORR / world        # tile units per um that close on the torus
    half = 0.5 * world
    for i in range(i0, i1):
        y = y0 + (i + 0.5) * px
        for j in range(w):
            x = x0 + (j + 0.5) * px
            c = lab[i, j]
            d = dep[i, j]
            # Dried matrix protein and serum on the glass, seen where no cell covers it
            if c == BARE:
                g = _tile(tile1, 3 * x * unit, 3 * y * unit)
                g2 = _tile(tile2, 7 * x * unit, 7 * y * unit)
                # Neighbours reach in with ragged, very thin lamellae, so the rim is no hard step
                reach = 5.0 + 3.0 * _tile(tile2, 2 * x * unit, 2 * y * unit)
                opd[i, j] = 0.05 * g + 0.16 * _ramp(g2, 0.9, 2.2) + 0.42 * math.exp(-(d / max(reach, 1.5)) ** 2)
                dye[i, j] = 0.0
                axial[i, j] = 0.0
                continue
            q = cells[c - 1]
            dx, dy = x - q[1], y - q[2]
            dx -= world * math.floor((dx + half) / world)
            dy -= world * math.floor((dy + half) / world)
            seed = q[9]
            a = dx * q[3] + dy * q[4]
            b = dy * q[3] - dx * q[4]
            axial[i, j] = a
            # Fibrils do not run straight: they fan out and bend around the nucleus
            bend_a = _tile(tile1, dx / 24.0 + seed, dy / 24.0)
            bend_b = _tile(tile2, dx / 26.0, dy / 26.0 + seed)
            a += 1.5 * bend_a
            b += 3.4 * bend_b
            nd = nuc[i, j]
            around = math.exp(-(nd / 7.0) ** 2) * (0.75 + 0.5 * _tile(tile1, dx / 7.0 + seed, dy / 7.0)) \
                if nd < 0.0 else 1.0
            grain = _tile(tile1, dx / 1.3, dy / 1.3 + seed) + 0.75 * _tile(tile2, dx / 0.55 + seed, dy / 0.55)
            lump = _tile(tile2, dx / 9.0 + seed, dy / 9.0)
            along = _tile(tile2, x * unit, y * unit)      # how a border changes along itself
            inside = _ramp(nd, -0.25, 0.75)
            if q[0] == CM:
                # A border can be sealed, stand open as a cleft, or the two cells can lie
                # over each other — a bright line, no line at all, or a dark ridge.
                open_ = _ramp(along, -0.2, 1.8)
                over = _ramp(-along, 0.1, 1.5)
                width = 0.75 + 0.9 * open_
                body = q[5] * (1.0 + 0.16 * lump)
                groove = (0.05 + 0.60 * open_ * open_) * math.exp(-(d / width) ** 2)
                body *= (1.0 - groove) * (1.0 - 0.22 * math.exp(-d / 3.2))
                body *= 1.0 + 0.40 * over * math.exp(-(d / 1.9) ** 2)
                # Myofibrils: bundles along the cell, of unequal width and contrast, each a
                # row of sarcomeres that runs out and picks up again further on.  Neighbouring
                # rows are nearly, not exactly, in register.
                streak = _tile(tile1, a / 17.0 + seed, b / 2.6)
                bundle = _ramp(_tile(tile2, a / 30.0, b / 3.2 + seed), -0.35, 0.95)
                cover = q[6] * bundle * _ramp(d, 0.6, 3.2) * (1.0 - 0.9 * inside)
                shift = 0.55 * _tile(tile2, a / 40.0 + seed, b / 7.0)
                run = 0.35 + 0.65 * _ramp(_tile(tile1, a / 11.0, b / 6.0 + seed), -1.3, 1.0)
                z = run * math.cos(6.2831853 * a / q[7] + shift)
                # Mitochondria lie in rows in the grooves between the bundles
                tween = q[6] * (1.0 - bundle) * _ramp(d, 0.6, 3.2) * (1.0 - 0.9 * inside)
                opd_v = (body + 0.18 * around
                         + cover * (0.07 * fine * streak + 0.30 * band * z * (0.6 + 0.4 * _ramp(streak, -0.5, 1.0)))
                         + 0.055 * fine * grain + 0.085 * fine * tween * grain)
                # The nucleus is less dense than the contractile cytoplasm but bulges a little;
                # only its envelope stands out as a thin line.
                opd_v += -0.17 * inside + 0.13 * math.exp(-(nd / 0.30) ** 2) + 0.022 * inside * fine * grain
                # Cytosolic dye: the cell is a wedge, thin at the rim, piled up around the
                # nucleus, and kept out of the nucleus and the myofibrils themselves.
                soft = _ramp(nd, -1.3, 1.5)
                dens = body / 1.02 * (1.0 - 0.45 * soft) * (1.0 - 0.33 * math.exp(-d / 1.4))
                dens *= 1.0 + 0.16 * lump + cover * (0.12 * fine * streak - 0.115 * band * z) \
                    + 0.10 * fine * grain
                dens += 0.22 * around * (1.0 - soft)
            else:
                # A stromal cell is a wide sheet a few hundred nanometres thick that thins
                # out and ruffles at its margin, slipping under its neighbours, with a mound
                # of organelles over the nucleus and a few stress fibres.  There is almost
                # nothing there for a phase plate — which is why the fibroblasts of a
                # culture are its quiet part, and the nucleus all one really sees of them.
                ruffle = 4.6 * _tile(tile1, 1.2 * x * unit + seed, 1.2 * y * unit)
                dd = d + ruffle
                lam = 1.0 - math.exp(-dd / 11.0) if dd > 0.0 else 0.0
                body = q[5] * lam * (1.0 + 0.30 * lump)
                body += 0.05 * _ramp(along, 0.3, 1.9) * math.exp(-((d - 1.2) / 1.2) ** 2)
                # Where the lamella has already thinned out, the neighbouring myocyte lies
                # over the stromal cell: the light passes through both, so the margin
                # fades away instead of ending in a bright line.
                body += 0.62 * (1.0 - lam) * math.exp(-d / 4.0)
                mound = _ramp(nd, -3.6, 1.0)
                cable = _ramp(_tile(tile1, a / 45.0 + seed, b / 1.5), 1.0, 2.1) * _ramp(d, 0.4, 2.0)
                opd_v = body + 0.22 * fine * cable * lam + 0.038 * fine * grain * lam
                # The nucleus itself is smooth and a little less dense than the mound of
                # organelles heaped around it, with a thin rim and one to three nucleoli.
                opd_v += 0.44 * mound - 0.12 * inside + 0.10 * math.exp(-(nd / 0.35) ** 2) \
                    + 0.09 * mound * (1.0 - inside) * fine * grain
                dens = 0.80 * lam * (1.0 + 0.10 * lump) + 0.55 * mound - 0.10 * _ramp(nd, -1.3, 1.5)
            opd[i, j] = opd_v
            dye[i, j] = q[8] * dens if dens > 0.0 else 0.0


# ── Displacement ─────────────────────────────────────────────────────────────

@njit(nogil=True, cache=True)
def _bspline(g, fx, fy):
    """Cubic B-spline value of periodic grid ``g`` at fractional node position."""
    m = g.shape[0]
    jx, iy = math.floor(fx), math.floor(fy)
    tx, ty = fx - jx, fy - iy
    wx0, wx3 = (1 - tx) ** 3 / 6.0, tx ** 3 / 6.0
    wx1 = (3 * tx ** 3 - 6 * tx ** 2 + 4) / 6.0
    wx2 = 1.0 - wx0 - wx1 - wx3
    wy0, wy3 = (1 - ty) ** 3 / 6.0, ty ** 3 / 6.0
    wy1 = (3 * ty ** 3 - 6 * ty ** 2 + 4) / 6.0
    wy2 = 1.0 - wy0 - wy1 - wy3
    j0, i0 = int(jx) - 1, int(iy) - 1
    out = 0.0
    for k in range(4):
        r = g[(i0 + k) % m]
        wy = wy0 if k == 0 else (wy1 if k == 1 else (wy2 if k == 2 else wy3))
        out += wy * (wx0 * r[j0 % m] + wx1 * r[(j0 + 1) % m] + wx2 * r[(j0 + 2) % m] + wx3 * r[(j0 + 3) % m])
    return out


@njit(nogil=True, cache=True)
def coarse_maps(x0, y0, px, step, world, ux, uy, div, mx, my, md):
    """Where each (coarse) view pixel was in the relaxed layer: ``X = x - u(X)``."""
    m = ux.shape[0]
    per = m / world
    for i in range(mx.shape[0]):
        y = y0 + (i * step + 0.5) * px
        for j in range(mx.shape[1]):
            x = x0 + (j * step + 0.5) * px
            sx, sy = 0.0, 0.0
            for _ in range(4):
                fx, fy = (x - sx) * per - 0.5, (y - sy) * per - 0.5
                sx, sy = _bspline(ux, fx, fy), _bspline(uy, fx, fy)
            mx[i, j] = -sx
            my[i, j] = -sy
            md[i, j] = _bspline(div, (x - sx) * per - 0.5, (y - sy) * per - 0.5)


@njit(nogil=True, cache=True)
def _refine(mx, my, md, step, ox, oy, scale, out_x, out_y, out_d):
    """Bilinear refinement of the coarse maps to full resolution, plus the view offset."""
    h, w = out_x.shape
    inv = 1.0 / step
    row_x = np.empty(mx.shape[1], np.float32)
    row_y = np.empty(mx.shape[1], np.float32)
    row_d = np.empty(mx.shape[1], np.float32)
    for i in range(h):
        k = i // step
        t = (i - k * step) * inv
        for q in range(mx.shape[1]):
            row_x[q] = (mx[k, q] * (1 - t) + mx[k + 1, q] * t) * scale
            row_y[q] = (my[k, q] * (1 - t) + my[k + 1, q] * t) * scale
            row_d[q] = md[k, q] * (1 - t) + md[k + 1, q] * t
        for q in range((w + step - 1) // step):
            ax, bx = row_x[q], (row_x[q + 1] - row_x[q]) * inv
            ay, by = row_y[q], (row_y[q + 1] - row_y[q]) * inv
            ad, bd = row_d[q], (row_d[q + 1] - row_d[q]) * inv
            j0 = q * step
            for r in range(min(step, w - j0)):
                out_x[i, j0 + r] = j0 + r + ox + ax + r * bx
                out_y[i, j0 + r] = i + oy + ay + r * by
                d = ad + r * bd
                out_d[i, j0 + r] = 1.0 - (0.35 if d > 0.35 else (-0.35 if d < -0.35 else d))


def refine_maps(mx, my, md, step, h, w, ox, oy, scale):
    """Full-size ``remap`` coordinates and thickness factor from the coarse maps (um)."""
    out = [np.empty((h, w), np.float32) for _ in range(3)]
    _refine(mx, my, md, step, ox, oy, scale, *out)
    return out


# ── Calcium ─────────────────────────────────────────────────────────────────

@njit(nogil=True, cache=True)
def spread_value(lab, value, out):
    """Per-cell brightness as a map (blurred afterwards, so cells do not tile like glass)."""
    for i in range(lab.shape[0]):
        for j in range(lab.shape[1]):
            out[i, j] = value[lab[i, j]]


@njit(nogil=True, cache=True)
def local_waves(lab, dye, axial, waves, cx, cy, reach, x0, y0, px, world, out):
    """Calcium release inside single leaky cells.

    ``waves`` rows: label, site along the cell (um), age (s), size 0..1, calcium of the cell.
    Small events are sparks that fade where they started; large ones sweep the whole cell.
    A beat arriving in between swallows them.
    """
    h, w = lab.shape
    for k in range(waves.shape[0]):
        lb, site, age, size, ca = waves[k]
        lb = int(lb)
        life = 0.10 + 0.75 * size
        amp = 0.95 * (1.0 - math.exp(-age / 0.05)) * math.exp(-(age / life) ** 2)
        amp *= max(0.0, 1.0 - 2.2 * ca)
        if amp < 0.01:
            continue
        front = 62.0 * age
        for ty in range(-1, 2):
            i0 = max(0, int((cy[k] + ty * world - reach[k] - y0) / px))
            i1 = min(h, int((cy[k] + ty * world + reach[k] - y0) / px) + 1)
            for tx in range(-1, 2):
                j0 = max(0, int((cx[k] + tx * world - reach[k] - x0) / px))
                j1 = min(w, int((cx[k] + tx * world + reach[k] - x0) / px) + 1)
                for i in range(i0, i1):
                    for j in range(j0, j1):
                        if lab[i, j] != lb:
                            continue
                        q = abs(axial[i, j] - site) - front
                        e = math.exp(-(q / 3.6) ** 2) if q > 0.0 else math.exp(q / 11.0)
                        out[i, j] += amp * dye[i, j] * e


# ── Individually moving objects ──────────────────────────────────────────────

_EXP_N = 1024
_EXP = np.exp(-np.linspace(0.0, 8.0, _EXP_N + 2)).astype(np.float32)


@njit(nogil=True, cache=True)
def splat(sprites, wander, gain, t, x0, y0, px, world, ux, uy, psf, focus, dof_blur, jiggle, exp_lut, out):
    """Add oriented Gaussian blobs to ``out``, each displaced, jiggling and defocused.

    ``wander``: per sprite 4 phases and 4 angular frequencies of its confined random walk.
    ``gain`` scales every sprite (e.g. per-sprite brightness).
    """
    h, w = out.shape
    m = ux.shape[0]
    per = m / world
    sx = 1.0 / px
    reach_um = CELL_REACH
    for k in range(sprites.shape[0]):
        s = sprites[k]
        x, y = s[0], s[1]
        rx = x - x0
        ry = y - y0
        rx -= world * math.floor((rx + reach_um) / world)
        ry -= world * math.floor((ry + reach_um) / world)
        big = 2.7 * s[3] + 2.0 + reach_um
        vis_x = rx < w * px + big or rx - world > -big
        vis_y = ry < h * px + big or ry - world > -big
        if not (vis_x and vis_y):
            continue
        if jiggle > 0.0:
            q = wander[k]
            rx += jiggle * (0.10 * math.sin(q[4] * t + q[0]) + 0.34 * math.sin(q[5] * t + q[1]))
            ry += jiggle * (0.10 * math.sin(q[6] * t + q[2]) + 0.34 * math.sin(q[7] * t + q[3]))
        fx, fy = x * per - 0.5, y * per - 0.5
        rx += _bspline(ux, fx, fy)
        ry += _bspline(uy, fx, fy)
        blur = dof_blur * abs(s[2] - focus)
        extra = psf * psf + blur * blur
        va, vb = s[3] * s[3] + extra, s[4] * s[4] + extra
        amp = s[6] * gain[k] * s[3] * s[4] / math.sqrt(va * vb)
        if abs(amp) < 0.004:
            continue
        va *= sx * sx
        vb *= sx * sx
        ct, st = math.cos(s[5]), math.sin(s[5])
        caa = 0.5 * (ct * ct / va + st * st / vb)
        cbb = 0.5 * (st * st / va + ct * ct / vb)
        cab = ct * st * (1.0 / va - 1.0 / vb)
        ex = 2.7 * math.sqrt(ct * ct * va + st * st * vb) + 0.5
        ey = 2.7 * math.sqrt(st * st * va + ct * ct * vb) + 0.5
        for ty in range(2):
            cy = (ry - ty * world) * sx - 0.5
            if cy + ey < 0 or cy - ey > h - 1:
                continue
            for tx in range(2):
                cx = (rx - tx * world) * sx - 0.5
                if cx + ex < 0 or cx - ex > w - 1:
                    continue
                for i in range(max(0, int(math.ceil(cy - ey))), min(h - 1, int(cy + ey)) + 1):
                    dy = i - cy
                    for j in range(max(0, int(math.ceil(cx - ex))), min(w - 1, int(cx + ex)) + 1):
                        dx = j - cx
                        e = caa * dx * dx + cbb * dy * dy + cab * dx * dy
                        if e < 3.65:
                            out[i, j] += amp * (exp_lut[int(e * 128.0)] - 0.026)


# ── Image formation ──────────────────────────────────────────────────────────

_TRIG_N = 4096
_TRIG = np.stack([np.cos(np.arange(_TRIG_N) * 2 * np.pi / _TRIG_N),
                  np.sin(np.arange(_TRIG_N) * 2 * np.pi / _TRIG_N)], axis=1).astype(np.float32)


@njit(nogil=True, cache=True)
def _wavefront(opd, absorb, lut, re, im):
    k = _TRIG_N / 6.283185307179586
    for i in range(opd.shape[0]):
        for j in range(opd.shape[1]):
            p = lut[int(opd[i, j] * k + 40960.5) & (_TRIG_N - 1)]
            t = 1.0 - absorb[i, j]
            re[i, j] = t * p[0]
            im[i, j] = t * p[1]


@njit(nogil=True, cache=True)
def _interfere(re, im, bre, bim, ring, gain, out):
    """|diffracted + ring * (-i) * background|^2, relative to an empty field."""
    norm = gain / (ring * ring)
    for i in range(re.shape[0]):
        for j in range(re.shape[1]):
            sr, si = bre[i, j], bim[i, j]
            a = re[i, j] - sr + ring * si
            b = im[i, j] - si - ring * sr
            out[i, j] = norm * (a * a + b * b)


def _halo_blur(a, sigma):
    """Background wave: wide blur computed at reduced resolution."""
    k = max(1, 1 << int(math.log2(max(sigma, 1.0) / 1.6)))
    h, w = a.shape
    small = cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def phase_contrast(opd, absorb, halo_px, *, ring=0.62, level=118.0):
    """Positive Zernike phase contrast of a phase (rad) and amplitude-loss map."""
    re, im = np.empty_like(opd), np.empty_like(opd)
    _wavefront(opd, absorb, _TRIG, re, im)
    out = np.empty_like(opd)
    _interfere(re, im, _halo_blur(re, halo_px), _halo_blur(im, halo_px), ring, level, out)
    return out
