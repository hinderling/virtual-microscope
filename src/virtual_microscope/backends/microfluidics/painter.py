"""Rasterises cells, red cells and remains into maps of their physical properties.

One pass produces, for the camera field of view: thickness, optical path, nuclei and
internalised dye. All channels are made from these maps, so the cells agree everywhere.
Optical path is given in micrometres of cytoplasm. Bodies that float are kept in patches
of their own, because each of them is out of focus by its own height.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.microfluidics.cells import ATTACHED, AWAY, N_PODS
from virtual_microscope.pipeline.image_utils import make_periodic_tile
from virtual_microscope.pipeline.threading_utils import parallel_ranges

RED_INDEX = 3.0          # haemoglobin: index contrast of a red cell relative to cytoplasm
N_ENDOSOMES = 13         # granules that are endosomes and collect the fluorescent peptide
N_VESICLES = 7           # small ones that travel in the lamella
PATCH_MARGIN_UM = 7.0    # room for the blur of a floating body in its patch


@njit(cache=True, nogil=True)
def _bump(img, cx, cy, rad, amp, power):
    """Add a smooth compact bump ``amp * (1 - r²/rad²)^power``."""
    h, w = img.shape
    k = 1.0 / (rad * rad)
    for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
        dy2 = (j - cy) ** 2
        for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
            q = 1.0 - ((i - cx) ** 2 + dy2) * k
            if q > 0.0:
                img[j, i] += amp * (q * q if power == 2 else q * q * q)


@njit(cache=True, nogil=True)
def _nucleus(f, lobes, sizes, shape, nl, ox, oy, ss, wob):
    """Field of the lobed nucleus: uneven ellipses joined by thin strands."""
    h, w = f.shape
    for q in range(nl):
        a = max(q - 1, 0)
        b = min(q + 1, nl - 1)
        ang = math.atan2(lobes[b, 1] - lobes[a, 1], lobes[b, 0] - lobes[a, 0]) + shape[q, 1]
        ca = math.cos(ang)
        sa = math.sin(ang)
        rx = sizes[q] * math.sqrt(shape[q, 0])
        ry = sizes[q] / math.sqrt(shape[q, 0])
        cx = lobes[q, 0]
        cy = lobes[q, 1]
        rad = 1.55 * rx + 0.8
        for j in range(max(0, int((cy - rad - oy) * ss)), min(h, int((cy + rad - oy) * ss) + 2)):
            y = oy + (j + 0.5) / ss - cy
            for i in range(max(0, int((cx - rad - ox) * ss)), min(w, int((cx + rad - ox) * ss) + 2)):
                x = ox + (i + 0.5) / ss - cx
                # a slow warp keeps the lobes from being ellipses
                u = x + 0.34 * math.sin(1.0 * y + 2.1 * q + wob) + 0.08 * math.sin(2.1 * y - wob)
                v = y + 0.34 * math.sin(0.9 * x + 1.3 * q - 0.8 * wob) + 0.08 * math.sin(1.9 * x + 1.7 * wob)
                e = ((u * ca + v * sa) / rx) ** 2 + ((v * ca - u * sa) / ry) ** 2
                if e < 2.6:
                    g = math.exp(-0.7 * e * e)
                    f[j, i] = max(f[j, i], g) + 0.10 * min(f[j, i], g)
    for q in range(nl - 1):
        ax = lobes[q, 0]
        ay = lobes[q, 1]
        ex = lobes[q + 1, 0] - ax
        ey = lobes[q + 1, 1] - ay
        e2 = ex * ex + ey * ey + 1e-6
        thin = 0.36 * min(sizes[q], sizes[q + 1])
        rad = 1.5 * thin
        x0 = min(ax, ax + ex) - rad
        x1 = max(ax, ax + ex) + rad
        y0 = min(ay, ay + ey) - rad
        y1 = max(ay, ay + ey) + rad
        for j in range(max(0, int((y0 - oy) * ss)), min(h, int((y1 - oy) * ss) + 2)):
            y = oy + (j + 0.5) / ss - ay
            for i in range(max(0, int((x0 - ox) * ss)), min(w, int((x1 - ox) * ss) + 2)):
                x = ox + (i + 0.5) / ss - ax
                t = min(1.0, max(0.0, (x * ex + y * ey) / e2))
                bow = 0.35 * math.sin(math.pi * t) * math.sin(wob + 3.0 * q)
                r2 = (x - t * ex + bow * ey * 0.3) ** 2 + (y - t * ey - bow * ex * 0.3) ** 2
                f[j, i] = max(f[j, i], 0.72 * math.exp(-0.75 * r2 / (thin * thin)))


@njit(cache=True, nogil=True)
def _paint_cell(
    mask, inner, ss, ox, oy, beads, bead_r, bead_h, sheet, lobes, lobe_size, lobe_shape, nl, wob,
    gran_bead, gran_off, gran_r, gran_p, folds, fold_info, vesicles, uptake, flat,
    tile_a, tile_b, tc, ts, tile_dx, tile_dy, churn, thick, phase, nuc, dye,
):
    """Property maps of one cell on a grid of ``ss`` samples per world px."""
    h, w = mask.shape
    tn = tile_a.shape[0]
    body = np.zeros((h, w), np.float32)
    grains = np.zeros((h, w), np.float32)
    ridge = np.zeros((h, w), np.float32)
    # A ball focuses the light, which looks like a much longer optical path
    lens = 1.0 + 1.7 * (1.0 - flat) ** 2
    dye[:] = 0.0
    nuc[:] = 0.0
    for b in range(beads.shape[0]):
        _bump(body, (beads[b, 0] - ox) * ss - 0.5, (beads[b, 1] - oy) * ss - 0.5, bead_r * ss, bead_h, 2)
    _nucleus(nuc, lobes, lobe_size, lobe_shape, nl, ox, oy, ss, wob)
    for g in range(gran_r.shape[0]):
        b = gran_bead[g]
        x = beads[b, 0] + gran_off[g, 0]
        y = beads[b, 1] + gran_off[g, 1]
        z = beads[b, 2] + gran_off[g, 2]
        blur = math.sqrt(gran_r[g] ** 2 + (0.16 * z) ** 2 + (0.32 / ss) ** 2)
        amp = 11.0 * gran_p[g] * gran_r[g] * (gran_r[g] / blur) ** 1.5
        cx = (x - ox) * ss - 0.5
        cy = (y - oy) * ss - 0.5
        _bump(grains, cx, cy, 2.45 * blur * ss, amp, 3)
        if g < N_ENDOSOMES and uptake > 0.01:
            s = 0.28 + 0.5 * gran_r[g] + 0.12 * abs(z)
            _bump(dye, cx, cy, 2.45 * s * ss, uptake * (0.4 + abs(gran_p[g])) * (0.42 / s) ** 1.5, 3)
    pts = folds.shape[1]
    for q in range(folds.shape[0]):
        life = fold_info[q, 1]
        if life <= 0.0:
            continue
        u = fold_info[q, 0] / life
        env = min(1.0, u / 0.25, (1.0 - u) / 0.55)
        env = fold_info[q, 2] * env * env * (3.0 - 2.0 * env)
        for p in range(pts - 1):
            for o in range(3):
                t = o / 3.0
                along = (p + t) / (pts - 1)
                x = (1 - t) * folds[q, p, 0] + t * folds[q, p + 1, 0]
                y = (1 - t) * folds[q, p, 1] + t * folds[q, p + 1, 1]
                a = env * 4.0 * along * (1.0 - along) * (0.75 + 0.25 * math.sin(5.0 * along + 7.0 * life))
                _bump(ridge, (x - ox) * ss - 0.5, (y - oy) * ss - 0.5, (0.72 + 0.35 * u) * ss, 0.95 * a, 3)
    for q in range(vesicles.shape[0]):
        _bump(ridge, (vesicles[q, 0] - ox) * ss - 0.5, (vesicles[q, 1] - oy) * ss - 0.5,
              2.45 * vesicles[q, 2] * ss, flat * vesicles[q, 3], 3)
    # Middle of the cell, from which faint waves of the lamella are arranged
    mx = lobes[:, 0].mean()
    my = lobes[:, 1].mean()
    p1 = 0.3 * wob
    p2 = 1.0 - 0.2 * wob
    c1, s1, c2, s2 = math.cos(p1), math.sin(p1), math.cos(p2), math.sin(p2)
    inv = 1.0 / ss
    for j in range(h):
        y = oy + (j + 0.5) * inv
        for i in range(w):
            m = mask[j, i]
            if m <= 0.0:
                thick[j, i] = 0.0
                phase[j, i] = 0.0
                nuc[j, i] = 0.0
                dye[j, i] = 0.0
                continue
            x = ox + (i + 0.5) * inv
            # Two patterns that turn into each other: the cytoplasm churns
            tx = int((x - tile_dx) * 4.0 + 4096.0) % tn
            ty = int((y - tile_dy) * 4.0 + 4096.0) % tn
            tex = tile_a[ty, tx] * tc + tile_b[ty, tx] * ts
            n = min(1.0, max(0.0, (nuc[j, i] - 0.26) / 0.36))
            n = n * n * (3.0 - 2.0 * n) * m
            e = min(1.0, max(0.0, 2.0 * inner[j, i] - 1.0))
            # The body rises steeply from the thin lamella
            up = min(1.0, max(0.0, (body[j, i] - 0.25) / 1.7))
            bulk = body[j, i] * up * up * (3.0 - 2.0 * up) * (0.25 + 0.75 * e)
            solid = min(1.0, bulk / 1.6)
            wave = 0.0
            if solid < 0.7:
                # Shallow ruffles run back from the rim; their arcs are bent and broken up
                dx = x - mx
                dy = y - my
                r = math.sqrt(dx * dx + dy * dy) + 1e-3
                co = dx / r
                si = dy / r
                bent = 1.6 * (si * c1 + co * s1) + 1.2 * (2.0 * si * co * c2 + (co * co - si * si) * s2)
                wave = math.sin(3.1 * r + bent + 0.8 * tex + 0.55 * churn)
                wave *= (1.0 - solid / 0.7) * max(0.0, 0.45 + 0.55 * tile_b[ty, tx] + 0.4 * (co * c2 + si * s2))
            hh = sheet * (1.0 + 0.24 * tex + 0.34 * wave) + bulk
            thick[j, i] = m * hh
            g = 2.6 * math.tanh(grains[j, i] / 2.6)
            phase[j, i] = m * lens * (hh * (1.0 - 0.16 * n) + 0.10 * tex * solid + ridge[j, i]
                               + g * solid * (0.35 + 0.65 * e) * (1.0 - 0.62 * n))
            nuc[j, i] = n * (0.66 + 0.34 * min(1.0, nuc[j, i])) * (1.0 + 0.20 * tile_a[ty, tx])
            dye[j, i] *= m * (0.4 + 0.6 * e)


@njit(cache=True, nogil=True)
def _red_cell(phase, thick, cx, cy, dx, dy, r, tilt, axis, dimple, crumple, spikes, ss, sub):
    """Projected thickness of a biconcave disc, tilted about the axis across ``axis``."""
    h, w = phase.shape
    c = abs(math.cos(tilt))
    s2 = 1.0 - c * c
    a = r * math.sqrt(c * c + 0.10 * s2)
    ca = math.cos(axis)
    sa = math.sin(axis)
    # Profile after Evans & Fung (µm); seen from the side the dimple disappears
    c0 = (0.7 + 1.5 * (1.0 - dimple)) * (1.0 - s2) + 2.4 * s2
    c1 = 7.83 - 2.9 * (c0 - 0.81)
    c2 = -4.39 + 1.1 * (c0 - 0.81)
    top = r / 3.9 * r / a
    # No two are alike: the dimple sits off centre, the outline is more or less oval
    lop = 0.34 * math.sin(23.0 * dimple)
    oval = 0.10 + 0.08 * math.sin(41.0 * dimple)
    steps = max(1, int(math.sqrt(dx * dx + dy * dy) / 0.7) + 1)
    rad = 1.12 * r * ss + 1.5
    for q in range(steps):
        t = (q + 0.5) / steps - 0.5
        px = cx + t * dx * ss
        py = cy + t * dy * ss
        for j in range(max(0, int(py - rad)), min(h, int(py + rad) + 2)):
            for i in range(max(0, int(px - rad)), min(w, int(px + rad) + 2)):
                acc = 0.0
                for u in range(sub):
                    for v in range(sub):
                        x = (i - px + (u + 0.5) / sub - 0.5) / ss
                        y = (j - py + (v + 0.5) / sub - 0.5) / ss
                        xa = (x * ca + y * sa) / a
                        yr = (y * ca - x * sa) / r
                        e = xa * xa + yr * yr
                        f = min(1.0, (xa - lop) ** 2 + yr * yr)
                        # out of round, and the crenated ones have a scalloped rim
                        g = math.atan2(y, x) - axis
                        e *= 1.0 + oval * math.cos(2.0 * g + 9.0 * dimple) + crumple * math.cos(spikes * g + dimple)
                        if e < 1.0:
                            acc += math.sqrt(1.0 - e) * (c0 + f * (c1 + f * c2))
                acc *= top / (sub * sub * steps)
                thick[j, i] += acc
                phase[j, i] += RED_INDEX * acc


@njit(cache=True, nogil=True)
def _caps(phase, thick, blebs, sx, sy, x0, y0, scale, index):
    """Blebs: small spheres of cytoplasm, seen from above."""
    h, w = phase.shape
    for b in range(blebs.shape[0]):
        r = blebs[b, 2]
        k = 0.4 + 0.12 * b
        cx = (blebs[b, 0] + k * sx - x0) * scale - 0.5
        cy = (blebs[b, 1] + k * sy - y0) * scale - 0.5
        rad = r * scale + 1.0
        for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
            for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
                e = r * r - ((i - cx) ** 2 + (j - cy) ** 2) / (scale * scale)
                if e > 0.0:
                    t = 2.0 * math.sqrt(e) * blebs[b, 3]
                    thick[j, i] += t
                    phase[j, i] += index * t


@njit(cache=True, nogil=True)
def _strands(phase, strands, width, x0, y0, scale):
    """Strands of debris on the wall: strings of uneven lumps, thinner towards the tip."""
    pts = strands.shape[1]
    for k in range(strands.shape[0]):
        for p in range(pts - 1):
            dx = strands[k, p + 1, 0] - strands[k, p, 0]
            dy = strands[k, p + 1, 1] - strands[k, p, 1]
            steps = int(math.sqrt(dx * dx + dy * dy) / (0.35 * width[k])) + 1
            for o in range(steps):
                t = o / steps
                s = (p + t) / (pts - 1)
                lump = 1.0 + 0.45 * math.sin(17.0 * s + 5.0 * k) + 0.35 * math.sin(39.0 * s + 9.0 * k)
                r = max(width[k] * (1.25 - 0.6 * s) * (0.75 + 0.35 * lump), 0.9 / scale)
                _bump(phase, (strands[k, p, 0] + t * dx - x0) * scale - 0.5,
                      (strands[k, p, 1] + t * dy - y0) * scale - 0.5, r * scale,
                      0.95 * max(0.15, lump) * (1.1 - 0.5 * s) * width[k] / r, 3)


@njit(cache=True, nogil=True)
def _leftovers(phase, fibres, riders, n_pod, nodes_x, nodes_y, litter, x0, y0, scale):
    """Retraction fibres from the anchor on the glass to the cell, and snapped remnants."""
    h, w = phase.shape
    m = nodes_x.shape[1]
    wide = max(0.62, 1.1 / scale)
    weak = 0.62 / wide
    for i in range(fibres.shape[0]):
        for q in range(fibres.shape[1]):
            f = fibres[i, q]
            if f[3] <= 0.0:
                continue
            u = riders[i, n_pod + q] % m
            k = min(int(u), m - 1)
            k1 = (k + 1) % m
            ex = nodes_x[i, k] + (u - k) * (nodes_x[i, k1] - nodes_x[i, k])
            ey = nodes_y[i, k] + (u - k) * (nodes_y[i, k1] - nodes_y[i, k])
            dx = ex - f[0]
            dy = ey - f[1]
            d = math.sqrt(dx * dx + dy * dy)
            x = (f[0] - x0) * scale
            y = (f[1] - y0) * scale
            if x < -60 * scale or x > w + 60 * scale or y < -60 * scale or y > h + 60 * scale:
                continue
            amp = f[4] * min(1.0, f[2] / 1.5) * min(1.0, d / 1.2)
            steps = int(d / (0.35 * wide)) + 1
            for p in range(steps):
                t = p / steps
                a = 0.62 * weak * amp * (0.8 + 0.4 * math.sin(2.3 * p * 0.35 * wide + 5.0 * f[3]))
                _bump(phase, (f[0] + t * dx - x0) * scale - 0.5, (f[1] + t * dy - y0) * scale - 0.5,
                      wide * scale, a, 3)
            _bump(phase, x - 0.5, y - 0.5, 1.5 * wide * scale, 1.4 * weak * amp, 3)
    for k in range(litter.shape[0]):
        life = litter[k, 3]
        if life <= 0.0:
            continue
        env = min(1.0, (litter[k, 2] + 0.2) / 0.8, (life - litter[k, 2]) / 12.0)
        r = 2.45 * litter[k, 4] + 0.4 / scale
        _bump(phase, (litter[k, 0] - x0) * scale - 0.5, (litter[k, 1] - y0) * scale - 0.5,
              r * scale, 2.4 * env * (2.45 * litter[k, 4] / r) ** 2, 3)


class CellPainter:
    """Turns the state of the population into maps of the field of view."""

    def __init__(self, seed):
        self._tiles = []
        for k in (1, 2):
            a = make_periodic_tile(256, 2.4, seed=seed + k).astype(np.float64)
            self._tiles.append((a - a.mean()) / a.std())

    def paint(self, cells, particles, time, t_open, x0, y0, scale, out_h, out_w):
        shape = (out_h, out_w)
        maps = {k: np.zeros(shape, np.float32) for k in ("thick", "phase", "nuc", "dye")}
        maps["aloft"] = []
        s = cells.state
        # Outlines are drawn on a finer grid than the camera has at low magnification, so
        # that cells of a few pixels still move and deform smoothly
        n_ss = max(1, int(round((3.0 if scale < 1.5 else 4.0) / scale)))
        boxes = []
        for i in range(cells.n):
            if s.status[i] == AWAY:
                continue
            px, py = s.nodes_x[i], s.nodes_y[i]
            c0 = int(math.floor((px.min() - 2.0 - x0) * scale))
            r0 = int(math.floor((py.min() - 2.0 - y0) * scale))
            c1 = int(math.ceil((px.max() + 2.0 - x0) * scale))
            r1 = int(math.ceil((py.max() + 2.0 - y0) * scale))
            if c1 > 0 and r1 > 0 and c0 < out_w and r0 < out_h:
                boxes.append((i, c0, r0, c1, r1))
        done = [None] * len(boxes)

        def work(start, end):
            for k in range(start, end):
                done[k] = self._paint_one(cells, time, boxes[k], x0, y0, scale, n_ss)

        parallel_ranges(len(boxes), work, min_per_worker=3)
        names = ("thick", "phase", "nuc", "dye")
        for (i, c0, r0, c1, r1), layers in zip(boxes, done):
            target, a, b = maps, r0, c0
            if s.status[i] != ATTACHED and s.height[i] > 0.3:
                target = self._patch(maps, c0, r0, c1, r1, scale, s.height[i])
                a, b = r0 - target["row"], c0 - target["col"]
            h, w = target["thick"].shape
            a0, a1, b0, b1 = max(0, a), min(h, a + r1 - r0), max(0, b), min(w, b + c1 - c0)
            for name, arr in zip(names, layers):
                target[name][a0:a1, b0:b1] += arr[a0 - a:a1 - a, b0 - b:b1 - b]

        self._paint_reds(maps, particles, t_open, x0, y0, scale)
        for heap, (sx, sy) in zip(particles.remains, particles.sway):
            _caps(maps["phase"], maps["thick"], heap["blebs"], sx, sy, x0, y0, scale, 3.4)
            for x, y, r, v in heap["chromatin"]:
                _bump(maps["nuc"], (x + 0.5 * sx - x0) * scale - 0.5, (y + 0.5 * sy - y0) * scale - 0.5,
                      1.5 * r * scale + 0.5, 1.25 * v, 2)
        _strands(maps["phase"], particles.strands, particles.strand_width, x0, y0, scale)
        _leftovers(maps["phase"], s.fibres, s.riders, N_PODS, s.nodes_x, s.nodes_y, s.litter,
                   x0, y0, scale)
        return maps

    @staticmethod
    def _patch(maps, c0, r0, c1, r1, scale, height):
        pad = int(math.ceil(PATCH_MARGIN_UM * scale))
        size = (r1 - r0 + 2 * pad, c1 - c0 + 2 * pad)
        patch = {k: np.zeros(size, np.float32) for k in ("thick", "phase", "nuc", "dye")}
        patch.update(row=r0 - pad, col=c0 - pad, height=float(height))
        maps["aloft"].append(patch)
        return patch

    def _paint_reds(self, maps, p, t_open, x0, y0, scale):
        out_h, out_w = maps["thick"].shape
        sub = 3 if scale < 1.5 else (2 if scale < 3.0 else 1)
        for k in p.red_present():
            r = p.red_r[k]
            x, y = (p.red_x[k] - x0) * scale - 0.5, (p.red_y[k] - y0) * scale - 0.5
            dx, dy = p.red_v[k] * t_open
            m = (r + 1.0) * scale + 0.5 * math.hypot(dx, dy) * scale
            if not (-m < x < out_w + m and -m < y < out_h + m):
                continue
            target = maps
            if p.red_z[k] > 0.3:
                target = self._patch(maps, int(x - m), int(y - m), int(x + m) + 1, int(y + m) + 1,
                                     scale, p.red_z[k])
                x, y = x - target["col"], y - target["row"]
            _red_cell(target["phase"], target["thick"], x, y, dx, dy, r, p.red_tilt[k], p.red_axis[k],
                      p.red_dimple[k], p.red_crumple[k], p.red_spikes[k], scale, sub)

    def _paint_one(self, cells, time, box, x0, y0, scale, n_ss):
        i, c0, r0, c1, r1 = box
        s = cells.state
        ss = scale * n_ss
        w, h = (c1 - c0) * n_ss, (r1 - r0) * n_ss
        ox, oy = x0 + c0 / scale, y0 + r0 / scale
        poly = np.stack([(s.nodes_x[i] - ox) * ss - 0.5, (s.nodes_y[i] - oy) * ss - 0.5], 1)
        raw = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raw, [np.rint(poly * 16.0).astype(np.int32)], 255, cv2.LINE_AA, 4)
        mask = raw.astype(np.float32) * np.float32(1.0 / 255.0)
        inner = cv2.GaussianBlur(mask, (0, 0), 0.75 * ss)
        thick, phase, nuc, dye = (np.empty((h, w), np.float32) for _ in range(4))
        nl = int(s.n_lobes[i])
        churn = 0.45 * time + 2.4 * i
        bead_r = 0.45 * s.equiv_r[i]
        bead_h = 3.0 * cells.volume[i] / (s.beads.shape[1] * math.pi * bead_r**2)
        flat = float(s.spread[i])
        # A few small vesicles travel in the thin lamella between body and rim
        q = np.arange(N_VESICLES)
        k = (q * 0.618 + 0.31 * i) % 1.0 * poly.shape[0]
        k = k.astype(np.int64)
        out = 0.66 + 0.15 * np.sin(0.11 * time + 2.4 * q + i)
        mid = s.lobes[i, :nl, :2].mean(axis=0)
        size = cells.granule_size[i, :N_VESICLES].clip(0.16, 0.34)
        vesicles = np.stack([mid[0] + out * (s.nodes_x[i, k] - mid[0]), mid[1] + out * (s.nodes_y[i, k] - mid[1]),
                             size, np.where(q % 3 == 0, -0.55, 1.15) * size / 0.26], 1)
        _paint_cell(
            mask, inner, ss, ox, oy, s.beads[i], bead_r, bead_h, 0.78 * flat + 0.2, s.lobes[i, :nl],
            cells.lobe_size[i], cells.lobe_shape[i], nl, 0.35 * time + 1.7 * i,
            s.gran_bead[i], s.gran_off[i], cells.granule_size[i], cells.granule_phase[i],
            s.folds[i], s.fold_info[i], vesicles, float(s.dye[i]), flat, *self._tiles, math.cos(churn),
            math.sin(churn), s.lobes[i, 0, 0] + 13.7 * i, s.lobes[i, 0, 1] + 5.3 * i, churn,
            thick, phase, nuc, dye,
        )
        nuc *= np.float32(cells.nuc_brightness[i])
        layers = (thick, phase, nuc, dye)
        if n_ss == 1:
            return layers
        size = (c1 - c0, r1 - r0)
        return tuple(cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in layers)
