"""Image formation for the microfluidic chemotaxis chip.

One pass over the cells produces maps of their physical properties in the camera field
of view: thickness, optical phase, nuclei, granules. All channels, and the modular
optics path, are made from these same maps, so the cells agree everywhere.

Phase contrast is computed as in the instrument. The light behind the specimen is a
complex wave ``exp(i*phase)``. Its slowly varying part passes through the phase ring,
which dims it and delays it by a quarter wave; the rest is diffracted light and passes
beside the ring. Interference of both gives dark thin cells, the bright halo, the
shade-off in thick bodies and the bright glare of rounded cells without drawing any
of them.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.microfluidics import chip as chip_mod
from virtual_microscope.backends.microfluidics.particles import AGGREGATE, DEAD_CELL
from virtual_microscope.pipeline.image_utils import fast_blur, make_periodic_tile
from virtual_microscope.pipeline.threading_utils import parallel_ranges

# Radians of phase per µm of cytoplasm (index 1.3505 in medium of 1.337, 550 nm)
PHASE_PER_UM = 2.0 * math.pi * 0.0135 / 0.55
EDGE_UM = 0.95                   # thickness of the thin sheet at the cell margin
HALO_UM = {10: 6.0, 20: 5.0, 40: 3.8, 100: 2.6}  # reach of the phase halo
RING_AMPLITUDE = 1.25            # transmission of the phase ring
PHASE_GAIN = 0.95                # loss of contrast by finite ring width and stray light

PDMS_LEVEL, LUMEN_LEVEL = 118.0, 134.0
DYE_LEVEL = 158.0                # full-depth channel at C = 1, 50 ms
DAPI_LEVEL = 172.0
STREAK_S = 0.20                  # simulated seconds of drift during a 50 ms exposure


# ── Cells ─────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _cell_layers(
    mask, dist, ss, ox, oy, height, body_r, tile_a, tile_b, tc, ts, tile_dx, tile_dy,
    px, py, push, lobes, lobe_r, gran, gran_r, gran_p,
    thick, phase, nuc, chrom,
):
    """Fill the property maps of one cell on a grid of ``ss`` samples per world px."""
    h, w = mask.shape
    tn = tile_a.shape[0]
    inv = 1.0 / ss
    nl = lobes.shape[0]
    reach = 0.62 * body_r
    for j in range(h):
        y = oy + (j + 0.5) * inv
        for i in range(w):
            m = mask[j, i]
            if m <= 0.0:
                thick[j, i] = 0.0
                phase[j, i] = 0.0
                nuc[j, i] = 0.0
                chrom[j, i] = 0.0
                continue
            x = ox + (i + 0.5) * inv
            t = min(1.0, dist[j, i] * inv / reach)
            dome = t * t * (3.0 - 2.0 * t)
            dome = 0.45 * t + 0.55 * dome
            # The cell is thickest over its nucleus; pseudopods and tail are flat
            dn = 1e18
            for q in range(nl):
                dn = min(dn, (x - lobes[q, 0]) ** 2 + (y - lobes[q, 1]) ** 2)
            dn /= 0.75 * body_r * body_r
            dome *= 0.22 + 0.78 / (1.0 + dn * (1.0 + dn * (0.5 + dn / 6.0)))
            hh = EDGE_UM + (height - EDGE_UM) * dome
            # Texture of the endoplasm; two patterns turn into each other as it churns
            tx = int((x - tile_dx) * 4.0 + 4096.0) % tn
            ty = int((y - tile_dy) * 4.0 + 4096.0) % tn
            a = tile_a[ty, tx]
            b = tile_b[ty, tx]
            tex = a * tc + b * ts
            # Nucleus: lobes joined by thin bridges
            # A slow warp keeps the lobes from being discs.
            f = 0.0
            xs = x - lobes[0, 0]
            ys = y - lobes[0, 1]
            u0 = x + 0.36 * math.sin(0.85 * ys + 1.9 * lobe_r[0] + 0.8 * ts) + 0.2 * math.sin(1.5 * xs + 2.0 * tc)
            v0 = y + 0.36 * math.sin(0.80 * xs + 3.1 * lobe_r[0] - 0.7 * tc) + 0.2 * math.sin(1.4 * ys + 2.0 * ts)
            for q in range(nl if dn < 1.4 else 0):
                r2 = ((u0 - lobes[q, 0]) ** 2 + (v0 - lobes[q, 1]) ** 2) / (lobe_r[q] * lobe_r[q])
                if r2 < 2.6:
                    g = math.exp(-0.7 * r2 * r2)
                    f = max(f, g) + 0.22 * min(f, g)
                if q + 1 < nl:
                    ex = lobes[q + 1, 0] - lobes[q, 0]
                    ey = lobes[q + 1, 1] - lobes[q, 1]
                    u = ((u0 - lobes[q, 0]) * ex + (v0 - lobes[q, 1]) * ey) / (ex * ex + ey * ey + 1e-6)
                    u = min(1.0, max(0.0, u))
                    r2 = (u0 - lobes[q, 0] - u * ex) ** 2 + (v0 - lobes[q, 1] - u * ey) ** 2
                    r2 /= 0.34 * lobe_r[q] * lobe_r[q]
                    if r2 < 1.4:  # beyond this the bridge is below the visible threshold
                        f = max(f, 0.75 * math.exp(-0.75 * r2))
            n = min(1.0, max(0.0, (f - 0.28) / 0.34))
            n = n * n * (3.0 - 2.0 * n) * m
            thick[j, i] = hh * m
            phase[j, i] = m * (hh * (1.0 + 0.10 * tex * dome * (1.0 - 0.6 * n)))
            nuc[j, i] = n * (0.72 + 0.28 * min(1.0, f))
            chrom[j, i] = a

    # Granules and vesicles. Where many pile up their effect saturates.
    grains = np.zeros((h, w), np.float32)
    for g in range(gran.shape[0]):
        blur = math.sqrt(gran_r[g] ** 2 + (0.30 * gran[g, 2]) ** 2 + (0.35 * inv) ** 2)
        amp = 4.6 * gran_p[g] * gran_r[g] * (gran_r[g] / blur) ** 1.4
        cx = (gran[g, 0] - ox) * ss - 0.5
        cy = (gran[g, 1] - oy) * ss - 0.5
        rad = 2.6 * blur * ss
        k = -0.5 / (blur * ss) ** 2
        for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
            for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
                if mask[j, i] > 0.0:
                    grains[j, i] += amp * math.exp(k * ((i - cx) ** 2 + (j - cy) ** 2))
    for j in range(h):
        for i in range(w):
            if grains[j, i] != 0.0:
                phase[j, i] += mask[j, i] * 2.4 * math.tanh(grains[j, i] / 2.4)

    # Ruffled, actin-dense margin of the pushing pseudopods
    for q in range(px.shape[0]):
        if push[q] < 0.06:
            continue
        cx = (px[q] - ox) * ss - 0.5
        cy = (py[q] - oy) * ss - 0.5
        sg = 0.75 * ss
        rad = 2.4 * sg
        for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
            for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
                if mask[j, i] > 0.0:
                    e = math.exp(-0.5 * ((i - cx) ** 2 + (j - cy) ** 2) / (sg * sg))
                    phase[j, i] += mask[j, i] * 0.75 * push[q] * e


class CellPainter:
    """Rasterises the cell population into property maps of the field of view."""

    def __init__(self, seed):
        self._tile_a = make_periodic_tile(256, 2.4, seed=seed + 1)
        self._tile_b = make_periodic_tile(256, 2.4, seed=seed + 2)
        for t in ("_tile_a", "_tile_b"):
            a = getattr(self, t).astype(np.float64)
            setattr(self, t, (a - a.mean()) / a.std())

    def paint(self, cells, time, x0, y0, scale, out_h, out_w):
        shape = (out_h, out_w)
        maps = {k: np.zeros(shape, np.float32) for k in ("thick", "phase", "nuc")}
        # Outlines are drawn on a finer grid than the camera has at low magnification, so
        # that cells of a few pixels still move and deform smoothly
        n_ss = max(1, int(round((3.0 if scale < 1.5 else 4.0) / scale)))
        heights = cells.heights()
        boxes = []
        for i in range(cells.n):
            px, py = cells.nodes_x[i], cells.nodes_y[i]
            c0 = int(math.floor((px.min() - 2.0 - x0) * scale))
            r0 = int(math.floor((py.min() - 2.0 - y0) * scale))
            c1 = int(math.ceil((px.max() + 2.0 - x0) * scale))
            r1 = int(math.ceil((py.max() + 2.0 - y0) * scale))
            if c1 > 0 and r1 > 0 and c0 < out_w and r0 < out_h:
                boxes.append((i, c0, r0, c1, r1))
        done = [None] * len(boxes)

        def work(start, end):
            for k in range(start, end):
                done[k] = self._paint_one(cells, time, heights, boxes[k], x0, y0, scale, n_ss)

        parallel_ranges(len(boxes), work, min_per_worker=3)
        for (_, c0, r0, c1, r1), layers in zip(boxes, done):
            a0, a1 = max(0, r0), min(out_h, r1)
            b0, b1 = max(0, c0), min(out_w, c1)
            for name, arr in zip(("thick", "phase", "nuc"), layers):
                maps[name][a0:a1, b0:b1] += arr[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        return maps

    def _paint_one(self, cells, time, heights, box, x0, y0, scale, n_ss):
        i, c0, r0, c1, r1 = box
        ss = scale * n_ss
        px, py = cells.nodes_x[i], cells.nodes_y[i]
        w, h = (c1 - c0) * n_ss, (r1 - r0) * n_ss
        ox, oy = x0 + c0 / scale, y0 + r0 / scale
        poly = np.stack([(px - ox) * ss - 0.5, (py - oy) * ss - 0.5], 1)
        raw = np.zeros((h, w), np.uint8)
        cv2.fillPoly(raw, [np.rint(poly * 16.0).astype(np.int32)], 255, cv2.LINE_AA, 4)
        dist = cv2.distanceTransform((raw > 127).astype(np.uint8), cv2.DIST_L2, 5)
        dist = cv2.GaussianBlur(dist, (0, 0), 0.45 * ss)
        mask = raw.astype(np.float32) * np.float32(1.0 / 255.0)
        thick, phase, nuc, chrom = (np.empty((h, w), np.float32) for _ in range(4))
        nl = int(cells.n_lobes[i])
        churn = 0.55 * time + 2.4 * i
        _cell_layers(
            mask, dist, ss, ox, oy, float(heights[i]), float(cells.equiv_radius[i]),
            self._tile_a, self._tile_b, math.cos(churn), math.sin(churn),
            cells.lobes[i, 0, 0] + 13.7 * i, cells.lobes[i, 0, 1] + 5.3 * i,
            px, py, cells.push_profile(i), cells.lobes[i, :nl], cells.lobe_size[i, :nl],
            cells.granules[i], cells.granule_size[i], cells.granule_phase[i],
            thick, phase, nuc, chrom,
        )
        nuc *= (1.0 + 0.16 * chrom) * np.float32(cells.nuc_brightness[i])
        if n_ss == 1:
            return thick, phase, nuc
        size = (c1 - c0, r1 - r0)
        return tuple(cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (thick, phase, nuc))


# ── Drifting particles ────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _streak(img, cx, cy, dx, dy, r, spread, ring, amp, refractile, tilt):
    """A particle that moves by (dx, dy) during the exposure."""
    h, w = img.shape
    ln = math.sqrt(dx * dx + dy * dy)
    fine = 0.6 * spread if ring <= 0.0 else 0.35 * min(spread, math.sqrt(ring))
    n = min(60, max(1, int(ln / (fine + 0.2)) + 1))
    rad = 3.6 * spread + 2.0
    for q in range(n):
        u = (q + 0.5) / n - 0.5
        x = cx + u * dx
        y = cy + u * dy
        for j in range(max(0, int(y - rad)), min(h, int(y + rad) + 2)):
            for i in range(max(0, int(x - rad)), min(w, int(x + rad) + 2)):
                d = math.sqrt((i - x) ** 2 + (j - y) ** 2)
                if refractile:
                    # A rounded dead cell acts as a small lens. It is never a perfect sphere.
                    a = math.atan2(j - y, i - x) - tilt
                    d *= 1.0 + 0.07 * math.cos(2.0 * a) + 0.05 * math.sin(3.0 * a + tilt)
                    v = (0.62 + 0.25 * math.cos(a)) * math.exp(-((d / (0.72 * r)) ** 4))
                    v -= 0.85 * math.exp(-0.5 * ((d - r) / (0.17 * r + 0.4 * (spread - r))) ** 2)
                    v += 0.42 * math.exp(-0.5 * ((d - 1.42 * r) / (0.22 * r + 0.4 * (spread - r))) ** 2)
                elif ring > 0.0:
                    v = -math.cos(d * d / ring) * math.exp(-0.5 * (d / spread) ** 2 - 0.09 * d * d / ring)
                else:
                    v = (-math.exp(-0.5 * (d / spread) ** 2)
                         + 0.45 * math.exp(-0.5 * ((d - 2.0 * spread) / (0.6 * spread)) ** 2))
                img[j, i] += amp * v / n


def paint_particles(sim, x0, y0, scale, shape, focus, objective, exposure, channel):
    """Contrast (phase), share of DAPI signal, or displaced dye of the drifting debris."""
    p = sim.particles
    out = np.zeros(shape, np.float32)
    cone = chip_mod.CONE.get(int(objective), 0.055)
    t_open = STREAK_S * float(exposure) / 50.0
    for k in p.present():
        dead = p.kind[k] == DEAD_CELL
        if channel != "phase" and not dead:
            continue
        cx, cy = (p.x[k] - x0) * scale - 0.5, (p.y[k] - y0) * scale - 0.5
        prof = 6.0 * p.z[k] * (1.0 - p.z[k])
        u, v = sim.sample_velocity(p.x[k], p.y[k])
        dx, dy = u * prof * t_open * scale, v * prof * t_open * scale
        off = abs(p.z[k] * chip_mod.CHANNEL_DEPTH_UM - focus)
        r = float(p.radius[k])
        w = math.hypot(r, cone * off)
        m = 4.0 * w * scale + 0.5 * math.hypot(dx, dy) + 4.0
        if not (-m < cx < shape[1] + m and -m < cy < shape[0] + m):
            continue
        if channel == "phase":
            amp = 0.55 if dead else (0.34 if p.kind[k] == AGGREGATE else 0.42) * p.strength[k] * (r / w)
            ring = 0.10 * off * scale * scale if (cone * off > 1.1 * r and not dead) else 0.0
            _streak(out, cx, cy, dx, dy, r * scale, w * scale, ring, amp, dead, p.spin[k])
        else:
            size = (0.55 if channel == "dapi" else 0.85) * r
            _streak(out, cx, cy, dx, dy, size * scale, math.hypot(size, cone * off) * scale, 0.0,
                    -1.0, False, 0.0)
    if channel != "phase":
        np.maximum(out, 0.0, out=out)
    return out


# ── Optics ────────────────────────────────────────────────────────────────────


def _wide_blur(a, sigma):
    """Gaussian blur; wide kernels are applied to a reduced image."""
    f = 4 if sigma >= 9.0 else (2 if sigma >= 4.0 else 1)
    if f == 1:
        return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    h, w = a.shape
    small = cv2.resize(a, (w // f, h // f), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@njit(cache=True, nogil=True)
def _interfere(c, s, cl, sl, t, gain, out):
    for j in range(c.shape[0]):
        for i in range(c.shape[1]):
            re = c[j, i] - cl[j, i] + t * sl[j, i]
            im = s[j, i] - sl[j, i] - t * cl[j, i]
            out[j, i] = 1.0 + gain * ((re * re + im * im) / (t * t) - 1.0)


def phase_contrast(phase, scale, objective, dz):
    """Brightness of a phase object relative to the empty field, Zernike positive."""
    c, s = cv2.polarToCart(None, phase)
    cone = chip_mod.CONE.get(int(objective), 0.055)
    psf = math.hypot(max(0.50, 0.17 * scale), 0.8 * cone * dz * scale)
    c = cv2.GaussianBlur(c, (0, 0), psf)
    s = cv2.GaussianBlur(s, (0, 0), psf)
    if abs(dz) > 0.5:
        # Free propagation of the wave from the specimen to the focal plane
        k = float(np.clip(0.033 * dz * scale * scale, -0.9 * psf * psf, 0.9 * psf * psf))
        lc, ls = cv2.Laplacian(c, cv2.CV_32F), cv2.Laplacian(s, cv2.CV_32F)
        c, s = c - k * ls, s + k * lc
    halo = HALO_UM.get(int(objective), 5.0) * scale
    out = np.empty_like(phase)
    _interfere(c, s, _wide_blur(c, halo), _wide_blur(s, halo), RING_AMPLITUDE, PHASE_GAIN, out)
    return out


_LIGHT_CACHE: dict = {}


def illumination(shape, kind):
    """Lamp profile. It belongs to the microscope, so it does not move with the chip."""
    key = (shape, kind)
    if key not in _LIGHT_CACHE:
        h, w = shape
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        x, y = x / w - 0.5, y / h - 0.5
        if kind == "lamp":      # Koehler light, condenser slightly off centre
            f = 1.0 - 0.34 * ((x - 0.07) ** 2 + 1.1 * (y + 0.05) ** 2) + 0.05 * x - 0.03 * y
        else:                   # epi light guide, brighter towards one side
            f = np.exp(-0.95 * ((x + 0.09) ** 2 + 1.15 * (y - 0.06) ** 2))
        _LIGHT_CACHE[key] = (f / f.max()).astype(np.float32)
    return _LIGHT_CACHE[key]


def render_phase(sim, x0, y0, fov, shape, scale):
    dz = float(sim.focal_plane) - float(sim.tissue_z)
    chip = sim._chip_view(dz)
    maps = sim._cell_maps()
    img = PDMS_LEVEL + (LUMEN_LEVEL - PDMS_LEVEL) * chip["lumen"]
    # The focus on the cells lies about 2 µm above the glass
    drift = paint_particles(sim, x0, y0, scale, shape, dz + 2.0, sim.current_objectiv,
                            sim._current_exposure, "phase")
    img *= 1.0 + chip["contrast"] + fast_blur(drift, 0.5)
    img *= phase_contrast(maps["phase"] * np.float32(PHASE_PER_UM), scale, sim.current_objectiv, dz)
    img *= illumination(shape, "lamp")
    # The camera curve bends before white, so halos keep their shape
    knee = np.float32(188.0)
    over = np.maximum(img - knee, 0.0)
    return np.where(img > knee, knee + 62.0 * (1.0 - np.exp(-over / 62.0)), np.maximum(img, 3.0))


def render_dapi(sim, x0, y0, fov, shape, scale, focus_blur=True):
    dz = float(sim.focal_plane) - float(sim.tissue_z) if focus_blur else 0.0
    chip = sim._chip_view(dz)
    maps = sim._cell_maps()
    dead = paint_particles(sim, x0, y0, scale, shape, dz + 2.0, sim.current_objectiv,
                           sim._current_exposure, "dapi")
    signal = DAPI_LEVEL * maps["nuc"] + 150.0 * np.minimum(dead, 1.5) + 0.35 * maps["thick"]
    sharp = cv2.GaussianBlur(signal, (0, 0), math.hypot(0.55, 0.24 * scale))
    out = 0.90 * sharp + 0.10 * _wide_blur(signal, 3.6 * scale)
    out = sim._focus_blur(out, dz)
    out += 26.0 * chip["glow"] + 1.6 + 0.7 * chip["film"]
    return out * illumination(shape, "epi")


def render_dye(sim, x0, y0, fov, shape, scale, focus_blur=True):
    dz = float(sim.focal_plane) - float(sim.tissue_z) if focus_blur else 0.0
    h, w = shape
    chip = sim._chip_view(dz)
    maps = sim._cell_maps()
    conc, bound = sim._dye_maps()
    m = np.array([[fov / w / sim.pde.dx, 0.0, (x0 + 0.5 * fov / w) / sim.pde.dx - 0.5],
                  [0.0, fov / h / sim.pde.dx, (y0 + 0.5 * fov / h) / sim.pde.dx - 0.5]])
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    c = cv2.warpAffine(conc, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    b = cv2.warpAffine(bound, m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    np.clip(c, 0.0, 1.0, out=c)
    # Cells and debris displace dye over their own height
    solid = maps["thick"] / np.float32(chip_mod.CHANNEL_DEPTH_UM)
    dead = paint_particles(sim, x0, y0, scale, shape, dz + 2.0, sim.current_objectiv,
                           sim._current_exposure, "dye")
    column = c * chip["depth"] * np.maximum(1.0 - 1.1 * solid - 0.32 * np.minimum(dead, 1.0), 0.2)
    # Dye bound to protein film and soaked into the first microns of the elastomer
    column += 0.10 * b * (0.4 * chip["film"] + 1.2 * chip["wall"])
    # The camera sees the whole depth of the liquid at once: one part sharp, the rest
    # out of focus. That light also spreads over the dark PDMS.
    near = cv2.GaussianBlur(column, (0, 0), math.hypot(0.55, 0.34 * scale))
    out = 0.70 * near + 0.18 * _wide_blur(column, 4.6 * scale) + 0.12 * _wide_blur(column, 24.0 * scale)
    out = sim._focus_blur(out, dz)
    return (DYE_LEVEL * out + 9.0 * chip["glow"] + 2.0) * illumination(shape, "epi")


def transmitted_fields(sim, x0, y0, fov, shape, scale):
    """Optical path, absorption and scatter for the modular condenser optics.

    That engine expects paths of order one and adds defocus itself, so the maps are
    those of the focused specimen. Chip flaws are given by their contrast: what is dark
    in phase contrast has a longer path or absorbs.
    """
    chip = sim._chip_view(0.0)
    maps = sim._cell_maps()
    drift = paint_particles(sim, x0, y0, scale, shape, 2.0, sim.current_objectiv,
                            sim._current_exposure, "phase")
    solid = 1.0 - chip["lumen"]
    flaws = np.clip(chip["contrast"] + drift, -1.0, 0.8)
    dark = np.maximum(-flaws, 0.0)
    opd = 0.62 * solid - 0.38 * flaws + 0.17 * maps["phase"]
    opd -= min(0.0, float(opd.min()))
    absorb = 0.05 * solid + 0.55 * dark + 0.012 * maps["thick"]
    scatter = 0.04 * solid + 0.9 * dark + 0.05 * np.maximum(maps["phase"] - maps["thick"], 0.0)
    return opd.astype(np.float32), absorb.astype(np.float32), scatter.astype(np.float32)
