"""Image formation for the microfluidic chemotaxis chip.

``painter`` turns the state of the specimen into maps of physical properties (thickness,
optical path, nuclei, internalised dye). All channels, and the modular optics path, are
made from these same maps here, so the specimen agrees everywhere.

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
from virtual_microscope.backends.microfluidics.particles import AGGREGATE
from virtual_microscope.pipeline.image_utils import fast_blur

# Radians of phase per µm of cytoplasm. Lower than the index difference suggests, because
# a real ring also lets much of the light diffracted by the bulk of a cell pass (shade-off)
PHASE_PER_UM = 0.098
HALO_UM = {10: 6.0, 20: 5.0, 40: 3.8, 100: 2.6}  # reach of the phase halo
RING_AMPLITUDE = 1.25            # transmission of the phase ring
PHASE_GAIN = 0.95                # loss of contrast by finite ring width and stray light
FOCUS_UM = 2.0                   # the focus on crawling cells lies this far above the glass

PDMS_LEVEL, LUMEN_LEVEL = 118.0, 134.0
DYE_LEVEL = 158.0                # full-depth channel at C = 1, 50 ms
DAPI_LEVEL = 172.0
ENDOSOME_LEVEL = 74.0            # an endosome full of fluorescent peptide
STREAK_S = 0.05                  # simulated seconds that pass during a 50 ms exposure


# ── Drifting particles ────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _streak(img, cx, cy, dx, dy, spread, ring, amp):
    """A small particle that moves by (dx, dy) during the exposure."""
    h, w = img.shape
    ln = math.sqrt(dx * dx + dy * dy)
    fine = 0.6 * spread if ring <= 0.0 else 0.35 * min(spread, math.sqrt(ring))
    n = min(60, max(1, int(ln / (fine + 0.2)) + 1))
    rad = 3.6 * spread + 2.0
    if ring > 0.0:      # outer rings are washed out by the finite coherence
        rad = min(rad, math.sqrt(45.0 * ring))
    for q in range(n):
        u = (q + 0.5) / n - 0.5
        x = cx + u * dx
        y = cy + u * dy
        for j in range(max(0, int(y - rad)), min(h, int(y + rad) + 2)):
            for i in range(max(0, int(x - rad)), min(w, int(x + rad) + 2)):
                d2 = (i - x) ** 2 + (j - y) ** 2
                if ring > 0.0:
                    v = -math.cos(d2 / ring) * math.exp(-0.5 * d2 / (spread * spread) - 0.09 * d2 / ring)
                else:
                    d = math.sqrt(d2)
                    v = (-math.exp(-0.5 * d2 / (spread * spread))
                         + 0.45 * math.exp(-0.5 * ((d - 2.0 * spread) / (0.6 * spread)) ** 2))
                img[j, i] += amp * v / n


def paint_debris(sim, x0, y0, scale, shape, focus, objective, exposure, fluorescent=False):
    """Phase-contrast change caused by the drifting debris, or its own fluorescence."""
    p = sim.particles
    out = np.zeros(shape, np.float32)
    cone = chip_mod.CONE.get(int(objective), 0.055)
    t_open = STREAK_S * float(exposure) / 50.0
    for k in p.present():
        if fluorescent and p.shine[k] <= 0.0:
            continue
        cx, cy = (p.x[k] - x0) * scale - 0.5, (p.y[k] - y0) * scale - 0.5
        dx, dy = p.velocity[k] * t_open * scale
        off = abs(p.z[k] * chip_mod.CHANNEL_DEPTH_UM - focus)
        r = float(p.radius[k])
        w = math.hypot(r, cone * off)
        m = 4.0 * w * scale + 0.5 * math.hypot(dx, dy) + 4.0
        if not (-m < cx < shape[1] + m and -m < cy < shape[0] + m):
            continue
        if fluorescent:
            _streak(out, cx, cy, dx, dy, w * scale, 0.0, -p.shine[k] * (r / w) ** 1.6)
        else:
            amp = (0.34 if p.kind[k] == AGGREGATE else 0.42) * p.strength[k] * (r / w)
            ring = 0.10 * off * scale * scale if cone * off > 1.1 * r else 0.0
            _streak(out, cx, cy, dx, dy, w * scale, ring, amp)
    return np.maximum(out, 0.0) if fluorescent else out


# ── Optics ────────────────────────────────────────────────────────────────────


def _wide_blur(a, sigma):
    """Gaussian blur; wide kernels are applied to a reduced image."""
    f = 4 if sigma >= 9.0 else (2 if sigma >= 4.0 else 1)
    if f == 1:
        return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    h, w = a.shape
    small = cv2.resize(a, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


@njit(cache=True, nogil=True)
def _interfere(c, s, cl, sl, t, gain, out):
    for j in range(c.shape[0]):
        for i in range(c.shape[1]):
            re = c[j, i] - cl[j, i] + t * sl[j, i]
            im = s[j, i] - sl[j, i] - t * cl[j, i]
            out[j, i] = 1.0 + gain * ((re * re + im * im) / (t * t) - 1.0)


def _wave_behind(phase, scale, objective, dz):
    """Light behind a thin phase object, as real and imaginary part in the focal plane."""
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
    return c, s


@njit(cache=True, nogil=True)
def _pass_through(c, s, a, b, row, col):
    """Send the wave (c, s) through another object with transmission (a, b) in its way."""
    for j in range(max(0, -row), min(a.shape[0], c.shape[0] - row)):
        for i in range(max(0, -col), min(a.shape[1], c.shape[1] - col)):
            re = c[j + row, i + col]
            im = s[j + row, i + col]
            c[j + row, i + col] = re * a[j, i] - im * b[j, i]
            s[j + row, i + col] = re * b[j, i] + im * a[j, i]


def phase_contrast(maps, scale, objective, dz):
    """Brightness of the specimen relative to the empty field, Zernike positive.

    The light goes through the cells on the glass and then through whatever floats above
    them. The optical paths add up before the phase ring turns them into brightness, so a
    ball that drifts over a flat cell changes gradually with the thickness below it.
    """
    c, s = _wave_behind(maps["phase"] * np.float32(PHASE_PER_UM), scale, objective, dz)
    for p in maps["aloft"]:
        if _overlap(p, c.shape) is not None:
            a, b = _wave_behind(p["phase"] * np.float32(PHASE_PER_UM), scale, objective, dz - p["height"])
            _pass_through(c, s, a, b, p["row"], p["col"])
    halo = HALO_UM.get(int(objective), 5.0) * scale
    out = np.empty_like(c)
    _interfere(c, s, _wide_blur(c, halo), _wide_blur(s, halo), RING_AMPLITUDE, PHASE_GAIN, out)
    return out


_LIGHT_CACHE: dict = {}


def illumination(shape, kind):
    """Lamp profile and dirt on the optics. Both stay in place when the chip moves."""
    key = (shape, kind)
    if key not in _LIGHT_CACHE:
        h, w = shape
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        px, py = x / w * 512.0, y / h * 512.0
        x, y = x / w - 0.5, y / h - 0.5
        if kind == "lamp":      # Koehler light, condenser slightly off centre
            f = 1.0 - 0.34 * ((x - 0.07) ** 2 + 1.1 * (y + 0.05) ** 2) + 0.05 * x - 0.03 * y
            dirt = 1.0
        else:                   # epi light guide, brighter towards one side
            f = np.exp(-1.35 * ((x + 0.13) ** 2 + 1.2 * (y - 0.09) ** 2)) + 0.05 * x
            dirt = 0.5
        rng = np.random.default_rng(1234 if kind == "lamp" else 1235)
        for _ in range(7):      # dust near the camera and in the field stop: soft discs
            cx, cy, r = rng.uniform(20, 492), rng.uniform(20, 492), rng.uniform(5.0, 17.0)
            d = np.hypot(px - cx, (py - cy) * rng.uniform(0.9, 1.1))
            disc = 1.0 / (1.0 + np.exp(np.minimum((d - r) / 1.6, 50.0)))
            rim = np.exp(-0.5 * ((d - r) / 2.2) ** 2)
            f *= 1.0 - dirt * rng.uniform(0.006, 0.020) * (disc + 0.8 * rim)
        _LIGHT_CACHE[key] = (f / f.max()).astype(np.float32)
    return _LIGHT_CACHE[key]


def _overlap(patch, shape):
    """Slices of a patch and of the image where they overlap, or None."""
    h, w = patch["phase"].shape
    r, c = patch["row"], patch["col"]
    a0, a1, b0, b1 = max(0, r), min(shape[0], r + h), max(0, c), min(shape[1], c + w)
    if a0 >= a1 or b0 >= b1:
        return None
    return np.s_[a0 - r:a1 - r, b0 - c:b1 - c], np.s_[a0:a1, b0:b1]


# ── Channels ──────────────────────────────────────────────────────────────────


def render_phase(sim, x0, y0, fov, shape, scale):
    dz = float(sim.focal_plane) - float(sim.tissue_z)
    chip = sim._chip_view(dz)
    maps = sim._cell_maps()
    img = PDMS_LEVEL + (LUMEN_LEVEL - PDMS_LEVEL) * chip["lumen"]
    drift = paint_debris(sim, x0, y0, scale, shape, dz + FOCUS_UM, sim.current_objectiv,
                         sim._current_exposure)
    img *= 1.0 + chip["contrast"] + fast_blur(drift, 0.5)
    img *= phase_contrast(maps, scale, sim.current_objectiv, dz)
    img *= illumination(shape, "lamp")
    # The camera curve bends before white, so halos keep their shape
    knee = np.float32(188.0)
    over = np.maximum(img - knee, 0.0)
    return np.where(img > knee, knee + 62.0 * (1.0 - np.exp(-over / 62.0)), np.maximum(img, 3.0))


def _add_aloft(sim, out, name, dz, shape, scale):
    """Add a map of the floating bodies, each blurred by its own distance from focus."""
    cone = chip_mod.CONE.get(int(sim.current_objectiv), 0.055)
    for patch in sim._cell_maps()["aloft"]:
        where = _overlap(patch, shape)
        if where is not None and patch[name].any():
            s = math.hypot(0.4, 1.3 * cone * abs(dz - patch["height"]) * scale)
            out[where[1]] += fast_blur(patch[name], s)[where[0]]


def render_dapi(sim, x0, y0, fov, shape, scale, focus_blur=True):
    dz = float(sim.focal_plane) - float(sim.tissue_z) if focus_blur else 0.0
    chip = sim._chip_view(dz)
    maps = sim._cell_maps()
    signal = DAPI_LEVEL * maps["nuc"] + 0.35 * maps["thick"]
    lifted = np.zeros(shape, np.float32)
    _add_aloft(sim, lifted, "nuc", dz, shape, scale)
    signal += DAPI_LEVEL * lifted
    sharp = cv2.GaussianBlur(signal, (0, 0), math.hypot(0.55, 0.22 * scale))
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
    # Whatever is in the channel displaces dye over its own height
    solid = maps["thick"].copy()
    _add_aloft(sim, solid, "thick", dz, shape, scale)
    solid /= np.float32(chip_mod.CHANNEL_DEPTH_UM)
    column = c * chip["depth"] * np.maximum(1.0 - 1.1 * solid, 0.2)
    # Dye bound to protein film and soaked into the first microns of the elastomer
    column += 0.10 * b * (0.4 * chip["film"] + 1.2 * chip["wall"]) + 0.23 * b * chip["soak"]
    # The camera sees the whole depth of the liquid at once: one part sharp, the rest
    # out of focus. That light also spreads over the dark PDMS.
    near = cv2.GaussianBlur(column, (0, 0), math.hypot(0.55, 0.34 * scale))
    out = 0.70 * near + 0.18 * _wide_blur(column, 4.6 * scale) + 0.12 * _wide_blur(column, 24.0 * scale)
    out *= DYE_LEVEL
    # What the cells have swallowed lies in the focal plane, and so do specks of dye
    specks = ENDOSOME_LEVEL * maps["dye"]
    specks += 90.0 * paint_debris(sim, x0, y0, scale, shape, dz + FOCUS_UM, sim.current_objectiv,
                                  sim._current_exposure, fluorescent=True)
    out += cv2.GaussianBlur(specks, (0, 0), math.hypot(0.5, 0.16 * scale))
    out = sim._focus_blur(out, dz)
    return (out + 9.0 * chip["glow"] + 110.0 * chip["specks"] + 2.0) * illumination(shape, "epi")


def transmitted_fields(sim, x0, y0, fov, shape, scale):
    """Optical path, absorption and scatter for the modular condenser optics.

    That engine expects paths of order one and adds defocus itself, so the maps are
    those of the focused specimen. Chip flaws are given by their contrast: what is dark
    in phase contrast has a longer path or absorbs.
    """
    chip = sim._chip_view(0.0)
    maps = sim._cell_maps()
    drift = paint_debris(sim, x0, y0, scale, shape, FOCUS_UM, sim.current_objectiv,
                         sim._current_exposure)
    path, thick = maps["phase"].copy(), maps["thick"].copy()
    _add_aloft(sim, path, "phase", 0.0, shape, scale)
    _add_aloft(sim, thick, "thick", 0.0, shape, scale)
    solid = 1.0 - chip["lumen"]
    flaws = np.clip(chip["contrast"] + drift, -1.0, 0.8)
    dark = np.maximum(-flaws, 0.0)
    opd = 0.62 * solid - 0.38 * flaws + 0.17 * path
    opd -= min(0.0, float(opd.min()))
    absorb = 0.05 * solid + 0.55 * dark + 0.012 * thick
    scatter = 0.04 * solid + 0.9 * dark + 0.05 * np.maximum(path - thick, 0.0)
    return opd.astype(np.float32), absorb.astype(np.float32), scatter.astype(np.float32)
