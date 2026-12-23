"""Wave-optical sprites of single Volvox cells, and the kernels that stamp them.

A Volvox spheroid is a hollow shell ~150 um deep: at any focus setting most of its cells
are out of focus.  What makes a real micrograph of it look real is therefore how a cell
looks when it is *not* in focus -- a dark pear at the focal plane turns into a bright spot
with a dark collar on one side of focus and a dark spot with a bright collar on the other,
then into a wide, faint disc with diffraction rings.

We compute exactly that.  A voxel model of the cell (body, cup-shaped chloroplast, nucleus,
pyrenoid, starch grains) is projected for several viewing angles, turned into a complex
transmission, and imaged through the objective pupil for a set of condenser angles
(partially coherent illumination, Abbe's method).  The result, ``log(I / I0)``, is stored for
~30 defocus values in a :class:`SpriteBank`.  Absorption is multiplicative, so overlapping
objects simply add in the log domain and no depth sorting is needed.

Strongly blurred levels are stored and accumulated at 1/2, 1/4 and 1/8 resolution, which
keeps the cost of a cell roughly independent of how far out of focus it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from numba import njit
from scipy import fft as sfft

WAVELENGTH = 0.55     # um, centre of the transmitted white light
N_MEDIUM = 1.33

# objective -> (viewport px per um, objective NA, condenser NA, detection blur radius per um defocus)
# The condenser is stopped down, as everybody does with these nearly invisible specimens.
OBJECTIVES = {
    10: (1.0, 0.30, 0.12, 0.080),
    20: (2.0, 0.50, 0.16, 0.115),
    40: (4.0, 0.75, 0.24, 0.180),
    100: (8.0, 1.20, 0.36, 0.300),
}

CELL_RADIUS = 2.5     # um, half width of a full-grown somatic cell
ABSORPTION = 0.24     # optical density per unit of projected chloroplast
RETARDATION = 0.40    # radians per unit of projected cell body
# Sprites are computed for these sizes (relative to a full-grown cell) and rescaled in between.
# "ball" is a homogeneous round body: gonidia, blastomeres, grains of dirt.
SIZE_CLASSES = {"cell": (1.0, 0.62, 0.38), "ball": (4.0, 2.4, 1.45, 0.87, 0.52, 0.30)}
BALL_ABSORPTION = 0.085    # optical density per um
BALL_RETARDATION = 0.16    # radians per um
N_TILT = 7            # viewing angles 0..180 deg between the cell axis and the optical axis
N_VARIANT = 3         # different chloroplast shapes
N_ACC = 4             # accumulation buffers at 1, 1/2, 1/4, 1/8 resolution

_POS = np.array([1.0, 2.1, 3.3, 5.0, 7.2, 10.5, 15.0, 21.0, 30.0, 43.0, 62.0, 90.0, 130.0,
                 190.0, 280.0, 420.0])
LEVELS = np.concatenate([-_POS[::-1], [0.0], _POS]).astype(np.float32)
NEAR = 11.0           # um; up to here sprites resolve orientation and variant


@dataclass
class SpriteBank:
    """Flat storage of all sprites of one objective, shape and kind of image."""

    data: np.ndarray      # float32, all sprites concatenated
    meta: np.ndarray      # int32 (class, level, 5): offset, half size, acc index, n_tilt, n_variant
    pitch: np.ndarray     # float32 (class, level): accumulator pixels per sprite sample
    sizes: np.ndarray     # float32 (class,)


# -- Voxel model of a somatic cell ----------------------------------------------------------


def _cell_voxels(variant: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (points, phase density, chlorophyll density) of a cell; +z is the flagellar end."""
    rng = np.random.default_rng(100 + variant)
    ax = np.arange(-3.9, 3.91, 0.26)
    z, y, x = np.meshgrid(ax, ax, ax, indexing="ij")
    p = np.stack([x, y, z], -1).reshape(-1, 3)
    squash = 1.0 + 0.10 * rng.normal(size=2)
    # pear: blunt at the base, tapering towards the flagella
    taper = 1.0 - 0.20 * np.clip(p[:, 2] / 3.0, -0.4, 1.0)
    rho = np.hypot(p[:, 0] / squash[0], p[:, 1] / squash[1]) / (CELL_RADIUS * taper)
    q = np.hypot(rho, p[:, 2] / 3.0)
    body = 1.0 / (1.0 + np.exp((q - 1.0) * 14.0))
    # the cup: whatever is not the clear cytoplasm around the nucleus, open towards the flagella
    c = np.array([0.35 * rng.normal(), 0.35 * rng.normal(), 0.95])
    d = np.linalg.norm((p - c) / np.array([1.35, 1.35, 1.75]), axis=1)
    cup = body / (1.0 + np.exp((1.0 - d) * 9.0)) / (1.0 + np.exp((p[:, 2] - 1.5) * 4.0))
    lobes = 1.0 + 0.35 * np.sin(3 * np.arctan2(p[:, 1], p[:, 0]) + rng.uniform(0, 6.28))
    cup *= np.clip(lobes, 0.45, 1.4)
    phase = 0.55 * body + 0.55 * cup
    nuc = np.linalg.norm(p - c - [0, 0, -0.15], axis=1)
    phase += 0.25 * body * np.exp(-(nuc / 0.75) ** 2)
    pyr = np.linalg.norm(p - [0.3 * rng.normal(), 0.3 * rng.normal(), -1.75], axis=1)
    phase += 0.9 * np.exp(-(pyr / 0.62) ** 2)
    chl = cup.copy()
    for _ in range(9):                                 # starch grains and lipid droplets
        g = rng.normal(size=3)
        g *= rng.uniform(0.9, 2.0) / np.linalg.norm(g)
        r = np.linalg.norm(p - g, axis=1)
        phase += 0.55 * body * np.exp(-(r / 0.36) ** 2)
        chl *= 1.0 - 0.45 * np.exp(-(r / 0.36) ** 2)
    keep = body > 0.02
    return p[keep], phase[keep].astype(np.float32), chl[keep].astype(np.float32)


_VOX_STEP = 0.26


def _project(points, weight, tilt, size, pitch, n):
    """Project a voxel cloud (cell axis tilted by ``tilt`` towards +x) on an n x n grid, in um."""
    c, s = np.cos(tilt), np.sin(tilt)
    u = (c * points[:, 0] + s * points[:, 2]) * size / pitch + n // 2
    v = points[:, 1] * size / pitch + n // 2
    ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - ix, v - iy
    img = np.zeros(n * n)
    w = weight * _VOX_STEP ** 3 * size ** 3 / pitch ** 2
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            jx, jy = np.clip(ix + dx, 0, n - 1), np.clip(iy + dy, 0, n - 1)
            img += np.bincount(jy * n + jx, w * wx * wy, minlength=n * n)
    img = img.reshape(n, n).astype(np.float32)
    soft = max(0.5, 0.75 * _VOX_STEP * size / pitch)   # hide the voxel grid
    return cv2.GaussianBlur(img, (0, 0), soft)


def _ball(size, pitch, n):
    """Chord length (um) through a sphere of radius ``size * CELL_RADIUS``."""
    y, x = np.mgrid[:n, :n] - n // 2
    r = size * CELL_RADIUS
    chord = 2.0 * np.sqrt(np.maximum(r * r - (x * x + y * y) * pitch * pitch, 0.0))
    return cv2.GaussianBlur(chord.astype(np.float32), (0, 0), max(0.6, 0.06 * r / pitch))


def _source_points(na_c: float, n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    r = na_c * np.sqrt(k / n)
    a = k * 2.399963
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def _image(objects, pitch, dz_list, na, na_c, round_objects):
    """Abbe images log(I/I0) of thin objects ``(absorption, phase)`` lying ``dz`` um above focus.

    Every point of the condenser aperture gives a coherent image, the intensities add up.  For round
    objects all points at the same distance from the axis give the same image turned around, so one
    point per ring and a circular average do.  Returns ``images[object][defocus]``.
    """
    if round_objects:
        n_src = 7
        source = np.column_stack([na_c * np.sqrt((np.arange(n_src) + 0.5) / n_src), np.zeros(n_src)])
    else:
        n_src = 9
        source = _source_points(na_c, n_src)
    n = objects[0][0].shape[0]
    f = sfft.fftfreq(n, pitch).astype(np.float32)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    obj = np.stack([sfft.fft2(np.exp(-0.5 * a + 1j * p).astype(np.complex64) - 1.0) for a, p in objects])
    k0 = N_MEDIUM / WAVELENGTH
    cut = na / WAVELENGTH
    acc = np.zeros((len(dz_list), len(objects), n, n), np.float32)
    for qx, qy in source / WAVELENGTH:
        f2 = (fx + np.float32(qx)) ** 2 + (fy + np.float32(qy)) ** 2
        pupil = 1.0 / (1.0 + np.exp(np.minimum((np.sqrt(f2) / cut - 1.0) * 40.0, 50.0)))
        kz = np.sqrt(np.maximum(k0 ** 2 - f2, 0.0)) - np.sqrt(k0 ** 2 - qx ** 2 - qy ** 2)
        for i, dz in enumerate(dz_list):
            arg = np.float32(-2 * np.pi * dz) * kz
            filt = pupil * (np.cos(arg) + 1j * np.sin(arg))
            field = sfft.ifft2(obj * filt.astype(np.complex64), overwrite_x=True)
            acc[i] += (1.0 + field.real) ** 2 + field.imag ** 2
    acc /= n_src
    if round_objects:
        acc = np.array([[_radial_mean(im - 1.0) + 1.0 for im in ims] for ims in acc])
    logi = np.log(np.clip(acc, 0.12, 4.0))
    return [[logi[i, o] for i in range(len(dz_list))] for o in range(len(objects))]


def _radial_mean(img: np.ndarray) -> np.ndarray:
    """Circular average around the centre; the corners outside the largest circle become 0."""
    n = img.shape[0]
    y, x = np.mgrid[:n, :n] - n // 2
    r = np.hypot(x, y)
    i = np.minimum(r.astype(int), n)
    cnt = np.maximum(np.bincount(i.ravel(), minlength=n + 2), 1)
    prof = np.bincount(i.ravel(), img.ravel(), minlength=n + 2) / cnt
    mid = np.bincount(i.ravel(), r.ravel(), minlength=n + 2) / cnt
    return np.interp(r, mid[: n // 2], prof[: n // 2], right=0.0).astype(np.float32)


def _level_geometry(dz, size, scale, spread, near_os):
    """(blur radius um, accumulator index, sprite samples per viewport px) of one level."""
    blur = abs(dz) * spread + 0.35 * np.sqrt(WAVELENGTH * abs(dz))
    px = blur * scale
    acc = 0 if abs(dz) <= NEAR and px < 7 else int(np.clip(np.floor(np.log2(max(px, 1e-3) / 2.6)), 0, N_ACC - 1))
    return blur, acc, (near_os if acc == 0 else 1.0) / 2 ** acc


def _useful_half(block: np.ndarray) -> int:
    """Half size beyond which a sprite is empty for all practical purposes (saves half the time)."""
    half = block.shape[1] // 2
    peak = np.abs(block).max(axis=0)
    y, x = np.nonzero(peak > 0.02 * peak.max())
    return int(np.clip(max(np.abs(x - half).max(), np.abs(y - half).max()) + 1, 2, half))


def _taper(n: int) -> np.ndarray:
    y, x = np.mgrid[:n, :n] - n // 2
    r = np.hypot(x, y) / (n // 2)
    return np.clip((1.0 - r) / 0.18, 0.0, 1.0).astype(np.float32)


@lru_cache(maxsize=24)
def get_bank(objective: int, shape: str = "cell", kind: str = "light") -> SpriteBank:
    """All sprites of one objective (a fraction of a second to compute, cached per process).

    ``kind``: "light" = log intensity in transmitted light, "chl" = chlorophyll fluorescence,
    "path" = blurred optical path (for the rig's DIC / phase / darkfield condensers).
    """
    scale, na, na_c, det = OBJECTIVES[objective]
    light = kind == "light"
    spread = na_c / N_MEDIUM if light else det if kind == "chl" else 0.6 * det
    near_os = 2.0 if objective <= 20 else 1.0
    voxels = [_cell_voxels(v) for v in range(N_VARIANT)] if shape == "cell" else []
    sizes = SIZE_CLASSES[shape]
    chunks: list[np.ndarray] = []
    offset = 0
    meta = np.zeros((len(sizes), len(LEVELS), 5), np.int32)
    pitch_out = np.ones((len(sizes), len(LEVELS)), np.float32)
    tilts = np.linspace(0.0, np.pi, N_TILT)

    for ic, size in enumerate(sizes):
        groups: dict[tuple, list[int]] = {}
        for il, dz in enumerate(LEVELS):
            blur, acc, spp = _level_geometry(dz, size, scale, spread, near_os)
            near = abs(dz) <= NEAR
            half_um = (3.3 if shape == "cell" else 2.75) * size + (1.45 if light else 1.25) * blur + 1.6 / (scale * spp)
            if near and light:
                half_um += 1.2 * min(1.0, 2.0 / scale)
            half = int(np.ceil(half_um * scale * spp))
            groups.setdefault((half, acc, spp, near), []).append(il)
        for (half, acc, spp, near), idx in groups.items():
            sprite_pitch = 1.0 / (scale * spp)                       # um per sprite sample
            blur = min(_level_geometry(LEVELS[il], size, scale, spread, near_os)[0] for il in idx)
            fine = max(1, int(np.ceil(sprite_pitch / (0.30 if near else max(0.5, 0.12 * blur)))))
            pitch = sprite_pitch / fine
            n = sfft.next_fast_len(int(2 * (half + 2) * fine * (1.3 if light else 1.0)) + 8)
            nt, nv = (N_TILT, N_VARIANT if ic < 2 else 1) if near and voxels else (1, 1)
            objects = []                                             # (absorption, phase)
            for iv in range(nv):
                for it in range(nt):
                    if voxels:
                        pts, ph, chl = voxels[iv]
                        tilt = tilts[it] if near else 0.5 * np.pi
                        # a full-grown chloroplast transmits a bit more than half of the light;
                        # the cell body retards it by roughly a quarter wave
                        pair = [ABSORPTION * _project(pts, chl, tilt, size, pitch, n),
                                RETARDATION * _project(pts, ph, tilt, size, pitch, n)]
                    else:
                        chord = _ball(size, pitch, n)
                        pair = [BALL_ABSORPTION * chord, BALL_RETARDATION * chord]
                    objects.append(pair if near else [_radial_mean(m) for m in pair])
            if light:
                images = _image(objects, pitch, LEVELS[idx], na, na_c, not (near and voxels))
            else:
                which = 0 if kind == "chl" else 1
                images = [[_defocus(o[which], abs(float(LEVELS[il])) * spread / pitch, 0.24 / na / pitch)
                           for il in idx] for o in objects]
            stacks = {il: [] for il in idx}
            box = max(1, int(round(fine * max(spp, 1.0) if acc == 0 else fine)))
            c = n // 2
            for ims in images:
                for il, im in zip(idx, ims):
                    im = cv2.blur(im, (box, box))                    # camera pixels integrate
                    cut = im[c - half * fine: c + half * fine + 1: fine, c - half * fine: c + half * fine + 1: fine]
                    stacks[il].append(cut * _taper(2 * half + 1))
            for il in idx:
                block = np.stack(stacks[il]).astype(np.float32)
                crop = _useful_half(block)
                block = block[:, half - crop: half + crop + 1, half - crop: half + crop + 1]
                meta[ic, il] = (offset, crop, acc, nt, nv)
                pitch_out[ic, il] = 1.0 if acc else 1.0 / spp
                chunks.append(block.ravel())
                offset += block.size
    return SpriteBank(np.concatenate(chunks), meta, pitch_out, np.array(sizes, np.float32))


def _defocus(img, radius, psf):
    """Widefield fluorescence blur: a disc of the detection cone, softened by diffraction."""
    if radius > 0.6:
        m = int(np.ceil(radius)) + 1
        y, x = np.mgrid[-m: m + 1, -m: m + 1]
        disc = np.clip(radius + 0.5 - np.hypot(x, y), 0.0, 1.0).astype(np.float32)
        img = cv2.filter2D(img, -1, disc / disc.sum(), borderType=cv2.BORDER_CONSTANT)
    return cv2.GaussianBlur(img, (0, 0), max(0.4, float(np.hypot(psf, 0.28 * radius))))


# -- Stamping kernels ------------------------------------------------------------------------


@njit(cache=True, nogil=True, fastmath=True)
def _blend(t):
    """Cross-fade weight: pure sprites near the two ends (half the work), smooth in between."""
    t = min(1.0, max(0.0, 2.0 * t - 0.5))
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, fastmath=True)
def _stamp_one(buf, data, off, half, pitch, x, y, cs, sn, res, amp):
    """Add one rotated, rescaled sprite; ``pitch`` = buffer pixels per sprite sample."""
    h, w = buf.shape
    n = 2 * half + 1
    reach = half * pitch * res
    x0, x1 = max(0, int(np.ceil(x - reach))), min(w - 1, int(np.floor(x + reach)))
    y0, y1 = max(0, int(np.ceil(y - reach))), min(h - 1, int(np.floor(y + reach)))
    inv = 1.0 / (pitch * res)
    du, dv = cs * inv, -sn * inv
    lim = n - 1.001
    for j in range(y0, y1 + 1):
        dy = (j - y) * inv
        u = (x0 - x) * du + dy * sn + half
        v = (x0 - x) * dv + dy * cs + half
        for i in range(x0, x1 + 1):
            if 0.0 <= u < lim and 0.0 <= v < lim:
                iu, iv = int(u), int(v)
                fu, fv = u - iu, v - iv
                k = off + iv * n + iu
                a = data[k] + fu * (data[k + 1] - data[k])
                b = data[k + n] + fu * (data[k + n + 1] - data[k + n])
                buf[j, i] += amp * (a + fv * (b - a))
            u += du
            v += dv


@njit(cache=True, nogil=True, fastmath=True)
def stamp_cells(b0, b1, b2, b3, data, meta, pitch, levels, sizes, cells, n_cells):
    """Stamp cells given as rows ``x, y, dz, axis_x, axis_y, axis_z, size, amplitude, variant``.

    x, y are viewport pixels; dz is the height above the focal plane in um.  Neighbouring
    defocus levels, viewing angles and size classes are cross-faded: nothing may pop while a
    colony turns.  Bodies much smaller than the smallest class keep the size of the diffraction
    spot and only fade.
    """
    h, w = b0.shape
    nl, nc = len(levels), len(sizes)
    for m in range(n_cells):
        amp = cells[m, 7]
        if abs(amp) < 1e-4:
            continue
        x, y, size = cells[m, 0], cells[m, 1], cells[m, 6]
        # size class: cross-fade within +-8 % of the boundary between two classes
        c0, wc = nc - 1, 1.0
        for c in range(nc - 1):
            edge = np.sqrt(sizes[c] * sizes[c + 1])
            t = (size / edge - 0.92) / 0.16
            if t >= 1.0:
                c0, wc = c, 1.0
                break
            if t > 0.0:
                c0, wc = c, t
                break
        for ic in range(2):
            c = c0 + ic
            wcl = wc if ic == 0 else 1.0 - wc
            if wcl <= 0.0 or c >= nc:
                continue
            res = size / sizes[c]
            thin = 1.0
            if res < 0.75:
                thin = (res / 0.75) ** 2
                res = 0.75
            q = cells[m, 2] / res
            if q <= levels[0] or q >= levels[nl - 1]:
                continue
            k = np.searchsorted(levels, q) - 1
            if k < 0:
                k = 0
            t = _blend((q - levels[k]) / (levels[k + 1] - levels[k]))
            for il in range(2):
                lev = k + il
                wl = (1.0 - t if il == 0 else t) * wcl * amp * thin
                if abs(wl) < 1e-4:
                    continue
                off, half, acc, nt, nv = meta[c, lev]
                f = 1 << acc
                xb, yb = (x + 0.5) / f - 0.5, (y + 0.5) / f - 0.5
                p = pitch[c, lev]
                reach = half * p * res
                if xb < -reach or yb < -reach or xb > w / f + reach or yb > h / f + reach:
                    continue
                buf = b0 if acc == 0 else b1 if acc == 1 else b2 if acc == 2 else b3
                if nt == 1:
                    _stamp_one(buf, data, off, half, p, xb, yb, 1.0, 0.0, res, wl)
                    continue
                n2 = (2 * half + 1) ** 2
                ax, ay, az = cells[m, 3], cells[m, 4], cells[m, 5]
                s = np.sqrt(ax * ax + ay * ay)
                cs, sn = (ax / s, ay / s) if s > 1e-6 else (1.0, 0.0)
                a = np.arctan2(s, az) / np.pi * (nt - 1)
                ia = min(int(a), nt - 2)
                fa = _blend(a - ia)
                base = off + (int(cells[m, 8]) % nv) * nt * n2
                if fa < 1.0:
                    _stamp_one(buf, data, base + ia * n2, half, p, xb, yb, cs, sn, res, wl * (1.0 - fa))
                if fa > 0.0:
                    _stamp_one(buf, data, base + (ia + 1) * n2, half, p, xb, yb, cs, sn, res, wl * fa)


def new_accumulators(h: int, w: int) -> list[np.ndarray]:
    return [np.zeros((-(-h // f), -(-w // f)), np.float32) for f in (1, 2, 4, 8)]


def collapse(acc: list[np.ndarray]) -> np.ndarray:
    """Sum the resolution levels into the full-size buffer (coarse to fine)."""
    for k in range(len(acc) - 1, 0, -1):
        fine = acc[k - 1]
        fine += cv2.resize(acc[k], (fine.shape[1], fine.shape[0]), interpolation=cv2.INTER_LINEAR)
    return acc[0]
