"""Cell renderer: from one 3D description of each cell to every optical channel.

Each visible cell is described by a height map (thin lamella, steep flanks under tension,
thick perinuclear mound, sphere when rounded up), a nucleus and discrete organelles.
All channels are read from that same description:

* **phase contrast** (mode 0): the optical path of cytoplasm, nucleus, nucleoli and
  organelles goes through a Zernike model.  The light that the specimen does not diffract
  (a low-pass of the complex wave) is dimmed and shifted by a quarter wave before it
  interferes with the rest.  Halo, shade-off, pale lamellae and the bright appearance of
  round cells (path > half a wave) all follow from that, nothing is painted on.
* **miRFP** (mode 1): H2B, chromatin texture with dark nucleoli.
* **mVenus** (mode 2): membrane-bound optoFGFR.  Flat membrane is dim; ruffles, folds
  and steep flanks hold more membrane per pixel; plus Golgi and endosomes.
* **mScarlet** (mode 4): ERK-KTR concentration x thickness, nucleus against cytoplasm.

Everything that moves inside a cell (organelles, cytosol grain, nuclear outline) is a
fixed random function of simulated time, so rendering needs no state and changes none.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.erk_ktr import cells as cl
from virtual_microscope.backends.erk_ktr.optics import blur
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField, TransmittedOpticsEngine

_TWO_PI = 2.0 * np.pi
N_OUT = 384                     # outline samples for drawing (smooth at 100x)
_ANG = np.arange(N_OUT) * _TWO_PI / N_OUT
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)

# organelles per cell
N_GRANULE = 80                  # vesicles, lysosomes, lipid droplets
N_MITO = 34                     # mitochondria, drawn as short bent rods
N_GOLGI = 20
N_ENDO = 26
N_NUCLEOLI = 5
MITO_BEADS = 6

# optical path (radians at 550 nm)
RAD_PER_UM = 0.21               # cytoplasm against medium
NUCLEUS_RAD = -0.10             # nucleoplasm is less dense than the organelle-rich cytoplasm
ENVELOPE_RAD = 0.13
NUCLEOLUS_RAD = 0.42
GRANULE_RAD = 0.50
DROPLET_RAD = 1.5
VACUOLE_RAD = -0.55             # watery vesicles look bright
MITO_RAD = 0.20
RUFFLE_RAD = 0.24
BODY_RAD = 0.48                 # the smooth body's phase saturates here (shade-off)
FIBRE_RAD = 0.16
OPD_PER_RAD, SCATTER_GAIN = 0.62, 0.8      # units of the shared condenser optics

# cell shape (um)
LAMELLA_H = 0.40                # height of a lamella
FLANK_H = 1.2                   # height close to an edge under tension
MOUND_H = 4.4                   # perinuclear height at mean spreading

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="erk-raster")

# ── random functions of time ─────────────────────────────────────────────────

_WALK = np.random.default_rng(90125).standard_normal(1 << 16).astype(np.float32)
# Brownian motion in a soft cage: (time scale in s, amplitude in um)
JIGGLE = ((0.22, 0.05), (0.9, 0.11), (3.6, 0.24), (15.0, 0.55))


def _wander(key: np.ndarray, t: float, tau: float) -> np.ndarray:
    """Smooth unit-variance random function of ``t`` for every integer ``key``."""
    x = t / tau + (key % 997) / 997.0
    k = int(np.floor(t / tau)) + (x - np.floor(t / tau)).astype(np.int64)
    f = (x - np.floor(x)).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    base = key * 7919
    a = _WALK[(base + k * 104729) & 0xFFFF]
    b = _WALK[(base + (k + 1) * 104729) & 0xFFFF]
    return (a * (1.0 - f) + b * f) / np.sqrt(np.maximum((1.0 - f) ** 2 + f * f, 1e-6))


def _jiggle(key: np.ndarray, t: float) -> np.ndarray:
    """(..., 2) displacement in um."""
    out = np.zeros((*key.shape, 2), np.float32)
    for n, (tau, amp) in enumerate(JIGGLE):
        out[..., 0] += amp * _wander(key + 131 * n + 17, t, tau)
        out[..., 1] += amp * _wander(key + 131 * n + 5003, t, tau)
    return out


class _Tiles:
    """Periodic noise tiles; the cytosol churns in place as their mixture changes."""

    WORLD = 96.0                # um
    RES = 4.0                   # px per um
    TAU = 1.2, 6.0              # s: fine grain is renewed faster than coarse

    def __init__(self):
        n = int(self.WORLD * self.RES)
        rng = np.random.default_rng(4242)
        k = np.fft.fftfreq(n) * self.RES
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        def tile(sigma, k2=k2):
            spec = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-2.0 * (np.pi * sigma) ** 2 * k2)
            t = np.real(np.fft.ifft2(spec))
            return ((t - t.mean()) / t.std()).astype(np.float32)

        self.fine = [tile(0.28) for _ in range(4)]
        self.coarse = [tile(1.1) for _ in range(4)]
        self.chromatin = 0.75 * tile(0.32) + 0.65 * tile(0.95)
        # ridges running along the edge: long in x (arc length), narrow in y (depth)
        self.ridges = tile(1.0, (k[None, :] * 1.5) ** 2 + (k[:, None] * 0.36) ** 2)
        self._cache: dict = {}
        self._now: tuple | None = None

    def _resample(self, tile, scale):
        n = max(16, int(round(self.WORLD * scale)))
        return cv2.resize(tile, (n, n), interpolation=cv2.INTER_AREA if scale < self.RES else cv2.INTER_LINEAR)

    def fixed(self, name, scale):
        key = (name, round(scale, 4))
        if key not in self._cache:
            self._cache[key] = self._resample(getattr(self, name), min(scale, 2 * self.RES))
        return self._cache[key]

    def cytosol(self, t: float, scale: float):
        """(fine, coarse) grain at time ``t`` resampled to ``scale`` px/um."""
        scale = min(scale, 2 * self.RES)
        key = (round(t, 6), round(scale, 4))
        if self._now is None or self._now[0] != key:
            out = []
            for n, (tiles, tau) in enumerate(zip((self.fine, self.coarse), self.TAU)):
                # two incommensurate rotations: the grain is renewed at a steady rate and
                # practically never comes back to an earlier pattern
                a, b = 1.3 * t / tau + n, 1.3 * 0.618034 * t / tau + 2.0 * n
                w = np.sqrt(0.5) * np.array([np.cos(a), np.sin(a), np.cos(b), np.sin(b)])
                mix = tiles[0] * np.float32(w[0])
                for tile, a in zip(tiles[1:], w[1:]):
                    cv2.scaleAdd(tile, float(a), mix, mix)
                out.append(self._resample(mix, scale))
            self._now = (key, tuple(out))
        return self._now[1]


class _Look:
    """Constant per-cell appearance traits, drawn from the cell's seed."""

    def __init__(self, seed: int):
        rng = np.random.RandomState((int(seed) * 7919 + 17) % (2 ** 32))
        self.key = int(rng.randint(0, 1 << 30))
        # polyclonal expression, kept below saturation
        self.expr = np.array([
            0.0,
            np.clip(np.exp(rng.normal(0.0, 0.26)), 0.58, 1.55),    # H2B
            np.clip(np.exp(rng.normal(0.0, 0.42)), 0.38, 1.9),     # optoFGFR
            0.0,
            np.clip(np.exp(rng.normal(0.0, 0.30)), 0.55, 1.55),    # ERK-KTR
        ])
        # irregular nuclear outline: harmonics 2..6
        sd = np.array([0.040, 0.022, 0.010, 0.005, 0.003])
        self.nuc_h = rng.normal(0.0, 1.0, (5, 2)) * sd[:, None]
        # nucleoli: x, y, long, short radius (in nuclear radii), tilt, density; joined blobs
        k = int(rng.choice([1, 2, 2, 3, 3, 4]))
        nl = np.zeros((N_NUCLEOLI, 6))
        for j in range(k):
            a, d = rng.uniform(0, _TWO_PI), 0.62 * np.sqrt(rng.uniform(0.02, 1.0))
            size = rng.uniform(0.17, 0.27) / k ** 0.3 * (1.0 if j == 0 else rng.uniform(0.5, 0.95))
            nl[j] = (d * np.cos(a), d * np.sin(a), size * rng.uniform(1.0, 1.5), size * rng.uniform(0.7, 1.0),
                     rng.uniform(0, np.pi), rng.uniform(0.65, 1.0))
        self.nucleoli = nl
        self.tex = rng.uniform(0.0, _Tiles.WORLD, 2)
        # organelles: direction, relative distance nucleus -> edge (crowded near the nucleus),
        # radius (um), density, depth (um)
        n = N_GRANULE
        self.gran = np.column_stack([
            rng.uniform(0, _TWO_PI, n), rng.beta(1.0, 2.7, n) + 0.03, 0.22 + rng.gamma(2.0, 0.09, n).clip(0, 0.55),
            rng.choice([GRANULE_RAD, DROPLET_RAD, VACUOLE_RAD], n, p=[0.64, 0.10, 0.26]) * rng.uniform(0.5, 1.2, n),
            rng.normal(0.0, 0.6, n)])
        self.n_gran = int(rng.uniform(0.45, 1.0) * n)
        n = N_MITO
        self.mito = np.column_stack([
            rng.uniform(0, _TWO_PI, n), rng.beta(1.2, 2.2, n) + 0.05, rng.uniform(1.4, 3.8, n),
            rng.normal(0.0, 0.7, n), rng.normal(0.0, 0.5, n)])
        n = N_GOLGI
        self.golgi = np.column_stack([
            rng.normal(0.0, 0.42, n), rng.gamma(2.2, 1.0, n) + 0.3, rng.uniform(0.7, 2.2, n), rng.normal(0.0, 0.7, n),
            rng.uniform(0.35, 1.0, n)])
        # when detached: uneven outline, blebs, tethers, focus, brightness
        self.lumps = rng.normal(0.0, 1.0, (4, 2)) * np.array([0.032, 0.014, 0.008, 0.005])[:, None]
        self.blebs = np.column_stack([rng.uniform(0, _TWO_PI, 4), rng.uniform(0.14, 0.30, 4), rng.uniform(0.03, 0.17, 4)])
        k = int(rng.randint(1, 6))
        self.tethers = np.column_stack([rng.uniform(0, _TWO_PI, k), rng.uniform(3.0, 15.0, k), rng.uniform(0.3, 1.0, k)])
        self.soft = float(rng.uniform(0.25, 1.6))            # um: how sharp the rim appears
        self.glow = np.array([rng.uniform(0.55, 1.15), rng.uniform(0.50, 0.75), *rng.normal(0.0, 0.16, 2),
                              rng.uniform(0.15, 0.55), *rng.normal(0.0, 0.45, 2)])
        n = N_ENDO
        self.endo = np.column_stack([
            rng.uniform(0, _TWO_PI, n), rng.beta(1.0, 1.6, n) + 0.04, rng.uniform(0.15, 0.32, n),
            0.25 + rng.gamma(1.5, 0.28, n).clip(0, 1.6)])


# ── raster kernels ───────────────────────────────────────────────────────────

@njit(cache=True, nogil=True)
def _atan2(y, x):
    ax, ay = abs(x), abs(y)
    a = min(ax, ay) / max(max(ax, ay), 1e-12)
    s = a * a
    r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a
    if ay > ax:
        r = 1.57079637 - r
    if x < 0.0:
        r = 3.14159274 - r
    return -r if y < 0.0 else r


@njit(cache=True, nogil=True)
def _sample(tile, x, y):
    """Periodic bilinear lookup."""
    n = tile.shape[0]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    i, j = int(x0) % n, int(y0) % n
    i1, j1 = i + 1, j + 1
    if i1 == n:
        i1 = 0
    if j1 == n:
        j1 = 0
    return ((tile[j, i] * (1 - fx) + tile[j, i1] * fx) * (1 - fy)
            + (tile[j1, i] * (1 - fx) + tile[j1, i1] * fx) * fy)


@njit(cache=True, nogil=True)
def _ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True, fastmath=True)
def _raster(y_lo, y_hi, mode, out, aux, base, scale, origin, cen, outline, sheet, lamel, dist, dist_org, dist_scale,
            dist_shape, nuc, nuc_r, nucleoli, shape, level, tex, fine, coarse, chroma, ridges, tex_scale, time):
    """Add every cell to rows ``y_lo:y_hi`` of ``out``.

    ``shape[i] = (mound height, mound radius, axis, elongation, spread, nuclear angle, radius when round,
    rim softness when round)``.
    ``level[i] = (signal, second signal)``: expression, or cytoplasmic and nuclear KTR.
    ``dist[i]`` is the distance to the cell edge on a coarse grid (um).
    """
    w = out.shape[1]
    per_a = N_OUT / _TWO_PI
    um = 1.0 / scale
    for i in range(cen.shape[0]):
        rmax = outline[i].max() + um
        x0 = max(0, int((cen[i, 0] - rmax - origin[0]) * scale))
        x1 = min(w, int((cen[i, 0] + rmax - origin[0]) * scale) + 2)
        y0 = max(y_lo, int((cen[i, 1] - rmax - origin[1]) * scale))
        y1 = min(y_hi, int((cen[i, 1] + rmax - origin[1]) * scale) + 2)
        hm, lm, axis, elong, spread = shape[i, 0], shape[i, 1], shape[i, 2], shape[i, 3], shape[i, 4]
        ca, sa = np.cos(axis), np.sin(axis)
        cn, sn = np.cos(shape[i, 5]), np.sin(shape[i, 5])
        nmax = nuc_r[i].max() + um
        nmean = nuc_r[i].mean()
        flat = 1.0 - spread
        low = deep = 0.0
        if flat > 0.0:
            # same volume at every stage: a wide cell that begins to round up is still low
            wide = np.sqrt((outline[i] * outline[i]).mean())
            low = min(1.0, shape[i, 6] / wide) ** 3
            deep = max(dist[i].max(), 1.0)        # the dome peaks where the edge is furthest away
        for y in range(y0, y1):
            wy = y * um + origin[1]
            dy = wy - cen[i, 1]
            for x in range(x0, x1):
                wx = x * um + origin[0]
                dx = wx - cen[i, 0]
                rho2 = dx * dx + dy * dy
                if rho2 > rmax * rmax:
                    continue
                if mode == 1 and (wx - nuc[i, 0]) ** 2 + (wy - nuc[i, 1]) ** 2 > nmax * nmax:
                    continue
                rho = np.sqrt(rho2)
                t = _atan2(dy, dx) * per_a
                if t < 0.0:
                    t += N_OUT
                k = int(t)
                f = t - k
                if k >= N_OUT:
                    k -= N_OUT
                k1 = k + 1 if k + 1 < N_OUT else 0
                ra, rb = outline[i, k], outline[i, k1]
                redge = ra * (1.0 - f) + rb * f
                if rho > redge + um:
                    continue
                q = (rb - ra) * per_a / redge
                d_edge = (redge - rho) / np.sqrt(1.0 + q * q)
                cover = min(1.0, max(0.0, d_edge * scale + 0.5))
                if cover <= 0.0:
                    continue
                # distance to the edge: exact ray formula at the rim, grid inside
                gx = (wx - dist_org[i, 0]) * dist_scale
                gy = (wy - dist_org[i, 1]) * dist_scale
                ix, iy = int(gx), int(gy)
                d = max(d_edge, 0.0)
                if 0 <= ix < dist_shape[i, 1] - 1 and 0 <= iy < dist_shape[i, 0] - 1:
                    fx, fy = gx - ix, gy - iy
                    dg = ((dist[i, iy, ix] * (1 - fx) + dist[i, iy, ix + 1] * fx) * (1 - fy)
                          + (dist[i, iy + 1, ix] * (1 - fx) + dist[i, iy + 1, ix + 1] * fx) * fy)
                    b = _ease(dg / 1.6)
                    d = min(d, dg + 0.8) * (1.0 - b) + dg * b
                sh = (sheet[i, k] * (1.0 - f) + sheet[i, k1] * f) * spread

                ndx, ndy = wx - nuc[i, 0], wy - nuc[i, 1]
                u = (ndx * ca + ndy * sa) / (lm * elong)
                v = (-ndx * sa + ndy * ca) / (lm / elong)
                m2 = u * u + v * v
                mound = hm * np.exp(-m2 * (0.75 + 0.25 * m2)) * (1.0 - np.exp(-d * d / 9.0))
                rise = 1.0 - np.exp(-d / (0.55 + 2.2 * sh))
                h = rise * (FLANK_H + (LAMELLA_H - FLANK_H) * sh) + mound
                if flat > 0.0:
                    dd = min(d, deep)
                    ball = low * (1.7 * np.sqrt(dd * (2.0 * deep - dd)) + 4.0 * (1.0 - np.exp(-d / shape[i, 7])))
                    h = h * spread + ball * flat

                tx = (ndx + tex[i, 0]) * tex_scale
                ty = (ndy + tex[i, 1]) * tex_scale
                g1 = _sample(fine, tx, ty)
                g2 = _sample(coarse, tx, ty)

                # nucleus
                inside = 0.0
                rim = 0.0
                nl = 0.0
                rn2 = ndx * ndx + ndy * ndy
                nd = -1.0
                if rn2 < nmax * nmax:
                    rn = np.sqrt(rn2)
                    tn = _atan2(ndy, ndx) * per_a
                    if tn < 0.0:
                        tn += N_OUT
                    kn = int(tn)
                    fn = tn - kn
                    if kn >= N_OUT:
                        kn -= N_OUT
                    nr = nuc_r[i, kn] * (1.0 - fn) + nuc_r[i, kn + 1 if kn + 1 < N_OUT else 0] * fn
                    nd = nr - rn
                    inside = min(1.0, max(0.0, nd * scale + 0.5))
                    if inside > 0.0:
                        rim = np.exp(-(nd / 0.45) ** 2)
                        px = (ndx * cn + ndy * sn) / nmean
                        py = (-ndx * sn + ndy * cn) / nmean
                        wob = 0.10 * g2
                        for m in range(nucleoli.shape[1]):
                            o = nucleoli[i, m]
                            if o[2] <= 0.0:
                                continue
                            ex, ey = px - o[0], py - o[1]
                            a1 = (ex * o[6] + ey * o[7]) / o[2]
                            a2 = (-ex * o[7] + ey * o[6]) / o[3]
                            e = np.sqrt(a1 * a1 + a2 * a2) + wob
                            soft = max(0.12, 0.5 * um / (o[3] * nmean))
                            nl = max(nl, o[5] * _ease((1.0 - e) / (2.0 * soft) + 0.5))

                # membrane ruffles: ridges parallel to the edge that travel inwards
                ruf = 0.0
                act = lamel[i, k] * (1.0 - f) + lamel[i, k1] * f
                if act > 0.02 and d < 12.0:
                    # one tile period around the cell, so the pattern closes on itself
                    a = _sample(ridges, (t / N_OUT) * ridges.shape[0] + tex[i, 0] * tex_scale,
                                (d + 0.55 * g2 - 0.75 * time + tex[i, 1]) * tex_scale)
                    ruf = act * spread * np.exp(-((d - 2.2) / 4.0) ** 2) * max(0.0, a - 0.25) * (1.0 - np.exp(-d * 1.5))

                if mode == 0:
                    body = RAD_PER_UM * h
                    base[y, x] += cover * body
                    phi = body + (0.014 * g1 + 0.016 * g2) * min(1.0, 0.4 + 0.3 * h)
                    phi += RUFFLE_RAD * ruf + 0.05 * act * np.exp(-(d / 0.7) ** 2)
                    if inside > 0.0:
                        ch = _sample(chroma, tx, ty)
                        see = spread
                        phi += inside * see * (NUCLEUS_RAD + 0.035 * ch + NUCLEOLUS_RAD * nl
                                               + ENVELOPE_RAD * rim)
                    out[y, x] += cover * phi
                    aux[y, x] += cover * (0.05 * h + 0.25 * ruf + 0.2 * nl * inside)
                elif mode == 1:
                    if inside > 0.0:
                        ch = _sample(chroma, tx, ty)
                        lens = np.sqrt(max(0.0, 1.0 - (1.0 - min(1.0, max(0.0, nd) / (0.75 * nmean))) ** 2.0))
                        val = (0.42 + 0.58 * lens) * (1.0 + 0.17 * ch * (0.6 + 0.4 * spread)) + 0.10 * rim
                        out[y, x] += inside * level[i, 0] * val * (1.0 - 0.72 * nl) * (1.0 + 0.6 * flat)
                elif mode == 2:
                    fold = 0.30 * (1.0 + 0.12 * g1 + 0.11 * g2) * (1.0 + 0.10 * min(h, 8.0))
                    side = (1.0 - sh) * np.exp(-(d / 0.75) ** 2) * (0.20 + 0.20 * g2 + 0.45 * flat)
                    tip = act * np.exp(-((d - 0.3) / 0.6) ** 2) * (0.24 + 0.18 * g2)
                    val = fold + max(0.0, side) + max(0.0, tip) + 0.85 * ruf * (1.0 + 0.35 * g1)
                    val *= 1.0 - 0.22 * inside * spread
                    out[y, x] += cover * level[i, 0] * val
                else:
                    # widefield: signal ~ concentration x thickness, saturating with depth of field
                    hc = 6.5 * (1.0 - np.exp(-h / 6.5))
                    cyt = level[i, 0] * hc * (1.0 + 0.10 * g1 + 0.09 * g2)
                    if inside > 0.0:
                        ch = _sample(chroma, tx, ty)
                        lens = np.sqrt(max(0.0, 1.0 - (1.0 - min(1.0, max(0.0, nd) / (0.6 * nmean))) ** 2.0))
                        nucl = level[i, 1] * (0.55 + 0.45 * lens) * (1.0 + 0.07 * ch) * (1.0 - 0.55 * nl)
                        cyt = cyt * (1.0 - inside * (0.55 + 0.33 * lens)) + inside * nucl
                    out[y, x] += cover * cyt


@njit(cache=True, nogil=True, fastmath=True)
def _splat(out, xy, sigma, amp):
    """Add small gaussians (px)."""
    h, w = out.shape
    for n in range(xy.shape[0]):
        s = sigma[n]
        a = amp[n]
        if a == 0.0:
            continue
        rad = int(3.0 * s) + 1
        cx, cy = xy[n, 0], xy[n, 1]
        x0, x1 = max(0, int(cx) - rad), min(w, int(cx) + rad + 2)
        y0, y1 = max(0, int(cy) - rad), min(h, int(cy) + rad + 2)
        c = 0.5 / (s * s)
        for y in range(y0, y1):
            ey = a * np.exp(-c * (y - cy) ** 2)
            for x in range(x0, x1):
                out[y, x] += ey * np.exp(-c * (x - cx) ** 2)


def _rounded_square(center_px, half_px: float, corner_px: float, n_arc: int = 12) -> np.ndarray:
    """int32 polygon of a rounded square in output pixels."""
    cx, cy = center_px
    hx = half_px - corner_px
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 3 * np.pi / 2)):
        ang = np.linspace(a0, a0 + np.pi / 2, n_arc)
        pts.append(np.stack([cx + sx * hx + corner_px * np.cos(ang), cy + sy * hx + corner_px * np.sin(ang)], 1))
    return np.rint(np.concatenate(pts)).astype(np.int32)


def _upsample(r: np.ndarray) -> np.ndarray:
    """Periodic Catmull-Rom interpolation of (n, N_VERT) samples to N_OUT directions."""
    k = N_OUT // r.shape[1]
    u = (np.arange(k) / k)[None, None, :]
    p0, p1, p2, p3 = (np.roll(r, s, axis=1)[:, :, None] for s in (1, 0, -1, -2))
    out = 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)
    return out.reshape(r.shape[0], -1)


_WOBBLE = ((13, 0.20), (19, 0.15), (29, 0.10), (41, 0.07))       # (harmonic, amplitude in um)
_WAVE_C = np.array([np.cos(m * _ANG) for m in range(42)])
_WAVE_S = np.array([np.sin(m * _ANG) for m in range(42)])


def _harmonics(a, b, orders) -> np.ndarray:
    """Sum of ``a cos(m x) + b sin(m x)`` for every cell, at the N_OUT directions."""
    m = list(orders)
    return np.asarray(a, float).T @ _WAVE_C[m] + np.asarray(b, float).T @ _WAVE_S[m]


def _lookup(r: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Values of (n, N_OUT) outlines at (n, m) angles."""
    t = (ang / _TWO_PI * N_OUT) % N_OUT
    k = t.astype(np.int64)
    f = t - k
    rows = np.arange(len(r))[:, None]
    return r[rows, k % N_OUT] * (1 - f) + r[rows, (k + 1) % N_OUT] * f


class CellRenderer:
    """Draws the wells and the cell population into a camera-sized image."""

    PHASE_BG = 128.0
    RING_T = 0.88               # amplitude transmission of the phase ring
    LENS_GAIN = 1.45             # round cells focus light like ball lenses
    HALO, SHADE = 2.2, 0.10     # thick flanks: light thrown outside, light regained inside
    HALO_PX = 7.0               # width of the phase ring's low-pass (px at 10x)
    PHASE_WALL, PHASE_WALL_EDGE = 88, 205
    WALL_EDGE_UM = 6.0
    WALL_BLUR_UM = 5.0

    # Fluorescence (gray levels at expression 1.0, exposure 50 ms)
    FLUO_BG = 5
    H2B = 128.0
    MEMBRANE = 128.0
    KTR_CYTO_LO, KTR_CYTO_HI = 11.0, 28.6        # per um of cytoplasm
    KTR_NUC_LO, KTR_NUC_HI = 28.0, 150.0

    DIST_SCALE = 1.6            # px per um of the edge-distance grid

    def __init__(self, population: "cl.Population", debris: np.ndarray | None = None):
        self.pop = population
        self.wells = np.asarray(population.wells, dtype=float)
        self.well_half = population.half
        self.corner_radius = population.corner
        self.draw_walls = True
        self.debris = np.zeros((0, 3)) if debris is None else np.asarray(debris, float)
        self.tiles = _shared_tiles()
        self._looks: dict[int, _Look] = {}
        self._geom: tuple | None = None
        self._wall_cache: tuple | None = None

    def look(self, i: int) -> _Look:
        """Constant appearance traits of cell ``i`` (created on first sight)."""
        lk = self._looks.get(i)
        if lk is None:
            lk = self._looks[i] = _Look(int(self.pop.seeds[i]))
        return lk

    # ── geometry ─────────────────────────────────────────────────────────

    def _visible(self, origin, scale, shape) -> np.ndarray:
        reach = self.pop.radii.max(axis=1) + 25.0
        c = self.pop.centers
        hi = np.asarray(origin) + np.array([shape[1], shape[0]]) / scale
        return np.flatnonzero(np.all((c + reach[:, None] > origin) & (c - reach[:, None] < hi), axis=1))

    def _geometry(self, vis: np.ndarray, t: float) -> dict:
        """Everything the kernels need about the visible cells, in um."""
        p = self.pop
        key = (round(t, 6), vis.tobytes(), p.centers[vis].tobytes())
        if self._geom is not None and self._geom[0] == key:
            return self._geom[1]
        looks = [self.look(int(i)) for i in vis]
        cen, st, tr = p.centers[vis], p.state[vis], p.traits[vis]
        spread = np.clip(st[:, cl.SPREAD], 0.0, 1.0)
        spread = spread * spread * (3.0 - 2.0 * spread)
        r = np.maximum(_upsample(p.radii[vis]), 1.0)

        # fine edge irregularity: nanometre-smooth outlines do not exist
        keys = np.array([lk.key for lk in looks])
        wob = _harmonics([_wander(keys + m, t, 5.0) * a for m, a in _WOBBLE],
                         [_wander(keys + 3 * m + 1, t, 5.0) * a for m, a in _WOBBLE], [m for m, _ in _WOBBLE])
        # while a round cell spreads (or lets go) it has a thin margin all around: a fried egg
        sheet = _upsample(p.sheet[vis]).clip(0, 1)
        sheet = np.maximum(sheet, 2.6 * (spread * (1.0 - spread))[:, None])
        r = r + wob * (0.12 + 0.88 * sheet)          # an edge under tension is smooth

        # detached and respreading cells are lumpy and bleb
        flat = np.minimum(1.0, 1.8 * (1.0 - spread))[:, None]
        some = np.flatnonzero(flat[:, 0] > 1e-3)
        if len(some):
            lumps = np.array([looks[i].lumps for i in some])
            f = np.zeros((len(some), N_OUT))
            for m in range(4):
                for c, wave in enumerate((np.cos((m + 2) * _ANG), np.sin((m + 2) * _ANG))):
                    f += (lumps[:, m, c] + 0.007 * _wander(keys[some] + 500 + 2 * m + c, t, 6.0))[:, None] * wave
            blebs = np.array([looks[i].blebs for i in some])
            for b in range(blebs.shape[1]):
                grown = np.clip(0.4 + 0.8 * _wander(keys[some] + 540 + b, t, 5.0), 0.0, 1.3)
                d = np.angle(np.exp(1j * (_ANG[None, :] - blebs[:, b, 0, None])))
                f += (grown * blebs[:, b, 2])[:, None] * np.exp(-(d / blebs[:, b, 1, None]) ** 2)
            r[some] *= 1.0 + flat[some] * f

        # nucleus: irregular ellipse, slowly wobbling, squeezed where the cell is narrow
        nuc = p.nuc[vis]
        rel = _ANG[None, :] - st[:, cl.NUC_ANG, None]
        a, b = tr[:, cl.NUC_A, None], tr[:, cl.NUC_B, None]
        round_up = 1.0 - spread[:, None]
        a, b = a + (np.sqrt(a * b) - a) * 0.7 * round_up, b + (np.sqrt(a * b) - b) * 0.7 * round_up
        nr = a * b / np.sqrt(b * b + (a * a - b * b) * np.square(np.sin(rel)))
        shape_h = np.array([lk.nuc_h for lk in looks])
        ca, sa = [], []
        for m in range(5):                     # harmonics in the frame of the nucleus, rotated to the image
            u = shape_h[:, m, 0] + 0.010 * _wander(keys + 200 + m, t, 9.0)
            v = shape_h[:, m, 1] + 0.010 * _wander(keys + 300 + m, t, 9.0)
            c, s = np.cos((m + 2) * st[:, cl.NUC_ANG]), np.sin((m + 2) * st[:, cl.NUC_ANG])
            ca.append(u * c - v * s)
            sa.append(u * s + v * c)
        nr *= 1.0 + _harmonics(ca, sa, range(2, 7))
        px = nuc[:, None, 0] + nr * _COS - cen[:, None, 0]
        py = nuc[:, None, 1] + nr * _SIN - cen[:, None, 1]
        room = _lookup(r, np.arctan2(py, px)) - np.hypot(px, py) - 0.9
        nr = np.maximum(nr + np.minimum(room, 0.0) * 0.8, 0.45 * nr)
        nr = cv2.blur(np.hstack([nr[:, -12:], nr, nr[:, :12]]), (13, 1))[:, 12:-12] if len(nr) else nr

        # mound: the cell's volume over its spread area
        area = 0.5 * (_TWO_PI / N_OUT) * np.sum(r * r, axis=1)
        nominal = np.pi * tr[:, cl.BASE_R] ** 2
        nmean = nr.mean(axis=1)
        shape = np.column_stack([
            MOUND_H * np.clip((nominal / area) ** 0.5, 0.6, 1.15) * np.array([0.85 + 0.3 * (lk.key % 101) / 100 for lk in looks])
            * (1.0 + 2.4 * spread * (1.0 - spread)),
            nmean * 1.05 + 0.30 * np.sqrt(area / np.pi),
            st[:, cl.AXIS],
            np.sqrt(1.0 + 0.22 * tr[:, cl.ELONG]),
            spread,
            st[:, cl.NUC_ANG],
            1.1 * np.sqrt(cl.ROUND_AREA * tr[:, cl.AREA0] / np.pi),
            np.array([lk.soft for lk in looks]),
        ])
        nl = np.array([lk.nucleoli for lk in looks]).reshape(-1, N_NUCLEOLI, 6)
        nl = np.concatenate([nl, np.zeros((*nl.shape[:2], 2))], axis=2)
        k2 = keys[:, None] + 400 + np.arange(N_NUCLEOLI)
        nl[..., 0] += 0.035 * _wander(k2, t, 12.0)
        nl[..., 1] += 0.035 * _wander(k2 + 50, t, 12.0)
        nl[..., 6], nl[..., 7] = np.cos(nl[..., 4]), np.sin(nl[..., 4])

        g = dict(
            vis=vis, looks=looks, keys=keys, cen=cen, r=r, nuc=nuc, nr=nr, nmean=nmean, shape=shape, nucleoli=nl,
            spread=spread, sheet=sheet, lamel=_upsample(p.lamel[vis]).clip(0, 1),
            tex=np.array([lk.tex for lk in looks]).reshape(-1, 2), golgi=np.arctan2(p.golgi_dirs[vis, 1], p.golgi_dirs[vis, 0]),
        )
        self._geom = (key, g)
        return g

    def _edge_distance(self, g: dict, scale: float) -> dict:
        """Distance to the edge (um) on a coarse grid around each cell."""
        s, pad = min(self.DIST_SCALE, max(0.8, 1.6 * scale)), 2.0
        if g.get("dist_scale") == s:
            return g
        cen, r = g["cen"], g["r"]
        x, y = r * _COS, r * _SIN
        org = np.column_stack([x.min(1), y.min(1)]) - pad
        size = np.column_stack([y.max(1), x.max(1)]) + pad - org[:, ::-1]
        dims = np.ceil(size * s).astype(np.int64) + 1
        dist = np.zeros((len(r), *(dims.max(axis=0) if len(r) else (1, 1))), np.float32)
        for i in range(len(r)):
            h, w = dims[i]
            m = np.zeros((h, w), np.uint8)
            poly = np.stack([(x[i, ::3] - org[i, 0]) * s, (y[i, ::3] - org[i, 1]) * s], 1)
            cv2.fillPoly(m, [np.rint(poly * 16).astype(np.int32)], 1, shift=4)
            d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            dist[i, :h, :w] = cv2.GaussianBlur(np.maximum(d - 0.5, 0.0), (0, 0), 1.3) / s
        g.update(dist=dist, dist_org=org + cen, dist_shape=dims, dist_scale=s)
        return g

    def _organelles(self, g: dict, table: str, t: float):
        """World positions of one organelle class: caged Brownian motion around the nucleus."""
        tab = np.array([getattr(lk, table) for lk in g["looks"]])
        n, m = tab.shape[:2]
        keys = g["keys"][:, None] + 1000 * (1 + len(table)) + 37 * np.arange(m)
        ang = tab[..., 0] + g["shape"][:, 5, None] + 0.10 * _wander(keys + 7, t, 22.0)
        frac = tab[..., 1]
        # room between nucleus and edge in that direction, seen from the nucleus
        off = g["nuc"] - g["cen"]
        px, py = np.cos(ang), np.sin(ang)
        edge = _lookup(g["r"], np.arctan2(off[:, 1, None] + 8.0 * py, off[:, 0, None] + 8.0 * px))
        edge = edge - (off[:, 0, None] * px + off[:, 1, None] * py)
        inner = _lookup(g["nr"], ang) + 0.5
        reach = np.minimum(edge - 1.5, inner + 1.85 * g["nmean"][:, None])
        rad = np.minimum(inner, reach) + frac * np.maximum(reach - inner, 0.0)
        pos = g["nuc"][:, None, :] + rad[..., None] * np.stack([px, py], -1) + _jiggle(keys, t)
        return tab, keys, ang, pos

    # ── small structures ─────────────────────────────────────────────────

    @staticmethod
    def _splats(img, origin, scale, pos, radius, density, depth=0.0, psf_um=0.16):
        """Blobs of ``radius`` um; density is conserved when they blur."""
        s2 = np.square(radius) * 0.45 * np.ones(pos.shape[:-1])
        sig2 = s2 + psf_um ** 2 + np.square(0.22 * np.asarray(depth)) + (0.42 / scale) ** 2
        amp = density * s2 / sig2
        xy = ((pos - origin) * scale).reshape(-1, 2)
        _splat(img, xy, (np.sqrt(sig2) * scale).ravel(), np.broadcast_to(amp, pos.shape[:-1]).ravel().astype(np.float64))

    def _rods(self, img, origin, scale, pos, ang, length, bend, radius, density, depth=0.0):
        """Bent rods as chains of blobs."""
        u = np.linspace(-0.5, 0.5, MITO_BEADS)
        a = ang[..., None] + bend[..., None] * u * 1.6
        xy = pos[..., None, :] + (length[..., None] * u)[..., None] * np.stack([np.cos(a), np.sin(a)], -1)
        self._splats(img, origin, scale, xy, radius, np.broadcast_to(np.asarray(density)[..., None], xy.shape[:-1]),
                     np.broadcast_to(np.asarray(depth)[..., None], xy.shape[:-1]))

    def _fibres(self, vis, origin, scale, shape) -> np.ndarray:
        """Retraction fibres: thin tethers from old adhesions to the edge that left them."""
        p = self.pop
        img = np.zeros(shape, np.float32)
        for i in vis[p.state[vis, cl.SPREAD] < 0.5]:       # tethers of a detached cell
            flat = 1.0 - 2.0 * max(float(p.state[i, cl.SPREAD]), 0.0)
            for a, ln, w in self.look(int(i)).tethers:
                u = np.linspace(0.0, 1.0, max(3, int(1.2 * ln * min(scale, 3.0))))
                e = p.radii[i, int(a / _TWO_PI * p.radii.shape[1]) % p.radii.shape[1]]
                q = a + 0.03 * np.sin(np.pi * u + 9.0 * a)
                pts = p.centers[i] + (e * 0.97 + ln * u)[:, None] * np.column_stack([np.cos(q), np.sin(q)])
                sig = np.sqrt((0.18 * scale) ** 2 + 0.45 ** 2)
                per = flat * w * 0.36 * scale * ln * scale / len(u) / (2.5 * sig * sig) * (1.1 - 0.7 * u)
                _splat(img, (pts - origin) * scale, np.full(len(u), sig), per)
        if not len(p.fibre_cell):
            return img
        strength, length = p.fibre_strength(), p.fibre_length()
        for (ax, ay), c, a, ln in zip(p.fibre_xy, p.fibre_cell, strength, length):
            if a < 0.01 or ln < 0.05:
                continue
            d = np.array([p.centers[c, 0] - ax, p.centers[c, 1] - ay])
            d /= max(float(np.hypot(*d)), 1e-6)
            m = max(2, int(ln * min(scale, 3.0) * 1.2))
            u = (np.arange(m) + 0.5) / m
            sag = 0.05 * ln * np.sin(np.pi * u) * np.sin(ax * 1.7 + ay)
            pts = np.array([ax, ay]) + (u * (ln + 0.8))[:, None] * d + sag[:, None] * np.array([-d[1], d[0]])
            sig = np.sqrt((0.18 * scale) ** 2 + 0.45 ** 2)
            step = ln * scale / m
            per = a * 0.36 * scale * step / (2.5 * sig * sig) * (0.7 + 0.5 * (1 - u))
            _splat(img, (pts - origin) * scale, np.full(m, sig), per)
            _splat(img, (np.array([[ax, ay]]) - origin) * scale, np.array([max(0.35 * scale, 0.5)]),
                   np.array([0.8 * a * min(1.0, scale)]))
        return img

    def _bodies(self, g, mode, origin, scale, shape, level, t):
        out, aux = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        self.last_body = np.zeros(shape if mode == 0 else (1, 1), np.float32)
        fine, coarse = self.tiles.cytosol(t, scale)
        if mode == 1:           # nuclei do not depend on the shape of the edge
            n = len(g["cen"])
            g = dict(g, dist=np.zeros((n, 1, 1), np.float32), dist_org=np.zeros((n, 2)), dist_scale=1.0,
                     dist_shape=np.zeros((n, 2), np.int64))
        else:
            g = self._edge_distance(g, scale)
        args = (mode, out, aux, self.last_body, float(scale), np.asarray(origin, float), g["cen"], g["r"], g["sheet"], g["lamel"],
                g["dist"], g["dist_org"], float(g["dist_scale"]), g["dist_shape"], g["nuc"], g["nr"], g["nucleoli"], g["shape"],
                level, g["tex"], fine, coarse, self.tiles.fixed("chromatin", scale), self.tiles.fixed("ridges", scale),
                fine.shape[0] / self.tiles.WORLD, float(t))
        cuts = np.linspace(0, shape[0], 5).astype(int)
        for job in [_POOL.submit(_raster, a, b, *args) for a, b in zip(cuts[:-1], cuts[1:])]:
            job.result()
        return out, aux

    # ── wells ────────────────────────────────────────────────────────────

    def _well_polygons(self, origin, scale, shape) -> list:
        h, w = shape
        half_px = self.well_half * scale
        polys = []
        for cx, cy in self.wells:
            x, y = (cx - origin[0]) * scale, (cy - origin[1]) * scale
            if x + half_px < 0 or x - half_px > w or y + half_px < 0 or y - half_px > h:
                continue
            polys.append(_rounded_square((x, y), half_px, self.corner_radius * scale))
        return polys

    def _well_background(self, origin, scale, shape) -> np.ndarray:
        """Phase contrast without cells: dark plastic, bright softened well edge (cached)."""
        key = (round(float(origin[0]), 3), round(float(origin[1]), 3), round(scale, 6), shape, self.draw_walls)
        if self._wall_cache is None or self._wall_cache[0] != key:
            img = np.full(shape, self.PHASE_BG, np.float32)
            if self.draw_walls:
                img8 = np.full(shape, self.PHASE_WALL, np.uint8)
                polys = self._well_polygons(origin, scale, shape)
                if polys:
                    cv2.fillPoly(img8, polys, int(self.PHASE_BG), lineType=cv2.LINE_AA)
                    cv2.polylines(img8, polys, True, self.PHASE_WALL_EDGE,
                                  max(1, int(round(self.WALL_EDGE_UM * scale))), lineType=cv2.LINE_AA)
                img = blur(img8.astype(np.float32), self.WALL_BLUR_UM * scale)
            self._wall_cache = (key, img)
        return self._wall_cache[1]

    # ── channels ─────────────────────────────────────────────────────────

    def _optical_path(self, origin, scale, shape, t) -> tuple[np.ndarray, np.ndarray]:
        """(phase in rad, scatter density) of cells, fibres and debris."""
        vis = self._visible(origin, scale, shape)
        if len(vis):
            g = self._geometry(vis, t)
            phi, scat = self._bodies(g, 0, origin, scale, shape, np.zeros((len(vis), 2)), t)
            fade = (0.35 + 0.65 * g["spread"])[:, None]
            if scale >= 0.35:
                tab, _, _, pos = self._organelles(g, "gran", t)
                on = np.arange(N_GRANULE)[None, :] < np.array([lk.n_gran for lk in g["looks"]])[:, None]
                self._splats(phi, origin, scale, pos, tab[..., 2], tab[..., 3] * on * fade, tab[..., 4])
                self._splats(scat, origin, scale, pos, tab[..., 2], np.abs(tab[..., 3]) * on * fade * 0.6, tab[..., 4])
            if scale >= 0.8:
                tab, keys, ang, pos = self._organelles(g, "mito", t)
                turn = ang + np.pi / 2 * (1.0 - np.minimum(1.0, tab[..., 1] * 1.6)) + tab[..., 3] + 0.3 * _wander(keys + 91, t, 12.0)
                self._rods(phi, origin, scale, pos, turn, tab[..., 2], tab[..., 3] + 0.4 * _wander(keys + 77, t, 7.0), 0.30,
                           MITO_RAD * fade * np.ones_like(turn), tab[..., 4])
            fib = self._fibres(vis, origin, scale, shape)
            phi += FIBRE_RAD * 3.0 * fib
            scat += 0.3 * fib
        else:
            phi, scat = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
            self.last_body = np.zeros(shape, np.float32)
        if len(self.debris):
            xy = (self.debris[:, :2] - origin) * scale
            on = np.all((xy > -20) & (xy < np.array(shape[::-1]) + 20), axis=1)
            if on.any():
                pos = np.repeat(self.debris[on, None, :2], 3, axis=1)
                rad = 0.42 * self.debris[on, 2, None] * np.array([1.0, 0.7, 0.55])
                pos = pos + (rad[..., None] * np.array([[0, 0], [1.1, 0.6], [-0.8, 0.9]]))
                self._splats(phi, origin, scale, pos, rad, np.full(rad.shape, 1.5))
                self._splats(scat, origin, scale, pos, rad, np.full(rad.shape, 1.0))
        return phi, scat

    def _ball_lenses(self, origin, scale, shape) -> np.ndarray:
        """Light concentrated in the middle of rounded-up cells."""
        img = np.zeros(shape, np.float32)
        s = np.clip(1.0 - self.pop.state[:, cl.SPREAD], 0.0, 1.0)
        i = np.flatnonzero(s > 0.01)
        if len(i):
            r = self.pop.radii[i].mean(axis=1)
            amp = (s * s * (3.0 - 2.0 * s))[i]
            c = self.pop.centers[i]
            near = np.all((c > np.asarray(origin) - 60.0) & (c < np.asarray(origin) + np.array(shape[::-1]) / scale + 60.0), axis=1)
            i, r, amp, c = i[near], r[near], amp[near], c[near]
            if len(i):
                g = np.array([self.look(int(k)).glow for k in i])
                _splat(img, (c + r[:, None] * g[:, 2:4] - origin) * scale, g[:, 1] * r * scale, amp * g[:, 0])
                # light spilt to one side
                _splat(img, (c + r[:, None] * g[:, 5:7] - origin) * scale, 1.05 * r * scale, 0.45 * amp * g[:, 4])
        return img

    def phase_contrast(self, phi, scat, body, lenses, scale) -> np.ndarray:
        """Phase-contrast image relative to the empty field.

        ``body`` is the part of the path ``phi`` that belongs to the smooth cell body.  The ring
        cannot tell wide, thick objects from background (shade-off), so that part saturates,
        while small structures keep their contrast; the light it loses is the halo.
        """
        phi = phi - body + BODY_RAD * np.tanh(body / BODY_RAD) + 0.09 * body
        rel = self._zernike(phi, scale)
        steep = np.minimum(np.maximum(body - 0.35, 0.0), 0.9)
        glow = 0.65 * blur(steep, 1.6 * scale + 0.5) + 0.75 * blur(steep, 5.0 * scale + 0.5)
        rel = rel + self.HALO * glow * np.exp(-body / 0.16) + self.SHADE * glow
        # round cells focus the light: brightest in the middle, falling off towards the edge
        core = np.clip((lenses - 0.10) / 0.42, 0.0, 1.0)
        core = 0.72 * core * core * (3.0 - 2.0 * core)
        if core.any():
            inner = np.clip(phi - blur(phi, 2.5 * scale), -0.4, 0.4)       # organelles, blurred by the round body
            rel = rel * (1.0 - core) + core * (0.55 + self.LENS_GAIN * lenses * lenses - 0.8 * inner)
        rel = rel + 0.75 * lenses
        rel = np.where(rel > 1.0, 1.0 + 0.95 * np.tanh((rel - 1.0) / 1.15), rel) * np.exp(-0.05 * scat)
        return 0.16 + 0.84 * rel              # stray light

    def _zernike(self, phi: np.ndarray, scale: float) -> np.ndarray:
        """Relative intensity (1 = empty field) behind a positive phase-contrast objective."""
        re, im = cv2.polarToCart(np.ones_like(phi), phi)
        psf = 0.30 + 0.28 * scale               # the wave itself is diffraction limited
        re, im = cv2.GaussianBlur(re, (0, 0), psf), cv2.GaussianBlur(im, (0, 0), psf)
        sigma = self.HALO_PX * np.sqrt(scale)
        re0, im0 = blur(re, sigma), blur(im, sigma)
        # a thin skirt of the ring image reaches much further: the shade-off of large cells
        re0 = 0.75 * re0 + 0.25 * blur(re, 3.5 * sigma)
        im0 = 0.75 * im0 + 0.25 * blur(im, 3.5 * sigma)
        t = self.RING_T
        # E = (u - u0) - i t u0
        er = re - re0 + t * im0
        ei = im - im0 - t * re0
        return (er * er + ei * ei) / (t * t)

    def render(self, mode: int, origin, scale: float, shape: tuple[int, int], t: float = 0.0) -> np.ndarray:
        """One channel as float32 gray levels at 50 ms exposure (before PSF and noise)."""
        origin = np.asarray(origin, dtype=np.float64)
        if mode == 0:
            phi, scat = self._optical_path(origin, scale, shape, t)
            rel = self.phase_contrast(phi, scat, self.last_body, self._ball_lenses(origin, scale, shape), scale)
            return self._well_background(origin, scale, shape) * rel

        vis = self._visible(origin, scale, shape)
        if not len(vis):
            return np.full(shape, self.FLUO_BG, np.float32)
        g = self._geometry(vis, t)
        e = np.array([lk.expr[mode] for lk in g["looks"]])
        level = np.zeros((len(vis), 2))
        if mode == 1:
            level[:, 0] = e * self.H2B
        elif mode == 2:
            level[:, 0] = e * self.MEMBRANE
        else:
            a = self.pop.signals[vis, cl.SIG_KTR]
            level[:, 0] = e * (self.KTR_CYTO_LO + a * (self.KTR_CYTO_HI - self.KTR_CYTO_LO))
            level[:, 1] = e * (self.KTR_NUC_HI - a * (self.KTR_NUC_HI - self.KTR_NUC_LO))
        img, _ = self._bodies(g, mode, origin, scale, shape, level, t)
        if mode == 2:
            lv = level[:, 0, None]
            if scale >= 0.35:
                tab, keys, _, _ = self._organelles(g, "golgi", t)
                ang = g["golgi"][:, None] + tab[..., 0] + 0.08 * _wander(keys, t, 15.0)
                rad = _lookup(g["nr"], ang) + tab[..., 1]
                pos = g["nuc"][:, None] + rad[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1) + 0.8 * _jiggle(keys, t)
                turn = ang + np.pi / 2 + tab[..., 3]
                self._rods(img, origin, scale, pos, turn, tab[..., 2], 0.6 * tab[..., 3], 0.34, 0.42 * lv * tab[..., 4])
                tab, _, _, pos = self._organelles(g, "endo", t)
                self._splats(img, origin, scale, pos, tab[..., 2], 0.9 * lv * tab[..., 3])
            fib = self._fibres(vis, origin, scale, shape)
            img += 0.55 * self.MEMBRANE * fib
        elif mode == 4 and scale >= 0.8:
            # vesicles exclude the cytosolic reporter
            tab, _, _, pos = self._organelles(g, "gran", t)
            self._splats(img, origin, scale, pos, tab[..., 2], -1.6 * level[:, :1] * np.minimum(np.abs(tab[..., 3]), 1.0))
            np.maximum(img, 0.0, out=img)
        return self.FLUO_BG + img

    def transmitted_fields(self, origin, scale: float, shape: tuple[int, int], t: float = 0.0) -> OpticalPathField:
        """The same optical path for the shared condenser optics (brightfield, phase, DIC, darkfield)."""
        origin = np.asarray(origin, dtype=np.float64)
        phi, scat = self._optical_path(origin, scale, shape, t)
        self.last_lenses = self._ball_lenses(origin, scale, shape)
        opd = OPD_PER_RAD * phi
        absorb = 0.05 * phi
        scatter = SCATTER_GAIN * scat
        if self.draw_walls:
            inside = np.zeros(shape, np.uint8)
            polys = self._well_polygons(origin, scale, shape)
            if polys:
                cv2.fillPoly(inside, polys, 255, lineType=cv2.LINE_AA)
            outside = np.float32(1.0) - inside.astype(np.float32) / np.float32(255.0)
            if float(outside.max()) > 1e-4:
                soft = blur(outside, max(1.0, self.WALL_BLUR_UM * 0.5 * scale))
                opd = opd + 0.95 * soft
                absorb = absorb + 0.38 * soft
                scatter = scatter + 0.85 * np.abs(outside - soft)
        return OpticalPathField(
            opd=np.maximum(opd, 0.0).astype(np.float32), absorb=np.maximum(absorb, 0.0).astype(np.float32),
            scatter=np.maximum(scatter, 0.0).astype(np.float32), scale=float(scale))


class ZernikeEngine(TransmittedOpticsEngine):
    """Shared condenser optics, with this renderer's wave-optical phase contrast.

    The shared phase model is linear in the optical path; rounded-up cells (path well above
    half a wave) need the full wave to come out bright.
    """

    def __init__(self, seed: int, owner):
        super().__init__(seed=seed)
        self._owner = owner              # the simulation, whose renderer is replaced on reset

    def _render_core(self, opd_f, abs_f, scat_f, rgb_abs_f, *, modality, scale, defocus_um, dic_angle_deg, bg_level):
        lenses = getattr(self._owner.renderer, "last_lenses", None)
        body = getattr(self._owner.renderer, "last_body", None)
        if modality != "phase" or lenses is None or lenses.shape != opd_f.shape:
            return super()._render_core(opd_f, abs_f, scat_f, rgb_abs_f, modality=modality, scale=scale,
                                        defocus_um=defocus_um, dic_angle_deg=dic_angle_deg, bg_level=bg_level)
        rel = self._owner.renderer.phase_contrast(opd_f / OPD_PER_RAD, scat_f / SCATTER_GAIN, body, lenses, scale)
        # walls absorb; the cells' own absorption is negligible
        rel = rel * np.exp(-np.maximum(abs_f - 0.10, 0.0))
        if abs(defocus_um) > 0.1:
            rel = blur(rel.astype(np.float32), 0.28 * abs(defocus_um) * np.sqrt(max(scale, 0.25)))
        return (bg_level - 12.0) * rel


_TILES: _Tiles | None = None


def _shared_tiles() -> _Tiles:
    global _TILES
    if _TILES is None:
        _TILES = _Tiles()
    return _TILES
