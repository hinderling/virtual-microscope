"""Cell renderer: from one description of each cell to every optical channel.

Each visible cell is described by a height map (thin margin, soft flank, body that is highest over
the nucleus, sphere or dumbbell when rounded up), a nucleus or its condensed chromosomes, and
organelles.  All channels are read from that same description:

* **phase contrast** (mode 0): the optical path of cytoplasm, nucleus, nucleoli and
  organelles goes through a Zernike model.  The light that the specimen does not diffract
  (a low-pass of the complex wave) is dimmed and shifted by a quarter wave before it
  interferes with the rest.  Halo, shade-off, pale lamellae and the bright appearance of
  round cells (path > half a wave) all follow from that, nothing is painted on.
* **miRFP** (mode 1): H2B, chromatin texture with dark nucleoli, mitotic figures, fragments.
* **mVenus** (mode 2): membrane-bound optoFGFR.  Flat membrane is dim; ruffles, folds, contacts
  and steep flanks hold more membrane per pixel; plus Golgi and endosomes.
* **mScarlet** (mode 4): ERK-KTR concentration x thickness, nucleus against cytoplasm.

Everything that moves inside a cell (organelles, cytosol grain, nuclear outline) is a
fixed random function of simulated time, so rendering needs no state and changes none.  When a cell
divides, its organelles are out of sight (it is round) and texture and expression are inherited, so
that the picture of the two daughters continues that of their mother.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.erk_ktr import cells as cl
from virtual_microscope.backends.erk_ktr import life
from virtual_microscope.backends.erk_ktr import raster as ra
from virtual_microscope.backends.erk_ktr.culture import BLUR_PER_UM, Culture
from virtual_microscope.backends.erk_ktr.life import DYING, MITOSIS, ease
from virtual_microscope.backends.erk_ktr.optics import blur
from virtual_microscope.backends.erk_ktr.raster import N_OUT, N_SHAPE, splat
from virtual_microscope.backends.erk_ktr.textures import Tiles, jiggle, shared_tiles, wander
from virtual_microscope.pipeline.threading_utils import parallel_ranges
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField, TransmittedOpticsEngine

_TWO_PI = 2.0 * np.pi
_ANG = np.arange(N_OUT) * _TWO_PI / N_OUT
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)

# organelles per cell that are followed one by one; the rest is texture (``textures.py``)
N_GRANULE = 46                  # vesicles, lysosomes, lipid droplets
N_GOLGI = 22
N_ENDO = 30
N_FILOPODIA = 16
N_NUCLEOLI = 5
N_REMAINS = 24                  # apoptotic bodies
N_FRAGMENT = 6                  # pieces of an apoptotic nucleus
ROD_BEADS = 6

# optical path (radians at 550 nm)
GRANULE_RAD = 0.42
DROPLET_RAD = 1.2
VACUOLE_RAD = -0.50             # watery vesicles look bright
CHROMOSOME_RAD = 0.75
BODY_RAD = 0.62                 # the smooth body's phase saturates here (shade-off)
FIBRE_RAD = 0.48
OPD_PER_RAD, SCATTER_GAIN = 0.62, 0.8      # units of the shared condenser optics

MOUND_H = 3.9                   # perinuclear height at mean spreading (um)


class _Look:
    """Constant appearance traits of one cell, drawn from its seed."""

    def __init__(self, seed: int):
        rng = np.random.RandomState((int(seed) * 7919 + 17) % (2 ** 32))
        self.key = int(rng.randint(0, 1 << 30))
        # irregular nuclear outline: harmonics 2..6
        sd = np.array([0.040, 0.026, 0.013, 0.007, 0.004]) * rng.gamma(4.0, 0.25)
        self.nuc_h = rng.normal(0.0, 1.0, (5, 2)) * sd[:, None]
        # nucleoli: x, y, long, short radius (in nuclear radii), tilt, density, depth
        k = int(rng.choice([1, 2, 2, 3, 3, 4, 5]))
        nl = np.zeros((N_NUCLEOLI, 7))
        for j in range(k):
            a, d = rng.uniform(0, _TWO_PI), 0.66 * np.sqrt(rng.uniform(0.02, 1.0))
            size = rng.uniform(0.15, 0.27) / k ** 0.3 * (1.0 if j == 0 else rng.uniform(0.45, 0.95))
            nl[j] = (d * np.cos(a), d * np.sin(a), size * rng.uniform(1.0, 1.6), size * rng.uniform(0.7, 1.0),
                     rng.uniform(0, np.pi), rng.uniform(0.6, 1.0), rng.normal(0.0, 0.75))
        self.nucleoli = nl
        self.height = float(np.exp(rng.normal(0.0, 0.16)))
        self.webby = float(rng.uniform(0.70, 1.30))
        # organelles: direction, relative distance nucleus -> edge (crowded near the nucleus),
        # radius (um), density, depth (um)
        n = N_GRANULE
        self.gran = np.column_stack([
            rng.uniform(0, _TWO_PI, n), rng.beta(1.0, 2.5, n) + 0.03, 0.18 + rng.gamma(2.0, 0.08, n).clip(0, 0.5),
            rng.choice([GRANULE_RAD, DROPLET_RAD, VACUOLE_RAD], n, p=[0.62, 0.10, 0.28]) * rng.uniform(0.4, 1.2, n),
            rng.normal(0.0, 0.8, n)])
        self.gran[int(rng.uniform(0.25, 1.0) * n):, 3] = 0.0
        n = N_GOLGI
        self.golgi = np.column_stack([
            rng.normal(0.0, 0.42, n), rng.gamma(2.2, 1.0, n) + 0.3, rng.uniform(0.7, 2.2, n), rng.normal(0.0, 0.7, n),
            rng.uniform(0.35, 1.0, n)])
        n = N_ENDO
        self.endo = np.column_stack([
            rng.uniform(0, _TWO_PI, n), rng.beta(1.0, 1.6, n) + 0.04, rng.uniform(0.15, 0.34, n),
            0.25 + rng.gamma(1.5, 0.28, n).clip(0, 1.6), rng.normal(0.0, 0.8, n)])
        # blebs of a detached cell: direction, width, size
        self.blebs = np.column_stack([rng.uniform(0, _TWO_PI, 11), rng.uniform(0.15, 0.42, 11), rng.uniform(0.55, 1.15, 11)])
        self.blebs[:, 2] *= self.blebs[:, 1]                       # as high as they are wide
        # what is left of it after apoptosis: direction, distance, radius (um); pieces of the nucleus
        n = N_REMAINS
        big = np.arange(n) < 6
        self.remains = np.column_stack([
            rng.uniform(0, _TWO_PI) + np.arange(n) * 2.4 + rng.normal(0.0, 0.5, n),
            np.where(big, rng.uniform(0.25, 0.85, n), rng.uniform(0.45, 1.0, n)),
            np.where(big, rng.uniform(1.8, 3.7, n), (0.5 + rng.gamma(1.3, 0.65, n)).clip(0.5, 2.8))])
        k = int(rng.randint(3, N_FRAGMENT + 1))
        self.fragments = np.column_stack([rng.uniform(0, _TWO_PI, N_FRAGMENT), np.sqrt(rng.uniform(0.05, 1.0, N_FRAGMENT)),
                                          rng.uniform(0.7, 1.7, N_FRAGMENT) * (np.arange(N_FRAGMENT) < k)])
        a = rng.uniform(0, _TWO_PI)
        self.drift = np.array([np.cos(a), np.sin(a)]) * rng.uniform(8.0, 26.0)


def _rounded_square(center_px, half_px: float, corner_px: float, n_arc: int = 24) -> np.ndarray:
    """Polygon of a rounded square, in 1/16 output pixels."""
    cx, cy = center_px
    hx = half_px - corner_px
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 3 * np.pi / 2)):
        ang = np.linspace(a0, a0 + np.pi / 2, n_arc)
        pts.append(np.stack([cx + sx * hx + corner_px * np.cos(ang), cy + sy * hx + corner_px * np.sin(ang)], 1))
    return np.rint(16.0 * np.concatenate(pts)).astype(np.int32)


def _upsample(r: np.ndarray) -> np.ndarray:
    """Periodic Catmull-Rom interpolation of (n, N_VERT) samples to N_OUT directions."""
    out = np.empty((r.shape[0], N_OUT))
    ra.upsample(r, N_OUT // r.shape[1], out)
    return out


_WOBBLE = ((13, 0.16), (19, 0.14), (29, 0.11), (41, 0.09), (57, 0.06))       # (harmonic, amplitude in um)
_WAVE_C = np.array([np.cos(m * _ANG) for m in range(58)])
_WAVE_S = np.array([np.sin(m * _ANG) for m in range(58)])


def _harmonics(a, b, orders) -> np.ndarray:
    """Sum of ``a cos(m x) + b sin(m x)`` for every cell, at the N_OUT directions."""
    m = list(orders)
    return (np.einsum("mc,mk->ck", np.asarray(a, float), _WAVE_C[m]) + np.einsum("mc,mk->ck", np.asarray(b, float), _WAVE_S[m]))


def _lookup(r: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Values of (n, N_OUT) outlines at (n, m) angles."""
    t = (ang / _TWO_PI * N_OUT) % N_OUT
    k = t.astype(np.int64)
    f = t - k
    rows = np.arange(len(r))[:, None]
    return r[rows, k % N_OUT] * (1 - f) + r[rows, (k + 1) % N_OUT] * f


def _oval(a, b, rel, power) -> np.ndarray:
    """Superellipse r(rel): an ellipse for ``power`` 2, a blunt bar for larger ones."""
    return (np.abs(np.cos(rel) / a) ** power + np.abs(np.sin(rel) / b) ** power) ** (-1.0 / power)


class CellRenderer:
    """Draws the wells and the cell population into a camera-sized image."""

    PHASE_BG = 128.0
    RING_T = 0.88               # amplitude transmission of the phase ring
    LENS_GAIN = 1.45            # round cells focus light like ball lenses
    HALO, SHADE = 1.6, 0.10     # thick flanks: light thrown outside, light regained inside
    HALO_PX = 7.0               # width of the phase ring's low-pass (px at 10x)
    PHASE_WALL, PHASE_WALL_EDGE = 88, 205
    WALL_EDGE_UM = 6.0
    WALL_BLUR_UM = 5.0

    # Fluorescence (gray levels at expression 1.0, exposure 50 ms)
    FLUO_BG = 5
    H2B = 112.0
    MEMBRANE = 128.0
    KTR_CYTO_LO, KTR_CYTO_HI = 9.2, 24.0         # per um of cytoplasm
    KTR_NUC_LO, KTR_NUC_HI = 24.0, 124.0
    KTR_MIXED = 14.5                              # per um, without a nuclear envelope

    DIST_SCALE = 1.6            # px per um of the edge-distance grid

    def __init__(self, population: "cl.Population", seed: int = 0):
        self.pop = population
        self.wells = np.asarray(population.wells, dtype=float)
        self.well_half = population.half
        self.corner_radius = population.corner
        self.draw_walls = True
        self.culture = Culture(seed, self.wells, self.well_half, self.corner_radius)
        self.tiles = shared_tiles()
        self._looks: dict[int, _Look] = {}
        self._geom: tuple | None = None
        self._wall_cache: tuple | None = None

    def look(self, i: int) -> _Look:
        """Constant appearance traits of the cell in row ``i`` (created on first sight)."""
        cell = int(self.pop.ids[i])
        lk = self._looks.get(cell)
        if lk is None:
            if len(self._looks) > 4 * self.pop.n + 200:          # forget the dead
                self._looks = {k: v for k, v in self._looks.items() if k in self.pop.row_of}
            lk = self._looks[cell] = _Look(int(self.pop.seeds[i]))
        return lk

    # ── geometry ─────────────────────────────────────────────────────────

    def _visible(self, origin, scale, shape) -> np.ndarray:
        # the pieces of a corpse drift, and small things stick out of every cell
        reach = self.pop.radii.max(axis=1) + np.where(self.pop.state[:, cl.STAGE] == DYING, 30.0, 7.0)
        c = self.pop.centers
        hi = np.asarray(origin) + np.array([shape[1], shape[0]]) / scale
        return np.flatnonzero(np.all((c + reach[:, None] > origin) & (c - reach[:, None] < hi), axis=1))

    def _geometry(self, vis: np.ndarray, t: float) -> dict:
        """Everything the kernels need about the visible cells, in um."""
        p = self.pop
        key = (round(t, 6), p.version, vis.tobytes(), p.centers[vis].tobytes())
        if self._geom is not None and self._geom[0] == key:
            return self._geom[1]
        looks = [self.look(int(i)) for i in vis]
        stack = lambda name: np.array([getattr(lk, name) for lk in looks])
        cen, st, tr, form = p.centers[vis], p.state[vis], p.traits[vis], p.form[vis]
        keys = np.array([lk.key for lk in looks])
        stage, clock, age = st[:, cl.STAGE], st[:, cl.CLOCK], st[:, cl.AGE]
        dying = stage == DYING
        spread = np.clip(st[:, cl.SPREAD], 0.0, 1.0)
        spread = spread * spread * (3.0 - 2.0 * spread)
        r = np.maximum(_upsample(p.radii[vis]), 0.4)

        # fine edge irregularity: nanometre-smooth outlines do not exist
        wob = _harmonics([wander(keys + m, t, 5.0) * a for m, a in _WOBBLE],
                         [wander(keys + 3 * m + 1, t, 5.0) * a for m, a in _WOBBLE], [m for m, _ in _WOBBLE])
        # while a round cell spreads (or lets go) it has a thin margin all around: a fried egg
        sheet = _upsample(p.sheet[vis]).clip(0, 1)
        sheet = np.maximum(sheet, 2.6 * (spread * (1.0 - spread))[:, None])
        r = r + wob * (0.15 + 0.85 * sheet)          # an edge under tension is smooth

        # detached cells are never perfect spheres.  The bumps are a function of place and time, so that
        # two daughters start with the very outline of their mother
        rough = np.minimum(1.0, 1.8 * (1.0 - spread))
        some = np.flatnonzero(rough > 1e-3)
        if len(some):
            x, y = cen[some, 0, None] + r[some] * _COS, cen[some, 1, None] + r[some] * _SIN
            f = 0.062 * self.tiles.bumps(0.17 * x, 0.17 * y, t) + 0.013 * self.tiles.bumps(0.9 * x + 31.0, 0.9 * y, t)
            # (the furrow side of a newborn is still as smooth as the furrow was)
            f *= 1.0 - (1.0 - ease(age[some], 0.0, 5.0))[:, None] * ease(-np.cos(_ANG - st[some, cl.SPINDLE, None]), -0.2, 0.8)
            blebs = stack("blebs")[some]
            room = ease(-_upsample(p.press[vis[some]]), 0.0, 5.0)        # no bleb grows into a neighbour
            boil = np.where(dying, ease(clock, *life.T_BLEB), 0.18 * np.where(stage == MITOSIS, 0.0, ease(age, 1.0, 6.0)))[some]
            for b in range(blebs.shape[1]):
                grown = boil * ease(0.45 + 0.5 * wander(keys[some] + 540 + b, t, 2.8))      # they swell and shrink back
                d = np.abs((_ANG[None, :] - blebs[:, b, 0, None] + np.pi) % _TWO_PI - np.pi)
                f += room * (grown * blebs[:, b, 2])[:, None] * np.exp(-(d / blebs[:, b, 1, None]) ** 4)
            r[some] *= 1.0 + rough[some, None] * f

        # nucleus: irregular oval, slowly wobbling; or a bar of condensed chromosomes
        cond = life.condensation(stage, clock, age)
        segregated = life.segregation(stage, clock)
        plate = np.where(stage == MITOSIS, ease(clock, *life.T_ALIGN), cond)
        collapse = np.where(dying, ease(clock, *life.T_PYKNOSIS), 0.0)
        nuc = p.nuc[vis]
        a, b = tr[:, cl.NUC_A] * form[:, life.F_NUC], tr[:, cl.NUC_B] * form[:, life.F_NUC]
        even = np.sqrt(a * b)
        rounder = np.maximum(0.6 * (1.0 - spread), collapse)
        a, b = a + (even - a) * rounder, b + (even - b) * rounder
        bar = form[:, life.F_LOBE] * (0.60 - 0.08 * segregated - 0.08 * (stage != MITOSIS))
        a, b = a + (bar - a) * plate, b + (1.75 - 0.35 * np.maximum(segregated, stage != MITOSIS) - b) * plate
        ang = st[:, cl.NUC_ANG].copy()
        rel = _ANG[None, :] - ang[:, None]
        nr = (a * b)[:, None] / np.sqrt((b * b)[:, None] + (a * a - b * b)[:, None] * np.square(np.sin(rel)))
        bars = np.flatnonzero(plate > 0.0)
        nr[bars] = _oval(a[bars, None], b[bars, None], rel[bars], 2.0 + 1.2 * plate[bars, None])
        shape_h = stack("nuc_h").reshape(-1, 5, 2) * (1.0 + 1.1 * cond)[:, None, None] * (1.0 - 0.8 * collapse)[:, None, None]
        shape_h *= np.where(stage == MITOSIS, 1.0 - ease(clock, 14.0, 20.0), ease(age, 0.0, 8.0))[:, None, None]
        ca, sa = [], []
        for m in range(5):                     # harmonics in the frame of the nucleus, rotated to the image
            u = shape_h[:, m, 0] + 0.010 * wander(keys + 200 + m, t, 9.0)
            v = shape_h[:, m, 1] + 0.010 * wander(keys + 300 + m, t, 9.0)
            c, s = np.cos((m + 2) * ang), np.sin((m + 2) * ang)
            ca.append(u * c - v * s)
            sa.append(u * s + v * c)
        nr *= 1.0 + _harmonics(ca, sa, range(2, 7))
        # squeezed where the cell is narrow
        px = nuc[:, None, 0] + nr * _COS - cen[:, None, 0]
        py = nuc[:, None, 1] + nr * _SIN - cen[:, None, 1]
        room = _lookup(r, np.arctan2(py, px)) - np.hypot(px, py) - 0.9
        squeezed = np.maximum(nr + np.minimum(room, 0.0) * 0.8, 0.45 * nr)
        if len(nr):
            squeezed = cv2.blur(np.hstack([squeezed[:, -12:], squeezed, squeezed[:, :12]]), (13, 1)).reshape(len(nr), -1)[:, 12:-12]
        nr = nr + (squeezed - nr) * (1.0 - ease(cond, 0.0, 0.5))[:, None]

        envelope = (1.0 - ease(cond, 0.30, 0.75)) * (1.0 - collapse)
        organs = ease(spread, 0.10, 0.95)
        area = 0.5 * (_TWO_PI / N_OUT) * np.sum(r * r, axis=1)
        nominal = np.pi * form[:, life.F_BASE] ** 2
        nref = np.sqrt(tr[:, cl.NUC_A] * tr[:, cl.NUC_B] * st[:, cl.GROWTH])
        shape = np.zeros((len(vis), N_SHAPE))
        # the cell's volume over its spread area
        shape[:, ra.S_MOUND] = (MOUND_H * np.clip((nominal / area) ** 0.7, 0.5, 1.35) * stack("height")
                                * (1.0 + 2.4 * spread * (1.0 - spread)))
        shape[:, ra.S_WIDTH] = nref * 1.05 + 0.30 * np.sqrt(area / np.pi)
        shape[:, ra.S_AXIS], shape[:, ra.S_NUC_ANG] = st[:, cl.AXIS], ang
        shape[:, ra.S_ELONG] = np.sqrt(1.0 + 0.22 * tr[:, cl.ELONG])
        shape[:, ra.S_SPREAD], shape[:, ra.S_ENVELOPE] = spread, envelope
        shape[:, ra.S_ROUND_R], shape[:, ra.S_SOFT] = 1.02 * form[:, life.F_ROUND], 0.7
        shape[:, ra.S_AMOUNT] = np.where(dying, 1.0 - ease(clock, life.T_CRUMBLE[0] + 3.0, life.T_CRUMBLE[1]), 1.0)
        shape[:, ra.S_WEB] = stack("webby") * organs
        shape[:, ra.S_CLEAVE], shape[:, ra.S_SPINDLE] = form[:, life.F_CLEAVE], st[:, cl.SPINDLE]
        shape[:, ra.S_SEP], shape[:, ra.S_LOBE], shape[:, ra.S_NECK] = form[:, life.F_SEP], form[:, life.F_LOBE], form[:, life.F_NECK]

        known = stack("nucleoli").reshape(-1, N_NUCLEOLI, 7)
        nl = np.zeros((len(vis), N_NUCLEOLI, 9))
        nl[..., :6] = known[..., :6]
        k2 = keys[:, None] + 400 + np.arange(N_NUCLEOLI)
        nl[..., 0] += 0.045 * wander(k2, t, 14.0)
        nl[..., 1] += 0.045 * wander(k2 + 50, t, 14.0)
        nl[..., 2:4] *= 1.0 + 0.06 * wander(k2 + 70, t, 11.0)[..., None]
        depth = known[..., 6] + 0.45 * wander(k2 + 90, t, 24.0)       # they lie at different heights
        nl[..., 5] *= (1.0 / (1.0 + 0.55 * depth ** 2)) * (1.0 - ease(cond, 0.05, 0.5))[:, None] * (1.0 - collapse)[:, None]
        nl[..., 6], nl[..., 7] = np.cos(nl[..., 4]), np.sin(nl[..., 4])
        nl[..., 8] = 0.15 + 0.26 * np.abs(depth)

        g = dict(
            vis=vis, looks=looks, keys=keys, cen=cen, r=r, nuc=nuc, nr=nr, nmean=np.maximum(nr.mean(axis=1), 0.3 * nref), shape=shape,
            nucleoli=nl, spread=spread, sheet=sheet, lamel=_upsample(p.lamel[vis]).clip(0, 1),
            joined=_upsample(p.junction[vis]).clip(0, 1), tex=p.tex[vis], golgi=np.arctan2(p.golgi_dirs[vis, 1], p.golgi_dirs[vis, 0]),
            organs=organs, cond=cond, segregated=segregated, collapse=collapse, dying=dying, clock=clock, stage=stage, ang=ang,
            offset=cl.chromatid_offset(form, st), plate=plate, spindle=st[:, cl.SPINDLE], form=form, envelope=envelope,
        )
        self._geom = (key, g)
        return g

    def _edge_distance(self, g: dict, scale: float) -> dict:
        """Distance to the edge (um) on a coarse grid around each cell."""
        s, pad = min(self.DIST_SCALE, max(0.8, 1.1 * scale)), 2.0
        if g.get("dist_scale") == s:
            return g
        cen, r = g["cen"], g["r"]
        x, y = r * _COS, r * _SIN
        org = np.column_stack([x.min(1), y.min(1)]) - pad
        size = np.column_stack([y.max(1), x.max(1)]) + pad - org[:, ::-1]
        dims = np.ceil(size * s).astype(np.int64) + 1
        dist = np.zeros((len(r), *(dims.max(axis=0) if len(r) else (1, 1))), np.float32)
        polys = np.rint(16.0 * s * np.stack([x[:, ::4] - org[:, :1], y[:, ::4] - org[:, 1:]], -1)).astype(np.int32)
        for i in range(len(r)):
            h, w = dims[i]
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [polys[i]], 1, shift=4)
            d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            dist[i, :h, :w] = cv2.GaussianBlur(np.maximum(d - 0.5, 0.0), (5, 5), 1.3) / s
        g.update(dist=dist, dist_org=org + cen, dist_shape=dims, dist_scale=s)
        return g

    def _organelles(self, g: dict, table: str, t: float):
        """World positions of one organelle class: caged Brownian motion around the nucleus."""
        tab = np.array([getattr(lk, table) for lk in g["looks"]])
        m = tab.shape[1]
        keys = g["keys"][:, None] + 1000 * (1 + len(table)) + 37 * np.arange(m)
        ang = tab[..., 0] + g["ang"][:, None] + 0.10 * wander(keys + 7, t, 22.0)
        frac = np.clip(tab[..., 1] + 0.05 * wander(keys + 11, t, 26.0), 0.0, 1.0)
        # room between nucleus and edge in that direction, seen from the nucleus
        off = g["nuc"] - g["cen"]
        px, py = np.cos(ang), np.sin(ang)
        edge = _lookup(g["r"], np.arctan2(off[:, 1, None] + 8.0 * py, off[:, 0, None] + 8.0 * px))
        edge = edge - (off[:, 0, None] * px + off[:, 1, None] * py)
        inner = _lookup(g["nr"], ang) + 0.5
        reach = np.minimum(edge - 1.5, inner + 1.85 * g["nmean"][:, None])
        rad = np.minimum(inner, reach) + frac * np.maximum(reach - inner, 0.0)
        pos = g["nuc"][:, None, :] + rad[..., None] * np.stack([px, py], -1) + jiggle(keys, t)
        return tab, keys, ang, pos

    # ── small structures ─────────────────────────────────────────────────

    @staticmethod
    def _splats(img, origin, scale, pos, radius, density, depth=0.0, psf_um=0.16):
        """Blobs of ``radius`` um; density is conserved when they blur."""
        s2 = np.square(radius) * 0.45 * np.ones(pos.shape[:-1])
        sig2 = s2 + psf_um ** 2 + np.square(0.22 * np.asarray(depth)) + (0.42 / scale) ** 2
        amp = np.broadcast_to(density * s2 / sig2, pos.shape[:-1]).ravel().astype(np.float64)
        xy = ((pos - origin) * scale).reshape(-1, 2)
        on = amp != 0.0
        splat(img, xy[on], (np.sqrt(sig2) * scale).ravel()[on], amp[on])

    def _rods(self, img, origin, scale, pos, ang, length, bend, radius, density, depth=0.0):
        """Bent rods as chains of blobs."""
        u = np.linspace(-0.5, 0.5, ROD_BEADS)
        a = ang[..., None] + bend[..., None] * u * 1.6
        xy = pos[..., None, :] + (length[..., None] * u)[..., None] * np.stack([np.cos(a), np.sin(a)], -1)
        self._splats(img, origin, scale, xy, radius, np.broadcast_to(np.asarray(density)[..., None], xy.shape[:-1]),
                     np.broadcast_to(np.asarray(depth)[..., None], xy.shape[:-1]))

    def _threads(self, origin, scale, shape, weight) -> np.ndarray:
        """Retraction fibres, in bundles from old adhesions to the edge that left them, and the bridges between sisters.

        ``weight``: brightness of the threads of every cell of the population.
        """
        p = self.pop
        img = np.zeros(shape, np.float32)
        lo, hi = np.asarray(origin) - 50.0, np.asarray(origin) + np.array([shape[1], shape[0]]) / scale + 50.0
        near = lambda xy: np.all((xy > lo) & (xy < hi), axis=-1)
        lines = []                              # start, end, sag, strength, weight along the thread
        on = np.flatnonzero(near(p.fibre_xy))
        if len(on):
            strength, length = p.fibre_strength()[on], p.fibre_length()[on]
            for (ax, ay), c, s, ln in zip(p.fibre_xy[on], p.fibre_cell[on], strength, length):
                if s > 0.01 and ln > 0.05:
                    d = p.centers[c] - (ax, ay)
                    d /= max(float(np.hypot(*d)), 1e-6)
                    s *= weight[int(c)] * min(1.0, ln / 2.0)
                    for q, share in enumerate((0.62, 0.42, 0.30, 0.22)):      # a bundle of unequal strands
                        h = np.sin((ax * 1.7 + ay) * (1.0 + 2.3 * q) + np.arange(4) * 2.1 + q)
                        start = np.array([ax - 1.5 * q * h[0] * d[1], ay + 1.5 * q * h[0] * d[0]]) + d * ln * 0.28 * q * h[1] ** 2
                        end = np.array([ax - 0.9 * q * h[2] * d[1], ay + 0.9 * q * h[2] * d[0]]) + d * (ln + 0.8)
                        lines.append((start, end - start, 0.07 * h[3], share * s, 1.0))
        for a, b, age in p.bridges:
            i, j = p.row_of[int(a)], p.row_of[int(b)]
            if not near(p.centers[i]):
                continue
            d = p.centers[j] - p.centers[i]
            gap = max(float(np.hypot(*d)), 1e-6)
            d /= gap
            e = p.edge_towards(np.array([i, j]), p.centers[[j, i]])
            ln = gap - e.sum()
            s = float((1.0 - ease(age, 0.55 * life.BRIDGE_LIFE, life.BRIDGE_LIFE)) * (1.0 - ease(ln, 14.0, 30.0)))
            if ln > 0.0 and s > 0.01:
                start = p.centers[i] + d * (e[0] - 0.8)
                lines.append((start, d * (ln + 1.6), 0.04 * np.sin(a), 1.7 * s * weight[i], 0.0))
        for i in np.flatnonzero((p.form[:, life.F_CLEAVE] > 0.0) & near(p.centers)):          # the same bridge before the sisters part
            s = float(ease(life.furrow(p.state[i, cl.STAGE], p.state[i, cl.CLOCK]), 0.75, 1.0))
            if s > 0.01:
                d = np.array([np.cos(p.state[i, cl.SPINDLE]), np.sin(p.state[i, cl.SPINDLE])])
                ln = 2.0 * max(p.form[i, life.F_SEP] - p.form[i, life.F_LOBE], 0.0)
                lines.append((p.centers[i] - d * (0.5 * ln + 0.8), d * (ln + 1.6), 0.0, 1.7 * s * weight[int(i)], 0.0))
        for (x, y), d, sag, s, foot in lines:
            ln = float(np.hypot(*d))
            m = max(3, int(ln * min(scale, 3.0) * 1.2))
            u = (np.arange(m) + 0.5) / m
            bend = sag * np.sin(np.pi * u)
            pts = np.column_stack([x + u * d[0] - bend * d[1], y + u * d[1] + bend * d[0]])
            sig = np.sqrt((0.16 * scale) ** 2 + 0.45 ** 2)
            per = s * 0.34 * scale * ln * scale / m / (2.5 * sig * sig) * (0.7 + 0.5 * (1 - u) * foot)
            splat(img, (pts - origin) * scale, np.full(m, sig), per)
            knot = np.array([[x, y]]) if foot else np.array([[x + 0.5 * d[0], y + 0.5 * d[1]]])     # old adhesion, midbody
            splat(img, (knot - origin) * scale, np.array([max(0.4 * scale, 0.5)]), np.array([0.8 * s * min(1.0, scale)]))
        return img

    def _filopodia(self, g, t, origin, scale, shape, weight) -> np.ndarray:
        """Microspikes: short, slightly bent hairs, rooted in the margin, that grow and are withdrawn within seconds."""
        img = np.zeros(shape, np.float32)
        slot = np.arange(N_FILOPODIA)
        keys = g["keys"][:, None] + 8100 + 29 * slot
        ang = (slot + 0.5 * wander(keys, 0.0, 1.0) + 0.35 * wander(keys + 1, t, 30.0)) * _TWO_PI / N_FILOPODIA
        k = (ang / _TWO_PI * N_OUT).astype(np.int64) % N_OUT
        row = np.arange(len(k))[:, None]
        length = 4.0 * np.clip(wander(keys + 2, t, 7.0) - 0.45, 0.0, 1.3) * (1.0 - g["joined"][row, k]) * g["organs"][:, None]
        on = length > 0.15
        if not on.any():
            return img
        ang, length, edge = ang[on], length[on], _lookup(g["r"], ang)[on]
        cen, lean = np.broadcast_to(g["cen"][:, None], (*on.shape, 2))[on], 0.35 * wander(keys[on] + 3, t, 12.0)
        m = max(3, int(6.0 * min(scale, 3.0)))
        u = (np.arange(m) + 0.5) / m
        inner = np.minimum(1.6, 0.4 + length)                      # part of the hair that lies in the margin
        root = cen + (edge - inner)[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
        length = length + inner
        way = np.column_stack([np.cos(ang + lean), np.sin(ang + lean)]) * length[:, None]
        side = np.column_stack([-way[:, 1], way[:, 0]])
        bend = 0.16 * wander(keys[on] + 4, t, 9.0) + 0.05 * wander(keys[on] + 5, t, 3.5)
        bow = bend[:, None] * u * u + 0.05 * wander(keys[on] + 6, t, 5.0)[:, None] * np.sin(5.0 * u)
        pts = root[:, None] + u[None, :, None] * way[:, None] + bow[..., None] * side[:, None]
        sig = np.sqrt((0.13 * scale) ** 2 + 0.45 ** 2)
        amp = 0.20 * scale * length[:, None] * scale / m / (2.5 * sig * sig) * (1.0 - 0.6 * u) * np.minimum(1.0, (length - inner)[:, None])
        amp *= np.broadcast_to(np.asarray(weight, float)[:, None], on.shape)[on][:, None]
        splat(img, ((pts - origin) * scale).reshape(-1, 2), np.full(pts.shape[0] * m, sig), amp.ravel())
        return img

    def _remains(self, g, t):
        """Apoptotic bodies: what a dead cell crumbles into and how it floats off."""
        i = np.flatnonzero(g["dying"] & (g["clock"] > life.T_CRUMBLE[0] - 3.0))
        if not len(i):
            return None
        tab = np.array([g["looks"][k].remains for k in i])
        keys = g["keys"][i, None] + 7000 + 13 * np.arange(N_REMAINS)
        clock = g["clock"][i, None]
        up = ease(clock, *life.T_LIFT)
        radius = 0.90 * g["r"][i].mean(axis=1)[:, None] * tab[..., 1] * (1.0 + 0.5 * up)
        pos = g["cen"][i, None] + radius[..., None] * np.stack([np.cos(tab[..., 0]), np.sin(tab[..., 0])], -1)
        pos = pos + jiggle(keys, t) * (0.6 + 2.5 * up)[..., None]
        pos = pos + np.array([g["looks"][k].drift for k in i])[:, None] * (up ** 1.5)[..., None]
        z = 34.0 * up + 1.2 * np.abs(wander(keys + 3, t, 20.0))
        sigma = np.hypot(0.55 * tab[..., 2], BLUR_PER_UM * z)
        weight = ease(clock, life.T_CRUMBLE[0] - 3.0, life.T_CRUMBLE[1] - 3.0) * (1.0 - ease(up, 0.75, 1.0)) * np.square(0.55 * tab[..., 2] / sigma)
        return i, pos, sigma, weight, tab[..., 2]

    def _draw_remains(self, img, g, t, origin, scale, amount):
        rest = self._remains(g, t)
        if rest is not None:
            i, pos, sigma, weight, size = rest
            splat(img, ((pos - origin) * scale).reshape(-1, 2), np.hypot(sigma * scale, 0.45).ravel(),
                  (weight * size * np.broadcast_to(amount, len(g["vis"]))[i, None]).ravel())

    def _bodies(self, g, mode, origin, scale, shape, level, t):
        out, aux = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        base = np.zeros(shape if mode == 0 else (1, 1), np.float32)
        fine, coarse = self.tiles.cytosol(t, scale)
        g = self._edge_distance(g, scale)
        args = (mode, out, aux, base, float(scale), np.asarray(origin, float), g["cen"], g["r"], g["sheet"], g["lamel"], g["joined"],
                g["dist"], g["dist_org"], float(g["dist_scale"]), g["dist_shape"], g["nuc"], g["nr"], g["nucleoli"], g["shape"],
                level, g["tex"], self.tiles.web_layers(g["keys"], t), fine, coarse, self.tiles.fixed("chromatin", scale),
                self.tiles.fixed("ridges", scale), self.tiles.fixed("web", scale), fine.shape[0] / Tiles.WORLD, float(t))
        parallel_ranges(shape[0], ra.draw_cells, *args, min_per_worker=32)
        return out, aux, base

    def _chromatin(self, img, g, origin, scale, shape, level, t, only_condensed=False):
        """Nuclei, mitotic figures and nuclear fragments."""
        cond, collapse, q = g["cond"], g["collapse"], g["segregated"]
        broken = np.where(g["dying"], ease(g["clock"], *life.T_FRAGMENT), 0.0)
        # DNA is conserved: the more compact, the brighter
        bright = level * (1.0 + 0.75 * cond + 0.8 * collapse) * (1.0 - broken)
        if only_condensed:
            bright = bright * np.maximum(1.0 - g["envelope"], 0.0)
        two = np.flatnonzero(q > 0.0)
        apart = np.ones(len(cond))
        apart[two] = 0.5 + 0.5 * ease(q[two], 0.08, 0.5)
        u = np.column_stack([np.cos(g["spindle"]), np.sin(g["spindle"])]) * g["offset"][:, None]
        rows = np.concatenate([np.arange(len(cond)), two])
        pos = np.concatenate([g["nuc"] + u, (g["nuc"] - u)[two]])
        pos[g["stage"][rows] == MITOSIS] += (g["cen"] - g["nuc"])[rows][g["stage"][rows] == MITOSIS] * q[rows][g["stage"][rows] == MITOSIS, None]
        tex = g["tex"][rows] + np.concatenate([u, -u[two]])
        nr = g["nr"][rows]
        ragged = np.flatnonzero(g["plate"][rows] > 0.02)         # chromosome arms stick out of a mitotic figure
        if len(ragged):
            x, y = tex[ragged, 0, None] + nr[ragged] * _COS, tex[ragged, 1, None] + nr[ragged] * _SIN
            nr[ragged] *= 1.0 + 0.13 * g["plate"][rows][ragged, None] * self.tiles.bumps(2.0 * x, 2.0 * y, t)
        texture = 0.17 + 0.30 * np.sin(np.pi * np.clip(cond, 0, 1)) - 0.07 * collapse
        dome = 0.55 + 0.2 * cond
        fine, coarse = self.tiles.cytosol(t, scale)
        args = (img, float(scale), np.asarray(origin, float), pos, nr, g["nucleoli"][rows], g["ang"][rows], (bright * apart)[rows],
                texture[rows], dome[rows], tex, coarse, self.tiles.fixed("chromatin", scale),
                coarse.shape[0] / Tiles.WORLD)
        parallel_ranges(shape[0], ra.draw_nuclei, *args, min_per_worker=64)
        i = np.flatnonzero(broken > 0.0)
        if len(i):
            tab = np.array([g["looks"][k].fragments for k in i])
            up = ease(g["clock"][i, None], *life.T_LIFT)
            reach = (0.8 + 2.9 * broken[i, None] + 3.0 * up) * tab[..., 1]
            keys = g["keys"][i, None] + 7300 + 13 * np.arange(N_FRAGMENT)
            at = g["nuc"][i, None] + reach[..., None] * np.stack([np.cos(tab[..., 0]), np.sin(tab[..., 0])], -1)
            at = at + jiggle(keys, t) * (0.6 + 2.0 * up)[..., None]
            at = at + np.array([g["looks"][k].drift for k in i])[:, None] * (up ** 1.5)[..., None]
            sigma = np.hypot(0.62 * np.maximum(tab[..., 2], 0.1), BLUR_PER_UM * 34.0 * up)
            amp = 1.9 * level[i, None] * broken[i, None] * np.square(0.62 * tab[..., 2] / sigma) * (1.0 - ease(up, 0.75, 1.0))
            splat(img, ((at - origin) * scale).reshape(-1, 2), np.hypot(sigma * scale, 0.45).ravel(), amp.ravel())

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
        """Phase contrast without cells: stained plastic floor, dark walls, bright softened edge (cached)."""
        key = (round(float(origin[0]), 3), round(float(origin[1]), 3), round(scale, 6), shape, self.draw_walls)
        if self._wall_cache is None or self._wall_cache[0] != key:
            img = np.full(shape, self.PHASE_BG, np.float32)
            if self.draw_walls:
                polys = self._well_polygons(origin, scale, shape)
                img8 = np.full(shape, self.PHASE_WALL, np.uint8)
                if polys:
                    cv2.fillPoly(img8, polys, int(self.PHASE_BG), lineType=cv2.LINE_AA, shift=4)
                    cv2.polylines(img8, polys, True, self.PHASE_WALL_EDGE,
                                  max(1, int(round(self.WALL_EDGE_UM * scale))), lineType=cv2.LINE_AA, shift=4)
                img = blur(img8.astype(np.float32), self.WALL_BLUR_UM * scale)
            film = self.tiles.fixed("film", scale)
            k = film.shape[0] / Tiles.WORLD
            jj, ii = np.meshgrid((np.arange(shape[1]) / scale + origin[0]) * k, (np.arange(shape[0]) / scale + origin[1]) * k)
            n = film.shape[0]
            spots = cv2.remap(np.pad(film, (0, 1), mode="wrap"), (jj % n).astype(np.float32), (ii % n).astype(np.float32), cv2.INTER_LINEAR)
            self._wall_cache = (key, img * (1.0 + 0.0065 * spots))
        return self._wall_cache[1]

    # ── channels ─────────────────────────────────────────────────────────

    def _optical_path(self, origin, scale, shape, t):
        """(phase in rad, scatter density, phase of the smooth bodies, light focused by round objects)."""
        vis = self._visible(origin, scale, shape)
        lens = np.zeros(shape, np.float32)
        if len(vis):
            g = self._geometry(vis, t)
            phi, scat, body = self._bodies(g, 0, origin, scale, shape, np.zeros((len(vis), 2)), t)
            if scale >= 0.35:
                tab, _, _, pos = self._organelles(g, "gran", t)
                on = g["organs"][:, None]
                self._splats(phi, origin, scale, pos, tab[..., 2], tab[..., 3] * on, tab[..., 4])
                self._splats(scat, origin, scale, pos, tab[..., 2], np.abs(tab[..., 3]) * on * 0.6, tab[..., 4])
            self._chromatin(phi, g, origin, scale, shape, np.full(len(vis), 0.5 * CHROMOSOME_RAD), t, only_condensed=True)
            threads = self._threads(origin, scale, shape, np.ones(self.pop.n))
            if scale >= 0.8:
                threads += self._filopodia(g, t, origin, scale, shape, np.full(len(vis), 0.4))
            phi += FIBRE_RAD * threads
            scat += 0.3 * threads
            self._draw_remains(phi, g, t, origin, scale, 0.46)
            self._draw_remains(body, g, t, origin, scale, 0.34)
            self._draw_remains(lens, g, t, origin, scale, 0.12)
            self._ball_lenses(lens, g, origin, scale)
        else:
            phi, scat, body = (np.zeros(shape, np.float32) for _ in range(3))
        xy, sigma, path, shine, _ = self.culture.blobs(origin, scale, shape, t)
        px, xy = np.hypot(sigma * scale, 0.45), (xy - origin) * scale
        dim = np.square(sigma * scale / px)
        splat(phi, xy, px, 1.6 * path * dim)
        splat(scat, xy, px, np.abs(path) * dim)
        splat(lens, xy, px, shine * dim)
        return phi, scat, body, lens

    def _ball_lenses(self, img, g, origin, scale) -> None:
        """Light concentrated in the middle of rounded-up cells, one spot per lobe of a dividing one."""
        flat = 1.0 - g["spread"]
        i = np.flatnonzero(flat > 0.01)
        if not len(i):
            return
        amp = ease(flat[i], 0.0, 0.75) * g["shape"][i, ra.S_AMOUNT] * (1.0 - 0.35 * g["collapse"][i])
        split = np.where(g["stage"][i] == MITOSIS, 1.0, 0.0)
        r = np.where(split > 0.0, g["form"][i, life.F_LOBE], np.minimum(1.08 * g["r"][i].mean(axis=1), g["form"][i, life.F_ROUND]))
        sep = g["form"][i, life.F_SEP] * split
        u = np.column_stack([np.cos(g["spindle"][i]), np.sin(g["spindle"][i])]) * sep[:, None]
        each = 0.5 + 0.5 * ease(sep / np.maximum(r, 1e-6), 0.1, 0.95)
        c = g["cen"][i]
        for sign in (1.0, -1.0):
            at = (c + sign * u - origin) * scale
            splat(img, at, 0.62 * r * scale, 0.85 * amp * np.where(split > 0.0, each, 0.5))
            # light spilt to one side: the condenser is never perfectly centred
            splat(img, at + np.array([0.18, -0.14]) * (r * scale)[:, None], 1.05 * r * scale, 0.15 * amp * np.where(split > 0.0, each, 0.5))

    def phase_contrast(self, phi, scat, body, lenses, scale) -> np.ndarray:
        """Phase-contrast image relative to the empty field.

        ``body`` is the part of the path ``phi`` that belongs to the smooth cell body.  The ring
        cannot tell wide, thick objects from background (shade-off), so that part saturates,
        while small structures keep their contrast; the light it loses is the halo.
        """
        phi, steep = ra.saturate(phi, body, BODY_RAD)
        rel = self._zernike(phi, scale)
        glow = 0.65 * blur(steep, 1.6 * scale + 0.5) + 0.75 * blur(steep, 5.0 * scale + 0.5)
        inner = phi - blur(phi, 2.5 * scale) if lenses.any() else phi          # organelles, blurred by the round body
        return ra.compose_phase(rel, inner, body, glow, lenses, scat, self.HALO, self.SHADE, self.LENS_GAIN)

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
            rel = self.phase_contrast(*self._optical_path(origin, scale, shape, t), scale)
            return self._well_background(origin, scale, shape) * rel

        img = np.zeros(shape, np.float32)
        vis = self._visible(origin, scale, shape)
        if len(vis):
            img = self._fluorescence(img, mode, vis, origin, scale, shape, t)
        # dead material fluoresces in every channel, least in the far red
        xy, sigma, _, _, glow = self.culture.blobs(origin, scale, shape, t)
        px = np.hypot(sigma * scale, 0.45)
        splat(img, (xy - origin) * scale, px, {1: 0.35, 2: 1.0, 4: 0.8}.get(mode, 0.0) * glow * np.square(sigma * scale / px))
        return self.FLUO_BG + np.maximum(img, 0.0)

    def _fluorescence(self, img, mode, vis, origin, scale, shape, t) -> np.ndarray:
        g = self._geometry(vis, t)
        tr = self.pop.traits[vis]
        if mode == 1:
            self._chromatin(img, g, origin, scale, shape, tr[:, cl.EXPR_H2B] * self.H2B, t)
            return img
        level = np.zeros((len(vis), 2))
        if mode == 2:
            level[:, 0] = tr[:, cl.EXPR_FGFR] * self.MEMBRANE
            img, _, _ = self._bodies(g, mode, origin, scale, shape, level, t)
            lv = (level[:, 0] * g["organs"])[:, None]
            if scale >= 0.35:
                tab, keys, _, _ = self._organelles(g, "golgi", t)
                ang = g["golgi"][:, None] + tab[..., 0] + 0.08 * wander(keys, t, 15.0)
                rad = _lookup(g["nr"], ang) + tab[..., 1]
                pos = g["nuc"][:, None] + rad[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1) + 0.8 * jiggle(keys, t)
                turn = ang + np.pi / 2 + tab[..., 3]
                self._rods(img, origin, scale, pos, turn, tab[..., 2], 0.6 * tab[..., 3], 0.34, 0.36 * lv * tab[..., 4])
                tab, _, _, pos = self._organelles(g, "endo", t)
                self._splats(img, origin, scale, pos, tab[..., 2], 0.9 * lv * tab[..., 3], tab[..., 4])
                img += self._filopodia(g, t, origin, scale, shape, 0.45 * level[:, 0])
            img += self._threads(origin, scale, shape, 0.40 * self.MEMBRANE * self.pop.traits[:, cl.EXPR_FGFR])
            self._draw_remains(img, g, t, origin, scale, 0.30 * level[:, 0])
            return img
        a = self.pop.signals[vis, cl.SIG_KTR]
        e = tr[:, cl.EXPR_KTR]
        # without a nuclear envelope the reporter is everywhere, whatever ERK does
        cyto = self.KTR_CYTO_LO + a * (self.KTR_CYTO_HI - self.KTR_CYTO_LO)
        level[:, 0] = e * (self.KTR_MIXED + (cyto - self.KTR_MIXED) * g["envelope"])
        level[:, 1] = e * (self.KTR_NUC_HI - a * (self.KTR_NUC_HI - self.KTR_NUC_LO))
        img, _, _ = self._bodies(g, mode, origin, scale, shape, level, t)
        self._chromatin(img, g, origin, scale, shape, -2.4 * level[:, 0], t, only_condensed=True)      # chromosomes exclude it
        if scale >= 0.8:                                    # and so do vesicles
            tab, _, _, pos = self._organelles(g, "gran", t)
            self._splats(img, origin, scale, pos, tab[..., 2],
                         -1.4 * (level[:, 0] * g["organs"])[:, None] * np.minimum(np.abs(tab[..., 3]), 1.0), tab[..., 4])
        self._draw_remains(img, g, t, origin, scale, 1.3 * level[:, 0])
        return img

    def transmitted_fields(self, origin, scale: float, shape: tuple[int, int], t: float = 0.0) -> OpticalPathField:
        """The same optical path for the shared condenser optics (brightfield, phase, DIC, darkfield)."""
        origin = np.asarray(origin, dtype=np.float64)
        phi, scat, self.last_body, self.last_lenses = self._optical_path(origin, scale, shape, t)
        opd = OPD_PER_RAD * phi
        absorb = 0.05 * phi
        scatter = SCATTER_GAIN * scat
        if self.draw_walls:
            inside = np.zeros(shape, np.uint8)
            polys = self._well_polygons(origin, scale, shape)
            if polys:
                cv2.fillPoly(inside, polys, 255, lineType=cv2.LINE_AA, shift=4)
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
