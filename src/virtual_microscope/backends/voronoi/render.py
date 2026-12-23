"""Turns the state of the sheet into what the camera sees, for the current field of view only.

One geometry pass finds the cell under every pixel, its distance to the junction and the nuclei;
the channels are then shaded from the same layers, so they always agree with each other:

* phase contrast from the optical path through cells, organelles and debris (Zernike's formula),
* DAPI from chromatin, single chromosomes and the DNA of dead cells,
* E-cadherin from the junctional belt, the leaning lateral walls below it and endosomes.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from virtual_microscope.backends.voronoi import kernels as kn
from virtual_microscope.backends.voronoi.mechanics import ELL, PATCH
from virtual_microscope.backends.voronoi.tissue import (
    ANAPHASE, DROPLET, ENDOSOME, GRANULE, MITO, N_ANG, N_CHR, N_NUCL, N_ORG, SHRINK, Epithelium, LivingNoise, smooth)
from virtual_microscope.pipeline.image_utils import fast_blur

TILE = 256
TILE_PX = 4.0              # texture samples per um
THREAD_PX = 8.0            # the same for the mitochondria, which are finer
RING_OPEN = 1.35           # half width of the open contractile ring / cell radius

# Phase contrast
HALO_UM = (6.0, 21.0)      # the halo has a narrow core and a wide skirt (size of the phase ring)
RING_T = 0.50              # amplitude transmission of the phase ring
GLEAM = 2.6                # refracted light in the middle of a round cell
BODY = 1.30                # path through the middle of a round cell (rad)
HALO = 0.30                # glow of a round cell on the sheet around it
DARKEST = (0.64, 0.20)     # the path of the sheet levels off from here, within this room (rad)
F32 = np.float32


def _soft(x):
    """Rises like ``x`` between 0 and 1 and levels off smoothly at both ends."""
    return smooth(0.25 + 0.5 * np.asarray(x))


class Textures:
    """Cytoplasm and chromatin: grain that churns in place.  Part of the state, not of the drawing."""

    def __init__(self, seed: int):
        self.fine = LivingNoise(TILE, ((1.7, 1.0), (3.2, 0.8)), 16.0, seed * 7 + 2)
        self.coarse = LivingNoise(TILE, ((6.0, 1.0), (13.0, 0.9)), 45.0, seed * 7 + 3)
        self.chroma = LivingNoise(TILE, ((1.9, 0.8), (4.2, 1.0)), 70.0, seed * 7 + 4)
        self.dish = self.fine.base                               # does not change

    def step(self, dt: float) -> None:
        for t in (self.fine, self.coarse, self.chroma):
            t.step(dt)


@lru_cache(maxsize=1)
def _thread_tile() -> np.ndarray:
    """Periodic picture of a mitochondrial network: short, bent filaments of different darkness."""
    rng = np.random.default_rng(4711)
    size, n, ds = 512, 1050, 0.07                                # samples, filaments, step (um)
    xy = rng.uniform(0.0, size / THREAD_PX, (n, 2))
    ang, turn = rng.uniform(0.0, 2.0 * math.pi, n), rng.normal(0.0, 0.5, n)
    long, dark = np.clip(rng.lognormal(0.75, 0.55, n), 0.5, 7.0), rng.uniform(0.35, 1.0, n)
    out = np.zeros((size, size), F32)
    for i in range(int(7.0 / ds)):
        on = i * ds < long
        taper = np.minimum(np.minimum(i * ds, long - i * ds) / 0.25, 1.0)[on]
        p = xy[on] * THREAD_PX
        a = np.floor(p).astype(int)
        f = p - a
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):          # share of the four samples around the point
            v = np.abs(1 - ox - f[:, 0]) * np.abs(1 - oy - f[:, 1])
            np.maximum.at(out, ((a[:, 1] + oy) % size, (a[:, 0] + ox) % size), (dark[on] * taper * np.sqrt(v)).astype(F32))
        turn += rng.normal(0.0, 0.30, n) - 0.10 * turn           # filaments meander
        ang += turn * ds
        xy += ds * np.column_stack([np.cos(ang), np.sin(ang)])
    wide = cv2.GaussianBlur(np.pad(out, 16, mode="wrap"), (0, 0), 0.15 * THREAD_PX)[16:-16, 16:-16]
    return np.minimum(wide * F32(0.95 / np.quantile(wide, 0.995)), 1.2).astype(F32)


@lru_cache(maxsize=8)
def _threads(s: float, blur: float) -> tuple[np.ndarray, float]:
    """The network as it is resolved at ``s`` pixels per um and ``blur`` um out of focus; its samples per um."""
    sigma = math.hypot(0.40 * THREAD_PX / s, blur * THREAD_PX)
    if sigma < 0.5:
        return _thread_tile(), THREAD_PX
    p = int(3 * sigma) + 1
    tile = cv2.GaussianBlur(np.pad(_thread_tile(), p, mode="wrap"), (0, 0), sigma)[p:-p, p:-p]
    f = 4 if sigma > 3.0 else 2 if sigma > 1.5 else 1            # a smaller tile is faster to read
    return tile[::f, ::f].copy(), THREAD_PX / f


def _resolved(tile: np.ndarray, s: float, extra: float = 0.0) -> np.ndarray:
    """What is left of a texture at ``s`` pixels per um: details below a pixel average out."""
    sigma = math.hypot(0.45 * TILE_PX / s, extra * TILE_PX)
    if sigma < 0.5:
        return tile
    p = int(3 * sigma) + 1
    big = cv2.copyMakeBorder(tile, p, p, p, p, cv2.BORDER_WRAP)
    return cv2.GaussianBlur(big, (0, 0), sigma)[p:-p, p:-p].copy()


class View:
    """Layers of one field of view.  ``(ox, oy)`` is its corner in the world (um), ``s`` px per um."""

    def __init__(self, tis: Epithelium, tex: Textures, debris, ox, oy, s, h, w, focus, ecad_on, dna_on):
        self.t, self.tex, self.debris = tis, tex, debris
        self.ox, self.oy, self.s, self.h, self.w, self.focus = float(ox), float(oy), float(s), int(h), int(w), float(focus)
        self.ecad_on, self.dna_on = ecad_on, dna_on
        self._path = None
        self._copies()
        self._table()
        self._geometry()
        self._nuclei()

    # ── Geometry ──

    def _copies(self) -> None:
        """All periodic images of cells that touch the view."""
        t = self.t
        k = t.live
        step = 1.0 / (self.s * t.h)                               # nodes per pixel
        wide, tall = self.w * step, self.h * step
        x0 = t.px0[k] + t.box[k, 2] - self.ox / t.h
        x1 = t.px0[k] + t.box[k, 3] - self.ox / t.h
        y0 = t.py0[k] + t.box[k, 0] - self.oy / t.h
        y1 = t.py0[k] + t.box[k, 1] - self.oy / t.h
        slots, u0, v0 = [], [], []
        for a in range(int(np.floor(-x1.max() / t.nx)), int(np.ceil((wide - x0.min()) / t.nx)) + 1):
            for b in range(int(np.floor(-y1.max() / t.ny)), int(np.ceil((tall - y0.min()) / t.ny)) + 1):
                ok = (x1 + a * t.nx > 0) & (x0 + a * t.nx < wide) & (y1 + b * t.ny > 0) & (y0 + b * t.ny < tall)
                q = k[ok]
                slots.append(q)
                u0.append(self.ox / t.h + 0.5 * step - t.px0[q] - a * t.nx)
                v0.append(self.oy / t.h + 0.5 * step - t.py0[q] - b * t.ny)
        self.slot = np.concatenate(slots)
        self.u0, self.v0 = np.concatenate(u0), np.concatenate(v0)
        self.step = step
        self.seen, self.which = np.unique(self.slot, return_inverse=True)
        # Centroids in pixels (pixel x covers x .. x + 1)
        self.cx = (t.mx[self.slot] - self.u0) / step + 0.5
        self.cy = (t.my[self.slot] - self.v0) / step + 0.5

    def _table(self) -> None:
        """Everything the shading kernels need to know about each cell."""
        t, k = self.t, self.seen
        tab = self.table = np.zeros((t.cap, kn.N_COL), F32)
        tab[:, kn.SISTER], tab[:, kn.RING] = -1, -9.0
        if len(k) == 0:
            return
        pos = t.position(k)
        area = np.maximum(t.area(k), 4.0)
        r_cell = np.sqrt(area / math.pi)
        rnd = t.roundness(k)
        tab[k, kn.CX], tab[k, kn.CY] = pos.T
        # Without cadherins the cells contract into domes
        tab[k, kn.ROUND] = rnd = np.maximum(rnd, 0.26 * smooth(t.egta))
        # Squeezed cells are tall and dome, stretched ones lie flat; patches of the sheet differ too
        volume = t.bulk[k] * t.base[k] * t._growth(k)
        tall = (volume * t.a_ref / area) ** 0.45 * (1.0 + 0.20 * t.relief(*pos.T))
        # (0.1 rad are 40 grey levels: thickness must leave room for what the cells contain)
        tab[k, kn.HEIGHT] = (0.72 + 0.21 * _soft((tall - 0.62) / 0.48)) * (1.0 - 0.10 * t.egta)
        tab[k, kn.BULGE] = _soft((tall - 0.70) / 0.55 + t.skin[k, 3] + 0.10 * t.wave[k, 1])
        tab[k, kn.LIFT] = t.raised(k)
        tab[k, kn.DOMED] = 0.26 * smooth(t.egta)
        tab[k, kn.NUCX], tab[k, kn.NUCY] = t.nuc[k].T
        tab[k, kn.NUCR] = t.nr[k].mean(1)
        tab[k, kn.COARSE], tab[k, kn.GRAIN], tab[k, kn.RIM] = t.skin[k, 0], t.skin[k, 1], t.skin[k, 2]
        # What an extruded cell leaves behind thins out until only the gap is left (see Epithelium: 14 nodes)
        stay = self._staying(k)
        left = np.where(t.ext[k] >= 0, smooth((t.nodes[k] - 14.0) / 300.0), 1.0)
        tab[k, kn.HEIGHT] = 0.82 * left + stay * (tab[k, kn.HEIGHT] - 0.82 * left)
        tab[k, kn.GRAIN] *= stay
        tab[k, kn.BULGE] *= stay
        tab[k, kn.BALL_R] = r_cell
        tab[k, kn.BALL_H] = 1.30
        tab[k, kn.TX], tab[k, kn.TY] = t.tex[k].T
        tab[k, kn.ECAD] = t.ecad[k] * self.ecad_on[k] * (1.0 - 0.78 * t.egta)
        a1 = t.splay[k, 2] + 0.35 * t.wave[k, 0]
        tab[k, kn.SPLAY0], tab[k, kn.SPLAY1] = t.splay[k, 0], t.splay[k, 1]
        tab[k, kn.SPLAY2], tab[k, kn.SPLAY3] = np.cos(a1), np.sin(a1)
        tab[k, kn.CYTO] = 1.0 + 3.2 * t.egta
        q = k[t.sister[k] >= 0]
        if len(q):
            mate = t.sister[q]
            open_ = t.furrow(q)
            pq = t.position(q)
            mid = pq + t.mid[q]
            tab[q, kn.SISTER] = mate
            r = np.sqrt((t.area(q) + t.area(mate)) / math.pi)
            tab[q, kn.RING] = -1.3 + open_ * (RING_OPEN * r + 1.3)
            tab[q, kn.AXC], tab[q, kn.AXS] = np.cos(t.axis[q]), np.sin(t.axis[q])
            tab[q, kn.MIDX], tab[q, kn.MIDY] = mid.T

    def _geometry(self) -> None:
        t, shape = self.t, (self.h, self.w)
        ell = ELL * t.h
        psi = np.empty((max(len(self.seen), 1), PATCH, PATCH), F32)
        box = t.box.copy()
        kn.distances(t.phi, self.seen, box, psi, ell, 4.6 * ell)
        for a, k in enumerate(self.seen):
            if self.table[k, kn.RING] > -1.3:
                self._join(psi[a], k, box, ell)
        self.id1, self.id2, id3 = (np.empty(shape, np.int32) for _ in range(3))
        d1, d2, d3, d4 = (np.empty(shape, F32) for _ in range(4))
        kn.territories(psi, self.which, self.seen, self.u0, self.v0, self.step, box, self.id1, self.id2, id3,
                       d1, d2, d3, d4)
        self.edge, self.near, self.cover = (np.empty(shape, F32) for _ in range(3))
        kn.borders(self.id1, self.id2, id3, d1, d2, d3, d4, self.table, self.ox, self.oy, self.s, t.w, t.hgt, ell,
                   self.edge, self.near, self.cover)

    def _pair(self, k: int):
        """Sum of the fields of two sisters on the patch of ``k``, and the box that holds both."""
        t = self.t
        s = int(t.sister[k])
        dx = int((t.px0[s] - t.px0[k] + t.nx // 2) % t.nx - t.nx // 2)
        dy = int((t.py0[s] - t.py0[k] + t.ny // 2) % t.ny - t.ny // 2)
        both, box, b = t.phi[k].copy(), t.box[k].copy(), t.box[s]
        y0, y1, x0, x1 = max(dy, 0), min(PATCH + dy, PATCH), max(dx, 0), min(PATCH + dx, PATCH)
        both[y0:y1, x0:x1] += t.phi[s, y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        box[:] = (min(box[0], max(b[0] + dy, 0)), max(box[1], min(b[1] + dy, PATCH)),
                  min(box[2], max(b[2] + dx, 0)), max(box[3], min(b[3] + dx, PATCH)))
        return both, box

    def _join(self, psi: np.ndarray, k: int, box: np.ndarray, ell: float) -> None:
        """Where the contractile ring is still open, a daughter shows the outline of the common body.

        The two halves add up to the mother at the moment of division, so nothing changes on
        screen until the ring constricts.
        """
        t, tab = self.t, self.table
        both, box[k] = self._pair(k)
        lo = 1.0 / (1.0 + math.exp(4.6))
        both = np.clip(both, lo, 1.0 - lo)
        both = ell * np.log(both / (1.0 - both))
        # Node positions relative to the middle of the spindle (um)
        mid = t.wrap(tab[k, [kn.MIDX, kn.MIDY]] - np.array([t.px0[k], t.py0[k]]) * t.h - 0.5 * PATCH * t.h) + 0.5 * PATCH * t.h
        x = np.arange(PATCH)[None, :] * t.h - mid[0]
        y = np.arange(PATCH)[:, None] * t.h - mid[1]
        c, sn = tab[k, kn.AXC], tab[k, kn.AXS]
        v = np.clip((np.abs(y * c - x * sn) - tab[k, kn.RING]) / 2.4 + 0.5, 0.0, 1.0)
        v = v * v * (3.0 - 2.0 * v)
        both += 0.01 * t.side[k] * (x * c + y * sn)                # a hair's breadth decides who owns a pixel
        psi += ((1.0 - v) * (both - psi)).astype(F32)

    def _nuclei(self) -> None:
        """Interphase nuclei: coverage, stained chromatin and its texture."""
        t, k, shape = self.t, self.slot, (self.h, self.w)
        self.body, self.glow, self.grain = (np.zeros(shape, F32) for _ in range(3))
        self.nx = (self.cx + t.nuc[k, 0] * self.s).astype(F32)
        self.ny = (self.cy + t.nuc[k, 1] * self.s).astype(F32)
        # Outlines at equal steps of the diamond angle
        n = 48
        p = np.arange(n) / n * 4.0 - 1.0
        ang = np.where(p <= 1.0, np.arctan2(p, 1.0 - np.abs(p)), np.arctan2(2.0 - p, -(1.0 - np.abs(2.0 - p))))
        u = (ang % (2.0 * math.pi)) * N_ANG / (2.0 * math.pi)
        i = u.astype(int) % N_ANG
        f = u - np.floor(u)
        r = t.nr[k][:, i] * (1.0 - f) + t.nr[k][:, (i + 1) % N_ANG] * f
        self.mean_r = t.nr[k].mean(1)
        self.condensed = t.condensed(k)
        hand = smooth((t.ext[k] - 12.0) / 16.0)                    # the DNA leaves with the corpse
        self.nuc_amp = ((1.0 - self.condensed) * np.clip(0.25 + t.envelope(k), 0.0, 1.0) * (1.0 - hand)).astype(F32)
        away = np.abs(self.focus - 0.8 * t.depth[k])
        soft = np.sqrt(0.34 ** 2 + (0.40 / self.s) ** 2 + (0.085 * away) ** 2)
        # The same DNA in a smaller footprint is brighter; dying nuclei are compact and brilliant
        spread = np.clip(t.r_nuc / np.maximum(self.mean_r, 1.0), 0.6, 2.2)
        level = t.hoechst[k] * (t.dna(k) / 1.35) * spread ** 1.55 * self.dna_on[k]
        young = 1.0 - smooth(t.nuc_age[k] / 80.0)
        contrast = 0.150 + 0.05 * (t.phase[k] > 0.8) + 0.10 * young + 0.12 * smooth(t.mit[k] / 6.0)
        self.level = level
        tile = _resolved(self.tex.chroma.now, self.s)
        kn.stamp_nuclei(self.nx, self.ny, r.astype(F32), np.cos(t.turn[k]).astype(F32), np.sin(t.turn[k]).astype(F32),
                        self.nuc_amp, soft.astype(F32), level.astype(F32), contrast.astype(F32), np.zeros(len(k), F32),
                        (t.id[k] * 17.31 % 512.0).astype(F32), tile, TILE_PX, self.s, self.body, self.glow, self.grain)

    def nucleoli(self):
        """Positions (px), radii (px), orientation and visibility of all nucleoli in the view."""
        t, k = self.t, self.slot
        p = t.nucleoli[k]
        live = p[:, :, 2] > 0
        r = self.mean_r[:, None]
        qx = (p[:, :, 0] + 0.05 * t.nucl_walk[k, :, 0]) * r
        qy = (p[:, :, 1] + 0.05 * t.nucl_walk[k, :, 1]) * r
        c, s = np.cos(t.turn[k])[:, None], np.sin(t.turn[k])[:, None]
        x = self.nx[:, None] + (c * qx - s * qy) * self.s
        y = self.ny[:, None] + (s * qx + c * qy) * self.s
        # Nucleoli dissolve in prophase and re-form in the daughters
        there = self.nuc_amp[:, None] * smooth((t.nuc_age[k] - 25.0) / 40.0)[:, None] * live
        there = there * (1.0 - smooth(t.mit[k] / 7.0))[:, None]
        off = np.abs(self.focus - 2.6 * p[:, :, 3])
        a = p[:, :, 2] * r * self.s
        blur = 0.10 * off * self.s
        big = np.hypot(a, blur)
        amp = there * (a / np.maximum(big, 1e-3)) ** 2
        ang = p[:, :, 5] + t.turn[k][:, None] + 0.2 * t.nucl_walk[k, :, 2]
        who = np.full(x.shape, -1)
        return tuple(np.asarray(v, F32).ravel() for v in (
            x, y, big, big * p[:, :, 4], np.cos(ang), np.sin(ang), amp)) + (who.ravel(),)

    # ── Chromosomes ──

    def rods(self) -> np.ndarray:
        """Condensed chromosomes of mitotic cells: one layer, 1 = a single chromatid in focus."""
        out = np.zeros((self.h, self.w), F32)
        t = self.t
        q = np.flatnonzero(self.condensed > 0.01)
        if len(q) == 0:
            return out
        k, s = self.slot[q], self.s
        m = t.mit[k][:, None]
        c, w = t.chrom[k], t.chrom_walk[k]
        size = t.r_nuc / 9.1
        pro = smooth((m - 6.5) / 8.0)                              # prophase nucleus -> plate
        ax, ay = np.cos(t.axis[k, None] + 0.10 * t.wobble[k]), np.sin(t.axis[k, None] + 0.10 * t.wobble[k])
        rn = self.mean_r[q][:, None]
        ct, st = np.cos(t.turn[k])[:, None], np.sin(t.turn[k])[:, None]
        # Prophase: threads scattered through the nucleus
        fx = (ct * c[:, :, 0] - st * c[:, :, 1]) * rn
        fy = (st * c[:, :, 0] + ct * c[:, :, 1]) * rn
        # Metaphase: plate across the spindle; chromosomes keep jittering along it
        half = 6.6 * size * np.where(t.sister[k] >= 0, t.base[k] * 1.24, t.base[k]).clip(0.6, 1.8)[:, None] ** 0.35
        noc = t.nocodazole
        along = c[:, :, 2] * half * (1.0 - 0.25 * noc) + 0.35 * w[:, :, 1]
        ragged = 0.55 + 1.9 * smooth((16.0 - m) / 6.0) + 3.4 * noc
        across = (c[:, :, 5] * 1.1 + 0.40 * w[:, :, 0]) * ragged * size
        sep = t.separation(k)[:, None]
        go = smooth((m - ANAPHASE) / 5.0)
        pack = smooth((m - 33.0) / 9.0)                            # telophase: the set contracts into a compact mass
        x, y, a, length, width, amp = [], [], [], [], [], []
        base_rot = np.arctan2(ay, ax)
        for side in (-1.0, 1.0):
            mine = np.where(t.sister[k] < 0, 1.0, (t.side[k] == side) * 1.0)[:, None]
            # Poles pull at the kinetochores: the set bends towards its pole and the arms trail
            bend = 1.0 - 0.16 * go * c[:, :, 2] ** 2 * half / np.maximum(sep + 1.0, 1.0)
            u = across * (1.0 - 0.45 * go) + side * sep * bend
            v = along * (1.0 - 0.14 * go) * (1.0 - 0.45 * pack)
            # After the division ``nx, ny`` is already the centre of the daughter's own set
            u = u - np.where(t.sister[k] >= 0, 1.0, 0.0)[:, None] * side * sep
            px, py = ax * u - ay * v, ay * u + ax * v
            x.append(self.nx[q][:, None] + s * (fx * (1.0 - pro) + px * pro))
            y.append(self.ny[q][:, None] + s * (fy * (1.0 - pro) + py * pro))
            lay = base_rot + (1.0 - go) * (0.5 * math.pi + 0.8 * c[:, :, 5]) + go * (0.55 * c[:, :, 5] - 0.35 * c[:, :, 2] * side)
            a.append(c[:, :, 4] + t.turn[k][:, None] * (1.0 - pro) + (lay - c[:, :, 4]) * pro + 0.12 * w[:, :, 2])
            length.append(c[:, :, 3] * size * (1.15 - 0.25 * pro))
            width.append(np.full_like(px, 0.62 * size) + 0.25 * (1.0 - pro) + 0.35 * pack)
            # One of the two chromatids of every chromosome; before anaphase they lie on top of each other
            amp.append(np.zeros_like(px) + 0.6 * mine * self.condensed[q][:, None])
        x, y, a, length, width, amp = (np.stack(v, 1).reshape(len(q), -1) for v in (x, y, a, length, width, amp))
        blur = 0.05 * abs(self.focus)
        width = np.hypot(width, blur)
        amp = amp * 0.62 / np.maximum(width / size, 0.62) * self.dna_on[k][:, None] * t.hoechst[k][:, None]
        bend = np.tile(0.35 * np.sin(7.0 * c[:, :, 4]), (1, 2))
        kn.stamp_rods(out, *(np.asarray(v, F32).ravel() for v in (x, y, a, length * s, width * s, amp, bend)))
        return out

    # ── Organelles ──

    def organelles(self, kinds):
        """Position, size, orientation, visibility and owner of the organelles of some ``kinds``."""
        t, k, s = self.t, self.slot, self.s
        sel = np.isin(t.org_kind[k], kinds)
        look, walk = t.org_look[k], t.org_walk[k]
        sz = math.sqrt(t.scale)
        x = self.cx[:, None] + t.org[k, :, 0] * s
        y = self.cy[:, None] + t.org[k, :, 1] * s
        off = np.abs(self.focus - 2.2 * look[:, :, 3] - 0.5 * walk[:, :, 1])
        blur = 0.16 * off
        a, b = look[:, :, 0] * sz, look[:, :, 1] * sz
        big_a, big_b = np.hypot(a, blur), np.hypot(b, blur)
        amp = t.org_amp[k] * look[:, :, 2] * (a * b) / (big_a * big_b) * self._staying(k)[:, None]
        ang = look[:, :, 4] + 0.9 * walk[:, :, 0]
        who = np.repeat(k[:, None], N_ORG, 1)
        return tuple(np.asarray(v[sel], F32) for v in (x, y, big_a * s, big_b * s, np.cos(ang), np.sin(ang), amp)) + (who[sel],)

    # ── Rounded cells ──

    def _bodies(self, opd: np.ndarray, loss: np.ndarray, fine: np.ndarray, coarse: np.ndarray) -> None:
        """Mitotic and dying cells bulge above the sheet and hide where they touch their neighbours.

        Their outline is the smoothed footprint, a little wider than the contact, with a restless
        cortex: slow undulation and small blebs that swell and are pulled in again.
        """
        t, tab = self.t, self.table
        k = t.live
        lift = t.raised(k)
        ok = (lift > 0.002) & ((t.sister[k] < 0) | (t.side[k] < 0))       # a pair is one body
        unit = math.sqrt((1.0 - SHRINK) * t.a_ref / math.pi) / t.h
        wide, tall = self.w / self.s, self.h / self.s
        for k, lift in zip(k[ok], lift[ok]):
            paired = t.sister[k] >= 0
            field, box = self._pair(k) if paired else (t.phi[k], t.box[k])
            pad = 12
            j0, i0 = box[0] - pad, box[2] - pad
            size = np.array([(box[1] - box[0] + 2 * pad) * t.h, (box[3] - box[2] + 2 * pad) * t.h])
            left, up = (t.px0[k] + i0) * t.h, (t.py0[k] + j0) * t.h
            spots = [(left + a * t.w, up + b * t.hgt) for a in (-1, 0, 1, 2) for b in (-1, 0, 1, 2)]
            spots = [(x, y) for x, y in spots if self.ox - size[1] < x < self.ox + wide and self.oy - size[0] < y < self.oy + tall]
            if not spots:
                continue
            f = cv2.copyMakeBorder(field[box[0]:box[1], box[2]:box[3]], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
            f = cv2.GaussianBlur(f, (0, 0), 0.8 + 1.5 * lift)
            f = np.minimum(f, 1.0)
            shape, lean, more = self._lobes(k, f)
            f += self._cortex(k, f, lift, j0, i0, shape)
            # The body overhangs the contact line
            mask = np.clip((f - (0.5 - 0.20 * lift)) / 0.34 + 0.5, 0.0, 1.0)
            mask = (mask * mask * (3.0 - 2.0 * mask)).astype(F32)
            mask[[0, -1]] = mask[:, [0, -1]] = 0.0
            pinch = np.zeros_like(mask)
            if paired:
                pinch = self._pinch(k, field, box, pad)
            u = np.empty_like(mask)
            kn.inflate(mask, pinch, u, max(30, max(mask.shape) // 2))
            # The halo is wide on one side and narrow on the other
            lean = np.clip(0.5 + 0.6 * lean, 0.0, 1.0)
            tight, broad = cv2.GaussianBlur(mask, (0, 0), 1.6), cv2.GaussianBlur(mask, (0, 0), 4.8)
            glow = lean * tight * tight * (3.0 - 2.0 * tight) + (1.0 - lean) * broad * (2.0 - broad)
            glow = (glow * np.clip(1.0 + 0.95 * more, 0.05, 2.2) * (HALO * lift * lift)).astype(F32)
            fade = float(self._staying(k))
            glow *= F32(fade)
            top = 2.0 * math.sqrt(max(float(u.max()) - 0.10, 1e-3)) / unit
            inward = 0.9 if t.mit[k] < ANAPHASE else 0.0
            step = self.step
            q = TILE_PX * float(t.skin[k, 0])
            mx, my = (t.mx[k] - i0) * t.h, (t.my[k] - j0) * t.h                    # centroid, seen from the corner of the box
            for x, y in spots:
                # Position of the first pixel in the texture of the cell
                dx, dy = self.ox + 0.5 / self.s - x - mx, self.oy + 0.5 / self.s - y - my
                kn.lay_body(u, glow, (self.ox - x) / t.h + 0.5 * step, (self.oy - y) / t.h + 0.5 * step, step, unit, top,
                            lift, inward, fade, BODY, (dx + t.tex[k, 0]) * q, (dy + t.tex[k, 1]) * q, q / self.s,
                            fine, coarse, opd, loss, self.gleam)

    def _staying(self, k) -> np.ndarray:
        """What is left of an extruded cell in the sheet: the corpse floating above takes over."""
        t = self.t
        return (1.0 - t.outside(k)) * np.where(t.ext[k] >= 0, smooth((t.nodes[k] - 14.0) / 50.0), 1.0)

    def _lobes(self, k: int, f: np.ndarray) -> list:
        """Three independent slow waves (about -1 .. 1) around the circumference of a rounded cell."""
        t = self.t
        rng = np.random.default_rng([int(t.mother_id[k] if t.sister[k] >= 0 else t.id[k]), 6])
        ny, nx = f.shape
        y, x = np.arange(ny, dtype=F32)[:, None], np.arange(nx, dtype=F32)[None, :]
        total = float(f.sum()) + 1e-6
        dy, dx = y - float((f.sum(1) @ y[:, 0])) / total, x - float((f.sum(0) @ x[0])) / total
        r2 = dx * dx + dy * dy
        turn = (dx + 1j * dy) / np.sqrt(r2 + 1e-3)                # exp(i angle); its powers are the harmonics
        two = turn * turn
        waves = {1: turn, 2: two, 3: two * turn, 5: two * two * turn}
        middle = r2 / (r2 + 9.0)                                  # nothing sharp where the waves meet
        out = []
        for q in range(3):
            total = 0.0
            for n, a in ((1, 0.5 if q else 0.0), (2, 0.6), (3, 0.5), (5, 0.3)):
                period, start, swing = rng.uniform(20.0, 45.0), rng.uniform(0, 6.283), rng.uniform(0, 6.283)
                at = start + 0.8 * math.sin(2.0 * math.pi * t.time / period + swing)
                total = total + a * (waves[n].real * math.cos(at) - waves[n].imag * math.sin(at))
            out.append((total * middle).astype(F32))
        return out

    def _cortex(self, k: int, f: np.ndarray, lift: float, j0: int, i0: int, shape: np.ndarray) -> np.ndarray:
        """Undulation, uneven outline (``shape``) and blebs of a rounded cell, as a change of its field ``f``."""
        t = self.t
        ny, nx = f.shape
        rough = t.rough_map.now
        jj = (np.arange(ny) + t.py0[k] + j0) % len(rough)
        ii = (np.arange(nx) + t.px0[k] + i0) % len(rough)
        out = (0.085 * rough[jj][:, ii] + 0.20 * shape) * (lift * np.minimum(f / 0.25, 1.0))      # nothing outside the cell
        # A family keeps its blebs through the division
        rng = np.random.default_rng([int(t.mother_id[k] if t.sister[k] >= 0 else t.id[k]), 5])
        n = 9
        ang, period, start, size = rng.uniform(0, 6.283, n), rng.uniform(7.0, 15.0, n), rng.uniform(0, 1, n), rng.uniform(0.7, 1.5, n)
        busy = 0.35 + 0.65 * float(smooth((t.mit[k] - 22.0) / 6.0)) + 0.5 * float(smooth(t.ext[k] / 8.0))      # most in anaphase
        grow = np.maximum(np.sin(2.0 * math.pi * (t.time / period + start)), 0.0) ** 2 * busy * lift
        total = float(f.sum()) + 1e-6
        y, x = np.mgrid[0:ny, 0:nx].astype(F32)
        cy, cx = float((f * y).sum()) / total, float((f * x).sum()) / total
        for a, g, b in zip(ang + 0.15 * t.wobble[k, 0], grow, size):
            if g < 0.02:
                continue
            c, s = math.cos(a), math.sin(a)
            r = np.arange(0.0, 0.7 * max(ny, nx), 0.5)
            v = cv2.remap(f, (cx + c * r).astype(F32)[None], (cy + s * r).astype(F32)[None], cv2.INTER_LINEAR)[0]
            i = int(np.argmax(v < 0.35))
            if i == 0:
                continue
            edge = r[i - 1] + 0.5 * (v[i - 1] - 0.35) / max(v[i - 1] - v[i], 1e-4)
            bx, by = cx + c * (edge + 0.2 * b), cy + s * (edge + 0.2 * b)
            out = out + (0.42 * g) * np.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2.0 * b * b))
        return out

    def _pinch(self, k: int, both: np.ndarray, box: np.ndarray, pad: int) -> np.ndarray:
        """Where the ring has cut in: along the contact of the sisters, from the outside inwards."""
        t, tab = self.t, self.table
        s = int(t.sister[k])
        own = t.phi[k]
        share = 4.0 * own * np.maximum(both - own, 0.0) / np.maximum(both, 0.25) ** 2
        c, sn = math.cos(t.axis[k]), math.sin(t.axis[k])
        mid = t.wrap(t.position(np.array([k]))[0] + t.mid[k] - np.array([t.px0[k], t.py0[k]]) * t.h - 0.5 * PATCH * t.h) + 0.5 * PATCH * t.h
        x = np.arange(PATCH)[None, :] * t.h - mid[0]
        y = np.arange(PATCH)[:, None] * t.h - mid[1]
        open_ = float(t.furrow(np.array([k]))[0])
        r = math.sqrt(float(t.area(k) + t.area(s)) / math.pi)
        ring = -1.3 + open_ * (RING_OPEN * r + 1.3)
        cut = smooth((np.abs(y * c - x * sn) - ring) / (0.35 * r) + 0.3)
        share = (share * cut).astype(F32)
        return cv2.copyMakeBorder(share[box[0]:box[1], box[2]:box[3]], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)

    # ── Channels ──

    def path(self) -> tuple[np.ndarray, np.ndarray]:
        """Optical path (rad) and amplitude loss of the sample."""
        if self._path is not None:
            return self._path
        t, s, shape = self.t, self.s, (self.h, self.w)
        opd, loss, self.gleam = (np.empty(shape, F32) for _ in range(3))
        # Cells differ in the size of their grain (COARSE): smooth for those that sample the tiles fastest
        fine, coarse = _resolved(self.tex.fine.now, s / 1.5, 0.05 * abs(self.focus)), _resolved(self.tex.coarse.now, s / 1.5)
        threads, thread_px = _threads(s, round(0.05 * abs(self.focus), 2))
        kn.shade_phase(self.id1, self.id2, self.edge, self.near, self.cover, self.table, self.ox, self.oy, s, t.w, t.hgt,
                       fine, coarse, self.tex.dish, threads, TILE_PX, thread_px,
                       self.body, opd, loss, self.gleam)
        # Nuclei: less protein than the cytoplasm around them, so they are slightly paler
        opd += F32(-0.018) * self.body + self.grain
        x, y, a, b, c, sn, amp, who = self.nucleoli()
        kn.stamp_ellipses(opd, x, y, a, b, c, sn, F32(0.17) * amp, np.zeros(len(x), F32), self.id1, who)
        for kinds, gain, soft in (((GRANULE, ENDOSOME), 0.13, 1.0), ((MITO,), 0.08, 1.0), ((DROPLET,), 0.24, 0.0)):
            x, y, a, b, c, sn, amp, who = self.organelles(kinds)
            kn.stamp_ellipses(opd, x, y, a, b, c, sn, F32(gain) * amp, np.full(len(x), soft, F32), self.id1, who)
        kn.level_off(opd, DARKEST[0] + 1.5 * t.egta, DARKEST[1])
        self._bodies(opd, loss, fine, coarse)
        self.plate = F32(1.0) - np.exp(F32(-0.8) * self.rods())
        opd += F32(0.25) * self.plate
        bits = self.debris.pieces(self.ox, self.oy, s, self.w, self.h, self.focus) if self.debris is not None else None
        if bits is not None:
            x, y, r, _, path, _, wide = bits.T.copy()
            up = np.zeros(shape, F32)
            r = np.sqrt((F32(1.15) * r) ** 2 + (F32(1.5) * wide) ** 2)          # nothing up there is in focus
            kn.stamp_ellipses(up, x, y, r, r, np.ones_like(x), np.zeros_like(x), F32(1.9) * path, np.ones_like(x),
                              self.id1, np.full(len(x), -1))
            kn.lay_debris(up, opd, loss, self.gleam, fine, coarse, self.ox * TILE_PX, self.oy * TILE_PX, TILE_PX / s)
        self._path = opd, np.clip(loss, 0.0, 0.85, out=loss)
        return self._path

    def phase(self) -> np.ndarray:
        """Intensity behind a phase-contrast objective; 1 = empty field."""
        opd, loss = self.path()
        re, im = np.empty_like(opd), np.empty_like(opd)
        kn.wave(opd, loss, re, im)
        out = np.empty_like(opd)
        kn.interfere(re, im, self._halo(re), self._halo(im), RING_T, out)
        out += F32(GLEAM) * self.gleam * (F32(1.0) - loss)
        out *= F32(1.0) - F32(0.42) * self.plate                   # condensed chromatin is dark in phase contrast
        return out * self._tilt()

    def _tilt(self) -> np.ndarray:
        """Taller patches of the sheet pass a little less light than flat ones."""
        n = 24
        x = self.ox + (np.arange(n) + 0.5) / n * self.w / self.s
        y = self.oy + (np.arange(n) + 0.5) / n * self.h / self.s
        map_ = 1.0 - 0.10 * self.t.relief(*np.meshgrid(x, y))
        return cv2.resize(map_.astype(F32), (self.w, self.h), interpolation=cv2.INTER_CUBIC)

    def _halo(self, field: np.ndarray) -> np.ndarray:
        """The part of the light that passes through the phase ring."""
        f = max(1, int(self.s * HALO_UM[0] / 2.5))
        small = cv2.resize(field, (self.w // f, self.h // f), interpolation=cv2.INTER_AREA) if f > 1 else field
        near, far = (fast_blur(small, h * self.s / f) for h in HALO_UM)
        return cv2.resize(cv2.addWeighted(near, 0.42, far, 0.58, 0.0), (self.w, self.h), interpolation=cv2.INTER_CUBIC)

    def dna(self) -> np.ndarray:
        """DAPI: 1 = an average interphase nucleus."""
        glow = self.glow.copy()
        x, y, a, b, c, sn, amp, who = self.nucleoli()
        holes = np.zeros_like(glow)
        kn.stamp_ellipses(holes, x, y, a * F32(1.1), b * F32(1.1), c, sn, F32(0.50) * amp, np.zeros(len(x), F32), self.id1, who)
        glow *= F32(1.0) - np.minimum(holes, F32(0.6))
        rods = self.rods()
        glow += F32(3.1) * (F32(1.0) - np.exp(F32(-0.55) * rods))
        bits = self.debris.pieces(self.ox, self.oy, self.s, self.w, self.h, self.focus) if self.debris is not None else None
        if bits is not None:
            sel = bits[bits[:, 5] > 0.002, :6]
            if len(sel):
                x, y, r, soft, _, amp = sel.T.copy()
                kn.stamp_ellipses(glow, x, y, r, r, np.ones_like(x), np.zeros_like(x), F32(2.4) * amp,
                                  np.clip((soft - 0.2) / 0.8, 0.0, 1.0), self.id1, np.full(len(x), -1))
        glow += F32(0.022) * np.minimum(np.maximum(self.edge + F32(1.0), F32(0.0)), F32(4.0)) * F32(0.25)
        return glow

    def junctions(self) -> np.ndarray:
        """E-cadherin: 1 = the ridge of an average junction."""
        t, s = self.t, self.s
        out = np.empty((self.h, self.w), F32)
        width = math.sqrt(0.36 ** 2 + (0.42 / s) ** 2 + (0.07 * self.focus) ** 2)
        kn.shade_junctions(self.id1, self.id2, self.edge, self.near, self.cover, self.table, self.ox, self.oy, s, t.w, t.hgt,
                           _resolved(self.tex.fine.now, s), _resolved(self.tex.coarse.now, s), TILE_PX, self.body,
                           width, self.focus, out)
        x, y, a, b, c, sn, amp, who = self.organelles((ENDOSOME,))
        gain = F32(0.40) * (1.0 + 1.5 * t.egta) * (t.ecad * self.ecad_on)[who].astype(F32)
        kn.stamp_ellipses(out, x, y, a, b, c, sn, gain * amp, np.ones(len(x), F32), self.id1, who)
        return out

    def cytoplasm(self, level: np.ndarray) -> np.ndarray:
        """A soluble reporter with the given brightness per slot."""
        t = self.t
        out = np.empty((self.h, self.w), F32)
        kn.shade_cytoplasm(self.id1, self.edge, self.table, self.ox, self.oy, self.s, t.w, t.hgt,
                           _resolved(self.tex.coarse.now, self.s), TILE_PX, self.body, level.astype(F32), out)
        return out


def tone(rel: np.ndarray, level: float, contrast: float) -> np.ndarray:
    """Camera response of the transmitted-light image: highlights and shadows are compressed softly."""
    img = F32(level) * (F32(1.0) + F32(contrast) * (rel - F32(1.0)))
    over = np.maximum(img - F32(158.0), F32(0.0))
    img += over / (F32(1.0) + over * F32(1.0 / 88.0)) - over
    under = np.maximum(F32(68.0) - img, F32(0.0))
    return img + under - under / (F32(1.0) + under * F32(1.0 / 52.0))
