"""The glass slide as the microscope sees it: a cache of stained tiles that is filled where the stage goes.

``Slide.density`` returns the stain density of any rectangle of the slide at 2, 4 or 8 px/um. Tiles are drawn on
demand and kept; a small time budget per frame draws the tiles just outside the view, so panning stays fluid. A tile
depends only on its position and the seed, never on the order in which tiles were asked for.
"""

from __future__ import annotations

import time
from collections import OrderedDict

import numpy as np

from . import cells as C
from . import raster as R
from . import tissue as T
from .noise import streak_bank, texture_bank

TILE = 256                      # px
CACHE_BYTES = 220_000_000       # stained tiles kept in memory

# what changes with the tumour grade: 0 normal, 1 adenoma with low-grade dysplasia, 2 moderately and
# 3 poorly differentiated adenocarcinoma
GRADES = {
    0: dict(R0=31.0, SPACE=76.0, EPI=23.0, GOBLET=0.80, NUCSC=1.00, MITO=0.012),
    1: dict(R0=42.0, SPACE=97.0, EPI=31.0, GOBLET=0.26, NUCSC=1.00, MITO=0.012),
    2: dict(R0=31.0, SPACE=76.0, EPI=23.0, GOBLET=0.70, NUCSC=1.08, MITO=0.0030),
    3: dict(R0=31.0, SPACE=76.0, EPI=23.0, GOBLET=0.70, NUCSC=1.22, MITO=0.0042),
}


class Slide:
    """One H&E slide of colon wall, addressed in micrometres."""

    def __init__(self, seed: int, grade: int = 0, cellularity: float = 1.0, fat: float = 170.0, no_fat: float = 0.0):
        self.seed = int(seed)
        # another seed looks at another part of the (periodic) noise
        shift = np.random.default_rng(self.seed + 71).integers(0, 512, 2)
        self.tex = np.ascontiguousarray(np.roll(texture_bank(), tuple(int(v) for v in shift), axis=(1, 2)))
        self.bank = streak_bank()
        self.tab = T.build_table(self.seed)
        rng = np.random.default_rng(self.seed + 313)
        P = np.zeros(T.P_N)
        g = GRADES[grade]
        P[T.P_SEED], P[T.P_GRADE] = self.seed, grade
        P[T.P_R0], P[T.P_SPACE], P[T.P_T0], P[T.P_EPI] = g["R0"], g["SPACE"], 385.0, g["EPI"]
        P[T.P_GOBLET], P[T.P_NUCSC], P[T.P_MITO] = g["GOBLET"], g["NUCSC"], g["MITO"]
        P[T.P_CELLS] = cellularity
        P[T.P_FATX], P[T.P_FATY], P[T.P_FATR] = rng.uniform(-90, 90), self.muscle_y(0.0) + 420.0, fat
        P[T.P_NOFAT] = no_fat
        side = 1 if rng.random() < 0.5 else -1
        P[T.P_FOLX] = side * rng.uniform(480, 620)
        P[T.P_FOLY] = self.muscle_y(P[T.P_FOLX]) - 40.0
        P[T.P_FOLR] = rng.uniform(125, 165)
        P[T.P_TUMX], P[T.P_TUMY], P[T.P_TUMR] = rng.uniform(-80, 80), 60.0, 820.0
        P[T.P_XL], P[T.P_XR], P[T.P_HB] = -2500 + rng.uniform(-300, 300), 2500 + rng.uniform(-300, 300), 1450.0
        self.P = P
        self._scenes: OrderedDict = OrderedDict()
        self._tiles: OrderedDict = OrderedDict()
        self._bytes = 0

    # ── geometry ─────────────────────────────────────────────────────────
    def muscle_y(self, x: float) -> float:
        """y position of the centre of the muscularis mucosae at x."""
        return float(np.interp(x, T.TAB_X0 + T.TAB_DX * np.arange(T.TAB_N), self.tab[T.T_Y]))

    def tilt(self, x: float) -> float:
        """Tilt of the section plane at x (0 = crypts cut lengthwise)."""
        return float(np.interp(x, T.TAB_X0 + T.TAB_DX * np.arange(T.TAB_N), self.tab[T.T_A]))

    # ── scene chunks ─────────────────────────────────────────────────────
    def scene(self, cx: int, cy: int):
        """Architecture fields and cells of one 128 um chunk: (fields, nuclei, vacuoles, red cells, vessels)."""
        key = (cx, cy)
        s = self._scenes.get(key)
        if s is not None:
            self._scenes.move_to_end(key)
            return s
        m = T.MARGIN + 70.0
        ves = np.zeros((240, 9))
        n = T.list_vessels(cx * T.CHUNK - m, cy * T.CHUNK - m, (cx + 1) * T.CHUNK + m, (cy + 1) * T.CHUNK + m,
                           self.P, self.tab, self.tex, ves)
        F = np.zeros((T.F_N, T.NG, T.NG), np.float32)
        T.compute_fields(cx, cy, self.P, self.tab, self.tex, ves, n, F)
        NU = np.zeros((1600, C.N_COLS), np.float32)
        VA = np.zeros((500, C.V_COLS), np.float32)
        RB = np.zeros((1200, C.V_COLS), np.float32)
        a, b, c = C.place_cells(cx, cy, self.P, F, self.tab, self.tex, NU, VA, RB)
        s = (F, NU[:a].copy(), VA[:b].copy(), RB[:c].copy(), ves[:n].copy())
        self._scenes[key] = s
        while len(self._scenes) > 420:
            self._scenes.popitem(last=False)
        return s

    def objects(self, x0: float, y0: float, x1: float, y1: float, which: int, pad: float) -> np.ndarray:
        """Cells (which = 1 nuclei, 2 vacuoles, 3 red cells) whose centre lies within ``pad`` of the rectangle."""
        ch = T.CHUNK
        out = []
        for cy in range(int(np.floor((y0 - pad) / ch)), int(np.floor((y1 + pad) / ch)) + 1):
            for cx in range(int(np.floor((x0 - pad) / ch)), int(np.floor((x1 + pad) / ch)) + 1):
                a = self.scene(cx, cy)[which]
                k = (a[:, 0] > x0 - pad) & (a[:, 0] < x1 + pad) & (a[:, 1] > y0 - pad) & (a[:, 1] < y1 + pad)
                out.append(a[k])
        return np.concatenate(out)

    # ── tiles ────────────────────────────────────────────────────────────
    def tile(self, ti: int, tj: int, level: int, nl: int) -> np.ndarray:
        """Stain density of one tile, uint16 ``(nl, 256, 256, 3)``."""
        key = (level, nl, ti, tj)
        t = self._tiles.get(key)
        if t is not None:
            self._tiles.move_to_end(key)
            return t
        w = TILE / level
        x0, y0 = ti * w, tj * w
        cx, cy = int(np.floor((x0 + 0.01) / T.CHUNK)), int(np.floor((y0 + 0.01) / T.CHUNK))
        NU = self.objects(x0, y0, x0 + w, y0 + w, 1, 24.0)
        VA = self.objects(x0, y0, x0 + w, y0 + w, 2, 13.0)
        RB = self.objects(x0, y0, x0 + w, y0 + w, 3, 6.0)
        t = np.zeros((nl, TILE, TILE, 3), np.uint16)
        R.raster_tile(x0, y0, 1.0 / level, TILE, nl, cx * T.CHUNK, cy * T.CHUNK, self.scene(cx, cy)[0], self.P,
                      self.tab, self.tex, self.bank, NU, len(NU), VA, len(VA), RB, len(RB), t)
        self._tiles[key] = t
        self._bytes += t.nbytes
        while self._bytes > CACHE_BYTES and len(self._tiles) > 40:
            self._bytes -= self._tiles.popitem(last=False)[1].nbytes
        return t

    def density(self, x0: float, y0: float, w: int, h: int, level: int, nl: int) -> np.ndarray:
        """Stain density of ``w x h`` pixels at ``level`` px/um from corner (x0, y0) um, uint16 ``(nl, h, w, 3)``."""
        px, py = int(round(x0 * level)), int(round(y0 * level))
        out = np.empty((nl, h, w, 3), np.uint16)
        for tj in range(py // TILE, (py + h - 1) // TILE + 1):
            for ti in range(px // TILE, (px + w - 1) // TILE + 1):
                t = self.tile(ti, tj, level, nl)
                ax, ay = ti * TILE - px, tj * TILE - py
                u0, v0 = max(0, ax), max(0, ay)
                u1, v1 = min(w, ax + TILE), min(h, ay + TILE)
                out[:, v0:v1, u0:u1] = t[:, v0 - ay:v1 - ay, u0 - ax:u1 - ax]
        return out

    def prefetch(self, x0: float, y0: float, w: int, h: int, level: int, nl: int, motion, budget_s: float) -> None:
        """Draw tiles just outside the view, those ahead of the stage motion first, until the time budget is used up.

        Only the moment at which a tile is drawn depends on the budget, never its content.
        """
        t0 = time.perf_counter()
        px, py = int(round(x0 * level)), int(round(y0 * level))
        i0, i1, j0, j1 = px // TILE, (px + w - 1) // TILE, py // TILE, (py + h - 1) // TILE
        mx, my = motion
        ring = [(i, j) for j in range(j0 - 1, j1 + 2) for i in range(i0 - 1, i1 + 2)
                if not (i0 <= i <= i1 and j0 <= j <= j1) and (level, nl, i, j) not in self._tiles]
        ci, cj = 0.5 * (i0 + i1), 0.5 * (j0 + j1)
        ring.sort(key=lambda t: -((t[0] - ci) * mx + (t[1] - cj) * my))
        for i, j in ring:
            # the cells come first and may take a frame of their own
            tw = TILE / level
            for cy in range(int(np.floor((j * tw - 24) / T.CHUNK)), int(np.floor(((j + 1) * tw + 24) / T.CHUNK)) + 1):
                for cx in range(int(np.floor((i * tw - 24) / T.CHUNK)), int(np.floor(((i + 1) * tw + 24) / T.CHUNK)) + 1):
                    if (cx, cy) not in self._scenes:
                        self.scene(cx, cy)
                        if time.perf_counter() - t0 > budget_s:
                            return
            self.tile(i, j, level, nl)
            if time.perf_counter() - t0 > budget_s:
                return
