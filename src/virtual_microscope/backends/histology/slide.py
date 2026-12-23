"""The glass slide as the microscope sees it: a cache of stained tiles that is filled where the stage goes.

``Slide.density`` returns the stain density of any rectangle of the slide at 2, 4 or 8 px/um. Tiles are drawn on
demand and kept. What is left of the time of a frame goes into the tiles that the moving stage will reach next, in
steps of a few milliseconds at most (a patch of architecture, the cells of a chunk, a tile), so panning stays fluid.
A tile depends only on its position and the seed, never on when or in which order it was drawn.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from . import cells as C
from . import raster as R
from . import tissue as T
from .noise import streak_bank, texture_bank

TILE = 128                      # px
AHEAD = 10                      # frames, how far the course of the stage is extrapolated
CACHE_BYTES = 220_000_000       # stained tiles kept in memory

_PER_CHUNK = int(T.CHUNK / T.GRID) // T.BLOCK      # field patches along the side of a chunk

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
        self._vessels: OrderedDict = OrderedDict()
        self._blocks: OrderedDict = OrderedDict()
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
    def vessels(self, cx: int, cy: int) -> np.ndarray:
        """Vessels and nerves that can influence chunk (cx, cy)."""
        v = self._vessels.get((cx, cy))
        if v is None:
            m = T.VES_REACH
            out = np.zeros((240, 9))
            n = T.list_vessels(cx * T.CHUNK - m, cy * T.CHUNK - m, (cx + 1) * T.CHUNK + m, (cy + 1) * T.CHUNK + m,
                               self.P, self.tab, self.tex, out)
            v = self._vessels[(cx, cy)] = out[:n].copy()
            if len(self._vessels) > 1000:
                self._vessels.popitem(last=False)
        return v

    def _block(self, bx: int, by: int) -> np.ndarray:
        """Raw architecture fields of a patch of BLOCK x BLOCK nodes; up to four chunks share it."""
        f = self._blocks.get((bx, by))
        if f is None:
            v = self.vessels(bx // _PER_CHUNK, by // _PER_CHUNK)
            f = np.empty((T.F_RAW, T.BLOCK, T.BLOCK), np.float32)
            T.compute_block(bx, by, self.P, self.tab, self.tex, v, len(v), f)
            self._blocks[(bx, by)] = f
            if len(self._blocks) > 2500:
                self._blocks.popitem(last=False)
        return f

    def _scene_steps(self, cx: int, cy: int):
        """Generator: work out chunk (cx, cy) in small steps, pausing after each."""
        if (cx, cy) in self._scenes:
            return
        n = T.BLOCK
        m = int(T.MARGIN / T.GRID)
        bx0, by0 = cx * _PER_CHUNK, cy * _PER_CHUNK
        near = range(-1, (T.NG - m - 1) // n + 1)
        for j in near:
            for i in near:
                if (bx0 + i, by0 + j) not in self._blocks:
                    self._block(bx0 + i, by0 + j)
                    yield
        F = np.zeros((T.F_N, T.NG, T.NG), np.float32)
        for j in near:
            for i in near:
                u, v = m + n * i, m + n * j                    # node of the chunk at which the patch begins
                a, b = max(0, -u), max(0, -v)
                c, d = min(n, T.NG - u), min(n, T.NG - v)
                F[:T.F_RAW, v + b:v + d, u + a:u + c] = self._block(bx0 + i, by0 + j)[:, b:d, a:c]
        T.finish_fields(cx, cy, self.P, self.tex, F)
        NU = np.zeros((1600, C.N_COLS), np.float32)
        VA = np.zeros((500, C.V_COLS), np.float32)
        RB = np.zeros((1200, C.V_COLS), np.float32)
        a, b, c = C.place_cells(cx, cy, self.P, F, self.tab, self.tex, NU, VA, RB)
        self._scenes[(cx, cy)] = (F, NU[:a].copy(), VA[:b].copy(), RB[:c].copy(), self.vessels(cx, cy))
        while len(self._scenes) > 420:
            self._scenes.popitem(last=False)
        yield

    def scene(self, cx: int, cy: int):
        """Architecture fields and cells of one 128 um chunk: (fields, nuclei, vacuoles, red cells, vessels)."""
        for _ in self._scene_steps(cx, cy):
            pass
        self._scenes.move_to_end((cx, cy))
        return self._scenes[(cx, cy)]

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
        """Stain density of one tile, uint16 ``(nl, TILE, TILE, 3)``."""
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
        while self._bytes > CACHE_BYTES and len(self._tiles) > 200:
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

    def _tile_steps(self, ti: int, tj: int, level: int, nl: int):
        """Generator: draw a tile in small steps, pausing after each."""
        w = TILE / level
        for cy in range(int(np.floor((tj * w - 24.0) / T.CHUNK)), int(np.floor(((tj + 1) * w + 24.0) / T.CHUNK)) + 1):
            for cx in range(int(np.floor((ti * w - 24.0) / T.CHUNK)), int(np.floor(((ti + 1) * w + 24.0) / T.CHUNK)) + 1):
                yield from self._scene_steps(cx, cy)
        self.tile(ti, tj, level, nl)
        yield

    def _coming_tiles(self, x0: float, y0: float, w: int, h: int, level: int, nl: int, motion, ring: int) -> list:
        """Tiles missing around the view, the one needed first in front.

        First come those that a stage moving by ``motion`` um per frame reaches within AHEAD frames, then a border of
        ``ring`` tiles on all sides, in case the stage turns.
        """
        px, py = x0 * level, y0 * level
        mx, my = motion[0] * level, motion[1] * level
        i0, i1 = int(px // TILE), int((px + w - 1) // TILE)
        j0, j1 = int(py // TILE), int((py + h - 1) // TILE)
        ex, ey = int(np.ceil(AHEAD * abs(mx) / TILE)), int(np.ceil(AHEAD * abs(my) / TILE))

        def passage(a: float, b: float, v: float) -> tuple[float, float]:
            """Frames until a tile from a to b pixels off the near and far edge of the view comes in and is gone."""
            if abs(v) < 1e-6:
                return (0.0, 1e9) if a < 0.0 < b else (1e9, 1e9)
            p, q = a / v, b / v
            return min(p, q), max(p, q)

        todo = []
        for j in range(j0 - max(ring, ey if my < 0 else 0), j1 + max(ring, ey if my > 0 else 0) + 1):
            for i in range(i0 - max(ring, ex if mx < 0 else 0), i1 + max(ring, ex if mx > 0 else 0) + 1):
                if (level, nl, i, j) in self._tiles:
                    continue
                ax, bx = passage(i * TILE - px - w, (i + 1) * TILE - px, mx)
                ay, by = passage(j * TILE - py - h, (j + 1) * TILE - py, my)
                t, gone = max(ax, ay, 0.0), min(bx, by)
                if t <= AHEAD and t < gone:
                    todo.append((t, i, j))
                else:
                    d = max(i0 - i, i - i1, j0 - j, j - j1)
                    if d <= ring:
                        todo.append((AHEAD + d, i, j))
        todo.sort()
        return [(i, j) for _, i, j in todo]

    def prefetch(self, x0: float, y0: float, w: int, h: int, level: int, nl: int, motion, ring: int,
                 out_of_time) -> None:
        """Prepare the tiles that will be needed next until ``out_of_time()`` says that the frame is over.

        Only the moment at which a tile is drawn depends on the time, never its content.
        """
        if out_of_time():
            return
        for i, j in self._coming_tiles(x0, y0, w, h, level, nl, motion, ring):
            for _ in self._tile_steps(i, j, level, nl):
                if out_of_time():
                    return
