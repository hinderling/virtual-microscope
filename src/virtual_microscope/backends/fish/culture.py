"""The specimen: a fixed, permeabilised adherent culture hybridised for smFISH.

One 3-D description drives every channel. All lengths are in µm; ``z = 0`` is
the plane an experienced user would call "in focus" for the cytoplasm, the
glass sits at ``Z_GLASS`` just below it and nuclei reach a few µm above it.

The world is a torus: a cell leaving on the right re-enters on the left, so
the stage can travel without ever meeting an edge or a mirror seam.

How a cell gets its shape
    Spread cells hang between their adhesion sites like a tent between pegs:
    the free edge between two pegs is an inward arc, the pegs are rounded
    lobes. Every cell reaches for the gaps its neighbours leave. Where two
    cells meet, neither yields completely, so they share one wavy contact line
    and usually slide over each other by a micrometre or a few.

What is labelled
    * red  : transcripts of a bursty (oncogene-like) gene whose copy number
      differs between cells,
    * green: transcripts of a steady housekeeping gene that scale with cell size,
    * both : lipofuscin / lysosomal granules and probe precipitate. They light
      up in every filter set - the classic false positives a student has to
      recognise by comparing the two channels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

Z_GLASS = -1.3        # top of the coverslip
PLANE_DZ = 0.75       # spacing of the nuclear optical planes
N_PLANES = 10
PLANE_Z = Z_GLASS + 0.55 + PLANE_DZ * np.arange(N_PLANES)
NUC_PPU = 8           # px per µm of the nuclear stacks (native at 100x)
SHAPE_PPU = 2         # px per µm on which cell outlines are worked out

INTERPHASE, METAPHASE, ANAPHASE, PYKNOTIC = range(4)


# ── periodic textures ────────────────────────────────────────────────────────

def noise_tile(rng, size: int, sigma: float) -> np.ndarray:
    """Periodic Gaussian noise tile (zero mean, unit variance)."""
    k = np.fft.fftfreq(size)
    kx = np.fft.rfftfreq(size)
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + kx[None, :] ** 2))
    t = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((size, size))) * g, s=(size, size))
    return ((t - t.mean()) / t.std()).astype(np.float32)


def _chromatin_tile(rng, size: int = 256, depth: int = 16) -> np.ndarray:
    """Periodic 3-D chromatin density (z, y, x) at NUC_PPU px/µm, zero mean.

    Two length scales: fine euchromatin mottle and larger condensed patches.
    """
    white = np.fft.rfftn(rng.standard_normal((depth, size, size)).astype(np.float32))
    kz = np.fft.fftfreq(depth)[:, None, None]
    ky = np.fft.fftfreq(size)[None, :, None]
    kx = np.fft.rfftfreq(size)[None, None, :]
    out = np.zeros((depth, size, size), np.float32)
    for s_um, w in ((0.22, 0.55), (0.55, 0.75), (1.5, 0.45)):
        sx, sz = s_um * NUC_PPU, s_um / PLANE_DZ
        g = np.exp(-2 * np.pi ** 2 * ((kx ** 2 + ky ** 2) * sx ** 2 + kz ** 2 * sz ** 2))
        t = np.fft.irfftn(white * g, s=(depth, size, size), axes=(0, 1, 2))
        out += w * (t / t.std()).astype(np.float32)
        white = np.roll(white, 7, axis=0)
    return out / out.std()


def _thread_tile(rng, size_um: float, ppu: int, n: int) -> np.ndarray:
    """Periodic tile of short wriggly threads: the mitochondrial network."""
    size = int(size_um * ppu)
    pad = 16 * ppu
    im = np.zeros((size + 2 * pad, size + 2 * pad), np.uint8)
    for _ in range(n):
        p = rng.uniform(pad, pad + size, 2)
        a = rng.uniform(0, 2 * np.pi)
        m = int(rng.integers(4, 13))
        pts = [p.copy()]
        for _ in range(m):
            a += rng.normal(0, 0.55)
            p = p + 0.8 * ppu * np.array([np.cos(a), np.sin(a)])
            pts.append(p.copy())
        v = int(rng.uniform(90, 255))
        cv2.polylines(im, [np.rint(np.array(pts) * 16).astype(np.int32)], False, v,
                      max(1, int(round(0.45 * ppu))), cv2.LINE_AA, 4)
    f = im.astype(np.float32)
    f[pad:2 * pad] = np.maximum(f[pad:2 * pad], f[pad + size:])
    f[size:size + pad] = np.maximum(f[size:size + pad], f[:pad])
    f[:, pad:2 * pad] = np.maximum(f[:, pad:2 * pad], f[:, pad + size:])
    f[:, size:size + pad] = np.maximum(f[:, size:size + pad], f[:, :pad])
    f = cv2.GaussianBlur(f, (0, 0), 0.18 * ppu)[pad:pad + size, pad:pad + size]
    return f / 255.0


def sample_tile(tile, xs, ys, scale=1.0, angle=0.0, ox=0.0, oy=0.0) -> np.ndarray:
    """Bilinear lookup of a periodic tile at rotated / shifted coordinates (px)."""
    n = tile.shape[0]
    c, s = np.cos(angle) * scale, np.sin(angle) * scale
    u = np.mod(xs * c + ys * s + ox, n).astype(np.float32)
    v = np.mod(-xs * s + ys * c + oy, n).astype(np.float32)
    return cv2.remap(tile, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def tile_window(tile, shape, step=1.0, angle=0.0, ox=0.0, oy=0.0, stretch=1.0) -> np.ndarray:
    """:func:`sample_tile` for a regular grid; ``step`` tile px per output px.

    ``stretch`` < 1 draws the pattern out along ``angle``.
    """
    c, s = np.cos(angle) * step, np.sin(angle) * step
    m = np.float32([[c * stretch, s * stretch, ox], [-s, c, oy]])
    return cv2.warpAffine(tile, m, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_WRAP)


# ── data ─────────────────────────────────────────────────────────────────────

@dataclass
class Nucleus:
    """A nucleus (or mitotic chromosome mass) as a stack of optical planes."""

    x: float
    y: float
    a: float                # semi axes of the outline
    b: float
    angle: float
    height: float
    z0: float               # mid height
    harmonics: np.ndarray   # (amplitude, phase) of outline modes 2..5
    phase: int = INTERPHASE
    dna: float = 1.0        # 1 = G1, 2 = G2/M content
    nucleoli: np.ndarray = field(default_factory=lambda: np.zeros((0, 5)))
    x0: float = 0.0         # window origin of ``stack``
    y0: float = 0.0
    stack: np.ndarray | None = None      # uint8 (planes, h, w) at NUC_PPU

    def radius(self, th):
        """Outline radius (µm) at angle ``th`` in the nuclear frame."""
        r = self.a * self.b / np.sqrt((self.b * np.cos(th)) ** 2 + (self.a * np.sin(th)) ** 2)
        w = 1.0
        for m, (amp, ph) in enumerate(self.harmonics.tolist(), start=2):
            w = w + amp * np.cos(m * th + ph)
        return r * w

    def rho(self, x, y):
        """Normalised radius: 0 at the centre, 1 on the outline."""
        dx, dy = x - self.x, y - self.y
        c, s = float(np.cos(self.angle)), float(np.sin(self.angle))
        u, v = dx * c + dy * s, -dx * s + dy * c
        return np.hypot(u, v) / self.radius(np.arctan2(v, u))

    def half_height(self, rho):
        """Half thickness of the flattened, round-shouldered nucleus."""
        return 0.5 * self.height * np.sqrt(np.clip(1.0 - np.clip(rho, 0, 1) ** 3.2, 0, 1))


@dataclass
class Cell:
    """One spread cell. ``sd`` is the distance to its edge (µm, > 0 inside)."""

    x: float
    y: float
    radius: float
    angle: float            # long axis
    elong: float
    nucleus: Nucleus | None = None
    x0: int = 0             # window origin (µm, may be negative: torus)
    y0: int = 0
    sd: np.ndarray | None = None         # float32 at SHAPE_PPU
    area: float = 0.0
    mitotic: bool = False
    copies: int = 2
    tint: float = 1.0       # cell-to-cell background brightness


# ── the culture ──────────────────────────────────────────────────────────────

class Culture:
    """Geometry of all cells plus the baked per-channel layers of the world."""

    def __init__(self, n_cells: int, width: int, height: int, ppu: int, seed: int):
        self.w, self.h, self.ppu = int(width), int(height), int(ppu)
        self.rng = np.random.default_rng(int(seed) + 5171)
        rng = self.rng
        self.t_low = noise_tile(rng, 512, 26.0)
        self.t_mid = noise_tile(rng, 512, 7.0)
        self.t_fine = noise_tile(rng, 512, 1.6)
        self.t_mito = _thread_tile(rng, 128.0, 4, 900)
        self.chromatin = _chromatin_tile(rng)

        self.cells = self._seed_cells(int(n_cells))
        self._spread()
        self._resolve_contacts()
        for c in self.cells:
            self._place_nucleus(c)
        self._frame_a_cell()
        for c in self.cells:
            self._build_stack(c.nucleus)
        self._bake()
        self._add_debris()

    # ── positions ────────────────────────────────────────────────────────

    def wrap(self, dx, dy):
        """Shortest displacement on the torus."""
        return (dx + self.w / 2) % self.w - self.w / 2, (dy + self.h / 2) % self.h - self.h / 2

    def _seed_cells(self, n: int) -> list[Cell]:
        rng = self.rng
        area = min(self.w * self.h / max(n, 1) * 0.86, 3900.0)
        r = np.sqrt(area / np.pi) * np.exp(rng.normal(0, 0.17, n))
        p = np.column_stack([rng.uniform(0, self.w, n), rng.uniform(0, self.h, n)])
        # cells settled at random and pushed each other apart while spreading;
        # stopping early keeps the crowded patches and gaps of a real dish
        for _ in range(70):
            dx, dy = self.wrap(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
            d = np.hypot(dx, dy) + np.eye(n) * 1e6
            push = np.clip(0.88 * (r[:, None] + r[None, :]) - d, 0, None) * 0.22
            p[:, 0] = (p[:, 0] + (push * dx / d).sum(1)) % self.w
            p[:, 1] = (p[:, 1] + (push * dy / d).sum(1)) % self.h
        n_mitotic = 0 if n < 8 else max(1, int(round(n * 0.045)))
        mitotic = set(rng.choice(n, n_mitotic, replace=False).tolist()) if n_mitotic else set()
        cells = []
        for i in range(n):
            spindly = rng.random() < 0.22
            cells.append(Cell(
                x=float(p[i, 0]), y=float(p[i, 1]), radius=float(r[i]),
                angle=float(rng.uniform(0, np.pi)),
                elong=float(rng.uniform(1.7, 2.5) if spindly else rng.uniform(1.0, 1.5)),
                mitotic=i in mitotic, tint=float(np.exp(rng.normal(0, 0.16)))))
        return cells

    # ── spreading ────────────────────────────────────────────────────────

    def _reach(self, i: int, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far cell ``i`` can spread along each direction before it meets a
        neighbour (or runs out of membrane). Also returns which directions are free."""
        c = self.cells[i]
        t = np.arange(1.0, 110.0, 1.0)
        px = np.cos(th)[:, None] * t
        py = np.sin(th)[:, None] * t

        def q(cell, x, y):
            ca, sa = np.cos(cell.angle), np.sin(cell.angle)
            u, v = x * ca + y * sa, -x * sa + y * ca
            e = np.sqrt(cell.elong)
            return np.hypot(u / e, v * e) / cell.radius

        own = q(c, px, py)
        other = np.full_like(own, 1e9)
        for j, o in enumerate(self.cells):
            if j == i:
                continue
            dx, dy = self.wrap(o.x - c.x, o.y - c.y)
            if np.hypot(dx, dy) < 150.0:
                other = np.minimum(other, q(o, px - dx, py - dy))
        limit = 1.42
        stop = (own > other) | (own > limit)
        k = np.argmax(stop, axis=1)
        free = own[np.arange(len(th)), k] > limit
        return t[k], free

    def _spread(self) -> None:
        """Stretch every cell between its adhesion pegs."""
        rng = self.rng
        s = SHAPE_PPU
        for i, c in enumerate(self.cells):
            if c.mitotic:      # rounds up: a disc of ~9-11 µm on thin tethers
                self._round_up(c)
                continue
            th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            reach, free = self._reach(i, th)
            sm = np.convolve(np.r_[reach[-3:], reach, reach[:3]], np.ones(7) / 7, "valid")
            order = np.argsort(-sm)
            pegs: list[int] = []
            for k in order:       # pegs prefer the corners between neighbours
                if all(min((k - q) % 96, (q - k) % 96) > 8 for q in pegs):
                    if len(pegs) < 3 or rng.random() < 0.72:
                        pegs.append(int(k))
                if len(pegs) >= 8:
                    break
            pegs = sorted(pegs)
            pts = []
            for a, k in enumerate(pegs):
                k2 = pegs[(a + 1) % len(pegs)]
                gap = (k2 - k) % 96 or 96
                f = rng.uniform(0.88, 1.10) if not free[k] else rng.uniform(0.62, 1.04)
                r0 = reach[k] * f + 1.5
                pts.append(r0 * np.array([np.cos(th[k]), np.sin(th[k])]))
                mid = (k + gap // 2) % 96
                r1 = reach[k2]
                chord = 0.5 * (r0 + r1) * np.cos(np.pi * gap / 96)
                if free[mid]:      # free edge: taut inward arc
                    rm = min(chord * rng.uniform(0.72, 1.0), reach[mid])
                else:              # contact: press against the neighbour
                    rm = max(chord, reach[mid] * rng.uniform(0.9, 1.12)) + 2.0
                    if rng.random() < 0.14:
                        rm *= 0.72     # ... or leave a gap between the pegs
                rm = max(rm, 0.36 * c.radius)
                pts.append(rm * np.array([np.cos(th[mid]), np.sin(th[mid])]))
            outline = _closed_spline(np.array(pts), 14)
            half = int(np.ceil(np.abs(outline).max())) + 9
            c.x0, c.y0 = int(np.floor(c.x)) - half, int(np.floor(c.y)) - half
            n = 2 * half * s
            sd = _polygon_distance((outline + [c.x - c.x0, c.y - c.y0]) * s, n) / s
            sd = cv2.GaussianBlur(sd, (0, 0), 1.6 * s)
            o = rng.uniform(0, 512, 6)
            # outlines meander; some stretches ruffle, others are pulled taut
            sd += rng.uniform(0.6, 1.7) * tile_window(self.t_low, sd.shape, rng.uniform(1.5, 2.8) / s, 0.0, o[0], o[1])
            ruffle = np.clip(0.15 + 0.8 * tile_window(self.t_low, sd.shape, 1.2 / s, 1.1, o[4], o[5]), 0, 1.6)
            sd += 0.8 * ruffle * tile_window(self.t_low, sd.shape, 9.0 / s, 0.7, o[2], o[3])
            c.sd = sd

    def _round_up(self, c: Cell) -> None:
        s = SHAPE_PPU
        rng = self.rng
        c.radius = float(rng.uniform(9.5, 11.5))
        half = 26
        c.x0, c.y0 = int(np.floor(c.x)) - half, int(np.floor(c.y)) - half
        n = 2 * half * s
        gy, gx = np.mgrid[0:n, 0:n].astype(np.float32) / s
        dx, dy = gx - (c.x - c.x0), gy - (c.y - c.y0)
        th = np.arctan2(dy, dx)
        r = c.radius * (1 + 0.06 * np.cos(2 * th + rng.uniform(0, 6)) + 0.035 * np.cos(3 * th + rng.uniform(0, 6))
                          + 0.02 * np.cos(5 * th + rng.uniform(0, 6)))
        c.sd = (r - np.hypot(dx, dy)).astype(np.float32)

    def _resolve_contacts(self) -> None:
        """Neighbours share one contact line and overlap a little across it."""
        rng = self.rng
        s = SHAPE_PPU
        old = [c.sd for c in self.cells]
        new = [sd.copy() for sd in old]
        for i, a in enumerate(self.cells):
            for j in range(i + 1, len(self.cells)):
                b = self.cells[j]
                dx, dy = self.wrap(b.x - a.x, b.y - a.y)
                # origin of b's window expressed in a's unwrapped frame
                bx0 = int(round(a.x + dx - (b.x - b.x0)))
                by0 = int(round(a.y + dy - (b.y - b.y0)))
                x0, y0 = max(a.x0, bx0), max(a.y0, by0)
                x1 = min(a.x0 + old[i].shape[1] // s, bx0 + old[j].shape[1] // s)
                y1 = min(a.y0 + old[i].shape[0] // s, by0 + old[j].shape[0] // s)
                if x1 <= x0 or y1 <= y0:
                    continue
                sa = np.s_[(y0 - a.y0) * s:(y1 - a.y0) * s, (x0 - a.x0) * s:(x1 - a.x0) * s]
                sb = np.s_[(y0 - by0) * s:(y1 - by0) * s, (x0 - bx0) * s:(x1 - bx0) * s]
                da, db = old[i][sa], old[j][sb]
                if not np.any((da > 0) & (db > 0)):
                    continue
                # mostly a narrow seam, sometimes one lamella rides far over the other
                lap = rng.uniform(4.0, 9.0) if rng.random() < 0.24 else rng.uniform(0.5, 2.2)
                lap = lap * (1 + 0.45 * tile_window(self.t_low, da.shape, 3.0, 0, *rng.uniform(0, 512, 2)))
                if a.mitotic or b.mitotic:      # spread neighbours tuck under the round cell
                    lap = 9.0
                new[i][sa] = np.minimum(new[i][sa], 0.5 * (da - db + lap))
                new[j][sb] = np.minimum(new[j][sb], 0.5 * (db - da + lap))
        for c, sd in zip(self.cells, new):
            sd = cv2.GaussianBlur(sd, (0, 0), 0.7 * s)
            mask = (sd > 0).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
            if n > 2:            # keep the piece that carries the cell body
                mask = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8)
            din = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            dout = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
            # exact near the edge (sub-pixel from the smooth field), true distance beyond
            far = np.where(mask > 0, din - 0.5, 0.5 - dout) / s
            g = np.hypot(cv2.Sobel(sd, cv2.CV_32F, 1, 0, scale=s / 8), cv2.Sobel(sd, cv2.CV_32F, 0, 1, scale=s / 8))
            near = np.clip(sd / np.maximum(g, 0.3), -1.5, 1.5)
            w = np.clip(1.5 - np.abs(far), 0, 1)
            c.sd = np.where(np.sign(near) == np.sign(far), w * near + (1 - w) * far, far).astype(np.float32)
            c.area = float(mask.sum()) / s ** 2
            # shrink the window to the cell
            ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
            y0, x0 = max(0, ys[0] // s - 2), max(0, xs[0] // s - 2)
            y1, x1 = min(sd.shape[0] // s, ys[-1] // s + 3), min(sd.shape[1] // s, xs[-1] // s + 3)
            c.sd = c.sd[y0 * s:y1 * s, x0 * s:x1 * s].copy()
            c.x0, c.y0 = c.x0 + int(x0), c.y0 + int(y0)

    def _frame_a_cell(self) -> None:
        """Put the slide on the stage so that the centre of travel is worth a look:
        a well-spread cell with neighbours, just off axis."""
        def appeal(c):
            near = sum(np.hypot(*self.wrap(o.nucleus.x - c.nucleus.x, o.nucleus.y - c.nucleus.y)) < 85
                       for o in self.cells)
            return -9 if c.mitotic else min(near, 5) - abs(c.area - 3800.0) / 1200.0
        best = max(self.cells, key=appeal)
        self.framed = self.cells.index(best)
        dx = int(round(self.w / 2 - 9 - best.nucleus.x))
        dy = int(round(self.h / 2 + 6 - best.nucleus.y))
        for c in self.cells:
            c.x, c.y, c.x0, c.y0 = c.x + dx, c.y + dy, c.x0 + dx, c.y0 + dy
            c.nucleus.x += dx
            c.nucleus.y += dy

    # ── nuclei ───────────────────────────────────────────────────────────

    def _place_nucleus(self, c: Cell) -> None:
        rng = self.rng
        s = SHAPE_PPU
        if c.mitotic:
            phase = ANAPHASE if rng.random() < 0.4 else METAPHASE
            c.nucleus = Nucleus(c.x, c.y, c.radius, c.radius, float(rng.uniform(0, np.pi)),
                                8.0, Z_GLASS + 4.6, np.zeros((0, 2)), phase, 2.0)
            return
        dna = float(rng.choice([1.0, 1.4, 2.0], p=[0.6, 0.2, 0.2]))
        area = 265.0 * dna ** 0.45 * float(np.exp(rng.normal(0, 0.12)))
        area = min(area, 0.26 * max(c.area, 120.0))
        asp = float(np.clip(1.0 + abs(rng.normal(0.32, 0.16)) + 0.14 * (c.elong - 1), 1.05, 1.9))
        b = np.sqrt(area / np.pi / asp)
        # sits in the roomiest part of the cell, but rarely dead centre
        gy, gx = np.mgrid[0:c.sd.shape[0], 0:c.sd.shape[1]].astype(np.float32) / s
        m = c.sd > 0
        mx, my = gx[m].mean(), gy[m].mean()
        ang = rng.uniform(0, 2 * np.pi)
        off = 0.16 * c.radius * rng.random()
        score = np.minimum(c.sd, 1.5 * b) - 0.24 * np.hypot(gx - mx - off * np.cos(ang), gy - my - off * np.sin(ang))
        k = int(np.argmax(score))
        x, y = gx.flat[k], gy.flat[k]
        room = float(c.sd.flat[k])
        if room < 1.25 * b:
            b = max(3.2, room / 1.25)
        # long axis follows the cell body around it
        w = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * (0.8 * c.radius) ** 2)) * m
        ww = w.sum() + 1e-6
        cxx = (w * (gx - x) ** 2).sum() / ww
        cyy = (w * (gy - y) ** 2).sum() / ww
        cxy = (w * (gx - x) * (gy - y)).sum() / ww
        ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy) + rng.normal(0, 0.22)
        amp = np.array([0.045, 0.030, 0.014, 0.010]) * np.abs(rng.normal(0.6, 0.6, 4))
        if rng.random() < 0.18:
            amp[0:2] += (0.07, 0.05)        # kidney / bean shaped
        har = np.column_stack([amp, rng.uniform(0, 2 * np.pi, 4)])
        h = float(np.clip(rng.normal(3.8, 0.55), 2.8, 5.2))
        nu = Nucleus(c.x0 + float(x), c.y0 + float(y), b * asp, b, float(ang), h,
                     Z_GLASS + 0.35 + h / 2, har, INTERPHASE, dna)
        n_no = int(rng.choice([1, 2, 3, 4, 5], p=[0.14, 0.30, 0.30, 0.17, 0.09]))
        spots = []
        for _ in range(60):
            if len(spots) == n_no:
                break
            t, q = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 0.42))
            r = nu.radius(t) * q
            u, v = r * np.cos(t), r * np.sin(t)
            rad = float(np.clip(rng.lognormal(0.18, 0.38), 0.6, 2.5)) * (b / 7.2)
            if any(np.hypot(u - o[0], v - o[1]) < rad + o[3] + 0.8 for o in spots):
                continue
            spots.append((u, v, nu.z0 + rng.uniform(-0.2, 0.25) * h, rad, rng.uniform(0, 512)))
        nu.nucleoli = np.array(spots, dtype=float).reshape(-1, 5)
        c.nucleus = nu

    def _nucleoli(self, nu: Nucleus, x0: float, y0: float, ppu: int, shape):
        """Yield (window, lateral distance / radius, height, radius) per nucleolus.

        Lumpy, not round: compound bodies grown from several organiser regions.
        The same field shapes them in every channel.
        """
        ca, sa = float(np.cos(nu.angle)), float(np.sin(nu.angle))
        for u, v, z, r, o in nu.nucleoli.tolist():
            cx, cy = (nu.x + u * ca - v * sa - x0) * ppu, (nu.y + u * sa + v * ca - y0) * ppu
            h = int(np.ceil(2.1 * r * ppu)) + 1
            iy, ix = max(0, int(cy) - h), max(0, int(cx) - h)
            win = np.s_[iy:min(shape[0], int(cy) + h), ix:min(shape[1], int(cx) + h)]
            gy, gx = np.mgrid[win].astype(np.float32)
            dx, dy = (gx - cx) / (r * ppu), (gy - cy) / (r * ppu)
            lump = 0.24 * sample_tile(self.t_low, dx * 34, dy * 34, 1.0, 0.0, o, 1.7 * o)
            yield win, np.hypot(dx, dy) + lump, z, r

    def _build_stack(self, nu: Nucleus) -> None:
        """Fill the optical planes of a nucleus with chromatin.

        Flattened body with rounded shoulders, two-scale chromatin mottle, a
        denser shell under the envelope and around the nucleoli, and nucleoli as
        dark holes that each live at their own height.
        """
        rng = self.rng
        s = NUC_PPU
        half = 13.0 if nu.phase != INTERPHASE else 1.3 * nu.a + 1.5
        n = int(np.ceil(2 * half)) * s
        half = n / s / 2
        nu.x0, nu.y0 = np.floor(nu.x - half), np.floor(nu.y - half)
        gy, gx = np.mgrid[0:n, 0:n].astype(np.float32)
        X, Y = gx / s + float(nu.x0), gy / s + float(nu.y0)
        ang, ox, oy = rng.uniform(0, 6.28), rng.uniform(0, 256), rng.uniform(0, 256)
        k0 = int(rng.integers(0, 16))
        planes = [tile_window(self.chromatin[(k0 + k) % 16], (n, n), 1.0, ang, ox, oy) for k in range(N_PLANES)]
        ca, sa = float(np.cos(nu.angle)), float(np.sin(nu.angle))
        U = (X - nu.x) * ca + (Y - nu.y) * sa
        V = -(X - nu.x) * sa + (Y - nu.y) * ca
        stack = np.zeros((N_PLANES, n, n), np.uint8)
        if nu.phase != INTERPHASE:
            self._chromosomes(nu, stack, planes, U, V)
            return
        rho = np.hypot(U, V) / nu.radius(np.arctan2(V, U))
        hh = nu.half_height(rho).astype(np.float32)
        edge = (1.0 - rho) * nu.b                     # µm inside the outline
        bodies = list(self._nucleoli(nu, nu.x0, nu.y0, s, (n, n)))
        for k, z in enumerate(PLANE_Z):
            dz = z - nu.z0
            occ = np.clip((hh - abs(dz)) / PLANE_DZ + 0.5, 0, 1) * np.clip(edge / 0.25 + 0.5, 0, 1)
            if not occ.any():
                continue
            # distance to the nuclear surface: a thin shell of heterochromatin
            shell = np.exp(-np.maximum(np.minimum(edge, 1.4 * (hh - abs(dz))), 0) / 0.45)
            t = planes[k]
            rho_dna = 0.95 + 0.34 * t + 0.42 * np.maximum(t - 0.8, 0) ** 1.4 + 0.42 * shell
            for win, dist, nz, r in bodies:
                q = np.hypot(np.maximum(dist, 0), 1.1 * (z - nz) / r)
                hole = np.clip((1.10 - q) / 0.26, 0, 1)
                rim = np.exp(-((q - 1.26) / 0.18) ** 2)
                rho_dna[win] = (rho_dna[win] * (1 - 0.88 * hole)
                                + 0.55 * rim * (1 - hole) * np.clip(0.6 + 0.6 * t[win], 0, 2))
            stack[k] = np.clip(occ * np.maximum(rho_dna, 0.08) * 88.0 * nu.dna ** 0.25, 0, 255)
        nu.stack = stack

    def _chromosomes(self, nu, stack, planes, U, V) -> None:
        """Condensed chromosomes: a metaphase plate (edge-on or face-on) or anaphase."""
        rng = self.rng
        lump = tile_window(self.t_mid, U.shape, 1.15, 0.4, *rng.uniform(0, 512, 2))
        face_on = nu.phase == METAPHASE and rng.random() < 0.3
        for k, z in enumerate(PLANE_Z):
            dz = z - nu.z0
            zf = np.sqrt(max(0.0, 1 - (dz / 5.2) ** 2))
            if zf <= 0:
                continue
            if nu.phase == ANAPHASE:
                d = -np.inf
                for side in (-1, 1):
                    v0 = side * 4.9 - side * 0.030 * U ** 2
                    d = np.maximum(d, np.minimum(6.0 * zf - np.abs(U), 1.35 - np.abs(V - v0)))
            elif face_on:
                rr = np.hypot(U, V)
                d = np.minimum(6.6 - rr, rr - 1.6) if abs(dz) < 1.6 else np.full_like(U, -9.0)
            else:
                d = np.minimum(7.4 * zf - np.abs(U), 1.75 - np.abs(V + 0.012 * U ** 2))
            d = d + 0.42 * lump + 0.12 * planes[k]
            occ = np.clip(d / 0.45 + 0.5, 0, 1)
            stack[k] = np.clip(occ * (1.0 + 0.16 * planes[k]) * 104.0, 0, 255)
        nu.stack = stack

    # ── baking the thin layers ───────────────────────────────────────────

    def _add(self, layer: np.ndarray, win: np.ndarray, x0: float, y0: float) -> None:
        """Add a window (origin in µm) to a periodic world layer."""
        (h, w), p = layer.shape, self.ppu
        oy, ox = int(round(y0 * p)), int(round(x0 * p))
        # the window may cross the seam: add it piece by piece
        for wy in range(oy // h, (oy + win.shape[0] - 1) // h + 1):
            a0, a1 = max(oy, wy * h), min(oy + win.shape[0], (wy + 1) * h)
            for wx in range(ox // w, (ox + win.shape[1] - 1) // w + 1):
                b0, b1 = max(ox, wx * w), min(ox + win.shape[1], (wx + 1) * w)
                layer[a0 - wy * h:a1 - wy * h, b0 - wx * w:b1 - wx * w] += win[a0 - oy:a1 - oy, b0 - ox:b1 - ox]

    def _bake(self) -> None:
        """Paint cytoplasm, membrane and optical path of all cells, place all RNA."""
        p = self.ppu
        shape = (self.h * p, self.w * p)
        self.cyto_low = np.zeros(shape, np.float32)    # µm of cytoplasm near the glass
        self.cyto_high = np.zeros(shape, np.float32)   # ... and above ~1 µm
        self.mem_low = np.zeros(shape, np.float32)     # membrane stain, ventral + lamella
        self.mem_high = np.zeros(shape, np.float32)    # Golgi, nuclear envelope
        self.phi = np.zeros(shape, np.float32)         # optical phase (rad)
        self.labels = np.zeros((self.h * SHAPE_PPU, self.w * SHAPE_PPU), np.uint16)
        cover = np.zeros(self.labels.shape, np.uint8)
        for i, c in enumerate(self.cells):
            ys = (np.arange(c.sd.shape[0]) + c.y0 * SHAPE_PPU) % cover.shape[0]
            xs = (np.arange(c.sd.shape[1]) + c.x0 * SHAPE_PPU) % cover.shape[1]
            ix = np.ix_(ys, xs)
            cover[ix] += (c.sd > 0).astype(np.uint8)
            self.labels[ix] = np.where((c.sd > 0) & ((self.labels[ix] == 0) | (c.sd > 1.5)), i + 1, self.labels[ix])
        self._impulses = np.zeros((2, *shape), np.float32)
        for c in self.cells:
            self._bake_cell(c, cover)
        s = 0.18 * p                                   # ~0.4 µm wide, unit peak
        for dots, layer in zip(self._impulses, (self.mem_low, self.mem_high)):
            dots = cv2.GaussianBlur(dots, (0, 0), s, borderType=cv2.BORDER_REFLECT) * (2 * np.pi * s * s)
            layer += 0.85 * dots
            self.phi += 0.050 * cv2.GaussianBlur(dots, (0, 0), 0.2 * p)
        del self._impulses

    def _bake_cell(self, c: Cell, cover: np.ndarray) -> None:
        rng = self.rng
        p, nu = self.ppu, c.nucleus
        shape = (c.sd.shape[0] // SHAPE_PPU * p, c.sd.shape[1] // SHAPE_PPU * p)
        gy, gx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
        d = cv2.resize(c.sd, shape[::-1], interpolation=cv2.INTER_CUBIC)
        o = rng.uniform(0, 512, 12).tolist()
        ang, q = float(rng.uniform(0, np.pi)), 4.0 / p
        fine = tile_window(self.t_fine, shape, q, ang, o[0], o[1])
        mid = tile_window(self.t_mid, shape, q, ang, o[2], o[3])
        low = tile_window(self.t_low, shape, q, ang, o[4], o[5])
        mito = tile_window(self.t_mito, shape, q, ang, o[6], o[7])
        d = d + 0.10 * mid * np.exp(-np.abs(d))
        m = np.clip(d / 0.45 + 0.5, 0, 1)
        X, Y = gx / p + c.x0, gy / p + c.y0
        dp = np.maximum(d, 0)
        if c.mitotic:
            r = np.hypot(X - c.x, Y - c.y) / c.radius
            tall = 12.0 * np.sqrt(np.clip(1 - np.minimum(r, 1) ** 2.4, 0, 1))
            cyt = m * (0.3 + 0.8 * tall) * (1 + 0.10 * mid)
            h_nuc = np.zeros_like(cyt)
            rho = np.full_like(cyt, 9.0)
            inside = np.zeros_like(cyt)
            optical = 0.195 * m * tall * (1 + 0.035 * mid + 0.03 * low)
        else:
            rho = nu.rho(X, Y).astype(np.float32)
            dn = np.maximum(rho - 1, 0) * nu.b
            inside = np.clip((1 - rho) * nu.b / 0.5 + 0.5, 0, 1)
            h_nuc = 2 * nu.half_height(rho).astype(np.float32) * inside
            # thin lamella, thicker cell body around the nucleus
            reach = rng.uniform(4.6, 8.6)          # some cells keep their organelles close, others spread them
            body = (rng.uniform(1.7, 2.9) + 0.35 * low) * np.exp(-(dn / (reach + 0.8 * mid)) ** 2)
            cyt = 0.20 + 0.75 * (1 - np.exp(-dp / 5.0)) + body * (1 - np.exp(-dp / 3.0))
            over = 0.55 + 0.55 * np.clip(rho, 0, 1) ** 5 * body
            cyt = inside * over + (1 - inside) * cyt
            cyt = m * cyt * (1 + 0.14 * mid)
            optical = 0.115 * cyt * (1 - 0.08 * mid) + 0.078 * h_nuc

        # diffuse probe + autofluorescence: mitochondria stand out a little
        organelles = 0.80 + 0.42 * mito * np.clip(cyt, 0, 1.5) + 0.10 * fine + 0.12 * low
        glow = cyt * np.maximum(organelles, 0.2) * c.tint
        lo = np.minimum(cyt, 1.0) / np.maximum(cyt, 1e-3)
        nucleolar = np.zeros_like(cyt)
        for win, dist, _z, _r in self._nucleoli(nu, c.x0, c.y0, p, shape):
            nucleolar[win] = np.maximum(nucleolar[win], np.clip((1.16 - dist) / 0.5, 0, 1))
        self._add(self.cyto_low, glow * lo, c.x0, c.y0)
        self._add(self.cyto_high, glow * (1 - lo) + c.tint * h_nuc * (0.36 + 0.20 * nucleolar), c.x0, c.y0)

        # membrane stain (WGA): sheet, folded rim, Golgi ribbon, nuclear envelope
        rim_gain = np.clip(0.60 + 0.75 * low + 0.45 * mid, 0.05, 2.4)
        rim = np.exp(-((d - 0.35) / 0.42) ** 2) * rim_gain
        sheet = m * (0.34 + 0.08 * fine + 0.045 * mid + 0.05 * low) + 0.07 * cyt * (1 + 0.5 * mito)
        self._add(self.mem_low, sheet + 0.85 * rim * (2.6 if c.mitotic else 1.0), c.x0, c.y0)
        self._vesicles(c, cyt, d)
        if c.mitotic:
            high = 0.10 * cyt * (1 + 0.2 * fine)
        else:
            th = float(rng.uniform(0, 2 * np.pi))
            off = float(nu.radius(th - nu.angle)) + 2.2
            gxo, gyo = X - nu.x - off * np.cos(th), Y - nu.y - off * np.sin(th)
            along, across = -gxo * np.sin(th) + gyo * np.cos(th), gxo * np.cos(th) + gyo * np.sin(th)
            golgi = np.exp(-(along / 5.0) ** 2 - ((across + 0.05 * along ** 2) / 2.2) ** 2) * np.clip(1 + 0.8 * mid, 0, 2)
            ribbon = tile_window(self.t_mito, shape, 7.5 / p, ang + 1, o[8], o[9])
            envelope = np.exp(-((rho - 1) * nu.b / 0.45) ** 2) * np.clip(1 + 0.35 * mid + 0.3 * low, 0.2, 2)
            high = (golgi * m * (0.35 + 2.4 * ribbon) + 0.62 * envelope
                    + inside * (0.28 + 0.05 * fine) + 0.06 * np.maximum(cyt - 0.8, 0) * (1 + 1.2 * mito))
        self._add(self.mem_high, high, c.x0, c.y0)
        self._microspikes(c, cover)

        # optical path for transmitted light
        # stress fibres come in a few bundles, not as a grating over the whole cell
        fibres = tile_window(self.t_mid, shape, 1.9 * q, c.angle, o[10], o[11], stretch=0.06)
        bundles = np.clip(0.9 * tile_window(self.t_low, shape, 0.8 * q, 0.3, o[11], o[10]), 0, 1.5)
        optical = (optical + 0.19 * nucleolar
                   + rng.uniform(0.055, 0.110) * mito * (0.75 + 0.3 * low + 0.2 * mid) * np.clip(cyt, 0, 1.6) * (1 - inside)
                   + 0.026 * fine * m * np.clip(cyt, 0.3, 1.5) + rng.uniform(0.0, 0.020) * fibres * bundles * m * (1 - inside)
                   + 0.05 * np.exp(-((d - 0.3) / 0.5) ** 2) * rim_gain
                   + 0.07 * np.exp(-((rho - 1) * nu.b / 0.35) ** 2))
        if c.mitotic:      # condensed chromosomes are the densest thing around
            self._add_chromosome_phase(nu)
        self._add(self.phi, optical, c.x0, c.y0)
        self._transcribe(c, cyt, h_nuc)

    def _vesicles(self, c: Cell, cyt: np.ndarray, d: np.ndarray) -> None:
        """Endosomes and lysosomes: glycan-rich dots, dense near the nucleus.

        Collected as impulses for the whole world and blurred once at the end.
        """
        rng, p = self.rng, self.ppu
        n = int(rng.lognormal(5.1, 0.45)) // (6 if c.mitotic else 1)
        w = np.cumsum((np.maximum(cyt[::2, ::2] - 0.25, 0) ** 1.6 * (d[::2, ::2] > 0.5)).ravel(), dtype=np.float64)
        k = np.minimum(np.searchsorted(w, rng.uniform(0, w[-1], n)), len(w) - 1)
        iy, ix = np.divmod(k, (cyt.shape[1] + 1) // 2)
        ys = (2 * iy + rng.integers(0, 2, n) + c.y0 * p) % self.mem_low.shape[0]
        xs = (2 * ix + rng.integers(0, 2, n) + c.x0 * p) % self.mem_low.shape[1]
        size = np.clip(rng.lognormal(-0.5, 0.65, n), 0.1, 4.0).astype(np.float32)
        low = rng.random(n) < 0.45
        np.add.at(self._impulses[0], (ys[low], xs[low]), size[low])
        np.add.at(self._impulses[1], (ys[~low], xs[~low]), size[~low])

    def _add_chromosome_phase(self, nu: Nucleus) -> None:
        """Dark plate inside the bright, round mitotic cell.

        The cell is so thick that its phase has gone past the darkest shade of
        phase contrast and looks bright again; the plate must not add to that.
        Dense chromatin scatters light away, which a phase object cannot do, so
        the effect is painted as a phase deficit.
        """
        proj = np.minimum(nu.stack.sum(0, dtype=np.float32) * (PLANE_DZ / 104.0) / 6.0, 1.0)
        k = NUC_PPU // self.ppu
        if k > 1:
            proj = cv2.resize(proj, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        self._add(self.phi, -0.50 * proj, nu.x0, nu.y0)

    def _microspikes(self, c: Cell, cover: np.ndarray) -> None:
        """Filopodia and retraction fibres on edges that face bare glass."""
        rng, s, p = self.rng, SHAPE_PPU, self.ppu
        cs, _ = cv2.findContours((c.sd > 0.2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return
        con = max(cs, key=len)[:, 0].astype(np.float64)
        gx = cv2.Sobel(c.sd, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(c.sd, cv2.CV_32F, 0, 1)
        n = int(rng.poisson(13 if not c.mitotic else 16))
        drawn = 0
        pad = 14                                   # µm, longer than any spike
        im = np.zeros(((c.sd.shape[0] // s + 2 * pad) * p, (c.sd.shape[1] // s + 2 * pad) * p), np.uint8)
        hot = rng.uniform(0, len(con), 3)          # spikes come in bunches
        for _ in range(n):
            k = int(rng.normal(hot[rng.integers(3)], 0.05 * len(con))) % len(con)
            x, y = con[k]
            v = -np.array([gx[int(y), int(x)], gy[int(y), int(x)]], float)
            v /= np.hypot(*v) + 1e-6
            wx = int((x + 6 * v[0]) + c.x0 * s) % cover.shape[1]
            wy = int((y + 6 * v[1]) + c.y0 * s) % cover.shape[0]
            if cover[wy, wx]:
                continue
            L = float(np.clip(rng.lognormal(1.05, 0.5), 1.5, 8.0)) * (1.6 if c.mitotic else 1.0)
            a = np.arctan2(v[1], v[0]) + rng.normal(0, 0.42)
            t = np.linspace(-0.6, L, 8)
            bend = rng.normal(0, 0.012) * t ** 2
            q = pad + np.column_stack([x / s + t * np.cos(a) - bend * np.sin(a), y / s + t * np.sin(a) + bend * np.cos(a)])
            cv2.polylines(im, [np.rint(q * p * 16).astype(np.int32)], False, int(rng.uniform(40, 200)), 1, cv2.LINE_AA, 4)
            drawn += 1
        if drawn:
            f = cv2.GaussianBlur(im.astype(np.float32) / 255.0, (0, 0), 0.16 * p)
            self._add(self.mem_low, 1.1 * f, c.x0 - pad, c.y0 - pad)
            self._add(self.phi, 0.12 * f, c.x0 - pad, c.y0 - pad)

    # ── RNA ──────────────────────────────────────────────────────────────

    def _transcribe(self, c, cyt, h_nuc) -> None:
        """Remember where RNA can be; :mod:`probes` draws the molecules."""
        # free cytoplasm by volume, with patches that organelles keep clear
        w = np.maximum(cyt - 0.12, 0) * np.clip(1 + 0.45 * tile_window(
            self.t_mid, cyt.shape, 2.2 / self.ppu, 0.2, *self.rng.uniform(0, 512, 2)), 0.1, 2.2)
        w = cv2.resize(w, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        if c.mitotic:      # condensed chromosomes exclude RNA
            nu = c.nucleus
            k = 2 * NUC_PPU // self.ppu
            dna = cv2.resize(nu.stack.max(0), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) > 8
            oy, ox = int(round((nu.y0 - c.y0) * self.ppu / 2)), int(round((nu.x0 - c.x0) * self.ppu / 2))
            ys, xs = np.nonzero(dna)
            ys, xs = ys + oy, xs + ox
            ok = (ys >= 0) & (xs >= 0) & (ys < w.shape[0]) & (xs < w.shape[1])
            w[ys[ok], xs[ok]] = 0
        c.rna_cdf = np.cumsum(w.ravel(), dtype=np.float64)
        c.rna_w = w.shape[1]
        c.cyt = cv2.resize(cyt, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        c.h_nuc = cv2.resize(h_nuc, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    def cytoplasmic_points(self, c: Cell, n: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``n`` positions distributed by cytoplasmic volume of cell ``c``."""
        k = np.searchsorted(c.rna_cdf, rng.uniform(0, c.rna_cdf[-1], n))
        k = np.minimum(k, len(c.rna_cdf) - 1)
        iy, ix = np.divmod(k, c.rna_w)
        q = 2.0 / self.ppu
        x = c.x0 + (ix + rng.uniform(0, 1, n)) * q
        y = c.y0 + (iy + rng.uniform(0, 1, n)) * q
        t, hn = c.cyt[iy, ix], c.h_nuc[iy, ix]
        u = rng.uniform(0.08, 0.92, n) * t
        # above a nucleus the cytoplasm is split into a thin floor and a thin roof
        z = Z_GLASS + np.where((hn > 0.5) & (u > 0.45), u + hn, u)
        return x, y, z

    def nuclear_points(self, nu: Nucleus, n: int, rng, rho_max=0.85, sep=0.0):
        """``n`` positions inside a nucleus, outside its nucleoli, ``sep`` µm apart."""
        out: list[tuple[float, float, float]] = []
        for _ in range(n):
            for _try in range(60):
                t, q = rng.uniform(0, 2 * np.pi), rho_max * np.sqrt(rng.random())
                r = float(nu.radius(t)) * q
                u, v = r * np.cos(t), r * np.sin(t)
                z = nu.z0 + rng.uniform(-0.75, 0.75) * float(nu.half_height(np.array(q)))
                if any(np.sqrt((u - o[0]) ** 2 + (v - o[1]) ** 2 + (z - o[2]) ** 2) < o[3] for o in nu.nucleoli):
                    continue
                if _try < 40 and any(np.hypot(u - o[0], v - o[1]) < sep for o in out):
                    continue
                break
            out.append((u, v, z))
        a = np.array(out, float).reshape(-1, 3)
        ca, sa = np.cos(nu.angle), np.sin(nu.angle)
        return nu.x + a[:, 0] * ca - a[:, 1] * sa, nu.y + a[:, 0] * sa + a[:, 1] * ca, a[:, 2]

    # ── things that are not cells ────────────────────────────────────────

    def _add_debris(self) -> None:
        """Blebs of dead cells, precipitate, a textile fibre: the usual company."""
        rng, p = self.rng, self.ppu
        scale = self.w * self.h / 512.0 ** 2
        pts = []       # x, y, z, brightness in (red, green, dapi, membrane)
        for _ in range(int(rng.poisson(9 * scale))):          # blebs and vesicles on the glass
            x, y, r = rng.uniform(0, self.w), rng.uniform(0, self.h), float(rng.lognormal(0.1, 0.4))
            n = int(8 * r + 6)
            q = rng.normal(0, 0.45 * r, (n, 3))
            g = np.exp(rng.normal(-1.1, 0.6, 4)) * (1.0, 1.3, 0.35, 2.2)
            pts += [(x + a, y + b, Z_GLASS + r + abs(e), *(g * 3.2 / n)) for a, b, e in q]
            self._bump(x, y, r, 0.45)
        for _ in range(int(rng.poisson(1.6 * scale))):        # one dead cell gone to pieces
            x, y = rng.uniform(0, self.w), rng.uniform(0, self.h)
            for _ in range(int(rng.integers(4, 9))):
                r = float(rng.uniform(0.7, 2.0))
                cx, cy, cz = x + rng.normal(0, 3.2), y + rng.normal(0, 3.2), Z_GLASS + rng.uniform(1.5, 5.5)
                n = int(18 * r ** 2) + 6
                q = rng.normal(0, 1, (n, 3))
                q *= r * rng.uniform(0, 1, (n, 1)) ** (1 / 3) / np.linalg.norm(q, axis=1, keepdims=True)
                pts += [(cx + a, cy + b, cz + e, 0.05, 0.07, 1.5, 0.12) for a, b, e in q]
                self._bump(cx, cy, r * 1.2, 0.5)
        self.fibre = rng.random() < 0.55
        if self.fibre:                                        # lint, lying on top of the cells
            a, x, y = rng.uniform(0, 6.28), rng.uniform(0, self.w), rng.uniform(0, self.h)
            z, da = 5.0, rng.normal(0, 0.012)
            for _ in range(int(rng.uniform(260, 420))):
                da = 0.97 * da + rng.normal(0, 0.0022)
                a += da
                x, y, z = x + 0.4 * np.cos(a), y + 0.4 * np.sin(a), z + rng.normal(0, 0.05)
                e = rng.normal(0, 0.35, 2)
                pts.append((x + e[0], y + e[1], z, 0.05, 0.10, 0.75, 0.05))
        self.debris = np.array(pts, np.float64).reshape(-1, 7)

    def _bump(self, x: float, y: float, r: float, phase: float) -> None:
        """Refractile blob in the optical path."""
        p = self.ppu
        h = int(np.ceil(r + 1.5))
        x0, y0 = int(np.floor(x)) - h, int(np.floor(y)) - h
        gy, gx = np.mgrid[0:(2 * h + 1) * p, 0:(2 * h + 1) * p] / p
        dx, dy = gx - (x - x0), gy - (y - y0)
        o = self.rng.uniform(0, 512, 2)
        q = np.hypot(dx, dy) / r + 0.16 * sample_tile(self.t_low, dx / r * 28, dy / r * 28, 1.0, 0.0, *o)
        self._add(self.phi, (phase * np.sqrt(np.clip(1 - np.maximum(q, 0) ** 2, 0, 1))).astype(np.float32), x0, y0)


# ── geometry helpers ─────────────────────────────────────────────────────────

def _closed_spline(p: np.ndarray, per: int) -> np.ndarray:
    """Closed Catmull-Rom curve through the points ``p``."""
    a, b, c, d = np.roll(p, 1, 0), p, np.roll(p, -1, 0), np.roll(p, -2, 0)
    t = np.linspace(0, 1, per, endpoint=False)[None, :, None]
    a, b, c, d = (v[:, None, :] for v in (a, b, c, d))
    k = 0.5
    m1, m2 = k * (c - a), k * (d - b)
    out = ((2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * m1
           + (-2 * t ** 3 + 3 * t ** 2) * c + (t ** 3 - t ** 2) * m2)
    return out.reshape(-1, 2)


def _polygon_distance(poly: np.ndarray, n: int) -> np.ndarray:
    """Signed distance (px, > 0 inside) to a polygon on an ``n x n`` grid."""
    m = np.zeros((n, n), np.uint8)
    cv2.fillPoly(m, [np.rint(poly * 16).astype(np.int32)], 1, shift=4)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
