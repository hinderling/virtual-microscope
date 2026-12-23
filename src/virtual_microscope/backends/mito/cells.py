"""The cell bodies that house the mitochondria: outline, nucleus, thickness, microtubule tracks.

Cells are spread on glass.  Each hangs between a handful of adhesion corners; the edge between two
corners is either pulled inwards by tension (concave arc) or pushed out as a lamellipodium (convex,
ruffling).  Neighbours overlap by a thin margin of lamella and leave some glass bare, as fibroblast-like
cells do.  Corners, arcs and nuclei creep slowly and continuously.

Everything the organelles need to know about their cell is sampled from coarse grids:

  F_IN      1 deep inside the cell, 0.5 at its edge, 0 outside (blurred footprint)
  F_NUC     the same for the nucleus
  F_H       local height of the cell (world px)
  F_TX, F_TY  direction of the microtubule tracks (sign is arbitrary)

The grid reaches ``PAD`` px beyond the world so that nothing ends at the border of the image.
World scale: 6 px are about 1 um.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

PAD = 64                  # px simulated beyond the visible world
CELL = 2.0                # px per grid cell
F_IN, F_NUC, F_H, F_TX, F_TY = range(5)

H_EDGE, H_LAMELLA, H_BODY = 2.4, 3.2, 26.0     # height of edge, lamella and perinuclear body (px)
N_ARC = 18                # outline points per arc
N_NUC = 64                # outline points of a nucleus


def _ou(x: np.ndarray, tau: float, sd: float, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Ornstein-Uhlenbeck update, independent of how time is divided."""
    a = math.exp(-dt / tau)
    return x * a + sd * math.sqrt(1.0 - a * a) * rng.standard_normal(x.shape)


def smooth_noise(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Periodic Gaussian noise tile ``(n, n)`` with zero mean and unit variance."""
    k = np.fft.fftfreq(n)
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    t = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * g))
    return ((t - t.mean()) / t.std()).astype(np.float32)


class _Body:
    """One cell: resting shape plus the slow deviations from it."""

    def __init__(self, centre, angles, reach, sag, nucleus, full, rng):
        self.centre = np.asarray(centre, float)
        self.angles, self.reach, self.sag = angles, reach, sag
        self.nuc_c, self.nuc_a, self.nuc_b, self.nuc_ang = nucleus
        self.full = full
        n = len(angles)
        self.d_reach, self.d_ang, self.d_sag = np.zeros(n), np.zeros(n), np.zeros(n)
        self.ruffle = rng.standard_normal((n, 3))
        self.nuc_modes = rng.normal(0.0, 1.0, 8)
        self.nuc_amp = np.repeat([0.075, 0.048, 0.022, 0.011], 2) * rng.uniform(0.55, 1.5)
        self.nuc_d = np.zeros(3)
        self.outline = self.nucleus = None
        self.mtoc = np.zeros(2)       # centrosome relative to the nucleus centre
        self.polar = (1.0, 0.0)       # the side the cell is denser on
        self.swirl = 0.0              # how far the array sweeps away from straight radial
        self.load = 1.0               # this cell's share of the mitochondrial mass

    def advance(self, dt, rng):
        self.d_reach = _ou(self.d_reach, 70.0, 5.0, dt, rng)
        self.d_ang = _ou(self.d_ang, 90.0, 0.025, dt, rng)
        self.d_sag = _ou(self.d_sag, 45.0, 0.030, dt, rng)
        self.ruffle = _ou(self.ruffle, 14.0, 1.0, dt, rng)
        self.nuc_modes = _ou(self.nuc_modes, 120.0, 1.0, dt, rng)
        self.nuc_d = _ou(self.nuc_d, 80.0, 1.0, dt, rng)

    def shape(self):
        """Outline and nuclear envelope as closed polylines in world px."""
        a = self.angles + self.d_ang
        r = self.reach + self.d_reach
        p = self.centre + np.column_stack([np.cos(a), np.sin(a)]) * r[:, None]
        q = np.roll(p, -1, axis=0)
        chord = q - p
        size = np.hypot(chord[:, 0], chord[:, 1])
        normal = np.column_stack([chord[:, 1], -chord[:, 0]]) / size[:, None]      # outwards
        t = np.arange(N_ARC) / N_ARC
        bow = 4.0 * t * (1.0 - t)
        convex = np.clip(-(self.sag + self.d_sag) * 9.0, 0.0, 1.0)
        # Lamellipodia ruffle: a few shallow waves whose amplitudes wander
        waves = sum(self.ruffle[:, m, None] * np.sin(math.pi * (m + 2) * t) * (3.1 - 0.7 * m) for m in range(3))
        push = -(self.sag + self.d_sag)[:, None] * size[:, None] * bow + waves * bow * convex[:, None]
        xy = (p[:, None] + chord[:, None] * t[None, :, None] + normal[:, None] * push[..., None]).reshape(-1, 2)
        # Corners are blunt: membrane has some stiffness
        k = np.exp(-0.5 * (np.arange(-5, 6) / 1.9) ** 2)
        k /= k.sum()
        xy = np.stack([np.convolve(np.concatenate([xy[-5:, c], xy[:, c], xy[:5, c]]), k, "valid") for c in (0, 1)], 1)
        th = np.linspace(0.0, 2.0 * math.pi, N_NUC, endpoint=False)
        wob = 1.0 + sum(self.nuc_amp[m] * self.nuc_modes[m] * (np.cos if m % 2 else np.sin)((2 + m // 2) * th)
                        for m in range(8))
        ang = self.nuc_ang + 0.05 * self.nuc_d[2]
        lx, ly = self.nuc_a * np.cos(th) * wob, self.nuc_b * np.sin(th) * wob
        c = self.nuc_c + 1.6 * self.nuc_d[:2]
        nuc = np.column_stack([c[0] + lx * math.cos(ang) - ly * math.sin(ang), c[1] + lx * math.sin(ang) + ly * math.cos(ang)])
        self.outline, self.nucleus = xy, nuc
        return xy, nuc

    @property
    def nuc_pose(self):
        """Centre and rotation of the nucleus, to which chromatin and nucleoli are fixed."""
        c = self.nuc_c + 1.6 * self.nuc_d[:2]
        return float(c[0]), float(c[1]), self.nuc_ang + 0.05 * float(self.nuc_d[2])


def fill(img: np.ndarray, poly: np.ndarray, x0: float, y0: float, scale: float) -> None:
    """Anti-aliased filled polygon (world px) into a uint8 image, exact to 1/16 pixel."""
    pts = np.rint(((poly - (x0, y0)) * scale - 0.5) * 16.0).astype(np.int32)
    cv2.fillPoly(img, [pts], 255, cv2.LINE_AA, 4)


class Cells:
    """A few spread cells, their slow shape changes and the coarse fields derived from them."""

    def __init__(self, n_full: int, size: int, seed: int):
        self.size = size
        self.rng = np.random.default_rng([seed, 11])
        self.bodies = self._layout(n_full)
        self.g = int(round((size + 2 * PAD) / CELL))
        self.fields = np.zeros((len(self.bodies), self.g, self.g, 5), np.float32)
        self.version = 0          # changes whenever anything moves
        self.grid_version = 0     # changes only when a cell's grids are rebuilt
        self._due, self._pending = 0, 0.0
        for i, b in enumerate(self.bodies):
            b.shape()
            self._tracks(i)
            self._refresh(i)

    # -- arrangement ---------------------------------------------------------------------------

    def _layout(self, n_full: int) -> list[_Body]:
        """Complete cells inside the world, then neighbours that reach in from outside."""
        rng, s = self.rng, float(self.size)
        gap = {3: 0.52, 4: 0.44}.get(n_full, 0.37) * s if s <= 768 else 0.46 * 512
        inner, tries = [], 0
        while len(inner) < n_full:
            p = rng.uniform(0.21 * s, 0.79 * s, 2)
            if all(np.hypot(*(p - q)) > gap for q in inner):
                inner.append(p)
            tries += 1
            if tries % 60 == 0:
                gap *= 0.97
            if tries % 900 == 0:
                inner = []
        outer = []
        for _ in range(500):
            p = rng.uniform(-0.14 * s, 1.14 * s, 2)
            edge = min(p[0], p[1], s - p[0], s - p[1])
            if edge < 0.04 * s and all(np.hypot(*(p - q)) > 1.06 * gap for q in inner + outer):
                outer.append(p)
        centres = np.array(inner + outer)
        out = []
        free = 0.62 * gap if n_full <= 3 else 0.68 * gap
        for i, c in enumerate(centres):
            axis, elong = rng.uniform(0, math.pi), rng.uniform(1.05, 1.32)
            others = np.delete(centres, i, axis=0) - c

            def limit(a):
                """How far the cell can spread in direction ``a`` before it meets a neighbour."""
                ux, uy = math.cos(a), math.sin(a)
                lim = 1.22 * free * math.hypot(math.cos(a - axis) * elong, math.sin(a - axis) / elong)
                for dx, dy in others:
                    along = dx * ux + dy * uy
                    if along > 1e-6:
                        lim = min(lim, 0.5 * (dx * dx + dy * dy) / along + 9.0)
                return lim

            n = int(rng.integers(7, 10))
            ang = (np.arange(n) + rng.uniform(-0.30, 0.30, n)) * 2.0 * math.pi / n + rng.uniform(0, 6.28)
            # Corners settle where there is most room
            ang = np.sort([max((a + d for d in np.linspace(-0.22, 0.22, 7)), key=limit) for a in ang])
            reach = np.array([limit(a) for a in ang]) * rng.uniform(0.90, 1.03, n)
            room = np.array([limit(0.5 * (a + b)) for a, b in zip(ang, np.append(ang[1:], ang[0] + 2 * math.pi))])
            sag = rng.uniform(0.07, 0.24, n)
            lam = (rng.random(n) < 0.42) & (room > 0.80 * reach)
            sag[lam] = -rng.uniform(0.06, 0.17, int(lam.sum()))
            na = rng.uniform(36.0, 64.0) * (1.0 if n_full <= 3 else 0.86)
            nb = na * rng.uniform(0.58, 0.93)
            nuc = (c + rng.uniform(-5, 5, 2), na, nb, axis + rng.normal(0, 0.35))
            body = _Body(c, ang, reach, sag, nuc, i < n_full, rng)
            # The centrosome lies to one side of the nucleus; the cell is denser on that side
            lead = rng.uniform(0, 2.0 * math.pi)
            body.mtoc = np.array([math.cos(lead), math.sin(lead)]) * rng.uniform(0.5, 1.15) * na
            body.polar = (math.cos(lead + rng.normal(0, 0.5)), math.sin(lead + rng.normal(0, 0.5)))
            body.swirl = float(rng.uniform(-0.65, 0.65))   # the array turns one way in this cell
            body.load = float(rng.uniform(0.72, 1.32))     # and carries its own share of mitochondria
            out.append(body)
        return out

    # -- fields --------------------------------------------------------------------------------

    def _grid_mask(self, poly: np.ndarray) -> np.ndarray:
        m = np.zeros((self.g, self.g), np.uint8)
        fill(m, poly, -PAD, -PAD, 1.0 / CELL)
        return m.astype(np.float32) / np.float32(255.0)

    def _refresh(self, i: int) -> None:
        b, f = self.bodies[i], self.fields[i]
        cell, nuc = self._grid_mask(b.outline), self._grid_mask(b.nucleus)
        cell[:3], cell[-3:], cell[:, :3], cell[:, -3:] = 0, 0, 0, 0
        inside = cv2.GaussianBlur(cell, (0, 0), 4.5)
        f[..., F_IN] = inside
        f[..., F_NUC] = cv2.GaussianBlur(nuc, (0, 0), 1.6)
        f[..., F_H] = height(inside, cv2.GaussianBlur(nuc, (0, 0), 12.0))

    def _tracks(self, i: int) -> None:
        """Microtubules leave the nuclear region radially, wrap the nucleus and bend along the edge."""
        b = self.bodies[i]
        ax = np.arange(self.g, dtype=np.float32) * CELL - PAD + 0.5 * CELL
        x, y = np.meshgrid(ax, ax)
        cx, cy, ang = b.nuc_pose
        # Microtubules radiate from the centrosome, not from the middle of the nucleus
        dx, dy = x - (cx + b.mtoc[0]), y - (cy + b.mtoc[1])
        nx, ny = x - cx, y - cy
        u, v = nx * math.cos(ang) + ny * math.sin(ang), -nx * math.sin(ang) + ny * math.cos(ang)
        rho = np.hypot(u / b.nuc_a, v / b.nuc_b)
        r = np.hypot(dx, dy) + 1e-3
        rx, ry = dx / r, dy / r
        wrap = 1.25 * np.exp(-((rho - 1.0) / 0.38) ** 2)
        cell = self._grid_mask(b.outline)
        inside = cv2.GaussianBlur(cell, (0, 0), 7.0)
        gx, gy = cv2.Sobel(inside, cv2.CV_32F, 1, 0), cv2.Sobel(inside, cv2.CV_32F, 0, 1)
        gn = np.hypot(gx, gy) + 1e-6
        along = np.clip((0.80 - inside) * 2.6, 0.0, 1.6)
        # Tangents take the sign that agrees with the radial direction
        sgn = np.sign(-gy * rx + gx * ry) + 1e-3
        hand = 1.0 if self.rng.random() < 0.5 else -1.0
        tx = rx - hand * ry * wrap + (-gy / gn) * sgn * along
        ty = ry + hand * rx * wrap + (gx / gn) * sgn * along
        turn = (cv2.resize(smooth_noise(64, 7.0, self.rng), (self.g, self.g), interpolation=cv2.INTER_CUBIC) * 0.95
                + cv2.resize(smooth_noise(64, 2.6, self.rng), (self.g, self.g), interpolation=cv2.INTER_CUBIC) * 0.26
                + b.swirl * np.tanh(r / 90.0))
        c, s = np.cos(turn), np.sin(turn)
        tx, ty = tx * c - ty * s, tx * s + ty * c
        n = np.hypot(tx, ty) + 1e-6
        self.fields[i, ..., F_TX], self.fields[i, ..., F_TY] = tx / n, ty / n

    # -- time ----------------------------------------------------------------------------------

    def advance(self, dt: float) -> None:
        """Creep of outlines and nuclei.  Grids are refreshed one cell at a time; they change by
        a fraction of a pixel between refreshes, so the organelles never feel a step."""
        for b in self.bodies:
            b.advance(dt, self.rng)
            b.shape()
        self._pending += dt
        n = len(self.bodies)
        every = 0.75
        for _ in range(min(n, int(self._pending / every))):
            self._refresh(self._due)
            self._due = (self._due + 1) % n
            self.grid_version += 1
        self._pending %= every
        self.version += 1


def height(inside: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Cell height (px) from the blurred footprint and the widely blurred nucleus."""
    rim = np.clip(inside * 2.0 - 1.0, 0.0, 1.0)
    return H_EDGE * np.minimum(inside * 2.0, 1.0) + H_LAMELLA * rim * rim + H_BODY * rim * np.minimum(body * 1.35, 1.0)
