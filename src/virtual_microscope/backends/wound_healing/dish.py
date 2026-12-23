"""The dish below and the medium above the cells: marks of the scratch, residue, dust.

* A pipette tip leaves fine **grooves** in the plastic.  They stay for good and make handy
  landmarks for registering a time series.
* Where cells were torn off, a thin **film** of matrix remains, with faint footprints of the
  cells, smeared in the direction of the scratch.
* **Specks** lie on the plastic and on the cells, which carry them along; a few **particles**
  drift through the medium, far out of focus.

All of it belongs to the sample and moves with the stage, unlike dust on the optics.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import _sway
from virtual_microscope.backends.wound_healing import debris as db

KNOT = 9.0           # spacing of the points that describe a groove (px)
CHATTER = 0.45       # ... and of those that describe its fine irregularity
MARGIN = 60.0
FILM_OPD = 0.027
UNDER_CELLS = 0.45   # visibility of grooves below cells


@njit(cache=True, fastmath=True, nogil=True)
def _grooves(out, across, amp, width, rag, ox, oy, scale, y0):
    """Fine furrows with a raised lip that run along the rows' normal; ``across[k, m]`` is their x at knot m."""
    H, W = out.shape
    n_knots = across.shape[1]
    for y in range(H):
        t = ((y + 0.5) / scale + oy - y0) / KNOT
        m = int(t)
        if t < 0.0 or m >= n_knots - 1:
            continue
        t -= m
        t = t * t * (3.0 - 2.0 * t)
        s = ((y + 0.5) / scale + oy) / CHATTER + 64.0
        q = int(s)
        s -= q
        for k in range(across.shape[0]):
            a = amp[k, m] + t * (amp[k, m + 1] - amp[k, m])
            if a < 0.002:
                continue
            # Chatter of the tip: the furrow is ragged on a fine scale
            n = q + 331 * k
            n0, n1 = n % rag.shape[1], (n + 1) % rag.shape[1]
            u = (1.0 - s) * rag[0, n0] + s * rag[0, n1]
            v = (1.0 - s) * rag[1, n0] + s * rag[1, n1]
            w = (1.0 - s) * rag[2, n0] + s * rag[2, n1]
            a *= min(max(0.72 + 0.42 * u, 0.0), 1.8)
            c = ((across[k, m] + t * (across[k, m + 1] - across[k, m])) + 0.22 * v - ox) * scale
            h = max(width[k] * (1.0 + 0.30 * w) * scale, 0.7)
            for x in range(max(0, int(c - 3.5 * h)), min(W, int(c + 4.5 * h) + 2)):
                u = (x + 0.5 - c) / h
                out[y, x] += a * (0.55 * math.exp(-(u - 1.5) ** 2) - math.exp(-u * u))


class Dish:
    """Everything in the field of view that is neither a cell nor what is left of one."""

    def __init__(self, width: float, height: float, seed: int):
        self.width, self.height = float(width), float(height)
        self.rng = rng = np.random.default_rng(int(seed) * 6151 + 88)
        area = (self.width + 2 * MARGIN) * (self.height + 2 * MARGIN)
        lying, adrift = int(area / 6500), max(4, int(area / 42000))
        n = lying + adrift
        self.adrift = np.arange(n) >= lying
        self.x = rng.uniform(-MARGIN, self.width + MARGIN, n)
        self.y = rng.uniform(-MARGIN, self.height + MARGIN, n)
        self.z = np.where(self.adrift, rng.uniform(5.0, 26.0, n), rng.uniform(-0.3, 3.0, n))
        self.size = np.clip(rng.lognormal(math.log(0.55), 0.5, n), 0.25, 2.2)
        self.size[self.adrift] = np.clip(3.0 * self.size[self.adrift], 1.6, 5.5)
        self.form = rng.normal(0.0, 1.0, (n, 8)) * np.repeat([0.16, 0.10, 0.07, 0.05], 2)
        self.path = rng.uniform(0.15, 0.55, n)
        self.dark = np.where(rng.random(n) < 0.3, rng.uniform(0.3, 0.9, n), 0.05)
        self.rot = rng.uniform(0.0, 2.0 * math.pi, n)
        self.wander, self.wander_v = rng.standard_normal((2, n, 3), dtype=np.float32)
        self.vx, self.vy = np.zeros((2, lying))
        self.flow = 0.0
        self.film: np.ndarray | None = None
        self.across = self.amp = np.zeros((0, 2))
        self.groove_width = np.zeros(0)
        rag = [sum(cv2.GaussianBlur(rng.standard_normal((1, 4096)), (0, 0), sigmaX=q, sigmaY=1e-6) * q ** 0.7 for q in (1.1, 3.5, 12.0))
               for _ in range(3)]
        self.rag = np.vstack([t / t.std() for t in rag])
        self.y0, self.flip = 0.0, False

    # ── Scratching ──

    def scratch(self, center, size, footprint: np.ndarray) -> None:
        """Marks of a tip dragged over the rectangle; ``footprint`` maps the cells that were there."""
        rng = self.rng
        (cx, cy), (w, h) = center, size
        self.flip = w > h                       # dragged along x
        c, wide, long, start = (cy, h, w, cx - 0.5 * w) if self.flip else (cx, w, h, cy - 0.5 * h)
        self.y0 = start - MARGIN
        m = int((long + 2 * MARGIN) / KNOT) + 2
        # The tip touches down unevenly: bundles of grooves, interrupted where it lifts off
        n = max(3, int(rng.integers(5, 9) * wide / 120.0) + 3)
        bundle = rng.uniform(-0.38, 0.38, max(2, n // 4)) * wide
        k = np.arange(m)

        def _slow(count, tau, sd):
            out = np.empty((count, m))
            out[:, 0] = rng.standard_normal(count)
            a = math.exp(-1.0 / tau)
            for q in range(1, m):
                out[:, q] = a * out[:, q - 1] + math.sqrt(1.0 - a * a) * rng.standard_normal(count)
            return cv2.GaussianBlur(out, (0, 0), sigmaX=2.0, sigmaY=1e-6) * sd
        sway = _slow(1, 30.0, 0.03 * wide)
        self.across = c + rng.choice(bundle, n)[:, None] + rng.normal(0.0, 0.05 * wide, n)[:, None] + sway
        self.across = self.across + rng.normal(0.0, 0.012, n)[:, None] * (k - 0.5 * m) * KNOT + _slow(n, 25.0, 0.5)
        self.amp = np.clip(_slow(n, 7.0, 0.09) + rng.normal(-0.03, 0.05, n)[:, None], 0.0, 0.15)
        self.groove_width = rng.uniform(0.25, 0.8, n)

        grain, streak = rng.standard_normal((2, *footprint.shape), dtype=np.float32)
        along = (1.4, 9.0) if not self.flip else (9.0, 1.4)
        streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=along[0], sigmaY=along[1])
        grain = cv2.GaussianBlur(grain, (0, 0), 2.2) / 0.128
        slow = cv2.GaussianBlur(rng.standard_normal(footprint.shape, dtype=np.float32), (0, 0), 26.0) / 0.0108
        patch = np.clip(0.45 + 0.9 * cv2.GaussianBlur(grain, (0, 0), 9.0) * 3.0 + 0.40 * slow, 0.0, 1.8)
        film = patch * np.clip(0.45 + 0.35 * streak / streak.std() + 0.40 * grain, 0.0, 2.2)
        film += 1.4 * footprint * np.clip(0.5 + 0.8 * patch, 0.0, 1.3)
        yy, xx = np.ogrid[: footprint.shape[0], : footprint.shape[1]]
        inside = np.minimum(0.5 * wide - abs((yy if self.flip else xx) - c), 14.0) / 14.0
        self.film = cv2.GaussianBlur((film * np.clip(inside, 0.0, 1.0)).astype(np.float32), (0, 0), 0.7)

    def burn(self, footprint: np.ndarray, body: np.ndarray, cut: np.ndarray) -> None:
        """What lysed cells leave on the plastic: patches of matrix, feet of former borders, dried drops."""
        grain, slow = self.rng.standard_normal((2, *footprint.shape), dtype=np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 1.3) / 0.217
        slow = cv2.GaussianBlur(slow, (0, 0), 9.0) / 0.0313
        patch = np.clip(0.45 + 0.45 * slow, 0.0, 1.5)
        film = patch * np.clip(0.35 + 0.40 * grain, 0.0, 2.0) + 1.1 * footprint * np.clip(0.7 + 0.6 * slow, 0.0, 1.5)
        area = np.clip(np.maximum(body, cut.astype(np.float32)), 0.0, 1.0)
        film = cv2.GaussianBlur((film * area).astype(np.float32), (0, 0), 0.7)
        self.film = film if self.film is None else np.maximum(self.film, film)

    # ── Time ──

    def step(self, dt: float, flow: float, sheet) -> None:
        _sway(self.wander, self.wander_v, (9.0, 9.0, 30.0), dt, self.rng)
        self.flow += (flow - self.flow) * (1.0 - math.exp(-dt / 2.5))
        low, a = ~self.adrift, self.adrift
        # Specks on top of a cell travel with it
        ids = np.flatnonzero(sheet.alive)
        d2 = (self.x[low, None] - sheet.x[ids]) ** 2 + (self.y[low, None] - sheet.y[ids]) ** 2
        on = ids[d2.argmin(1)]
        held = np.clip(1.6 * sheet.coverage_at(self.x[low], self.y[low]) - 0.6, 0.0, 1.0)
        k = 1.0 - math.exp(-dt / 5.0)
        self.vx += k * (held * sheet.vx[on] - self.vx)
        self.vy += k * (held * sheet.vy[on] - self.vy)
        self.x[low] += self.vx * dt
        self.y[low] += self.vy * dt
        lift = np.clip(self.z[a] / 12.0, 0.3, 1.4)
        self.x[a] += dt * lift * (0.10 + 0.25 * self.wander[a, 0] + self.flow)
        self.y[a] += dt * lift * (0.05 + 0.25 * self.wander[a, 1] + 0.12 * self.flow)
        self.rot[a] += dt * 0.05 * self.wander[a, 2]
        for pos, size in ((self.x, self.width), (self.y, self.height)):     # replaced out of sight
            pos[a] = (pos[a] + MARGIN) % (size + 2 * MARGIN) - MARGIN

    # ── Drawing ──

    def draw(self, out: np.ndarray, covered: np.ndarray | None, ox: float, oy: float, scale: float, focus: float) -> None:
        """Add optical path, absorption and scatter of the dish to ``out`` (3 x H x W)."""
        _, H, W = out.shape
        if self.film is not None:
            if covered is not None:
                m = np.array([[1.0 / scale, 0.0, ox + 0.5 / scale - 0.5], [0.0, 1.0 / scale, oy + 0.5 / scale - 0.5]])
                film = cv2.warpAffine(self.film, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                out[0] += np.float32(FILM_OPD) * film * (np.float32(1.0) - covered)
            lines = np.zeros((W, H) if self.flip else (H, W), np.float32)
            _grooves(lines, self.across, self.amp, self.groove_width, self.rag, *((oy, ox) if self.flip else (ox, oy)), scale, self.y0)
            lines = lines.T if self.flip else lines
            out[0] += lines if covered is None else lines * (np.float32(1.0) - np.float32(1.0 - UNDER_CELLS) * covered)
        i = np.flatnonzero((self.x > ox - 25) & (self.x < ox + W / scale + 25) & (self.y > oy - 25) & (self.y < oy + H / scale + 25))
        if len(i):
            blur = db.DEFOCUS_PX * np.minimum(np.maximum(np.abs(self.z[i] - focus) - 0.6, 0.0), 11.0) * scale
            gain = np.where(self.adrift[i], 2.6, 1.0)
            path, dark = gain * self.path[i], gain * self.dark[i]
            db._blobs((self.x[i] - ox) * scale, (self.y[i] - oy) * scale, self.size[i] * scale, self.rot[i], self.form[i], blur,
                      np.full(len(i), 0.6), np.column_stack([path, 0.35 * dark, 0.10 * path]), out)
