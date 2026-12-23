"""Flaws of a chip that somebody cast, cut, cleaned with tape and bonded by hand.

Each function draws one kind of flaw around a given place. :func:`spread_flaws` deals them
out like cards: every part of the slab gets a different kind, and no chip has them all. So
there is something to discover at each stage position, and nothing repeats.

Flat flaws in the bond plane are baked into ``chip.near`` (relative phase-contrast
brightness, 2 samples per µm). Bodies with a height of their own (dust, bubbles, lint) go
to the lists of the chip and get their blur and diffraction rings when they are viewed.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

WAVELENGTH_UM = 0.55
REACH = 42.0        # flaws lie this far beyond the simulated field, where the stage can go


def smooth_noise(rng, shape, corr):
    """Gaussian noise with correlation length ``corr`` (samples), unit variance."""
    h, w = shape
    f = max(1.0, corr / 1.6)
    small = rng.standard_normal((int(h / f) + 4, int(w / f) + 4)).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 0.8)
    big = cv2.resize(small, (int(small.shape[1] * f) + 1, int(small.shape[0] * f) + 1),
                     interpolation=cv2.INTER_CUBIC)[:h, :w]
    return (big - big.mean()) / max(float(big.std()), 1e-6)


class Window:
    """A square part of the chip maps with its world coordinates."""

    def __init__(self, chip, cx, cy, half):
        n, p = chip.sdf.shape[0], chip.per_px
        i0, i1 = (int(np.clip((cx + s * half - chip.map_origin) * p, 0, n)) for s in (-1, 1))
        j0, j1 = (int(np.clip((cy + s * half - chip.map_origin) * p, 0, n)) for s in (-1, 1))
        self.at = np.s_[j0:j1, i0:i1]
        self.shape = (j1 - j0, i1 - i0)
        self.x, self.y = np.meshgrid(chip.map_origin + np.arange(i0, i1, dtype=np.float32) / p,
                                     chip.map_origin + np.arange(j0, j1, dtype=np.float32) / p)
        self.sdf = chip.sdf[self.at]
        self.solid = np.clip((-self.sdf - 2.0) / 2.5, 0.0, 1.0)
        self._p = p

    def noise(self, rng, corr_um):
        return smooth_noise(rng, self.shape, corr_um * self._p)

    def along(self, cx, cy, angle):
        """Coordinates along and across a direction through (cx, cy)."""
        c, s = math.cos(angle), math.sin(angle)
        return (self.x - cx) * c + (self.y - cy) * s, (self.y - cy) * c - (self.x - cx) * s


def _air_wedge(gap, slope_px):
    """Brightness over a thin air gap: contour fringes and the line where contact begins.

    ``gap`` is the height of the gap in µm, negative where the slab is bonded, and
    ``slope_px`` the distance to the contact line in map samples.
    """
    h = np.maximum(gap, 0.0)
    fringe = np.cos(4.0 * np.pi * h / WAVELENGTH_UM) * np.exp(-h / 0.75)
    v = np.where(gap > 0.0, 0.135 * fringe + 0.055, 0.0)
    v = v - 0.19 * np.exp(-0.5 * (slope_px / 1.1) ** 2)
    return v + 0.10 * np.exp(-0.5 * ((slope_px + 3.0) / 1.5) ** 2)


def _contact_line(h):
    gy, gx = np.gradient(h)
    return h / np.maximum(np.hypot(gx, gy), 2e-3)


def unbonded(chip, rng, cx, cy):
    """The slab has lifted off the glass by less than a micron, usually beside a wall."""
    size = rng.uniform(42.0, 70.0)
    w = Window(chip, cx, cy, 1.5 * size)
    u, v = w.along(cx, cy, rng.uniform(-0.35, 0.35))
    dome = 1.0 - (u / size) ** 2 - (v / (size * rng.uniform(0.5, 0.75))) ** 2
    h = 0.55 * dome + 0.24 * w.noise(rng, 15.0) + 0.075 * w.noise(rng, 5.0)
    # Islands where it touches the glass after all
    spots = np.clip(w.noise(rng, 5.5) - 1.15, 0.0, 1.0)
    h = cv2.GaussianBlur((h - 1.1 * spots * (h > 0)).astype(np.float32), (0, 0), 1.0)
    # The lifted face is not clean: moisture and monomer give it a fine mottle
    mottle = (0.050 * w.noise(rng, 1.5) + 0.035 * w.noise(rng, 3.5)) * np.clip(6.0 * h, 0.0, 1.0)
    chip.near[w.at] += ((_air_wedge(h, _contact_line(h)) + mottle) * w.solid).astype(np.float32)
    # Medium creeps into the gap from the channel and takes dye along
    wet = np.clip(4.0 * h, 0.0, 1.0) * np.exp(np.minimum(w.sdf, 0.0) / 13.0) * w.solid
    chip.soak[w.at] += (0.8 * wet).astype(np.float32)


def tent(chip, rng, cx, cy):
    """A grain of dust keeps the slab off the glass all around it: Newton's rings."""
    r = rng.uniform(10.0, 21.0)
    w = Window(chip, cx, cy, 1.6 * r)
    u, v = w.along(cx, cy, rng.uniform(0, 3.14))
    d = np.hypot(u, v * rng.uniform(1.0, 1.3)) / r
    inside = 1.0 - d + 0.07 * w.noise(rng, 7.0)
    h = 1.5 * inside * np.abs(inside)
    chip.near[w.at] += (1.15 * _air_wedge(h, _contact_line(inside)) * w.solid).astype(np.float32)
    for _ in range(int(rng.integers(1, 4))):
        chip.add_grain(rng, cx + rng.normal(0, 1.2), cy + rng.normal(0, 1.2), rng.uniform(0.8, 1.9), 1.0,
                       rng.uniform(0.5, 0.8), rng.uniform(0.2, 0.9), rng.uniform(1.1, 1.9), 0.35)


def small_bubbles(chip, rng, cx, cy):
    """Air from incomplete degassing, close to the glass and therefore sharp."""
    for k in range(int(rng.integers(4, 10))):
        r = float(np.clip(rng.lognormal(0.55, 0.6), 0.8, 6.5)) if k else rng.uniform(4.5, 7.0)
        s = 0.0 if k == 0 else 1.0
        chip.add_bubble(cx + s * rng.normal(0, 20.0), cy + s * rng.normal(0, 16.0), r, rng.uniform(2.0, 26.0))


def deep_bubbles(chip, rng, cx, cy):
    """Larger bubbles higher in the slab: soft dark discs with a bright centre."""
    for k in range(int(rng.integers(2, 5))):
        s = 0.0 if k == 0 else 1.0
        chip.add_bubble(cx + s * rng.normal(0, 30.0), cy + s * rng.normal(0, 24.0), rng.uniform(4.0, 10.5),
                        rng.uniform(45.0, 170.0))


def cut_mark(chip, rng, cx, cy):
    """The scalpel slipped: a long, slightly bowed groove with a ragged side and crumbs."""
    half = rng.uniform(60.0, 115.0)
    w = Window(chip, cx, cy, half + 8.0)
    angle = rng.uniform(0, np.pi)
    u, v = w.along(cx, cy, angle)
    v = v - rng.uniform(-6.0, 6.0) * (u / half) ** 2 - 0.35 * w.noise(rng, 22.0) - 0.22 * w.noise(rng, 2.2)
    ends = np.clip((half - np.abs(u)) / 26.0, 0.0, 1.0)
    width = (0.5 + 0.55 * ends) * np.clip(1.0 + 0.45 * w.noise(rng, 14.0), 0.35, 2.0)
    line = -0.52 * np.exp(-0.5 * (v / width) ** 2)
    line += 0.26 * np.exp(-0.5 * ((v - 2.0 * width - 0.4) / (0.8 * width)) ** 2)
    line += 0.12 * np.exp(-0.5 * ((v + 2.3 * width + 0.4) / (0.9 * width)) ** 2)
    # beside it a fainter second track of the same blade
    line -= 0.13 * np.exp(-0.5 * ((v - 7.5) / 0.6) ** 2) * np.clip(w.noise(rng, 30.0), 0.0, 1.0)
    chip.near[w.at] += (line * ends * w.solid).astype(np.float32)
    for _ in range(int(rng.integers(8, 17))):
        a, b = rng.uniform(-half, half), rng.normal(0, 3.5)
        x, y = cx + a * math.cos(angle) - b * math.sin(angle), cy + a * math.sin(angle) + b * math.cos(angle)
        if chip.geom.wall_scalar(x, y) < -4.0:
            chip.add_grain(rng, x, y, rng.uniform(0.4, 1.4), rng.uniform(0, 5), rng.uniform(0.2, 0.5),
                           rng.uniform(0, 0.2), rng.uniform(1.0, 2.0), 0.4)


def fingerprint(chip, rng, cx, cy):
    """Somebody touched the bond face: rows of tiny grease droplets along a papillary ridge."""
    w = Window(chip, cx, cy, 78.0)
    away = rng.uniform(0, 2 * np.pi)
    curve = rng.uniform(150.0, 300.0)
    ox, oy = cx + curve * math.cos(away), cy + curve * math.sin(away)
    grease = np.zeros(w.shape, np.float32)
    x0, y0, p = float(w.x[0, 0]), float(w.y[0, 0]), chip.per_px
    for _ in range(int(rng.integers(420, 640))):
        band = rng.choice([-1.0, 0.0, 1.0])
        rad = curve + 42.0 * band + rng.normal(0, 7.5)
        a = away + np.pi + rng.uniform(-70.0, 70.0) / curve
        x, y = ox + rad * math.cos(a), oy + rad * math.sin(a)
        r = float(np.clip(rng.lognormal(-0.35, 0.5), 0.3, 2.3))
        c = (int((x - x0) * p * 16), int((y - y0) * p * 16))
        cv2.circle(grease, c, int(r * p * 16), float(rng.uniform(0.5, 1.0)), -1, cv2.LINE_AA, 4)
    fade = np.exp(-0.5 * (np.hypot(w.x - cx, w.y - cy) / 42.0) ** 2) * np.clip(1.0 + 0.8 * w.noise(rng, 24.0), 0, 1.6)
    core, rim = cv2.GaussianBlur(grease, (0, 0), 0.8), cv2.GaussianBlur(grease, (0, 0), 2.4)
    film = 0.05 * w.noise(rng, 3.0) * np.clip(cv2.GaussianBlur(grease, (0, 0), 14.0) * 3.0, 0, 1)
    chip.near[w.at] += ((0.62 * rim - 0.60 * core + film) * fade * w.solid).astype(np.float32)


def tape_residue(chip, rng, cx, cy):
    """Glue of the tape that was used to lift dust off the bond face: a straight border
    and streaks in the direction in which it was peeled."""
    w = Window(chip, cx, cy, 75.0)
    u, v = w.along(cx, cy, rng.uniform(0, np.pi))
    n = 400
    a, b = np.clip((u / 9.0 + 0.5 * n * 0.1), 0, 79).astype(np.float32), np.clip(v * 1.6 + n / 2, 0, n - 1)
    cells = cv2.GaussianBlur(rng.standard_normal((n, 80)).astype(np.float32), (0, 0), 0.9)
    streak = cv2.remap(cells / cells.std(), a, b.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    border = -v + 0.5 * w.noise(rng, 5.0)
    area = np.clip(border / 1.2, 0.0, 1.0) * np.exp(-np.maximum(border, 0.0) / 30.0)
    area = area * np.exp(-0.5 * (u / 38.0) ** 2) * np.clip(0.8 + 0.7 * w.noise(rng, 18.0), 0.0, 1.8)
    glue = np.clip(streak - 0.2, 0.0, 1.6)
    v_ = -0.12 * glue + 0.035 * streak + 0.05 * w.noise(rng, 1.4) * (glue > 0.3)
    v_ = v_ * area - 0.17 * np.exp(-0.5 * (border / 0.8) ** 2) * np.exp(-0.5 * (u / 36.0) ** 2)
    chip.near[w.at] += (v_ * w.solid).astype(np.float32)
    for _ in range(int(rng.integers(3, 9))):      # air under the edge of the glue
        a, b = rng.normal(0, 26.0), rng.uniform(-9.0, 0.5)
        k = np.unravel_index(np.argmin((u - a) ** 2 + (v - b) ** 2), w.shape)
        chip.add_bubble(float(w.x[k]), float(w.y[k]), rng.uniform(0.7, 2.0), 1.0)


def dried_drop(chip, rng, cx, cy):
    """A drop has dried below the slab: a broken ring of residue, with fainter rings inside
    where its edge was pinned for a while."""
    size = rng.uniform(34.0, 58.0)
    w = Window(chip, cx, cy, 1.45 * size)
    ang = np.arctan2(w.y - cy, w.x - cx)
    wobble = 1.0 + 0.10 * np.sin(2 * ang + rng.uniform(0, 6.28)) + 0.06 * np.sin(
        3 * ang + rng.uniform(0, 6.28)) + 0.06 * w.noise(rng, 26.0)
    depth = size - np.hypot(w.x - cx, (w.y - cy) * rng.uniform(0.95, 1.3)) / wobble
    broken = np.clip(0.6 + 0.6 * w.noise(rng, 14.0), 0.0, 1.6)
    v = np.zeros(w.shape, np.float32)
    for at, width, amp in ((0.0, 1.2, 0.24), (rng.uniform(4, 8), 0.8, 0.10), (rng.uniform(11, 19), 1.4, 0.08)):
        v -= amp * np.exp(-0.5 * ((depth - at) / width) ** 2)
    v += 0.10 * np.exp(-0.5 * ((depth + 2.8) / 1.3) ** 2)
    crumbs = np.clip(w.noise(rng, 1.6) - 1.0, 0.0, 2.0)
    v -= 0.20 * crumbs * np.exp(-0.5 * ((depth - 3.5) / 5.0) ** 2)
    chip.near[w.at] += (v * broken * np.maximum(w.solid, 0.15)).astype(np.float32)


def flow_marks(chip, rng, cx, cy):
    """Base and curing agent were not fully mixed: streaks of slightly different index."""
    w = Window(chip, cx, cy, 120.0)
    u, v = w.along(cx, cy, rng.uniform(-0.6, 0.6))
    v = v + 7.0 * w.noise(rng, 60.0) + 1.8 * w.noise(rng, 24.0)
    t = np.arange(-220.0, 220.0, 0.7)
    line = np.interp(v.ravel(), t, smooth_noise(rng, (1, len(t)), 6.0)[0]).reshape(w.shape)
    fade = np.exp(-0.5 * ((v / 30.0) ** 2 + (u / 62.0) ** 2))
    chip.deep[w.at] += (0.060 * line * fade * w.solid).astype(np.float32)


def lint(chip, rng, cx, cy):
    """Fibres and dust on top of the slab, out of focus at any useful setting."""
    for _ in range(int(rng.integers(1, 3))):
        pts = chip.curl(rng, cx + rng.normal(0, 16), cy + rng.normal(0, 12), rng.uniform(55.0, 110.0), 0.08)
        chip.fibres.append((pts, rng.uniform(14.0, 75.0), rng.uniform(1.2, 2.2), rng.uniform(0.5, 0.9), 1.0))
    for _ in range(int(rng.integers(4, 9))):
        chip.add_grain(rng, cx + rng.normal(0, 30), cy + rng.normal(0, 24), rng.uniform(1.2, 3.6),
                       rng.uniform(50, 260), rng.uniform(0.7, 1.5), rng.uniform(0, 0.5), 1.1, 0.0)


def wafer_pits(chip, rng, cx, cy):
    """Copy of a badly polished or dirty wafer: grain, pits and short polishing marks."""
    w = Window(chip, cx, cy, 80.0)
    fade = np.exp(-0.5 * (np.hypot(w.x - cx, w.y - cy) / 34.0) ** 2)
    grain = 0.075 * w.noise(rng, 1.8) + 0.06 * w.noise(rng, 4.5)
    chip.near[w.at] += (grain * fade * w.solid).astype(np.float32)
    for _ in range(int(rng.integers(25, 50))):
        x, y = cx + rng.normal(0, 28), cy + rng.normal(0, 24)
        if chip.geom.wall_scalar(x, y) < -4.0:
            chip.add_grain(rng, x, y, rng.uniform(0.35, 1.0), rng.uniform(-1, 3), rng.uniform(0.25, 0.6),
                           rng.uniform(0, 0.15), rng.uniform(1.0, 1.6), 0.25)
    head = rng.uniform(0, np.pi)
    for _ in range(int(rng.integers(3, 7))):
        pts = chip.curl(rng, cx + rng.normal(0, 24), cy + rng.normal(0, 20), rng.uniform(10.0, 34.0), 0.004,
                        heading=head + rng.normal(0, 0.12))
        chip.fibres.append((pts, 1.0, 0.4, 0.26, 0.0))


def crumbs(chip, rng, cx, cy):
    """Bits of cured elastomer from punching and cutting, caught between slab and glass."""
    w = Window(chip, cx, cy, 60.0)
    shape = w.noise(rng, 6.0) + 0.5 * w.noise(rng, 2.0) - 1.75
    fade = np.exp(-0.5 * (np.hypot(w.x - cx, w.y - cy) / 30.0) ** 2)
    h = cv2.GaussianBlur((shape - 2.2 * (1.0 - fade)).astype(np.float32), (0, 0), 0.8)
    edge = _contact_line(h)
    v = np.where(h > 0.0, 0.10 + 0.05 * w.noise(rng, 2.0), 0.0)
    v = v - 0.46 * np.exp(-0.5 * (edge / 1.2) ** 2) + 0.22 * np.exp(-0.5 * ((edge + 3.2) / 1.5) ** 2)
    chip.near[w.at] += (v * np.clip(3.0 * fade, 0, 1) * w.solid).astype(np.float32)
    for _ in range(int(rng.integers(4, 9))):
        chip.add_grain(rng, cx + rng.normal(0, 24), cy + rng.normal(0, 20), rng.uniform(0.5, 1.6), 1.0,
                       rng.uniform(0.3, 0.6), rng.uniform(0, 0.4), rng.uniform(1.0, 1.8), 0.4)


# Kinds that need a wall next to them come first
DECK = (unbonded, small_bubbles, cut_mark, fingerprint, tape_residue, dried_drop, deep_bubbles, flow_marks,
        lint, tent, wafer_pits, crumbs)


def _places(chip, rng, count):
    """Points in the solid part, spread evenly but not regularly over the whole slab."""
    size = chip.size
    pool = []
    while len(pool) < 260:
        x, y = rng.uniform(14.0, size - 14.0), rng.uniform(-REACH, size + REACH)
        if chip.geom.wall_scalar(x, y) < -24.0:
            pool.append((x, y))
    pool = np.array(pool)
    chosen = [pool[0]]
    for _ in range(count - 1):
        gap = np.min([np.hypot(*(pool - c).T) for c in chosen], axis=0)
        # one of the emptiest places, not always the emptiest
        best = np.argsort(-gap)[:12]
        chosen.append(pool[rng.choice(best)])
    return chosen


def spread_flaws(chip, rng):
    """Give each part of the slab a flaw of its own kind. Returns (name, x, y) of each."""
    count = int(rng.integers(len(DECK) - 2, len(DECK)))
    places = _places(chip, rng, count)
    kinds = [DECK[0], *(DECK[k + 1] for k in rng.permutation(len(DECK) - 1))]
    # The unbonded patch lies at the place that is closest to a wall
    places.sort(key=lambda c: -chip.geom.wall_scalar(float(c[0]), float(c[1])))
    placed = []
    for kind, (x, y) in zip(kinds, [places[0], *(places[1:][k] for k in rng.permutation(count - 1))]):
        kind(chip, rng, float(x), float(y))
        placed.append((kind.__name__, float(x), float(y)))
    return placed
