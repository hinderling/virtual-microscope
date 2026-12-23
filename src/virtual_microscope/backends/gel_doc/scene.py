"""Everything that does not run: slab, wells, glass plate, bubbles, dust, stains.

Layers are painted once, in world coordinates at two pixels per world px, on a
canvas somewhat larger than the field so that panning does not hit a hard edge.
"""

from __future__ import annotations

import cv2
import numpy as np

from .electrophoresis import WORLD, Geometry, smooth_curve

RES = 2  # canvas px per world px
PAD = 96  # world px around the field


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.2 else a


class Canvas:
    """World-coordinate drawing helpers on a float layer."""

    def __init__(self, geom: Geometry, seed: int):
        self.g = geom
        self.rng = np.random.default_rng([seed, 23])
        self.n = int((WORLD + 2 * PAD) * RES)
        ax = (np.arange(self.n, dtype=np.float32) + 0.5) / RES - PAD
        x, y = np.meshgrid(ax, ax)
        self.x, self.y = x, y
        u, v = geom.to_gel(x, y)
        self.u, self.v = u.astype(np.float32), v.astype(np.float32)

    def zeros(self):
        return np.zeros((self.n, self.n), dtype=np.float32)

    def noise(self, cell, aspect=1.0, sl=None):
        """Smooth noise, unit spread, ``cell`` world px feature size; for the
        whole canvas or just the patch ``sl``."""
        h, w = self.x.shape if sl is None else self.x[sl].shape
        gh = max(4, int(h / (cell * RES * aspect)) + 4)
        gw = max(4, int(w / (cell * RES)) + 4)
        # 0.35 is the spread that the light blur leaves of unit white noise
        f = _blur(self.rng.normal(0, 1, (gh + 4, gw + 4)).astype(np.float32), 0.8)[2:-2, 2:-2] / 0.35
        return cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)

    def window(self, x, y, r):
        """Slices and local offsets of a square patch around a world point."""
        c0, c1 = int((x - r + PAD) * RES), int((x + r + PAD) * RES) + 1
        r0, r1 = int((y - r + PAD) * RES), int((y + r + PAD) * RES) + 1
        c0, r0 = max(0, c0), max(0, r0)
        c1, r1 = min(self.n, max(c0 + 1, c1)), min(self.n, max(r0 + 1, r1))
        sl = (slice(r0, r1), slice(c0, c1))
        return sl, self.x[sl] - x, self.y[sl] - y

    def blob(self, dx, dy, r, rough=0.18, stretch=1.0, lobes=5):
        """Signed distance (negative inside) to an irregular closed outline."""
        rng = self.rng
        a = rng.uniform(0, np.pi)
        px = (dx * np.cos(a) + dy * np.sin(a)) / stretch
        py = (-dx * np.sin(a) + dy * np.cos(a)) * stretch
        phi = np.arctan2(py, px)
        edge = np.ones_like(phi)
        for k in range(2, 2 + lobes):
            edge += rough / (k - 0.5) * rng.normal() * np.cos(k * phi + rng.uniform(0, 6.28))
        return np.hypot(px, py) - r * edge

    # ── dirt ────────────────────────────────────────────────────────────

    def speck(self, layer, x, y, r, amp):
        sl, dx, dy = self.window(x, y, 4 * r + 1.5)
        d = self.blob(dx, dy, r, rough=0.45, stretch=self.rng.uniform(1.0, 1.7))
        layer[sl] += amp / (1.0 + np.exp(np.clip(d / 0.22, -30, 30)))

    def fibre(self, layer, x, y, length, amp, width=0.45, curl=0.09):
        """Lint: a thread that wanders, with uneven brightness along it."""
        rng = self.rng
        n = max(8, int(length * 1.5))
        bend = smooth_curve(rng, n, max(3, n // 14), curl) + rng.normal(0, 0.018)
        ang = rng.uniform(0, 6.28) + np.cumsum(bend)
        px = x + np.cumsum(np.cos(ang)) * length / n
        py = y + np.cumsum(np.sin(ang)) * length / n
        sl, _, _ = self.window(x, y, length + 4)
        r0, c0 = sl[0].start, sl[1].start
        tmp = np.zeros((sl[0].stop - r0, sl[1].stop - c0), dtype=np.float32)
        glow = np.clip(0.75 + 0.35 * smooth_curve(rng, n, 9, 1.0), 0.2, 1.4)
        q = np.stack([(px + PAD) * RES - 0.5 - c0, (py + PAD) * RES - 0.5 - r0], 1)
        for i in range(n - 1):
            a, b = (q[i] * 16).astype(int), (q[i + 1] * 16).astype(int)
            cv2.line(tmp, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), float(glow[i]), 1, cv2.LINE_8, 4)
        tmp = _blur(tmp, width * RES)
        peak = float(tmp.max())
        if peak > 0:
            layer[sl] += amp * tmp / peak

    def scratch(self, layer, x, y, length, angle, amp, width=0.35):
        """Scalpel mark on the glass: straight, fading out at the end."""
        sl, dx, dy = self.window(x, y, length)
        a = dx * np.cos(angle) + dy * np.sin(angle)
        b = -dx * np.sin(angle) + dy * np.cos(angle) + 0.0022 * self.rng.normal() * a * a
        t = np.clip(a / length + 0.5, 0, 1)
        prof = np.clip(t * 9, 0, 1) * np.clip((1 - t) * 3, 0, 1)
        layer[sl] += amp * prof * np.exp(-0.5 * (b / width) ** 2)

    def droplet(self, body, edge, x, y, r):
        """Buffer drop: returns through ``body`` (film) and ``edge`` (lens rim)."""
        sl, dx, dy = self.window(x, y, 1.9 * r + 3)
        d = self.blob(dx, dy, r, rough=0.11, stretch=self.rng.uniform(1.0, 1.35), lobes=3)
        a = self.rng.uniform(0, 6.28)
        side = 0.35 + 0.75 * (dx * np.cos(a) + dy * np.sin(a)) / max(r, 1.0)
        inside = 1.0 / (1.0 + np.exp(np.clip(d / 0.4, -30, 30)))
        body[sl] += inside
        edge[sl] += np.clip(side, 0.0, 1.3) * np.exp(-0.5 * ((d + 0.7) / 0.8) ** 2)

    def fingerprint(self, x, y, r):
        """Faint ridge pattern of a gloveless thumb, patchy."""
        rng = self.rng
        sl, dx, dy = self.window(x, y, 1.5 * r)
        a = rng.uniform(0, 3.14)
        px, py = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        warp = 2.2 * self.noise(16, sl=sl)
        rad = np.hypot(px, 0.72 * py + 0.0045 * px * px)
        ridge = 0.5 + 0.5 * np.cos(2 * np.pi * (rad + warp) / 3.6)
        patch = np.clip(0.55 + 0.6 * self.noise(9, sl=sl), 0, 1.3)
        mask = 1.0 / (1.0 + np.exp((np.hypot(px, 0.75 * py) - r) / 2.2))
        out = self.zeros()
        out[sl] = ridge**1.5 * patch * mask
        return out

    # ── the slab ────────────────────────────────────────────────────────

    def slab(self, wave, corner, trimmed=None):
        """Signed distance (negative inside) to a hand-made slab outline."""
        g, rng, n = self.g, self.rng, self.n
        su = np.clip((self.u + g.half_w + 40) / (2 * g.half_w + 80), 0, 1) * (n - 1)
        sv = np.clip((self.v + g.half_h + 40) / (2 * g.half_h + 80), 0, 1) * (n - 1)
        iu, iv = su.astype(np.int32), sv.astype(np.int32)
        sides = []
        for k in range(4):
            c = smooth_curve(rng, n, 7, wave) + smooth_curve(rng, n, 60, 0.22 * wave)
            if k == trimmed:
                # cut free-hand with a scalpel: slanted, with a step where the
                # blade was set down again
                t = np.linspace(-1, 1, n)
                at = rng.uniform(-0.5, 0.5)
                c = c * 0.5 + rng.uniform(-3.5, 3.5) * t + rng.uniform(-1.6, 1.6) * np.tanh((t - at) * 45)
            sides.append(c.astype(np.float32))
        right, left = self.u - g.half_w - sides[0][iv], -self.u - g.half_w - sides[1][iv]
        bot, top = self.v - g.half_h - sides[2][iu], -self.v - g.half_h - sides[3][iu]
        du, dv = np.maximum(right, left) + corner, np.maximum(bot, top) + corner
        d = np.hypot(np.maximum(du, 0), np.maximum(dv, 0)) + np.minimum(np.maximum(du, dv), 0) - corner
        if g.chamfer:
            cut = (self.u - g.half_w) - (self.v + g.half_h) + g.chamfer * 1.35
            d = np.maximum(d, cut * 0.7071 + 0.35 * sides[0][iv])
        return d

    def nick(self, d, x, y, r):
        """A piece broken out of the slab edge."""
        sl, dx, dy = self.window(x, y, 3 * r)
        d[sl] = np.maximum(d[sl], -self.blob(dx, dy, r, rough=0.35, stretch=1.3))

    def lane_box(self, i, extra=6.0):
        """Window around the well of lane ``i`` in gel coordinates."""
        g = self.g
        x, y = g.to_world(g.lane_u[i], g.well_v - 0.5 * g.well_h)
        sl, _, _ = self.window(x, y, 0.5 * max(g.tooth[i], g.well_h) + extra)
        return sl, self.u[sl] - g.lane_u[i], self.v[sl] - (g.well_v - 0.5 * g.well_h)


# ── Fine surface grain, seen only when zoomed in ────────────────────────────

TILE_PX, TILE_RES = 1024, 6  # px, px per world px: repeats only after 170 world px


def surface_grain(modality: str, seed: int) -> np.ndarray:
    """Seamless tile of relative brightness (or stain) variation, mean 0."""
    rng = np.random.default_rng([seed, 31])

    def grain(sigma, stretch=1.0):
        pad = 64
        f = rng.normal(0.0, 1.0, (TILE_PX, TILE_PX)).astype(np.float32)
        f = cv2.copyMakeBorder(f, pad, pad, pad, pad, cv2.BORDER_WRAP)
        f = cv2.GaussianBlur(f, (0, 0), sigma * TILE_RES * stretch, sigmaY=sigma * TILE_RES)
        f = f[pad:-pad, pad:-pad]
        return (f - f.mean()) / f.std()

    fine, mid, broad = grain(0.22), grain(0.6), grain(1.7, stretch=1.6)
    if modality == "western":  # pores and fibres of the membrane
        return 0.050 * fine + 0.055 * mid + 0.04 * broad
    if modality == "coomassie":
        return 0.030 * fine + 0.030 * mid + 0.03 * broad
    # agarose: cloudy, with pits and undissolved grains that catch the light
    pits = np.clip(mid - 2.7, 0.0, None) - 0.8 * np.clip(-mid - 2.7, 0.0, None)
    return 0.012 * fine + 0.020 * mid + 0.022 * broad + 0.16 * pits


def sample_tile(tile, x0, y0, scale, w, h):
    """The tile, repeated over the tray, as seen in a view (bilinear)."""

    def axis(start, n):
        q = (start + (np.arange(n) + 0.5) / scale) * TILE_RES - 0.5
        i = np.floor(q).astype(np.int64)
        return i % TILE_PX, (i + 1) % TILE_PX, (q - i).astype(np.float32)

    c0, c1, fx = axis(x0, w)
    r0, r1, fy = axis(y0, h)
    rows = tile[r0] * (1.0 - fy)[:, None] + tile[r1] * fy[:, None]
    return rows[:, c0] * (1.0 - fx) + rows[:, c1] * fx


def _sig(d, w):
    """Soft step: 1 inside (d << 0), 0 outside."""
    return 1.0 / (1.0 + np.exp(np.clip(d / w, -30.0, 30.0)))


def _scatter(cv: Canvas, n, inside=None):
    """Random points in the field; optionally only on (or off) the slab."""
    g, rng = cv.g, cv.rng
    out = []
    while len(out) < n:
        x, y = rng.uniform(-20, WORLD + 20, 2)
        u, v = g.to_gel(x, y)
        on = abs(u) < g.half_w - 3 and abs(v) < g.half_h - 3
        if inside is None or on == inside:
            out.append((x, y))
    return out


def _off_slab(cv: Canvas, gap):
    """A point on the glass a little outside the slab."""
    g, rng = cv.g, cv.rng
    side = rng.integers(0, 4)
    a = rng.uniform(-0.85, 0.85)
    if side < 2:
        return g.to_world((g.half_w + gap) * (1 if side else -1), a * g.half_h)
    return g.to_world(a * g.half_w, (g.half_h + gap) * (1 if side == 3 else -1))


# ── Agarose under UV ────────────────────────────────────────────────────────


def agarose_scene(geom: Geometry, loaded, bubbles, seed: int) -> dict:
    cv = Canvas(geom, seed)
    rng, g = cv.rng, geom
    d = cv.slab(wave=0.55, corner=rng.uniform(2.0, 5.0), trimmed=int(rng.integers(0, 3)))
    if rng.random() < 0.75:
        a = rng.choice([-1, 1])
        x, y = g.to_world(a * (g.half_w - 1), rng.choice([-1, 1]) * (g.half_h - rng.uniform(0, 30)))
        cv.nick(d, x, y, rng.uniform(4, 8))
    slab = _sig(d, 0.35)

    # The transilluminator: tubes behind a filter, a bit brighter mid-field.
    xn, yn = (cv.x - 256) / 256, (cv.y - 256) / 256
    ox, oy = rng.uniform(-0.25, 0.25, 2)
    tubes = np.cos(2 * np.pi * (cv.y + rng.uniform(0, 80)) / 82.0 + 0.25 * xn)
    uv = 1.05 - 0.17 * ((xn - ox) ** 2 + 0.8 * (yn - oy) ** 2) + 0.022 * tubes
    uv = np.clip(uv, 0.5, 1.1)

    # Gel: poured by hand, stain not perfectly mixed, thicker at the meniscus.
    body = 1.0 + 0.045 * cv.noise(70) + 0.028 * cv.noise(20, aspect=0.45) + 0.013 * cv.noise(5)
    body *= 1.0 + 0.16 * np.exp(np.clip(d, -60, 0) / 4.5) - 0.10 * np.exp(-0.5 * ((d + 9) / 4) ** 2)
    trans = np.ones_like(body)
    extra = cv.zeros()

    # Wells: slots with a thin floor; light leaks out of their walls.
    for i in range(g.n_lanes):
        sl, du, dv = cv.lane_box(i, 7.0)
        hw, hh = 0.5 * g.tooth[i], 0.5 * g.well_h
        rag = 0.32 * cv.noise(3.0, sl=sl) + 0.5 * cv.noise(9.0, sl=sl)
        torn = rng.random() < 0.14
        if torn:  # pipette tip went through the front wall
            tx = rng.uniform(-0.6, 0.6) * hw
            rag = rag - 3.2 * np.exp(-0.5 * ((du - tx) / 1.6) ** 2) * (dv > 0)
        qx, qy = np.abs(du) - hw + 1.1, np.abs(dv) - hh + 1.1
        w = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - 1.1 + rag
        pocket = _sig(w, 0.38)
        body[sl] *= 1.0 - rng.uniform(0.42, 0.55) * pocket
        lip = np.exp(-0.5 * ((w - 0.55) / 0.62) ** 2)
        lean = 0.60 + 0.55 * np.clip(dv / hh, -1, 1) + 0.25 * cv.noise(6.0, sl=sl)
        extra[sl] += 20.0 * lip * np.clip(lean, 0.05, 1.5)
        if loaded[i]:
            # DNA too large to enter the gel, and what dried on the walls
            stuck = rng.uniform(0.0, 1.0) ** 2.0 * 85.0
            patch = np.clip(0.35 + 0.8 * cv.noise(4.0, sl=sl), 0, 2)
            front = np.exp(-0.5 * ((dv - hh + 0.3) / 0.75) ** 2) * _sig(np.abs(du) - hw + 1, 0.5)
            extra[sl] += stuck * front * patch
            extra[sl] += 0.12 * stuck * pocket * patch

    # Bubbles cast into the agarose (the large ones also sit in the run field).
    spots = [(*g.to_world(b[0], b[1] + g.well_v), b[2]) for b in bubbles]
    for _ in range(int(rng.integers(4, 9))):
        x, y = _scatter(cv, 1, inside=True)[0]
        spots.append((x, y, 0.6 + rng.exponential(0.7)))
    for x, y, r in spots:
        sl, dx, dy = cv.window(x, y, 2.2 * r + 3)
        w = cv.blob(dx, dy, r, rough=0.07, stretch=rng.uniform(1.0, 1.14))
        a = rng.uniform(0, 6.28)
        side = 0.5 + 0.5 * (dx * np.cos(a) + dy * np.sin(a)) / np.maximum(np.hypot(dx, dy), 0.3)
        inside = _sig(w, 0.3)
        body[sl] *= 1.0 - 0.20 * inside
        trans[sl] *= 1.0 - 0.45 * inside
        extra[sl] += (6 + 24 * side**2) * np.exp(-0.5 * ((w + 0.2) / 0.42) ** 2)
        body[sl] *= 1.0 - 0.22 * np.exp(-0.5 * ((w - 0.8) / 0.6) ** 2)

    # Glass around the gel: wiped badly, buffer film, drops, knife marks.
    film = np.exp(-np.clip(d, 0, 200) / rng.uniform(5, 11)) * np.clip(0.4 + 0.75 * cv.noise(26), 0, 1.6)
    drops, rims = cv.zeros(), cv.zeros()
    for _ in range(int(rng.integers(5, 11))):
        x, y = _off_slab(cv, rng.uniform(5, 34))
        cv.droplet(drops, rims, x, y, rng.uniform(1.2, 2.5) + rng.exponential(1.8))
    marks = cv.zeros()
    base = rng.uniform(0, 3.14)
    for _ in range(int(rng.integers(9, 18))):
        x, y = rng.uniform(40, 472, 2)
        ang = base + rng.choice([0, 1.57]) + rng.normal(0, 0.22)
        cv.scratch(marks, x, y, rng.uniform(14, 60), ang, rng.uniform(1.0, 5.0))
    thumb = cv.fingerprint(*_off_slab(cv, rng.uniform(-6, 12)), rng.uniform(13, 18))
    wiped = np.clip(cv.noise(60, aspect=0.25) * 0.7 + cv.noise(12) * 0.35, -1.5, 2.5)
    glass = 4.4 + 1.3 * wiped + 9.0 * film + 6.0 * drops + 17.0 * rims + 5.0 * thumb
    glass = np.clip(glass, 0.6, None) * uv
    extra += glass * (1.0 - slab) + marks * (1.0 - 0.55 * slab) + 1.3 * thumb * slab

    # Light travels inside the slab and leaves through its cut edges.
    glow = np.clip(0.75 + 0.45 * cv.noise(30) + 0.22 * cv.noise(4), 0.12, 2.0)
    extra += 25.0 * glow * np.exp(-0.5 * ((d + 0.35) / 0.75) ** 2)

    # Lint and dust fluoresce brightly under UV.
    for x, y in _scatter(cv, int(rng.integers(22, 36))):
        cv.speck(extra, x, y, rng.uniform(0.35, 0.80), min(230.0, 11.0 * np.exp(rng.normal(1.0, 0.95))))
    for _ in range(int(rng.integers(3, 6))):
        x, y = _scatter(cv, 1)[0]
        cv.fibre(extra, x, y, rng.uniform(8, 30), rng.uniform(16, 85), width=0.34)
    body = np.clip(body, 0.05, None)
    return dict(gel=48.0 * body * slab * uv, trans=np.clip(trans, 0, 1.2) * slab * uv, extra=extra)


# ── Chemiluminescent blot ───────────────────────────────────────────────────


def western_scene(geom: Geometry, keep_clear, seed: int) -> dict:
    """``keep_clear``: world x, y of the listed bands, spared by the voids."""
    cv = Canvas(geom, seed)
    rng, g = cv.rng, geom
    d = cv.slab(wave=0.30, corner=0.8, trimmed=int(rng.integers(0, 3)))
    membrane = _sig(d, 0.30)
    # Haze: secondary antibody that never washed off, pooled where the sheet
    # stuck to the tray.
    flow = cv.noise(34, aspect=0.4)
    haze = 21.0 + 4.6 * cv.noise(75) + 3.2 * flow + 1.7 * cv.noise(9) + 1.5 * cv.noise(2.6)
    haze += rng.uniform(9, 16) * np.exp(np.clip(d, -60, 0) / 3.2) * np.clip(0.5 + 0.7 * cv.noise(22), 0, 2)
    haze += 13.0 * np.clip(cv.noise(48) - 0.9, 0, 1.5)
    trans = 1.0 + 0.045 * cv.noise(40) + 0.05 * cv.noise(6) + 0.045 * cv.noise(2.2)
    extra = cv.zeros()

    # Air between gel and membrane: nothing is transferred there.
    done = 0
    for _ in range(60):
        if done >= 3:
            break
        r = rng.uniform(2.2, 4.0) + rng.exponential(1.2)
        x, y = _scatter(cv, 1, inside=True)[0]
        if len(keep_clear) and np.min(np.hypot((keep_clear[:, 0] - x) * 0.55, keep_clear[:, 1] - y)) < r + 8:
            continue
        sl, dx, dy = cv.window(x, y, 2 * r + 2)
        hole = _sig(cv.blob(dx, dy, r, rough=0.12, stretch=rng.uniform(1.0, 1.25)), 0.35)
        trans[sl] *= 1.0 - 0.93 * hole
        haze[sl] *= 1.0 - 0.34 * hole
        done += 1

    # Clumped blocking reagent: a pepper of fine points, in drifts.
    dens = np.clip(0.4 + cv.noise(60), 0.02, None)
    for x, y in _scatter(cv, int(rng.integers(230, 420)), inside=True):
        iy, ix = int((y + PAD) * RES), int((x + PAD) * RES)
        if rng.random() * 2.2 < dens[iy, ix]:
            cv.speck(haze, x, y, rng.uniform(0.32, 0.75), min(210.0, 9.0 * np.exp(rng.normal(0.8, 0.9))))
    for _ in range(int(rng.integers(2, 5))):
        x, y = _scatter(cv, 1, inside=True)[0]
        cv.fibre(haze, x, y, rng.uniform(9, 26), rng.uniform(8, 30), width=0.45)
    # Forceps pinch near a corner, and a drag mark
    x, y = g.to_world(rng.choice([-1, 1]) * (g.half_w - rng.uniform(5, 12)), (g.half_h - rng.uniform(5, 16)))
    a = rng.uniform(0, 3.14)
    for s in (-1.4, 1.4):
        cv.scratch(haze, x + s * np.sin(a), y - s * np.cos(a), rng.uniform(6, 10), a, rng.uniform(30, 70), width=0.7)
    x, y = _scatter(cv, 1, inside=True)[0]
    cv.scratch(haze, x, y, rng.uniform(40, 90), rng.uniform(0, 3.14), rng.uniform(4, 9), width=0.4)
    haze += 5.0 * cv.fingerprint(*g.to_world(rng.choice([-1, 1]) * (g.half_w - 22), rng.uniform(-0.3, 0.9) * g.half_h),
                                 rng.uniform(13, 17))

    # Reagent squeezed out around the membrane glows faintly on the tray.
    film = np.exp(-np.clip(d, 0, 200) / rng.uniform(3, 7)) * np.clip(0.2 + 0.8 * cv.noise(18), 0, 1.6)
    drops, rims = cv.zeros(), cv.zeros()
    for _ in range(int(rng.integers(3, 8))):
        x, y = _off_slab(cv, rng.uniform(3, 14))
        cv.droplet(drops, rims, x, y, rng.uniform(1.0, 2.0) + rng.exponential(1.2))
    tray = 9.0 * film + 5.0 * drops + 5.0 * rims
    haze = np.clip(haze, 2.0, None) * membrane + tray * (1.0 - membrane)
    extra += 4.6 + 0.5 * cv.noise(90)
    extra += 3.0 * np.exp(-0.5 * ((d + 0.2) / 0.6) ** 2) * np.clip(0.6 + 0.6 * cv.noise(25), 0, 2)
    return dict(haze=haze, trans=np.clip(trans, 0, 1.4) * membrane, extra=extra)


# ── Coomassie gel on a light box ────────────────────────────────────────────


def coomassie_scene(geom: Geometry, loaded, bubbles, seed: int) -> dict:
    cv = Canvas(geom, seed)
    rng, g = cv.rng, geom
    d = cv.slab(wave=0.75, corner=1.6, trimmed=2)
    # Comb fingers between the wells: thin, soft, bent by handling.
    floor = g.well_v
    depth = np.clip((floor - cv.v) / g.well_h, 0.0, 1.3)
    for i in range(g.n_lanes):
        hw = 0.5 * g.tooth[i]
        lean = rng.normal(0.0, 1.1)
        sl = (slice(None, int((floor + g.cy + 40 + PAD) * RES)), slice(None))
        du = cv.u[sl] - g.lane_u[i] - lean * depth[sl] ** 1.7
        dep = depth[sl]
        open_ = np.abs(du) - (hw + 0.9 * dep + 0.35 * cv.noise(12, sl=sl))
        low = cv.v[sl] - floor + 0.5 * cv.noise(8, sl=sl)
        rc = 2.6
        qx, qy = open_ + rc, low + rc
        w = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rc
        d[sl] = np.maximum(d[sl], -w)
    if rng.random() < 0.8:
        x, y = g.to_world(rng.choice([-1, 1]) * g.half_w, g.half_h - rng.uniform(0, 8))
        cv.nick(d, x, y, rng.uniform(7, 13))
    slab = _sig(d, 0.30)

    # Light box: tubes behind an opal sheet that has seen some use.
    xn, yn = (cv.x - 256) / 256, (cv.y - 256) / 256
    ox, oy = rng.uniform(-0.2, 0.2, 2)
    light = 236.0 * np.clip(1.02 - 0.13 * ((xn - ox) ** 2 + (yn - oy) ** 2), 0.55, 1.05)
    light *= 1.0 + 0.010 * np.cos(2 * np.pi * cv.x / 118.0 + rng.uniform(0, 6)) + 0.006 * cv.noise(40)
    spec = cv.zeros()

    # Stain left after destaining: clouds, more at the thick edges and around
    # the wells; and the excess that still has to wash out.
    od = 0.055 + 0.010 * cv.noise(70) + 0.005 * cv.noise(18, aspect=0.6) + 0.003 * cv.noise(4)
    rim = np.exp(np.clip(d, -60, 0) / 1.6)
    od += 0.085 * rim + 0.03 * np.exp(-0.5 * ((cv.v - floor - 2) / 5) ** 2)
    stain = 1.0 + 0.11 * cv.noise(80) + 0.035 * cv.noise(22) - 0.45 * np.exp(np.clip(d, -90, 0) / 13.0)
    trans = 1.0 + 0.03 * cv.noise(9) + 0.03 * cv.noise(2.5)

    # Protein that never left the wells
    for i in range(g.n_lanes):
        if not loaded[i]:
            continue
        sl, du, dv = cv.lane_box(i, 8.0)
        line = np.exp(-0.5 * ((dv - 0.5 * g.well_h - 1.0) / 0.8) ** 2) * _sig(np.abs(du) - 0.5 * g.tooth[i] + 1.5, 0.6)
        od[sl] += rng.uniform(0.05, 0.40) * line * np.clip(0.8 + 0.4 * cv.noise(5, sl=sl), 0.1, 2)

    # Undissolved Coomassie: dark blue grains
    for x, y in _scatter(cv, int(rng.integers(25, 60)), inside=True):
        cv.speck(od, x, y, rng.uniform(0.22, 0.50), min(1.4, 0.10 * np.exp(rng.normal(0.4, 0.8))))
    # Water film under and around the gel, drops, bubbles caught underneath
    edge = np.exp(-0.5 * ((d - 0.2) / 0.55) ** 2)
    light *= 1.0 - 0.15 * edge * np.clip(0.8 + 0.4 * cv.noise(20), 0.2, 1.6)
    spec += 13.0 * np.exp(-0.5 * ((d - 1.5) / 0.6) ** 2) * np.clip(0.4 + 0.6 * cv.noise(24), 0, 1.6)
    # (the film ignores the comb, and its rim shows only here and there)
    out = np.maximum(np.abs(cv.u) - g.half_w, np.abs(cv.v) - g.half_h)
    puddle = out - 8.0 - 6.0 * cv.noise(55)
    light *= 1.0 - 0.045 * np.exp(-0.5 * (puddle / 1.1) ** 2) * np.clip(cv.noise(40), 0, 1.2)
    drops, rims = cv.zeros(), cv.zeros()
    for _ in range(int(rng.integers(5, 11))):
        x, y = _off_slab(cv, rng.uniform(6, 18))
        cv.droplet(drops, rims, x, y, rng.uniform(1.4, 2.6) + rng.exponential(1.6))
    light *= 1.0 - 0.02 * np.clip(drops, 0, 1) - 0.20 * np.clip(rims, 0, 1.2)
    spots = [(*g.to_world(b[0], b[1] + g.well_v), 0.8 * b[2]) for b in bubbles]
    for _ in range(int(rng.integers(3, 8))):
        x, y = _scatter(cv, 1, inside=True)[0]
        spots.append((x, y, 0.5 + rng.exponential(1.2)))
    for x, y, r in spots:
        sl, dx, dy = cv.window(x, y, 2 * r + 3)
        w = cv.blob(dx, dy, r, rough=0.14, stretch=rng.uniform(1.0, 1.35))
        a = rng.uniform(0, 6.28)
        side = 0.5 + 0.5 * (dx * np.cos(a) + dy * np.sin(a)) / np.maximum(np.hypot(dx, dy), 0.3)
        light[sl] *= 1.0 - 0.24 * side**2 * np.exp(-0.5 * (w / 0.5) ** 2)
        spec[sl] += 9.0 * (1 - side) * np.exp(-0.5 * ((w + 0.9) / 0.6) ** 2)

    # Dust and lint on the light box are dark
    shade = cv.zeros()
    for x, y in _scatter(cv, int(rng.integers(14, 26))):
        cv.speck(shade, x, y, rng.uniform(0.25, 0.6), rng.uniform(0.08, 0.55))
    for _ in range(int(rng.integers(3, 6))):
        x, y = _scatter(cv, 1)[0]
        cv.fibre(shade, x, y, rng.uniform(9, 32), rng.uniform(0.10, 0.38), width=0.36)
    light *= 1.0 - np.clip(shade, 0, 0.8)
    od = np.clip(od, 0.008, None) * slab
    return dict(od=od, gel=np.clip(trans, 0.5, 1.5) * slab, light=light,
                stain=np.clip(stain, 0.05, None) * slab, spec=spec)
