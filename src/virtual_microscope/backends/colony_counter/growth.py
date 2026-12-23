"""How the plate grows: seeding, colony fronts, and the *arrival-time map*.

The whole incubation is worked out once, when the plate is made:

1. Cells land on the agar (spread, clustered, regular or streaked out with a
   loop).  They land where they land - some of them close enough to grow into
   each other.
2. Every colony is a star-shaped front of 32 or 64 rays.  A ray advances at the
   colony's own speed, slowed by the nutrient left in the agar underneath it (a
   coarse diffusion field that all colonies feed on), by antibiotic, and by age.
   So crowded colonies stay small, lonely ones get big, and neighbours flatten
   towards each other before they touch.
3. A ray that meets another colony or the wall of the dish stops there.
   Colonies never interpenetrate; they end up sharing a contact line.
4. For every point of the agar we store *when* it was overgrown and by whom.

A frame at incubation time ``t`` is then a pure function of ``t - arrival``:
outline, thickness, pigment and fluorescence all follow from the same map, are
continuous in time by construction, and do not depend on the time step.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

SS = 2                 # the arrival map is SS times finer than the camera image
T_END = 84.0           # h of incubation that are worked out
REF_H = 24.0           # h after which an "overnight plus" plate is usually read
_REC = 0.5             # h between stored fronts
_DT = 0.25             # h, front integration step
_CELL = 4              # px per nutrient grid cell
NEVER = 1.0e4          # arrival time of agar that is never overgrown


# ── Where the cells land ─────────────────────────────────────────────────────

def smooth_noise(rng, shape, cells, amp=1.0):
    """Band-limited noise with about ``cells`` blobs across the image."""
    small = rng.normal(0.0, 1.0, (cells + 3, cells + 3)).astype(np.float32)
    big = cv2.resize(small, (shape[1] + shape[1] // cells * 2, shape[0] + shape[0] // cells * 2),
                     interpolation=cv2.INTER_CUBIC)
    o = shape[0] // cells
    return amp * big[o:o + shape[0], o:o + shape[1]]


def _spacing_ok(x, y, xs, ys, dmin):
    if not xs:
        return True
    d2 = (np.asarray(xs) - x) ** 2 + (np.asarray(ys) - y) ** 2
    return bool(d2.min() >= dmin * dmin)


def seed_positions(rng, n, R, distribution, forbidden, dmin=5.0):
    """Landing sites relative to the plate centre for a spread plate."""
    xs: list[float] = []
    ys: list[float] = []
    edge = R - 5.0
    if distribution == "regular":
        a = np.sqrt(np.pi * edge * edge / max(1, n) / 0.866) * 0.985
        cand = []
        for j in range(-int(R / a / 0.8) - 2, int(R / a / 0.8) + 3):
            for i in range(-int(R / a) - 2, int(R / a) + 3):
                px = (i + 0.5 * (j % 2)) * a + rng.normal(0, 0.10 * a)
                py = j * 0.866 * a + rng.normal(0, 0.10 * a)
                if np.hypot(px, py) < edge - 4 and not forbidden(px, py):
                    cand.append((px, py))
        rng.shuffle(cand)
        for px, py in cand[:n]:
            xs.append(px)
            ys.append(py)
        return np.array(xs), np.array(ys)

    # The rotating spreader leaves arcs that got a bit more or less liquid.
    # The film that runs to the wall dries there, so the margin is richer.
    swirl = smooth_noise(rng, (64, 64), 9)
    parents = None
    if distribution == "clustered":
        k = max(3, n // 15)
        pr = 0.86 * edge * np.sqrt(rng.random(k))
        pa = rng.uniform(0, 2 * np.pi, k)
        parents = np.stack([pr * np.cos(pa), pr * np.sin(pa)], 1)
    for _ in range(n * 400):
        if len(xs) >= n:
            break
        if parents is not None:
            p = parents[rng.integers(len(parents))]
            px, py = p + rng.normal(0, 24.0, 2)
            if np.hypot(px, py) > edge:
                continue
        else:
            r = edge * np.sqrt(rng.random())
            a = rng.uniform(0, 2 * np.pi)
            px, py = r * np.cos(a), r * np.sin(a)
            f = r / edge
            w = 0.62 + 0.24 * swirl[int(f * 63), int((a / (2 * np.pi) + 0.35 * f) % 1.0 * 63)]
            w += 0.55 * np.exp(-((f - 0.94) / 0.035) ** 2)
            if rng.random() > w:
                continue
        if forbidden(px, py) or not _spacing_ok(px, py, xs, ys, dmin):
            continue
        xs.append(float(px))
        ys.append(float(py))
    return np.array(xs), np.array(ys)


def streak_path(rng, R):
    """Four-quadrant streak: list of polylines (px, relative to the centre).

    The first quadrant is a tight zigzag of the undiluted sample.  Each
    following one starts by dragging the flamed loop through the end of the
    previous zigzag, so the cells thin out until single colonies are left.
    """
    paths = []
    a0 = rng.uniform(0, 2 * np.pi)
    spans = [1.55, 1.15, 1.10, 0.95]
    passes = [17, 11, 9, 7]
    inner = [0.40, 0.42, 0.36, 0.10]
    a = a0
    for q in range(4):
        da = spans[q]
        pts = []
        # chords that run roughly perpendicular to the plate radius
        mid = a + 0.5 * da
        ux, uy = np.cos(mid), np.sin(mid)
        vx, vy = -uy, ux
        n_p = passes[q]
        for k in range(n_p):
            f = k / (n_p - 1)
            depth = R * (0.90 - (0.90 - inner[q]) * f) + rng.normal(0, 1.4)
            half = min(np.sqrt(max(0.0, (0.90 * R) ** 2 - depth ** 2)), R * np.tan(0.5 * da) * 0.62)
            half *= rng.uniform(0.86, 1.0)
            back = half
            if q > 0 and k < 4:            # reach back into the previous quadrant
                back = half + R * rng.uniform(0.16, 0.24)
            s = -1.0 if k % 2 == 0 else 1.0
            ends = [(s, back if s < 0 else half), (-s, back if s > 0 else half)]
            for sgn, hl in ends:
                bow = rng.normal(0, 2.0)
                pts.append((ux * depth + vx * sgn * hl + ux * bow, uy * depth + vy * sgn * hl + uy * bow))
        paths.append(_wobbly_spline(rng, np.array(pts), 1.5, 0.9))
        a += da + 0.32
    return paths


def _wobbly_spline(rng, pts, step, wobble):
    """Rounded, slightly shaky hand movement through ``pts``, clamped to be dense."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    m = max(8, int(s[-1] / step))
    u = np.linspace(0, s[-1], m)
    out = np.stack([np.interp(u, s, pts[:, 0]), np.interp(u, s, pts[:, 1])], 1).astype(np.float32)
    k = 3.0 / step
    out = np.stack([_smooth1d(out[:, i], k) for i in range(2)], 1)
    noise = np.stack([_smooth1d(rng.normal(0, 1, m).astype(np.float32), 9.0 / step) for _ in range(2)], 1)
    noise /= max(1e-6, float(noise.std()))
    return out + wobble * noise


def _smooth1d(v, sigma):
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return np.convolve(np.pad(v, r, mode="edge"), k / k.sum(), mode="valid").astype(np.float32)


def streak_seeds(rng, paths, R, n, forbidden):
    """Cells dropped by the loop along the streaks; density falls as it empties."""
    scale = n / 200.0
    start = [1.90, 0.55, 0.17, 0.080]
    stop = [1.00, 0.13, 0.040, 0.012]
    xs, ys, quad = [], [], []
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for q, p in enumerate(paths):
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        f = np.linspace(0, 1, len(d))
        lam = start[q] * (stop[q] / start[q]) ** f * scale * d
        hits = rng.poisson(lam)
        dmin = 1.5 if q == 0 else 2.0
        for k in np.nonzero(hits)[0]:
            for _ in range(hits[k]):
                px, py = p[k] + rng.normal(0, 1.15, 2)
                if np.hypot(px, py) > R - 6 or forbidden(px, py):
                    continue
                c = (int(px // 4), int(py // 4))
                if any((px - a) ** 2 + (py - b) ** 2 < dmin * dmin
                       for i in (-1, 0, 1) for j in (-1, 0, 1)
                       for a, b in grid.get((c[0] + i, c[1] + j), ())):
                    continue
                grid.setdefault(c, []).append((px, py))
                xs.append(float(px))
                ys.append(float(py))
                quad.append(q)
    return np.array(xs), np.array(ys), np.array(quad, dtype=np.int64)


# ── Growth of all fronts together ────────────────────────────────────────────

def _neighbours(x, y, reach):
    """CSR list of the colonies that can ever touch each colony."""
    n = len(x)
    ptr = np.zeros(n + 1, np.int64)
    idx = []
    for i in range(n):
        d2 = (x - x[i]) ** 2 + (y - y[i]) ** 2
        near = np.nonzero(d2 < (reach + reach[i]) ** 2)[0]
        near = near[near != i]
        near = near[np.argsort(d2[near])][:120]
        idx.append(near)
        ptr[i + 1] = ptr[i] + len(near)
    return ptr, (np.concatenate(idx).astype(np.int64) if idx else np.zeros(0, np.int64))


@njit(cache=True, nogil=True)
def _front_radius(front, j, dx, dy):
    m = front.shape[1]
    a = np.arctan2(dy, dx) / (2 * np.pi) * m
    if a < 0:
        a += m
    k = int(a)
    f = a - k
    k %= m
    return front[j, k] * (1 - f) + front[j, (k + 1) % m] * f


@njit(cache=True, nogil=True)
def _grow(x, y, lag, speed, cap, uptake, rough, stiff, nut, inside, inhibit, plate_r, half, ptr, nbr, rec):
    """Integrate all fronts; fills rec[record, colony, ray] with radii (px)."""
    n = x.shape[0]
    m = rough.shape[1]
    g = nut.shape[0]
    ca = np.cos(np.arange(m) * 2 * np.pi / m)
    sa = np.sin(np.arange(m) * 2 * np.pi / m)
    front = np.zeros((n, m))
    top = np.zeros(n)
    new = np.zeros(m)
    met = np.zeros((n, m), np.uint8)             # rays that have run into something, for good
    tmp = np.zeros_like(nut)
    every = int(round(_REC / _DT))
    steps = (rec.shape[0] - 1) * every
    diff = 38.0 * _DT / (_CELL * _CELL)          # nutrients spread through the agar
    sub = int(np.ceil(diff / 0.2))
    a = diff / sub
    kn = 0.35
    for s in range(steps + 1):
        if s % every == 0:
            q = s // every
            for i in range(n):
                for k in range(m):
                    rec[q, i, k] = front[i, k]
        t = s * _DT
        for _ in range(sub):
            for r in range(1, g - 1):
                for c in range(1, g - 1):
                    v = nut[r, c]
                    tmp[r, c] = v
                    if inside[r, c]:
                        tmp[r, c] = v + a * ((nut[r - 1, c] - v) * inside[r - 1, c]
                                             + (nut[r + 1, c] - v) * inside[r + 1, c]
                                             + (nut[r, c - 1] - v) * inside[r, c - 1]
                                             + (nut[r, c + 1] - v) * inside[r, c + 1])
            nut[1:g - 1, 1:g - 1] = tmp[1:g - 1, 1:g - 1]
        for i in range(n):
            if t < lag[i]:
                continue
            hi = 0.0
            for k in range(m):
                r = front[i, k]
                if met[i, k] and k % 8:
                    new[k] = r
                    hi = max(hi, r)
                    continue
                px = x[i] + r * ca[k]
                py = y[i] + r * sa[k]
                gx = min(max((px + half) / _CELL - 0.5, 0.0), g - 1.001)
                gy = min(max((py + half) / _CELL - 0.5, 0.0), g - 1.001)
                ix, iy = int(gx), int(gy)
                fx, fy = gx - ix, gy - iy
                food = ((nut[iy, ix] * (1 - fx) + nut[iy, ix + 1] * fx) * (1 - fy)
                        + (nut[iy + 1, ix] * (1 - fx) + nut[iy + 1, ix + 1] * fx) * fy)
                drug = inhibit[iy, ix]
                feed = food / (food + kn) * (1 + kn)
                dr = speed[i] * rough[i, k] * feed * drug * max(0.0, 1.0 - r / cap[i]) * _DT
                # surface tension: the margin straightens out, but never retracts
                lap = front[i, (k + 1) % m] + front[i, (k - 1) % m] - 2 * r
                dr = max(0.0, dr + stiff[i] * lap * _DT)
                # contact with the wall or another colony
                qx = px + (dr + 0.12) * ca[k]
                qy = py + (dr + 0.12) * sa[k]
                if met[i, k] or qx * qx + qy * qy > plate_r * plate_r:
                    dr = 0.0
                    met[i, k] = 1
                else:
                    for e in range(ptr[i], ptr[i + 1]):
                        j = nbr[e]
                        ex, ey = qx - x[j], qy - y[j]
                        d2 = ex * ex + ey * ey
                        if d2 < top[j] * top[j]:
                            rj = _front_radius(front, j, ex, ey)
                            if d2 < rj * rj:
                                dr = 0.0
                                met[i, k] = 1
                                break
                new[k] = r + dr
                hi = max(hi, new[k])
                if k % 8 == 0:
                    u = uptake[i] * r * feed * _DT
                    cx, cy = int(gx + 0.5), int(gy + 0.5)
                    if inside[cy, cx]:
                        nut[cy, cx] = max(0.0, nut[cy, cx] - u)
            for k in range(m):
                front[i, k] = new[k]
            top[i] = hi


@njit(cache=True, nogil=True)
def _arrival(x, y, lag, rec, ox, arrival, owner):
    """Turn front histories into 'when was this point overgrown, and by whom'."""
    nr, n, m = rec.shape
    size = arrival.shape[0]
    halt = np.zeros(m)                           # when each ray came to rest
    for i in range(n):
        reach = 0.0
        for k in range(m):
            reach = max(reach, rec[nr - 1, i, k])
        if reach <= 0.0:
            continue
        for k in range(m):
            q = nr - 1
            while q > 0 and rec[q - 1, i, k] > rec[nr - 1, i, k] - 0.02:
                q -= 1
            halt[k] = max(q * _REC, lag[i])
        reach += 3.0
        cx = (x[i] + ox) * SS - 0.5 + 0.5 * SS
        cy = (y[i] + ox) * SS - 0.5 + 0.5 * SS
        x0, x1 = max(0, int(cx - reach * SS)), min(size, int(cx + reach * SS) + 2)
        y0, y1 = max(0, int(cy - reach * SS)), min(size, int(cy + reach * SS) + 2)
        for py in range(y0, y1):
            for px in range(x0, x1):
                dx, dy = (px - cx) / SS, (py - cy) / SS
                d = np.sqrt(dx * dx + dy * dy)
                if d >= reach:
                    continue
                a = np.arctan2(dy, dx) / (2 * np.pi) * m
                if a < 0:
                    a += m
                k = int(a)
                f = a - k
                k %= m
                k2 = (k + 1) % m
                last = rec[nr - 1, i, k] * (1 - f) + rec[nr - 1, i, k2] * f
                if d >= last:
                    # The last fraction of a pixel up to a neighbour is wetted
                    # shortly after the fronts have met (rays are discrete).
                    t = halt[k] * (1 - f) + halt[k2] * f + 4.0 * (d - last)
                else:
                    lo, hi = 0, nr - 1
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        if rec[mid, i, k] * (1 - f) + rec[mid, i, k2] * f > d:
                            hi = mid
                        else:
                            lo = mid
                    r0 = rec[lo, i, k] * (1 - f) + rec[lo, i, k2] * f
                    r1 = rec[hi, i, k] * (1 - f) + rec[hi, i, k2] * f
                    t = (lo + (d - r0) / max(1e-6, r1 - r0)) * _REC
                    t = max(t, lag[i])
                if t < arrival[py, px]:
                    arrival[py, px] = t
                    owner[py, px] = i


@njit(cache=True, nogil=True)
def _front_speed(rec):
    """Speed (px/h) of the free part of every front, per record interval."""
    nr, n, m = rec.shape
    v = np.zeros((nr - 1, n), np.float32)
    for q in range(nr - 1):
        for i in range(n):
            hi = 0.0
            for k in range(m):
                hi = max(hi, rec[q + 1, i, k] - rec[q, i, k])
            tot, cnt = 0.0, 0
            for k in range(m):
                d = rec[q + 1, i, k] - rec[q, i, k]
                if d > 0.35 * hi:
                    tot += d
                    cnt += 1
            if cnt:
                v[q, i] = tot / cnt / _REC
    return v


@njit(cache=True, nogil=True)
def _wrap_around(arrival, owner, speed):
    """Let fronts creep around obstacles (Huygens' principle).

    Straight rays leave a shadow behind every neighbour they run into.  A real
    margin closes in from both sides, at the speed the colony has at that time.
    """
    n = arrival.shape[0]
    nq = speed.shape[0]
    for sweep in range(8):
        sy = 1 if sweep % 4 in (0, 1) else -1
        sx = 1 if sweep % 4 in (0, 2) else -1
        for rr in range(1, n - 1):
            r = rr if sy > 0 else n - 1 - rr
            for cc in range(1, n - 1):
                c = cc if sx > 0 else n - 1 - cc
                best = arrival[r, c]
                who = owner[r, c]
                for dr, dc, d in ((-sy, 0, 1.0), (0, -sx, 1.0), (-sy, -sx, 1.41421356), (-sy, sx, 1.41421356)):
                    t = arrival[r + dr, c + dc]
                    if t >= best or t >= T_END:
                        continue
                    o = owner[r + dr, c + dc]
                    v = 0.92 * speed[min(nq - 1, int(t / _REC)), o]
                    if v < 0.01:
                        continue
                    t += d / SS / v
                    if t < best - 0.01:
                        best = t
                        who = o
                if who != owner[r, c] or best < arrival[r, c]:
                    arrival[r, c] = best
                    owner[r, c] = who


def _blur_known(field, known, sigma):
    """Gaussian blur that ignores everything outside ``known``."""
    w = known.astype(np.float32)
    num = cv2.GaussianBlur(field * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    return np.where(known, num / np.maximum(den, 1e-4), field)


class GrownPlate:
    """The worked-out incubation of one plate (see module docstring)."""

    def __init__(self, x, y, lag, speed, cap, uptake, rough, stiff, heights, plate_r, inhibit, size=512):
        n = len(x)
        self.x, self.y, self.lag = x, y, lag
        self.half = size / 2.0
        g = size // _CELL
        c = (np.arange(g) + 0.5) * _CELL - self.half
        inside = (np.hypot(*np.meshgrid(c, c)) < plate_r).astype(np.uint8)
        nut = np.ones((g, g))
        self.rec = np.zeros((int(T_END / _REC) + 1, n, rough.shape[1]), np.float32)
        self.arrival = np.full((size * SS, size * SS), NEVER, np.float32)
        self.owner = np.full((size * SS, size * SS), -1, np.int32)
        self.height = np.zeros((size * SS, size * SS), np.float32)
        if n:
            ptr, nbr = _neighbours(x, y, cap)
            _grow(x, y, lag, speed, cap, uptake, rough, stiff, nut, inside,
                  inhibit.astype(np.float64), plate_r - 1.0, self.half, ptr, nbr, self.rec)
            _arrival(x, y, lag, self.rec, self.half, self.arrival, self.owner)
            c = (np.arange(size * SS) + 0.5) / SS - self.half
            outside = np.hypot(*np.meshgrid(c, c)) > plate_r + 0.5
            speed_now = _front_speed(self.rec)
            _wrap_around(self.arrival, self.owner, speed_now)
            self._set_travel(speed_now)
            self.arrival[outside] = NEVER
            self.owner[outside] = -1
            known = self.arrival < NEVER
            # Wet colonies have no creases: soften ray facets and contact lines.
            self.arrival = _blur_known(self.arrival, known, 1.1 * SS / 2).astype(np.float32)
            self.height[known] = heights[self.owner[known]]
            self.height = _blur_known(self.height, known, 2.2 * SS / 2).astype(np.float32)
        else:
            self._set_travel(np.zeros((self.rec.shape[0] - 1, 1), np.float32))
        self.travelled = self.travel(np.minimum(self.arrival, T_END)).astype(np.float32)
        self.nutrient = nut
        rec = self.rec.astype(np.float64)
        self._area = 0.5 * (rec ** 2).sum(axis=2) * (2 * np.pi / rough.shape[1])
        self._uneven = rec.std(axis=2) / np.maximum(rec.mean(axis=2), 1e-6)
        del self.rec                               # large, and everything that matters has been taken from it

    def _set_travel(self, speed):
        """Distance a typical free margin on this plate has crept, as a function of time.

        The profile of a colony depends on the distance to its margin, not on its
        age: a margin that has nearly stopped still is a thin, wet wedge.  One
        curve for the whole plate keeps the surface continuous across contacts.
        """
        top = np.sort(speed, axis=1)[:, -max(1, speed.shape[1] // 2):].mean(axis=1)
        self._travel = np.concatenate([[0.0], np.cumsum(np.maximum(top, 0.03) * _REC)])

    def travel(self, t):
        """Free margin travel (px) up to time ``t`` (h)."""
        return np.interp(t, np.arange(len(self._travel)) * _REC, self._travel)

    @staticmethod
    def _at(table, t):
        """Interpolate a per-record table at time ``t`` (h)."""
        q = np.clip(t / _REC, 0.0, table.shape[0] - 1.001)
        k = int(q)
        return table[k] * (1 - (q - k)) + table[k + 1] * (q - k)

    def radii(self, t):
        """Radius (px) of the circle with each colony's area at time ``t``."""
        return np.sqrt(self._at(self._area, t) / np.pi)

    def unevenness(self, t):
        """How far each outline is from a circle around the founder cell (0 = circle)."""
        return self._at(self._uneven, t)
