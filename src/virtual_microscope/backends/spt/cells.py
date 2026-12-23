"""The living part of the sample that is not a tracked molecule: adherent cells on glass.

Each cell outline is a radius per angle around the cell centre, R(theta, t). That is enough for the
flat, angular shapes of spread fibroblasts (broad lamella, concave sides between adhesions, a tail)
and gives a signed distance to the edge in a few nanoseconds, which molecules need in every step.
The edge protrudes and retracts under a drifting pattern of actin activity, is pulled back by
tension, stops where it meets a neighbour, and leaves retraction fibres behind on the glass.
All lengths here are in µm.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, gaussian_filter1d

NT = 512          # outline nodes per cell
N_SLOW = 30       # control points of the slow protrusion pattern
N_RUF = 144       # control points of the fast ruffles
CONTACT_GAP = 0.22
ROUND = 3.0         # lamella height above which a cell counts as rounded up


# ── Outline geometry (kernels) ───────────────────────────────────────────────


@njit(cache=True, nogil=True, inline="always")
def edge_distance(x, y, c, cx, cy, R, S):
    """Distance from (x, y) to the outline of cell c: positive inside, negative outside."""
    dx = x - cx[c]
    dy = y - cy[c]
    f = np.arctan2(dy, dx) * (NT / (2.0 * np.pi))
    if f < 0.0:
        f += NT
    i = int(f)
    a = f - i
    i %= NT
    j = (i + 1) % NT
    r = np.sqrt(dx * dx + dy * dy)
    return (R[c, i] * (1.0 - a) + R[c, j] * a - r) * (S[c, i] * (1.0 - a) + S[c, j] * a)


@njit(cache=True, nogil=True)
def outline_slope(c, R, S):
    """1 / sqrt(1 + (R'/R)^2): turns the radial distance into a perpendicular one."""
    k = NT / (4.0 * np.pi)
    for i in range(NT):
        g = (R[c, (i + 2) % NT] - R[c, i - 2]) * 0.5 * k / R[c, i]
        S[c, i] = 1.0 / np.sqrt(1.0 + g * g)


@njit(cache=True, nogil=True)
def soft_outline(c, R, Rm, Sm):
    """Outline of cell c without its small ruffles: the cell body does not follow every fold of the edge."""
    w = 13
    Rm[c] = R[c]
    tmp = np.empty(NT)
    for _ in range(3):
        tmp[:] = Rm[c]
        run = 0.0
        for k in range(-w, w + 1):
            run += tmp[k % NT]
        for i in range(NT):
            Rm[c, i] = run / (2 * w + 1)
            run += tmp[(i + w + 1) % NT] - tmp[(i - w) % NT]
    outline_slope(c, Rm, Sm)


@njit(cache=True, nogil=True, inline="always")
def body_depth(d, x, y, c, cx, cy, Rm, Sm):
    """Edge distance for the shape of the cell body: exact at the rim, smooth further in."""
    if d <= 0.4:
        return d
    u = min((d - 0.4) / 3.0, 1.0)
    u = u * u * (3.0 - 2.0 * u)
    return d + u * (max(edge_distance(x, y, c, cx, cy, Rm, Sm), 0.4) - d)


@njit(cache=True, nogil=True)
def _neighbours(c, cx, cy, rmax, W, near):
    """Collect the cells that cell c could touch; returns how many there are."""
    n = 0
    for o in range(len(cx)):
        dx = cx[c] - cx[o]
        dy = cy[c] - cy[o]
        dx -= W * np.round(dx / W)
        dy -= W * np.round(dy / W)
        if o != c and n < len(near) and dx * dx + dy * dy < (rmax[c] + rmax[o] + 1.0) ** 2:
            near[n] = o
            n += 1
    return n


@njit(cache=True, nogil=True)
def _contact_push(c, th, r, near, n_near, cx, cy, R, S, rmax, W, gap):
    """How far (µm) the outline point (th, r) of cell c reaches into a neighbour."""
    if n_near == 0:
        return 0.0
    x = cx[c] + r * np.cos(th)
    y = cy[c] + r * np.sin(th)
    worst = 0.0
    for k in range(n_near):
        o = near[k]
        dx = x - cx[o]
        dy = y - cy[o]
        dx -= W * np.round(dx / W)
        dy -= W * np.round(dy / W)
        if dx * dx + dy * dy > (rmax[o] + gap) ** 2:
            continue
        d = edge_distance(cx[o] + dx, cy[o] + dy, o, cx, cy, R, S) + gap
        if d > worst:
            worst = d
    return worst


@njit(cache=True, nogil=True)
def separate_homes(cx, cy, Rh, S, W, n_iter):
    """Let freshly placed cells give way to each other until nobody overlaps."""
    rmax = np.empty(len(cx))
    near = np.empty(16, np.int64)
    dth = 2.0 * np.pi / NT
    for _ in range(n_iter):
        for c in range(len(cx)):
            rmax[c] = Rh[c].max()
            outline_slope(c, Rh, S)
        for c in range(len(cx)):
            n_near = _neighbours(c, cx, cy, rmax, W, near)
            for i in range(NT):
                p = _contact_push(c, i * dth, Rh[c, i], near, n_near, cx, cy, Rh, S, rmax, W, 0.5)
                if p > 0.0:
                    Rh[c, i] = max(2.0, Rh[c, i] - 0.45 * p)
            prev = Rh[c, NT - 1]
            for i in range(NT):
                cur = Rh[c, i]
                Rh[c, i] = 0.25 * prev + 0.5 * cur + 0.25 * Rh[c, (i + 1) % NT]
                prev = cur


@njit(cache=True, nogil=True)
def _smooth_ou(field, scratch, decay, kick, passes, rng):
    """One exact Ornstein-Uhlenbeck step of a ring of correlated noise with unit variance."""
    n = len(field)
    for i in range(n):
        scratch[i] = rng.standard_normal()
    for _ in range(passes):
        prev = scratch[n - 1]
        first = scratch[0]
        for i in range(n):
            cur = scratch[i]
            nxt = scratch[i + 1] if i < n - 1 else first
            scratch[i] = 0.25 * prev + 0.5 * cur + 0.25 * nxt
            prev = cur
    # Variance left after `passes` binomial smoothings: C(4p, 2p) / 16^p.
    v = 1.0
    for q in range(1, 2 * passes + 1):
        v *= (2 * passes + q) / (4.0 * q)
    norm = 1.0 / np.sqrt(v)
    for i in range(n):
        field[i] = field[i] * decay + kick * norm * scratch[i]


@njit(cache=True, nogil=True, inline="always")
def _ring(field, u):
    """Smooth (quadratic B-spline) periodic interpolation of a ring of control points."""
    n = len(field)
    f = u * n
    i = int(f)
    a = f - i
    p = field[(i - 1) % n]
    q = field[i % n]
    r = field[(i + 1) % n]
    return 0.5 * ((1 - a) * (1 - a) * p + (1 + 2 * a * (1 - a)) * q + a * a * r)


@njit(cache=True, nogil=True)
def move_edge(c, h, cx, cy, R, Rh, S, lead, slow, ruf, vel, rmax, W, scratch, rng):
    """Advance the outline of cell c by h seconds."""
    _smooth_ou(slow[c], scratch[:N_SLOW], np.exp(-h / 16.0), np.sqrt(1.0 - np.exp(-2 * h / 16.0)), 1, rng)
    _smooth_ou(ruf[c], scratch[:N_RUF], np.exp(-h / 3.5), np.sqrt(1.0 - np.exp(-2 * h / 3.5)), 1, rng)
    dth = 2.0 * np.pi / NT
    size = min(1.2, rmax[c] / 24.0)
    k_v = 1.0 - np.exp(-h / 1.2)
    top = 0.0
    near = np.empty(16, np.int64)
    n_near = _neighbours(c, cx, cy, rmax, W, near)
    for i in range(NT):
        u = i / NT
        act = _ring(slow[c], u)
        r = R[c, i]
        # Protrusion follows actin activity; slow elastic recovery keeps the cell its size.
        want = size * lead[c, i] * (0.062 * act + 0.045 * _ring(ruf[c], u)) - (r - Rh[c, i]) / 45.0
        p = _contact_push(c, i * dth, r, near, n_near, cx, cy, R, S, rmax, W, CONTACT_GAP)
        if p > 0.0:                       # contact inhibition: stop and give way
            want = min(want, 0.0) - 0.5 * p
        vel[c, i] += (want - vel[c, i]) * k_v
        scratch[i] = r + h * vel[c, i]
    kap = min(0.24, 0.5 * h)              # membrane tension evens out kinks
    for i in range(NT):
        r = scratch[i] + kap * (0.5 * (scratch[i - 1] + scratch[(i + 1) % NT]) - scratch[i])
        r = max(1.5, r)
        R[c, i] = r
        top = max(top, r)
    rmax[c] = top
    outline_slope(c, R, S)


@njit(cache=True, nogil=True, inline="always")
def wrap_sample(tile, x, y, per_um):
    """Bilinear sample of a periodic tile (power-of-two size) at world position (µm)."""
    n = tile.shape[0]
    fx = x * per_um
    fy = y * per_um
    ix = int(np.floor(fx))
    iy = int(np.floor(fy))
    ax = fx - ix
    ay = fy - iy
    m = n - 1
    a = tile[iy & m, ix & m]
    b = tile[iy & m, (ix + 1) & m]
    c = tile[(iy + 1) & m, ix & m]
    d = tile[(iy + 1) & m, (ix + 1) & m]
    return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay


@njit(cache=True, nogil=True, inline="always")
def nucleus_q(x, y, c, cx, cy, nuc):
    """Squared elliptical distance to the nucleus centre (1 at the nuclear rim)."""
    dx = x - cx[c] - nuc[c, 0]
    dy = y - cy[c] - nuc[c, 1]
    co = np.cos(nuc[c, 4])
    si = np.sin(nuc[c, 4])
    u = (dx * co + dy * si) / nuc[c, 2]
    v = (dy * co - dx * si) / nuc[c, 3]
    return u * u * (1.0 + 0.10 * v) + v * v * (1.0 - 0.08 * u)


@njit(cache=True, nogil=True, inline="always")
def cell_height(d, q, h_lam, h_nuc):
    """Distance from the basal to the dorsal membrane: thin lamella, dome over the nucleus."""
    if d <= 0.0:
        return 0.0
    if h_lam > ROUND:           # rounded-up cell: a ball sitting on the glass
        f = 1.0 - min(d / h_lam, 1.0)
        return h_nuc * np.sqrt(max(1.0 - f * f, 0.0))
    return 0.18 * (1.0 - np.exp(-d / 0.25)) + h_lam * (1.0 - np.exp(-d / 4.0)) + h_nuc * np.exp(-0.62 * q) * (
        1.0 - np.exp(-d / 1.5)
    )


# ── Building a field of cells ────────────────────────────────────────────────


def _outline(rng: np.random.Generator, radius: float, front: float, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Resting outline R(theta) and the local readiness to protrude, for one cell."""
    th = np.arange(NT) * 2 * np.pi / NT
    if kind == "round":     # mitotic or freshly plated: small, round, but never a circle
        r = np.ones(NT)
        for m in range(2, 7):
            r += rng.normal(0, 0.06 / m) * np.cos(m * th + rng.uniform(0, 6.28))
        return radius * r, np.full(NT, 0.10)

    # Adhesion corners. The front is a wide fan, the rear ends in a tail, the sides are pulled in.
    n_front = int(rng.integers(3, 5))
    fan = rng.uniform(1.5, 2.1)
    ang = list(front + np.linspace(-fan / 2, fan / 2, n_front) + rng.normal(0, 0.10, n_front))
    rad = list(rng.uniform(0.92, 1.16, n_front))
    if kind == "polar":
        ang += [front + np.pi + rng.normal(0, 0.22)]
        rad += [rng.uniform(1.25, 1.65)]
        side = rng.uniform(0.62, 0.88, 2)
        ang += [front + fan / 2 + rng.uniform(0.5, 0.85), front - fan / 2 - rng.uniform(0.5, 0.85)]
        rad += list(side)
    else:
        n_rear = int(rng.integers(3, 5))
        gap = 2 * np.pi - fan
        a = np.sort(rng.dirichlet(np.full(n_rear + 1, 7.0)).cumsum()[:-1]) * gap
        ang += list(front + fan / 2 + a)
        rad += list(rng.uniform(0.78, 1.25, n_rear))
    ang, rad = np.array(ang), np.array(rad)
    order = np.argsort(np.mod(ang - front + fan / 2 + 0.3, 2 * np.pi))
    ang, rad = ang[order], rad[order]
    pts = np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
    dense = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        is_front = i < n_front - 1
        chord = np.hypot(*(b - a))
        normal = np.array([b[1] - a[1], a[0] - b[0]]) / max(chord, 1e-6)
        bulge = rng.uniform(0.10, 0.22) if is_front else rng.uniform(-0.17, 0.05)
        t = np.linspace(0, 1, 90, endpoint=False)[:, None]
        skew = rng.uniform(-0.25, 0.25)
        prof = 4 * t * (1 - t) * (1 + skew * (2 * t - 1))
        dense.append(a + (b - a) * t + normal * chord * bulge * prof)
    dense = np.concatenate(dense)
    a = np.unwrap(np.arctan2(dense[:, 1], dense[:, 0]))
    if a[-1] < a[0]:
        a, dense = a[::-1], dense[::-1]
    a = np.maximum.accumulate(a + np.arange(len(a)) * 1e-9)
    r = np.interp(th, a, np.hypot(dense[:, 0], dense[:, 1]), period=2 * np.pi)
    r = gaussian_filter1d(r, 5.0, mode="wrap")
    # Small irregularities on all scales: no edge of a living cell is a drawn curve.
    for m in range(7, 60):
        r += rng.normal(0, 0.060 / m**0.85) * np.cos(m * th + rng.uniform(0, 6.28))
    r *= radius / np.sqrt(np.mean(r**2))
    lead = 0.30 + 0.80 * np.exp(-((np.angle(np.exp(1j * (th - front))) / (0.62 * fan)) ** 2) ** 1.5)
    lead += 0.35 * gaussian_filter1d(np.clip(rng.normal(0, 6, NT), -9, 12), 26, mode="wrap").clip(0)
    return r, lead


class CellField:
    """All cells of the dish region. Cell 0 is the one with countable single molecules."""

    def __init__(self, world_um: float, seed: int):
        rng = np.random.default_rng([seed, 31])
        self.world = W = float(world_um)
        front = rng.uniform(0, 2 * np.pi)
        mid = W / 2.0
        # Stage zero looks at the front half of the cell: lamella, edge, and a strip of bare glass.
        off = rng.uniform(5.5, 8.0)
        centres = [(mid - off * np.cos(front), mid - off * np.sin(front))]
        radii, kinds, fronts = [19.0], ["polar" if rng.random() < 0.5 else "spread"], [front]
        target = int(round(W * W / 2350.0))
        for _ in range(6000):
            if len(centres) >= target:
                break
            x, y = rng.uniform(0, W, 2)
            kind = str(rng.choice(["polar", "spread", "round"], p=[0.52, 0.41, 0.07]))
            rad = float(np.clip(rng.lognormal(np.log(17.0), 0.17), 11.5, 24.0)) if kind != "round" else rng.uniform(6.0, 7.5)
            ok = True
            for (px, py), pr in zip(centres, radii):
                dx, dy = (x - px + W / 2) % W - W / 2, (y - py + W / 2) % W - W / 2
                if np.hypot(dx, dy) < 0.80 * (rad + pr) + 2.0:
                    ok = False
                    break
            # Keep the first field of view open on the leading side of the main cell.
            if ok and np.hypot(x - mid - 9 * np.cos(front), y - mid - 9 * np.sin(front)) < rad + 11.0:
                ok = False
            if ok:
                centres.append((x, y))
                radii.append(rad)
                kinds.append(kind)
                fronts.append(rng.uniform(0, 2 * np.pi))
        n = self.n = len(centres)
        self.cx = np.array([c[0] for c in centres])
        self.cy = np.array([c[1] for c in centres])
        self.front = np.array(fronts)
        self.kinds = kinds
        self.Rh = np.empty((n, NT))
        self.lead = np.empty((n, NT))
        for c in range(n):
            self.Rh[c], self.lead[c] = _outline(rng, radii[c], fronts[c], kinds[c])
        self.S = np.ones((n, NT))
        separate_homes(self.cx, self.cy, self.Rh, self.S, W, 60)
        self.R = self.Rh.copy()
        self.rmax = self.R.max(axis=1)
        self.vel = np.zeros((n, NT))
        self.slow = np.zeros((n, N_SLOW))
        self.ruf = np.zeros((n, N_RUF))
        for c in range(n):
            outline_slope(c, self.R, self.S)

        # Nucleus: offset, semi-axes, orientation. It sits behind the lamella.
        self.nuc = np.zeros((n, 5))
        self.h_lam = np.empty(n)
        self.h_nuc = np.empty(n)
        for c in range(n):
            rnd = kinds[c] == "round"
            back = 0.0 if rnd else rng.uniform(1.0, 3.5)
            self.nuc[c] = (
                -back * np.cos(fronts[c]) + rng.normal(0, 0.8), -back * np.sin(fronts[c]) + rng.normal(0, 0.8),
                rng.uniform(6.4, 8.4) if not rnd else 5.0, rng.uniform(4.6, 6.0) if not rnd else 4.4,
                fronts[c] + rng.normal(0, 0.5),
            )
            self.h_lam[c] = 1.0 * rng.uniform(0.7, 1.3) if not rnd else radii[c]
            self.h_nuc[c] = 4.4 * rng.uniform(0.8, 1.2) if not rnd else 6.5
        # Haze: diffuse fluorescence in the cytoplasm. Transfection is patchy: most neighbours show
        # only autofluorescence, a few overexpress far beyond single-molecule density.
        self.haze = rng.uniform(0.42, 0.75, n)
        self.membrane = rng.uniform(0.35, 0.60, n)
        self.dense = np.zeros(n)
        far = [c for c in range(1, n) if np.hypot(self.cx[c] - mid, self.cy[c] - mid) > 36.0]
        for c, level in zip(rng.permutation(far)[:3], (1.0, 0.62, 0.36)):
            self.dense[c] = level
            self.haze[c] = 0.8 + 2.1 * level
            self.membrane[c] = 0.9 + 1.6 * level
        self.haze[0] = 1.0
        self.membrane[0] = 1.0
        self.haze[[k == "round" for k in kinds]] *= 1.3


TILE_PER_UM = 8.0


class ChurningTexture:
    """Slowly changing texture on a periodic 64 µm tile (0.125 µm per pixel).

    Each of its three spatial scales passes from one random pattern to the next, an unrelated one. While
    it does so patches form and dissolve on the spot: nothing slides, breathes or ever comes back. The
    state is a function of time alone, so it does not matter how often anybody looks.
    """

    def __init__(self, seed: int) -> None:
        self._seed = seed
        rng = np.random.default_rng([seed, 37])
        self._base = []
        for sigma_um in (2.4, 0.75, 0.26):
            g = gaussian_filter(rng.standard_normal((512, 512)), sigma_um * TILE_PER_UM, mode="wrap")
            self._base.append((g / g.std()).astype(np.float32))
        self._recent: dict[tuple[int, int], np.ndarray] = {}

    def _pattern(self, scale: int, k: int) -> np.ndarray:
        """k-th pattern of one scale: the base noise turned, mirrored and shifted at random."""
        g = self._recent.pop((scale, k), None)
        if g is None:
            rng = np.random.default_rng([self._seed, 43, scale, k])
            turns, mirror, dy, dx = rng.integers(0, (4, 2, 512, 512))
            g = np.rot90(self._base[scale], turns)
            g = np.ascontiguousarray(np.roll(g.T if mirror else g, (dy, dx), (0, 1)))
        self._recent[(scale, k)] = g
        if len(self._recent) > 12:
            del self._recent[next(iter(self._recent))]
        return g

    def blend(self, t: float, turnover: tuple[float, ...], weights: tuple[float, ...], patchy: float, out: np.ndarray) -> None:
        """Texture at time t; `turnover` is the time (s) each scale takes to become a new pattern."""
        parts, amps = [], []
        for scale, (tau, weight) in enumerate(zip(turnover, weights)):
            u = t / tau + 1.0 + 0.37 * scale
            k = int(u)
            angle = 0.5 * np.pi * (u - k)      # cos/sin weights keep the contrast constant on the way
            parts += [self._pattern(scale, k), self._pattern(scale, k + 1)]
            amps += [weight * np.cos(angle), weight * np.sin(angle)]
        _blend(*parts, np.array(amps, np.float32), 0.9 * weights[1], 1.1 * weights[2], patchy, out)


@njit(cache=True, nogil=True)
def _blend(c0, c1, m0, m1, f0, f1, amps, lim_m, lim_f, patchy, out):
    """Mix the patterns; `patchy` > 0 adds sparse small tight contacts and dark lifted pockets on top of
    the soft shading, as in the footprint of a real cell."""
    n = out.shape[0]
    patchy, lim_m, lim_f = np.float32(patchy), np.float32(lim_m), np.float32(lim_f)
    a0, a1, a2, a3, a4, a5 = amps
    for i in range(n):
        for j in range(n):
            m = a2 * m0[i, j] + a3 * m1[i, j]
            f = a4 * f0[i, j] + a5 * f1[i, j]
            v = a0 * c0[i, j] + a1 * c1[i, j] + m + f
            if patchy > 0.0:
                v += patchy * (max(f - lim_f, np.float32(0.0)) * np.float32(2.4) - max(-m - lim_m, np.float32(0.0)) * np.float32(1.6))
            out[i, j] = v


def microtubules(cells: CellField, n_tracks: int, nodes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Transport tracks of the main cell: curved lines from the centrosome out to the cell edge."""
    rng = np.random.default_rng([seed, 41])
    f = cells.front[0]
    x0 = cells.cx[0] + cells.nuc[0, 0] + 5.0 * np.cos(f)
    y0 = cells.cy[0] + cells.nuc[0, 1] + 5.0 * np.sin(f)
    paths, lengths = np.empty((n_tracks, nodes, 2)), np.empty(n_tracks)
    ds = 0.25
    k = 0
    tries = 0
    while k < n_tracks:
        tries += 1
        spread = 1.0 if k % 3 else 2.6      # most tracks serve the lamella at the front
        a = f + rng.normal(0, spread)
        curv = rng.normal(0, 0.03)
        x, y = x0 + rng.normal(0, 0.5), y0 + rng.normal(0, 0.5)
        pts = [(x, y)]
        for _ in range(260):
            d = edge_distance(x, y, 0, cells.cx, cells.cy, cells.Rh, cells.S)
            if d < 1.6:
                break
            curv += -curv * 0.04 + rng.normal(0, 0.026)
            if d < 5.0:       # near the edge microtubules bend and run along it
                rad = np.arctan2(y - cells.cy[0], x - cells.cx[0])
                out = np.sin(a - rad)
                curv += 0.018 * np.sign(out if abs(out) > 0.02 else rng.normal()) * (5.0 - d) / 5.0
            a += float(np.clip(curv, -0.22, 0.22)) * ds
            x += ds * np.cos(a)
            y += ds * np.sin(a)
            pts.append((x, y))
        p = np.array(pts)
        length = ds * (len(p) - 1)
        if length < 7.0 and tries < 400:
            continue
        s = np.linspace(0, len(p) - 1, nodes)
        for q in range(2):
            paths[k, :, q] = gaussian_filter1d(np.interp(s, np.arange(len(p)), p[:, q]), 1.0, mode="nearest")
        lengths[k] = length
        k += 1
    return paths, lengths


@njit(cache=True, nogil=True)
def cell_optical_path(out, xc, yc, um_per_node, W, cx, cy, R, S, rmax, nuc, h_lam, h_nuc, tile):
    """Optical path difference of the same cells for phase contrast / DIC on a modular rig."""
    gh, gw = out.shape
    Rm, Sm = np.empty_like(R), np.empty_like(R)
    for c in range(len(cx)):
        soft_outline(c, R, Rm, Sm)
        ox0, oy0 = cx[c] - xc, cy[c] - yc
        ext = rmax[c] + 0.5
        for ty in range(-1, 2):
            for tx in range(-1, 2):
                ox, oy = ox0 + tx * W, oy0 + ty * W
                j0 = max(0, int((ox - ext) / um_per_node + 0.5 * gw))
                j1 = min(gw, int((ox + ext) / um_per_node + 0.5 * gw) + 2)
                i0 = max(0, int((oy - ext) / um_per_node + 0.5 * gh))
                i1 = min(gh, int((oy + ext) / um_per_node + 0.5 * gh) + 2)
                for i in range(i0, i1):
                    y = cy[c] + (i + 0.5 - 0.5 * gh) * um_per_node - oy
                    for j in range(j0, j1):
                        x = cx[c] + (j + 0.5 - 0.5 * gw) * um_per_node - ox
                        d = edge_distance(x, y, c, cx, cy, R, S)
                        if d <= 0.0:
                            continue
                        q = nucleus_q(x, y, c, cx, cy, nuc)
                        t = wrap_sample(tile, x, y, TILE_PER_UM)
                        out[i, j] += 0.17 * cell_height(body_depth(d, x, y, c, cx, cy, Rm, Sm), q, h_lam[c], h_nuc[c]) * (1.0 + 0.10 * t) + 0.14 / (
                            1.0 + np.exp((q - 1.0) / 0.10)
                        )
