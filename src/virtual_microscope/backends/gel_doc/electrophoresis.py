"""The run: what is loaded, how far it moves, and what shape it takes on the way.

Every species (one fragment size in one lane, a slice of a smear, a tracking
dye) is a *ribbon*: a row of nodes across the lane, carried through the gel by
one shared field. Whatever bends one band (warm middle of the gel, slow edges, a
ragged well, an air bubble cast into the gel) therefore bends its neighbours in
the same way, as on a real gel. The state is a pure function of the run progress
``p`` (0 = loaded, 1 = power off) and of the time since power-off, so the result
does not depend on the time step.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .raster import advance_nodes

WORLD = 512.0  # the instrument sees 512 x 512 world px at 10x
N_NODES = 35
S_NODES = np.linspace(-1.16, 1.16, N_NODES).astype(np.float32)  # +-1 = lane edge
GRID_STEP = 0.004  # run progress between two stored transport states

BAND, SMEAR, DYE = 0, 1, 2


@dataclass
class Geometry:
    """Where slab, wells and lanes are. Gel frame: u across, v along the run,
    origin at the slab centre; the slab lies slightly turned on the glass."""

    n_lanes: int
    cx: float
    cy: float
    theta: float
    half_w: float
    half_h: float
    well_v: float  # front wall of the wells (where the run starts)
    well_h: float
    run_length: float
    lane_u: np.ndarray
    tooth: np.ndarray  # full width of each comb tooth
    chamfer: float = 0.0  # cut orientation corner (blot)

    def to_world(self, u, v):
        c, s = np.cos(self.theta), np.sin(self.theta)
        return self.cx + u * c - v * s, self.cy + u * s + v * c

    def to_gel(self, x, y):
        c, s = np.cos(self.theta), np.sin(self.theta)
        dx, dy = x - self.cx, y - self.cy
        return dx * c + dy * s, -dx * s + dy * c


def make_geometry(modality: str, n: int, rng: np.random.Generator) -> Geometry:
    if modality == "agarose":
        half_w, half_h = rng.uniform(206, 213), rng.uniform(193, 200)
        fill, well_at, well_h, end, margin = 0.70, 0.075, 7.5, 0.965, 15.0
    elif modality == "western":
        half_w, half_h = rng.uniform(218, 226), rng.uniform(214, 222)
        fill, well_at, well_h, end, margin = 0.84, 0.045, 0.0, 0.955, 14.0
    else:
        half_w, half_h = rng.uniform(218, 226), rng.uniform(217, 224)
        fill, well_at, well_h, end, margin = 0.83, 0.068, 26.0, 0.965, 10.0
    # people never put a gel down quite straight
    theta = np.deg2rad(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.7))
    pitch = 2.0 * (half_w - margin) / n
    lane_u = (np.arange(n) - 0.5 * (n - 1)) * pitch + rng.normal(0, 0.012, n) * pitch
    tooth = pitch * fill * np.clip(rng.normal(1.0, 0.025, n), 0.94, 1.06)
    well_v = -half_h + well_at * 2 * half_h + 0.5 * well_h
    return Geometry(
        n_lanes=n,
        cx=0.5 * WORLD + rng.uniform(-4, 4),
        cy=0.5 * WORLD + rng.uniform(-2, 5),
        theta=float(theta),
        half_w=float(half_w),
        half_h=float(half_h),
        well_v=float(well_v),
        well_h=float(well_h),
        run_length=float(-half_h + end * 2 * half_h - well_v),
        lane_u=lane_u,
        tooth=tooth,
        chamfer=float(rng.uniform(16, 24)) if modality == "western" else 0.0,
    )


def dna_distance(bp):
    """Fraction of the run length covered by a linear fragment.

    Short fragments sieve freely; long ones snake through the pores and all end
    up at nearly the same speed, so the top of a ladder is compressed."""
    return 1.0 / (4.5 - 3.5 * np.exp(-np.asarray(bp, dtype=np.float64) / 5000.0))


def protein_distance(kda):
    """SDS-PAGE: distance falls with the logarithm of the mass."""
    d = 1.385 - 0.555 * np.log10(np.maximum(np.asarray(kda, dtype=np.float64), 1.0))
    return 0.035 + 0.5 * ((d - 0.035) + np.sqrt((d - 0.035) ** 2 + 4e-4))


def smooth_curve(rng, n, knots, amp):
    """Smooth random curve of ``n`` samples with ``knots`` control points."""
    k = rng.normal(0.0, amp, (1, knots + 3)).astype(np.float32)
    big = cv2.resize(k, (n * 4, 1), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(big, (0, 0), max(1.0, 2.0 * n / knots))[0, ::4][:n]


def dna_sample_kind(label: str, name: str) -> str:
    """What kind of prep is in the lane; decides what else runs with it."""
    text = f"{label} {name}".lower()
    if any(k in label.lower() for k in ("pcr", "gene", "clone", "multiplex", "template", "ctrl")):
        return "pcr"
    if any(k in label.lower() for k in ("digest", "ri", "hi", "hind", "uncut", "plasmid", "triple")):
        return "miniprep"
    return "pcr" if "pcr" in text else "miniprep"


class Run:
    """Loads the lanes and follows them through the gel."""

    def __init__(self, modality, geom: Geometry, conditions, ladder, seed: int, experiment_name=""):
        self.modality = modality
        self.geom = geom
        self.is_dna = modality == "agarose"
        self.distance = dna_distance if self.is_dna else protein_distance
        self.rng = np.random.default_rng([seed, 11])
        self.bubbles = np.zeros((0, 3), dtype=np.float64)
        self._rows: list[dict] = []
        self._make_field()
        self._load(conditions, ladder, experiment_name)
        self._freeze()

    # ── the gel ─────────────────────────────────────────────────────────

    def _make_field(self):
        rng, g = self.rng, self.geom
        dna = self.is_dna
        smile = rng.uniform(0.012, 0.034) * (1.0 if rng.random() < 0.8 else -0.6)
        self.warp = np.array([
            smile,
            rng.normal(0.0, 0.007),                     # electrodes not parallel
            rng.uniform(0.004, 0.022),                  # outermost lanes drag
            rng.uniform(-0.004, 0.012) if dna else rng.uniform(0.002, 0.016),
        ])
        gy, gx = 9, 2 * g.n_lanes + 3
        n = rng.normal(0.0, 1.0, (2, gy, gx)).astype(np.float32)
        for q in n:
            q[:] = cv2.GaussianBlur(q, (0, 0), 1.1)
            q /= max(1e-3, float(q.std()))
        n[0] *= 0.0065 if dna else 0.0055
        n[1] *= 0.0045
        self.noise = n.astype(np.float64)
        # Air bubbles that touch a lane. Kept off the lane centres so the
        # sizes stay readable, but the bands visibly bow around them.
        self.bubbles = np.zeros((0, 3), dtype=np.float64)
        if g.n_lanes > 1 and self.modality != "western":
            spots = []
            for _ in range(int(rng.integers(1, 3)) if dna else 1):
                i = int(rng.integers(0, g.n_lanes - 1))
                gap = g.lane_u[i + 1] - g.lane_u[i] - 0.5 * (g.tooth[i] + g.tooth[i + 1])
                side = 0.5 * (g.lane_u[i] + g.lane_u[i + 1])
                side += rng.choice([-1, 1]) * (0.5 * gap + rng.uniform(-1.0, 1.5))
                r = rng.uniform(2.0, 3.6)
                spots.append((side, rng.uniform(0.25, 0.7) * g.run_length, r))
            self.bubbles = np.array(spots, dtype=np.float64)

    # ── the samples ─────────────────────────────────────────────────────

    def _add(self, lane, size, amount, kind=BAND, **kw):
        row = dict(lane=lane, size=float(size), amount=float(amount), kind=kind,
                   width=1.0, tail=0.0, extra_sigma=0.0, soft=0.0, listed=False,
                   ladder=False, prestained=False)
        row.update(kw)
        self._rows.append(row)

    def _smear(self, lane, amount, lo, hi, peak, spread, n=13, **kw):
        """A continuous size distribution, cut into overlapping slices."""
        sizes = np.geomspace(hi, lo, n)
        d = self.distance(sizes)
        w = np.exp(-0.5 * (np.log(sizes / peak) / spread) ** 2)
        w *= np.abs(np.gradient(d))
        w /= w.sum()
        gap = np.abs(np.gradient(d)) * self.geom.run_length
        for s, a, gp in zip(sizes, w, gap):
            self._add(lane, s, amount * a, SMEAR, extra_sigma=0.95 * gp, soft=0.10, **kw)

    def _load(self, conditions, ladder, name):
        rng, g = self.rng, self.geom
        n = g.n_lanes
        self.loading = np.exp(rng.normal(0.0, 0.10, n))
        ladder = [float(x) for x in ladder]
        self._ghosts = rng.uniform(18, 140, int(rng.integers(2, 4)))
        # a cell lysate: the same few dozen host proteins in every lane
        host = np.exp(rng.uniform(np.log(11.5), np.log(205), 34))
        host_amt = 0.022 * np.exp(rng.normal(0.0, 0.75, len(host))).clip(0.25, 4.5)
        for i, cond in enumerate(conditions):
            load = self.loading[i]
            if cond.get("is_ladder"):
                self._load_ladder(i, ladder, load)
            elif "bands" in cond and cond.get("label") != "Empty":
                self._load_sample(i, cond, load, name, host, host_amt)
        # a pipette tip that touched the next well: a faint copy of the ladder
        self.carryover: dict[int, float] = {}
        for i, cond in enumerate(conditions):
            if cond.get("is_ladder") and self.modality != "western":
                nb = i + 1 if i + 1 < n else i - 1
                if 0 <= nb < n and not conditions[nb].get("is_ladder") and rng.random() < 0.5:
                    f = rng.uniform(0.02, 0.045)
                    self.carryover[nb] = round(float(f), 4)
                    for r in [r for r in self._rows if r["lane"] == i and r["ladder"]]:
                        self._add(nb, r["size"], r["amount"] * f)

    def _load_ladder(self, i, ladder, load):
        rng = self.rng
        lo, hi = np.log10(min(ladder)), np.log10(max(ladder))
        for size in ladder:
            z = (np.log10(size) - lo) / max(1e-3, hi - lo)
            if self.is_dna:
                a = 0.26 + 0.12 * z + {3000: 0.34, 1000: 0.22, 500: 0.16}.get(int(size), 0.0)
            elif self.modality == "western":
                a = 0.20 + (0.16 if size in (75, 50, 25) else 0.0)
            else:
                a = 0.36 + (0.26 if size in (75, 50, 25) else 0.0)
            self._add(i, size, a * load * rng.uniform(0.88, 1.12), ladder=True,
                      listed=True, prestained=True, nominal=a,
                      width=0.94 if self.is_dna else rng.uniform(0.86, 0.92))
        if self.is_dna:
            self._smear(i, 0.20 * load, 180, 12000, 2500, 1.1)
            self._loading_dye(i, 0.8)

    def _loading_dye(self, i, strength):
        """Tracking dyes swallow UV and cast a shadow on the gel."""
        rng = self.rng
        self._add(i, 3900, strength * rng.uniform(0.7, 1.1), DYE, extra_sigma=5.0, soft=0.30)
        self._add(i, 330, strength * rng.uniform(1.0, 1.6), DYE, extra_sigma=6.5, soft=0.30)

    def _load_sample(self, i, cond, load, name, host, host_amt):
        rng = self.rng
        bands = cond.get("bands") or {}
        total = sum(bands.values()) * load
        label = str(cond.get("label", ""))
        width = float(np.clip(rng.normal(1.0, 0.02), 0.95, 1.04))
        for size, rel in bands.items():
            a = float(rel) * load * rng.uniform(0.95, 1.05)
            self._add(i, size, a, listed=True, nominal=float(rel), width=width,
                      tail=float(np.clip(0.10 + 0.30 * (a - 0.5), 0.06, 0.38)))
        if self.is_dna:
            self._loading_dye(i, 1.0)
            if dna_sample_kind(label, name) == "pcr":
                # primers and primer-dimers; the empty control makes the most
                a = rng.uniform(0.16, 0.34) + (0.45 if total < 0.05 else 0.0)
                self._add(i, 45, a * load, SMEAR, extra_sigma=rng.uniform(5.0, 7.0), soft=0.22)
                self._smear(i, (0.06 + 0.20 * total) * load * np.exp(rng.normal(0, 0.5)), 120, 9000, 1400, 1.2)
            else:
                # a miniprep: sheared genomic DNA on top, RNA at the bottom
                self._add(i, 60000, rng.uniform(0.04, 0.16) * load, SMEAR, extra_sigma=1.6, soft=0.05)
                # some digests are half degraded, most are nearly clean
                self._smear(i, (0.10 + 0.24 * total) * load * np.exp(rng.normal(0, 0.75)), 150, 14000,
                            rng.uniform(1500, 5000), rng.uniform(0.8, 1.3))
                if rng.random() < 0.6:
                    self._add(i, rng.uniform(70, 190), rng.uniform(0.15, 0.6) * load, SMEAR,
                              extra_sigma=rng.uniform(9, 13), soft=0.25)
            return
        if total <= 0.05:
            return
        if self.modality == "western":
            for s, a in zip(self._ghosts, (0.05, 0.03, 0.04)):
                self._add(i, s, a * load * rng.uniform(0.5, 1.5))
            self._smear(i, 0.16 * total * np.exp(rng.normal(0, 0.4)), 12, 230, 60, 0.9)
        else:
            low = label.lower()
            spread = 0.9 if ("soluble" in low or "pellet" in low) else 0.16
            lane_f = np.exp(rng.normal(0.0, spread, len(host)))
            frac = min(1.0, total / 1.8)
            for s, a, f in zip(host, host_amt, lane_f):
                self._add(i, s, a * f * frac)
            self._smear(i, 0.55 * frac, 11, 230, 55, 0.9)

    def _freeze(self):
        """Turn the load list into arrays and work out the constant shapes."""
        rng, g = self.rng, self.geom
        rows = self._rows
        col = lambda k, t=np.float32: np.array([r[k] for r in rows], dtype=t)
        self.lane = col("lane", np.int64)
        self.size, self.amount, self.kind = col("size"), col("amount"), col("kind", np.int64)
        self.listed, self.is_ladder = col("listed", bool), col("ladder", bool)
        self.prestained = col("prestained", bool)
        self.nominal = np.array([r.get("nominal", 0.0) for r in rows], dtype=np.float32)
        self.tail = col("tail")
        self.extra_sigma = col("extra_sigma")
        self.width, self.soft = col("width"), col("soft")
        n = len(rows)
        s = S_NODES
        # Everything in a lane passed through the same well, so it shares the
        # well's ragged front and the uneven load across it.
        front = np.stack([smooth_curve(rng, N_NODES, 6, 0.55) + smooth_curve(rng, N_NODES, 17, 0.16)
                          for _ in range(g.n_lanes)])
        tilt = rng.normal(0.0, 0.75 if self.is_dna else 0.45, g.n_lanes)
        front = front + tilt[:, None] * s[None, :]
        uneven = np.stack([smooth_curve(rng, N_NODES, 4, 0.12) + smooth_curve(rng, N_NODES, 15, 0.09)
                           for _ in range(g.n_lanes)])
        # Lane walls: shared sense of curvature, individual amount
        sense = 1.0 if rng.random() < 0.78 else -0.5
        self.cup = (sense * rng.uniform(0.5, 1.9) + rng.normal(0.0, 0.55, g.n_lanes))[self.lane]
        self.cup = (self.cup + rng.normal(0.0, 0.12, n)).astype(np.float32)
        own = np.stack([smooth_curve(rng, N_NODES, 5, 1.0) for _ in range(max(1, n))])[:n]
        self.own_front = (0.16 if self.is_dna else 0.24) * own
        self.lateral = np.clip(1.0 + uneven[self.lane] + 0.05 * own[::-1], 0.6, 1.5).astype(np.float32)
        self.over = np.clip(self.amount - 0.55, 0.0, 1.3) * (self.kind == BAND)
        self.speed = self.distance(self.size) * g.run_length
        half = 0.5 * g.tooth[self.lane] * self.width
        xy = np.empty((n, N_NODES, 2), dtype=np.float64)
        xy[..., 0] = g.lane_u[self.lane][:, None] + half[:, None] * s[None, :]
        xy[..., 1] = front[self.lane]
        self.half = half
        self._xy0 = xy
        self._cache = {0: xy}
        self._last = 0

    # ── state at run progress p ─────────────────────────────────────────

    def _grid_state(self, i: int) -> np.ndarray:
        """Transport state on the fixed progress grid; keeps the last two."""
        if i in self._cache:
            return self._cache[i]
        if i < self._last:
            self._cache, self._last = {0: self._xy0}, 0
        xy = self._cache[self._last]
        for j in range(self._last, i):
            prev, xy = xy, xy.copy()
            advance_nodes(xy, self.speed, j * GRID_STEP, GRID_STEP, self.geom.half_w,
                          self.geom.run_length, self.warp, self.noise, self.bubbles)
            self._cache = {j: prev, j + 1: xy}
        self._last = i
        return xy

    def positions(self, p: float) -> np.ndarray:
        f = p / GRID_STEP
        i = int(f)
        a, b = f - i, i + 1
        nxt = self._grid_state(b)
        cur = self._cache.get(i)
        if cur is None:
            cur = self._grid_state(i)
            nxt = self._grid_state(b)
        return cur + (nxt - cur) * a

    def ribbons(self, p: float, rest: float) -> dict:
        """World-frame ribbons after progress ``p`` and ``rest`` seconds without
        current (diffusion goes on, sharpness is slowly lost)."""
        s = S_NODES[None, :]
        xy = self.positions(p)
        # sideways diffusion rounds off the kinks that a bubble leaves
        for _ in range(4):
            xy = np.concatenate([xy[:, :1], 0.25 * xy[:, :-2] + 0.5 * xy[:, 1:-1] + 0.25 * xy[:, 2:],
                                 xy[:, -1:]], axis=1)
        # diffusion never stops; slow enough that a gel stays readable
        t = p + 1.6 * (1.0 - np.exp(-rest / 420.0))
        if self.is_dna:
            small = np.minimum(self.size, 20000.0) ** -0.55
            var = 0.42 + 46.0 * small * t + (0.0011 * self.speed * p) ** 2
        else:
            small = np.minimum(self.size, 300.0) ** -0.6
            var = np.where(self.is_ladder, 0.75, 1.0) * (1.5 + 15.0 * small * t)
        # overloaded bands are thick, sharp in front and drag a haze behind them
        sig = np.sqrt(var) * (1.0 + 0.85 * self.over)
        grown = self.extra_sigma * (np.sqrt(p) if self.is_dna else p)
        # In the well the sample is a cloud; it stacks into a sharp band as it
        # is pulled against the gel wall.
        loose = np.exp(-p / 0.022) * (self.geom.well_h if self.is_dna else 9.0)
        sig = np.hypot(sig, 0.30 * loose)
        wide = self.kind != BAND
        sig = np.where(wide, np.hypot(sig * 0.6, np.maximum(grown, 0.5)), sig)
        lead = np.where(wide, sig, sig * 0.80)
        trail = np.where(wide, sig, sig * (1.22 + 0.25 * self.over))
        # band ends taper; heavy protein bands swell in the middle
        end = 1.0 - (0.16 if self.is_dna else 0.36) * np.abs(s) ** 4
        swell = 1.0 + self.over[:, None] * (0.20 if self.is_dna else 0.62) * (1.0 - s * s)
        shape = np.clip(end * swell, 0.45, None)
        # lateral profile
        edge = np.clip((0.065 if self.is_dna else 0.10) + 0.05 * t + self.soft, 0.0, 0.6)[:, None]
        lat = 0.5 * (1.0 - np.tanh((np.abs(s) - 0.96) / edge))
        lat = lat * (1.0 - (np.abs(s) / 1.16) ** 10)
        horn = 0.10 if self.is_dna else 0.0
        lat = lat * self.lateral * (1.0 + horn * np.abs(s) ** 6 * (self.kind == BAND)[:, None])
        x, y = xy[..., 0], xy[..., 1]
        y = y + self.own_front * np.sqrt(p)
        y = y - self.cup[:, None] * s * s * p - 0.45 * loose
        # the crowded middle of an overloaded band runs ahead of its edges
        ahead = self.over * (2.3 if self.is_dna else 1.7) * min(1.0, 2.2 * p)
        y = y + ahead[:, None] * (0.45 - np.abs(s) ** 2.6)
        x = self._crowd(x, y)
        dens = np.gradient(x, axis=1)
        dens0 = (S_NODES[1] - S_NODES[0]) * self.half[:, None]
        A = self.amount[:, None] * lat * dens0 / np.maximum(dens, 0.5 * dens0)
        X, Y = self.geom.to_world(x, y + self.geom.well_v)
        f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
        return dict(X=f32(X), Y=f32(Y), A=f32(A), SL=f32(lead[:, None] * shape),
                    ST=f32(trail[:, None] * shape), tail=f32(self.tail),
                    tail_len=f32(2.6 * sig + 5.0 * self.over), y=y)

    def _crowd(self, x, y):
        """Overloaded bands bulge sideways and squeeze the band next to them."""
        heavy = np.flatnonzero(self.over > 0.08)
        if len(heavy) == 0:
            return x
        s = S_NODES[None, :]
        yc = y[:, N_NODES // 2]
        bulge = (0.05 if self.is_dna else 0.085) * self.over
        x = x + (bulge * self.half)[:, None] * s
        push = np.zeros((len(yc), 2))
        for h in heavy:
            near = self.over[h] * np.exp(-0.5 * ((yc - yc[h]) / 7.0) ** 2)
            push[:, 0] += near * (self.lane == self.lane[h] + 1)  # from the left
            push[:, 1] += near * (self.lane == self.lane[h] - 1)
        c = (0.05 if self.is_dna else 0.09) * self.half[:, None]
        return (x + c * push[:, :1] * np.clip(-s, 0, None) ** 2
                - c * push[:, 1:] * np.clip(s, 0, None) ** 2)
