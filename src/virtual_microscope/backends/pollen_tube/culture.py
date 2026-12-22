"""A germination culture: who lies where, who germinates when, what replaces the dead.

``PollenCulture`` owns the state arrays of :mod:`growth`.  The first ``n_tubes`` grains cycle
through *settle - hydrate - germinate - grow - stop or burst - float away*.  The remaining
ones are the by-standers of every real preparation: sterile, folded or half empty grains
that never germinate, and one that burst before the observer arrived.
"""

from __future__ import annotations

import math

import numpy as np

from virtual_microscope.backends.pollen_tube import growth as g
from virtual_microscope.backends.pollen_tube.grains import N_PORES, grain_bank

N_CLOUDS = 96
WARMUP = 150.0          # steps simulated before the observer sits down


class PollenCulture:
    def __init__(
        self, n_tubes: int, world: int, rng: np.random.Generator, *,
        base_rate: float, rate_jitter: float, period: float, osc_amp: float,
        tube_width: float, ca_lead: float, wander: float, bias: float, max_points: int,
    ):
        self.n_tubes = n = int(n_tubes)
        self.world = float(world)
        self.rng = rng
        self.p = dict(base_rate=base_rate, rate_jitter=rate_jitter, period=period,
                      tube_width=tube_width, wander=wander, bias=bias)
        self.prm = np.array([osc_amp, ca_lead, 52.0])
        self.n_by = min(max(5, int(round(8 * (world / 512.0) ** 2))), 110)
        N = n + self.n_by
        self.S = np.zeros((N, g.NCOL))
        self.state = np.full(N, g.DORMANT, np.int64)
        self.state[n:] = g.BYSTANDER
        self.P = np.zeros((n, max_points, 6))
        self.cnt = np.zeros(n, np.int64)
        self.box = np.zeros((n, 4))
        self.enc = np.full(n, -1, np.int64)
        self.emode = np.zeros(n, np.int64)
        self.waves = np.zeros((n, g.N_WAVE, 3))
        self.kinks = np.zeros((n, g.N_KINK, 2))
        self.plugs = np.zeros((n, g.N_PLUG, 2))
        self.nplug = np.zeros(n, np.int64)
        self.variant = np.zeros(N, np.int64)
        self.mirror = np.ones(N)
        self.pores = np.zeros((N, N_PORES))
        self.O = np.zeros((n, g.N_ORG, 12), np.float32)
        self.clouds = np.zeros((N_CLOUDS, 9))
        self.wall = np.zeros(4)
        self.sdf = np.full((n, 3), -1e6)
        self.boundary = None
        self.drug = np.ones(7)
        self.drug[3], self.drug[5] = 0.0, 0.0
        self.u = np.array([int(rng.integers(1, 2 ** 62))], np.uint64)
        self.germinations = self.turnovers = self.bursts = 0
        self._bank = grain_bank()
        self._order = rng.permutation(len(self._bank.pores))
        self._make_dirt()
        for i in range(N):
            self._new_grain(i)
        self._populate()

    # ── grains ──────────────────────────────────────────────────────────────

    def _new_grain(self, i: int) -> None:
        """Draw the appearance and temperament of a fresh grain for slot ``i``."""
        r, s, p = self.rng, self.S[i], self.p
        s[:] = 0.0
        size = r.normal(18.0, 1.15)
        s[g.GA] = size * r.uniform(1.0, 1.07)
        s[g.GB] = size * r.uniform(0.92, 1.0)
        s[g.GROT] = r.uniform(-math.pi, math.pi)
        s[g.TONE] = r.uniform(0.80, 1.20)
        s[g.HYD], s[g.HYD_END], s[g.FILL], s[g.ALPHA] = 1.0, 1.0, 1.0, 1.0
        s[g.EXPR] = float(np.clip(np.exp(r.normal(0.0, 0.16)), 0.72, 1.35))
        s[g.SPIN] = r.uniform(0.0, 6.28)
        self.variant[i] = self._order[int(r.integers(len(self._order)))] if i >= len(self._order) else self._order[i]
        self.mirror[i] = r.choice([-1.0, 1.0])
        self.pores[i] = self._bank.pores[self.variant[i]] * self.mirror[i]
        if i >= self.n_tubes:
            return
        s[g.R0] = 0.5 * p["tube_width"] * r.uniform(0.92, 1.13)
        s[g.RT] = s[g.R0]
        s[g.BASE] = float(np.clip(r.normal(p["base_rate"], p["rate_jitter"]), 0.55 * p["base_rate"], 1.6 * p["base_rate"]))
        s[g.PERIOD] = p["period"] * r.uniform(0.82, 1.22)
        s[g.THETA] = r.uniform(0.0, 2.0 * math.pi)
        s[g.FRONT], s[g.GCON], s[g.CYTO], s[g.CAREST], s[g.STREAM] = 1.0, 1.0, 1.0, 1.0, 1.0
        s[g.CLK] = r.uniform(0.0, 500.0)
        s[g.HTHR] = 0.15 + r.exponential(1.0)
        s[g.LMAX] = min(max(340.0, 0.72 * min(self.world, 1100.0)) * r.uniform(0.78, 1.2),
                        (self.P.shape[1] - 6) * g.DS)
        s[g.HOLD], s[g.FRAIL] = r.uniform(18.0, 45.0), float(r.random() < 0.5)
        s[g.PLUGAT] = r.uniform(48.0, 100.0)
        s[g.KBIAS] = r.normal(0.0, 0.16) * p["bias"]
        s[g.HOME] = r.uniform(0.008, 0.022) if r.random() < 0.7 else 0.0
        # meander: a few incommensurate waves of curvature, long ones bend more than short ones
        lam = np.array([31.0, 52.0, 88.0, 140.0, 230.0]) * r.uniform(0.85, 1.2, g.N_WAVE)
        turn = np.array([0.045, 0.10, 0.17, 0.24, 0.28]) * r.uniform(0.35, 1.35, g.N_WAVE)
        self.waves[i, :, 0] = turn * 2.0 * math.pi / lam * (p["wander"] / 0.04)
        self.waves[i, :, 1] = lam
        self.waves[i, :, 2] = r.uniform(0.0, 6.28, g.N_WAVE)
        at = np.cumsum(r.exponential(125.0, g.N_KINK)) + 14.0
        self.kinks[i, :, 0] = at
        self.kinks[i, :, 1] = r.normal(0.0, 0.42, g.N_KINK) * (p["wander"] / 0.04)
        self.kinks[i, -1] = (-1e6, 0.0)
        self.cnt[i] = 0
        self.nplug[i] = 0
        self.plugs[i] = 0.0
        self.enc[i] = -1
        self._new_organelles(i)

    def _new_organelles(self, i: int) -> None:
        r, K, o = self.rng, g.N_ORG, self.O[i]
        kind = r.choice(4, K, p=[0.50, 0.11, 0.33, 0.06])
        o[:, g.OKIND] = kind
        size = np.empty(K)
        lo_hi = {g.VESICLE: (0.30, 0.50), g.AMYLOPLAST: (0.60, 1.05), g.MITO: (0.34, 0.50), g.VACUOLE: (0.8, 1.5)}
        front = np.empty(K)
        turn_at = {g.VESICLE: (3.0, 13.0), g.AMYLOPLAST: (15.0, 27.0), g.MITO: (8.0, 19.0), g.VACUOLE: (34.0, 60.0)}
        for k in range(4):
            m = kind == k
            size[m] = r.uniform(*lo_hi[k], m.sum())
            front[m] = r.uniform(*turn_at[k], m.sum())
        o[:, g.OSIZE] = size
        o[:, g.OFRONT] = front
        o[:, g.OREAR] = front + 25.0 + 330.0 * r.random(K) ** 1.4
        o[:, g.OX] = 5.0 + 20.0 * r.random(K)
        o[:, g.ODIR] = r.choice([-1.0, 1.0], K)
        o[:, g.ORAD] = r.uniform(0.1, 0.9, K)
        o[:, g.OPHI] = r.uniform(0.0, 6.28, K)
        o[:, g.OSPD] = r.uniform(0.55, 1.45, K)
        o[:, g.OFL] = r.normal(0.0, 1.0, K)

    # ── layout ──────────────────────────────────────────────────────────────

    def _free_spot(self, i: int, margin: float, clear: float, tries: int = 60):
        """The roomiest of a few random places for grain ``i``."""
        r, W = self.rng, self.world
        best, bxy = -1e9, (W / 2, W / 2)
        for _ in range(tries):
            if self.boundary is not None:
                bx, by = self.boundary.sample_inside(r, 1, margin=max(margin, 30.0), width=W, height=W)
                x, y = float(bx[0]), float(by[0])
            else:
                x, y = r.uniform(margin, W - margin, 2)
            others = np.arange(len(self.S)) != i
            others &= self.S[:, g.ALPHA] > 0.0
            d = np.hypot(self.S[others, g.GX] - x, self.S[others, g.GY] - y)
            room = float(d.min()) if d.size else 1e3
            for j in range(self.n_tubes):
                if j != i and self.cnt[j] > 1:
                    q = self.P[j, :self.cnt[j]:4]
                    room = min(room, float(np.hypot(q[:, 0] - x, q[:, 1] - y).min()) + 18.0)
            if room > clear:
                return x, y
            if room > best:
                best, bxy = room, (x, y)
        return bxy

    def _populate(self) -> None:
        """Scatter the grains and let the culture grow until it looks like one in progress."""
        S, r, n, W = self.S, self.rng, self.n_tubes, self.world
        S[:, g.ALPHA] = 0.0
        clear = min(78.0, 0.62 * W / math.sqrt(max(n, 1)))
        for i in range(n):
            if i == 0 and W <= 640:
                a = r.uniform(0.0, 2.0 * math.pi)       # one tip starts near the optical axis
                x, y = W / 2 + 95.0 * math.cos(a), W / 2 + 95.0 * math.sin(a)
            else:
                x, y = self._free_spot(i, 34.0, clear)
            S[i, g.GX], S[i, g.GY], S[i, g.ALPHA] = x, y, 1.0
        for j in range(n, len(S)):
            k = j - n
            s = S[j]
            if k % 3 == 2:                              # pollen likes to stick together
                m = int(r.integers(n, j)) if r.random() < 0.5 else int(r.integers(0, n))
                a = r.uniform(0.0, 2.0 * math.pi)
                d = math.sqrt(S[m, g.GA] * S[m, g.GB]) + math.sqrt(s[g.GA] * s[g.GB])
                s[g.GX], s[g.GY] = S[m, g.GX] + d * math.cos(a), S[m, g.GY] + d * math.sin(a)
            else:
                s[g.GX], s[g.GY] = self._free_spot(j, -14.0 if self.boundary is None else 30.0, 52.0)
            s[g.ALPHA] = 1.0
            fate = k % 4
            s[g.HYD] = s[g.HYD_END] = (0.95, 0.12, 0.80, 0.45)[fate] * r.uniform(0.85, 1.0)
            s[g.FILL] = (0.25, 0.85, 0.95, 0.55)[fate] * r.uniform(0.8, 1.0)
            shrink = (1.0, 0.86, 0.95, 0.90)[fate]
            s[g.GA] *= shrink
            s[g.GB] *= shrink
        if self.boundary is not None:
            bx, by, *_ = self.boundary.confine_points(S[:, g.GX], S[:, g.GY], margin=26.0)
            S[:, g.GX], S[:, g.GY] = bx, by

        # two thirds are under way at staggered lengths, the others are about to germinate
        n_up = max(2, min(n, int(round(0.7 * n)))) if n > 1 else n
        age = np.linspace(8.0, WARMUP - 8.0, n_up)
        order = np.concatenate([[n_up // 2], np.delete(np.arange(n_up), n_up // 2)])
        for q, i in enumerate(order):
            S[i, g.DELAY] = WARMUP - age[q]
        S[0, g.DELAY] = WARMUP - 62.0 / S[0, g.BASE]
        for q, i in enumerate(range(n_up, n)):
            S[i, g.DELAY] = WARMUP + 7.0 + 26.0 * q * 10.0 / max(n, 10) + r.uniform(0.0, 5.0)
            S[i, g.HYD] = r.uniform(0.35, 0.8)
        S[:n_up, g.HTHR] += 0.8                         # nobody bursts before the show starts
        self.advance(WARMUP, coarse=True)
        # ... but one does during the first minute
        mature = [i for i in range(n_up) if self.state[i] == g.GROWING and i != 0]
        if mature:
            w = [self._room_ahead(i) * min(self.S[i, g.LEN], 120.0) for i in mature]
            self._volunteer = int(mature[int(np.argmax(w))])
            self.S[self._volunteer, g.HTHR] = self.S[self._volunteer, g.HAZ] + 0.004 * r.uniform(24.0, 34.0)
        self.germinations = self.turnovers = self.bursts = 0

    def _room_ahead(self, i: int) -> float:
        """Whether tube ``i`` will still be well inside the field in about half a minute."""
        x, y = self.tips()[i] + 55.0 * np.array([math.cos(self.S[i, g.HEAD]), math.sin(self.S[i, g.HEAD])])
        edge = min(x, y, self.world - x, self.world - y)
        return float(np.clip(edge / 60.0, 0.01, 1.0))

    def _make_dirt(self) -> None:
        """What floats and lies around in every real preparation.

        Fine particles in Brownian motion at all heights, settled crumbs of anther tissue and
        clotted cytoplasm, and a textile fibre or two.  Rows of ``F`` beyond ``n_dirt`` are
        free to take up organelles that spill from bursting tubes.
        """
        r, W = self.rng, self.world
        area = (W / 512.0) ** 2
        rows = []

        def add(x, y, z, size, amp, diff):
            row = np.zeros(12)
            row[[g.FX, g.FY, g.FZ, g.FSIZE, g.FAMP, g.FDIFF, g.FALPHA]] = x, y, z, size, amp, diff, 1.0
            rows.append(row)

        for _ in range(int(min(190 * area, 900))):
            size = float(np.clip(np.exp(r.normal(-0.75, 0.50)), 0.25, 2.2))
            lying = r.random() < 0.66
            z = r.normal(-3.0, 0.7) if lying else r.uniform(3.0, 40.0)
            add(*r.uniform(-10.0, W + 10.0, 2), z, size, 0.075 * size * r.uniform(0.5, 1.5),
                0.0 if lying else 0.055 / (0.35 + size))
        for _ in range(int(min(10 * area, 50))):                     # crumbs
            x, y = r.uniform(0.0, W, 2)
            z, grow, big = r.normal(-2.0, 1.0), r.uniform(0.7, 2.2), r.uniform(0.5, 1.5)
            for _ in range(int(r.integers(8, 60))):
                x, y = x + r.normal(0.0, grow), y + r.normal(0.0, grow)
                size = big * r.uniform(0.4, 1.5)
                add(x, y, z + r.normal(0.0, 0.8), size, 0.040 * size * r.choice([1.0, 1.0, 1.6, -0.5]), 0.0)
        for _ in range(int(max(1, round(1.3 * area)))):             # fibres, above the focal plane
            x, y = r.uniform(0.05 * W, 0.95 * W, 2)
            a, da, z, slope = r.uniform(0.0, 6.28), 0.0, r.uniform(9.0, 20.0), r.normal(0.0, 0.05)
            size = r.uniform(0.55, 0.95)
            for _ in range(int(r.integers(70, 170))):
                da = 0.93 * da + r.normal(0.0, 0.008)
                a += da
                x, y, z = x + 0.75 * math.cos(a), y + 0.75 * math.sin(a), max(z + slope, 5.0)
                add(x, y, z, size, 0.085, 0.0)
        self.n_dirt = len(rows)
        spare = np.zeros((int(min(260 + 25 * self.n_tubes, 900)), 12))
        spare[:, g.FTAU] = 80.0
        self.F = np.concatenate([np.array(rows), spare])

    # ── time ────────────────────────────────────────────────────────────────

    def advance(self, dt: float, coarse: bool = False) -> None:
        """Advance everything by ``dt``, in steps short enough for contacts to be smooth."""
        h = 0.5 if coarse else g.SUBSTEP
        m = max(1, int(math.ceil(dt / h - 1e-9)))
        h = dt / m
        for _ in range(m):
            self._sense_wall()
            was = self.state.copy()
            g.advance(self.S, self.state, self.P, self.cnt, self.box, self.enc, self.emode,
                      self.waves, self.kinks, self.plugs, self.nplug, self.pores, self.clouds,
                      self.drug, self.prm, self.wall, self.sdf, self.world, self.world, self.u, h)
            if np.any(was != self.state):
                self._book(was)
            g.stream(self.S, self.state, self.P, self.cnt, self.plugs, self.nplug, self.O,
                     self.F[self.n_dirt:], self.u, h)
            g.drift(self.F, self.clouds, self.u, h)
            gone = (self.state[:self.n_tubes] == g.SENESCING) & (self.S[:self.n_tubes, g.ALPHA] <= 0.0)
            for i in np.flatnonzero(gone):
                self._replace(int(i))

    def _book(self, was: np.ndarray) -> None:
        for i in np.flatnonzero(was != self.state):
            if self.state[i] == g.GROWING:
                self.germinations += 1
                x, y = self.P[i, 0, 0], self.P[i, 0, 1]
                self.box[i] = (x, y, x, y)
            elif self.state[i] == g.SENESCING:
                self.bursts += int(self.S[i, g.BURST] > 0.5)

    def _replace(self, i: int) -> None:
        """The dead tube has floated away; a new grain starts to sink in from above."""
        self._new_grain(i)
        s = self.S[i]
        s[g.ALPHA] = 0.0
        s[g.GX], s[g.GY] = self._free_spot(i, 40.0, 60.0)
        s[g.LIFT] = 78.0
        s[g.HYD] = 0.10
        s[g.DELAY] = self.rng.uniform(16.5, 24.0)
        self.state[i] = g.DORMANT
        self.turnovers += 1

    # ── walls ───────────────────────────────────────────────────────────────

    def set_boundary(self, boundary) -> None:
        self.boundary = boundary
        r_in = min(boundary.half_x, boundary.half_y)
        self.wall[:] = (1.0, boundary.center_x, boundary.center_y, r_in)
        for i in range(len(self.S)):
            self._new_grain(i)
        self.state[:self.n_tubes] = g.DORMANT
        self.clouds[:] = 0.0
        self.F[self.n_dirt:, g.FALPHA] = 0.0
        self._populate()

    def _sense_wall(self) -> None:
        if self.boundary is None:
            return
        i = np.flatnonzero(self.state[:self.n_tubes] == g.GROWING)
        if not i.size:
            return
        last = self.cnt[i] - 1
        x, y = self.P[i, last, 0], self.P[i, last, 1]
        keep = self.S[i, g.RT] + 8.0
        d, nx, ny = self.boundary.sdf_and_normal(x, y)
        over = np.maximum(d + keep, 0.0)                # the glass does not give way
        self.P[i, last, 0] = x - over * nx
        self.P[i, last, 1] = y - over * ny
        self.sdf[i] = np.stack([d - over, nx, ny], axis=1)

    # ── read-outs ───────────────────────────────────────────────────────────

    def float_offset(self) -> np.ndarray:
        """Sideways displacement of grains that are sinking in or floating off."""
        lift = self.S[:, g.LIFT]
        return np.stack([0.20 * lift, -0.13 * lift], axis=1)

    def grains(self) -> np.ndarray:
        return self.S[:, [g.GX, g.GY]] + self.float_offset()

    def tips(self) -> np.ndarray:
        """Position of the apex of every tube (the grain centre while there is no tube)."""
        n = self.n_tubes
        out = self.grains()[:n].copy()
        up = self.cnt > 1
        i = np.flatnonzero(up)
        last = self.cnt[i] - 1
        h, r = self.S[i, g.HEAD], self.S[i, g.RT]
        off = self.float_offset()[i]
        out[i, 0] = self.P[i, last, 0] + r * np.cos(h) + off[:, 0]
        out[i, 1] = self.P[i, last, 1] + r * np.sin(h) + off[:, 1]
        return out

    def path(self, i: int) -> np.ndarray:
        m = int(self.cnt[i])
        return self.P[i, :m, :2] + self.P[i, :m, 4:6] + self.float_offset()[i]
