"""The animals on the plate: who is there, what they are doing, and their eggs.

``body.py`` knows how a worm moves; this module decides what it wants to do.
Each worm has a small behavioural state machine with its own random stream:

    roam / dwell  -> forward crawling, fast and straight or slow and curvy
    reverse       -> backs up along its own track (spontaneously, or because the
                     nose bumped into something)
    turn          -> after many reversals: a deep omega bend, new direction

Adults also lay the oldest egg in the uterus every now and then, ovulate to
replace it, and run the defecation cycle.  Eggs develop, hatch, and the larva
leaves through the shell along the coils it had inside.  When the plate gets
crowded, the oldest animals burrow into the agar and sink out of focus.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.celegans import body as B
from virtual_microscope.backends.celegans.embryo import AGE_LAID, folded_body

MAX_WORMS = 40
MAX_EGGS = 96

# columns of the egg table
EX, EY, EANG, EA, EB, EFREE, EHOST, EU, EV, EAGE, ESEED, ESLOT, ELAY, EROT, EFADE, ELIVE = range(16)

EGG_HALF_LEN = 0.0262    # of the adult body length
EGG_HALF_WID = 0.0158
DEVELOP_S = 460.0        # fertilisation to hatching, seconds of simulated time

STAGES = ((0.30, "L1"), (0.42, "L2"), (0.56, "L3"), (0.80, "L4"), (9.0, "adult"))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Colony:
    """All worms and eggs of one plate, stored as flat arrays for numba."""

    def __init__(self, sim, rng: np.random.Generator, n_adults: int, n_larvae: int, n_eggs: int, well=None):
        self.sim = sim
        self.rng = rng
        self.W = np.zeros((MAX_WORMS, B.N_COLS))
        self.KAP = np.zeros((MAX_WORMS, B.N_NODES))
        self.X = np.zeros((MAX_WORMS, B.N_NODES))
        self.Y = np.zeros((MAX_WORMS, B.N_NODES))
        self.RN = np.zeros((MAX_WORMS, B.N_NODES))
        self.tape = np.zeros((MAX_WORMS, B.TAPE_LEN), np.float32)
        self.alive = np.zeros(MAX_WORMS, bool)
        self.scale = np.zeros(MAX_WORMS)          # body length / adult length
        self.plump = np.zeros(MAX_WORMS)
        self.depth = np.zeros(MAX_WORMS)          # 0 on the surface, 1 burrowed out of sight
        self.eggs = np.zeros((MAX_EGGS, 16))
        self.brain: list[dict | None] = [None] * MAX_WORMS
        self.uid = np.zeros(MAX_WORMS, int)                  # never reused, unlike the slots
        self._born = 0
        self.time = 0.0
        self.wall = np.zeros(6)
        self.wall_margin = 6.0
        self.set_wall(well)
        self._target = (n_adults, n_larvae, n_eggs)
        self._populate(n_adults, n_larvae, n_eggs)

    # ── geometry of the arena ────────────────────────────────────────────

    def set_wall(self, wb) -> None:
        """Rigid wall: the well of a plate, else the edge of the simulated agar."""
        s = self.sim
        if wb is None:
            hx, hy = s.width / 2.0, s.height / 2.0
            self.wall[:] = (hx, hy, hx, hy, min(hx, hy) * 0.2, 0.0)
            self.wall_margin = 6.0
        else:
            round_well = bool(wb.circular) and abs(wb.half_x - wb.half_y) < 1e-6
            cr = min(wb.half_x, wb.half_y) * 0.98 if wb.circular else max(1.0, wb.corner_radius)
            self.wall[:] = (wb.center_x, wb.center_y, wb.half_x, wb.half_y, cr, float(round_well))
            self.wall_margin = max(12.0, 0.6 * s.worm_width)

    # ── creation ─────────────────────────────────────────────────────────

    @property
    def active(self) -> np.ndarray:
        return np.flatnonzero(self.alive)

    def _new_worm(self, scale: float, x: float, y: float, heading: float, slot: int | None = None) -> int:
        """Add a worm in mid-crawl, nose at (x, y), moving towards ``heading``."""
        m = int(np.flatnonzero(~self.alive)[0]) if slot is None else slot
        s, rng = self.sim, self.rng
        w = self.W[m]
        w[:] = 0.0
        self.KAP[m] = 0.0
        self.alive[m] = True
        self._born += 1
        self.uid[m] = self._born
        self.scale[m] = scale
        self.depth[m] = 0.0
        w[B.SEED] = rng.uniform(0.0, 50.0)
        w[B.VENTRAL] = 1.0 if rng.random() < 0.5 else -1.0
        w[B.SHORT] = w[B.SHORT_T] = w[B.STIFF] = w[B.STIFF_T] = 1.0
        w[B.LAM] = (s.wavelength / max(s.worm_length, 1.0)) * rng.uniform(0.92, 1.10)
        w[B.PHI] = rng.uniform(0, 2 * math.pi)
        w[B.TIME] = self.time
        w[B.OM_Q0] = -99.0
        w[B.Q] = 5.0
        self._set_size(m)
        w[B.AMP] = w[B.AMP_T] = self._amp(m)
        w[B.PUMP_RATE] = 1.6
        w[B.FORAGE] = 0.8
        # history: the wave this worm has already crawled
        i = np.arange(B.TAPE_LEN)
        i1 = int(w[B.Q] * B.TAPE_RES)
        back = (i1 - i) / B.TAPE_RES
        self.tape[m] = w[B.AMP] * np.sin(w[B.PHI] - 2 * math.pi * back / w[B.LAM])
        w[B.HVAL] = w[B.AMP] * math.sin(w[B.PHI])
        self._pose_from_tape(m, x, y, heading)
        self.brain[m] = dict(
            state="roam", until=self.time + rng.uniform(4, 14), drift=rng.uniform(-0.6, 0.6),
            drift_until=self.time + rng.uniform(3, 9), next_rev=self.time + rng.uniform(5, 26),
            roamer=False, omega_next=False, pboc=self.time + rng.uniform(3, 40), pboc_t=-1.0,
            next_lay=self.time + rng.uniform(4, 45), laying=-1, ov=[0.0, 0.0], ov_on=[False, False],
            next_ov=self.time + rng.uniform(2, 30), born=self.time - rng.uniform(20, 400 if scale > 0.8 else 120),
            growth=rng.uniform(0.85, 1.15), bump=0.0, burrow=False,
            life=rng.uniform(700, 1300), speed=rng.uniform(0.9, 1.1), hatch=0.0, stays=rng.random() < 0.35,
        )
        return m

    def _set_size(self, m: int) -> None:
        s, k = self.sim, self.scale[m]
        self.W[m, B.LEN] = s.worm_length * k
        self.W[m, B.RAD] = 0.5 * s.worm_width * k ** 1.08      # larvae are more slender
        self.plump[m] = min(1.0, max(0.0, (k - 0.80) / 0.15))

    def _amp(self, m: int) -> float:
        """Peak curvature x length for the present gait (levamisole etc. reduce it)."""
        s = self.sim
        ang = min(1.05, max(0.0, s.wave_amplitude) / max(s.wavelength, 1.0) * 3.35)
        return ang * 2 * math.pi / max(self.W[m, B.LAM], 0.2)

    def _pose_from_tape(self, m: int, x: float, y: float, heading: float) -> None:
        w = self.W[m]
        n = B.N_NODES
        for j in range(1, n - 1):
            u = j / (n - 1)
            self.KAP[m, j] = B._tape_read(self.tape[m], w[B.Q], w[B.HVAL], w[B.Q] - u) * (1.05 - 0.11 * u)
        # turn the pose so that the chord over one wave points along ``heading``
        th = np.cumsum(self.KAP[m, 1:n - 1]) / (n - 1)
        k = max(4, int(min(1.0, w[B.LAM]) * (n - 1)) - 1)
        w[B.TH0] = heading - math.atan2(np.sin(th[:k]).mean(), np.cos(th[:k]).mean())
        self.X[m, 0], self.Y[m, 0] = x, y
        B.place_body(w, self.KAP[m], self.X[m], self.Y[m])
        B.refresh_radii(np.array([m]), self.W, self.RN, self.plump)

    def past_path(self, m: int, lengths: float) -> tuple[np.ndarray, np.ndarray]:
        """Where worm ``m`` came from: its own wave continued behind the tail."""
        w, n = self.W[m], B.N_NODES
        u = 1.0 + np.arange(int(lengths * (n - 1))) / (n - 1)
        i = np.floor((w[B.Q] - u) * B.TAPE_RES).astype(int) % B.TAPE_LEN
        bend = 0.94 * self.tape[m][i] + 0.9 * (u - 1.0) * np.sin(1.7 * u + w[B.SEED])
        x, y = self.X[m], self.Y[m]
        th = math.atan2(y[-2] - y[-1], x[-2] - x[-1]) + np.cumsum(bend) / (n - 1)
        ds = w[B.LEN] / (n - 1)
        px, py = x[-1] - np.cumsum(np.cos(th)) * ds, y[-1] - np.cumsum(np.sin(th)) * ds
        inside = [B.wall_sdf(a, b, self.wall)[0] < -(self.wall_margin + w[B.RAD]) for a, b in zip(px, py)]
        end = len(px) if all(inside) else inside.index(False)
        return px[:end], py[:end]

    def _free_spot(self, m: int, gap: float) -> bool:
        """True if worm ``m`` touches neither others nor the wall."""
        for x, y, r in zip(self.X[m, ::3], self.Y[m, ::3], self.RN[m, ::3]):
            if B.wall_sdf(x, y, self.wall)[0] > -(self.wall_margin + r + 12.0):
                return False
            for o in self.active:
                if o != m and np.min(np.hypot(self.X[o] - x, self.Y[o] - y) - self.RN[o]) < r + gap:
                    return False
        return True

    def _populate(self, n_adults: int, n_larvae: int, n_eggs: int) -> None:
        s, rng = self.sim, self.rng
        cx, cy = s.width / 2.0, s.height / 2.0
        span = min(s.width, s.height, 2048) / 2.0 - 40.0
        self._new_worm(1.0, cx, cy, rng.uniform(0, 2 * math.pi), slot=0)
        lead = self.brain[0]
        lead.update(roamer=True, next_rev=rng.uniform(21, 34), next_lay=rng.uniform(17, 24), drift=0.1)
        hx, hy = math.cos(self.heading(0)), math.sin(self.heading(0))
        todo = [(rng.uniform(0.93, 1.06), "a") for _ in range(n_adults - 1)]
        todo += [(k, "l") for k in np.resize([0.62, 0.24, 0.40, 0.19, 0.72, 0.30, 0.22, 0.50], n_larvae)]
        near = 0
        for scale, kind in todo:
            for trial in range(60):
                # a second adult and two larvae start in the first field of view
                close = (kind == "a" and near == 0) or (kind == "l" and near < 4)
                if close and trial < 40:
                    r = rng.uniform(90, 235)
                    a = rng.uniform(0, 2 * math.pi)
                    x, y = cx + r * math.cos(a) - 40 * hx, cy + r * math.sin(a) - 40 * hy
                else:
                    x, y = cx + rng.uniform(-span, span), cy + rng.uniform(-span, span)
                m = self._new_worm(float(scale), x, y, rng.uniform(0, 2 * math.pi))
                along = (self.X[m] - cx) * hx + (self.Y[m] - cy) * hy
                across = np.abs((self.Y[m] - cy) * hx - (self.X[m] - cx) * hy)
                in_road = np.any((along > 0) & (along < 460) & (across < 75))   # the lead worm starts unhindered
                if self._free_spot(m, 7.0) and not in_road:
                    near += int(close)
                    break
                self.alive[m] = False
        for m in self.active:
            if self.scale[m] > 0.8:
                self._fill_uterus(m)
        # clutches lie where a mother rested; ages spread so that some hatch soon
        n_clutch = max(1, round(n_eggs / 5))
        spots = [(cx - 95 * hx - 70 * hy, cy - 95 * hy + 70 * hx)]
        spots += [(cx + rng.uniform(-span, span) * .8, cy + rng.uniform(-span, span) * .8) for _ in range(n_clutch)]
        for i in range(n_eggs):
            k = 0 if i < max(4, n_eggs // 4) else 1 + i % n_clutch
            for _ in range(80):
                x = spots[k][0] + rng.normal(0, 17)
                y = spots[k][1] + rng.normal(0, 17)
                if self._egg_fits(x, y):
                    e = self._new_egg(rng.uniform(AGE_LAID, 0.97))
                    self.eggs[e, [EX, EY, EANG]] = x, y, rng.uniform(0, math.pi)
                    self.eggs[e, EFREE], self.eggs[e, EHOST] = 1.0, -1.0
                    if i == 0:
                        self.eggs[e, EAGE] = 1.0 - rng.uniform(11, 19) / DEVELOP_S
                    elif i == 1:
                        self.eggs[e, EAGE] = 1.0 - rng.uniform(36, 55) / DEVELOP_S
                    break

    def _egg_fits(self, x: float, y: float) -> bool:
        if B.wall_sdf(x, y, self.wall)[0] > -(self.wall_margin + 12):
            return False
        for o in self.active:
            if np.min(np.hypot(self.X[o] - x, self.Y[o] - y) - self.RN[o]) < 7.5:
                return False
        free = self.eggs[(self.eggs[:, ELIVE] > 0) & (self.eggs[:, EFREE] > 0)]
        return not len(free) or np.min(np.hypot(free[:, EX] - x, free[:, EY] - y)) > 8.6

    # ── eggs ─────────────────────────────────────────────────────────────

    def _new_egg(self, age: float) -> int:
        free = np.flatnonzero(self.eggs[:, ELIVE] == 0)
        if not len(free):
            return -1
        e, L, rng = int(free[0]), self.sim.worm_length, self.rng
        self.eggs[e] = 0.0
        self.eggs[e, EA] = L * EGG_HALF_LEN * rng.uniform(0.94, 1.07)
        self.eggs[e, EB] = L * EGG_HALF_WID * rng.uniform(0.93, 1.06)
        self.eggs[e, EAGE], self.eggs[e, ESEED] = age, rng.uniform(0, 100)
        self.eggs[e, ELIVE] = 1.0
        self.eggs[e, EROT] = rng.uniform(-0.25, 0.25)
        return e

    def _fill_uterus(self, m: int) -> None:
        rng = self.rng
        for side in (0, 1):
            for slot in range(int(rng.integers(2, 4))):
                e = self._new_egg(AGE_LAID * (0.92 - 0.27 * slot) * rng.uniform(0.8, 1.0))
                if e < 0:
                    return
                self.eggs[e, [EHOST, ESLOT]] = m, side * 10 + slot
                self.eggs[e, EU], self.eggs[e, EV] = self._slot_uv(m, side, slot, e)

    def _slot_uv(self, m: int, side: int, slot: int, e: int) -> tuple[float, float]:
        """Place of an egg in the uterus: a loose queue in front of the vulva."""
        wob = math.sin(self.eggs[e, ESEED] * 7.0)
        d = 0.027 + 0.0535 * slot + 0.003 * wob
        return 0.505 + (d if side else -d), 0.17 * wob - 0.10 * self.W[m, B.VENTRAL] * (slot == 0)

    def uterus(self, m: int, side: int | None = None) -> list[int]:
        idx = np.flatnonzero((self.eggs[:, ELIVE] > 0) & (self.eggs[:, EHOST] == m) & (self.eggs[:, EFREE] == 0))
        return [int(e) for e in idx if side is None or int(self.eggs[e, ESLOT]) // 10 == side]

    def body_frame(self, m: int, u: float) -> tuple[float, float, float, float, float]:
        """Point on the midline, unit normal (left of heading) and heading at ``u``."""
        p = u * (B.N_NODES - 1)
        i = min(B.N_NODES - 2, max(0, int(p)))
        f = p - i
        X, Y = self.X[m], self.Y[m]
        x, y = X[i] + (X[i + 1] - X[i]) * f, Y[i] + (Y[i + 1] - Y[i]) * f
        i0, i1 = max(0, i - 1), min(B.N_NODES - 1, i + 2)
        th = math.atan2(Y[i0] - Y[i1], X[i0] - X[i1])
        return x, y, -math.sin(th), math.cos(th), th

    def _step_eggs(self, dt: float) -> None:
        E = self.eggs
        rate = self.sim.development_rate()
        for e in np.flatnonzero(E[:, ELIVE] > 0):
            E[e, EAGE] += dt * rate / DEVELOP_S * (1.0 if E[e, EAGE] < 1.0 else 0.0)
            if E[e, EFREE] == 0:
                m = int(E[e, EHOST])
                E[e, EAGE] = min(E[e, EAGE], 0.40)        # held back until it is laid
                if E[e, ELAY] > 0:
                    self._squeeze_out(e, m, dt)
                else:
                    u, v = self._slot_uv(m, int(E[e, ESLOT]) // 10, int(E[e, ESLOT]) % 10, e)
                    k = 1.0 - math.exp(-dt / 1.6)
                    E[e, EU] += (u - E[e, EU]) * k
                    E[e, EV] += (v - E[e, EV]) * k
                x, y, nx, ny, th = self.body_frame(m, E[e, EU])
                v = E[e, EV] * self.W[m, B.RAD]
                E[e, EX], E[e, EY] = x + nx * v, y + ny * v
                E[e, EANG] = th + E[e, EROT]
            elif E[e, EAGE] >= 1.0 and E[e, EFADE] == 0.0:
                self._hatch(e)
            elif E[e, EFADE] > 0.0:
                E[e, EFADE] += dt                          # the empty shell withers
                if E[e, EFADE] > 150.0:
                    E[e, ELIVE] = 0.0

    def _squeeze_out(self, e: int, m: int, dt: float) -> None:
        """The vulva opens, the egg turns and is pressed out beside the body."""
        E, w = self.eggs, self.W[m]
        E[e, ELAY] += dt / 2.6
        p = min(1.0, E[e, ELAY])
        s = p * p * (3 - 2 * p)
        E[e, EU] += (0.505 - E[e, EU]) * (1 - math.exp(-dt / 0.35))
        out = -w[B.VENTRAL] * (1.0 + (0.92 * E[e, EA] + 0.4) / w[B.RAD])
        E[e, EV] += (out - E[e, EV]) * min(1.0, dt * 6.0 * s * s)
        E[e, EROT] += (1.35 - E[e, EROT]) * (1 - math.exp(-dt / 0.45))
        if p >= 1.0 and abs(E[e, EV] - out) < 0.05:
            E[e, EFREE], E[e, EHOST], E[e, ELAY] = 1.0, -1.0, 0.0
            self.brain[m]["laying"] = -1
            side = int(E[e, ESLOT]) // 10
            for o in self.uterus(m, side):
                if E[o, ESLOT] > E[e, ESLOT]:
                    E[o, ESLOT] -= 1

    def _hatch(self, e: int) -> None:
        """The larva leaves along its own coils: its body *is* the folded embryo."""
        E = self.eggs
        E[e, EFADE] = 1e-6
        if np.count_nonzero(self.alive) >= MAX_WORMS - 1:
            return
        n = B.N_NODES
        xy, _z, rad = folded_body(1.0, self.time, E[e, ESEED], E[e, EA], E[e, EB], n)
        ca, sa = math.cos(E[e, EANG]), math.sin(E[e, EANG])
        x = E[e, EX] + ca * xy[:, 0] - sa * xy[:, 1]
        y = E[e, EY] + sa * xy[:, 0] + ca * xy[:, 1]
        length = float(np.hypot(np.diff(x), np.diff(y)).sum())
        m = self._new_worm(length / self.sim.worm_length, x[0], y[0], 0.0)
        w = self.W[m]
        w[B.RAD], w[B.SEED], w[B.VENTRAL], w[B.SHORT] = rad, E[e, ESEED], 1.0, 1.0      # same animal as in the egg
        th = np.unwrap(np.arctan2(y[:-1] - y[1:], x[:-1] - x[1:]))
        self.KAP[m] = 0.0
        self.KAP[m, 1:n - 1] = np.diff(th) * (n - 1)
        w[B.TH0] = th[0]
        self.X[m], self.Y[m] = x, y
        # curvature already on the tape: the rest of the body follows the head out
        back = (int(w[B.Q] * B.TAPE_RES) - np.arange(B.TAPE_LEN)) / B.TAPE_RES
        u = np.arange(n) / (n - 1)
        k = np.interp(back, u, self.KAP[m] / (1.05 - 0.11 * u), left=self.KAP[m, 1] / 1.05, right=0.0)
        # the kinks of the folded embryo straighten into round bends
        k = cv2.GaussianBlur(k.reshape(1, -1), (0, 0), 0.055 * B.TAPE_RES).ravel()
        self.tape[m] = np.clip(k, -13.0, 13.0)
        w[B.HVAL] = float(self.tape[m][int(w[B.Q] * B.TAPE_RES) % B.TAPE_LEN])
        w[B.OFFS] = w[B.HVAL] - w[B.AMP] * math.sin(w[B.PHI])
        self.brain[m].update(hatch=1.0, born=self.time, next_rev=self.time + 25.0, state="roam", until=self.time + 20)

    # ── behaviour ────────────────────────────────────────────────────────

    def heading(self, m: int) -> float:
        """Direction of travel: chord over about one body wave."""
        k = max(6, min(B.N_NODES - 1, int(self.W[m, B.LAM] * (B.N_NODES - 1))))
        return math.atan2(self.Y[m, 0] - self.Y[m, k], self.X[m, 0] - self.X[m, k])

    def _steer(self, m: int, b: dict) -> float:
        """Slow bias of the head bends = curvature of the path (rad per body length)."""
        s, w = self.sim, self.W[m]
        x, y, head = self.X[m, 0], self.Y[m, 0], self.heading(m)
        if self.time >= b["drift_until"]:
            b["drift"] = self.rng.uniform(-1, 1) * (0.55 if b["roamer"] else 1.5)
            b["drift_until"] = self.time + self.rng.uniform(4, 11)
        turn = b["drift"]                                  # wanted left turn, rad / body length
        target = s._electrode_target_angle()
        if target is not None:
            turn = 2.6 * math.sin(_wrap(target - head) * 0.5)
        sd, nx, ny = B.wall_sdf(x, y, self.wall)
        soft = max(70.0, 0.9 * w[B.LEN]) + self.wall_margin
        near = 1.0 + sd / soft
        if near > 0.0:                                     # follow, then leave the wall
            err = _wrap(math.atan2(-ny, -nx) - head)
            turn += 5.5 * near * (1.0 if err > 0 else -1.0) * min(1.0, abs(err) / 0.8)
        else:                                              # food keeps worms on the lawn
            dx, dy = self.wall[0] - x, self.wall[1] - y
            far = math.hypot(dx, dy) / s.lawn_radius
            if far > (1.25 if b["roamer"] else 0.8) and target is None:
                turn += 1.6 * math.sin(_wrap(math.atan2(dy, dx) - head))
        return -float(np.clip(turn, -5.0, 5.0))            # left turn = negative curvature

    def _decide(self, m: int, dt: float) -> None:
        s, rng, w, b, t = self.sim, self.rng, self.W[m], self.brain[m], self.time
        temp = s._temp_speed_factor()
        vigor = s.speed / max(s._base_speed, 1e-6)         # paralytics take this to zero
        # crawling speed in body lengths / s; small worms are relatively quicker
        base = (s.speed / s.worm_length) * temp * b["speed"] * self.scale[m] ** -0.22
        if b["hatch"] > 0:                                 # squeezing out of the shell
            b["hatch"] = max(0.0, b["hatch"] - dt / 9.0)
            base *= 0.55 + 0.45 * (1 - b["hatch"])
        awake = min(1.0, vigor * temp)

        if b["state"] in ("roam", "dwell"):
            if t >= b["until"] and not b["roamer"]:
                b["state"] = "dwell" if b["state"] == "roam" else "roam"
                b["until"] = t + (rng.uniform(7, 20) if b["state"] == "dwell" else rng.uniform(8, 22))
            slow = b["state"] == "dwell"
            w[B.C_T] = base * (0.34 if slow else 1.0)
            w[B.FORAGE] += ((1.15 if slow else 0.75) * awake - w[B.FORAGE]) * (1 - math.exp(-dt / 0.8))
            w[B.BIAS_T] = self._steer(m, b)
            if w[B.NOSE] > 0.12:
                b["bump"] += dt
            else:
                b["bump"] = max(0.0, b["bump"] - 0.5 * dt)
            bumped = b["bump"] > 0.55 and vigor > 0.2 and rng.random() < 1 - math.exp(-dt * 1.3)
            if w[B.REAR] > 0.15 and not bumped:            # touched from behind: hurry on
                w[B.C_T] = base * 1.25
            if (bumped or t >= b["next_rev"]) and vigor > 0.2 and b["laying"] < 0 and b["hatch"] <= 0:
                b["bump"] = 0.0
                b["state"] = "reverse"
                b["until"] = t + rng.uniform(1.6, 3.6) / max(0.35, temp * vigor)
                b["omega_next"] = rng.random() < (0.55 if bumped else 0.65)
        elif b["state"] == "reverse":
            w[B.C_T] = -1.05 * base
            w[B.FORAGE] += (0.15 * awake - w[B.FORAGE]) * (1 - math.exp(-dt / 0.3))
            if t >= b["until"] or w[B.REAR] > 0.45:
                b["state"] = "turn" if b["omega_next"] else "roam"
                b["until"] = t + (12.0 if b["omega_next"] else rng.uniform(6, 16))
                b["next_rev"] = t + (rng.uniform(24, 50) if b["roamer"] else rng.uniform(14, 40))
                b["armed"] = False
        elif b["state"] == "turn":
            w[B.C_T] = 1.35 * base
            if not b.get("armed") and w[B.C] > 0.01:
                w[B.OM_Q0] = w[B.Q] + 0.01
                w[B.OM_W] = rng.uniform(0.50, 0.66)
                w[B.OM_K] = rng.uniform(3.3, 4.7) * 2.0 / w[B.OM_W] / 1.05
                b["armed"] = True
            w[B.BIAS_T] = 0.0
            done = w[B.OM_W] > 0 and w[B.Q] > w[B.OM_Q0] + w[B.OM_W] + 0.75
            if done or t >= b["until"]:
                b["state"], b["until"] = "roam", t + rng.uniform(8, 20)
                if done:
                    w[B.OM_W] = w[B.OM_K] = 0.0

        # two bodies that keep pressing: one climbs over, as worms do
        stuck = (w[B.NOSE] > 0.5 and b["bump"] > 1.6) or w[B.NOSE] > 1.0
        w[B.CLIMB_T] = 1.0 if stuck or (w[B.CLIMB] > 0.3 and w[B.NOSE] > 0.05) else 0.0

        w[B.AMP_T] = self._amp(m)
        w[B.SHORT_T] = s.body_shortening()
        w[B.STIFF_T] = s.body_tone()
        w[B.TWITCH] = s.body_twitch()
        w[B.PUMP_RATE] = 1.6 * s._pump_drive()
        if self.scale[m] > 0.8:
            self._reproduce(m, b, dt, awake)
        self._defecate(m, b, dt, awake)

    def _defecate(self, m: int, b: dict, dt: float, awake: float) -> None:
        w = self.W[m]
        if b["pboc_t"] < 0:
            if self.time >= b["pboc"] and awake > 0.3 and b["state"] in ("roam", "dwell"):
                b["pboc_t"] = 0.0
            return
        b["pboc_t"] += dt / 3.2
        p = min(1.0, b["pboc_t"])
        w[B.PBOC] = math.sin(math.pi * p ** 0.7) ** 2
        if p >= 1.0:
            w[B.PBOC], b["pboc_t"] = 0.0, -1.0
            b["pboc"] = self.time + self.rng.uniform(38, 55)

    def _reproduce(self, m: int, b: dict, dt: float, awake: float) -> None:
        w, rng, E = self.W[m], self.rng, self.eggs
        if b["laying"] >= 0:
            w[B.C_T] *= 0.12                               # worms slow down to lay
        elif self.time >= b["next_lay"] and b["state"] in ("roam", "dwell"):
            ready = [e for e in self.uterus(m) if E[e, ESLOT] % 10 == 0]
            if ready and awake > 0.25:
                e = max(ready, key=lambda k: E[k, EAGE])
                E[e, ELAY] = 1e-6
                b["laying"] = e
            stim = self.sim.egg_laying_drive()
            crowded = np.count_nonzero(E[:, ELIVE] * E[:, EFREE]) > 1.6 * self._target[2]
            b["next_lay"] = self.time + rng.uniform(26, 60) / stim * (2.5 if crowded else 1.0)
        for side in (0, 1):                                # ovulation refills the uterus
            if b["ov_on"][side]:
                b["ov"][side] += dt / 4.5
                if b["ov"][side] >= 1.0:
                    b["ov"][side], b["ov_on"][side] = 0.0, False
                    e = self._new_egg(0.0)
                    if e >= 0:
                        slot = len(self.uterus(m, side))
                        E[e, [EHOST, ESLOT]] = m, side * 10 + slot
                        E[e, EU], E[e, EV] = (0.655 if side else 0.355), -0.22 * w[B.VENTRAL]
            elif self.time >= b["next_ov"] and awake > 0.25 and len(self.uterus(m, side)) < 3:
                b["ov_on"][side] = True
                b["next_ov"] = self.time + rng.uniform(9, 24)

    def _grow(self, m: int, dt: float) -> None:
        b = self.brain[m]
        k = self.scale[m]
        if k < 1.0:                                        # L1 to adult in about 15 min
            self.scale[m] = min(1.0, k * math.exp(dt * b["growth"] * self.sim.development_rate() / 520.0))
        r = self.W[m, B.RAD]
        self._set_size(m)
        if b["hatch"] > 0:                                 # unfolds to its proper girth
            self.W[m, B.RAD] = r + (self.W[m, B.RAD] - r) * (1 - math.exp(-dt / 4.0))
        if b["burrow"]:
            self.depth[m] += dt / 14.0
            if self.depth[m] >= 1.0:
                for e in self.uterus(m):
                    self.eggs[e, ELIVE] = 0.0
                self.alive[m] = False

    def _thin_out(self) -> None:
        """Keep numbers steady: surplus animals dig into the agar."""
        act = [m for m in self.active if m != 0 and not self.brain[m]["burrow"]]
        big = [m for m in act if self.scale[m] > 0.8]
        small = [m for m in act if self.scale[m] <= 0.8]
        old = [m for m in big if self.time - self.brain[m]["born"] > self.brain[m]["life"]]
        if len(big) + 1 > self._target[0] + 1:
            old = old or [min(big, key=lambda m: self.brain[m]["born"])]
        for m in old[:1]:
            self.brain[m]["burrow"] = True
        if len(small) > self._target[1] + 3:
            # most larvae leave; about a third stay and grow up, so all stages are there
            m = min(small, key=lambda k: (self.brain[k]["stays"], self.brain[k]["born"]))
            self.brain[m]["burrow"] = True

    # ── time ─────────────────────────────────────────────────────────────

    def step(self, dt: float) -> None:
        """Decisions every <= 0.1 s, mechanics every <= 0.02 s."""
        n_ticks = max(1, math.ceil(dt / 0.1 - 1e-9))
        h = dt / n_ticks
        n_sub = max(1, math.ceil(h / B.H_MAX - 1e-9))
        for _ in range(n_ticks):
            for m in self.active:
                self._decide(m, h)
                self._grow(m, h)
            act = self.active
            B.refresh_radii(act, self.W, self.RN, self.plump)
            B.advance(h, n_sub, act, self.W, self.tape, self.KAP, self.X, self.Y, self.RN,
                      self.wall, self.wall_margin, self.eggs, MAX_EGGS)
            B.separate_eggs(self.eggs, h)
            self.time += h
            self._step_eggs(h)
            self._thin_out()
            self.sim._after_tick(h)

    def teleport(self, m: int, x: float, y: float, heading: float) -> None:
        """Put worm ``m`` somewhere else (tests, well set-up), keeping its wave."""
        self._pose_from_tape(m, x, y, heading)

    def stage_name(self, m: int) -> str:
        return next(name for lim, name in STAGES if self.scale[m] < lim)
