"""What happens in the wells: pipetting order, reaction progress and stirring.

The time course is compressed so that a whole assay plays in under a minute, but the order of events
is the one from the bench: a dispenser adds reagent column by column, so columns start one after the
other; liquid enters as a jet and drags colour into streaks before it is even; an ELISA turns blue,
and yellow only when the stop solution arrives, again column by column.

Everything that decides a reading is a closed formula of time, so readings do not depend on the time
step.  Only the streaks (``Stirring``) are integrated, in fixed small steps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

N_ROWS, N_COLS = 8, 12


@dataclass(frozen=True)
class Protocol:
    """One assay as it is run on the deck of the reader."""

    plate: str                       # 'clear', 'black' or 'white'
    volumes: tuple                   # µl in the well before, and after each dispensing pass
    passes: tuple                    # (start of the pass, time per column) in seconds
    tau: float                       # reaction time constant after the (first) dispensing
    order: float                     # >1: the colour starts slowly
    refraction: float = 1.34         # of the liquid
    climb: float = 1.15              # how high the meniscus climbs the wall (mm)
    before: tuple = (0.0, 0.0, 0.0)  # absorbance (R, G, B per OD) of what is there first
    before_od: float = 0.0
    product: tuple = (0.0, 0.0, 0.0)  # absorbance (R, G, B per OD at the reading wavelength)
    glow: tuple = (0.0, 0.0, 0.0)    # emission colour of glowing assays
    note: str = ""                   # what people write on such a plate


PROTOCOLS: dict[str, Protocol] = {
    # Cells have turned MTT into purple crystals; DMSO dissolves them into streaks.
    "viability": Protocol(
        "clear", (42.0, 205.0), ((3.0, 0.72),), 5.0, 1.35, 1.44, 1.35,
        before=(0.06, 0.34, 1.0), before_od=0.20, product=(0.36, 1.0, 0.33), note="MTT",
    ),
    # TMB turns blue with HRP; acid stops it and turns it yellow.
    "elisa": Protocol(
        "clear", (4.0, 100.0, 165.0), ((3.0, 0.5), (28.0, 0.5)), 14.0, 1.1, 1.34, 1.0,
        before=(1.0, 0.40, 0.16), before_od=0.0, product=(0.02, 0.125, 0.86), note="TNFa",
    ),
    # Brown dye reagent on a small drop of protein: blue as it binds.
    "bradford": Protocol(
        "clear", (14.0, 240.0), ((3.0, 0.72),), 3.4, 1.2, 1.34, 0.95,
        before=(0.36, 0.78, 1.30), before_od=0.50, product=(1.0, 0.52, 0.13), note="Bradford",
    ),
    "kinase": Protocol(
        "black", (50.0, 110.0), ((3.0, 0.72),), 11.0, 1.15, 1.34, 1.1,
        glow=(0.30, 1.0, 0.16), note="PKA",
    ),
    "fluorescence": Protocol(
        "white", (95.0, 190.0), ((3.0, 0.72),), 4.5, 1.2, 1.34, 1.0,
        glow=(0.74, 1.0, 0.14), note="CTG",
    ),
}
# Colours that render_plate_image() can also be asked for
PROTOCOLS["emerald"] = Protocol(
    "clear", (50.0, 200.0), ((3.0, 0.72),), 6.0, 1.2, product=(0.95, 0.20, 0.55), note="ABTS")
PROTOCOLS["cyan"] = Protocol(
    "clear", (50.0, 200.0), ((3.0, 0.72),), 6.0, 1.2, product=(1.0, 0.32, 0.12), note="TMB")
PROTOCOLS["luminescence"] = PROTOCOLS["fluorescence"]
PROTOCOLS["black"] = PROTOCOLS["kinase"]

BLUE_READS_AS = 0.30   # blue TMB absorbs about a third at 450 nm of what it does after the acid
FINISHED = 1.0e5       # protocol time of a plate that was developed long ago


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class TimeCourse:
    """Progress of every well as a function of protocol time (seconds)."""

    def __init__(self, protocol: Protocol, seed: int):
        rng = np.random.default_rng(seed + 850)
        self.protocol = protocol
        # eight tips never touch down at exactly the same moment, and no two wells react alike
        self._late = rng.uniform(0.0, 0.10, (N_ROWS, N_COLS))
        self._speed = rng.uniform(0.92, 1.09, (N_ROWS, N_COLS))

    def since(self, t: float, k: int = 0) -> np.ndarray:
        """Seconds since dispensing pass ``k`` reached each well (negative: not yet)."""
        start, per_column = self.protocol.passes[k]
        return t - start - per_column * np.arange(N_COLS)[None, :] - self._late

    def level(self, t: float) -> np.ndarray:
        """Filling state: 0 before the first pass, 1 after it, 2 after the second."""
        out = np.zeros((N_ROWS, N_COLS))
        for k in range(len(self.protocol.passes)):
            out += smooth(self.since(t, k) / 0.42)
        return out

    def reaction(self, t: float) -> np.ndarray:
        """Dye formed so far, as a fraction of the dye at the end."""
        p = self.protocol
        age = np.maximum(self.since(t), 0.0)
        if len(p.passes) == 1:
            return 1.0 - np.exp(-((age * self._speed / p.tau) ** p.order))
        # with a stop solution: grows until the acid arrives and is frozen within a moment
        gap = p.passes[1][0] - p.passes[0][0]
        age = age - 0.5 * np.logaddexp(0.0, np.clip((age - gap - 0.6) / 0.5, -60.0, 1e6))
        top = gap + 0.6

        def grow(a):
            return 1.0 - np.exp(-((np.maximum(a, 0.0) * self._speed / p.tau) ** p.order))

        return np.minimum(grow(age) / grow(top), 1.0)

    def stopped(self, t: float) -> np.ndarray:
        """Fraction of the dye that the acid has turned yellow (1 for assays without a stop)."""
        if len(self.protocol.passes) < 2:
            return np.ones((N_ROWS, N_COLS))
        age = np.maximum(self.since(t, 1), 0.0)
        return 1.0 - np.exp(-((age / 1.5) ** 1.5))

    def signal(self, t: float) -> np.ndarray:
        """Reading at the primary wavelength relative to the finished plate (0 to 1)."""
        q = self.stopped(t)
        return self.reaction(t) * (q + BLUE_READS_AS * (1.0 - q))

    def dispenser_x(self, t: float) -> float | None:
        """Position of the dispensing head along the plate in mm (None: parked out of sight)."""
        away = 150.0
        for start, per in self.protocol.passes:
            s = t - start + 0.12
            total = per * N_COLS
            if s < -1.3 or s > total + 1.5:
                continue
            if s < 0.0:
                return -49.5 - (away - 49.5) * float(smooth(-s / 1.3))
            if s >= total:
                return 49.5 + (away - 49.5) * float(smooth((s - total) / 1.5))
            c = min(int(s / per), N_COLS - 1)
            f = s / per - c
            step = float(smooth((f - 0.45) / 0.55)) if c < N_COLS - 1 else 0.0
            return -49.5 + 9.0 * (c + step)
        return None


# ── Streaks ──────────────────────────────────────────────────────────────────

GRID = 28
HALF = 3.6                       # the grid spans +-HALF mm around the well centre
CELL = 2.0 * HALF / GRID
SUBSTEP = 0.05                   # s


@njit(cache=True, nogil=True, fastmath=True)
def _stir(m, tmp, chem, blob, rate_chem, rate_blob, jet_age, par, t, dt):
    """Carry the dye pattern with the flow in every well.

    ``m`` is the concentration relative to the well average.  The flow is a decaying vortex pair
    driven by the jet plus weak convection that never stops (evaporation cools the surface); its
    axis wanders, which is what stretches a blob into ever finer streaks.
    """
    r_in = 3.35
    for w in range(m.shape[0]):
        p = par[w]
        tk = t
        age = jet_age[w]
        jet = 5.0 * np.exp(-age / 3.2) * min(1.0, age / 0.25) if age > 0.0 else 0.0
        a = jet * p[0] + 0.16 * p[1]
        b = jet * p[2] + 0.13
        c = 0.5 * jet * p[3] + 0.10
        f1 = p[4] + 0.31 * p[1] * tk + 0.9 * np.sin(0.43 * tk + p[5])
        f2 = p[5] - 0.23 * tk + 1.1 * np.sin(0.57 * tk + p[4])
        c1, s1 = np.cos(f1), np.sin(f1)
        c2, s2 = np.cos(2 * f2), np.sin(2 * f2)
        rc = rate_chem[w]
        rb = rate_blob[w]
        total = 0.0
        cells = 0
        for i in range(GRID):
            y = (i + 0.5) * CELL - HALF
            for j in range(GRID):
                x = (j + 0.5) * CELL - HALF
                u2 = (x * x + y * y) / (r_in * r_in)
                if u2 > 1.25:
                    tmp[i, j] = 1.0
                    continue
                g = max(0.0, 1.0 - u2)
                # stream functions: spin g^2, pair g^2 (c1 x + s1 y), four-cell g^2 (...)
                dg = -4.0 * g / (r_in * r_in)
                pair = c1 * x + s1 * y
                quad = (c2 * (x * x - y * y) + 2 * s2 * x * y) / r_in
                psi = a * r_in * 0.25 + b * pair + c * quad
                px = dg * x * psi + g * g * (b * c1 + c * (2 * c2 * x + 2 * s2 * y) / r_in)
                py = dg * y * psi + g * g * (b * s1 + c * (-2 * c2 * y + 2 * s2 * x) / r_in)
                fx = (x - py * dt + HALF) / CELL - 0.5
                fy = (y + px * dt + HALF) / CELL - 0.5
                fx = min(max(fx, 0.0), GRID - 1.001)
                fy = min(max(fy, 0.0), GRID - 1.001)
                i0 = int(fy)
                j0 = int(fx)
                fy -= i0
                fx -= j0
                v = (m[w, i0, j0] * (1 - fx) + m[w, i0, j0 + 1] * fx) * (1 - fy) + (
                    m[w, i0 + 1, j0] * (1 - fx) + m[w, i0 + 1, j0 + 1] * fx
                ) * fy
                v += dt * (rc * (chem[w, i, j] - v) + rb * (blob[w, i, j] - v))
                # sinking cool threads keep a trace of unevenness alive
                v += dt * 0.03 * np.sin(1.1 * pair + 0.5 * quad + p[4]) - dt * 0.25 * (v - 1.0)
                if v < 0.02:
                    v = 0.02
                tmp[i, j] = v
                if u2 < 1.0:
                    total += v
                    cells += 1
        scale = cells / total
        for i in range(GRID):
            for j in range(GRID):
                m[w, i, j] = tmp[i, j] * scale


@dataclass
class Stirring:
    """Dye streaks of all wells, advanced in fixed steps so the time step does not matter."""

    course: TimeCourse
    seed: int
    crystals: np.ndarray | None = None    # where dye dissolves from (96, GRID, GRID), mean 1
    t: float = 0.0
    pattern: np.ndarray = field(init=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed + 860)
        n = N_ROWS * N_COLS
        self.pattern = np.ones((n, GRID, GRID), np.float32)
        self._tmp = np.ones((GRID, GRID), np.float32)
        c = (np.arange(GRID) + 0.5) * CELL - HALF
        x, y = np.meshgrid(c, c)
        inside = x * x + y * y < 3.35**2
        # The tip points at the wall, always at about the same place in every well.
        side = rng.uniform(0, 2 * np.pi)
        ang = side + rng.normal(0, 0.35, n)
        dist = rng.uniform(1.0, 2.1, n)
        bx, by = dist * np.cos(ang), dist * np.sin(ang)
        d2 = (x[None] - bx[:, None, None]) ** 2 + (y[None] - by[:, None, None]) ** 2
        blob = np.exp(-d2 / (2 * 0.75**2)) + 0.04
        self._blob = self._mean_one(blob, inside)
        if self.crystals is not None:
            chem = self.crystals**2 + 0.02
        else:
            # enzyme sits on the walls and unevenly on the floor
            u2 = (x * x + y * y) / 3.35**2
            f1, f2 = rng.uniform(0, 6.28, (2, n, 1, 1))
            chem = 0.5 + 1.1 * u2[None] ** 2 + 0.35 * np.sin(1.3 * x[None] + f1) * np.sin(
                1.5 * y[None] + f2)
        self._chem = self._mean_one(np.maximum(chem, 0.0), inside)
        self._par = np.column_stack([
            rng.choice([-1.0, 1.0], n) * rng.uniform(0.5, 1.2, n), rng.uniform(0.6, 1.4, n) *
            rng.choice([-1.0, 1.0], n), rng.uniform(0.6, 1.2, n), rng.uniform(-1, 1, n),
            ang + rng.normal(0, 0.3, n), rng.uniform(0, 6.28, n),
        ]).astype(np.float64)

    @staticmethod
    def _mean_one(a, inside):
        a = a / a[:, inside].mean(axis=1)[:, None, None]
        return a.astype(np.float32)

    def _rates(self, t: float):
        """How fast fresh dye (or acid) is added relative to what is already there."""
        now, soon = self.course.reaction(t), self.course.reaction(t + 0.05)
        chem = np.clip((soon - now) / 0.05 / (now + 0.02), 0.0, 4.0)
        blob = np.zeros_like(chem)
        age = self.course.since(t)
        if len(self.course.protocol.passes) > 1:
            acid = self.course.since(t, 1)
            blob = np.where((acid > 0) & (acid < 0.7), 4.0, 0.0)
            chem = np.where(acid > 0, 0.0, chem)
            age = np.where(acid > 0, acid, age)
        return chem.ravel(), blob.ravel(), age.ravel()

    def advance_to(self, target: float):
        """Move on to protocol time ``target`` in whole steps."""
        # Streaks are forgotten within seconds: after a long jump only the last part matters.
        if target - self.t > 25.0:
            self.t = SUBSTEP * np.floor((target - 25.0) / SUBSTEP)
        while self.t + SUBSTEP <= target + 1e-6:
            chem, blob, age = self._rates(self.t)
            _stir(self.pattern, self._tmp, self._chem, self._blob, chem, blob, age, self._par,
                  self.t % 5000.0, SUBSTEP)
            self.t += SUBSTEP
