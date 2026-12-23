"""Living budding-yeast micro-colonies: growth, budding, contact mechanics, organelles.

One row per cell, two *lobes* per row: lobe 0 is the cell body, lobe 1 its bud
(radius 0 while there is none). Both lobes carry the same set of attributes
(position, orientation, axes, vacuole, nucleus, granules, texture), so division
only moves lobe 1 of the mother to lobe 0 of a new row. Nothing that is drawn
changes at that moment, which is why a birth can never "pop".

The three ideas behind the motion:

* Yeast does not crawl. Cells only move because something pushes them: a growing
  bud, a neighbour, the medium stream. Contacts are solved as overdamped
  position corrections between 3D ellipsoids resting on glass, so a crowded
  colony first compresses a little, then rearranges, then buckles out of plane.
* The mother-bud neck is a hinge: a bud that grows into a neighbour turns its
  mother and shoves the neighbour, and gives way itself.
* Organelles drift with smooth, correlated random velocities. The vacuole is a
  cluster of lobes that swell, shrink, merge and split; dense polyphosphate
  grains tumble inside it; the nucleus waits at the neck and is pulled through it.

Lengths are micrometres. Time is in simulation units (about one wall-clock second
in live mode); every rate is scaled by the internal substep, so the behaviour does
not depend on how finely the caller slices time.
"""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np
from numba import njit

NV = 3    # vacuole lobes per cell lobe
NG = 11   # granules per cell lobe; the last NP of them live inside the vacuole
NP = 3
NS = 14   # remembered bud scars

G1, S_BUD, G2_BUD, M_BUD = 0, 1, 2, 3

H_MAX = 0.10          # internal substep
SLOW = 2              # organelles and detachment are updated every SLOW substeps
CELL = 8.0            # neighbour grid spacing
BIRTH_SCAR = 0.45     # chitin of the birth scar relative to a bud scar
NECK = 0.55           # neck half width before the septum closes
FLY_TOP = 46.0        # height above the glass at which a floating cell is out of sight

# name -> (shape per cell, dtype)
FIELDS = {
    "pos": ((2, 3), np.float64),     # centre; z = height above the glass
    "th": ((2,), np.float64),        # in-plane direction of the long axis
    "r": ((2,), np.float64),         # mean in-plane radius
    "q": ((2,), np.float64),         # long / short axis
    "shape": ((2, 5), np.float64),   # egg taper, 2 surface harmonics (amp, phase)
    "bang": ((), np.float64),        # bud direction in the mother frame
    "bel": ((), np.float64),         # ... and its elevation out of the plane
    "prog": ((), np.float64),        # bud growth 0..1
    "rend": ((), np.float64),        # bud radius at division
    "rt": ((), np.float64),          # radius this cell grows towards
    "phase": ((), np.int64),
    "timer": ((), np.float64),       # remaining time in the current phase
    "gfp": ((), np.float64),
    "dens": ((), np.float64),        # relative dry mass (refractive index) of the cytoplasm
    "dead": ((), np.bool_),
    "dying": ((), np.float64),       # 0 alive .. 1 dead cell / ghost
    "heat": ((), np.float64),
    "tough": ((), np.float64),
    "arrest": ((), np.float64),
    "shmoo": ((), np.float64),       # mating projection under alpha factor
    "vac": ((2, NV, 4), np.float64),
    "vvel": ((2, NV, 3), np.float64),
    "vmix": ((2, NV), np.float64),   # random walk that shares the volume between lobes
    "vf": ((2,), np.float64),        # vacuole radius / cell radius
    "vft": ((2,), np.float64),
    "nuc": ((2, 4), np.float64),
    "nvel": ((2, 3), np.float64),
    "gra": ((2, NG, 4), np.float64),
    "gvel": ((2, NG, 3), np.float64),
    "scar": ((NS, 4), np.float64),   # unit direction in the cell frame, chitin amount
    "nscar": ((), np.int64),
    "birth": ((4,), np.float64),
    "plug": ((), np.float64),        # what is left of the last septum on the fresh scar
    "wall": ((2,), np.float64),      # how mature (thick, chitin-rich) the cell wall is
    "tex": ((2, 2), np.float64),
    "bond": ((), np.int64),          # sister still glued on through the old septum
    "bonds": ((), np.float64),
    "fly": ((), np.int64),           # 0 on the glass, 1 carried off, 2 settling again
    "fvel": ((3,), np.float64),
    "ftop": ((), np.float64),
    "wob": ((4,), np.float64),       # slow rocking velocities: x, y, turn, roll
    "press": ((), np.float64),       # how hard the neighbours squeeze (low-passed)
    "touch": ((), np.float64),
    "crowd": ((), np.float64),
    "gone": ((), np.bool_),
}
State = namedtuple("State", list(FIELDS))


def new_state(cap: int) -> State:
    return State(*[np.zeros((cap, *shp), dtype=dt) for shp, dt in FIELDS.values()])


def grow_state(S: State, cap: int) -> State:
    out = new_state(cap)
    for a, b in zip(S, out):
        b[: len(a)] = a
    return out


# ── small helpers ────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def _u(rng):
    """Uniform random number in [0, 1) (xorshift64*, state owned by the simulation)."""
    x = rng[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    rng[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, nogil=True, error_model="numpy")
def _n(rng):
    """Cheap zero-mean unit-variance variate; only ever used to drive smooth processes."""
    return (_u(rng) + _u(rng) - 1.0) * 2.449489742783178


@njit(cache=True, nogil=True, error_model="numpy")
def _ss(a, b, x):
    t = (x - a) / (b - a)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True, error_model="numpy")
def _wrap(a):
    return a - 2.0 * math.pi * math.floor((a + math.pi) / (2.0 * math.pi))


@njit(cache=True, nogil=True, error_model="numpy")
def bud_growth(p):
    """Bud radius relative to its final radius: a pimple that swells fast, then slows."""
    p = 0.0 if p < 0.0 else p
    c = p if p < 1.0 else 1.0
    return 1.35 * c / (c + 0.35) + 0.10 * (1.0 - math.exp(-3.0 * (p - c)))


@njit(cache=True, nogil=True, error_model="numpy")
def _axes(S, i, L):
    r = S.r[i, L]
    s = math.sqrt(S.q[i, L])
    a = r * s * (1.0 + (0.16 * S.shmoo[i] if L == 0 else 0.0))
    b = r / s
    return a, b, 0.96 * b


@njit(cache=True, nogil=True, error_model="numpy")
def _polar(a, b, c, u, v, w):
    return 1.0 / math.sqrt((u / a) ** 2 + (v / b) ** 2 + (w / c) ** 2)


@njit(cache=True, nogil=True, error_model="numpy")
def septum(S, i, T):
    """0 = open neck, 1 = closed septum just before the cells separate."""
    if S.phase[i] != M_BUD:
        return 0.0
    return _ss(0.60, 1.0, 1.0 - S.timer[i] / (0.15 * T))


@njit(cache=True, nogil=True, error_model="numpy")
def neck_width(S, i, T):
    a1 = S.r[i, 1] * math.sqrt(S.q[i, 1])
    return min(NECK * (1.0 - 0.70 * septum(S, i, T)), 0.97 * a1)


@njit(cache=True, nogil=True, error_model="numpy")
def _bud_target(S, i, T):
    """Where the hinge wants the bud: (x, y, z, outward world angle, arm length)."""
    a, b, c = _axes(S, i, 0)
    ce, se = math.cos(S.bel[i]), math.sin(S.bel[i])
    cb, sb = math.cos(S.bang[i]), math.sin(S.bang[i])
    r0 = _polar(a, b, c, ce * cb, ce * sb, se)
    a1 = S.r[i, 1] * math.sqrt(S.q[i, 1])
    w = neck_width(S, i, T)
    arm = math.sqrt(max(r0 * r0 - w * w, 0.0)) + math.sqrt(max(a1 * a1 - w * w, 0.0))
    ang = S.th[i, 0] + S.bang[i]
    return (S.pos[i, 0, 0] + arm * ce * math.cos(ang),
            S.pos[i, 0, 1] + arm * ce * math.sin(ang),
            S.pos[i, 0, 2] + arm * se, ang, arm)


# ── cell cycle ───────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def _init_organelles(S, i, L, rng, at_neck):
    """Fresh organelles for lobe L; a new bud gets them at its neck, with zero size."""
    a, b, c = _axes(S, i, L)
    for m in range(NV):
        S.vmix[i, L, m] = 1.1 * _n(rng)
        for k in range(3):
            S.vvel[i, L, m, k] = 0.0
            S.vac[i, L, m, k] = 0.0 if at_neck else 0.35 * _n(rng) * b
        S.vac[i, L, m, 3] = 0.0
    for m in range(NG):
        for k in range(3):
            S.gvel[i, L, m, k] = 0.0
            S.gra[i, L, m, k] = 0.0 if at_neck else 0.45 * _n(rng) * b
        S.gra[i, L, m, 3] = 0.08 + 0.15 * _u(rng) ** 3.0
        if m >= NG - NP:
            S.gra[i, L, m, 3] = 0.15 + 0.12 * _u(rng) if _u(rng) < 0.45 else 0.0
    S.vf[i, L] = 0.0
    S.vft[i, L] = 0.38 + 0.16 * _u(rng)
    for k in range(3):
        S.nvel[i, L, k] = 0.0
    S.tex[i, L, 0] = _u(rng) * 64.0
    S.tex[i, L, 1] = _u(rng) * 64.0


@njit(cache=True, nogil=True, error_model="numpy")
def _random_shape(S, i, L, rng):
    S.shape[i, L, 0] = 0.09 * _n(rng)
    S.shape[i, L, 1] = 0.022 * _u(rng)
    S.shape[i, L, 2] = 6.283 * _u(rng)
    S.shape[i, L, 3] = 0.028 * _u(rng)
    S.shape[i, L, 4] = 6.283 * _u(rng)


@njit(cache=True, nogil=True, error_model="numpy")
def _start_bud(S, i, n, T, rng):
    """Pick a bud site: near a pole, beside (never on) an old scar, preferably into free space."""
    a, b, c = _axes(S, i, 0)
    best, bang, bel = -1e9, 0.0, 0.0
    x0, y0 = S.pos[i, 0, 0], S.pos[i, 0, 1]
    shmoo = S.shmoo[i] > 0.25
    for t in range(14):
        pole = 0.0 if (shmoo or t % 2 == 0) else math.pi
        ang = pole + (0.12 if shmoo else 0.55) * _n(rng)
        el = max(-0.20, min(0.32, 0.14 * _n(rng) + 0.03))
        score = 0.8 * _u(rng)
        ce, se = math.cos(el), math.sin(el)
        ux, uy = ce * math.cos(ang), ce * math.sin(ang)
        for s in range(min(S.nscar[i], NS)):
            d = ux * S.scar[i, s, 0] + uy * S.scar[i, s, 1] + se * S.scar[i, s, 2]
            if d > 0.93:
                score -= 3.0 * (d - 0.93) / 0.07
            elif d > 0.7:
                score += 0.55        # haploid-like axial habit: next to the last scar
        wa = S.th[i, 0] + ang
        reach = a + 1.6
        px, py = x0 + reach * math.cos(wa), y0 + reach * math.sin(wa)
        free = 3.0
        for j in range(n):
            if j == i or S.fly[j] != 0:
                continue
            for M in range(2):
                if S.r[j, M] > 0.0:
                    dx, dy = S.pos[j, M, 0] - px, S.pos[j, M, 1] - py
                    d2 = dx * dx + dy * dy
                    if d2 < 36.0:
                        free = min(free, math.sqrt(d2) - S.r[j, M])
        score += 0.9 * free
        if score > best:
            best, bang, bel = score, ang, el
    S.bang[i], S.bel[i] = _wrap(bang), bel
    S.prog[i] = 0.0
    S.rend[i] = S.r[i, 0] * (0.76 + 0.10 * _u(rng))
    S.q[i, 1] = 1.10 + 0.16 * _u(rng)
    S.r[i, 1] = 0.02
    S.wall[i, 1] = 0.45
    S.th[i, 1] = S.th[i, 0] + S.bang[i]
    S.pos[i, 1, 0], S.pos[i, 1, 1], S.pos[i, 1, 2], _, _ = _bud_target(S, i, T)
    _random_shape(S, i, 1, rng)
    _init_organelles(S, i, 1, rng, True)
    # the chitin ring is laid down at the bud site and later stays behind as the bud scar
    k = S.nscar[i]
    if k >= NS:
        for s in range(NS - 1):
            for m in range(4):
                S.scar[i, s, m] = S.scar[i, s + 1, m]
        k = NS - 1
    ce = math.cos(bel)
    S.scar[i, k, 0] = ce * math.cos(bang)
    S.scar[i, k, 1] = ce * math.sin(bang)
    S.scar[i, k, 2] = math.sin(bel)
    S.scar[i, k, 3] = 0.0
    S.nscar[i] = k + 1


@njit(cache=True, nogil=True, error_model="numpy")
def _divide(S, i, n, T, rng):
    """Hand lobe 1 of cell i to the new cell n, exactly where and how it is."""
    j = n
    for k in range(3):
        S.pos[j, 0, k] = S.pos[i, 1, k]
        S.fvel[j, k] = S.fvel[i, k]
    S.th[j, 0] = S.th[i, 1]
    S.r[j, 0], S.q[j, 0], S.wall[j, 0] = S.r[i, 1], S.q[i, 1], S.wall[i, 1]
    S.shape[j, 0] = S.shape[i, 1]
    S.vac[j, 0], S.vvel[j, 0], S.vmix[j, 0] = S.vac[i, 1], S.vvel[i, 1], S.vmix[i, 1]
    S.vf[j, 0], S.vft[j, 0] = S.vf[i, 1], S.vft[i, 1]
    S.nuc[j, 0], S.nvel[j, 0] = S.nuc[i, 1], S.nvel[i, 1]
    S.gra[j, 0], S.gvel[j, 0] = S.gra[i, 1], S.gvel[i, 1]
    S.tex[j, 0] = S.tex[i, 1]
    S.r[i, 1] = 0.0
    S.r[j, 1] = 0.0
    S.nuc[i, 1, 3] = 0.0
    S.nuc[j, 1, 3] = 0.0
    S.phase[j] = G1
    S.timer[j] = T * max(0.35, 0.62 + 0.10 * _n(rng))
    S.rt[j] = min(3.15, max(2.45, 2.72 + 0.16 * _n(rng)))
    S.gfp[j], S.dens[j] = S.gfp[i], S.dens[i]
    S.tough[j] = 0.7 + 0.7 * _u(rng)
    S.dead[j] = False
    S.gone[j] = False
    S.dying[j] = S.heat[j] = S.arrest[j] = S.shmoo[j] = 0.0
    S.heat[j] = S.heat[i]
    S.nscar[j] = 0
    S.birth[j, 0], S.birth[j, 1], S.birth[j, 2], S.birth[j, 3] = -1.0, 0.0, 0.0, BIRTH_SCAR
    S.fly[j], S.ftop[j] = S.fly[i], S.ftop[i]
    S.press[j], S.touch[j], S.crowd[j] = S.press[i], S.touch[i], S.crowd[i]
    for k in range(4):
        S.wob[j, k] = 0.0
    S.bond[j] = i
    S.bonds[j] = 1.0
    S.prog[i] = S.prog[j] = 0.0
    S.plug[i] = S.plug[j] = 1.0
    S.rt[i] = min(3.45, S.rt[i] + 0.06)     # mothers grow, and their vacuole with them,
    S.vft[i, 0] = min(0.66, S.vft[i, 0] + 0.04)      # a little with every birth


@njit(cache=True, nogil=True, error_model="numpy")
def _cycle(S, i, n, h, gf, hot, drug, thr, T, maxn, food, rng):
    """Advance one cell through growth, budding, division or death. Returns the new n."""
    if S.dead[i]:
        if S.dying[i] < 1.0:             # lysis: turgor is lost, the wall relaxes inwards
            d = min(h / 5.0, 1.0 - S.dying[i])
            S.dying[i] += d
            S.r[i, 0] *= 1.0 - 0.09 * d
            S.r[i, 1] *= 1.0 - 0.09 * d
            S.gfp[i] *= math.exp(-1.7 * d)
        return n
    if hot > 0.0:
        S.heat[i] += h * hot / S.tough[i]
        if S.heat[i] >= 12.0:
            S.dead[i] = True
        return n
    S.heat[i] *= math.exp(-0.05 * h)

    g = gf * food * (1.0 - 0.72 * _ss(0.02, 0.16, S.press[i]))
    if drug == G1 and S.phase[i] == G1:
        S.shmoo[i] += (1.0 - S.shmoo[i]) * (1.0 - math.exp(-h * gf / (0.5 * T)))
    else:
        S.shmoo[i] *= math.exp(-h * gf / (0.9 * T))
    S.r[i, 0] += (S.rt[i] - S.r[i, 0]) * (1.0 - math.exp(-h * g * 2.2 / T))

    S.plug[i] *= math.exp(-h * g * 6.0 / T)
    S.wall[i, 0] += (1.0 + 0.05 * S.nscar[i] - S.wall[i, 0]) * (1.0 - math.exp(-h * g * 1.6 / T))
    if S.phase[i] > G1:
        rate = h * g / (0.55 * T)
        S.prog[i] += rate if S.prog[i] < 1.0 else 0.3 * rate
        S.r[i, 1] = max(S.r[i, 1], S.rend[i] * bud_growth(S.prog[i]))
        k = S.nscar[i] - 1
        S.scar[i, k, 3] += (1.0 - S.scar[i, k, 3]) * (1.0 - math.exp(-h * g * 9.0 / T))

    if S.phase[i] == drug:
        S.arrest[i] += h
        if thr > 0.0 and S.arrest[i] >= thr:
            S.dead[i] = True
        return n

    S.timer[i] -= h * g
    if S.timer[i] > 0.0:
        return n
    if S.phase[i] == G1:
        S.phase[i] = S_BUD
        S.timer[i] += 0.20 * T
        _start_bud(S, i, n, T, rng)
    elif S.phase[i] == S_BUD:
        S.phase[i] = G2_BUD
        S.timer[i] += 0.20 * T
    elif S.phase[i] == G2_BUD:
        S.phase[i] = M_BUD
        S.timer[i] += 0.15 * T
        # the undivided nucleus is drawn as two coincident ones; anaphase pulls them apart
        _nucleus_to_bud_frame(S, i)
    elif n < maxn:
        _divide(S, i, n, T, rng)
        S.phase[i] = G1
        S.timer[i] = T * max(0.18, 0.36 + 0.07 * _n(rng))
        n += 1
    else:
        S.timer[i] = 1e-6                 # no room left: wait with a mature bud
    return n


# ── organelles ───────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def _nucleus_to_bud_frame(S, i):
    t0, t1 = S.th[i, 0], S.th[i, 1]
    c0, s0, c1, s1 = math.cos(t0), math.sin(t0), math.cos(t1), math.sin(t1)
    x = S.pos[i, 0, 0] + S.nuc[i, 0, 0] * c0 - S.nuc[i, 0, 1] * s0 - S.pos[i, 1, 0]
    y = S.pos[i, 0, 1] + S.nuc[i, 0, 0] * s0 + S.nuc[i, 0, 1] * c0 - S.pos[i, 1, 1]
    S.nuc[i, 1, 0] = x * c1 + y * s1
    S.nuc[i, 1, 1] = -x * s1 + y * c1
    S.nuc[i, 1, 2] = S.pos[i, 0, 2] + S.nuc[i, 0, 2] - S.pos[i, 1, 2]
    S.nuc[i, 1, 3] = S.nuc[i, 0, 3]


@njit(cache=True, nogil=True, error_model="numpy")
def _confine(p, rad, a, b, c, k):
    """Push a sphere (x, y, z in p, radius rad) back inside an ellipsoid by fraction k."""
    aa, bb, cc = max(a - rad, 0.05), max(b - rad, 0.05), max(c - rad, 0.05)
    s = math.sqrt((p[0] / aa) ** 2 + (p[1] / bb) ** 2 + (p[2] / cc) ** 2)
    if s > 1.0:
        f = 1.0 + (1.0 / s - 1.0) * k
        p[0] *= f
        p[1] *= f
        p[2] *= f


@njit(cache=True, nogil=True, error_model="numpy")
def _organelles(S, i, h, act, T, rng):
    ev, eg, ep = math.exp(-h / 0.9), math.exp(-h / 0.45), math.exp(-h / 0.30)
    kv, kg = math.sqrt(1.0 - ev * ev), math.sqrt(1.0 - eg * eg)
    kp = math.sqrt(1.0 - ep * ep)
    em = math.exp(-h * act / 9.0)
    km = math.sqrt(1.0 - em * em)
    soft = 1.0 - math.exp(-h / 0.25)
    slur = 1.0 - math.exp(-h / 0.8)
    live = 1.0 - S.dying[i]

    # cells that are not budding roll a little on the glass, which turns scars into view
    if S.phase[i] == G1 and S.fly[i] == 0:
        w = S.wob[i, 3] * h
        cw, sw = math.cos(w), math.sin(w)
        for s in range(S.nscar[i]):
            y, z = S.scar[i, s, 1], S.scar[i, s, 2]
            S.scar[i, s, 1], S.scar[i, s, 2] = y * cw - z * sw, y * sw + z * cw
        for m in range(NV):
            y, z = S.vac[i, 0, m, 1], S.vac[i, 0, m, 2]
            S.vac[i, 0, m, 1], S.vac[i, 0, m, 2] = y * cw - z * sw, y * sw + z * cw
        for m in range(NG):
            y, z = S.gra[i, 0, m, 1], S.gra[i, 0, m, 2]
            S.gra[i, 0, m, 1], S.gra[i, 0, m, 2] = y * cw - z * sw, y * sw + z * cw
        y, z = S.nuc[i, 0, 1], S.nuc[i, 0, 2]
        S.nuc[i, 0, 1], S.nuc[i, 0, 2] = y * cw - z * sw, y * sw + z * cw

    ana = 0.0
    if S.phase[i] == M_BUD:
        ana = _ss(0.08, 0.72, 1.0 - S.timer[i] / (0.15 * T))
    for L in range(2):
        r = S.r[i, L]
        if r < 0.05:
            continue
        a, b, c = _axes(S, i, L)
        ai, bi, ci = a - 0.28, b - 0.28, c - 0.28
        if min(ai, bi, ci) < 0.05:
            ai, bi, ci = max(ai, 0.05), max(bi, 0.05), max(ci, 0.05)

        # ── nucleus: wanders in G1, waits at the neck, is stretched through it in anaphase
        rn = 0.41 * r if L == 0 else 0.41 * max(r, 0.5 * S.r[i, 0])
        if L == 0 or S.phase[i] == M_BUD:
            nu = S.nuc[i, L]
            if L == 0:
                if S.phase[i] == G1:
                    tx, ty, tz = -0.30 * S.vac[i, 0, 0, 0], -0.30 * S.vac[i, 0, 0, 1], 0.0
                    pull = 0.35
                else:
                    f = (0.46 + 0.22 * min(S.prog[i], 1.0)) * (1.0 - ana) - 0.28 * ana
                    tx = f * a * math.cos(S.bang[i])
                    ty = f * b * math.sin(S.bang[i]) if a > 0 else 0.0
                    tz = f * c * math.sin(S.bel[i])
                    pull = 0.9 + 1.5 * ana
                k = 1.0 - math.exp(-h * act * pull)
                nu[0] += (tx - nu[0]) * k
                nu[1] += (ty - nu[1]) * k
                nu[2] += (tz - nu[2]) * k
                rn *= 1.0 - 0.16 * ana
            else:
                if ana <= 0.0:
                    _nucleus_to_bud_frame(S, i)
                else:
                    k = 1.0 - math.exp(-h * act * 6.0 * ana)
                    nu[0] += (0.12 * a - nu[0]) * k
                    nu[1] += (0.0 - nu[1]) * k
                    nu[2] += (0.0 - nu[2]) * k
            if L == 0 or ana > 0.0:
                nu[3] += (rn - nu[3]) * (1.0 - math.exp(-h * act * 1.2))
                for k3 in range(3):
                    S.nvel[i, L, k3] = S.nvel[i, L, k3] * ev + 0.16 * act * kv * _n(rng)
                    nu[k3] += S.nvel[i, L, k3] * h
            if L == 0:
                _confine(nu, nu[3], ai, bi, ci, soft)

        # ── vacuole lobes
        want = S.vft[i, L] * live
        if L == 1:
            want *= _ss(0.25, 0.85, S.prog[i])
        S.vf[i, L] += (want - S.vf[i, L]) * (1.0 - math.exp(-h * max(act, 0.05) * 0.22))
        tot = 0.0
        for m in range(NV):
            S.vmix[i, L, m] = S.vmix[i, L, m] * em + 1.15 * km * _n(rng)
            tot += math.exp(2.4 * S.vmix[i, L, m])
        big, rbig = 0, 0.0
        rv = S.vf[i, L] * r
        for m in range(NV):
            q = rv * (math.exp(2.4 * S.vmix[i, L, m]) / tot) ** (1.0 / 3.0)
            q = S.vac[i, L, m, 3] + (q - S.vac[i, L, m, 3]) * slur   # membranes give way slowly
            S.vac[i, L, m, 3] = q
            if q > rbig:
                big, rbig = m, q
        for m in range(NV):
            p, rm = S.vac[i, L, m], S.vac[i, L, m, 3]
            for k3 in range(3):
                S.vvel[i, L, m, k3] = S.vvel[i, L, m, k3] * ev + 0.30 * act * kv * _n(rng)
                p[k3] += S.vvel[i, L, m, k3] * h
            for o in range(m):                 # lobes stay in touch but do not coincide
                q = S.vac[i, L, o]
                dx, dy, dz = p[0] - q[0], p[1] - q[1], p[2] - q[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                f = (0.86 * (rm + q[3]) - d) / d * soft * 0.22
                wm = q[3] / (rm + q[3] + 1e-9)
                for k3, dd in ((0, dx), (1, dy), (2, dz)):
                    p[k3] += dd * f * wm
                    q[k3] -= dd * f * (1.0 - wm)
            nu = S.nuc[i, L]
            if nu[3] > 0.05 and (L == 0 or ana > 0.5):
                dx, dy, dz = p[0] - nu[0], p[1] - nu[1], p[2] - nu[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                o1 = rm + nu[3] * 0.98 - d
                if o1 > 0.0:
                    f = o1 / d * soft * 0.6
                    p[0] += dx * f
                    p[1] += dy * f
                    p[2] += dz * f * 0.5
            _confine(p, rm, ai, bi, ci, soft)

        # ── granules: lipid droplets / dense bodies in the cytosol, polyP in the vacuole
        vb = S.vac[i, L, big]
        for m in range(NG):
            g = S.gra[i, L, m]
            if g[3] <= 0.0:
                continue
            if m < NG - NP:
                for k3 in range(3):
                    S.gvel[i, L, m, k3] = S.gvel[i, L, m, k3] * eg + 0.62 * act * live * kg * _n(rng)
                    g[k3] += S.gvel[i, L, m, k3] * h
                for o in range(NV):
                    q = S.vac[i, L, o]
                    dx, dy, dz = g[0] - q[0], g[1] - q[1], g[2] - q[2]
                    d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                    o1 = q[3] + 0.10 - d
                    if q[3] > 0.1 and o1 > 0.0:
                        f = o1 / d * soft
                        g[0] += dx * f
                        g[1] += dy * f
                        g[2] += dz * f
                _confine(g, 0.12, ai, bi, ci, soft)
            else:
                for k3 in range(3):
                    S.gvel[i, L, m, k3] = S.gvel[i, L, m, k3] * ep + 1.5 * act * live * kp * _n(rng)
                    g[k3] += S.gvel[i, L, m, k3] * h
                dx, dy, dz = g[0] - vb[0], g[1] - vb[1], g[2] - vb[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                lim = max(rbig - 0.22, 0.02)
                if d > lim:
                    f = (lim / d - 1.0) * soft
                    g[0] += dx * f
                    g[1] += dy * f
                    g[2] += dz * f


# ── mechanics ────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, error_model="numpy")
def _grid(S, n, W, H, head, nxt, gx, gy):
    head[:] = -1
    for i in range(n):
        for L in range(2):
            k = 2 * i + L
            nxt[k] = -1
            if S.r[i, L] <= 0.0:
                continue
            cx = min(gx - 1, max(0, int((S.pos[i, L, 0] + 24.0) / CELL)))
            cy = min(gy - 1, max(0, int((S.pos[i, L, 1] + 24.0) / CELL)))
            nxt[k] = head[cy * gx + cx]
            head[cy * gx + cx] = k


@njit(cache=True, nogil=True, error_model="numpy")
def _contact(S, i, L, j, M, kap):
    """Resolve one touching pair of ellipsoids: shift, turn, and report the squeeze."""
    dx = S.pos[j, M, 0] - S.pos[i, L, 0]
    dy = S.pos[j, M, 1] - S.pos[i, L, 1]
    dz = S.pos[j, M, 2] - S.pos[i, L, 2]
    d2 = dx * dx + dy * dy + dz * dz
    lim = 1.15 * (S.r[i, L] + S.r[j, M]) + 0.4
    if d2 > lim * lim or d2 < 1e-9:
        return 0.0
    d = math.sqrt(d2)
    nx, ny, nz = dx / d, dy / d, dz / d
    a, b, c = _axes(S, i, L)
    e, f, g = _axes(S, j, M)
    ci, si = math.cos(S.th[i, L]), math.sin(S.th[i, L])
    cj, sj = math.cos(S.th[j, M]), math.sin(S.th[j, M])
    ui, vi = nx * ci + ny * si, -nx * si + ny * ci
    uj, vj = nx * cj + ny * sj, -nx * sj + ny * cj
    ri, rj = _polar(a, b, c, ui, vi, nz), _polar(e, f, g, uj, vj, nz)
    ov = ri + rj - d
    if ov < -0.30:
        return 0.0
    if S.fly[i] + S.fly[j] > 0 and ov < 0.0:
        return 0.0
    # surface normals of both ellipsoids at the contact, averaged
    ax, ay, az = ui / (a * a), vi / (b * b), nz / (c * c)
    bx, by, bz = uj / (e * e), vj / (f * f), nz / (g * g)
    la, lb = math.sqrt(ax * ax + ay * ay + az * az), math.sqrt(bx * bx + by * by + bz * bz)
    mx = (ax * ci - ay * si) / la + (bx * cj - by * sj) / lb
    my = (ax * si + ay * ci) / la + (bx * sj + by * cj) / lb
    mz = az / la + bz / lb
    lm = math.sqrt(mx * mx + my * my + mz * mz)
    mx, my, mz = mx / lm, my / lm, mz / lm
    s = ov * kap * (1.0 if ov > 0.0 else 0.10)      # weak stickiness across a small gap
    wi, wj = 1.0 / S.r[i, L], 1.0 / S.r[j, M]
    fi, fj = s * wi / (wi + wj), s * wj / (wi + wj)
    S.pos[i, L, 0] -= mx * fi
    S.pos[i, L, 1] -= my * fi
    S.pos[i, L, 2] -= mz * fi
    S.pos[j, M, 0] += mx * fj
    S.pos[j, M, 1] += my * fj
    S.pos[j, M, 2] += mz * fj
    ti = ri * (nx * my - ny * mx)
    tj = rj * (nx * my - ny * mx)
    S.th[i, L] -= 0.55 * ti * fi / (S.r[i, L] ** 2)
    S.th[j, M] -= 0.55 * tj * fj / (S.r[j, M] ** 2)
    return max(ov, 0.0) if ov > 0.0 else 1e-9


@njit(cache=True, nogil=True, error_model="numpy")
def _near_pairs(S, n, head, nxt, gx, gy, pairs):
    """List all lobe pairs of different cells that could touch during this substep."""
    cnt, cap = 0, len(pairs)
    for i in range(n):
        for L in range(2):
            ri = S.r[i, L]
            if ri <= 0.0:
                continue
            k = 2 * i + L
            x, y, z = S.pos[i, L, 0], S.pos[i, L, 1], S.pos[i, L, 2]
            cx = min(gx - 1, max(0, int((x + 24.0) / CELL)))
            cy = min(gy - 1, max(0, int((y + 24.0) / CELL)))
            for yy in range(max(0, cy - 1), min(gy, cy + 2)):
                for xx in range(max(0, cx - 1), min(gx, cx + 2)):
                    o = head[yy * gx + xx]
                    while o >= 0:
                        j, M = o >> 1, o & 1
                        if o > k and j != i:
                            dx, dy = S.pos[j, M, 0] - x, S.pos[j, M, 1] - y
                            lim = 1.15 * (ri + S.r[j, M]) + 0.6
                            if dx * dx + dy * dy < lim * lim and abs(S.pos[j, M, 2] - z) < lim:
                                if cnt < cap:
                                    pairs[cnt, 0], pairs[cnt, 1] = k, o
                                    cnt += 1
                        o = nxt[o]
    return cnt


@njit(cache=True, nogil=True, error_model="numpy")
def _mechanics(S, n, h, T, W, H, head, nxt, gx, gy, pairs, sq, tc):
    kap = 1.0 - math.exp(-h / 0.10)
    kj = 1.0 - math.exp(-h / 0.04)
    _grid(S, n, W, H, head, nxt, gx, gy)
    sq[:n] = 0.0
    tc[:n] = 0.0
    np_ = _near_pairs(S, n, head, nxt, gx, gy, pairs)
    for it in range(3):
        for p in range(np_):
            k, o = pairs[p, 0], pairs[p, 1]
            i, j = k >> 1, o >> 1
            v = _contact(S, i, k & 1, j, o & 1, kap)
            if it == 0 and v > 0.0:
                sq[i] += v
                sq[j] += v
                tc[i] += 1.0
                tc[j] += 1.0
        # the mother-bud hinge
        for i in range(n):
            if S.r[i, 1] <= 0.0:
                continue
            tx, ty, tz, ang, arm = _bud_target(S, i, T)
            ex, ey, ez = S.pos[i, 1, 0] - tx, S.pos[i, 1, 1] - ty, S.pos[i, 1, 2] - tz
            w0, w1 = 1.0 / S.r[i, 0] ** 2, 1.0 / max(S.r[i, 1], 0.05) ** 2
            f0, f1 = w0 / (w0 + w1), w1 / (w0 + w1)
            ca, sa = math.cos(ang), math.sin(ang)
            turn = (ca * ey - sa * ex) / max(arm, 0.5)
            S.th[i, 0] += kj * f0 * turn
            S.pos[i, 0, 0] += kj * f0 * ex
            S.pos[i, 0, 1] += kj * f0 * ey
            S.pos[i, 0, 2] += kj * f0 * ez * 0.5
            S.pos[i, 1, 0] -= kj * f1 * ex
            S.pos[i, 1, 1] -= kj * f1 * ey
            S.pos[i, 1, 2] -= kj * f1 * ez
            S.th[i, 1] += kj * _wrap(ang - S.th[i, 1])
        # sisters stay glued for a while after the septum has formed
        for j in range(n):
            i = S.bond[j]
            if i < 0:
                continue
            if S.bonds[j] <= 0.0 or S.fly[i] != S.fly[j]:
                S.bond[j] = -1
                continue
            dx, dy = S.pos[i, 0, 0] - S.pos[j, 0, 0], S.pos[i, 0, 1] - S.pos[j, 0, 1]
            dz = S.pos[i, 0, 2] - S.pos[j, 0, 2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
            a, b, c = _axes(S, i, 0)
            e, f, g = _axes(S, j, 0)
            u = (dx * math.cos(S.th[i, 0]) + dy * math.sin(S.th[i, 0])) / d
            v = (-dx * math.sin(S.th[i, 0]) + dy * math.cos(S.th[i, 0])) / d
            p = (dx * math.cos(S.th[j, 0]) + dy * math.sin(S.th[j, 0])) / d
            q = (-dx * math.sin(S.th[j, 0]) + dy * math.cos(S.th[j, 0])) / d
            gap = d - _polar(a, b, c, u, v, dz / d) - _polar(e, f, g, p, q, dz / d)
            if gap > 0.0:
                s = 0.5 * gap * kap * min(1.0, 2.0 * S.bonds[j]) / d
                S.pos[i, 0, 0] -= dx * s
                S.pos[i, 0, 1] -= dy * s
                S.pos[i, 0, 2] -= dz * s
                S.pos[j, 0, 0] += dx * s
                S.pos[j, 0, 1] += dy * s
                S.pos[j, 0, 2] += dz * s


@njit(cache=True, nogil=True, error_model="numpy")
def _settle_and_flow(S, i, h, flow, act, rng):
    """Height above the glass, slow rocking, and the ride with the medium once detached."""
    a, b, c = _axes(S, i, 0)
    z = S.pos[i, 0, 2]
    if S.fly[i] == 0:
        k = 1.0 - math.exp(-h / (1.6 if z > c else 0.12))
        S.pos[i, 0, 2] += (c - z) * k
        for k3 in range(3):
            S.fvel[i, k3] = 0.0
    else:
        up = z - c
        if S.fly[i] == 1:
            vz = 1.4 + 0.17 * up
            if up > S.ftop[i]:
                S.fly[i] = 2
        else:
            vz = -2.6 * min(1.0, 0.12 + up / 4.0)
            if up < 0.25:
                S.fly[i] = 0
        k = 1.0 - math.exp(-h / 0.9)
        lane = max(up, 0.0)                    # shear flow: still at the glass, fast above
        S.fvel[i, 0] += (1.05 * lane * flow + 1.2 * S.wob[i, 0] - S.fvel[i, 0]) * k
        S.fvel[i, 1] += (0.10 * lane * flow + 1.2 * S.wob[i, 1] - S.fvel[i, 1]) * k
        S.fvel[i, 2] += (vz - S.fvel[i, 2]) * k
        for L in range(2):
            if S.r[i, L] > 0.0:
                for k3 in range(3):
                    S.pos[i, L, k3] += S.fvel[i, k3] * h
        S.th[i, 0] += 0.35 * min(1.0, lane / 4.0) * h * (1.0 if S.tough[i] > 1.05 else -1.0)
        if up > FLY_TOP:
            S.gone[i] = True
    # floor for the bud
    if S.r[i, 1] > 0.0:
        c1 = 0.96 * S.r[i, 1] / math.sqrt(S.q[i, 1])
        if S.pos[i, 1, 2] < c1:
            S.pos[i, 1, 2] += (c1 - S.pos[i, 1, 2]) * (1.0 - math.exp(-h / 0.12))
    # smooth rocking; cells wedged between neighbours hardly move
    e = math.exp(-h / 1.4)
    k = math.sqrt(1.0 - e * e)
    free = 1.0 / (1.0 + S.touch[i])
    S.wob[i, 0] = S.wob[i, 0] * e + 0.10 * k * _n(rng)
    S.wob[i, 1] = S.wob[i, 1] * e + 0.10 * k * _n(rng)
    S.wob[i, 2] = S.wob[i, 2] * e + 0.05 * k * _n(rng)
    S.wob[i, 3] = S.wob[i, 3] * e + 0.24 * act * k * _n(rng)
    dx, dy = S.wob[i, 0] * free * h, S.wob[i, 1] * free * h
    for L in range(2):
        S.pos[i, L, 0] += dx
        S.pos[i, L, 1] += dy
    S.th[i, 0] += S.wob[i, 2] * free * h


@njit(cache=True, nogil=True, error_model="numpy")
def crowding(S, n, head, nxt, gx, gy):
    """Number of attached neighbours within ~12 um of every cell."""
    for i in range(n):
        cx = min(gx - 1, max(0, int((S.pos[i, 0, 0] + 24.0) / CELL)))
        cy = min(gy - 1, max(0, int((S.pos[i, 0, 1] + 24.0) / CELL)))
        cnt = 0
        for yy in range(max(0, cy - 2), min(gy, cy + 3)):
            for xx in range(max(0, cx - 2), min(gx, cx + 3)):
                o = head[yy * gx + xx]
                while o >= 0:
                    if (o & 1) == 0 and S.fly[o >> 1] == 0:
                        dx = S.pos[o >> 1, 0, 0] - S.pos[i, 0, 0]
                        dy = S.pos[o >> 1, 0, 1] - S.pos[i, 0, 1]
                        if dx * dx + dy * dy < 150.0:
                            cnt += 1
                    o = nxt[o]
        S.crowd[i] = cnt - 1.0


@njit(cache=True, nogil=True, error_model="numpy")
def advance(S, n, h, nsub, gf, hot, drug, thr, T, maxn, target, flow, food, W, H,
            head, nxt, gx, gy, pairs, sq, tc, rng, stats):
    """Run ``nsub`` substeps of length ``h``. Returns the new number of rows.

    ``target`` > 0 switches the medium stream on: above that number of attached cells the
    stream takes more and more loosely held cells with it. ``stats`` = [births, take-offs].
    """
    act = 0.12 + 0.88 * min(1.0, 1.4 * gf)
    slow = 0.0
    for step in range(nsub):
        n0 = n
        for i in range(n0):
            n = _cycle(S, i, n, h, gf, hot, drug, thr, T, maxn, food, rng)
        stats[0] += n - n0
        _mechanics(S, n, h, T, W, H, head, nxt, gx, gy, pairs, sq, tc)
        lp = 1.0 - math.exp(-h / 1.5)
        attached = 0
        for i in range(n):
            S.press[i] += (sq[i] / max(S.r[i, 0], 0.5) - S.press[i]) * lp
            S.touch[i] += (tc[i] - S.touch[i]) * lp
            attached += S.fly[i] == 0
            if S.bond[i] >= 0:
                S.bonds[i] -= h * gf / (0.9 * T) * (0.35 + 0.65 * S.tough[i])
            _settle_and_flow(S, i, h, flow, act, rng)
        slow += h
        if (step + 1) % SLOW != 0 and step + 1 < nsub:
            continue
        for i in range(n):
            _organelles(S, i, slow, act, T, rng)
        if target > 0.0:
            crowding(S, n, head, nxt, gx, gy)
            over = max(0.0, attached / target - 1.0)
            over = min(4.0, 8.0 * over)
            for i in range(n):
                if S.fly[i] != 0 or S.gone[i]:
                    continue
                up = S.pos[i, 0, 2] - 0.96 * S.r[i, 0] / math.sqrt(S.q[i, 0])
                t = S.touch[i]
                rim = 1.0 if t < 2.5 else (0.35 if t < 4.0 else 0.04)
                size = 0.25 + min(3.0, (S.crowd[i] / 13.0) ** 2)
                young = 1.8 if S.nscar[i] == 0 else 0.5
                rate = 0.42 * over * gf * rim * size * young
                rate += 0.35 * _ss(1.6, 3.2, up) * (0.3 + min(1.0, over))
                if _u(rng) < rate * slow:
                    S.fly[i] = 1
                    S.ftop[i] = 5.0 + 9.0 * _u(rng) if _u(rng) < 0.05 else 1e9
                    stats[1] += 1
                x, y = S.pos[i, 0, 0], S.pos[i, 0, 1]
                if x < -9.0 or y < -9.0 or x > W + 9.0 or y > H + 9.0:
                    S.gone[i] = True
        slow = 0.0
        for i in range(n):
            if S.fly[i] != 0:
                x, y = S.pos[i, 0, 0], S.pos[i, 0, 1]
                if x < -20.0 or y < -20.0 or x > W + 20.0 or y > H + 20.0:
                    S.gone[i] = True
    return n


# ── Python side ──────────────────────────────────────────────────────────────


class Colony:
    """Owns the state arrays; founds the culture and advances it."""

    def __init__(self, n_cells: int, size: float, seed: int, cycle_time: float, max_cells: int):
        self.size = float(size)
        self.T = float(cycle_time)
        self.max_cells = int(max_cells)
        self.n = 0
        self.births = 0
        self.takeoffs = 0
        self.clock = 0.0          # elapsed time
        self.churn = 0.0          # how far the cytoplasm has been stirred
        self.rng = np.random.default_rng(seed)
        self._state = np.array([(int(seed) * 7919 + 104729) | 1], dtype=np.uint64)
        self.S = new_state(max(64, 2 * int(n_cells) + 16))
        g = int((self.size + 48.0) / CELL) + 1
        self._gx = self._gy = g
        self._head = np.full(g * g, -1, dtype=np.int64)
        self._stats = np.zeros(2, dtype=np.int64)
        self._scratch()
        if n_cells > 0:
            self._found(int(n_cells))

    def _scratch(self) -> None:
        cap = len(self.S.th)
        self._nxt = np.full(2 * cap, -1, dtype=np.int64)
        self._pairs = np.zeros((14 * cap, 2), dtype=np.int64)
        self._sq = np.zeros(cap)
        self._tc = np.zeros(cap)

    # ── founding the culture ──

    def _seed_cell(self, x: float, y: float, r: float) -> int:
        """One settled cell with an individual history (size, shape, scars, organelles)."""
        rng, S, i = self.rng, self.S, self.n
        S.r[i, 0] = r
        S.rt[i] = max(r, float(np.clip(rng.normal(2.80, 0.18), 2.5, 3.3)))
        S.q[i, 0] = rng.uniform(1.06, 1.30)
        S.th[i, 0] = rng.uniform(-np.pi, np.pi)
        S.pos[i, 0] = (x, y, 0.96 * r / np.sqrt(S.q[i, 0]))
        S.gfp[i] = float(np.clip(rng.lognormal(5.0, 0.30), 70.0, 235.0))
        S.dens[i] = rng.uniform(0.86, 1.12)
        S.tough[i] = rng.uniform(0.7, 1.4)
        S.bond[i] = -1
        S.ftop[i] = 1e9
        for k in range(int(rng.choice([0, 1, 1, 2, 3, 5], p=[.2, .25, .2, .17, .12, .06]))):
            pole = 0.0 if rng.random() < 0.7 else np.pi
            ang, el = pole + rng.normal(0.0, 1.0), rng.uniform(-1.2, 1.35)
            S.scar[i, k] = (np.cos(el) * np.cos(ang), np.cos(el) * np.sin(ang), np.sin(el),
                            rng.uniform(0.7, 1.1))
            S.nscar[i] = k + 1
        S.birth[i] = (-1.0, 0.0, 0.0, 0.3)
        S.wall[i, 0] = rng.uniform(0.85, 1.1) + 0.05 * S.nscar[i]
        _random_shape(S, i, 0, self._state)
        _init_organelles(S, i, 0, self._state, False)
        S.vf[i, 0] = S.vft[i, 0] = rng.uniform(0.42, 0.66)
        S.nuc[i, 0] = (-0.8, 0.3, 0.0, 0.41 * r)
        S.phase[i] = G1
        S.timer[i] = self.T * rng.uniform(0.02, 0.55)
        if rng.random() < 0.22:          # slow starters are still single cells or pairs later
            S.timer[i] += self.T * rng.uniform(0.8, 1.9)
        self.n += 1
        return i

    def _found(self, n: int) -> None:
        """Scatter founders and let them grow, so that packing and pedigrees are real."""
        rng, W = self.rng, self.size
        gens = 1.9 if n >= 24 else (1.0 if n >= 6 else 0.0)
        n0 = max(1, int(round(n / 2.0 ** gens)))
        sites, left = [], n0
        if n >= 24:                               # a well-grown colony where the student starts
            k = min(left, 9)
            sites.append((W * 0.5 + rng.uniform(-3, 3), W * 0.5 + rng.uniform(-3, 3), k))
            left -= k
        while left > 0:
            k = min(left, int(rng.choice([1, 2, 3, 4], p=[0.42, 0.30, 0.18, 0.10])))
            best, best_d = None, -1.0
            for _ in range(14):
                x, y = rng.uniform(4.0, W - 4.0, 2)
                d = min((np.hypot(x - a, y - b) for a, b, _ in sites), default=1e9)
                if d > best_d:
                    best, best_d = (x, y), d
                if d > rng.uniform(24.0, 60.0):
                    break
            sites.append((*best, k))
            left -= k
        for x, y, k in sites:
            for m in range(k):
                a, d = rng.uniform(0, 2 * np.pi), 0.0 if m == 0 else 2.7 * np.sqrt(m) + 1.0
                px = float(np.clip(x + d * np.cos(a), 3.0, W - 3.0))
                py = float(np.clip(y + d * np.sin(a), 3.0, W - 3.0))
                self._seed_cell(px, py, float(rng.uniform(2.3, 2.95)))
        guard = 0
        while guard < 400 and (self.n < n or guard < 24):
            self.advance(0.25 * self.T / 15.0, 1.0, max_cells=n)
            guard += 1
        # a few cells of any culture are dead when it is put on the microscope
        for i in range(self.n):
            if self.S.phase[i] == G1 and n >= 24 and rng.random() < 0.05:
                self.S.dead[i], self.S.dying[i] = True, 1.0
                self.S.r[i, 0] *= 0.91
                self.S.gfp[i] *= rng.uniform(0.10, 0.2)
        self.births = self.takeoffs = 0

    # ── time ──

    def advance(self, dt: float, gf: float, *, hot: float = 0.0, drug: int = -1,
                death_after: float = 0.0, target: float = 0.0, flow: float = 0.0,
                max_cells: int | None = None, h_max: float = H_MAX) -> int:
        """Advance by ``dt``. Returns how many cells left the chamber."""
        maxn = self.max_cells if max_cells is None else max_cells
        lost, left = 0, float(dt)
        while True:
            chunk = min(left, 1.0)
            if len(self.S.th) < 2 * self.n + 8:
                self.S = grow_state(self.S, 2 * len(self.S.th))
                self._scratch()
            nsub = int(np.ceil(chunk / h_max - 1e-9)) if chunk > 0.0 else 0
            food = 1.0
            if target > 0.0:                             # a dense field shares the medium
                food = 1.0 - 0.45 * float(np.clip(6.0 * (self.n / target - 1.0), 0.0, 1.0))
            elif max_cells is None:                     # closed vessel: it runs out
                food = float(np.clip(1.0 - (self.n / (0.92 * maxn)) ** 6, 0.0, 1.0))
            self._stats[:] = 0
            self.n = advance(self.S, self.n, chunk / max(nsub, 1), nsub, float(gf), float(hot),
                             int(drug), float(death_after), self.T, int(maxn), float(target),
                             float(flow), food, self.size, self.size, self._head, self._nxt,
                             self._gx, self._gy, self._pairs, self._sq, self._tc, self._state, self._stats)
            self.births += int(self._stats[0])
            self.takeoffs += int(self._stats[1])
            lost += self.drop(self.S.gone[: self.n])
            left -= chunk
            self.clock += chunk
            self.churn += chunk * (0.05 + 0.75 * min(1.0, 1.4 * gf))
            if left <= 1e-12:
                return lost

    def drop(self, gone: np.ndarray) -> int:
        """Remove rows (cells that have left the field) and close the gaps."""
        n = self.n
        k = int(np.count_nonzero(gone))
        if k == 0:
            return 0
        keep = np.flatnonzero(~gone)
        remap = np.full(n + 1, -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep))
        for arr in self.S:
            arr[: len(keep)] = arr[keep]
        self.n = len(keep)
        self.S.bond[: self.n] = remap[self.S.bond[: self.n]]
        self.S.gone[: n] = False
        return k
