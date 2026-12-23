"""Crawling mechanics and signalling of the optogenetic cells.

The population lives in flat arrays owned by :class:`Population`; each
:class:`OptogeneticCell` is a thin view into one row, so physics, contacts,
stimulation and rendering all see one copy of the state.

Outline
-------
A cell outline is a closed curve ``r(theta)`` around a moving reference point
(``centers``, the lagging centroid), sampled at ``N_VERT`` fixed directions.  The
*curve* is what moves: every point has a normal velocity in the frame of the glass,
and moving the reference point only re-expresses the same curve.  A part of the
edge with zero velocity therefore really stands still on the substrate, however
far the body travels.

Crawling (adhere - protrude - pull - release)
---------------------------------------------
* **Protrusion.**  Lamellipodial activity ``lamel`` (0..1 around the edge) pushes the
  edge outwards.  It is highest around the polarity direction and flickers through
  damped oscillating modes, so fronts advance, stall and retreat in cycles and waves
  run along the edge.
* **Adhesion.**  Focal adhesions are points on the glass.  They form just behind
  the edge, mature within seconds and never move.  The advancing edge simply passes over
  them; an edge that is being pulled in gets caught and held.
* **Tension.**  Membrane/cortex tension and a limited spread area pull every
  unattached stretch of edge inwards: the edge sags between neighbouring adhesions
  (concave flanks), and what the front gains, the rear has to give.
* **Release.**  Adhesions left behind by the body are stretched into a narrow tail.
  They let go stochastically, faster with stretch, age and signalling activity; the
  grip fades over a fraction of a second and the tail recoils exponentially, leaving a
  retraction fibre behind.
* **Contact.**  Where the edge meets a neighbour the lamellipodium collapses over about
  a second and polarity turns away (contact inhibition of locomotion).  Edges that stay
  together form a junction: it closes the cleft, pulls both cells into one curved border,
  is stretched when one of them walks off, and finally peels open.  Signalling loosens it, so
  that light can lead a cell out of its island.  Newborn sisters do not join: they crawl off each other.

Cells also divide and die, see ``life.py``.

Cells live inside wells: rounded squares with a hard wall (1 world px = 1 um).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from virtual_microscope.backends.erk_ktr import life
from virtual_microscope.backends.erk_ktr.life import (
    DYING, F_AREA, F_BASE, F_BODY, F_CLEAVE, F_FILL, F_LOBE1, F_LOBE2, F_NUC, F_ROUND, F_SEP1, F_SEP2, F_SKEW, F_SOLID,
    INTERPHASE, MITOSIS, N_FORM)
from virtual_microscope.pipeline.threading_utils import parallel_ranges

# ── outline ───────────────────────────────────────────────────────────
N_VERT = 96             # directions at which the outline is sampled
N_ADH = 16              # focal adhesion slots per cell
N_MODE = 6              # angular modes of the protrusion rhythm
MAX_DT = 0.1            # s: longer steps are split
R_MAX = 3.0             # outline limit, in units of base_r

# ── protrusion ────────────────────────────────────────────────────────
PROTRUDE = 1.7          # um/s: lamellipodial speed of a resting cell ...
PROTRUDE_DRIVE = 3.5    # ... and what full signalling activity adds
SIDEWAYS = 0.75         # speed of its flanks, relative to its front
LAMEL_TAU = 0.9         # s: assembly / collapse time of a lamellipodium
SHEET_TAU = 3.0         # s: time in which a stretch of edge flattens or thickens
MODE_AMP = np.array([1.0, 0.75, 0.55, 0.30, 0.18, 0.10])
MODE_PERIOD = np.array([19.0, 14.0, 11.0, 9.0, 7.5, 6.5])   # s: protrusion-retraction cycle
MODE_TAU = 9.0          # s: coherence time of the cycles
RHYTHM = 0.42           # weight of the rhythm against polarity
FRONT_GAIN = 1.0        # weight of polarity
LIGHT_GAIN = 0.55       # local activation of illuminated stretches of edge
THRESHOLD = 0.52        # activation needed for a lamellipodium

# ── tension ───────────────────────────────────────────────────────────
RECOIL = 18.0           # um/s per relative stretch ...
STRETCH1 = 1.0          # ... of the edge beyond this many mean cell radii
TENSION = 6.0           # a stretched tail is too tense to protrude
SLACK = 0.30            # how much a slack cell relaxes its quiet, unattached edges
AREA_K = 8.0            # um/s per relative excess area
LINE_TENSION = 3.0      # um^2/s: smooths the edge, rounds off corners
STEEP, FILL = 1.6, 2.6  # slope dr/(r dtheta) from which a flank fills up, and how fast (/s)
STIFFNESS = 0.25        # /s: bending resistance of the cortex, against ripples of the sampling only
CORTEX = 1.5            # um/s: contraction of an unattached edge
TAPER = 0.6            # um/s: extra pull on the flanks behind the nucleus (one end narrower)
LAP = 3.0               # um by which thin lamellae slide over or under a neighbour
TOUCH = 0.4             # um by which joined edges overlap
AXIAL = 0.35            # um/s: extra pull across the long axis
AREA_SD, AREA_TAU = 0.10, 45.0      # slow breathing of the spread area

# ── adhesion ──────────────────────────────────────────────────────────
ADH_ON = 1.3            # /s: nucleation attempts per cell
ADH_INSET = 0.8         # um behind the edge
ADH_SPACING = 11.0      # um between neighbouring adhesions
ADH_MATURE = 1.5        # s
ADH_FADE = 0.30         # s: loss of grip once an adhesion lets go
ADH_REACH = 4.6         # um of edge held by one adhesion (gaussian width)
ADH_OFF = 0.030         # /s: basal turnover
ADH_OFF_REAR = 0.040    # /s: extra disassembly behind the nucleus ...
ADH_OFF_DRIVE = 0.20    # ... and with signalling activity
ADH_OFF_STRETCH = 20.0  # /s per squared stretch
STRETCH0 = 1.40         # adhesion distance (relative to the mean cell radius) from which stretch counts

# ── polarity ──────────────────────────────────────────────────────────
POL_DIFF = 0.22         # rad/sqrt(s)
POL_TAU = 4.0           # s: build-up and loss of polarity
TURN_LIGHT = 1.1        # rad/s towards light
TURN_CONTACT = 0.9      # rad/s away from contacts
MOT_TAU = 60.0          # s: cells alternate between resting and migrating
AXIS_TAU = 10.0         # s: the long axis follows polarity

# ── contacts ──────────────────────────────────────────────────────────
CONTACT_K = 5.0         # /s: edges that overlap by 1 um separate at 5 um/s
CONTACT_VMAX = 7.0      # um/s
CONTACT_NEAR = 1.0      # um: distance at which edges feel each other
CIL_ON, CIL_OFF = 0.8, 6.0          # s
SENSE = 6.0             # um: how far an edge looks for a neighbour to hold on to
JUNCTION_K = 2.6        # /s: pull of a junction that is open by 1 um ...
JUNCTION_REACH = 2.6    # um: ... and gives way when the cleft gets wider than this
JUNCTION_ON, JUNCTION_OFF = 3.0, 2.5   # s: assembly and loss of a junction

# ── nucleus ───────────────────────────────────────────────────────────
NUC_TAU = 1.6           # s: nucleus trails the body
NUC_REAR = 0.16         # position behind the centroid, in units of base_r
NUC_MARGIN = 1.6        # um of cytoplasm around it that nothing can squeeze out ...
CUSHION = 6.0           # ... and the width over which the thick cell body resists

# ── rounding up ───────────────────────────────────────────────────────
ROUND_TAU = 3.8         # s

EDGE_VMAX = 10.0        # um/s: no edge is faster, however hard it is pushed or pulled
DEPART = 1.0            # um/s: speed at which two sisters part

# ── signalling ────────────────────────────────────────────────────────
# signalling state columns (one row per cell)
(SIG_SINCE, SIG_ACTIVITY, SIG_NOISE, SIG_KTR, SIG_MOTILITY,
 SIG_PULSE, SIG_PULSE_AMP, SIG_FIRE_AT, SIG_ROW) = range(9)
N_SIG = 9
ACTIVITY_RISE = 5.0     # s from a pulse to full activity
ACTIVITY_DECAY = 15.0   # s from full activity back to 0 (after RISE)
MOTILITY_TAU = 4.0      # s: decay of the migration drive after a pulse
DRIVE_TAU = 0.6         # s: the crawling machinery follows that drive smoothly
KTR_NOISE_TAU = 10.0    # s: timescale of the baseline activity noise
KTR_NOISE_STD = 0.03    # stationary std of the baseline noise
KTR_BASE = 0.05         # mean baseline activity (0..0.1 band)

GRIP, LETTING_GO = 1.0, 2.0         # adhesion states (0 = free slot)
REF_VMAX = 4.5          # um/s: a reference point lags when a cell loses a large lobe at once
F = np.float32
_TWO_PI = 2.0 * np.pi
_DTH = _TWO_PI / N_VERT
_ANG = np.arange(N_VERT) * _DTH
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)
_MODE_COS = np.array([np.cos(m * _ANG) for m in range(1, N_MODE + 1)])
_MODE_SIN = np.array([np.sin(m * _ANG) for m in range(1, N_MODE + 1)])
MODE_COS32, MODE_SIN32 = _MODE_COS.astype(np.float32), _MODE_SIN.astype(np.float32)

# per-cell scalar state (columns of Population.state)
(POL, POL_STR, MOT, AREA_OU, SPREAD, ROUND_TARGET, AXIS, NUC_ANG, DRIVE,
 CUE_X, CUE_Y, CUE_TX, CUE_TY, STAGE, CLOCK, AGE, GROWTH, SPINDLE, CROWD, TEMPO, LEAN, TILT) = range(22)
N_STATE = 22
# per-cell constants (columns of Population.traits): adult size, habits, expression levels
(BASE_R, AREA0, ELONG, VIGOUR, GRIP_LIFE, NUC_A, NUC_B, COHESION,
 EXPR_H2B, EXPR_FGFR, EXPR_KTR) = range(11)
N_TRAIT = 11


# ------------------------------------------------------------ #
# Geometry helpers
# ------------------------------------------------------------ #
@njit(cache=True, nogil=True)
def well_sdf(px: float, py: float, half: float, corner: float) -> tuple:
    """Signed distance (negative inside) from a point, relative to the well
    centre, to the boundary of a rounded square of half-size ``half`` and
    corner radius ``corner``; plus the outward unit normal."""
    hx = half - corner
    qx = abs(px) - hx
    qy = abs(py) - hx
    ox = max(qx, 0.0)
    oy = max(qy, 0.0)
    outer = np.sqrt(ox * ox + oy * oy)
    d = outer + min(max(qx, qy), 0.0) - corner
    sx = 1.0 if px >= 0 else -1.0
    sy = 1.0 if py >= 0 else -1.0
    if outer > 0.0:
        gx, gy = sx * ox / outer, sy * oy / outer
    elif qx > qy:
        gx, gy = sx, 0.0
    else:
        gx, gy = 0.0, sy
    return d, gx, gy


@njit(cache=True, nogil=True)
def _edge_radius(r, i, phi):
    """Outline radius of cell ``i`` in direction ``phi`` (linear between samples)."""
    t = phi / _DTH
    if t < 0.0:
        t += N_VERT
    k = int(t)
    f = t - k
    if k >= N_VERT:
        k -= N_VERT
    return r[i, k] * (1.0 - f) + r[i, k + 1 if k + 1 < N_VERT else 0] * f


@njit(cache=True, nogil=True)
def _two_lobes(c, s, form, tilt):
    """Outline of a dividing cell in the direction ``(c, s)`` to its spindle: two discs that melt into each other."""
    a, b, y = form[F_SEP1], -form[F_SEP2], form[F_SKEW]
    p, q = c * a + s * y, c * b + s * y
    r1 = p + np.sqrt(max(form[F_LOBE1] ** 2 - a * a - y * y + p * p, 0.0))
    r2 = q + np.sqrt(max(form[F_LOBE2] ** 2 - b * b - y * y + q * q, 0.0))
    k = form[F_FILL] * (1.0 - 0.5 * tilt * s) + 1e-6
    return max(r1, r2) + 0.25 * k * max(0.0, 1.0 - abs(r1 - r2) / k) ** 2


@njit(cache=True, nogil=True)
def seam(b, size, lean, tilt):
    """Where the new membrane between two sisters lies, along the spindle, at the distance ``b`` from it."""
    b = b / size
    return size * (0.50 * lean * b * b + 0.12 * tilt * (np.sin(3.0 * b + 2.0 * lean) - np.sin(2.0 * lean)))


@njit(cache=True, nogil=True)
def _ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True, fastmath=True)
def _ease32(x):
    x = min(max(x, F(0.0)), F(1.0))
    return x * x * (F(3.0) - F(2.0) * x)


@njit(cache=True, nogil=True)
def _wrap(a: float) -> float:
    return (a + np.pi) % _TWO_PI - np.pi


@njit(cache=True, nogil=True)
def fast_atan2(y: float, x: float) -> float:
    """atan2 to 2e-4 rad, a few times faster than libm."""
    ax, ay = abs(x), abs(y)
    a = min(ax, ay) / max(max(ax, ay), 1e-12)
    s = a * a
    r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a
    if ay > ax:
        r = 1.57079637 - r
    if x < 0.0:
        r = 3.14159274 - r
    return -r if y < 0.0 else r


@njit(cache=True, nogil=True, fastmath=True)
def _direction(x, y):
    """The angle of ``(x, y)`` in outline samples, 0 .. N_VERT, in single precision and without branches."""
    ax, ay = abs(x), abs(y)
    a = min(ax, ay) / max(max(ax, ay), F(1e-9))
    s = a * a
    t = ((F(-0.0464964749) * s + F(0.15931422)) * s - F(0.327622764)) * s * a + a
    t = F(1.57079637) - t if ay > ax else t
    t = F(3.14159274) - t if x < F(0.0) else t
    t = (-t if y < F(0.0) else t) * F(1.0 / _DTH)
    return t + F(N_VERT) if t < F(0.0) else t


@njit(cache=True, nogil=True)
def build_grid(centers: np.ndarray, cell_size: float):
    """Uniform spatial grid over the cell centres (CSR layout).

    Returns ``(order, start, bx, by, nx, ny)``: the cells sorted by bin
    (stable, so deterministic), per-bin start offsets into ``order``, and
    each cell's bin coordinates.
    """
    n = centers.shape[0]
    x0 = centers[:, 0].min()
    y0 = centers[:, 1].min()
    nx = int((centers[:, 0].max() - x0) / cell_size) + 1
    ny = int((centers[:, 1].max() - y0) / cell_size) + 1
    bx = np.empty(n, np.int64)
    by = np.empty(n, np.int64)
    start = np.zeros(nx * ny + 1, np.int64)
    for i in range(n):
        bx[i] = int((centers[i, 0] - x0) / cell_size)
        by[i] = int((centers[i, 1] - y0) / cell_size)
        start[by[i] * nx + bx[i] + 1] += 1
    for b in range(nx * ny):
        start[b + 1] += start[b]
    fill = start.copy()
    order = np.empty(n, np.int64)
    for i in range(n):
        b = by[i] * nx + bx[i]
        order[fill[b]] = i
        fill[b] += 1
    return order, start, bx, by, nx, ny


# ------------------------------------------------------------ #
# Contacts
# ------------------------------------------------------------ #
@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def sense_contacts(lo, hi, centers, r, rmax, form, cell_well, press, shove,
                   order, start, bx, by, gnx, gny):
    """Overlap depth of every stretch of edge with neighbouring cells (um).

    ``press[i, v]`` is positive where the edge of cell *i* lies inside a neighbour and
    negative (minus the width of the cleft) up to ``SENSE`` um before contact.  ``shove``
    separates cell bodies that would merge.  A corpse coming off the glass loses its footprint
    gradually (``F_SOLID``).  Reads the outlines only, writes rows ``lo:hi`` only.

    Every second vertex looks for neighbours, those between take the mean.
    """
    nv = r.shape[1]
    ns = nv // 2
    one = F(1.0)
    X, Y, BEST = np.empty(2 * ns, F), np.empty(2 * ns, F), np.empty(2 * ns, F)
    FAR, T, A, C = np.empty(ns, F), np.empty(ns, F), np.empty(ns, F), np.empty(ns, F)
    for i in range(lo, hi):
        for m in range(ns):
            X[m] = X[m + ns] = r[i, 2 * m] * _COS[2 * m]
            Y[m] = Y[m + ns] = r[i, 2 * m] * _SIN[2 * m]
            BEST[m] = BEST[m + ns] = F(-99.0)
        shove[i, 0] = shove[i, 1] = 0.0
        cx, cy = centers[i, 0], centers[i, 1]
        for gy in range(max(0, by[i] - 1), min(gny, by[i] + 2)):
            for gx in range(max(0, bx[i] - 1), min(gnx, bx[i] + 2)):
                b = gy * gnx + gx
                for kk in range(start[b], start[b + 1]):
                    j = order[kk]
                    if j == i or cell_well[j] != cell_well[i]:
                        continue
                    dx = cx - centers[j, 0]
                    dy = cy - centers[j, 1]
                    dc = np.sqrt(dx * dx + dy * dy)
                    solid = form[j, F_SOLID]
                    reach = rmax[j] * solid + SENSE
                    if dc >= rmax[i] + reach or solid < 0.02:
                        continue
                    body = (form[i, F_BODY] + form[j, F_BODY]) * min(solid, form[i, F_SOLID]) - dc
                    if body > 0.0 and dc > 1e-6:
                        shove[i, 0] += 1.5 * body * dx / dc
                        shove[i, 1] += 1.5 * body * dy / dc
                    lim = reach
                    # only edges in a certain sector around its direction can be so close to a neighbour
                    first, count = 0, ns
                    if dc > lim:
                        rho = min(np.sqrt(dc * dc - lim * lim), rmax[i])
                        beside = int(np.arccos(min((dc * dc - lim * lim + rho * rho) / (2.0 * dc * rho), 1.0)) / (2.0 * _DTH)) + 2
                        first, count = int(fast_atan2(-dy, -dx) / (2.0 * _DTH)) + 2 * ns - beside, min(2 * beside + 1, ns)
                    first %= ns
                    fdx, fdy, flim, fsolid = F(dx), F(dy), F(lim), F(solid)
                    for m in range(count):
                        px, py = fdx + X[first + m], fdy + Y[first + m]
                        FAR[m] = np.sqrt(px * px + py * py)
                    for m in range(count):
                        T[m] = _direction(fdx + X[first + m], fdy + Y[first + m])
                    for m in range(count):
                        k = min(int(T[m]), nv - 1)
                        A[m], C[m] = r[j, k], r[j, k + 1 if k + 1 < nv else 0]
                    for m in range(count):
                        a, c = A[m] * fsolid, C[m] * fsolid
                        f = T[m] - np.floor(T[m])
                        rj = a * (one - f) + c * f
                        q = (c - a) * F(1.0 / _DTH) / rj
                        depth = (rj - FAR[m]) / np.sqrt(one + q * q)
                        BEST[first + m] = max(BEST[first + m], depth if FAR[m] <= flim else F(-99.0))
        for m in range(ns):
            BEST[m] = max(BEST[m], BEST[m + ns], F(-SENSE - 1.0))
        # The cortex feels a neighbour over a short stretch of edge, not at a point.  Without this the
        # corners of two outlines can lock into each other like the teeth of two combs.
        for m in range(ns):
            before, here, after = BEST[m - 1 if m else ns - 1], BEST[m], BEST[m + 1 if m + 1 < ns else 0]
            press[i, 2 * m] = F(0.75) * here + F(0.125) * (before + after)
            press[i, 2 * m + 1] = F(0.5) * (here + after)


# ------------------------------------------------------------ #
# Crawling
# ------------------------------------------------------------ #
@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def crawl(lo, hi, dt, centers, velocities, r, lamel, sheet, cil, junction, light, light_target, press,
          shove, modes, adh, nuc, state, traits, form, normals, uniforms, wells, cell_well, half,
          corner, released):
    """Advance cells ``lo:hi`` by ``dt`` (see the module docstring).

    ``adh[i, k] = (x, y, grip, state, age)`` in world coordinates.  ``released[i]``
    returns (x, y, 1) when an adhesion of a stretched rear or of a cell that rounds up let go,
    which leaves a fibre.
    """
    nv = r.shape[1]
    hold = np.empty(nv)
    R, LA = np.empty(nv + 4, F), np.empty(nv + 2, F)
    INW, VEL, FREE, SPROUT = np.empty(nv, F), np.empty(nv, F), np.empty(nv, F), np.empty(nv, F)
    COS, SIN = _COS.astype(F), _SIN.astype(F)
    zero, one = F(0.0), F(1.0)
    osc = np.empty(nv, F)
    turn_by = _TWO_PI * dt / MODE_PERIOD * np.where(np.arange(N_MODE) % 2 == 1, 1.0, -1.0)
    still_c, still_s = np.cos(turn_by), np.sin(turn_by)
    k_grip, k_fade = 1.0 - np.exp(-dt / ADH_MATURE), 1.0 - np.exp(-dt / ADH_FADE)
    k_nuc, k_axis = 1.0 - np.exp(-dt / NUC_TAU), 1.0 - np.exp(-dt / AXIS_TAU)
    k_lam = 1.0 - np.exp(-dt / LAMEL_TAU)
    k_sheet = 1.0 - np.exp(-dt / SHEET_TAU)
    k_cil_on = 1.0 - np.exp(-dt / CIL_ON)
    k_cil_off = 1.0 - np.exp(-dt / CIL_OFF)
    k_join = 1.0 - np.exp(-dt / JUNCTION_ON)
    k_part = 1.0 - np.exp(-dt / JUNCTION_OFF)
    quick, slow, making, losing = F(k_cil_on), F(k_cil_off), F(k_join), F(k_part)
    k_pol = 1.0 - np.exp(-dt / POL_TAU)
    k_light = 1.0 - np.exp(-dt / MOTILITY_TAU)
    k_cue = 1.0 - np.exp(-dt / 0.5)
    sq = np.sqrt(dt)
    m_decay = np.exp(-dt / MODE_TAU)
    m_kick = np.sqrt(1.0 - m_decay * m_decay)
    ou_a = np.exp(-dt / AREA_TAU)
    ou_m = np.exp(-dt / MOT_TAU)

    for i in range(lo, hi):
        st = state[i]
        tr = traits[i]
        base = form[i, F_BASE]
        size = np.sqrt(form[i, F_AREA] / np.pi)
        nuc_r = 0.5 * (tr[NUC_A] + tr[NUC_B]) * form[i, F_NUC]
        cohesion = tr[COHESION]
        drive = st[DRIVE] * st[DRIVE]     # crawling responds steeply and stops soon after light-off
        cx, cy = centers[i, 0], centers[i, 1]
        released[i, 2] = 0.0

        # 1. slow state: spread area, motility, rounding up and respreading
        st[AREA_OU] = ou_a * st[AREA_OU] + np.sqrt(1.0 - ou_a * ou_a) * normals[i, 0]
        st[MOT] = ou_m * st[MOT] + np.sqrt(1.0 - ou_m * ou_m) * normals[i, 1]
        # two-stage relaxation would need another state; a rate limited by the
        # distance to both ends gives the same smooth start and end
        s0 = st[SPREAD]
        st[SPREAD] = s0 + (st[ROUND_TARGET] - s0) * (0.06 + abs(1.0 - st[ROUND_TARGET] - s0)) * dt / ROUND_TAU * 2.0 * st[TEMPO]
        spread = _ease(st[SPREAD])
        # a cell lets go of the glass on one side first
        late = st[SPINDLE] + 3.0 * st[TILT]
        hurry = 2.0 * _ease((st[CLOCK] - 8.0) / 4.0) if st[STAGE] == MITOSIS else 0.0

        # 2. polarity: turns gradually towards light and away from contacts, and
        #    weakens while it points the wrong way (collapse first, then a new front)
        crowd = zero
        ready = F(spread * _ease((st[AGE] - 5.0) / 15.0))
        for v in range(nv):
            touching = _ease32((press[i, v] - F(0.5 * LAP) * sheet[i, v]) * F(1.0 / CONTACT_NEAR) + one)
            b = cil[i, v]
            cil[i, v] = b + (touching - b) * (quick if touching > b else slow)
            crowd += touching
        for v in range(nv):                # a junction needs lasting contact between two spread cells
            joined = _ease32((press[i, v] + F(2.0)) * F(1.0 / 1.5)) * ready
            b = junction[i, v]
            junction[i, v] = b + (joined - b) * (making if joined > b else losing)
        shone = zero
        for v in range(nv):
            shone += light[i, v] + light_target[i, v]
        if shone > 0.0:
            for v in range(nv):
                light_target[i, v] -= light_target[i, v] * k_light
                light[i, v] += (light_target[i, v] - light[i, v]) * k_cue
        st[CUE_TX] -= st[CUE_TX] * k_light
        st[CUE_TY] -= st[CUE_TY] * k_light
        st[CUE_X] += (st[CUE_TX] - st[CUE_X]) * k_cue
        st[CUE_Y] += (st[CUE_TY] - st[CUE_Y]) * k_cue
        st[CROWD] += (crowd / nv - st[CROWD]) * k_cil_off
        cue = np.sqrt(st[CUE_X] ** 2 + st[CUE_Y] ** 2)
        ax = ay = zero
        for v in range(nv):
            ax -= cil[i, v] * COS[v]
            ay -= cil[i, v] * SIN[v]
        ax *= 4.0 / nv
        ay *= 4.0 / nv
        away = min(1.0, np.sqrt(ax * ax + ay * ay))
        pol = st[POL]
        turn = 0.0
        want = _ease(0.42 + 0.62 * st[MOT] + tr[VIGOUR])
        if cue > 0.02:
            d = _wrap(np.arctan2(st[CUE_Y], st[CUE_X]) - pol)
            turn += TURN_LIGHT * cue * max(-1.0, min(1.0, d))
            want = want * (1.0 - cue) + cue * (0.25 + 0.75 * _ease(0.5 + 0.5 * np.cos(d)))
        if away > 0.02:
            d = _wrap(np.arctan2(ay, ax) - pol)
            turn += TURN_CONTACT * away * max(-1.0, min(1.0, d)) * (1.0 - 0.7 * cue) * (1.0 - 0.6 * cohesion)
            want *= 1.0 - 0.7 * away * _ease(-0.8 * np.cos(d))
        pol += turn * dt + POL_DIFF * (1.0 - 0.7 * cue) * sq * normals[i, 2]
        st[POL] = pol
        st[POL_STR] += (want * spread - st[POL_STR]) * (k_pol * (1.0 + 2.0 * cue))
        pstr = st[POL_STR]
        cp, sp = np.cos(pol), np.sin(pol)
        # long axis: nematic relaxation towards polarity
        ka = k_axis * pstr
        st[AXIS] += 0.5 * np.sin(2.0 * (pol - st[AXIS])) * ka
        caxis, saxis = np.cos(st[AXIS]), np.sin(st[AXIS])

        # 3. protrusion rhythm: damped oscillators, one per angular mode
        osc[:] = 0.0
        for m in range(N_MODE):
            cw, sw = still_c[m], still_s[m]
            if drive > 1e-9:
                w = _TWO_PI / MODE_PERIOD[m] * (1.0 + 0.6 * drive) * dt * (1.0 if m % 2 else -1.0)
                cw, sw = np.cos(w), np.sin(w)
            a, b = modes[i, m, 0], modes[i, m, 1]
            modes[i, m, 0] = (a * cw - b * sw) * m_decay + m_kick * normals[i, 3 + 2 * m]
            modes[i, m, 1] = (a * sw + b * cw) * m_decay + m_kick * normals[i, 4 + 2 * m]
            a, b = F(MODE_AMP[m] * modes[i, m, 0]), F(MODE_AMP[m] * modes[i, m, 1])
            for v in range(nv):
                osc[v] += a * MODE_COS32[m, v] + b * MODE_SIN32[m, v]

        area = 0.0
        gx = gy = 0.0
        for v in range(nv):
            r2 = r[i, v] * r[i, v]
            area += r2
            gx += r2 * r[i, v] * _COS[v]
            gy += r2 * r[i, v] * _SIN[v]
        area *= 0.5 * _DTH
        gx *= _DTH / 3.0 / area          # centroid relative to the reference point
        gy *= _DTH / 3.0 / area
        target = form[i, F_AREA] * (1.0 + 0.25 * drive) * (1.0 + AREA_SD * st[AREA_OU])
        target = target * spread + np.pi * form[i, F_ROUND] ** 2 * (1.0 - spread)
        excess = area / target - 1.0
        pull = AREA_K * (1.0 + 0.5 * drive) * excess

        # 4. grip of the adhesions along the edge
        hold[:] = 0.0
        n_free = 0
        for k in range(N_ADH):
            a = adh[i, k]
            if a[3] == 0.0:
                n_free += 1
                continue
            a[4] += dt
            if a[3] == GRIP:
                a[2] += (1.0 - a[2]) * k_grip
            else:
                a[2] -= a[2] * k_fade
                if a[2] < 0.01:
                    a[3] = 0.0
                    continue
            dx, dy = a[0] - cx, a[1] - cy
            rho = np.sqrt(dx * dx + dy * dy)
            phi = fast_atan2(dy, dx)
            if a[3] == GRIP:
                back = -(dx * cp + dy * sp) / max(rho, 1e-6)
                stretch = max(0.0, rho / size - STRETCH0)
                off = ADH_OFF / tr[GRIP_LIFE]
                off += ADH_OFF_STRETCH * stretch * stretch / tr[GRIP_LIFE]
                if back > 0.0:
                    off += back * (ADH_OFF_REAR + ADH_OFF_DRIVE * drive)
                if rho < 0.45 * base:          # overrun by the body
                    off += 1.0
                off += (1.0 - spread) * (0.12 + 1.7 * _ease(0.55 - 0.65 * np.cos(phi - late)) + hurry)
                if uniforms[i, 3 + k] < 1.0 - np.exp(-off * dt):
                    a[3] = LETTING_GO
                    if ((back > 0.3 and rho > 1.05 * base) or st[ROUND_TARGET] < 0.5) and a[2] > 0.4:
                        released[i, 0], released[i, 1], released[i, 2] = a[0], a[1], 1.0
            # only an edge that lies at the adhesion is held by it
            edge = _edge_radius(r, i, phi)
            near = 1.0 - _ease((edge - rho - ADH_INSET) / 2.0)
            if near <= 0.0:
                continue
            width = ADH_REACH / max(rho, 2.0)
            n_side = int(2.5 * width / _DTH) + 1
            k0 = int(np.floor(phi / _DTH + 0.5))
            for q in range(-n_side, n_side + 1):
                off_a = ((k0 + q) * _DTH - phi) / width
                h = 1.0 - off_a * off_a * (0.5 / 8.0)          # (a gaussian, near enough)
                h = h * h if h > 0.0 else 0.0
                h *= h
                h *= a[2] * near * h
                v = k0 + q
                if v < 0:
                    v += nv
                elif v >= nv:
                    v -= nv
                if h > hold[v]:
                    hold[v] = h

        # 5. normal velocity of the edge
        push = PROTRUDE * (0.7 + 0.6 * tr[VIGOUR]) + PROTRUDE_DRIVE * drive
        cleave = form[i, F_CLEAVE]
        # reference point relaxes to the centroid, without a rush
        vx, vy = gx / 0.6 * (1.0 - cleave), gy / 0.6 * (1.0 - cleave)
        fast = 1.0 / np.sqrt(1.0 + (vx * vx + vy * vy) / (REF_VMAX * REF_VMAX))
        vx *= fast
        vy *= fast
        fan = zero
        fcp, fsp, bold, rhythm = F(cp), F(sp), F(FRONT_GAIN * pstr), F(RHYTHM * (1.0 - 0.75 * drive))
        per_size, fspread = F(1.0 / size), F(spread)
        for v in range(nv):
            front = F(0.5) + F(0.5) * (COS[v] * fcp + SIN[v] * fsp)
            act = (bold * front * front + rhythm * osc[v] + F(LIGHT_GAIN) * F(light[i, v]) * (F(0.35) + F(0.65) * front)
                   - F(TENSION) * (one - front) * max(zero, F(r[i, v]) * per_size - F(STRETCH1)) - F(1.1) * F(cil[i, v]))
            VEL[v] = _ease32((act - F(THRESHOLD)) * F(2.0) + F(0.5)) * fspread
        for v in range(nv):
            lamel[i, v] += (VEL[v] - lamel[i, v]) * F(k_lam)
            fan += lamel[i, v]
        for v in range(nv):        # a round cell pushes out a few broad sheets, first where it is free
            SPROUT[v] = F(0.25) + F(1.25) * _ease32(F(0.35) + F(0.42) * osc[v] + F(0.45) * (COS[v] * fcp + SIN[v] * fsp) - F(0.5) * F(cil[i, v]))
        # the pool of actin and membrane is limited: many fronts are all weaker
        push *= min(1.0, 0.42 * nv / max(fan, 1e-6))
        nx, ny = nuc[i, 0] - cx, nuc[i, 1] - cy
        stiff = min(STIFFNESS, 0.015 / dt)
        for v in range(nv):
            FREE[v] = 1.0 - hold[v]
        # Short loops over single precision copies with a margin of neighbours: the compiler can vectorise them
        for v in range(nv):
            R[v + 2], LA[v + 1] = r[i, v], lamel[i, v]
        R[0], R[1], R[nv + 2], R[nv + 3] = R[nv], R[nv + 1], R[2], R[3]
        LA[0], LA[nv + 1] = LA[nv], LA[1]
        for v in range(nv):
            sheet[i, v] += (lamel[i, v] - sheet[i, v]) * F(k_sheet)
        steady = F(max(pull, SLACK * pull) + CORTEX * (1.0 + 0.6 * drive))
        axial, taper, recoil = F(AXIAL * tr[ELONG]), F(2.0 * TAPER * tr[ELONG] * spread), F(RECOIL * spread)
        relief, ax_c, ax_s = F(0.45 + 0.4 * drive), F(caxis), F(saxis)
        for v in range(nv):
            along = COS[v] * ax_c + SIN[v] * ax_s
            c2 = along * along
            inward = (steady + axial * (one - F(2.0) * c2) - taper * min(along, zero) * abs(SIN[v] * ax_c - COS[v] * ax_s)
                      # elastic recoil of a stretched, quiet tail
                      + recoil * max(zero, R[v + 2] * per_size - F(STRETCH1)) * (one - LA[v + 1]))
            # tension is balanced at the rear, not in a protruding sheet, and held by adhesions
            a = inward * (one - relief * LA[v + 1]) * FREE[v] * FREE[v]
            INW[v] = a if inward > zero else inward
        fpush = F(push)
        loose = F(-(1.0 - SLACK) * min(pull, 0.0))
        # sisters do not stick to each other: they crawl off in opposite directions
        leave = DEPART * st[TEMPO] * _ease((st[AGE] - 1.0) / 4.0) * (1.0 - _ease((st[AGE] - 14.0) / 14.0))
        leave_x, leave_y = F(leave * np.cos(st[SPINDLE])), F(leave * np.sin(st[SPINDLE]))
        for v in range(nv):
            rv, rp, rm = R[v + 2], R[v + 3], R[v + 1]
            # a protruding sheet also spreads sideways, so that lobes get broad shoulders
            beside = LA[v + 2] if rp > rm else LA[v]
            flank = _ease32((abs(rp - rm) * F(0.5 / _DTH) / rv - F(0.35)) * F(1.0 / 0.9))
            # a slack cell spreads where it protrudes; a quiet edge stays taut
            VEL[v] = (fpush * max(LA[v + 1], F(SIDEWAYS) * flank * beside) - INW[v]
                      + loose * ((one - fspread) * SPROUT[v] + fspread * LA[v + 1])
                      + leave_x * COS[v] + leave_y * SIN[v])
        lap, solid = F(LAP * spread), F(form[i, F_SOLID])
        join = F(JUNCTION_K * (0.4 + 0.6 * cohesion) * (1.0 - 0.7 * drive))
        for v in range(nv):
            vel, over = VEL[v], F(press[i, v]) - lap * F(sheet[i, v]) - F(TOUCH)
            # nobody pushes on into a neighbour, and overlapping edges separate ...
            damp = max(zero, one - F(1.5) * over) if over > zero else min(one, -over * F(1.0 / CONTACT_NEAR))
            apart = min(F(CONTACT_VMAX), F(CONTACT_K) * over) * solid
            # ... but joined ones are drawn into the cleft between them; a wide one does not hold
            a = over * F(1.0 / JUNCTION_REACH)
            a = a * a
            closing = join * F(junction[i, v]) * over / (one + a * a) if over > F(-SENSE) else zero
            VEL[v] = (vel * damp if vel > zero else vel) - (apart if over > zero else closing)
        near_x, near_y, keep_out = F(nx), F(ny), F(nuc_r + NUC_MARGIN)
        for v in range(nv):
            # the cortex cannot cut into the nucleus
            room = near_x * COS[v] + near_y * SIN[v] + keep_out - R[v + 2]
            VEL[v] += F(3.0) * max(room, zero) + F(CORTEX / (0.5 * CUSHION)) * max(room + F(CUSHION), zero)
        slack, inv_dth = F(0.25 / dt), F(1.0 / _DTH)
        for v in range(nv):
            # upwind slope (Godunov): the edge may be steep, it must not ring
            vel, rv, rp, rm = VEL[v], R[v + 2], R[v + 3], R[v + 1]
            g = max(rp - rv, rm - rv, zero) if vel > zero else max(rv - rp, rv - rm, zero)
            room = slack * g                  # (see the note on step size below)
            g *= inv_dth / rv
            extra = vel * (np.sqrt(one + g * g) - one)
            vel += max(-room, min(room, extra))
            VEL[v] = vel / np.sqrt(one + vel * vel * F(1.0 / EDGE_VMAX ** 2))
        tense = F(LINE_TENSION * (1.0 + 45.0 * (1.0 - spread) ** 4))
        ruffly, most, cap = F(LINE_TENSION * 5.0 * drive), F(0.22 * _DTH * _DTH / dt), F(0.22 / dt)
        fvx, fvy, fstiff = F(vx), F(vy), F(stiff)
        for v in range(nv):
            rv, rp, rm = R[v + 2], R[v + 3], R[v + 1]
            d1 = (rp - rm) * F(0.5) * inv_dth
            smooth = FREE[v] * min((tense + ruffly * LA[v + 1]) / (rv * rv + d1 * d1), most)
            # lobes and tails have a broad base: a flank that runs straight at the nucleus fills up
            cliff = max(abs(rp - rv), abs(rm - rv)) * inv_dth / rv - F(STEEP)
            # Step size: everything that evens out neighbouring vertices must together move one by less than
            # the difference in a step, or the outline breaks up into teeth.
            even = min(smooth * inv_dth * inv_dth + F(FILL) * _ease32(cliff * F(1.0 / 3.0)), cap)
            curv = -smooth * (rv + F(2.0) * d1 * d1 / rv) + even * (rp + rm - F(2.0) * rv)
            # the cortex is stiff: it does not fold at the scale of the sampling (longer waves are not affected)
            curv -= fstiff * (R[v + 4] + R[v] - F(4.0) * (rp + rm) + F(6.0) * rv)
            VEL[v] += curv - (fvx * COS[v] + fvy * SIN[v]) + (fvy * COS[v] - fvx * SIN[v]) * d1 / rv
        cspin, sspin = np.cos(st[SPINDLE]), np.sin(st[SPINDLE])
        # cortical tension of a detached cell pulls it into a ball
        ball = np.sqrt(area / np.pi)
        k_ball = 1.0 - np.exp(-dt * 0.45 * (1.0 - spread) ** 2)
        for v in range(nv):
            r[i, v] += VEL[v] * dt + (ball - r[i, v]) * k_ball * (1.0 - hold[v])
        if cleave > 0.0:                  # the contractile ring and the spindle set the shape
            ring = 1.0 - np.exp(-dt * 7.0 * cleave * (1.0 + 4.0 * (form[i, F_SEP1] / form[i, F_LOBE1]) ** 2))
            for v in range(nv):
                goal = _two_lobes(_COS[v] * cspin + _SIN[v] * sspin, _SIN[v] * cspin - _COS[v] * sspin, form[i], st[TILT])
                r[i, v] += (goal - r[i, v]) * ring
        cx += vx * dt
        cy += vy * dt
        # 6. a gripped point does not slip: undo what the sampling smeared
        for k in range(N_ADH):
            a = adh[i, k]
            grip = _ease((a[2] - 0.35) / 0.4)
            if a[3] == 0.0 or grip <= 0.0:
                continue
            dx, dy = a[0] - cx, a[1] - cy
            rho = np.sqrt(dx * dx + dy * dy)
            t = fast_atan2(dy, dx) / _DTH
            if t < 0.0:
                t += nv
            v = int(t)
            f = t - v
            if v >= nv:
                v -= nv
            w = v + 1 if v + 1 < nv else 0
            miss = rho - (r[i, v] * (1.0 - f) + r[i, w] * f)
            if miss > 0.8:                 # the edge had slipped off before it gripped
                a[3] = LETTING_GO
            elif miss > 0.0:
                miss *= grip / ((1.0 - f) ** 2 + f * f)
                r[i, v] += miss * (1.0 - f)
                r[i, w] += miss * f

        # 7. new adhesions behind the edge, preferentially where it advances
        if n_free > 0 and spread > 0.5 and uniforms[i, 1] < 1.0 - np.exp(-ADH_ON * (1.0 + drive) * dt):
            phi = uniforms[i, 2] * _TWO_PI
            v = int(phi / _DTH) % nv
            if uniforms[i, 3 + N_ADH] < 0.04 + 0.96 * lamel[i, v] and press[i, v] < -0.5:
                rho = r[i, v] - ADH_INSET
                px, py = cx + rho * _COS[v], cy + rho * _SIN[v]
                clear = True
                slot = -1
                for k in range(N_ADH):
                    if adh[i, k, 3] == 0.0:
                        slot = k
                    elif (adh[i, k, 0] - px) ** 2 + (adh[i, k, 1] - py) ** 2 < ADH_SPACING ** 2:
                        clear = False
                if clear and slot >= 0:
                    a = adh[i, slot]
                    a[0], a[1], a[2], a[3], a[4] = px, py, 0.0, GRIP, 0.0

        # 8. bodies that would merge slide apart
        cx += shove[i, 0] * dt
        cy += shove[i, 1] * dt

        # 9. walls and sane limits
        w = cell_well[i]
        wx, wy = wells[w, 0], wells[w, 1]
        d, ex, ey = well_sdf(cx - wx, cy - wy, half, corner)
        near_wall = d + R_MAX * base > 0.0
        if near_wall and d + nuc_r + NUC_MARGIN > 0.0:
            push_in = d + nuc_r + NUC_MARGIN
            cx -= push_in * ex
            cy -= push_in * ey
        for v in range(nv):
            rv = min(max(r[i, v], 0.02 * base if cleave > 0.0 else 0.25 * base), R_MAX * base)
            if near_wall:
                for _ in range(3):
                    d, ex, ey = well_sdf(cx + rv * _COS[v] - wx, cy + rv * _SIN[v] - wy, half, corner)
                    if d <= 0.0:
                        break
                    rv -= d / max(0.35, ex * _COS[v] + ey * _SIN[v])
            r[i, v] = max(rv, 0.02 * base)

        velocities[i, 0] = (cx - centers[i, 0]) / dt
        velocities[i, 1] = (cy - centers[i, 1]) / dt
        centers[i, 0], centers[i, 1] = cx, cy

        # 10. the nucleus is dragged along behind the centroid and turns slowly
        kn = k_nuc
        tx = cx + gx - NUC_REAR * base * pstr * cp
        ty = cy + gy - NUC_REAR * base * pstr * sp
        nuc[i, 0] += (tx - nuc[i, 0]) * kn + shove[i, 0] * dt
        nuc[i, 1] += (ty - nuc[i, 1]) * kn + shove[i, 1] * dt
        nx, ny = nuc[i, 0] - cx, nuc[i, 1] - cy
        fx = fy = 0.0
        for v in range(0, nv, 6):
            room = nx * _COS[v] + ny * _SIN[v] + nuc_r + 0.6 * NUC_MARGIN - r[i, v]
            if room > 0.0:
                fx -= room * _COS[v]
                fy -= room * _SIN[v]
        if cleave <= 0.0:                  # a furrow passes between the chromatids, not through a nucleus
            back = min(1.0, 2.0 * dt) * _ease(st[AGE] / 6.0)         # chromatids start out at the poles
            nuc[i, 0] += fx * back
            nuc[i, 1] += fy * back
        follow = 1.0 - np.exp(-dt / 14.0) if st[STAGE] == INTERPHASE else 0.0
        st[NUC_ANG] += (0.5 * np.sin(2.0 * (st[AXIS] - st[NUC_ANG])) * follow * spread
                        + 0.02 * sq * normals[i, 3 + 2 * N_MODE])
        if st[STAGE] == MITOSIS:           # the chromosomes line up across the spindle ...
            d = _wrap(2.0 * (st[SPINDLE] + 0.5 * np.pi - st[NUC_ANG])) * 0.5
            st[NUC_ANG] += d * (1.0 - np.exp(-dt * 1.1 * _ease((st[CLOCK] - 4.0) / 6.0)))
        # ... which rocks until the chromatids are pulled apart
        st[SPINDLE] += 0.05 * sq * (1.0 - cleave) * normals[i, 4 + 2 * N_MODE]


@njit(cache=True, nogil=True, fastmath=True)
def attend(dt, state, drive, golgi, radii, rmax):
    """Slow things that need no thread: drive of the crawling machinery, direction of the Golgi, reach of the cells."""
    k, kg = 1.0 - np.exp(-dt / DRIVE_TAU), 1.0 - np.exp(-dt / 40.0)
    for i in range(state.shape[0]):
        state[i, DRIVE] += (drive[i] - state[i, DRIVE]) * k
        a = golgi[i, 0] + (np.cos(state[i, POL]) - golgi[i, 0]) * kg
        b = golgi[i, 1] + (np.sin(state[i, POL]) - golgi[i, 1]) * kg
        norm = max(np.sqrt(a * a + b * b), 1e-9)
        golgi[i, 0], golgi[i, 1] = a / norm, b / norm
        top = 0.0
        for v in range(radii.shape[1]):
            top = max(top, radii[i, v])
        rmax[i] = top


@njit(cache=True, nogil=True)
def tick(dt, state, signals, dice, room, cell_well, turnover, event):
    """Advance the clocks of life by ``dt`` and mark what is due: ``event[i]`` is 1 for a cell that starts to
    divide, 2 to die, 3 to pulse, 4 for one that splits in two, 5 for a corpse that is gone."""
    grow = 1.0 - np.exp(-dt / life.GROWTH_TAU)
    for i in range(state.shape[0]):
        s = state[i]
        event[i] = 0
        s[AGE] += dt
        s[GROWTH] += (1.0 - s[GROWTH]) * grow
        if s[STAGE] != INTERPHASE:
            s[CLOCK] += dt
            if s[STAGE] == MITOSIS and s[CLOCK] >= life.T_SPLIT:
                event[i] = 4
            elif s[STAGE] == DYING and s[CLOCK] >= life.T_GONE:
                event[i] = 5
        elif turnover > 0.0:
            divide = life.DIVIDE_RATE * room[cell_well[i]] * (1.0 - 0.5 * s[CROWD]) if s[GROWTH] > 0.9 else 0.0
            die = life.DEATH_RATE * (0.7 + 1.2 * s[CROWD])
            if dice[i, 0] < 1.0 - np.exp(-turnover * divide * dt):
                event[i] = 1
            elif dice[i, 1] < 1.0 - np.exp(-turnover * die * dt):
                event[i] = 2
            elif (dice[i, 2] < 1.0 - np.exp(-turnover * life.PULSE_RATE * dt) and signals[i, SIG_PULSE] > life.REFRACTORY
                    and np.isinf(signals[i, SIG_FIRE_AT])):
                event[i] = 3


@njit(cache=True, nogil=True)
def beyond_edge(xy, rows, centers, radii, out):
    """Distance (um) of the points ``xy`` from the edges of the cells in ``rows``, 0 inside."""
    for n in range(rows.shape[0]):
        i = rows[n]
        dx, dy = xy[n, 0] - centers[i, 0], xy[n, 1] - centers[i, 1]
        out[n] = max(np.sqrt(dx * dx + dy * dy) - _edge_radius(radii, i, fast_atan2(dy, dx)), 0.0)


def update_signalling(sig: np.ndarray, dt: float, normals: np.ndarray) -> None:
    """Advance the signalling state of all cells by ``dt`` (in place).

    Pathway activity ramps to 1 within ``ACTIVITY_RISE`` s of a light pulse and back to 0
    over ``ACTIVITY_DECAY`` s once pulses stop.  Migration responds faster than the
    reporter (the crawl drive decays with ``MOTILITY_TAU``), so a cell that stops being
    targeted comes to rest instead of overshooting.  The reporter follows the ramp
    sigmoidally: phosphorylation and shuttling start with a short delay and approach
    their end points gently, while start, half-way and end times are those of the
    ramp.  Endogenous pulses (``life.py``) add to it, and on top comes a per-cell baseline
    fluctuation (OU process, ~10 s).  ``normals``: one standard normal draw per cell.
    """
    since = sig[:, SIG_SINCE]
    since += dt
    act = sig[:, SIG_ACTIVITY]
    act[:] = np.where(since <= ACTIVITY_RISE + 1e-9, np.minimum(1.0, act + dt / ACTIVITY_RISE),
                      np.maximum(0.0, act - dt / ACTIVITY_DECAY))
    sig[:, SIG_MOTILITY] = np.exp(-since / MOTILITY_TAU)
    sig[:, SIG_PULSE] += dt
    noise = sig[:, SIG_NOISE]
    keep = np.exp(-dt / KTR_NOISE_TAU)
    noise *= keep
    noise += KTR_NOISE_STD * np.sqrt(1.0 - keep * keep) * normals
    shuttled = act * act * (3.0 - 2.0 * act)
    own = sig[:, SIG_PULSE_AMP] * life.pulse_shape(sig[:, SIG_PULSE])
    sig[:, SIG_KTR] = np.clip(1.0 - (1.0 - shuttled) * (1.0 - own) + KTR_BASE + noise, 0.0, 1.0)


# ------------------------------------------------------------- #
# Cell view and population
# ------------------------------------------------------------- #
class OptogeneticCell:
    """One cell: a view into its row of a :class:`Population`.

    A stimulated cell activates its signalling pathway (``activity`` rises to 1 within
    ``ACTIVITY_RISE`` s of a pulse and falls back over ``ACTIVITY_DECAY`` s once pulses
    stop; ``ktr`` is the rendered reporter state), ruffles where it is lit, and turns
    and migrates towards the light.

    ``id`` stays with a cell for life, while its row may change when others divide or die.
    A mother's id ends with her division; ``alive`` tells whether the cell still exists.
    """

    __slots__ = ("population", "id")
    ACTIVITY_RISE = ACTIVITY_RISE
    ACTIVITY_DECAY = ACTIVITY_DECAY
    angles = _ANG

    def __init__(self, population: "Population", cell_id: int):
        self.population = population
        self.id = int(cell_id)

    alive = property(lambda self: self.id in self.population.row_of)
    index = property(lambda self: self.population.row_of[self.id])
    seed = property(lambda self: int(self.population.seeds[self.index]))
    base_r = property(lambda self: float(self.population.form[self.index, F_BASE]))
    center = property(lambda self: self.population.centers[self.index])
    vel = property(lambda self: self.population.velocities[self.index])
    r = property(lambda self: self.population.radii[self.index])
    is_stimulated = property(lambda self: bool(self.population.lit[self.index]))
    # s since the last stimulation pulse
    _since_stim = property(lambda self: float(self.population.signals[self.index, SIG_SINCE]))
    # pathway activity in [0, 1] (the pure light response)
    activity = property(lambda self: float(self.population.signals[self.index, SIG_ACTIVITY]))
    # rendered reporter state: light response, endogenous pulses and baseline noise
    ktr = property(lambda self: float(self.population.signals[self.index, SIG_KTR]))
    # migration drive (decays faster than the reporter)
    motility = property(lambda self: float(self.population.signals[self.index, SIG_MOTILITY]))
    # direction of migration (rad)
    polarity = property(lambda self: float(self.population.state[self.index, POL]))
    # "interphase", "mitosis" or "dying"
    stage = property(lambda self: ("interphase", "mitosis", "dying")[int(self.population.state[self.index, STAGE])])

    @property
    def area(self) -> float:
        """Current spread area (um^2)."""
        return float(0.5 * _DTH * np.sum(self.r * self.r))

    @property
    def is_rounded(self) -> bool:
        """True while the cell is detached and rounded up (dividing or dying)."""
        return bool(self.population.state[self.index, SPREAD] < 0.5)

    @property
    def vertices_positions(self) -> np.ndarray:
        """Absolute outline points (um)."""
        return self.center + self.r[:, None] * np.column_stack([_COS, _SIN])

    def stimulate(self, mask: np.ndarray, origin=(0.0, 0.0), scale: float = 1.0) -> None:
        """Apply optogenetic stimulation from a light pattern, see :meth:`Population.illuminate`."""
        self.population.illuminate(np.array([self.index]), mask, origin, scale)


class Population:
    """State arrays of all cells, their time stepping, divisions and deaths.

    One row per living cell.  Daughters take the row of their mother and a new one at the end;
    the last row moves into the gap that a dead cell leaves.  ``ids`` names the cells for good.
    """

    FIBRE_LIFE = 9.0        # s: retraction fibres thin out and are cleared
    FIBRE_MAX_UM = 45.0     # length at which one has snapped
    WARMUP = 16.0           # s of crawling before t = 0, so that shapes have a history
    _CHUNK = 160            # fewer cells per thread are not worth the dispatch
    _PER_VERTEX = ("radii", "lamel", "sheet", "cil", "junction", "light", "light_target", "press")

    def __init__(self, centers, seeds, base_r, base_radius, cell_well, wells, half, corner, seed, turnover=1.0):
        n = self.n = len(centers)
        self.wells, self.half, self.corner = wells, float(half), float(corner)
        self.base_radius, self.turnover = float(base_radius), float(turnover)
        self.angles = _ANG
        self.rng = np.random.default_rng(seed + 7100)
        self.sig_rng = np.random.default_rng(seed + 500)
        self.life_rng = np.random.default_rng(seed + 7200)
        rng = np.random.default_rng(seed + 7000)
        self.time = 0.0
        self.version = 0                    # changes when cells are born or lost

        cap = max(n + 8, int(1.1 * life.CAPACITY * n))
        zeros = lambda *shape, dtype=np.float64: np.zeros((cap, *shape), dtype)
        self._store = {
            "centers": zeros(2), "velocities": zeros(2), "nuc": zeros(2), "golgi_dirs": zeros(2), "shove": zeros(2),
            "traits": zeros(N_TRAIT), "state": zeros(N_STATE), "signals": zeros(N_SIG), "form": zeros(N_FORM),
            "released": zeros(3), "modes": zeros(N_MODE, 2), "adh": zeros(N_ADH, 5), "tex": zeros(2),
            "cell_well": zeros(dtype=np.int64), "seeds": zeros(dtype=np.int64), "ids": zeros(dtype=np.int64),
            "kin": zeros(dtype=np.int64),       # the organelles, handed down unchanged
            "clone": zeros(dtype=np.int64),     # what a mother's chromosomes and round shape look like; shared by her daughters
            "lit": zeros(dtype=bool), "radii": zeros(N_VERT), **{name: zeros(N_VERT, dtype=np.float32) for name in self._PER_VERTEX[1:]},
        }
        self._bind()
        self.centers[:], self.seeds[:], self.cell_well[:], self.ids[:] = centers, seeds, cell_well, np.arange(n)
        self.clone[:] = 2 * self.seeds
        self.kin[:] = self.seeds
        self.next_id = n
        self.row_of = {i: i for i in range(n)}
        self.lineage: list[tuple] = []      # (time, "division", mother, daughter, daughter) or (time, "death", cell)
        self.seeded = np.bincount(self.cell_well, minlength=len(wells))

        self._draw_traits(rng, self.traits, np.asarray(base_r))
        s, t = self.state, self.traits
        self.signals[:, SIG_SINCE] = self.signals[:, SIG_PULSE] = self.signals[:, SIG_FIRE_AT] = np.inf
        self.signals[:, SIG_KTR] = KTR_BASE
        self.modes[:] = rng.standard_normal((n, N_MODE, 2))
        self.tex[:] = rng.uniform(0.0, 96.0, (n, 2))
        s[:, POL] = rng.uniform(0.0, _TWO_PI, n)
        s[:, MOT], s[:, AREA_OU] = rng.standard_normal((2, n))
        s[:, AXIS] = s[:, POL] + rng.normal(0.0, 0.3, n)
        s[:, NUC_ANG] = s[:, AXIS] + rng.normal(0.0, 0.4, n)
        s[:, ROUND_TARGET] = s[:, SPREAD] = 1.0
        s[:, AGE] = 1e3
        s[:, TEMPO] = 1.0
        s[:, LEAN], s[:, TILT] = rng.uniform(-1.0, 1.0, (2, n))
        s[:, GROWTH] = np.clip(1.0 - 0.45 * rng.random(n) ** 3, BIRTH_MIN, 1.0)
        if self.turnover > 0.0:             # a culture in full swing: some cells are already at it when we arrive
            k = min(self.turnover, 5.0)
            u = rng.random(n)
            p_div, p_die = k * 26.0 * life.DIVIDE_RATE, k * 38.0 * life.DEATH_RATE
            for stage, some, span in ((MITOSIS, u < p_div, 26.0), (DYING, (u > p_div) & (u < p_div + p_die), 38.0)):
                s[some, STAGE] = stage
                s[some, CLOCK] = rng.uniform(0.0, span, some.sum()) - self.WARMUP
            s[:, SPINDLE] = s[:, AXIS]
        self._shape_up()

        ca = np.cos(_ANG[None, :] - s[:, AXIS, None])
        asp = 1.0 + 0.35 * t[:, ELONG, None]
        size = 0.94 * np.sqrt(self.form[:, F_AREA] / np.pi)
        self.radii[:] = size[:, None] * np.sqrt(asp) / np.sqrt(ca * ca + asp * asp * (1.0 - ca * ca))
        self.nuc[:] = self.centers
        self.golgi_dirs[:] = np.column_stack([np.cos(s[:, POL]), np.sin(s[:, POL])])
        self.fibre_xy = np.zeros((0, 2))
        self.fibre_cell = np.zeros(0, dtype=np.int64)
        self.fibre_age = np.zeros(0)
        self.bridges = np.zeros((0, 3))     # (id, id, age) of sisters that are still connected

        turnover, self.turnover = self.turnover, 0.0
        for _ in range(int(round(self.WARMUP / MAX_DT))):
            self._crawl(MAX_DT)
            self._live(MAX_DT)
        self.turnover = turnover
        self.time = 0.0
        for i in np.flatnonzero((s[:, STAGE] == DYING) & (s[:, CLOCK] < life.WAVE_ONSET)):
            self._alarm(i, life.WAVE_ONSET - s[i, CLOCK])

    def _draw_traits(self, rng, t, base_r) -> None:
        """Adult size, habits and expression of polyclonal cells: broad distributions, few outliers."""
        n = len(t)
        t[:, BASE_R] = base_r
        t[:, AREA0] = np.pi * np.square(base_r) * np.clip(np.exp(rng.normal(0.36, 0.38, n)), 0.95, 3.6)
        t[:, ELONG] = rng.gamma(2.2, 0.55, n).clip(0.1, 2.6)       # few spindles, many polygons
        t[:, VIGOUR] = rng.uniform(-0.25, 0.45, n)
        t[:, GRIP_LIFE] = np.exp(rng.normal(0.15, 0.55, n))
        t[:, COHESION] = rng.beta(2.4, 1.3, n)                     # most stick together, some are loners
        nuc_r = 0.38 * (0.45 * base_r + 0.55 * self.base_radius) * np.exp(rng.normal(0.0, 0.07, n))
        aspect = np.sqrt(rng.uniform(1.10, 1.62, n))
        t[:, NUC_A], t[:, NUC_B] = nuc_r * aspect, nuc_r / aspect
        t[:, EXPR_H2B] = np.exp(rng.normal(0.0, 0.28, n)).clip(0.58, 1.6)
        t[:, EXPR_FGFR] = np.exp(rng.normal(0.0, 0.45, n)).clip(0.36, 2.0)
        t[:, EXPR_KTR] = np.exp(rng.normal(0.0, 0.36, n)).clip(0.48, 1.6)

    # ── rows ─────────────────────────────────────────────────────────────

    def _bind(self) -> None:
        """Expose the rows in use as plain arrays."""
        for name, a in self._store.items():
            setattr(self, name, a[:self.n])
        self.version += 1

    def _new_row(self) -> int:
        k = self.n
        if k == len(self._store["ids"]):
            for name, a in self._store.items():
                self._store[name] = np.concatenate([a, np.zeros((max(8, k // 4), *a.shape[1:]), a.dtype)])
        self.n += 1
        self._bind()
        return k

    def _drop_row(self, k: int) -> None:
        last = self.n - 1
        keep = self.fibre_cell != k
        self.fibre_xy, self.fibre_cell, self.fibre_age = self.fibre_xy[keep], self.fibre_cell[keep], self.fibre_age[keep]
        del self.row_of[int(self.ids[k])]
        if k != last:
            for a in self._store.values():
                a[k] = a[last]
            self.row_of[int(self.ids[k])] = k
            self.fibre_cell[self.fibre_cell == last] = k
        self.n = last
        self._bind()

    # ── time ─────────────────────────────────────────────────────────────

    def step(self, dt: float) -> None:
        n_sub = max(1, int(np.ceil(dt / MAX_DT - 1e-9)))
        for _ in range(n_sub):
            h = dt / n_sub
            self._crawl(h)
            self._live(h)
            self._fire()
            update_signalling(self.signals, h, self.sig_rng.standard_normal(self.n))

    def _shape_up(self) -> None:
        t, s = self.traits, self.state
        life.body_form(t[:, BASE_R], t[:, AREA0], s[:, GROWTH], s[:, STAGE], s[:, CLOCK], s[:, AGE], s[:, SPREAD],
                       s[:, LEAN], s[:, TILT], self.form)

    def _run(self, kernel, *args) -> None:
        """Run a row-wise kernel, split over threads for large populations."""
        parallel_ranges(self.n, kernel, *args, min_per_worker=self._CHUNK)

    def _crawl(self, dt: float) -> None:
        if not self.n:
            return
        s = self.state
        rmax = np.empty(self.n)
        attend(dt, s, self.signals[:, SIG_MOTILITY], self.golgi_dirs, self.radii, rmax)
        grid = build_grid(self.centers, 2.0 * float(rmax.max()) + SENSE + 1.0)
        self._run(sense_contacts, self.centers, self.radii, rmax, self.form, self.cell_well,
                  self.press, self.shove, *grid)
        normals = self.rng.standard_normal((self.n, 5 + 2 * N_MODE), dtype=np.float32)
        uniforms = self.rng.random((self.n, 4 + N_ADH), dtype=np.float32)
        self._run(crawl, dt, self.centers, self.velocities, self.radii, self.lamel, self.sheet,
                  self.cil, self.junction, self.light, self.light_target, self.press, self.shove, self.modes,
                  self.adh, self.nuc, s, self.traits, self.form, normals, uniforms, self.wells,
                  self.cell_well, self.half, self.corner, self.released)
        self._update_fibres(dt)

    # ── division and death ───────────────────────────────────────────────

    def _live(self, dt: float) -> None:
        """Advance the life cycle: growth, new divisions and deaths, births and removals."""
        s = self.state
        self.time += dt
        dice, room = np.empty((0, 3)), np.empty(0)
        if self.turnover > 0.0:
            dice = self.life_rng.random((self.n, 3))
            count = np.bincount(self.cell_well, minlength=len(self.wells))
            room = np.clip((life.CAPACITY - count / np.maximum(self.seeded, 1)) / (life.CAPACITY - 1.0), 0.0, 1.5)
        event = np.empty(self.n, np.int64)
        tick(dt, s, self.signals, dice, room, self.cell_well, self.turnover, event)
        for i in np.flatnonzero((event > 0) & (event < 4)):
            if event[i] == 1:
                s[i, STAGE], s[i, CLOCK] = MITOSIS, 0.0
                s[i, SPINDLE] = s[i, AXIS] + 0.35 * (self.life_rng.random() - 0.5)
                s[i, LEAN], s[i, TILT] = self.life_rng.uniform(-1.0, 1.0, 2)
                s[i, TEMPO] = self.life_rng.uniform(0.9, 1.25)
                self.clone[i] = 2 * self.seeds[i]           # (the last bit tells her daughters apart)
            elif event[i] == 2:
                s[i, STAGE], s[i, CLOCK] = DYING, 0.0
                self._alarm(i, life.WAVE_ONSET)
            else:
                self.signals[i, SIG_FIRE_AT], self.signals[i, SIG_ROW] = self.time, life.WAVE_ROWS
        s[:, ROUND_TARGET] = (s[:, STAGE] == INTERPHASE) | (s[:, CLOCK] < 0.0)
        for i in np.flatnonzero(event == 4):
            self._divide(int(i))
        for i in np.flatnonzero(event == 5)[::-1]:
            self.lineage.append((self.time, "death", int(self.ids[i])))
            self._drop_row(int(i))
        self._shape_up()

    def _divide(self, k: int) -> None:
        """Replace the dumbbell in row ``k`` by its two halves."""
        rng = self.life_rng
        mother, outline = int(self.ids[k]), self.radii[k].copy()
        c, spindle = self.centers[k].copy(), float(self.state[k, SPINDLE])
        u = np.array([np.cos(spindle), np.sin(spindle)])
        form, lean, tilt = self.form[k].copy(), float(self.state[k, LEAN]), float(self.state[k, TILT])
        gaps = chromatid_offset(self.form[k:k + 1], self.state[k:k + 1])[0]
        rim = outline[:, None] * np.column_stack([_COS, _SIN])
        fibres = np.flatnonzero(self.fibre_cell == k)
        side = ((self.fibre_xy[fibres] - c) * u).sum(axis=1)
        j = self._new_row()
        for a in self._store.values():
            a[j] = a[k]
        self.fibre_cell[fibres[side < 0.0]] = j
        pair = []
        for row, sign, sep, lobe, gap in ((k, 1.0, form[F_SEP1], form[F_LOBE1], gaps[0]), (j, -1.0, form[F_SEP2], form[F_LOBE2], gaps[1])):
            centre = c + sign * sep * u
            half = rim[(rim * (sign * u)).sum(axis=1) > 0.0] - sign * sep * u
            phi = np.arctan2(half[:, 1], half[:, 0]) % _TWO_PI
            order = np.argsort(phi)
            seen = np.interp(_ANG, phi[order], np.hypot(half[:, 0], half[:, 1])[order], period=_TWO_PI)
            # the side of the furrow was hardly sampled from the middle of the mother: there it is a disc ...
            away = life.ease(np.cos(_ANG - spindle) * sign, -0.90, -0.60)
            seen = lobe + (seen - lobe) * away
            # ... cut off by the new membrane between the sisters
            ca, sa = np.cos(_ANG - spindle), np.sin(_ANG - spindle)
            facing, cut = sign * ca < -1e-3, seen
            for _ in range(12):
                wall = (seam(cut * sa, 0.5 * (form[F_LOBE1] + form[F_LOBE2]), lean, tilt) - sign * sep) / np.where(facing, ca, 1.0)
                cut = np.where(facing, np.clip(0.5 * (cut + wall), 0.3 * lobe, seen), seen)
            self.radii[row] = cut
            self.centers[row] = centre
            self.tex[row] += c + sign * gap * u - self.nuc[row]          # the texture stays where it is
            self.nuc[row] = c + sign * gap * u
            for name in self._PER_VERTEX[1:]:
                getattr(self, name)[row] = 0.0
            self.adh[row] = 0.0
            self.velocities[row] = 0.0
            self.modes[row] = rng.standard_normal((N_MODE, 2))
            t, s = self.traits[row], self.state[row]
            ball, spread_area = np.pi * lobe * lobe, t[AREA0]
            inherited = t[EXPR_H2B:].copy()
            fresh = np.zeros((1, N_TRAIT))
            self._draw_traits(rng, fresh, 0.5 * (t[BASE_R] + self.base_radius * rng.uniform(0.76, 1.24, 1)))
            fresh[0, AREA0] = np.sqrt(spread_area * fresh[0, AREA0])
            t[:] = fresh[0]
            # start with the size at which a round cell is as large as the half it comes from
            adult = life.ROUND_AREA * t[AREA0] / np.sqrt(life.flatness(t[BASE_R], t[AREA0]))
            t[AREA0] *= max(1.0, ball / adult) ** 2
            s[GROWTH] = min(1.0, ball / adult)
            t[EXPR_H2B:] = inherited                # sisters keep the expression level of the clone
            s[STAGE], s[CLOCK], s[AGE], s[ROUND_TARGET] = INTERPHASE, 0.0, 0.0, 1.0
            s[TEMPO] = rng.uniform(0.60, 1.35)              # one sister is quicker on her feet than the other
            s[NUC_ANG] = spindle + 0.5 * np.pi
            s[SPINDLE] = np.arctan2(sign * u[1], sign * u[0])           # away from the sister
            s[POL] = np.arctan2(sign * u[1], sign * u[0]) + rng.normal(0.0, 0.5)
            s[AXIS], s[POL_STR] = s[POL], 0.4
            self.seeds[row] = rng.integers(1 << 31)
            self.clone[row] += sign < 0
            self.ids[row] = self.next_id
            self.row_of[self.next_id] = row
            pair.append(self.next_id)
            self.next_id += 1
        del self.row_of[mother]
        self.version += 1
        self.bridges = np.vstack([self.bridges, [pair[0], pair[1], 0.0]])
        self.lineage.append((self.time, "division", mother, *pair))

    # ── ERK pulses ───────────────────────────────────────────────────────

    def _alarm(self, i: int, delay: float) -> None:
        """The dying cell ``i`` makes its neighbours fire after ``delay``."""
        self._pass_on(i, self.time + delay, 1)

    def _pass_on(self, i: int, t: float, row: int) -> None:
        sig = self.signals
        d = np.hypot(*(self.centers - self.centers[i]).T)
        near = ((d < life.WAVE_REACH) & (self.cell_well == self.cell_well[i]) & (self.state[:, STAGE] == INTERPHASE)
                & (sig[:, SIG_PULSE] > life.REFRACTORY) & np.isinf(sig[:, SIG_FIRE_AT]))
        near[i] = False
        k = np.flatnonzero(near)
        k = k[self.life_rng.random(len(k)) < (1.0, 0.85, 0.6)[row - 1]]
        a, b = life.WAVE_DELAY
        sig[k, SIG_FIRE_AT] = t + a * np.exp(self.life_rng.normal(0.0, 0.3, len(k))) + b * d[k]
        sig[k, SIG_ROW] = row

    def _fire(self) -> None:
        sig = self.signals
        for i in np.flatnonzero(sig[:, SIG_FIRE_AT] <= self.time):
            t, row = sig[i, SIG_FIRE_AT], int(sig[i, SIG_ROW])
            sig[i, SIG_FIRE_AT] = np.inf
            if self.state[i, STAGE] == INTERPHASE:
                sig[i, SIG_PULSE], sig[i, SIG_PULSE_AMP] = self.time - t, self.life_rng.uniform(0.6, 1.0)
                if row < life.WAVE_ROWS:
                    self._pass_on(int(i), t, row + 1)

    # ── light ────────────────────────────────────────────────────────────

    def illuminate(self, rows: np.ndarray, mask: np.ndarray, origin=(0.0, 0.0), scale: float = 1.0) -> None:
        """Optogenetic stimulation of the cells in ``rows`` by a light pattern.

        ``mask`` is the pattern *as projected on the sample*, in camera sensor pixels.
        ``origin`` is the world position of sensor pixel (0, 0) and ``scale`` the number
        of sensor pixels per um.  Light anywhere on the cell activates the pathway;
        light on one side of it also gives a direction.
        """
        rows = np.asarray(rows, dtype=np.int64)
        self.lit[rows] = False
        if mask is None or not len(rows) or not mask.any():
            return
        h, w = mask.shape
        depth = np.array([1.0, 0.7, 0.35, 0.0])[None, :, None]         # from the edge to the centre
        x = (self.centers[rows, 0][:, None, None] + depth * (self.radii[rows] * _COS)[:, None, :] - origin[0]) * scale
        y = (self.centers[rows, 1][:, None, None] + depth * (self.radii[rows] * _SIN)[:, None, :] - origin[1]) * scale
        inside = (x >= -0.5) & (y >= -0.5) & (x < w - 0.5) & (y < h - 0.5)
        xi, yi = np.clip(np.rint(x), 0, w - 1).astype(int), np.clip(np.rint(y), 0, h - 1).astype(int)
        hits = inside & (mask[yi, xi] > 0)                              # (cell, depth, direction)
        on = hits.any(axis=(1, 2))
        rows, hits = rows[on], hits[on]
        self.lit[rows] = True
        self.signals[rows, SIG_SINCE] = 0.0        # pulse received: activity starts rising

        # Mean direction of the lit part of the edge: zero under uniform light (which
        # activates without steering), at most 1/pi with half of the edge lit
        edge = np.where(hits[:, 0].any(axis=1)[:, None], hits[:, 0], hits[:, 1])
        g = np.column_stack([(edge * _COS).sum(axis=1), (edge * _SIN).sum(axis=1)]) / N_VERT
        mag = np.hypot(g[:, 0], g[:, 1])
        gain = np.where(mag > 0.04, np.minimum(1.0, 3.2 * mag) / np.maximum(mag, 1e-9), 0.0)
        self.state[rows, CUE_TX], self.state[rows, CUE_TY] = gain * g[:, 0], gain * g[:, 1]
        self.light_target[rows] = hits[:, 0] | hits[:, 1]

    # ── threads ──────────────────────────────────────────────────────────

    def _update_fibres(self, dt: float) -> None:
        """Retraction fibres: membrane tethers from old adhesions to the receding edge."""
        rounding = self.state[self.fibre_cell, ROUND_TARGET] < 0.5
        self.fibre_age += dt * np.where(rounding, 0.3, 1.0)          # those of a round cell hold it in place
        keep = (self.fibre_age < self.FIBRE_LIFE) & (self.fibre_length() < self.FIBRE_MAX_UM)
        new = np.flatnonzero(self.released[:, 2] > 0.0)
        if len(new) or not keep.all():
            self.fibre_xy = np.vstack([self.fibre_xy[keep], self.released[new, :2]])
            self.fibre_cell = np.concatenate([self.fibre_cell[keep], new])
            self.fibre_age = np.concatenate([self.fibre_age[keep], np.zeros(len(new))])
        if len(self.bridges):
            self.bridges[:, 2] += dt
            alive = np.array([a in self.row_of and b in self.row_of for a, b, _ in self.bridges])
            self.bridges = self.bridges[alive & (self.bridges[:, 2] < life.BRIDGE_LIFE)]

    def edge_towards(self, rows: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Outline radius (um) of the cells in ``rows`` in the direction of the points ``xy``."""
        d = xy - self.centers[rows]
        t = (np.arctan2(d[:, 1], d[:, 0]) / _DTH) % N_VERT
        k = t.astype(int) % N_VERT
        f = t - np.floor(t)
        return self.radii[rows, k] * (1 - f) + self.radii[rows, (k + 1) % N_VERT] * f

    def fibre_length(self) -> np.ndarray:
        """Distance (um) from each fibre's anchor to the cell edge in its direction."""
        out = np.empty(len(self.fibre_cell))
        beyond_edge(self.fibre_xy, self.fibre_cell, self.centers, self.radii, out)
        return out

    def fibre_strength(self) -> np.ndarray:
        """Visibility 0..1; fades with age and with stretch, reaching 0 before removal."""
        a = np.clip(1.0 - self.fibre_age / self.FIBRE_LIFE, 0.0, 1.0)
        s = np.clip(1.0 - self.fibre_length() / self.FIBRE_MAX_UM, 0.0, 1.0)
        return a * a * (3 - 2 * a) * s * s * (3 - 2 * s)


BIRTH_MIN = 0.5


def chromatid_offset(form: np.ndarray, state: np.ndarray) -> np.ndarray:
    """(n, 2) distances (um) of the two separating sets of chromatids from the middle of a dividing cell."""
    q = life.segregation(state[:, STAGE], state[:, CLOCK])[:, None]
    early = 0.40 * form[:, F_ROUND] * (1.0 - life.furrow(state[:, STAGE], state[:, CLOCK]))
    return q * (early[:, None] + 1.10 * form[:, [F_SEP1, F_SEP2]])
