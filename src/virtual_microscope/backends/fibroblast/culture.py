"""Mechanics of crawling fibroblasts: one adhesion-and-fibre state per cell.

Everything that the microscope shows is derived from the state advanced here.

* **Focal adhesions** are pegs fixed to the glass.  Nascent ones appear just behind the
  protruding edge; most vanish within minutes, some grow under tension.  The cell moves
  over them.  At the end of their life they weaken, creep inwards a little and disappear.
* **Outline**: a closed membrane contour under line tension and contractile pressure
  (Bischofs & Schwarz) that is held only by the pegs.  Free edges therefore hang as concave
  arcs between adhesions, tails are drawn out while a rear peg holds, and retract when it
  gives way.
* **Lamellipodium**: signalling activity nucleates a branched actin network at the membrane.
  Its density there pushes the edge.  The network keeps its place on the glass while the edge
  advances, slides rearwards where the edge is stalled, and falls apart within a minute or two,
  which sets the depth of the band.
* **Stress fibres** are strung between pegs: ventral and cap fibres between two, dorsal
  fibres between one and a transverse arc.  Arcs form behind the lamellipodium and flow
  rearwards.  A fibre never moves with the cell; when an anchor is lost it slackens, thins,
  shortens and fades, while others assemble elsewhere.  A map of tension, set by the free
  flanks and the course of the cell, tells which way they run: along arms and tails, fanning
  out towards the front.  Fibres in line with it are loaded and last, others thin out and
  dissolve sooner.  In return the fibres and a slender shape steady the direction of travel.
* **Nucleus, vesicles and mitochondria** are free bodies dragged along by the cytoplasm.
* **Perturbations** only change rates: polymerisation, contractility, turnover, and which
  directions are favourable (cyclic strain destabilises adhesions pulled along its axis).

Growth and decay pass through two first-order filters in series, so that every intensity
starts and ends with zero slope.  Distances are um, times are steps (about one minute).
"""

from __future__ import annotations

import math
from collections import namedtuple

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.threading_utils import parallel_ranges

# ── Capacities ───────────────────────────────────────────────────────────────
MAX_P = 420       # contour nodes per cell
MAX_FA = 150      # adhesions per cell
MAX_FIB = 110     # stress fibres and arcs per cell
N_NODE = 14       # nodes per fibre
MAX_STRAND = 90   # filopodia and retraction fibres per cell
MAX_TRACE = 40    # remnants that a cell leaves on the glass
MAX_BLEB = 9      # blebs of a dividing or dying cell
N_CHROM = 40      # chromosomes
MAX_RUF = 7       # dorsal ruffles per cell
N_ORG = 190       # vesicles, lipid droplets and mitochondria per cell
N_FORM = 9        # nuclear outline harmonics 2..5 (cos, sin) and envelope relief
N_NUCL = 6        # nucleoli per nucleus, at most
N_SPOT = 16       # chromocentres per nucleus
N_BIN = 40        # angular bins of the lamellipodial activity noise ...
N_FINE = 72       # ... and of the small-scale raggedness of the leading edge

N_NET = 10        # layers of branched actin behind the membrane ...
NET_DX = 0.70     # ... and their spacing (um)
NET_SLIP = N_NET  # columns of the network array that hold its rearward speed over the glass ...
NET_VEL = N_NET + 1   # ... and the speed of the membrane along its outward normal
N_COL = N_NET + 2

SUBSTEP = 0.55    # longest internal time step
GRID = 1.5        # spacing of the coarse shape fields
FIELD_DT = 1.0    # interval at which the coarse shape fields are refreshed
WIN = 176         # width of the coarse window around each cell
DIR_STEP = 5      # spacing of the map of fibre directions, in units of GRID ...
DIR_WIN = WIN // DIR_STEP + 2   # ... and its width

# ── Per-cell scalars ─────────────────────────────────────────────────────────
(NX, NY, NVX, NVY, NANG, NSPIN, POL, POLV, AREA0, SPEED, MOOD, AREA, CX, CY, AXIS, ELONG,
 FAN, LEAD, FIB_TARGET, NRX, NRY, KX, KY, TRAIL, ISO, SIZE, PULL, PULLW,
 FIBX, FIBY, FRX, FRY, FLOW,
 LIVE, CID, MOTHER, AGE, PHASE, PTIME, WAIT, ROUNDG, ROUND, CONDG, COND, TWIN, SEP, SEPA, SEPV,
 FUR, BLEB, LIFT, NSC, GROWN, DRX, DRY, ARM1, ARM2, ARMW, NC) = range(59)

# ── Cell cycle ───────────────────────────────────────────────────────────────
INTERPHASE, ROUNDING, METAPHASE, ANAPHASE, RESPREAD, DYING, ADRIFT = range(7)
PHASES = "interphase", "rounding", "metaphase", "cytokinesis", "respreading", "dying", "detached"

# ── Focal adhesion fields ────────────────────────────────────────────────────
(A_ON, A_X, A_Y, A_AX, A_AY, A_S, A_G, A_M, A_AGE, A_LIFE, A_ANG, A_OFF, A_UID, A_LOAD,
 A_TETHER, A_PEAK, A_BORN, NA) = range(18)

# ── Fibre fields ─────────────────────────────────────────────────────────────
VENTRAL, DORSAL, CAP, ARC = 1, 2, 3, 4
(F_KIND, F_A, F_B, F_AU, F_BU, F_M, F_G, F_W, F_AGE, F_LIFE, F_E0, F_E1, F_SLACK, F_BOW,
 F_SIG, F_PH, F_UID, F_OFF, F_X0, F_Y0, F_X1, F_Y1, F_AX0, F_AY0, F_AX1, F_AY1,
 F_JOIN, F_JOINU, F_JNODE, F_BORN, NF) = range(31)

# ── Strands (filopodia, retraction fibres) ───────────────────────────────────
FILO, RETRACT = 1, 2
(S_KIND, S_X, S_Y, S_RX, S_RY, S_DX, S_DY, S_G, S_W, S_AGE, S_LIFE, S_BOW, S_LEN, S_THICK, NS) = range(15)

# ── Remnants on the glass: torn tethers and old anchorage sites ──────────────
(T_ON, T_X, T_Y, T_ANG, T_LEN, T_G, T_W, T_AGE, T_LIFE, NT) = range(10)

# ── Blebs: (angle seen from the cell centre, size, width, age, life) ─────────
(B_ON, B_ANG, B_SIZE, B_WID, B_AGE, B_LIFE, NB) = range(7)

# ── Chromosomes: position relative to the cell centre (um, axes of the glass) ─
(H_X, H_Y, H_Z, H_ANG, H_LEN, H_HU, H_HV, H_PT, H_PZ, H_JS, H_JT, H_TAU, H_LUMP, NH) = range(14)

# ── Ruffles ──────────────────────────────────────────────────────────────────
(R_ON, R_ANG, R_WID, R_D, R_V, R_G, R_W, R_AGE, R_LIFE, NR) = range(10)

# ── Organelles ───────────────────────────────────────────────────────────────
(O_X, O_Y, O_R, O_AMP, O_Z, O_ASPECT, O_ANG, O_JX, O_JY, O_VX, O_VY, O_TX, O_TY, O_LEFT,
 O_W, O_BEND, NO) = range(17)

# ── Environment: rates set by drugs, temperature and stretch ─────────────────
(E_POLY, E_CONTRACT, E_TURN, E_ASM, E_SHRINK, E_BRANCH, E_POLAR, E_STRAIN, E_SDIR, E_BIP,
 E_CLING, E_COLD, E_CLOCK, E_RIM, E_SPINDLE, E_RING, NE) = range(17)
ENV_REST = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])

# ── Contour mechanics ────────────────────────────────────────────────────────
LINE = 2.8          # line tension / drag (um^2 per step)
SIGMA = 0.20        # contractile pressure / drag (um per step); LINE / SIGMA = free arc radius
K_AREA = 0.9        # extra pressure per relative area excess
V_EDGE = 2.5        # speed of a fully active leading edge
COHERE = 8.0        # distance over which neighbouring stretches of the edge protrude together (um)
SHEET = 3.0         # extra tension across clefts of the lamellipodial rim, relative to LINE: they fill in
FRONT_BINS = 2.0    # angular width of an activity patch (noise bins)
PEG_IN, PEG_OUT = 1.0, 3.0   # an adhesion holds the membrane within this distance ...
HOLD_MIN, HOLD_FULL = 0.38, 0.78   # ... if it is strong enough; the membrane slips over weak ones
TETHERS = 0.30      # share of adhesions that outlast actin drugs and tether the branches
LOST = 0.15         # coarse occupancy at an adhesion from which the membrane has slipped off
MIN_WIDTH = 2.4     # a tail cannot get thinner than this
FACING = 6.0        # flanks closer than this watch each other
LENS = 40           # longest overlap of two flanks that is untangled (contour nodes)
NUC_CLEAR = 2.6     # cytoplasm left between nucleus and membrane
SPILL = 34.0        # cells may hang this far over the border of the simulated area
WORLD_PAD = 100     # coarse pixels of the dish map beyond each border
RESERVE = 460.0     # longest outline that still protrudes freely (um)
REACH = 90.0        # how far arms and tails extend from the nucleus (likewise)
AREA_MEAN = 3100.0  # spread area of an average cell (um^2)
DS = 1.7            # contour node spacing
CONTACT_GAIN = 1.1  # loss of protrusion on touching another cell
CORE = 0.70, 0.27   # occupancy (wide blur) at which a neighbour is felt, and span to full contact

# ── Mitosis and death ────────────────────────────────────────────────────────
R_ROUND = 11.4      # radius of a cell that has rounded up for division (um)
R_HALF = 9.1        # radius of a daughter at the moment they part
R_DEAD = 8.0        # shrunken dead cell
NECK = 3.5          # width at which the bridge between the daughters is cut
ROUND_PULL = 2.4    # restoring pressure of a rounded cell towards its volume (um per step)
FURROW = 6.5        # time in which the contractile ring closes
PLATE = 5.6         # radius of the metaphase plate (um)

# ── Branched actin and direction of travel ───────────────────────────────────
NET_RISE = 1.7      # time in which nucleation fills the front of the network
NET_LIFE = 1.7      # lifetime of the network behind the front
NET_BASE = 4.4      # depth beyond which it is taken apart faster: border to the lamella (um)
SHARE = 4.2         # distance over which the membrane spreads the push along the edge (um)
NET_BRACE = 0.50    # density just behind the membrane at which the network finds full hold on the glass
FLOW_CYCLE = 2.6    # rearward slip after which the filament pattern has been renewed (um)
TRAVEL_PULL = 0.50  # weight of the direction of travel against the cell shape in setting the traction axis
STEADY = 0.080      # rate at which a well aligned set of fibres turns polarity back to its axis
LENGTHWISE = 0.09  # rate at which polarity turns towards the long axis of a slender cell
FOLLOW = 0.030      # rate at which polarity turns towards the part of the edge that protrudes

# ── Adhesion life cycle ──────────────────────────────────────────────────────
FA_FRONT_RATE = 2.6      # nascent adhesions per step along an active front
FA_SIDE_RATE = 0.6      # adhesions per step along flanks and tail
FA_GROW, FA_DECAY = 3.2, 3.0   # filter time constants
FA_SLIP = 0.35           # inward creep of a yielding rear adhesion (um per step)
STRAIN_TURNOVER = 0.085  # extra release rate per 10 % strain along the pulling direction
STRAIN_BIAS = 2.4        # bias against new fibres along the strain axis, per 10 % strain

# ── Fibres ───────────────────────────────────────────────────────────────────
FIB_GROW, FIB_DECAY = 6.0, 4.0
FIB_RECOIL = 0.05        # fraction of a freed fibre that shortens per step
ALIGN_RANGE = 18.0       # stress fibres align with others within this distance (um)
OFF_AXIS_AGEING = 3.0    # extra ageing of a fibre that lies across the traction
ALIGN_CHECK = 0.12       # rate at which a fibre at odds with its surroundings is put to the test
FINE_FIBRE = 0.16        # mass up to which fibres may share an anchorage site
ARC_FLOW = 0.42          # rearward flow of transverse arcs (um per step)

UID_SPAN = 10 ** 9        # adhesions and fibres are numbered per cell from multiples of this
GRAIN_TAU = 9.0, 30.0, 22.0   # renewal times of the fine and coarse cytoplasmic texture and of fine bundles

State = namedtuple(
    "State",
    "c p act net cort con n fa fib fnode strand ruf org form nucl spots noise near wide ox oy world rs rc uid clock "
    "core trace bleb chrom dirs",
)


# ── Small helpers ────────────────────────────────────────────────────────────

@njit(cache=True, inline="always")
def _step01(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True)
def _uni(rs):
    """Uniform deviate from a splitmix64 stream (numba's own generator is global state)."""
    rs[0] = rs[0] + np.uint64(0x9E3779B97F4A7C15)
    z = rs[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _gau(rs):
    return math.sqrt(-2.0 * math.log(1.0 - _uni(rs))) * math.cos(2.0 * math.pi * _uni(rs))


@njit(cache=True, inline="always")
def _hit(rs, rate, h):
    """One Poisson event of the given rate within ``h``."""
    return rate > 0.0 and _uni(rs) < 1.0 - math.exp(-rate * h)


@njit(cache=True)
def _events(rs, rate, h):
    """Number of events of a Poisson process of the given rate within ``h``."""
    k, left = 0, h
    if rate > 1e-9:
        while True:
            left += math.log(1.0 - _uni(rs)) / rate
            if left < 0.0:
                break
            k += 1
    return k


@njit(cache=True)
def _sample(f, x, y):
    """Bilinear value and gradient (per grid unit) of a coarse field."""
    m = f.shape[0]
    x = min(max(x, 0.0), m - 1.001)
    y = min(max(y, 0.0), m - 1.001)
    i, j = int(x), int(y)
    u, v = x - i, y - j
    a, b, c, d = f[j, i], f[j, i + 1], f[j + 1, i], f[j + 1, i + 1]
    val = (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v
    return val, (b - a) * (1 - v) + (d - c) * v, (c - a) * (1 - u) + (d - b) * u


@njit(cache=True)
def _sample_world(f, x, y):
    h, w = f.shape
    x = min(max(x, 0.0), w - 1.001)
    y = min(max(y, 0.0), h - 1.001)
    i, j = int(x), int(y)
    u, v = x - i, y - j
    return (f[j, i] * (1 - u) + f[j, i + 1] * u) * (1 - v) + (f[j + 1, i] * (1 - u) + f[j + 1, i + 1] * u) * v


@njit(cache=True)
def _normals(p, n, nx, ny):
    """Outward unit normals of a counter-clockwise (positive shoelace) contour."""
    for i in range(n):
        a = i - 1 if i > 0 else n - 1
        b = i + 1 if i + 1 < n else 0
        tx, ty = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
        q = math.hypot(tx, ty) + 1e-9
        nx[i], ny[i] = ty / q, -tx / q


@njit(cache=True)
def _measure(c, p, n):
    """Area, centroid, long axis and elongation of the outline."""
    a = sx = sy = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        w = p[i, 0] * p[j, 1] - p[j, 0] * p[i, 1]
        a += w
        sx += (p[i, 0] + p[j, 0]) * w
        sy += (p[i, 1] + p[j, 1]) * w
    a *= 0.5
    gx, gy = sx / (6.0 * a), sy / (6.0 * a)
    xx = yy = xy = 0.0
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        x0, y0, x1, y1 = p[i, 0] - gx, p[i, 1] - gy, p[j, 0] - gx, p[j, 1] - gy
        w = x0 * y1 - x1 * y0
        xx += (x0 * x0 + x0 * x1 + x1 * x1) * w
        yy += (y0 * y0 + y0 * y1 + y1 * y1) * w
        xy += (x0 * y1 + 2 * x0 * y0 + 2 * x1 * y1 + x1 * y0) * w
    xx, yy, xy = xx / (12 * a), yy / (12 * a), xy / (24 * a)
    q = math.hypot(xx - yy, 2 * xy)
    c[AREA], c[CX], c[CY] = a, gx, gy
    c[AXIS] = 0.5 * math.atan2(2 * xy, xx - yy)
    c[ELONG] = q / (xx + yy)


# ── Outline ──────────────────────────────────────────────────────────────────

@njit(cache=True)
def _solve_ring(mu, d, x, n):
    """Solve ``x_i - mu_i (lo_i x_{i-1} - (lo_i + hi_i) x_i + hi_i x_{i+1}) = x_i^old`` in place.

    ``d`` holds the segment lengths; implicit line tension on a closed ring
    (cyclic tridiagonal system, Sherman-Morrison).
    """
    a = np.empty(n)
    b = np.empty(n)
    c = np.empty(n)
    for i in range(n):
        d1 = d[i]
        d0 = d[i - 1] if i > 0 else d[n - 1]
        s = 2.0 / (d0 + d1)
        a[i] = -mu[i] * s / d0
        c[i] = -mu[i] * s / d1
        b[i] = 1.0 - a[i] - c[i]
    alpha, beta = c[n - 1], a[0]
    gamma = -b[0]
    b[0] -= gamma
    b[n - 1] -= alpha * beta / gamma
    u = np.zeros(n)
    u[0], u[n - 1] = gamma, alpha
    cp = np.empty(n)
    cp[0] = c[0] / b[0]
    u[0] /= b[0]
    x[0, 0] /= b[0]
    x[0, 1] /= b[0]
    for i in range(1, n):
        m = 1.0 / (b[i] - a[i] * cp[i - 1])
        cp[i] = c[i] * m
        u[i] = (u[i] - a[i] * u[i - 1]) * m
        x[i, 0] = (x[i, 0] - a[i] * x[i - 1, 0]) * m
        x[i, 1] = (x[i, 1] - a[i] * x[i - 1, 1]) * m
    for i in range(n - 2, -1, -1):
        u[i] -= cp[i] * u[i + 1]
        x[i, 0] -= cp[i] * x[i + 1, 0]
        x[i, 1] -= cp[i] * x[i + 1, 1]
    den = 1.0 + u[0] + beta * u[n - 1] / gamma
    fx = (x[0, 0] + beta * x[n - 1, 0] / gamma) / den
    fy = (x[0, 1] + beta * x[n - 1, 1] / gamma) / den
    for i in range(n):
        x[i, 0] -= fx * u[i]
        x[i, 1] -= fy * u[i]


@njit(cache=True)
def _remesh(p, act, net, cort, con, n):
    """Keep node spacing near ``DS`` by inserting spline midpoints and dropping crowded nodes."""
    q = np.empty((MAX_P, 2))
    qa = np.empty((MAX_P, 3))
    qn = np.empty((MAX_P, N_COL))
    m = 0
    lx, ly = p[n - 1, 0], p[n - 1, 1]
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        near_prev = math.hypot(p[i, 0] - lx, p[i, 1] - ly)
        gap = math.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1])
        if near_prev < 0.55 * DS and near_prev + gap < 1.6 * DS and i > 0 and i < n - 1:
            continue
        if m >= MAX_P - 2:
            break
        q[m, 0], q[m, 1] = p[i, 0], p[i, 1]
        qa[m, 0], qa[m, 1], qa[m, 2] = act[i], cort[i], con[i]
        for a in range(N_COL):
            qn[m, a] = net[i, a]
        lx, ly = p[i, 0], p[i, 1]
        m += 1
        if gap > 1.45 * DS:
            k0 = i - 1 if i > 0 else n - 1
            k3 = j + 1 if j + 1 < n else 0
            for a in range(2):
                q[m, a] = (9.0 * (p[i, a] + p[j, a]) - p[k0, a] - p[k3, a]) / 16.0
            qa[m, 0] = 0.5 * (act[i] + act[j])
            qa[m, 1] = 0.5 * (cort[i] + cort[j])
            qa[m, 2] = 0.5 * (con[i] + con[j])
            for a in range(N_COL):
                qn[m, a] = 0.5 * (net[i, a] + net[j, a])
            lx, ly = q[m, 0], q[m, 1]
            m += 1
    for i in range(m):
        p[i, 0], p[i, 1] = q[i, 0], q[i, 1]
        act[i], cort[i], con[i] = qa[i, 0], qa[i, 1], qa[i, 2]
        for a in range(N_COL):
            net[i, a] = qn[i, a]
    return m


@njit(cache=True)
def _crosses(p, n, i, j):
    """Whether the outline segments starting at nodes ``i`` and ``j`` intersect."""
    k, l = (i + 1) % n, (j + 1) % n
    ax, ay, bx, by = p[i, 0], p[i, 1], p[k, 0], p[k, 1]
    cx, cy, dx, dy = p[j, 0], p[j, 1], p[l, 0], p[l, 1]
    if abs(cx - ax) + abs(cy - ay) > 6.0 * DS:
        return False
    s0 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    s1 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    if (s0 > 0.0) == (s1 > 0.0):
        return False
    s2 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    s3 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    return (s2 > 0.0) != (s3 > 0.0)


@njit(cache=True)
def _swap_flanks(p, n, i, i2, j2, j):
    """Exchange the strands ``i+1 .. i2`` and ``j2+1 .. j`` (indices modulo ``n``).

    Two flanks that have slid through each other trade places: the outline keeps its
    position on the glass, but neither side lies on the wrong side of the other any more.
    """
    na, nb = i2 - i, j - j2
    old_a, old_b = np.empty((na, 2)), np.empty((nb, 2))
    for k in range(na):
        old_a[k] = p[(i + 1 + k) % n]
    for k in range(nb):
        old_b[k] = p[(j2 + 1 + k) % n]
    for src, dst, first in ((old_b, old_a, i + 1), (old_a, old_b, j2 + 1)):
        m, w = len(dst), len(src)
        for k in range(m):
            u = (w - 1) * (1.0 - (k + 0.5) / m)
            u = min(max(u, 0.0), w - 1.0)
            q = min(int(u), max(w - 2, 0))
            r = min(q + 1, w - 1)
            for a in range(2):
                p[(first + k) % n, a] = src[q, a] + (src[r, a] - src[q, a]) * (u - q)


@njit(cache=True)
def _untangle(p, act, net, cort, con, room, n):
    """Repair an outline that crosses itself without moving it visibly."""
    i = 0
    repairs = 0
    while i < n and repairs < 12:
        found = -1
        # Only membranes that were close to each other can have met, apart from kinks of a few nodes
        j = i + 2
        end = n if repairs > 0 or min(room[i, 0], room[i, 1]) < FACING else min(i + 6, n)
        while j < end:
            # Distant stretches cannot cross this segment
            d = math.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1])
            if d > FACING:
                j += max(int((d - FACING) / (2.0 * DS)), 1)
                continue
            if not (i == 0 and j == n - 1) and _crosses(p, n, i, j):
                found = j
                break
            j += 1
        if found < 0:
            i += 1
            continue
        j = found
        repairs += 1
        # Flanks that overlap cross twice: look for the other end of the overlap
        partner = False
        for u in range(0, min(LENS, j - i - 2)):
            for v in range(0, min(LENS, j - i - 2 - u)):
                if u + v > 0 and _crosses(p, n, i + u, j - v):
                    _swap_flanks(p, n, i, i + max(u, 1), j - max(v, 1), j)
                    partner = True
                    break
            if partner:
                break
        if partner:
            continue
        # Otherwise seal the outline there and drop the smaller part
        inner = j - i
        if 2 * inner <= n:
            for k in range(j + 1, n):
                q = k - inner
                p[q, 0], p[q, 1] = p[k, 0], p[k, 1]
                act[q], cort[q], con[q] = act[k], cort[k], con[k]
                net[q] = net[k]
            n -= inner
        else:
            for k in range(inner):
                q = i + 1 + k
                p[k, 0], p[k, 1] = p[q, 0], p[q, 1]
                act[k], cort[k], con[k] = act[q], cort[q], con[q]
                net[k] = net[q]
            n = inner
    return n


@njit(cache=True)
def _facing_gaps(p, nx, ny, n, room):
    """Distance from every node to the nearest membrane that faces it, behind and in front."""
    # Stretches of eight nodes in a circle each: most pairs are ruled out together
    size = 8
    blocks = (n + size - 1) // size
    ring = np.empty((blocks, 3))
    for a in range(blocks):
        i0, i1 = a * size, min((a + 1) * size, n)
        x = y = r2 = 0.0
        for i in range(i0, i1):
            x += p[i, 0]
            y += p[i, 1]
        x /= i1 - i0
        y /= i1 - i0
        for i in range(i0, i1):
            r2 = max(r2, (p[i, 0] - x) ** 2 + (p[i, 1] - y) ** 2)
        ring[a, 0], ring[a, 1], ring[a, 2] = x, y, math.sqrt(r2)
    for a in range(blocks):
        for b in range(a, blocks):
            far = FACING + ring[a, 2] + ring[b, 2]
            if (ring[a, 0] - ring[b, 0]) ** 2 + (ring[a, 1] - ring[b, 1]) ** 2 > far * far:
                continue
            for i in range(a * size, min((a + 1) * size, n)):
                for j in range(max(b * size, i + 4), min((b + 1) * size, n)):
                    dx, dy = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
                    d2 = dx * dx + dy * dy
                    if d2 > FACING * FACING or nx[i] * nx[j] + ny[i] * ny[j] >= 0.0 or j - i > n - 4:
                        continue
                    d = math.sqrt(d2)
                    for k, off in ((i, dx * nx[i] + dy * ny[i]), (j, -dx * nx[j] - dy * ny[j])):
                        # Beside each other along the same strand is not opposite each other
                        if abs(off) > 0.6 * d:
                            q = 1 if off > 0.0 else 0
                            room[k, q] = min(room[k, q], abs(off))


@njit(cache=True)
def _pins(p, nx, ny, n, fa, cling, pin):
    """How firmly each contour node is held back by the adhesions just inside of it."""
    for i in range(n):
        pin[i] = 0.0
    for k in range(MAX_FA):
        s = fa[k, A_S]
        if fa[k, A_ON] == 0.0 or s < 0.02:
            continue
        hold = _step01((s - HOLD_MIN) / (HOLD_FULL - HOLD_MIN))
        if fa[k, A_TETHER] < TETHERS:
            hold = max(hold, cling * _step01(s / 0.12))
        x, y = fa[k, A_X], fa[k, A_Y]
        for i in range(n):
            dx, dy = p[i, 0] - x, p[i, 1] - y
            d2 = dx * dx + dy * dy
            if d2 < PEG_OUT * PEG_OUT and dx * nx[i] + dy * ny[i] > -0.6:
                g = hold * _step01((PEG_OUT - math.sqrt(d2)) / (PEG_OUT - PEG_IN))
                if g > pin[i]:
                    pin[i] = g


@njit(cache=True)
def _network_step(net, grow, n, env, h):
    """Age the branched network: new filaments enter at the membrane, older ones lie deeper.

    Depth is counted from the moving membrane, so everything recedes at the speed of
    polymerisation; that leaves the network at rest on the glass while the edge advances.
    """
    # Filaments also fall apart where the clock of a cold cell runs slowly
    wear = h / env[E_CLOCK] / NET_LIFE * (1.0 + 6.0 * env[E_TURN])
    keep = np.empty(N_NET)
    for a in range(N_NET):
        keep[a] = math.exp(-wear * (0.42 + 2.4 * _step01((a * NET_DX - NET_BASE + 1.0) / 2.0)))
    for i in range(n):
        d = grow[i] * h / NET_DX
        if net[i, 0] < 1e-3 and net[i, 1] < 1e-3:
            for a in range(1, N_NET):
                net[i, a] *= keep[a]
            continue
        for a in range(N_NET - 1, 0, -1):
            u = max(a - d, 0.0)
            q = int(u)
            net[i, a] = (net[i, q] + (net[i, min(q + 1, N_NET - 1)] - net[i, q]) * (u - q)) * keep[a]


@njit(cache=True)
def _outline_step(c, p, act, net, cort, con, n, fa, noise, env, core, ox, oy, world, wh, h, rs):
    nx = np.empty(n)
    ny = np.empty(n)
    pin = np.empty(n)
    grow = np.empty(n)                      # speed at which the network lengthens at the membrane
    mu = np.empty(n)
    seg = np.empty(n)
    _normals(p, n, nx, ny)
    _pins(p, nx, ny, n, fa, env[E_CLING], pin)
    ball = c[ROUND]                         # 0 spread ... 1 rounded up
    if ball > 0.0:
        for i in range(n):
            pin[i] *= 1.0 - 0.9 * ball

    a = math.exp(-h / (14.0 * (1.0 + 3.0 * env[E_BRANCH])))
    b = math.sqrt(1.0 - a * a)
    for k in range(N_BIN):
        noise[k] = noise[k] * a + b * _gau(rs)
    a = math.exp(-h / 5.0)
    b = math.sqrt(1.0 - a * a)
    for k in range(N_BIN, N_BIN + N_FINE):
        noise[k] = noise[k] * a + b * _gau(rs)

    # Lamellipodial activity comes in patches 20-50 um wide
    patch = np.zeros(N_BIN)
    norm = 0.0
    for q in range(-6, 7):
        g = math.exp(-0.5 * (q / FRONT_BINS) ** 2)
        norm += g * g
        for k in range(N_BIN):
            patch[k] += g * noise[(k + q) % N_BIN]
    patch /= math.sqrt(norm)

    px, py = math.cos(c[POL]), math.sin(c[POL])
    excess = c[AREA] / (c[AREA0] * env[E_SHRINK]) - 1.0
    squeeze = SIGMA * env[E_CONTRACT] + K_AREA * min(max(excess, 0.0), 1.2)
    # A rounded cell is a drop under cortical tension: it holds its volume both ways
    mood = min(max(0.95 + 0.30 * c[MOOD], 0.25), 1.35)
    # A cell that is all arms and tails has no membrane reserve left to protrude with
    drive = V_EDGE * c[SPEED] * mood * env[E_POLY] * (1.0 - _step01((n * DS / (RESERVE * min(c[SIZE], 1.08)) - 1.0) / 0.25))
    # A cell that has lost its hold spreads again on all sides and pushes harder
    respread = _step01((-excess - 0.05) / 0.45) * (1.0 - ball)
    drive *= 1.0 + 0.9 * respread
    fan = c[FAN] * (1.0 + 0.25 * min(max(c[MOOD], -1.5), 1.5))
    whole = 1.0 - 0.95 * env[E_BRANCH]      # myosin holds the lamellipodium together
    kx = ky = lead = fx = fy = 0.0
    ca, sa = math.cos(c[NANG]), math.sin(c[NANG])
    old = p[:n].copy()
    line0 = LINE * (0.35 + 0.65 * env[E_CONTRACT]) * (1.0 + 2.6 * ball)
    if ball > 0.0:                          # ... with a pressure inside that balances the tension of its surface
        inside = line0 / math.sqrt(c[AREA0] * env[E_SHRINK] / math.pi) * (1.0 + 0.4 * c[FUR])
        squeeze += (ROUND_PULL * min(max(excess, -0.6), 1.3) - inside - squeeze) * ball
    ax, ay = math.cos(c[SEPA]), math.sin(c[SEPA])
    arm = c[SEP] if c[TWIN] > 0.0 else 0.0
    ease_con = 1.0 - math.exp(-h / 2.5)
    ease_act = 1.0 - math.exp(-h / 1.8)
    ease_net = 1.0 - math.exp(-h / NET_RISE)
    poly = min(env[E_POLY], 1.0)
    ease_cort = 1.0 - math.exp(-h / 6.0)
    # Branched actin lengthens at the membrane, but moves the edge only once enough of it lies
    # behind to brace against; until then it slides rearwards.  The membrane shares the load
    force = np.zeros((n, 2))
    for i in range(n):
        j = i + 1 if i + 1 < n else 0
        seg[i] = max(math.hypot(p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]), 0.35)
        grow[i] = drive * net[i, 0]
        hold = 0.5 * (net[i, 1] + net[i, 2])
        force[i, 0] = grow[i] * _step01(0.10 + hold / NET_BRACE)
        mu[i] = SHARE * SHARE * whole
    _solve_ring(mu, seg, force, n)
    for i in range(n):
        rx, ry = p[i, 0] - c[NX], p[i, 1] - c[NY]
        ahead, side = rx * px + ry * py, -rx * py + ry * px
        facing = nx[i] * px + ny[i] * py
        # Activity noise belongs to a direction of the cell, smooth between bins
        t = (math.atan2(ry, rx) / (2 * math.pi) + 1.0) * N_BIN
        k = int(t)
        u = _step01(t - k)
        z = noise[k % N_BIN] * (1 - u) + noise[(k + 1) % N_BIN] * u
        zs = patch[k % N_BIN] * (1 - u) + patch[(k + 1) % N_BIN] * u
        t = t / N_BIN * N_FINE
        k = int(t)
        u = _step01(t - k)
        rag = noise[N_BIN + k % N_FINE] * (1 - u) + noise[N_BIN + (k + 1) % N_FINE] * u
        w = (side / fan) ** 2
        w = math.exp(-w * w) if w < 3.0 else 0.0
        # Fronts fan out from the cell body
        v = (side / (0.85 * abs(ahead) + 7.0)) ** 2
        v = math.exp(-v * v) if v < 3.0 else 0.0
        front = v * w * _step01((ahead - 6.0) / 14.0) * _step01((facing + 0.45) / 0.7)
        back = v * w * _step01((-ahead - 6.0) / 14.0) * _step01((0.45 - facing) / 0.7)
        if c[ARMW] > 0.0:                   # star-shaped cells feel their way in several directions
            for k in range(2):
                t = c[ARM1 + k]
                qx, qy = px * math.cos(t) - py * math.sin(t), py * math.cos(t) + px * math.sin(t)
                far = rx * qx + ry * qy
                v = ((-rx * qy + ry * qx) / (0.45 * abs(far) + 6.0)) ** 2
                if v < 3.0 and far > 0.0:
                    front = max(front, c[ARMW] * math.exp(-v * v) * _step01((far - 6.0) / 14.0) * _step01((nx[i] * qx + ny[i] * qy + 0.3) / 0.7))
        vary = 0.52 + 0.5 * env[E_BIP]      # two-ended cells feed one side, then the other
        want = (front + env[E_BIP] * back) * min(max(0.78 + (vary + 0.16) * zs, 0.0), 1.6)
        # Large, hardly polarised cells push out a broad lamella now here, now there
        want = env[E_POLAR] * (want + c[ISO] * (0.95 * _step01((zs - 0.2) / 1.0) - want))
        # ... young daughters mostly away from each other
        side_on = (ahead / (math.hypot(rx, ry) + 1e-6)) if c[AGE] < 60.0 else 1.0
        want = max(want, env[E_POLAR] * respread * min(max(0.75 + 0.35 * zs, 0.0), 1.2) * (0.62 + 0.38 * side_on))
        # Without myosin the edge sprouts branches in many directions instead of one fan
        want = max(want, env[E_BRANCH] * 1.3 * _step01((z - 0.5) / 0.8))
        # Protrusion is fed from the cell body and starves far away from it
        want *= 1.0 - 0.9 * _step01((math.hypot(rx, ry) - 0.6 * REACH * c[SIZE]) / (0.6 * REACH * c[SIZE]))
        # Contact inhibition of locomotion
        gx, gy = p[i, 0] + 2.0 * nx[i], p[i, 1] + 2.0 * ny[i]
        own, _, _ = _sample(core, gx / GRID - ox, gy / GRID - oy)
        touch = max(_sample_world(world, gx / GRID + WORLD_PAD, gy / GRID + WORLD_PAD) - own, 0.0)
        # The outline may cross the border of the simulated area, the nucleus may not
        rim = 0.0
        for v, body, s, top in ((p[i, 0], c[NX], nx[i], wh[0]), (p[i, 1], c[NY], ny[i], wh[1])):
            if s < 0.0:
                v, body, s = top - v, top - body, -s
            rim = max(rim, s * max(_step01((v - top - SPILL + 14.0) / 14.0), _step01((body - top + 34.0) / 20.0)))
        touch = min(touch + rim * env[E_RIM], 1.5)
        con[i] += (touch - con[i]) * ease_con
        act[i] += (want * max(1.0 - CONTACT_GAIN * con[i], 0.0) - act[i]) * ease_act
        kx += con[i] * nx[i]
        ky += con[i] * ny[i]
        lead += act[i]
        fx += act[i] * rx
        fy += act[i] * ry
        net[i, 0] += (poly * act[i] * max(1.0 + 0.55 * rag, 0.15) - net[i, 0]) * ease_net
        push = force[i, 0] - squeeze - 0.45 * max(con[i] - 0.45, 0.0)
        # Nuclei need room, and so do the two poles of a dividing cell
        ea, eb = c[NRX] * c[NSC] + NUC_CLEAR, c[NRY] * c[NSC] + NUC_CLEAR
        ea += (0.86 * R_HALF - ea) * ball
        eb += (0.86 * R_HALF - eb) * ball
        for side in (-1.0, 1.0):
            if arm == 0.0 and side > 0.0:
                break
            dx, dy = rx - side * arm * ax, ry - side * arm * ay
            u1, v1 = dx * ca + dy * sa, -dx * sa + dy * ca
            q = math.sqrt((u1 / ea) ** 2 + (v1 / eb) ** 2)
            if q < 1.0:
                push += (1.2 + 1.6 * ball) * (1.0 - q) * eb
        j = i + 1 if i + 1 < n else 0
        l = i - 1 if i > 0 else n - 1
        d0 = seg[l]
        bend = 2.0 / (seg[i] + d0) * (
            ((p[j, 0] - p[i, 0]) / seg[i] - (p[i, 0] - p[l, 0]) / d0) * nx[i]
            + ((p[j, 1] - p[i, 1]) / seg[i] - (p[i, 1] - p[l, 1]) / d0) * ny[i])
        line = line0 * (1.0 + SHEET * min(act[i], 1.0) * whole * _step01(0.35 + bend / 0.10))
        if c[FUR] > 0.0:                    # the ring overrules the tension of the surface around it
            line *= 1.0 - 0.95 * c[FUR] * ball * math.exp(-((rx * ax + ry * ay) / 4.0) ** 2)
        free = 1.0
        if line * bend + push < 0.0:
            free = 1.0 - pin[i]
        mu[i] = h * line * free
        old[i, 0] += h * free * push * nx[i]
        old[i, 1] += h * free * push * ny[i]
        # Contractile bundles line the edges that hang between adhesions
        idle = 1.0 - _step01(act[i] * 2.2)
        goal = idle * _step01((bend + 0.055) / 0.075) * min(env[E_ASM], 1.0)
        cort[i] += (goal - cort[i]) * ease_cort
    c[KX], c[KY] = kx / n, ky / n
    c[LEAD] = lead * DS
    c[FRX], c[FRY] = fx / (lead + 1.0), fy / (lead + 1.0)
    _solve_ring(mu, seg, old, n)
    if c[FUR] > 0.0 and ball > 0.3:
        # The contractile ring draws the equator in to a smooth waist
        waist = R_ROUND + (1.2 - R_ROUND) * _step01(c[FUR])
        close = (1.0 - math.exp(-h / 0.08)) * ball      # far stronger than what pulls the bridge open
        for i in range(n):
            rx, ry = old[i, 0] - c[NX], old[i, 1] - c[NY]
            along, across = rx * ax + ry * ay, -rx * ay + ry * ax
            over = abs(across) - waist - along * along / 5.0
            if over > 0.0:
                over *= close * (1.0 if across > 0.0 else -1.0)
                old[i, 0] += over * ay
                old[i, 1] -= over * ax
    # Neighbouring stretches of the edge are coupled: they advance and pause together
    both = np.empty((n, 2))
    for i in range(n):
        both[i, 0], both[i, 1] = act[i], con[i]
        mu[i] = h * COHERE * COHERE / 2.2 * whole
    _solve_ring(mu, seg, both, n)
    for i in range(n):
        act[i], con[i] = max(both[i, 0], 0.0), max(both[i, 1], 0.0)

    # Opposite flanks of a thin tail keep their distance, and so do the two sides of a cleft
    keep = 1.0 - math.exp(-h / 0.5)
    ease = 1.0 - math.exp(-h / 0.8)
    room = np.full((n, 2), 1e9)             # gap to the membrane behind (thin tail) and in front (cleft)
    _facing_gaps(p, nx, ny, n, room)
    for i in range(n):
        push = 0.0
        if room[i, 0] < MIN_WIDTH:
            push += MIN_WIDTH - room[i, 0]
        if c[FUR] > 0.0 and ball > 0.3:     # except where the ring is there to bring them together
            along = (p[i, 0] - c[NX]) * ax + (p[i, 1] - c[NY]) * ay
            push *= 1.0 - _step01(4.0 * c[FUR]) * math.exp(-(along / 5.0) ** 4)
        if room[i, 1] < MIN_WIDTH:          # two arms of one cell inhibit each other like neighbours
            push -= MIN_WIDTH - room[i, 1]
            con[i] += (1.2 - con[i]) * (1.0 - math.exp(-h / 1.0))
        old[i, 0] += 0.5 * keep * push * nx[i]
        old[i, 1] += 0.5 * keep * push * ny[i]
    # Nodes only slide along the membrane to stay evenly spaced
    move = np.empty((n, 2))
    flow = weight = 0.0
    for i in range(n):
        l = i - 1 if i > 0 else n - 1
        j = i + 1 if i + 1 < n else 0
        mx = 0.5 * (old[l, 0] + old[j, 0]) - old[i, 0]
        my = 0.5 * (old[l, 1] + old[j, 1]) - old[i, 1]
        t = (-mx * ny[i] + my * nx[i]) * ease * 0.5
        ux, uy = old[i, 0] - t * ny[i] - p[i, 0], old[i, 1] + t * nx[i] - p[i, 1]
        # Membranes never pass through each other: each side uses less than half of the gap
        along = ux * nx[i] + uy * ny[i]
        over = along - min(max(along, -0.4 * room[i, 0]), 0.4 * room[i, 1])
        ux -= over * nx[i]
        uy -= over * ny[i]
        net[i, NET_VEL] = (along - over) / h
        move[i, 0], move[i, 1] = ux, uy
        # What polymerisation adds beyond the advance of the edge slides back over the glass
        slip = max(grow[i] - max(along - over, 0.0) / h, 0.0)
        net[i, NET_SLIP] += (slip - net[i, NET_SLIP]) * (1.0 - math.exp(-h / 0.8))
        flow += slip * net[i, 0]
        weight += net[i, 0]
    c[FLOW] += h * (0.15 * poly + flow / (weight + 1.0)) / FLOW_CYCLE
    _network_step(net, grow, n, env, h)
    p[:n] += move
    n = _untangle(p, act, net, cort, con, room, n)
    return _remesh(p, act, net, cort, con, n)


# ── Adhesions ────────────────────────────────────────────────────────────────

@njit(cache=True)
def _new_fa(c, fa, x, y, mature, life, room, uid, t, rs):
    """Found an adhesion of zero size at ``(x, y)`` unless one is there already."""
    slot = -1
    for k in range(MAX_FA):
        if fa[k, A_ON] == 0.0:
            if slot < 0:
                slot = k
        elif (fa[k, A_X] - x) ** 2 + (fa[k, A_Y] - y) ** 2 < room * room:
            return -1
    if slot < 0:
        return -1
    f = fa[slot]
    f[:] = 0.0
    f[A_ON] = 1.0
    f[A_X] = f[A_AX] = x
    f[A_Y] = f[A_AY] = y
    f[A_M] = mature
    f[A_LIFE] = life
    f[A_BORN] = t
    # Adhesions elongate along the pull, towards the cell body and with the traction axis
    th = math.atan2(c[NY] - y, c[NX] - x)
    d = th - c[PULL]
    d = 0.5 * math.atan2(math.sin(2 * d), math.cos(2 * d))
    f[A_ANG] = c[PULL] + 0.45 * d + 0.16 * _gau(rs)
    f[A_TETHER] = _uni(rs)
    uid[0] += 1
    f[A_UID] = uid[0]
    return slot


@njit(cache=True)
def _strain_along(env, ang):
    """Strain (in units of 10 %) felt by a fibre of the given orientation."""
    return env[E_STRAIN] * 10.0 * math.cos(ang - env[E_SDIR]) ** 2


@njit(cache=True)
def _adhesions_step(c, p, act, n, fa, env, near, ox, oy, uid, t, h, rs):
    # Nascent adhesions just behind the protruding membrane
    total = 0.0
    for i in range(n):
        total += act[i]
    fresh = _events(rs, FA_FRONT_RATE * min(total / 22.0, 1.4 * c[SIZE]) * env[E_POLY], h) if n > 8 and total > 1e-3 else 0
    for _ in range(fresh):
        pick = _uni(rs) * total
        i = 0
        while i < n - 1 and pick > act[i]:
            pick -= act[i]
            i += 1
        depth = 2.2 + 3.2 * _uni(rs)
        l, j = (i - 1) % n, (i + 1) % n
        tx, ty = p[j, 0] - p[l, 0], p[j, 1] - p[l, 1]
        q = math.hypot(tx, ty) + 1e-9
        x, y = p[i, 0] - depth * ty / q, p[i, 1] + depth * tx / q
        # Traction runs along the direction of travel: that is where adhesions mature
        along = ((p[j, 1] - p[l, 1]) * math.cos(c[PULL]) - (p[j, 0] - p[l, 0]) * math.sin(c[PULL])) / q
        if _uni(rs) < 0.14 + 0.22 * along * along:
            _new_fa(c, fa, x, y, 0.42 + 0.60 * _uni(rs) ** 2.2, 30.0 + 60.0 * _uni(rs) ** 1.3, 3.2, uid, t, rs)
        else:
            _new_fa(c, fa, x, y, 0.16 + 0.16 * _uni(rs), 2.5 + 6.0 * _uni(rs), 1.8, uid, t, rs)
    # Slower renewal under the corners of flanks and tail
    if n > 8 and _hit(rs, FA_SIDE_RATE * env[E_ASM], h):
        i = int(_uni(rs) * n)
        l, j = (i - 4) % n, (i + 4) % n
        tx, ty = p[j, 0] - p[l, 0], p[j, 1] - p[l, 1]
        q = math.hypot(tx, ty) + 1e-9
        bulge = ((p[i, 0] - 0.5 * (p[l, 0] + p[j, 0])) * ty - (p[i, 1] - 0.5 * (p[l, 1] + p[j, 1])) * tx) / q
        depth = 1.8 + 2.0 * _uni(rs)
        x, y = p[i, 0] - depth * ty / q, p[i, 1] + depth * tx / q
        ax = 0.5 * (p[l, 0] + p[j, 0])
        ay = 0.5 * (p[l, 1] + p[j, 1])
        if bulge > 1.0:                     # tips: step back along the axis of the tip
            x, y = p[i, 0] + (ax - p[i, 0]) * 0.8, p[i, 1] + (ay - p[i, 1]) * 0.8
        if _uni(rs) < 0.12 + 0.8 * _step01(bulge / 1.2):
            _new_fa(c, fa, x, y, 0.45 + 0.55 * _step01(bulge / 1.5) * _uni(rs) ** 0.5 + 0.1, 30.0 + 60.0 * _uni(rs), 4.5, uid, t, rs)

    px, py = math.cos(c[POL]), math.sin(c[POL])
    grow = 1.0 - math.exp(-h / FA_GROW)
    fade = 1.0 - math.exp(-h / FA_DECAY)
    for k in range(MAX_FA):
        f = fa[k]
        if f[A_ON] == 0.0:
            continue
        f[A_AGE] += h * (1.0 - 0.5 * min(f[A_LOAD], 1.0))      # tension stabilises
        inside, _, _ = _sample(near, f[A_X] / GRID - ox, f[A_Y] / GRID - oy)
        if f[A_OFF] == 0.0:
            behind = -((f[A_X] - c[NX]) * px + (f[A_Y] - c[NY]) * py)
            strained = _strain_along(env, f[A_ANG])
            rate = STRAIN_TURNOVER * strained ** 1.5
            clings = env[E_CLING] if f[A_TETHER] < TETHERS else 0.0
            rate += env[E_TURN]
            # Tension on the long rear pulls the hindmost adhesions off
            rate += (0.020 * c[TRAIL] * _step01((behind - 18.0) / 45.0) + 0.12 * _step01((behind - 0.7 * REACH * c[SIZE]) / 40.0)) * env[E_CONTRACT]
            under = math.hypot(f[A_X] - c[NX], f[A_Y] - c[NY])
            rate += 0.03 * _step01((14.0 - under) / 6.0) * (1.0 - min(f[A_LOAD] * 2.0, 1.0))
            rate *= 1.0 - clings
            f[A_AGE] -= 0.8 * h * clings
            if f[A_AGE] > f[A_LIFE] or inside < LOST or _hit(rs, rate, h):
                f[A_OFF] = 1.0
        if f[A_OFF] > 0.0:
            # Bonds fail one after the other: ease out, creeping towards the cell body
            f[A_OFF] += h
            f[A_G] -= f[A_G] * fade
            f[A_S] += (f[A_G] - f[A_S]) * fade
            loose = 1.0 - min(f[A_S] / max(f[A_PEAK], 1e-3), 1.0)
            slip = FA_SLIP * min(f[A_PEAK], 1.0) * loose * (1.0 - loose) * 4.0 * h * env[E_CONTRACT]
            dx, dy = c[NX] - f[A_X], c[NY] - f[A_Y]
            q = math.hypot(dx, dy) + 1e-6
            if q > 12.0 and inside > 0.4:
                f[A_X] += slip * dx / q
                f[A_Y] += slip * dy / q
            if f[A_S] < 0.004:
                f[A_ON] = 0.0
        else:
            m = f[A_M] * (0.55 + 0.45 * min(env[E_ASM], 1.5)) + 0.35 * min(f[A_LOAD], 1.0)
            f[A_G] += (m - f[A_G]) * grow * (1.0 if f[A_M] < 0.4 else 0.45)
            f[A_S] += (f[A_G] - f[A_S]) * grow
            f[A_PEAK] = max(f[A_PEAK], f[A_S])


# ── Fibres ───────────────────────────────────────────────────────────────────

@njit(cache=True)
def _fibre_slot(fib):
    for k in range(MAX_FIB):
        if fib[k, F_KIND] == 0.0:
            return k
    return -1


@njit(cache=True)
def _start_fibre(f, kind, uid, t, rs):
    f[:] = 0.0
    f[F_KIND] = kind
    uid[0] += 1
    f[F_UID] = uid[0]
    f[F_BORN] = t
    f[F_PH] = _uni(rs)


@njit(cache=True, fastmath=True)
def _director_field(c, p, act, n, env, ox, oy, out):
    """Map of the local direction of tension as ``(cos 2a, sin 2a)``.

    Tension runs along the free flanks: in an arm or a tail these leave only one way to go.  In
    a broad body it follows the course of the cell and fans out from the tail towards the front.
    A stretched substrate adds a pull of its own, across the direction of stretch.
    """
    k = 5                                   # the outline is sampled every ~8 um
    m = n // k
    ex, ey, ec, es = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    lo_x = lo_y = 1e9
    hi_x = hi_y = -1e9
    for q in range(m):
        i = q * k
        a, b = (i - 2) % n, (i + 2) % n
        dx, dy = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
        r2 = dx * dx + dy * dy + 1e-9
        along = (dx * math.cos(c[PULL]) + dy * math.sin(c[PULL])) ** 2 / r2
        # The front pushes and carries no tension along its edge
        w = (1.0 - 0.9 * min(act[i], 1.0)) * (0.60 + 0.40 * along) * k * DS
        ex[q], ey[q] = p[i, 0], p[i, 1]
        ec[q], es[q] = w * (dx * dx - dy * dy) / r2, w * 2.0 * dx * dy / r2
        lo_x, hi_x, lo_y, hi_y = min(lo_x, ex[q]), max(hi_x, ex[q]), min(lo_y, ey[q]), max(hi_y, ey[q])
    px, py = math.cos(c[PULL]), math.sin(c[PULL])
    if math.cos(c[POL] - c[PULL]) < 0.0:
        px, py = -px, -py
    strain_c, strain_s = -7.0 * env[E_STRAIN] * math.cos(2.0 * env[E_SDIR]), -7.0 * env[E_STRAIN] * math.sin(2.0 * env[E_SDIR])
    focus = 62.0 * c[SIZE]                  # fibres converge towards a point this far behind the nucleus
    step = DIR_STEP * GRID
    i0, i1 = max(int((lo_x / GRID - ox) / DIR_STEP) - 1, 0), min(int((hi_x / GRID - ox) / DIR_STEP) + 3, DIR_WIN)
    j0, j1 = max(int((lo_y / GRID - oy) / DIR_STEP) - 1, 0), min(int((hi_y / GRID - oy) / DIR_STEP) + 3, DIR_WIN)
    for j in range(j0, j1):
        for i in range(i0, i1):
            x, y = ox * GRID + i * step, oy * GRID + j * step
            u, v = (x - c[NX]) * px + (y - c[NY]) * py, -(x - c[NX]) * py + (y - c[NY]) * px
            a = 2.0 * (math.atan2(py, px) + 0.55 * math.atan2(v, max(u + focus, 25.0)))
            sc, ss = 0.22 * math.cos(a) + strain_c, 0.22 * math.sin(a) + strain_s
            for q in range(m):
                g = 1.0 / ((x - ex[q]) ** 2 + (y - ey[q]) ** 2 + 12.0)
                sc += g * ec[q]
                ss += g * es[q]
            r = math.sqrt(sc * sc + ss * ss) + 1e-9
            out[j, i, 0], out[j, i, 1] = sc / r, ss / r


@njit(cache=True)
def _director(dirs, ox, oy, x, y):
    """Preferred fibre direction at a place, from the map made by :func:`_director_field`."""
    u = min(max((x / GRID - ox) / DIR_STEP, 0.0), DIR_WIN - 1.001)
    v = min(max((y / GRID - oy) / DIR_STEP, 0.0), DIR_WIN - 1.001)
    i, j = int(u), int(v)
    a, b = u - i, v - j
    c2 = (dirs[j, i, 0] * (1 - a) + dirs[j, i + 1, 0] * a) * (1 - b) + (dirs[j + 1, i, 0] * (1 - a) + dirs[j + 1, i + 1, 0] * a) * b
    s2 = (dirs[j, i, 1] * (1 - a) + dirs[j, i + 1, 1] * a) * (1 - b) + (dirs[j + 1, i, 1] * (1 - a) + dirs[j + 1, i + 1, 1] * a) * b
    return 0.5 * math.atan2(s2, c2)


@njit(cache=True, inline="always")
def _tension(c, axis, dx, dy):
    """Share of the tension that a fibre along ``(dx, dy)`` bears: all if parallel to it, none across."""
    w = min(1.3 * c[PULLW], 1.0)
    s = (dy * math.cos(axis) - dx * math.sin(axis)) ** 2 / (dx * dx + dy * dy + 1e-9)
    return 1.0 - w * s


@njit(cache=True)
def _guidance(c, dirs, ox, oy, fib, env, x, y, skip):
    """Direction a fibre at ``(x, y)`` should take: that of its neighbours and of the cell there."""
    axis = _director(dirs, ox, oy, x, y)
    d = 2.0 * axis
    a, b = 0.0, 0.0
    for k in range(MAX_FIB):
        f = fib[k]
        if k == skip or f[F_OFF] > 0.0 or not (f[F_KIND] == VENTRAL or f[F_KIND] == CAP):
            continue
        dx, dy = f[F_X1] - f[F_X0], f[F_Y1] - f[F_Y0]
        q2 = dx * dx + dy * dy + 1e-9
        u = min(max(((x - f[F_X0]) * dx + (y - f[F_Y0]) * dy) / q2, 0.0), 1.0)
        r2 = (x - f[F_X0] - u * dx) ** 2 + (y - f[F_Y0] - u * dy) ** 2
        if r2 > 6.0 * ALIGN_RANGE * ALIGN_RANGE:
            continue
        # Neighbours that bear no tension or suffer from strain themselves are no example to follow
        g = f[F_W] * _tension(c, axis, dx, dy) ** 2 * math.exp(-0.5 * r2 / (ALIGN_RANGE * ALIGN_RANGE) - STRAIN_BIAS * _strain_along(env, math.atan2(dy, dx)))
        a += g * (dx * dx - dy * dy) / q2
        b += g * 2.0 * dx * dy / q2
    w = 0.7 / (0.35 + math.hypot(a, b))     # a single strong neighbour already counts
    firm = 0.5 + 0.8 * _step01(c[PULLW] / 0.8)
    return 0.5 * math.atan2(firm * math.sin(d) + b * w, firm * math.cos(d) + a * w)


@njit(cache=True)
def _seed_fibres(c, p, act, n, fa, fib, fnode, env, near, dirs, ox, oy, uid, t, h, rs):
    """String new fibres between adhesions where the cell is under tension."""
    count = np.zeros(5)
    for k in range(MAX_FIB):
        if fib[k, F_KIND] > 0.0 and fib[k, F_OFF] == 0.0:
            count[int(fib[k, F_KIND])] += 1.0
    # Fibres at odds with their surroundings bear no shared load and are given up over time
    for k in range(MAX_FIB):
        f = fib[k]
        if (f[F_KIND] == VENTRAL or f[F_KIND] == CAP) and f[F_OFF] == 0.0 and _hit(rs, ALIGN_CHECK, h):
            x, y = 0.5 * (f[F_X0] + f[F_X1]), 0.5 * (f[F_Y0] + f[F_Y1])
            odd = abs(math.sin(math.atan2(f[F_Y1] - f[F_Y0], f[F_X1] - f[F_X0])
                               - _guidance(c, dirs, ox, oy, fib, env, x, y, k)))
            if _uni(rs) < _step01((odd - 0.24) / 0.34):
                f[F_OFF] = 1.0
    want = c[FIB_TARGET] * min(env[E_ASM], 1.4)
    lack = want - count[VENTRAL] - count[CAP]
    born = _events(rs, 1.6 * min(lack / 6.0, 1.5) * env[E_ASM], h) if lack > 0.0 else 0
    for _ in range(born):
        for _ in range(24):
            a = int(_uni(rs) * MAX_FA)
            if fa[a, A_ON] == 0.0 or fa[a, A_OFF] > 0.0 or fa[a, A_M] < 0.4 or fa[a, A_S] < 0.12 or fa[a, A_LOAD] > 0.8:
                continue
            ang = _guidance(c, dirs, ox, oy, fib, env, fa[a, A_X], fa[a, A_Y], -1) + 0.08 * _gau(rs)
            strained = _uni(rs) > math.exp(-STRAIN_BIAS * _strain_along(env, ang))
            if strained:
                ang = env[E_SDIR] + 0.5 * math.pi + 0.22 * _gau(rs)
            if (c[NX] - fa[a, A_X]) * math.cos(ang) + (c[NY] - fa[a, A_Y]) * math.sin(ang) < 0.0:
                ang += math.pi
            # It lengthens along the tension that it meets on its way, to a length of its own
            x, y = fa[a, A_X], fa[a, A_Y]
            off = ang - _director(dirs, ox, oy, x, y)
            goal = 14.0 + 75.0 * _uni(rs) ** 1.3
            d = 0.0
            while d < goal:
                v, _, _ = _sample(near, (x + 4.0 * math.cos(ang)) / GRID - ox, (y + 4.0 * math.sin(ang)) / GRID - oy)
                if v < 0.74 and d > 6.0:
                    break
                x += 3.0 * math.cos(ang)
                y += 3.0 * math.sin(ang)
                d += 3.0
                if not strained:
                    off *= 0.93
                    turn = _director(dirs, ox, oy, x, y) + off - ang
                    ang += 0.5 * math.atan2(math.sin(2.0 * turn), math.cos(2.0 * turn))
            if d < 14.0:
                continue
            # Use an adhesion that lies there; otherwise the growing fibre founds its own
            b, best = -1, min(0.10 * d, 5.0)
            for k in range(MAX_FA):
                if k != a and fa[k, A_ON] > 0.0 and fa[k, A_OFF] == 0.0 and fa[k, A_M] > 0.4 and fa[k, A_LOAD] < 0.8:
                    q = math.hypot(fa[k, A_X] - x, fa[k, A_Y] - y)
                    if q < best:
                        best, b = q, k
            if b < 0:
                b = _new_fa(c, fa, x, y, 0.42 + 0.35 * _uni(rs), 40.0 + 60.0 * _uni(rs), 1.5, uid, t, rs)
                if b < 0:
                    continue
                fa[b, A_ANG] = ang
            dx, dy = fa[b, A_X] - fa[a, A_X], fa[b, A_Y] - fa[a, A_Y]
            d = math.hypot(dx, dy)
            if d < 12.0:
                continue
            ok, crowded = True, False
            for q in range(1, 8):
                x, y = fa[a, A_X] + dx * q / 8.0, fa[a, A_Y] + dy * q / 8.0
                v, _, _ = _sample(near, x / GRID - ox, y / GRID - oy)
                if v < 0.72:
                    ok = False
                    break
            for k in range(MAX_FIB):
                if ok and fib[k, F_KIND] in (VENTRAL, CAP) and fib[k, F_OFF] == 0.0:
                    e0 = math.hypot(fib[k, F_X0] - fa[a, A_X], fib[k, F_Y0] - fa[a, A_Y])
                    e1 = math.hypot(fib[k, F_X1] - fa[b, A_X], fib[k, F_Y1] - fa[b, A_Y])
                    e2 = math.hypot(fib[k, F_X0] - fa[b, A_X], fib[k, F_Y0] - fa[b, A_Y])
                    e3 = math.hypot(fib[k, F_X1] - fa[a, A_X], fib[k, F_Y1] - fa[a, A_Y])
                    if min(max(e0, e1), max(e2, e3)) < 1.8:
                        ok = False
                    crowded |= fib[k, F_M] > FINE_FIBRE and min(e0, e1, e2, e3) < 4.0
            slot = _fibre_slot(fib)
            if not ok or slot < 0:
                continue
            # Fibres that would run through the nucleus pass over it as a perinuclear cap
            off = abs((c[NX] - fa[a, A_X]) * dy - (c[NY] - fa[a, A_Y]) * dx) / d
            along = ((c[NX] - fa[a, A_X]) * dx + (c[NY] - fa[a, A_Y]) * dy) / (d * d)
            over = off < 0.60 * c[NRY] and 0.12 < along < 0.88
            if over and count[CAP] > 4.0:
                continue
            f = fib[slot]
            _start_fibre(f, CAP if over else VENTRAL, uid, t, rs)
            f[F_A], f[F_B], f[F_AU], f[F_BU] = a, b, fa[a, A_UID], fa[b, A_UID]
            # Log-normal spread: a few heavy cables among many fine ones
            f[F_M] = min(max(0.24 * math.exp(0.62 * _gau(rs)), 0.06), 0.80)
            # Heavy cables only run with the others; what crosses them stays thin
            odd = math.sin(math.atan2(dy, dx) - _guidance(c, dirs, ox, oy, fib, env, fa[a, A_X] + 0.5 * dx, fa[a, A_Y] + 0.5 * dy, slot))
            f[F_M] = max(f[F_M] * math.exp(-(odd / 0.22) ** 2), 0.06)
            if crowded:      # one anchorage site carries one heavy cable, not a fan of them
                f[F_M] = min(f[F_M], FINE_FIBRE)
            f[F_SIG] = 0.13 + 0.22 * f[F_M] * (0.6 + 0.6 * _uni(rs))
            f[F_LIFE] = 34.0 + 70.0 * _uni(rs)
            # Curved so that both ends follow the local direction
            t0 = _director(dirs, ox, oy, fa[a, A_X], fa[a, A_Y]) - math.atan2(dy, dx)
            t1 = _director(dirs, ox, oy, fa[b, A_X], fa[b, A_Y]) - math.atan2(dy, dx)
            t0 = 0.5 * math.atan2(math.sin(2 * t0), math.cos(2 * t0))
            t1 = 0.5 * math.atan2(math.sin(2 * t1), math.cos(2 * t1))
            f[F_BOW] = d * (min(max(0.20 * (t0 - t1), -0.14), 0.14) + 0.030 * _gau(rs))
            f[F_X0] = f[F_AX0] = fa[a, A_X]
            f[F_Y0] = f[F_AY0] = fa[a, A_Y]
            f[F_X1] = f[F_AX1] = fa[b, A_X]
            f[F_Y1] = f[F_AY1] = fa[b, A_Y]
            for q in range(N_NODE):
                u = q / (N_NODE - 1.0)
                bow = f[F_BOW] * math.sin(math.pi * u)
                fnode[slot, q, 0] = fa[a, A_X] + dx * u - dy / d * bow
                fnode[slot, q, 1] = fa[a, A_Y] + dy * u + dx / d * bow
            break

    # Transverse arcs condense at the base of an active lamellipodium
    lead = c[LEAD]
    if count[ARC] < 5.0 and lead > 14.0 and _hit(rs, 0.20 * min(lead / 40.0, 1.3) * env[E_ASM] * env[E_POLY], h):
        slot = _fibre_slot(fib)
        top = 0
        for i in range(n):
            if act[i] > act[top]:
                top = i
        reach = int((14.0 + 12.0 * _uni(rs)) / DS)
        while reach > 5:                    # only where the edge is not strongly curved
            i, j = (top - reach) % n, (top + reach) % n
            a0 = math.atan2(p[(i + 3) % n, 1] - p[(i - 3) % n, 1], p[(i + 3) % n, 0] - p[(i - 3) % n, 0])
            a1 = math.atan2(p[(j + 3) % n, 1] - p[(j - 3) % n, 1], p[(j + 3) % n, 0] - p[(j - 3) % n, 0])
            am = math.atan2(p[(top + 3) % n, 1] - p[(top - 3) % n, 1], p[(top + 3) % n, 0] - p[(top - 3) % n, 0])
            if min(math.cos(a1 - a0), math.cos(am - a0), math.cos(a1 - am)) > 0.55:
                break
            reach -= 1
        if slot >= 0 and reach > 5 and 2 * reach < n // 2:
            f = fib[slot]
            _start_fibre(f, ARC, uid, t, rs)
            f[F_M] = 0.22 + 0.34 * _uni(rs)
            f[F_SIG] = 0.22 + 0.16 * _uni(rs)
            f[F_LIFE] = 14.0 + 16.0 * _uni(rs)
            depth = 5.0 + 2.5 * _uni(rs)
            shift = int(0.5 * (_uni(rs) - 0.5) * reach)
            for q in range(N_NODE):
                i = (top + shift + int(round((2.0 * q / (N_NODE - 1.0) - 1.0) * reach))) % n
                l, j = (i - 3) % n, (i + 3) % n
                tx, ty = p[j, 0] - p[l, 0], p[j, 1] - p[l, 1]
                g = math.hypot(tx, ty) + 1e-9
                fnode[slot, q, 0] = p[i, 0] - depth * ty / g
                fnode[slot, q, 1] = p[i, 1] + depth * tx / g
            for _ in range(6):              # contractile bundles do not follow the ripples of the edge
                for q in range(1, N_NODE - 1):
                    for a in range(2):
                        fnode[slot, q, a] = 0.5 * fnode[slot, q, a] + 0.25 * (fnode[slot, q - 1, a] + fnode[slot, q + 1, a])

    # Dorsal fibres grow from one front adhesion and join an arc
    if count[DORSAL] < 0.2 * c[FIB_TARGET] and count[ARC] > 0.0 and _hit(rs, 0.40 * env[E_ASM] * env[E_POLY], h):
        a = int(_uni(rs) * MAX_FA)
        for _ in range(MAX_FA):
            a = (a + 1) % MAX_FA
            if fa[a, A_ON] > 0.0 and fa[a, A_OFF] == 0.0 and fa[a, A_M] > 0.4 and fa[a, A_S] > 0.10 and fa[a, A_LOAD] < 0.8:
                break
        best, bk, bq = 1e9, -1, 0
        for k in range(MAX_FIB):
            if fib[k, F_KIND] != ARC or fib[k, F_OFF] > 0.0:
                continue
            for q in range(2, N_NODE - 2):
                dx, dy = fnode[k, q, 0] - fa[a, A_X], fnode[k, q, 1] - fa[a, A_Y]
                d = math.hypot(dx, dy)
                inward = dx * (c[NX] - fa[a, A_X]) + dy * (c[NY] - fa[a, A_Y])
                if 5.0 < d < best and d < 28.0 and inward > 0.75 * d * math.hypot(c[NX] - fa[a, A_X], c[NY] - fa[a, A_Y]):
                    best, bk, bq = d, k, q
        slot = _fibre_slot(fib)
        if bk >= 0 and slot >= 0 and fa[a, A_ON] > 0.0 and fa[a, A_OFF] == 0.0:
            f = fib[slot]
            _start_fibre(f, DORSAL, uid, t, rs)
            f[F_A], f[F_AU] = a, fa[a, A_UID]
            f[F_JOIN], f[F_JOINU], f[F_JNODE] = bk, fib[bk, F_UID], bq
            f[F_M] = 0.22 + 0.35 * _uni(rs)
            f[F_SIG] = 0.17 + 0.12 * _uni(rs)
            f[F_LIFE] = 20.0 + 30.0 * _uni(rs)
            f[F_BOW] = 0.05 * best * _gau(rs)
            f[F_X0] = f[F_AX0] = fa[a, A_X]
            f[F_Y0] = f[F_AY0] = fa[a, A_Y]
            f[F_X1] = f[F_AX1] = fnode[bk, bq, 0]
            f[F_Y1] = f[F_AY1] = fnode[bk, bq, 1]
            for q in range(N_NODE):
                u = q / (N_NODE - 1.0)
                fnode[slot, q, 0] = f[F_X0] + (f[F_X1] - f[F_X0]) * u
                fnode[slot, q, 1] = f[F_Y0] + (f[F_Y1] - f[F_Y0]) * u


@njit(cache=True)
def _fibres_step(c, fa, fib, fnode, env, near, dirs, ox, oy, h, rs):
    fa[:, A_LOAD] = 0.0
    grow = 1.0 - math.exp(-h / FIB_GROW)
    # Filaments fall apart passively: that does not wait for the slowed clock of a cold cell
    fade = 1.0 - math.exp(-h / env[E_CLOCK] / (FIB_DECAY / (1.0 + 3.0 * env[E_TURN])))
    ca, sa = math.cos(c[NANG]), math.sin(c[NANG])
    ea, eb = c[NRX] * 1.10 + 0.8, c[NRY] * 1.10 + 0.8
    d = np.empty((N_NODE, 2))
    sx = sy = total = 0.0
    for k in range(MAX_FIB):
        f = fib[k]
        kind = f[F_KIND]
        if kind == 0.0:
            continue
        f[F_AGE] += h
        node = fnode[k]
        goal = f[F_M] * (1.0 - env[E_COLD])
        lost0 = lost1 = False
        if kind != ARC:
            # Ends sit on their adhesions; a weakening anchor bears a thinner fibre
            for end in range(1 if kind == DORSAL else 2):
                a = int(f[F_A + end])
                if fa[a, A_ON] == 0.0 or fa[a, A_UID] != f[F_AU + end]:
                    if end == 0:
                        lost0 = True
                    else:
                        lost1 = True
                    continue
                gx, gy = fa[a, A_X] - f[F_X0 + 2 * end], fa[a, A_Y] - f[F_Y0 + 2 * end]
                if f[F_OFF] > 0.0 and c[ROUND] < 0.02:
                    # Once it has let go, a slipping anchor shortens the fibre but does not swivel it
                    ux, uy = f[F_X1] - f[F_X0], f[F_Y1] - f[F_Y0]
                    along = (gx * ux + gy * uy) / (ux * ux + uy * uy + 1e-9)
                    gx, gy = along * ux, along * uy
                f[F_X0 + 2 * end] += gx
                f[F_Y0 + 2 * end] += gy
                hold = _step01(fa[a, A_S] / 0.22)
                goal *= hold
                if fa[a, A_OFF] > 0.0 and fa[a, A_S] < 0.45 * fa[a, A_PEAK]:
                    if end == 0:
                        lost0 = True
                    else:
                        lost1 = True
        if kind == VENTRAL or kind == CAP:
            # A fibre that lies across the traction carries little load: it thins and ages early
            dx, dy = f[F_X1] - f[F_X0], f[F_Y1] - f[F_Y0]
            tense = _tension(c, _director(dirs, ox, oy, 0.5 * (f[F_X0] + f[F_X1]), 0.5 * (f[F_Y0] + f[F_Y1])), dx, dy)
            goal *= 0.30 + 0.70 * tense
            f[F_AGE] += OFF_AXIS_AGEING * h * (1.0 - tense)
            q2 = dx * dx + dy * dy + 1e-9
            sx += f[F_W] * (dx * dx - dy * dy) / q2
            sy += f[F_W] * 2.0 * dx * dy / q2
            total += f[F_W]
        if kind == DORSAL:
            j = int(f[F_JOIN])
            if fib[j, F_KIND] == ARC and fib[j, F_UID] == f[F_JOINU]:
                q = int(f[F_JNODE])
                f[F_X1], f[F_Y1] = fnode[j, q, 0], fnode[j, q, 1]
                goal *= _step01(fib[j, F_W] / 0.10 + 0.15)
            else:
                lost1 = True
        if f[F_OFF] == 0.0 and (lost0 or lost1 or f[F_AGE] > f[F_LIFE] or _hit(rs, env[E_TURN], h)):
            f[F_OFF] = 1.0
        if f[F_OFF] > 0.0:
            f[F_OFF] += h
            goal = 0.0
            f[F_SLACK] += (1.0 - f[F_SLACK]) * (1.0 - math.exp(-h / 6.0))
            recoil = FIB_RECOIL * f[F_SLACK] * h
            f[F_E0] = min(f[F_E0] + recoil * (1.6 if lost0 else 0.0), 0.42)
            f[F_E1] = min(f[F_E1] + recoil * (1.6 if lost1 else 0.0), 0.42)
        rate = grow if goal > f[F_G] else fade
        f[F_G] += (goal - f[F_G]) * rate
        f[F_W] += (f[F_G] - f[F_W]) * (grow if f[F_G] > f[F_W] else fade)
        if f[F_OFF] > 0.0 and f[F_W] < 0.004:
            f[F_KIND] = 0.0
            continue

        if kind == ARC:
            f[F_X0], f[F_Y0] = node[0, 0], node[0, 1]
            f[F_X1], f[F_Y1] = node[N_NODE - 1, 0], node[N_NODE - 1, 1]
            for q in range(N_NODE):
                dx, dy = c[NX] - node[q, 0], c[NY] - node[q, 1]
                r = math.hypot(dx, dy) + 1e-6
                v = ARC_FLOW * env[E_CONTRACT] * env[E_POLY] * _step01((r - 13.0) / 12.0) * h
                node[q, 0] += v * dx / r
                node[q, 1] += v * dy / r
        else:
            if f[F_OFF] == 0.0:
                fa[int(f[F_A]), A_LOAD] += f[F_W]
                if kind != DORSAL:
                    fa[int(f[F_B]), A_LOAD] += f[F_W]
            lx, ly = f[F_X1] - f[F_X0], f[F_Y1] - f[F_Y0]
            r = math.hypot(lx, ly) + 1e-6
            # Tension straightens; a slack fibre buckles gently
            pull = 1.0 - math.exp(-h / (4.0 + 10.0 * f[F_SLACK]))
            sag = 0.030 * r * f[F_SLACK]
            for q in range(1, N_NODE - 1):
                u = q / (N_NODE - 1.0)
                bow = f[F_BOW] * math.sin(math.pi * u) + sag * math.sin((2.0 + 2.0 * f[F_PH]) * math.pi * u + 6.28 * f[F_PH])
                gx = f[F_X0] + lx * u - ly / r * bow
                gy = f[F_Y0] + ly * u + lx / r * bow
                d[q, 0], d[q, 1] = (gx - node[q, 0]) * pull, (gy - node[q, 1]) * pull
            for q in range(1, N_NODE - 1):
                node[q, 0] += d[q, 0]
                node[q, 1] += d[q, 1]
            # Bending stiffness spreads a local push over a wide smooth curve
            stiff = 0.5 * (1.0 - math.exp(-h / 0.15))
            for _ in range(3):
                for q in range(1, N_NODE - 1):
                    for a in range(2):
                        node[q, a] += stiff * (0.5 * (node[q - 1, a] + node[q + 1, a]) - node[q, a])
            node[0, 0], node[0, 1] = f[F_X0], f[F_Y0]
            node[N_NODE - 1, 0], node[N_NODE - 1, 1] = f[F_X1], f[F_Y1]
        give = 1.0 - math.exp(-h / 1.5)
        far = 0.0
        for q in range(0 if kind == ARC else 1, N_NODE if kind == ARC else N_NODE - 1):
            x, y = node[q, 0], node[q, 1]
            if kind == VENTRAL:
                # Fibres in the basal cortex are pushed aside by the nucleus and bend around it
                dx, dy = x - c[NX], y - c[NY]
                u1, v1 = dx * ca + dy * sa, -dx * sa + dy * ca
                r = math.sqrt((u1 / ea) ** 2 + (v1 / eb) ** 2) + 1e-6
                if r < 1.0:
                    s = v1 / abs(v1) if v1 != 0.0 else 1.0
                    # ... unless they already lie deep beneath it
                    step = 0.35 * give * (1.0 - r) * eb * _step01((r - 0.40) / 0.3)
                    x += -sa * s * step
                    y += ca * s * step
            v, gx, gy = _sample(near, x / GRID - ox, y / GRID - oy)
            if v < 0.80:
                g = math.hypot(gx, gy) + 1e-6
                step = give * (0.80 - v) * 5.0
                x += step * gx / g
                y += step * gy / g
                far = max(far, 0.80 - v)
            node[q, 0], node[q, 1] = x, y
        if far > 0.55 and f[F_OFF] == 0.0 and kind != DORSAL:
            f[F_OFF] = 1.0
    c[FIBX], c[FIBY] = sx / (total + 1.0), sy / (total + 1.0)


# ── Filopodia, retraction fibres, ruffles ────────────────────────────────────

@njit(cache=True)
def _nearest(p, n, x, y):
    best, bi = 1e18, 0
    for i in range(n):
        d2 = (p[i, 0] - x) ** 2 + (p[i, 1] - y) ** 2
        if d2 < best:
            best, bi = d2, i
    # Foot point on the two adjacent segments, for a root that glides smoothly
    bx, by = p[bi, 0], p[bi, 1]
    for a, b in ((bi - 1 if bi > 0 else n - 1, bi), (bi, bi + 1 if bi + 1 < n else 0)):
        ex, ey = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1]
        t = ((x - p[a, 0]) * ex + (y - p[a, 1]) * ey) / (ex * ex + ey * ey + 1e-9)
        t = min(max(t, 0.0), 1.0)
        fx, fy = p[a, 0] + t * ex, p[a, 1] + t * ey
        d2 = (fx - x) ** 2 + (fy - y) ** 2
        if d2 < best:
            best, bx, by = d2, fx, fy
    return bx, by, math.sqrt(best)


@njit(cache=True)
def _strands_step(c, p, act, net, n, fa, strand, trace, env, near, ox, oy, h, rs):
    active = 0
    for k in range(MAX_STRAND):
        active += strand[k, S_KIND] == FILO
    # Filopodia and microspikes: bundles pushed out of the active edge, exploring and drawn back
    for _ in range(_events(rs, 2.6 * min(c[LEAD] / 35.0, 1.5) * env[E_POLY], h) if active < 30 and c[LEAD] > 6.0 else 0):
        i = int(_uni(rs) * n)
        for _ in range(12):
            if act[i] > 0.25:
                break
            i = int(_uni(rs) * n)
        for k in range(MAX_STRAND):
            if strand[k, S_KIND] == 0.0 and act[i] > 0.25:
                l, j = (i - 2) % n, (i + 2) % n
                ang = math.atan2(-(p[j, 0] - p[l, 0]), p[j, 1] - p[l, 1]) + 0.38 * _gau(rs)
                s = strand[k]
                s[:] = 0.0
                s[S_KIND] = FILO
                s[S_X], s[S_Y] = p[i, 0], p[i, 1]
                s[S_RX], s[S_RY] = p[i, 0], p[i, 1]
                s[S_DX], s[S_DY] = math.cos(ang), math.sin(ang)
                # Most are microspikes, bundles within the lamellipodium that hardly stick out of it
                s[S_LEN] = 2.0 + 6.5 * _uni(rs) ** 1.8 if _uni(rs) < 0.26 else 0.3 + 0.9 * _uni(rs)
                s[S_LIFE] = 4.0 + 9.0 * _uni(rs)
                s[S_BOW] = 0.07 * _gau(rs)
                break
    # Membrane that has slipped off a peg leaves a thin tether behind ...
    ball = c[ROUND]
    for a in range(MAX_FA):
        f = fa[a]
        if f[A_ON] == 0.0 or f[A_PEAK] < 0.22 or f[A_TETHER] < 0.0:
            continue
        v, _, _ = _sample(near, f[A_X] / GRID - ox, f[A_Y] / GRID - oy)
        if v < LOST:
            f[A_TETHER] = -1.0              # each peg leaves at most one
            if _uni(rs) > 0.45 + 1.6 * ball:
                continue
            _new_tether(c, p, n, strand, f[A_X], f[A_Y], 10.0 + 30.0 * _uni(rs) ** 1.5, 0.55 + 0.45 * _uni(rs), 1.2 + 3.5 * min(3.0 * ball, 1.0), rs)
    # ... and so does any retreating edge, wherever it still sticks to the glass
    for _ in range(_events(rs, (0.014 + 0.056 * min(3.0 * ball, 1.0)) * n, h) if c[PHASE] < DYING else 0):
        i = int(_uni(rs) * n)
        back = -net[i, NET_VEL]
        if back > 0.30 and act[i] < 0.35 and _uni(rs) < min(back / 1.6, 1.0):
            _new_tether(c, p, n, strand, p[i, 0], p[i, 1], 1.5 + 26.0 * _uni(rs) ** 3, 0.06 + 0.50 * _uni(rs) ** 2.5, 1.0 + 13.0 * _uni(rs) + 3.0 * min(3.0 * ball, 1.0), rs)
    for k in range(MAX_STRAND):
        s = strand[k]
        if s[S_KIND] == 0.0:
            continue
        s[S_AGE] += h
        rx, ry, d = _nearest(p, n, s[S_X], s[S_Y])
        # Roots glide along the membrane; one that draws in fast takes them with it
        ease = 1.0 - math.exp(-h / (1.2 - 0.95 * min(3.0 * ball, 1.0)))
        if s[S_KIND] == FILO or s[S_DY] == 0.0:
            s[S_RX] += (rx - s[S_RX]) * ease
            s[S_RY] += (ry - s[S_RY]) * ease
        d = math.hypot(s[S_X] - s[S_RX], s[S_Y] - s[S_RY])
        v, _, _ = _sample(near, s[S_X] / GRID - ox, s[S_Y] / GRID - oy)
        if s[S_KIND] == FILO:
            if s[S_AGE] < s[S_LIFE]:
                # Fast start, slowing towards the final length
                speed = 1.9 * min(s[S_AGE] / 0.8, 1.0) * max(1.0 - d / s[S_LEN], 0.0) * env[E_POLY]
                s[S_X] += speed * s[S_DX] * h
                s[S_Y] += speed * s[S_DY] * h
                goal = 1.0
            else:
                pull = 0.9 * min((s[S_AGE] - s[S_LIFE]) / 1.5, 1.0) * h / max(d, 0.5)
                s[S_X] += (s[S_RX] - s[S_X]) * min(pull, 1.0)
                s[S_Y] += (s[S_RY] - s[S_Y]) * min(pull, 1.0)
                goal = _step01(d / 2.0)
            if v > 0.62 and s[S_AGE] > 1.5:
                goal = 0.0                  # overrun by the advancing lamellipodium
        else:
            # Tethers of a rounded cell hold until its daughters have spread along them
            if s[S_AGE] < s[S_LIFE] or (ball > 0.25 and c[PHASE] < DYING):
                goal = 1.0 if d < 75.0 else 0.0
                s[S_AGE] = min(s[S_AGE], s[S_LIFE])
                s[S_DX] = 0.0
            else:
                # The grip on the glass fails: the tether recoils into the cell and leaves a trace
                if s[S_DX] == 0.0:
                    if _uni(rs) < 0.45 and d > 3.0 and ball < 0.1:
                        s[S_DY] = 1.0       # ... or it snaps at the cell and shrinks where it lies
                    else:
                        _new_trace(trace, s, rs)
                s[S_DX] += h
                pull = 1.0 - math.exp(-h * (0.22 - 0.10 * s[S_DY]) * min(s[S_DX] / 2.0, 1.0))
                if s[S_DY] > 0.0:
                    s[S_RX] += (s[S_X] - s[S_RX]) * pull
                    s[S_RY] += (s[S_Y] - s[S_RY]) * pull
                else:
                    s[S_X] += (s[S_RX] - s[S_X]) * pull
                    s[S_Y] += (s[S_RY] - s[S_Y]) * pull
                goal = _step01(d / 3.0) * (1.0 if s[S_DX] < 14.0 else 0.0)
            if v > 0.62:
                goal = 0.0
        tau = 1.0 if s[S_KIND] == FILO else 1.6
        s[S_G] += (goal - s[S_G]) * (1.0 - math.exp(-h / tau))
        s[S_W] += (s[S_G] - s[S_W]) * (1.0 - math.exp(-h / tau))
        if s[S_AGE] > 3.0 and goal < 0.05 and s[S_W] < 0.006:
            s[S_KIND] = 0.0
    for k in range(MAX_TRACE):
        t = trace[k]
        if t[T_ON] > 0.0:
            t[T_AGE] += h
            goal = 1.0 if t[T_AGE] < t[T_LIFE] else 0.0
            t[T_G] += (goal - t[T_G]) * (1.0 - math.exp(-h / 6.0))
            t[T_W] += (t[T_G] - t[T_W]) * (1.0 - math.exp(-h / 6.0))
            if goal == 0.0 and t[T_W] < 0.004:
                t[T_ON] = 0.0


@njit(cache=True)
def _new_tether(c, p, n, strand, x, y, life, thick, room, rs):
    """Hold on to the glass at ``(x, y)`` with a thin tube of membrane, if there is none close by."""
    slot = -1
    for k in range(MAX_STRAND):
        if strand[k, S_KIND] == 0.0:
            if slot < 0:
                slot = k
        elif strand[k, S_KIND] == RETRACT and (strand[k, S_X] - x) ** 2 + (strand[k, S_Y] - y) ** 2 < room * room:
            return
    if slot < 0:
        return
    s = strand[slot]
    s[:] = 0.0
    s[S_KIND] = RETRACT
    s[S_X], s[S_Y] = x, y
    s[S_RX], s[S_RY], _ = _nearest(p, n, x, y)
    s[S_LIFE] = life
    s[S_THICK] = thick
    slack = 1.0 - min(3.0 * c[ROUND], 1.0)  # those of a rounded cell are taut, hence almost straight
    s[S_BOW] = (0.035 + 0.09 * slack * _uni(rs)) * _gau(rs)
    s[S_LEN] = 0.02 + 0.96 * _uni(rs)       # decides on swellings and forks
    s[S_DY] = 0.0                           # 1 once it has snapped off the cell


@njit(cache=True)
def _new_trace(trace, s, rs):
    """A torn tether leaves a speck of membrane, sometimes a short streak, on the glass."""
    if _uni(rs) > 0.30:
        return
    for k in range(MAX_TRACE):
        t = trace[k]
        if t[T_ON] == 0.0:
            t[:] = 0.0
            t[T_ON] = 1.0
            t[T_X], t[T_Y] = s[S_X], s[S_Y]
            t[T_ANG] = math.atan2(s[S_Y] - s[S_RY], s[S_X] - s[S_RX])
            t[T_LEN] = 0.25 + 1.6 * _uni(rs) ** 4
            t[T_LIFE] = 60.0 + 200.0 * _uni(rs)
            return


@njit(cache=True)
def _ruffles_step(c, p, net, n, ruf, env, h, rs):
    """Folds of the dorsal membrane that rise at the leading edge and travel rearwards."""
    if c[LEAD] > 10.0 and _hit(rs, 0.30 * min(c[LEAD] / 35.0, 1.3) * env[E_POLY], h):
        # Where the network slides back because the edge has stalled, it folds up
        i, best = 0, 0.0
        for _ in range(10):
            j = int(_uni(rs) * n)
            if net[j, 0] * net[j, NET_SLIP] > best:
                i, best = j, net[j, 0] * net[j, NET_SLIP]
        for k in range(MAX_RUF):
            if ruf[k, R_ON] == 0.0 and best > 0.12:
                r = ruf[k]
                r[:] = 0.0
                r[R_ON] = 1.0
                r[R_ANG] = math.atan2(p[i, 1] - c[NY], p[i, 0] - c[NX])
                r[R_WID] = 5.0 + 9.0 * _uni(rs)
                r[R_D] = 0.4
                r[R_V] = 0.7 + 0.7 * _uni(rs)
                r[R_LIFE] = 4.0 + 5.0 * _uni(rs)
                break
    for k in range(MAX_RUF):
        r = ruf[k]
        if r[R_ON] == 0.0:
            continue
        r[R_AGE] += h
        r[R_D] += r[R_V] * h
        goal = 1.0 if r[R_AGE] < r[R_LIFE] else 0.0
        r[R_G] += (goal - r[R_G]) * (1.0 - math.exp(-h / 1.3))
        r[R_W] += (r[R_G] - r[R_W]) * (1.0 - math.exp(-h / 1.3))
        if goal == 0.0 and r[R_W] < 0.006:
            r[R_ON] = 0.0


# ── Nucleus, polarity, organelles ────────────────────────────────────────────

@njit(cache=True)
def _body_step(c, env, core, ox, oy, world, wh, h, rs):
    # Polarity persists, wanders slowly, and turns away from contacts
    a = math.exp(-h / 18.0)
    kick = 0.020 * math.sqrt(1.0 - a * a)
    k = math.hypot(c[KX], c[KY])
    turn = 0.0
    if k > 1e-4:
        away = math.atan2(-c[KY], -c[KX])
        turn = 0.09 * min(k * 14.0, 1.0) * math.sin(away - c[POL] + 0.05)
    # Polarity follows the protruding edge, and is steadied by fibres that already share an axis
    if c[LEAD] > 1.0:
        turn += FOLLOW * min(c[LEAD] / 30.0, 1.0) * math.sin(math.atan2(c[FRY], c[FRX]) - c[POL])
    turn += STEADY * (c[FIBY] * math.cos(2.0 * c[POL]) - c[FIBX] * math.sin(2.0 * c[POL]))
    # ... and by a long narrow body, which leaves room to advance only at its ends
    turn += LENGTHWISE * c[ELONG] * (1.0 - c[ROUND]) * math.sin(2.0 * (c[AXIS] - c[POL]))
    turn += 0.055 * 10.0 * env[E_STRAIN] * math.sin(2.0 * (env[E_SDIR] + 0.5 * math.pi - c[POL])) * 0.7
    # New arrivals head for the field; from a crowded one cells at the border move on
    for v, top, ang in ((c[NX], wh[0], 0.0), (c[NY], wh[1], 0.5 * math.pi)):
        out = max(-v, v - top)              # distance beyond the border, negative inside
        if v < 0.5 * top:
            ang += math.pi
        inward = env[E_RIM] * _step01((out + 8.0) / 16.0)
        leave = (1.0 - env[E_RIM]) * _step01((out + 45.0) / 40.0)
        turn += 0.16 * (leave - inward) * math.sin(ang - c[POL] + 0.05)
    c[POLV] = c[POLV] * a + kick * _gau(rs)
    c[POL] += (c[POLV] + turn * min(env[E_POLY] + 0.1, 1.0)) * h
    # Traction runs along the direction of travel and the long axis; weak in idle, round cells
    w = TRAVEL_PULL * _step01(c[LEAD] / (22.0 * c[SIZE])) * (1.0 - 0.5 * c[ISO])
    a = w * math.cos(2.0 * c[POL]) + c[ELONG] * math.cos(2.0 * c[AXIS])
    b = w * math.sin(2.0 * c[POL]) + c[ELONG] * math.sin(2.0 * c[AXIS])
    c[PULL], c[PULLW] = 0.5 * math.atan2(b, a), math.hypot(a, b)
    a = math.exp(-h / 35.0)
    c[MOOD] = c[MOOD] * a + math.sqrt(1.0 - a * a) * _gau(rs)

    # The nucleus is dragged by the cytoplasm: it lags, behind the centre of the cell
    lag = 5.0 * (1.0 - c[ROUND])
    gx, gy = c[CX] - lag * math.cos(c[POL]), c[CY] - lag * math.sin(c[POL])
    tau = 13.0 - 11.0 * c[ROUND]
    vx, vy = (gx - c[NX]) / tau, (gy - c[NY]) / tau
    # Nuclei of neighbours do not pass over each other
    d, x, y = max(0.45 * (c[NRX] + c[NRY]) * c[NSC] / GRID, 3.0), c[NX] / GRID, c[NY] / GRID
    push = np.zeros(4)
    for k in range(4):
        dx, dy = (d if k == 0 else -d if k == 1 else 0.0), (d if k == 2 else -d if k == 3 else 0.0)
        own, _, _ = _sample(core, x + dx - ox, y + dy - oy)
        push[k] = max(_sample_world(world, x + dx + WORLD_PAD, y + dy + WORLD_PAD) - own, 0.0)
    vx += 1.5 * (push[1] - push[0])
    vy += 1.5 * (push[3] - push[2])
    v = math.hypot(vx, vy)
    lim = 1.6 + 3.0 * c[ROUND]
    if v > lim:
        vx, vy = vx * lim / v, vy * lim / v
    e = 1.0 - math.exp(-h / 4.0)
    c[NVX] += (vx - c[NVX]) * e
    c[NVY] += (vy - c[NVY]) * e
    c[NX] += c[NVX] * h
    c[NY] += c[NVY] * h
    a = math.exp(-h / 22.0)
    c[NSPIN] = c[NSPIN] * a + 0.008 * math.sqrt(1.0 - a * a) * _gau(rs)
    c[NANG] += (c[NSPIN] + 0.035 * c[ELONG] * math.sin(2.0 * (c[AXIS] - c[NANG]))) * h


@njit(cache=True)
def _organelles_step(c, org, wide, ox, oy, h, rc):
    ca, sa = math.cos(c[NANG]), math.sin(c[NANG])
    xa, ya = math.cos(c[AXIS]), math.sin(c[AXIS])
    jd = math.exp(-h / 1.6)
    jk = math.sqrt(1.0 - jd * jd)
    wander = math.sqrt(0.22 * h)
    for k in range(org.shape[0]):
        o = org[k]
        x, y = o[O_X], o[O_Y]
        dx, dy = x - c[NX], y - c[NY]
        r = math.hypot(dx, dy) + 1e-6
        v, gx, gy = _sample(wide, x / GRID - ox, y / GRID - oy)
        body = _step01((v - 0.42) / 0.35)
        # Carried by the cytoplasm that surrounds the nucleus, less so far out
        share = 0.35 + 0.65 * math.exp(-(r / 42.0) ** 2)
        vx, vy = c[NVX] * share, c[NVY] * share
        # Crowded around the nucleus, along the cell axis; expelled from thin margins
        u, w = dx * xa + dy * ya, -dx * ya + dy * xa
        fu, fw = -u / 900.0, -w / 380.0
        # ... but not pressed against the nucleus
        young = (1.0 - c[GROWN]) * (1.0 - c[ROUND])
        far = 2.2 * _step01((r - 0.5 * (c[NRX] + c[NRY]) * c[NSC] - 1.0) / 9.0) * (1.0 - 0.9 * min(1.6 * young, 1.0))
        vx += (fu * xa - fw * ya) * far
        vy += (fu * ya + fw * xa) * far
        # A spreading cell takes its cytoplasm along
        vx += dx * 0.22 * young
        vy += dy * 0.22 * young
        rim = 0.80 - 0.45 * young     # a young cell has no bare margin yet
        if v < rim:
            g = math.hypot(gx, gy) + 1e-6
            press = (rim - v) * (2.2 + 9.0 * c[ROUND])
            vx += gx / g * press
            vy += gy / g * press
        if c[FUR] > 0.0:                    # the closing ring parts them between the daughters
            ax, ay = math.cos(c[SEPA]), math.sin(c[SEPA])
            along = dx * ax + dy * ay
            share = 2.2 * c[FUR] * math.exp(-(along / 6.0) ** 2) * (1.0 if along > 0.0 else -1.0)
            vx += share * ax
            vy += share * ay
        o[O_W] += (1.0 - o[O_W]) * (1.0 - math.exp(-h / 25.0))
        # Not through the nucleus
        u1, v1 = dx * ca + dy * sa, -dx * sa + dy * ca
        q = math.sqrt((u1 / (c[NRX] * c[NSC] + 1.0)) ** 2 + (v1 / (c[NRY] * c[NSC] + 1.0)) ** 2) + 1e-6
        if q < 1.0:
            push = (2.0 * (1.0 - q) + 0.15) * (1.0 - c[ROUND])
            u2, v2 = u1 / c[NRX], v1 / c[NRY]
            s = math.hypot(u2, v2) + 1e-6
            vx += (u2 * ca - v2 * sa) / s * push
            vy += (u2 * sa + v2 * ca) / s * push
        # Now and then a motor grabs a vesicle and runs it along a microtubule
        if o[O_LEFT] > 0.0:
            o[O_LEFT] -= h
            tx, ty = o[O_TX], o[O_TY]
        else:
            tx = ty = 0.0
            if o[O_ASPECT] < 1.3 and _hit(rc, 0.012, h):
                out = -1.0 if _uni(rc) < 0.62 else 1.0
                speed = (0.8 + 1.4 * _uni(rc)) * out
                tilt = 0.35 * _gau(rc)
                ct, st = math.cos(tilt), math.sin(tilt)
                o[O_TX] = speed * (dx * ct - dy * st) / r
                o[O_TY] = speed * (dx * st + dy * ct) / r
                o[O_LEFT] = 3.0 + 7.0 * _uni(rc)
        e = 1.0 - math.exp(-h / 0.8)
        o[O_VX] += (tx - o[O_VX]) * e
        o[O_VY] += (ty - o[O_VY]) * e
        o[O_X] = x + (vx + o[O_VX] * body) * h + wander * _gau(rc)
        o[O_Y] = y + (vy + o[O_VY] * body) * h + wander * _gau(rc)
        o[O_JX] = o[O_JX] * jd + jk * _gau(rc)
        o[O_JY] = o[O_JY] * jd + jk * _gau(rc)
        o[O_ANG] += 0.09 * math.sqrt(h) * _gau(rc) + 0.03 * math.sin(2 * (c[AXIS] - o[O_ANG])) * h
        o[O_BEND] += (0.0 - o[O_BEND]) * (1.0 - math.exp(-h / 6.0)) + 0.55 * math.sqrt(1.0 - math.exp(-h / 3.0)) * _gau(rc)


@njit(cache=True)
def _nucleus_step(form, nucl, h, rc):
    """Slow breathing of the nuclear outline and wandering of the nucleoli around their homes.

    The first half of each array is the present state, the second half its resting value.
    """
    a = math.exp(-h / 28.0)
    b = math.sqrt(1.0 - a * a)
    for k in range(N_FORM):
        form[k] = form[N_FORM + k] + (form[k] - form[N_FORM + k]) * a + 0.010 * b * _gau(rc)
    a = math.exp(-h / 40.0)
    b = math.sqrt(1.0 - a * a)
    for k in range(N_NUCL):
        if nucl[k, 2] > 0.0:
            for j, sd in ((0, 0.035), (1, 0.045), (3, 0.25)):
                nucl[k, j] = nucl[k, 6 + j] + (nucl[k, j] - nucl[k, 6 + j]) * a + sd * b * _gau(rc)


@njit(cache=True)
def _ease2(c, g, v, goal, tau, h):
    """Two filters in series: ``c[v]`` follows ``goal`` without a kink."""
    a = 1.0 - math.exp(-h / tau)
    c[g] += (goal - c[g]) * a
    c[v] += (c[g] - c[v]) * a


@njit(cache=True)
def _cycle_step(c, env, h, rs):
    """Clock of division and death.  The phases only set goals; everything visible eases after them.

    The nucleus condenses, the cell lets go of the glass and rounds up, chromosomes gather in a
    plate, the poles part, a contractile ring cuts the cell (see :meth:`Culture._divide`), and
    the daughters spread again.  Without a spindle the cell waits in metaphase; without a
    working ring it becomes binucleate.
    """
    c[AGE] += h
    c[PTIME] += h
    phase = int(c[PHASE])
    mitotic = phase == ROUNDING or phase == METAPHASE or phase == ANAPHASE
    dead = phase >= DYING
    _ease2(c, CONDG, COND, 1.0 if mitotic or dead else 0.0, 1.8 if mitotic else (6.0 if dead else 5.0), h)
    let_go = dead or (mitotic and (phase != ROUNDING or c[PTIME] > 3.0))
    _ease2(c, ROUNDG, ROUND, 1.0 if let_go else 0.0, 2.4 if mitotic else (4.0 if dead else 5.0), h)
    blebs = 0.0
    if phase == ANAPHASE:
        blebs = 0.75 * _step01((c[PTIME] - 2.0) / 2.0)
    elif phase == RESPREAD:
        blebs = 0.6 * _step01((9.0 - c[PTIME]) / 5.0)
    elif phase == DYING:
        blebs = _step01((c[PTIME] - 5.0) / 5.0) * _step01((c[WAIT] - c[PTIME]) / 6.0)
    c[BLEB] = blebs
    c[LIFT] += ((5.0 * c[ROUND] if phase != ADRIFT else 200.0) - c[LIFT]) * (1.0 - math.exp(-h / (3.0 if phase != ADRIFT else 110.0 / min(0.1 + c[PTIME] / 10.0, 1.0))))
    if not (mitotic or dead):
        c[NSC] += (1.0 - c[NSC]) * (1.0 - math.exp(-h / 55.0))
        c[GROWN] += (1.0 - c[GROWN]) * (1.0 - math.exp(-h / 70.0))
    # Distance between the two nuclei: poles of the spindle, or neighbours in a binucleate cell
    if c[TWIN] > 0.0:
        goal = 0.97 * R_HALF if phase == ANAPHASE else 1.04 * c[NRY] * c[NSC]
        lim = 2.4 if phase == ANAPHASE else 0.4
        v = min(max((goal - c[SEP]) / 1.6, -lim), lim)
        c[SEPV] += (v - c[SEPV]) * (1.0 - math.exp(-h / 0.8))
        c[SEP] = max(c[SEP] + c[SEPV] * h, 0.0)
        closing = phase == ANAPHASE and c[PTIME] > 2.0 and env[E_RING] > 0.45
        c[FUR] = min(max(c[FUR] + (h / FURROW if closing else -h / 4.0), 0.0), 1.0)
        if phase == INTERPHASE:
            c[SEPA] += 0.02 * math.sqrt(h) * _gau(rs)
    if mitotic and phase != ANAPHASE:       # the spindle rocks
        c[SEPA] += 0.055 * math.sqrt(h) * _gau(rs)
    area = c[AREA] / (math.pi * R_ROUND * R_ROUND)
    if phase == ROUNDING and ((c[ROUND] > 0.96 and area < 1.35) or c[PTIME] > 30.0):
        c[PHASE], c[PTIME], c[WAIT] = METAPHASE, 0.0, 8.0 + 8.0 * _uni(rs)
    elif phase == METAPHASE:
        if env[E_SPINDLE] < 0.5:            # no microtubules: the checkpoint holds
            c[PTIME] = max(c[PTIME] - h, 0.0)
        elif c[PTIME] > c[WAIT]:
            c[PHASE], c[PTIME], c[TWIN], c[SEP], c[SEPV], c[FUR] = ANAPHASE, 0.0, 1.0, 0.0, 0.0, 0.0
    elif phase == ANAPHASE and c[PTIME] > 26.0:
        c[PHASE], c[PTIME] = RESPREAD, 0.0  # the ring has failed
    elif phase == RESPREAD and c[PTIME] > 30.0:
        c[PHASE], c[PTIME] = INTERPHASE, 0.0
    elif phase == DYING and c[PTIME] > c[WAIT]:
        c[PHASE], c[PTIME] = ADRIFT, 0.0


@njit(cache=True)
def _surroundings(c, env, e):
    """Rates inside one cell: those of the medium, changed by its own state."""
    for k in range(NE):
        e[k] = env[k]
    r = c[ROUND]
    if r > 1e-4:
        size = R_DEAD if c[PHASE] >= DYING else R_ROUND
        if c[TWIN] > 0.0 and c[PHASE] == ANAPHASE:      # two daughters have more outline to fill
            size = math.sqrt(size * size + (2.0 * R_HALF * R_HALF - size * size) * min(c[SEP] / (0.97 * R_HALF), 1.0))
        full = c[AREA0] * env[E_SHRINK] * c[GROWN]
        e[E_SHRINK] = (full + (math.pi * size * size - full) * r) / c[AREA0]
        e[E_POLY] *= 1.0 - r
        e[E_ASM] *= (1.0 - r) ** 2
        e[E_TURN] += 0.30 * r
        e[E_CONTRACT] += (3.0 * max(env[E_CONTRACT], 0.5) - env[E_CONTRACT]) * r
        e[E_CLING] *= 1.0 - r
        e[E_BRANCH] *= 1.0 - r
    else:
        e[E_SHRINK] *= c[GROWN]


@njit(cache=True)
def _blebs_step(c, bleb, h, rs):
    """Membrane blisters: they swell fast, are caught by new cortex and drawn in slowly."""
    if _hit(rs, 1.5 * c[BLEB], h):
        for k in range(MAX_BLEB):
            if bleb[k, B_ON] == 0.0:
                b = bleb[k]
                b[B_ON], b[B_AGE] = 1.0, 0.0
                b[B_ANG] = 2.0 * math.pi * _uni(rs)
                if c[PHASE] == ANAPHASE:    # at the poles, away from the ring
                    b[B_ANG] = c[SEPA] + (math.pi if _uni(rs) < 0.5 else 0.0) + 0.6 * _gau(rs)
                b[B_SIZE] = 1.0 + 2.4 * _uni(rs) ** 1.5
                b[B_WID] = 1.3 + 0.55 * b[B_SIZE] * (0.8 + 0.5 * _uni(rs))
                b[B_LIFE] = 3.0 + 3.5 * _uni(rs)
                break
    for k in range(MAX_BLEB):
        if bleb[k, B_ON] > 0.0:
            bleb[k, B_AGE] += h
            if bleb[k, B_AGE] > bleb[k, B_LIFE]:
                bleb[k, B_ON] = 0.0


@njit(cache=True)
def _chromosomes_step(c, chrom, h, rs):
    """Chromosomes condense where they lie, gather on the plate, part and pack into two nuclei."""
    phase = int(c[PHASE])
    ax, ay = math.cos(c[SEPA]), math.sin(c[SEPA])
    ca, sa = math.cos(c[NANG]), math.sin(c[NANG])
    ja = math.exp(-h / 1.5)
    jb = math.sqrt(1.0 - ja * ja)
    gather = _step01((c[ROUND] - 0.45) / 0.45) if phase <= ANAPHASE and phase >= ROUNDING else 0.0
    for k in range(N_CHROM):
        q = chrom[k]
        q[H_JS] = q[H_JS] * ja + jb * _gau(rs)
        q[H_JT] = q[H_JT] * ja + jb * _gau(rs)
        u, v = q[H_HU] * c[NRX] * c[NSC], q[H_HV] * c[NRY] * c[NSC]
        x, y, z = u * ca - v * sa, u * sa + v * ca, 0.0
        tau, turn = 2.6, 0.0
        if phase >= DYING:
            # A dead nucleus shrinks and breaks into a few dense lumps
            k0 = int(q[H_LUMP])
            r = 2.7 * (0.35 + 0.2 * k0) * _step01((c[PTIME] - 9.0) / 9.0) if phase == DYING else 2.7 * (0.35 + 0.2 * k0)
            x, y = r * math.cos(2.4 * k0) + 0.30 * u, r * math.sin(2.4 * k0) + 0.30 * v
            tau = 5.0
        elif phase == ANAPHASE:
            pack = 0.86 - 0.30 * _step01((c[PTIME] - 2.0) / 7.0)
            lag = 0.45 * q[H_JS] * (1.0 - _step01((c[PTIME] - 3.0) / 5.0)) + 0.055 * q[H_PT] ** 2 * _step01(c[SEP] / 6.0)
            x, y = lag * ax - pack * q[H_PT] * ay, lag * ay + pack * q[H_PT] * ax
            z, tau, turn = pack * q[H_PZ], 1.0, 1.0
        elif gather > 0.0:
            s, t = 0.42 * q[H_JS], q[H_PT] + 0.25 * q[H_JT]
            x += (s * ax - t * ay - x) * gather
            y += (s * ay + t * ax - y) * gather
            z = q[H_PZ] * gather
            tau, turn = q[H_TAU], gather
        e = 1.0 - math.exp(-h / tau)
        q[H_X] += (x - q[H_X]) * e
        q[H_Y] += (y - q[H_Y]) * e
        q[H_Z] += (z - q[H_Z]) * e
        # Arms point along the plate in metaphase and trail behind in anaphase
        goal = c[SEPA] + (0.5 * math.pi if phase != ANAPHASE else 0.35 * q[H_PT] / PLATE)
        q[H_ANG] += 0.5 * math.sin(2.0 * (goal - q[H_ANG])) * turn * (1.0 - math.exp(-h / 2.0)) + 0.10 * math.sqrt(h) * _gau(rs)


@njit(cache=True)
def _drift_step(c, p, n, org, h, rs):
    """A dead cell that has come off the glass is carried away by the medium."""
    a = math.exp(-h / 14.0)
    b = math.sqrt(1.0 - a * a) * 1.1
    c[DRX] = c[DRX] * a + b * _gau(rs)
    c[DRY] = c[DRY] * a + b * _gau(rs)
    go = _step01(c[PTIME] / 12.0) * h
    dx, dy = c[DRX] * go, c[DRY] * go
    c[NX] += dx
    c[NY] += dy
    for i in range(n):
        p[i, 0] += dx
        p[i, 1] += dy
    for k in range(org.shape[0]):
        org[k, O_X] += dx
        org[k, O_Y] += dy


@njit(cache=True, nogil=True)
def advance(start, end, s, env, h, wh, detail):
    """One internal step of length ``h`` for the cells ``start .. end``.

    Cells only see each other through the dish map, which is refreshed between steps, and
    each has its own random stream: they can be advanced in any order and on any thread.
    ``detail`` also moves what does not act back on the cells.
    """
    t = s.clock[0]
    e = np.empty(NE)
    for m in range(start, end):
        c, p, n = s.c[m], s.p[m], s.n[m]
        if c[LIVE] == 0.0:
            continue
        ox, oy = s.ox[m], s.oy[m]
        near, net = s.near[m], s.net[m]
        rs, rc, uid = s.rs[m:m + 1], s.rc[m:m + 1], s.uid[m:m + 1]
        _cycle_step(c, env, h, rs)
        _surroundings(c, env, e)
        _measure(c, p, n)
        if c[PHASE] == ADRIFT:
            _drift_step(c, p, n, s.org[m], h, rs)
        n = _outline_step(c, p, s.act[m], net, s.cort[m], s.con[m], n, s.fa[m], s.noise[m], e, s.core[m], ox, oy, s.world, wh, h, rs)
        s.n[m] = n
        _adhesions_step(c, p, s.act[m], n, s.fa[m], e, near, ox, oy, uid, t, h, rs)
        _seed_fibres(c, p, s.act[m], n, s.fa[m], s.fib[m], s.fnode[m], e, near, s.dirs[m], ox, oy, uid, t, h, rs)
        _fibres_step(c, s.fa[m], s.fib[m], s.fnode[m], e, near, s.dirs[m], ox, oy, h, rs)
        _body_step(c, e, s.core[m], ox, oy, s.world, wh, h, rs)
        _strands_step(c, p, s.act[m], net, n, s.fa[m], s.strand[m], s.trace[m], e, near, ox, oy, h, rc)
        if c[BLEB] > 0.0 or s.bleb[m, :, B_ON].any():
            _blebs_step(c, s.bleb[m], h, rc)
        if c[PHASE] != INTERPHASE or c[COND] > 1e-3:
            _chromosomes_step(c, s.chrom[m], h, rc)
        if detail:
            _ruffles_step(c, p, net, n, s.ruf[m], e, h, rc)
            _nucleus_step(s.form[m, 0], s.nucl[m, 0], h, rc)
            _nucleus_step(s.form[m, 1], s.nucl[m, 1], h, rc)
            _organelles_step(c, s.org[m], s.wide[m], ox, oy, h, rc)


_TILES: tuple[np.ndarray, np.ndarray] | None = None


def noise_tiles() -> tuple[np.ndarray, np.ndarray]:
    """Two periodic Gaussian noise tiles (128 um at 4 px/um) with ~0.5 and ~1.6 um grain."""
    global _TILES
    if _TILES is None:
        rng = np.random.default_rng(20260409)
        k = np.fft.fftfreq(512)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        out = []
        for grain_um in (0.46, 1.6):
            g = np.exp(-2.0 * (np.pi * grain_um * 4.0) ** 2 * k2)
            tile = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((512, 512))) * g))
            out.append(((tile - tile.mean()) / tile.std()).astype(np.float32))
        _TILES = tuple(out)
    return _TILES


_STREAKS: np.ndarray | None = None


def streak_tile() -> np.ndarray:
    """Periodic Gaussian noise drawn out along x: the pattern of fine parallel actin bundles."""
    global _STREAKS
    if _STREAKS is None:
        rng = np.random.default_rng(20260713)
        k = np.fft.fftfreq(512)
        g = np.exp(-2.0 * np.pi ** 2 * 16.0 * ((7.5 * k[None, :]) ** 2 + (0.17 * k[:, None]) ** 2))
        g *= 1.0 - np.exp(-2.0 * np.pi ** 2 * 16.0 * (1.3 * k[:, None]) ** 2)      # no broad bands
        tile = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((512, 512))) * g))
        _STREAKS = ((tile - tile.mean()) / tile.std()).astype(np.float32)
    return _STREAKS


# ── Culture ──────────────────────────────────────────────────────────────────

# kind: spread area (um^2), its log spread, half-width of the front (um), isotropy, tail, speed, fibres
CELL_KINDS = {
    "spindle": (1900.0, 0.24, 11.0, 0.0, 0.8, 1.15, 34),
    "typical": (3100.0, 0.30, 26.0, 0.0, 1.0, 1.05, 56),
    "star": (3000.0, 0.22, 20.0, 0.0, 0.6, 1.0, 44),
    "large": (7200.0, 0.18, 55.0, 0.60, 0.7, 0.8, 84),
    "round": (1050.0, 0.12, 13.0, 0.85, 1.0, 0.6, 8),
}
KINDS = tuple(CELL_KINDS)
KIND_SHARE = np.cumsum([0.28, 0.30, 0.24, 0.14, 0.04])
BINUCLEATE = 0.06           # share of founders with two nuclei

DIVISION_EVERY = 58.0       # mean time between divisions in a dish of 18 cells
DEATH_EVERY = 250.0         # and between deaths
CENTRE_BIAS = 4.0           # divisions are picked preferentially in the middle of the dish
GONE = 95.0                 # height at which a detached cell is out of sight (um)


def _streams(seed: int, n: int) -> np.ndarray:
    """Well separated starting points of the random streams of ``n`` cells."""
    return np.random.SeedSequence(seed).generate_state(n, np.uint64)


def _wobble(rng: np.random.Generator, th: np.ndarray) -> np.ndarray:
    return 1.0 + 0.05 * np.cos(3 * th + rng.uniform(0, 6)) + 0.05 * np.sin(2 * th + rng.uniform(0, 6))


class Culture:
    """All fibroblasts of a dish and the clock that drives them.

    The dish is open: cells divide, die, crawl out of the simulated area and wander in, around
    the requested number.  Each cell occupies a row of the state arrays while it lives
    (``c[row, LIVE]``); ``c[row, CID]`` names it for good.
    """

    def __init__(self, n_cells: int, width: float, height: float, seed: int, warmup: float = 110.0):
        self.width, self.height = float(width), float(height)
        self.n_cells = int(n_cells)
        self.n_rows = n = self.n_cells + max(5, self.n_cells // 2) if self.n_cells else 0
        self.env = ENV_REST.copy()
        self._size = np.array([self.width, self.height])
        gh, gw = (int(q / GRID) + 3 + 2 * WORLD_PAD for q in (self.height, self.width))
        self.s = State(
            c=np.zeros((n, NC)), p=np.zeros((n, MAX_P, 2)), act=np.zeros((n, MAX_P)),
            net=np.zeros((n, MAX_P, N_COL)),
            cort=np.zeros((n, MAX_P)), con=np.zeros((n, MAX_P)), n=np.zeros(n, np.int64),
            fa=np.zeros((n, MAX_FA, NA)), fib=np.zeros((n, MAX_FIB, NF)),
            fnode=np.zeros((n, MAX_FIB, N_NODE, 2)), strand=np.zeros((n, MAX_STRAND, NS)),
            ruf=np.zeros((n, MAX_RUF, NR)), org=np.zeros((n, N_ORG, NO)),
            form=np.zeros((n, 2, 2 * N_FORM)), nucl=np.zeros((n, 2, N_NUCL, 12)), spots=np.zeros((n, 2, N_SPOT, 6)),
            noise=np.zeros((n, N_BIN + N_FINE)),
            near=np.zeros((n, WIN, WIN), np.float32), wide=np.zeros((n, WIN, WIN), np.float32),
            ox=np.zeros(n), oy=np.zeros(n), world=np.zeros((gh, gw), np.float32),
            rs=_streams(seed * 7919 + 17, n), rc=_streams(seed * 104729 + 71, n),
            uid=np.arange(n, dtype=np.int64) * UID_SPAN, clock=np.zeros(1),
            core=np.zeros((n, WIN, WIN), np.float32), trace=np.zeros((n, MAX_TRACE, NT)),
            bleb=np.zeros((n, MAX_BLEB, NB)), chrom=np.zeros((n, N_CHROM, NH)),
            dirs=np.zeros((n, DIR_WIN, DIR_WIN, 2), np.float32),
        )
        self._field_age = 0.0
        self._tiles = noise_tiles()
        self.grain = self._tiles          # churning cytoplasmic texture (fine, coarse)
        self.chromatin = 0.35 * self._tiles[0] + 0.94 * self._tiles[1]
        self._fine_grain: tuple | None = None
        self.streaks = self._streaks = streak_tile()
        self.comb_levels: tuple | None = None
        self._grain_rng = np.random.default_rng(seed * 6007 + 31)
        self.stain = np.ones((n, 2))      # DAPI and phalloidin staining level per cell
        self.rng = rng = np.random.default_rng(seed + 4099)
        self._next_id = 0
        self._next_division = self._next_death = math.inf
        self._seed_cells(rng)
        self.refresh_fields()
        if n:
            # Let adhesions, fibres and outlines settle into a crawling steady state
            self.run(warmup, 0.5, detail=False)
            for m in self.rows():
                self._fill_cell(m, rng)
            # Somebody is always dividing: the visitor need not wait for it
            self.run(4.0, 0.5)
            self._try_division(1e3)         # in the middle, where every objective shows it
            self.run(9.0, 0.5)
            self._next_division = rng.uniform(16.0, 26.0)
            self._next_death = rng.uniform(45.0, 80.0) * self._rarity()
        self.s.clock[0] = 0.0
        self.s.fa[..., A_BORN] -= warmup
        self.s.fib[..., F_BORN] -= warmup

    def rows(self) -> list[int]:
        """Rows of the state arrays that hold a cell, oldest cell first."""
        live = np.flatnonzero(self.s.c[:, LIVE] > 0.0)
        return [int(m) for m in live[np.argsort(self.s.c[live, CID], kind="stable")]]

    def _rarity(self) -> float:
        """Events are rarer in a sparse dish, but not in proportion."""
        return (18.0 / max(self.n_cells, 1)) ** 0.7

    # -- founding -------------------------------------------------------------

    def _seed_cells(self, rng: np.random.Generator) -> None:
        n = self.n_cells
        margin = min(24.0, 0.25 * self.width)
        flow = rng.uniform(0.0, math.pi)      # loose common alignment of a sub-confluent culture
        # Every culture has slender, ordinary, large flat and a few poorly spread cells
        kinds = rng.permutation([KINDS[int(np.searchsorted(KIND_SHARE, (m + rng.random()) / n))] for m in range(n)]) if n else ()
        spots: list[tuple[float, float]] = []
        for m in range(n):
            best, spot = -1.0, (0.0, 0.0)
            for _ in range(40):
                q = rng.uniform(margin, self.width - margin), rng.uniform(margin, self.height - margin)
                gap = min((math.hypot(q[0] - x, q[1] - y) for x, y in spots), default=1e9)
                if gap > best:
                    best, spot = gap, q
                if gap > 70.0:
                    break
            spots.append(spot)
            pol = flow + rng.normal(0.0, 0.55) + (math.pi if rng.random() < 0.5 else 0.0)
            self._found(m, rng, str(kinds[m]), spot, pol)

    def _found(self, m: int, rng: np.random.Generator, kind: str, spot, pol: float) -> None:
        """Put a young cell of the given kind into row ``m``; mechanics gives it its shape."""
        s, c = self.s, self.s.c[m]
        self._clear(m)
        c[LIVE], c[CID], c[MOTHER], c[AGE] = 1.0, self._next_id, -1.0, rng.uniform(150.0, 600.0)
        self._next_id += 1
        c[NX], c[NY], c[POL], c[NSC], c[GROWN] = spot[0], spot[1], pol, 1.0, 1.0
        c[NANG] = pol + rng.normal(0.0, 0.3)
        area, spread, fan, iso, trail, speed, fibres = CELL_KINDS[kind]
        c[AREA0] = area * math.exp(np.clip(rng.normal(0.0, spread), -2 * spread, 2 * spread))
        c[SIZE] = math.sqrt(c[AREA0] / AREA_MEAN)
        c[SPEED] = speed * rng.uniform(0.85, 1.25)
        c[MOOD] = rng.normal()
        c[FAN] = fan * rng.uniform(0.8, 1.25)
        c[ISO] = iso
        if kind == "star":
            c[ARM1], c[ARM2], c[ARMW] = rng.uniform(1.6, 2.6), -rng.uniform(1.6, 2.6), rng.uniform(0.6, 0.95)
        c[TRAIL] = trail * rng.uniform(0.4, 1.4)
        c[FIB_TARGET] = round(fibres * rng.uniform(0.55, 1.35))
        c[NRX] = rng.uniform(9.2, 12.0) * c[SIZE] ** 0.25
        c[NRY] = c[NRX] * rng.uniform(0.56, 0.80)
        if rng.random() < BINUCLEATE and kind != "spindle":
            c[TWIN], c[SEP], c[SEPA] = 1.0, 0.8 * c[NRY], c[NANG] + 0.5 * math.pi
        s.noise[m] = rng.normal(size=N_BIN + N_FINE)
        # A lopsided drop with its blunt side in front; mechanics does the rest
        a = (1.55 - 0.45 * iso) * math.sqrt(c[AREA0] / math.pi)
        b = c[AREA0] / math.pi / a
        k = MAX_P // 3
        th = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
        r = _wobble(rng, th)
        u, v = a * r * np.cos(th), b * r * np.sin(th) * (1.0 + 0.35 * np.cos(th))
        s.p[m, :k, 0] = spot[0] + u * math.cos(pol) - v * math.sin(pol)
        s.p[m, :k, 1] = spot[1] + u * math.sin(pol) + v * math.cos(pol)
        s.n[m] = k
        self.stain[m] = np.clip(np.exp(rng.normal(0.0, (0.15, 0.32))), 0.55, 1.7)
        for q in (0, 1):
            self._fill_nucleus(m, q, rng)
        _measure(c, s.p[m], k)

    def _clear(self, m: int) -> None:
        """Empty a row; the counters and random streams of the row run on."""
        s = self.s
        for a in (s.c, s.p, s.act, s.net, s.cort, s.con, s.fa, s.fib, s.fnode, s.strand, s.ruf, s.org, s.form, s.nucl,
                  s.spots, s.noise, s.near, s.wide, s.core, s.trace, s.bleb, s.chrom):
            a[m] = 0.0
        s.n[m] = 0

    def _fill_cell(self, m: int, rng: np.random.Generator, fresh: np.ndarray | None = None) -> None:
        """Vesicles, droplets and mitochondria of a cell (or only those marked ``fresh``)."""
        c = self.s.c[m]
        n = N_ORG
        th = rng.uniform(0, 2 * math.pi, n)
        rad = 1.15 + np.abs(rng.normal(0.0, 1.0, n)) * 0.85
        u, v = rad * np.cos(th) * (c[NRX] + 5.0), rad * np.sin(th) * (c[NRY] + 2.0)
        if fresh is not None:                    # daughters are small
            u, v = 0.5 * u, 0.5 * v
        ca, sa = math.cos(c[AXIS]), math.sin(c[AXIS])
        o = np.zeros((n, NO))
        o[:, O_X], o[:, O_Y] = c[NX] + u * ca - v * sa, c[NY] + u * sa + v * ca
        kind = np.arange(n) / n                  # the first are droplets, the last mitochondria
        mito, drop = kind > 0.66, kind < 0.05
        o[:, O_R] = np.where(drop, rng.uniform(0.60, 1.05, n), 0.22 + 0.34 * rng.random(n) ** 1.6)
        o[:, O_R] = np.where(mito, rng.uniform(0.20, 0.30, n), o[:, O_R])
        o[:, O_AMP] = np.where(drop, rng.uniform(0.7, 1.0, n), rng.uniform(0.25, 0.80, n))
        o[:, O_ASPECT] = np.where(mito, 5.0 + 11.0 * rng.random(n) ** 1.4, 1.0)
        o[:, O_ANG] = np.where(mito, np.arctan2(u * sa + v * ca, u * ca - v * sa), 0.0) + rng.normal(0.0, 0.6, n)
        o[:, O_Z] = rng.normal(0.0, 1.0, n)
        o[:, O_W] = 1.0 if fresh is None else 0.0
        if fresh is None:
            self.s.org[m] = o
        else:
            self.s.org[m, fresh] = o[fresh]

    def _fill_nucleus(self, m: int, side: int, rng: np.random.Generator) -> None:
        """Outline, nucleoli and chromocentres of one nucleus."""
        s, c = self.s, self.s.c[m]
        sd = np.concatenate([np.repeat([0.036, 0.026, 0.011, 0.005], 2), [1.0]])
        s.form[m, side, N_FORM:] = rng.normal(0.0, 1.0, N_FORM) * sd
        s.form[m, side, :N_FORM] = s.form[m, side, N_FORM:]
        placed: list[tuple[float, float, float]] = []
        s.nucl[m, side] = 0.0
        for _ in range(int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.14, 0.26, 0.28, 0.17, 0.10, 0.05]))):
            size = float(np.clip(1.25 * math.exp(rng.normal(0.0, 0.42)), 0.55, 2.4))
            for _ in range(20):
                r, th = 0.68 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
                x, y = r * math.cos(th), r * math.sin(th)
                if r + size / c[NRY] > 0.93:
                    continue                # stays clear of the envelope
                if all(math.hypot((x - a) * c[NRX], (y - b) * c[NRY]) > size + q + 0.4 for a, b, q in placed):
                    k = len(placed)
                    placed.append((x, y, size))
                    s.nucl[m, side, k, 6:] = x, y, size, rng.normal(0.0, 1.0), rng.uniform(0.55, 0.95), rng.uniform(0, math.pi)
                    break
        s.nucl[m, side, :, :6] = s.nucl[m, side, :, 6:]
        r, th = 0.88 * np.sqrt(rng.random(N_SPOT)), rng.uniform(0, 2 * math.pi, N_SPOT)
        s.spots[m, side] = np.stack([
            r * np.cos(th), r * np.sin(th), 0.40 + 0.75 * rng.random(N_SPOT) ** 2, rng.uniform(0.25, 1.0, N_SPOT),
            rng.uniform(0.6, 1.0, N_SPOT), rng.uniform(0, math.pi, N_SPOT)], axis=1)

    # -- division, death, coming and going --------------------------------------

    def _free_row(self) -> int:
        free = np.flatnonzero(self.s.c[:, LIVE] == 0.0)
        return int(free[0]) if len(free) else -1

    def _population(self) -> int:
        c = self.s.c
        return int(np.count_nonzero((c[:, LIVE] > 0.0) & (c[:, PHASE] < DYING)))

    def _candidates(self) -> np.ndarray:
        """Grown interphase cells that are fully in the field."""
        c = self.s.c
        edge = min(30.0, 0.2 * self.width)
        inside = np.all((c[:, [NX, NY]] > edge) & (c[:, [NX, NY]] < self._size - edge), axis=1)
        return np.flatnonzero((c[:, LIVE] > 0.0) & (c[:, PHASE] == INTERPHASE) & (c[:, GROWN] > 0.93) & (c[:, TWIN] == 0.0)
                              & (c[:, AGE] > 60.0) & (c[:, ROUND] < 0.02) & inside)

    def _pick(self, rows: np.ndarray, bias: float) -> int:
        d = np.abs(self.s.c[rows][:, [NX, NY]] / self._size - 0.5).max(axis=1)
        w = np.where(d < 0.22, bias, 1.0)
        return int(self.rng.choice(rows, p=w / w.sum()))

    def _try_division(self, bias: float = CENTRE_BIAS) -> bool:
        """Send a cell into mitosis if there is one that is ready."""
        rows = self._candidates()
        if len(rows) == 0 or np.count_nonzero(self.s.c[:, LIVE]) >= self.n_rows - 1:
            return False
        self.start_mitosis(self._pick(rows, bias))
        return True

    def start_mitosis(self, m: int) -> None:
        """The cell in row ``m`` begins to condense its chromosomes and to round up."""
        s, c, rng = self.s, self.s.c[m], self.rng
        c[PHASE], c[PTIME] = ROUNDING, 0.0
        c[SEPA] = c[AXIS] + rng.normal(0.0, 0.25)       # spindles follow the long axis of the cell
        self._scatter_chromosomes(m)
        self._fill_nucleus(m, 1, rng)

    def start_death(self, m: int) -> None:
        """The cell in row ``m`` shrinks, blebs, breaks up its nucleus and will come off the glass."""
        c = self.s.c[m]
        c[PHASE], c[PTIME], c[WAIT] = DYING, 0.0, 24.0 + 14.0 * self.rng.random()
        self._scatter_chromosomes(m)

    def _scatter_chromosomes(self, m: int) -> None:
        """Chromosomes begin where their territories lie in the nucleus."""
        c, h, rng = self.s.c[m], self.s.chrom[m], self.rng
        r, th = 0.92 * np.sqrt(rng.random(N_CHROM)), rng.uniform(0, 2 * math.pi, N_CHROM)
        h[:, H_HU], h[:, H_HV] = r * np.cos(th), r * np.sin(th)
        u, v = h[:, H_HU] * c[NRX] * c[NSC], h[:, H_HV] * c[NRY] * c[NSC]
        ca, sa = math.cos(c[NANG]), math.sin(c[NANG])
        h[:, H_X], h[:, H_Y], h[:, H_Z] = u * ca - v * sa, u * sa + v * ca, 0.0
        h[:, H_ANG], h[:, H_LEN] = rng.uniform(0, math.pi, N_CHROM), rng.uniform(1.1, 2.9, N_CHROM)
        r, th = PLATE * np.sqrt(rng.random(N_CHROM)), rng.uniform(0, 2 * math.pi, N_CHROM)
        h[:, H_PT], h[:, H_PZ] = r * np.cos(th), r * np.sin(th)
        h[:, H_JS], h[:, H_JT] = rng.normal(size=(2, N_CHROM))
        h[:, H_TAU] = 1.6 + 4.0 * rng.random(N_CHROM) ** 3      # stragglers reach the plate late
        h[:, H_LUMP] = rng.integers(0, 5, N_CHROM)

    def _divide(self, m: int) -> bool:
        """Cut a cell in two once the ring has closed.

        The outline is cut across the bridge where it is thinnest, so nothing moves at that
        moment: each half keeps its share of membrane, organelles, tethers and chromosomes.
        """
        s, c = self.s, self.s.c[m]
        n = int(s.n[m])
        ax, ay = math.cos(c[SEPA]), math.sin(c[SEPA])
        d = s.p[m, :n] - (c[NX], c[NY])
        along, across = d[:, 0] * ax + d[:, 1] * ay, -d[:, 0] * ay + d[:, 1] * ax
        waist = np.abs(along) < 3.0
        up, down = np.flatnonzero(waist & (across > 0.0)), np.flatnonzero(waist & (across <= 0.0))
        q = self._free_row()
        if q < 0 or len(up) == 0 or len(down) == 0:
            return False
        i, j = int(up[np.argmin(across[up])]), int(down[np.argmax(across[down])])
        if across[i] - across[j] > NECK:
            return False
        rng = self.rng
        rings = [np.arange(a, b + 1 if b > a else b + n + 1) % n for a, b in ((i, j), (j, i))]
        if along[rings[0]].mean() < 0.0:
            rings.reverse()
        if min(len(r) for r in rings) < 9:
            return False
        mother = c[CID]
        for a in s[:6] + (s.fa, s.fib, s.fnode, s.strand, s.org, s.form, s.nucl, s.spots, s.noise, s.near, s.wide,
                          s.core, s.trace, s.bleb, s.chrom, s.dirs, s.ox, s.oy, s.ruf, self.stain):
            a[q] = a[m]
        cx, cy, sep = c[NX], c[NY], c[SEP]
        for row, ring, side in ((m, rings[0], 1.0), (q, rings[1], -1.0)):
            k = len(ring)
            for a in (s.p, s.act, s.net, s.cort, s.con):
                a[row, :k] = a[row, ring]
            s.n[row] = k
            d = s.c[row]
            d[CID], d[MOTHER], d[AGE] = self._next_id, mother, 0.0
            self._next_id += 1
            d[PHASE], d[PTIME], d[TWIN], d[FUR], d[SEP], d[SEPV] = RESPREAD, 0.0, 0.0, 0.0, 0.0, 0.0
            d[NX], d[NY] = cx + side * sep * ax, cy + side * sep * ay
            d[POL] = c[SEPA] + (0.0 if side > 0.0 else math.pi) + rng.normal(0.0, 0.45)
            d[NANG] = c[SEPA] + 0.5 * math.pi
            d[NSC], d[GROWN], d[NSPIN] = 0.58, 0.62, 0.0
            grown = float(np.clip(d[AREA0] * rng.uniform(0.80, 1.15), 1500.0, 7500.0))
            d[AREA0], d[SIZE] = grown, math.sqrt(grown / AREA_MEAN)
            d[NRX] = rng.uniform(9.2, 11.4) * d[SIZE] ** 0.25
            d[NRY] = d[NRX] * rng.uniform(0.58, 0.80)
            d[MOOD] = 1.0 + 0.4 * rng.normal()          # daughters set off briskly
            s.noise[row] = rng.normal(size=N_BIN + N_FINE)
            s.ruf[row] = 0.0
            for a, kx, ky, on in ((s.fa, A_X, A_Y, A_ON), (s.strand, S_RX, S_RY, S_KIND), (s.trace, T_X, T_Y, T_ON),
                                  (s.fib, F_X0, F_Y0, F_KIND)):
                other = ((a[row, :, kx] - cx) * ax + (a[row, :, ky] - cy) * ay) * side < 0.0
                a[row, other, on] = 0.0
            o = s.org[row]
            other = ((o[:, O_X] - cx) * ax + (o[:, O_Y] - cy) * ay) * side < 0.0
            self._fill_cell(row, rng, other)
            if side < 0.0:                              # sister chromatids are mirror images
                h = s.chrom[row]
                w = 2.0 * (h[:, H_X] * ax + h[:, H_Y] * ay)
                h[:, H_X] -= w * ax
                h[:, H_Y] -= w * ay
                h[:, H_ANG] = 2.0 * c[SEPA] - h[:, H_ANG]
                s.form[row, 0], s.nucl[row, 0], s.spots[row, 0] = s.form[row, 1], s.nucl[row, 1], s.spots[row, 1]
            _measure(d, s.p[row], s.n[row])
        return True

    def _admit(self) -> None:
        """A cell from the neighbouring glass heads for the emptiest stretch of the border."""
        rng, best, spot = self.rng, -1.0, None
        cells = self.s.c[self.s.c[:, LIVE] > 0.0][:, [NX, NY]]
        for _ in range(12):
            u, side = rng.uniform(0.1, 0.9), int(rng.integers(4))
            x, y = ((u * self.width, -85.0), (u * self.width, self.height + 85.0),
                    (-85.0, u * self.height), (self.width + 85.0, u * self.height))[side]
            gap = np.hypot(cells[:, 0] - x, cells[:, 1] - y).min() if len(cells) else 1e9
            if gap > best:
                best, spot = gap, (x, y)
        m = self._free_row()
        if m < 0 or best < 75.0:
            return
        pol = math.atan2(0.5 * self.height - spot[1], 0.5 * self.width - spot[0]) + rng.normal(0.0, 0.3)
        self._found(m, rng, str(rng.choice(["spindle", "typical", "star"])), spot, pol)
        self._fill_cell(m, rng)
        self.s.c[m, AGE] = 0.0

    def _events(self, h: float) -> None:
        """Everything that adds or removes a cell.  Runs between two steps of the mechanics."""
        s, t = self.s, self.s.clock[0]
        c = s.c
        for m in np.flatnonzero((c[:, LIVE] > 0.0) & (c[:, PHASE] == ANAPHASE) & (c[:, FUR] > 0.6)):
            if self._divide(int(m)):
                self._field_age = FIELD_DT
        for m in np.flatnonzero((c[:, LIVE] > 0.0) & (c[:, PHASE] == ADRIFT) & (c[:, LIFT] > GONE)):
            self._clear(int(m))
        if t >= self._next_division:
            crowd = max(self._population() - self.n_cells, 0)
            done = self._try_division()
            self._next_division = t + (DIVISION_EVERY * self._rarity() * self.rng.uniform(0.6, 1.4) * (1.0 + 0.5 * crowd) if done else 4.0)
        if t >= self._next_death:
            rows = self._candidates()
            if len(rows) and self._population() > max(0.7 * self.n_cells, 1):
                self.start_death(self._pick(rows, 1.5))
            self._next_death = t + DEATH_EVERY * self._rarity() * self.rng.uniform(0.6, 1.4)
        # The border is closed while cells are few and opens when there are too many
        count = self._population()
        self.env[E_RIM] += ((1.0 if count <= self.n_cells else 0.0) - self.env[E_RIM]) * (1.0 - math.exp(-h / 8.0))
        for m in np.flatnonzero((c[:, LIVE] > 0.0) & (c[:, AGE] > 120.0)):
            p = s.p[m, :s.n[m]]
            if np.any((p.min(0) > self._size + 9.0) | (p.max(0) < -9.0)):
                self._clear(int(m))                     # it has left the field for good
                count -= 1
        if count < self.n_cells - 1 and t >= 0.0 and self._next_division < math.inf and self.rng.random() < 1.0 - math.exp(-h / 12.0):
            self._admit()

    # -- time -----------------------------------------------------------------

    def _cell_fields(self, start: int, end: int, rows: list, patch: list) -> None:
        """Coarse occupancy maps (tight and wide blur, solid core) of the cells ``rows[start:end]``."""
        s = self.s
        for k in range(start, end):
            m = rows[k]
            pts = s.p[m, :s.n[m]] / GRID
            s.near[m] = 0.0
            s.wide[m] = 0.0
            s.core[m] = 0.0
            lo, hi = pts.min(0), pts.max(0)
            o = np.floor(0.5 * (lo + hi)) - WIN // 2
            s.ox[m], s.oy[m] = o
            x0, y0 = np.maximum(lo - o - 9, 0).astype(int)
            x1, y1 = np.minimum(hi - o + 10, WIN).astype(int)
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            q = np.round((pts - o - (x0, y0)) * 16.0).astype(np.int32)
            cv2.fillPoly(mask, [q], 255, lineType=cv2.LINE_AA, shift=4)
            near = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 1.6)
            wide = cv2.GaussianBlur(near, (17, 17), 2.8)
            # Thin margins may slide over each other; what lies deeper is solid
            core = np.clip((wide - CORE[0]) * (1.0 / CORE[1]), 0.0, 1.0) * np.float32(1.0 - min(s.c[m, LIFT] / 12.0, 1.0) ** 2)
            # and so is the nucleus, even in a small cell
            c = s.c[m]
            for side in ((1.0, -1.0) if c[TWIN] else (0.0,)):
                x = (c[NX] + side * c[SEP] * math.cos(c[SEPA])) / GRID - o[0] - x0
                y = (c[NY] + side * c[SEP] * math.sin(c[SEPA])) / GRID - o[1] - y0
                r = (0.5 * (c[NRX] + c[NRY]) * c[NSC] + 1.5) / GRID
                i0, i1, j0, j1 = max(int(x - r) - 1, 0), int(x + r) + 3, max(int(y - r) - 1, 0), int(y + r) + 3
                part = core[j0:j1, i0:i1]
                yy, xx = np.ogrid[j0:j0 + part.shape[0], i0:i0 + part.shape[1]]
                np.maximum(part, np.clip(r + 0.5 - np.sqrt((xx - x) ** 2 + (yy - y) ** 2), 0.0, 1.0), out=part, casting="same_kind")
            _director_field(c, s.p[m], s.act[m], int(s.n[m]), self.env, s.ox[m], s.oy[m], s.dirs[m])
            s.near[m, y0:y1, x0:x1] = near
            s.wide[m, y0:y1, x0:x1] = wide
            s.core[m, y0:y1, x0:x1] = core
            patch[k] = int(o[0]) + x0 + WORLD_PAD, int(o[1]) + y0 + WORLD_PAD, core

    def refresh_fields(self) -> None:
        """Coarse occupancy maps of every cell and of the whole dish."""
        world = self.s.world
        rows = self.rows()
        patch: list = [None] * len(rows)
        parallel_ranges(len(rows), self._cell_fields, rows, patch, min_per_worker=max(len(rows) // 2, 1))
        world[:] = 0.0
        gh, gw = world.shape
        for wx, wy, core in patch:
            a0, b0 = max(0, -wx), max(0, -wy)
            a1, b1 = min(core.shape[1], gw - wx), min(core.shape[0], gh - wy)
            if a1 > a0 and b1 > b0:
                world[wy + b0:wy + b1, wx + a0:wx + a1] += core[b0:b1, a0:a1]

    def run(self, duration: float, substep: float = SUBSTEP, detail: bool = True) -> None:
        """Advance by ``duration``; every process scales with time, whatever the step length."""
        if self.n_cells == 0 or duration <= 0.0:
            return
        k = max(1, math.ceil(duration / substep - 1e-9))
        h = duration / k
        for _ in range(k):
            parallel_ranges(self.n_rows, advance, self.s, self.env, h, self._size, detail, min_per_worker=4)
            self.s.clock[0] += h
            self._field_age += h
            if detail:
                self._events(h)
            if self._field_age >= FIELD_DT - 1e-9:
                self.refresh_fields()
                self._field_age = 0.0
        if detail:
            self._churn(duration)

    def grain_at(self, scale: float) -> tuple[np.ndarray, np.ndarray]:
        """Texture tiles for a magnification (px per um), refined where pixels are finer than the tile."""
        if scale <= 4.0:
            return self.grain
        if self._fine_grain is None or self._fine_grain[0] is not self.grain:
            wrap = [np.pad(t, 4, mode="wrap") for t in self.grain]
            up = [cv2.resize(t, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)[12:-12, 12:-12] for t in wrap]
            self._fine_grain = self.grain, tuple(np.ascontiguousarray(t) for t in up)
        return self._fine_grain[1]

    def _churn(self, dt: float) -> None:
        """Renew the cytoplasmic texture in place: each speck fades while others emerge."""
        new = []
        for tile, base, tau in zip((*self.grain, self.streaks), (*self._tiles, self._streaks), GRAIN_TAU):
            a = math.exp(-dt / tau)
            shift = tuple(int(v) for v in self._grain_rng.integers(0, base.shape[0], 2))
            sign = 1.0 if self._grain_rng.random() < 0.5 else -1.0
            new.append(cv2.addWeighted(tile, a, np.roll(base, shift, (0, 1)), sign * math.sqrt(1.0 - a * a), 0.0))
        self.grain, self.streaks = tuple(new[:2]), new[2]
