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
* **Contact inhibition of locomotion.**  Where the edge meets a neighbour the
  lamellipodium collapses over about a second and polarity turns away.

Cells live inside wells: rounded squares with a hard wall (1 world px = 1 um).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

# ── outline ───────────────────────────────────────────────────────────
N_VERT = 96             # directions at which the outline is sampled
N_ADH = 16              # focal adhesion slots per cell
N_MODE = 6              # angular modes of the protrusion rhythm
MAX_DT = 0.1            # s: longer steps are split
R_MIN, R_MAX = 0.40, 3.0            # outline limits, in units of base_r

# ── protrusion ────────────────────────────────────────────────────────
PROTRUDE = 1.15          # um/s: lamellipodial speed of a resting cell ...
PROTRUDE_DRIVE = 3.6    # ... and what full signalling activity adds
LAMEL_TAU = 0.9         # s: assembly / collapse time of a lamellipodium
SHEET_TAU = 3.0         # s: time in which a stretch of edge flattens or thickens
MODE_AMP = np.array([1.0, 0.45, 0.5, 0.45, 0.4, 0.35])
MODE_PERIOD = np.array([19.0, 14.0, 11.0, 9.0, 7.5, 6.5])   # s: protrusion-retraction cycle
MODE_TAU = 9.0          # s: coherence time of the cycles
RHYTHM = 0.34           # weight of the rhythm against polarity
FRONT_GAIN = 1.0        # weight of polarity
LIGHT_GAIN = 0.55       # local activation of illuminated stretches of edge
THRESHOLD = 0.52        # activation needed for a lamellipodium

# ── tension ───────────────────────────────────────────────────────────
RECOIL = 18.0           # um/s per relative stretch ...
STRETCH1 = 1.0          # ... of the edge beyond this many mean cell radii
TENSION = 6.0           # a stretched tail is too tense to protrude
SLACK = 0.30            # how much a slack cell relaxes its quiet, unattached edges
AREA_K = 8.0            # um/s per relative excess area
LINE_TENSION = 1.1      # um^2/s: smooths the edge, rounds off corners
CORTEX = 1.0            # um/s: contraction of an unattached edge
TAPER = 0.36            # um/s: extra pull on the flanks behind the nucleus (one end narrower)
LAP = 3.0               # um by which thin lamellae slide over or under a neighbour
AXIAL = 0.12            # um/s: extra pull across the long axis
AREA_SD, AREA_TAU = 0.10, 45.0      # slow breathing of the spread area

# ── adhesion ──────────────────────────────────────────────────────────
ADH_ON = 1.3            # /s: nucleation attempts per cell
ADH_INSET = 0.8         # um behind the edge
ADH_SPACING = 8.0       # um between neighbouring adhesions
ADH_MATURE = 1.5        # s
ADH_FADE = 0.30         # s: loss of grip once an adhesion lets go
ADH_REACH = 4.2         # um of edge held by one adhesion (gaussian width)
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

# ── nucleus ───────────────────────────────────────────────────────────
NUC_TAU = 1.6           # s: nucleus trails the body
NUC_REAR = 0.16         # position behind the centroid, in units of base_r
NUC_MARGIN = 1.6        # um of cytoplasm around it that nothing can squeeze out ...
CUSHION = 6.0           # ... and the width over which the thick cell body resists

# ── rounding up ───────────────────────────────────────────────────────
ROUND_RATE = 1.0 / 4000.0           # /s: a spread cell detaches and rounds up
RESPREAD_RATE = 1.0 / 90.0          # /s
ROUND_TAU = 6.0         # s
ROUND_AREA = 0.30       # footprint of a round cell relative to the spread one

# ── signalling ────────────────────────────────────────────────────────
# signalling state columns (one row per cell)
SIG_SINCE, SIG_ACTIVITY, SIG_NOISE, SIG_KTR, SIG_MOTILITY = range(5)
ACTIVITY_RISE = 5.0     # s from a pulse to full activity
ACTIVITY_DECAY = 15.0   # s from full activity back to 0 (after RISE)
MOTILITY_TAU = 4.0      # s: decay of the migration drive after a pulse
DRIVE_TAU = 0.6         # s: the crawling machinery follows that drive smoothly
KTR_NOISE_TAU = 10.0    # s: timescale of the baseline activity noise
KTR_NOISE_STD = 0.03    # stationary std of the baseline noise
KTR_BASE = 0.05         # mean baseline activity (0..0.1 band)

GRIP, LETTING_GO = 1.0, 2.0         # adhesion states (0 = free slot)
_TWO_PI = 2.0 * np.pi
_DTH = _TWO_PI / N_VERT
_ANG = np.arange(N_VERT) * _DTH
_COS, _SIN = np.cos(_ANG), np.sin(_ANG)
_MODE_COS = np.array([np.cos(m * _ANG) for m in range(1, N_MODE + 1)])
_MODE_SIN = np.array([np.sin(m * _ANG) for m in range(1, N_MODE + 1)])

# per-cell scalar state (columns of Population.state)
(POL, POL_STR, MOT, AREA_OU, SPREAD, ROUND_TARGET, AXIS, NUC_ANG, DRIVE,
 CUE_X, CUE_Y, CUE_TX, CUE_TY) = range(13)
N_STATE = 13
# per-cell constants (columns of Population.traits)
BASE_R, AREA0, ELONG, VIGOUR, GRIP_LIFE, NUC_A, NUC_B = range(7)
N_TRAIT = 7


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
def edge_radius(r: np.ndarray, phi: float) -> float:
    """Outline radius in direction ``phi`` (linear between samples)."""
    t = phi / _DTH
    k = int(np.floor(t))
    f = t - k
    n = r.shape[0]
    return r[k % n] * (1.0 - f) + r[(k + 1) % n] * f


@njit(cache=True, nogil=True)
def _ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True, nogil=True)
def _wrap(a: float) -> float:
    return (a + np.pi) % _TWO_PI - np.pi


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
@njit(cache=True, nogil=True)
def sense_contacts(lo, hi, centers, r, rmax, base_r, cell_well, press, shove,
                   order, start, bx, by, gnx, gny):
    """Overlap depth of every stretch of edge with neighbouring cells (um).

    ``press[i, v]`` is positive where the edge of cell *i* lies inside a neighbour and
    slightly negative just before contact.  ``shove`` separates cell bodies that would
    merge.  Reads the outlines only, writes rows ``lo:hi`` only.
    """
    nv = r.shape[1]
    for i in range(lo, hi):
        press[i, :] = -99.0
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
                    if dc >= rmax[i] + rmax[j] + CONTACT_NEAR:
                        continue
                    body = 0.62 * (base_r[i] + base_r[j]) - dc
                    if body > 0.0 and dc > 1e-6:
                        shove[i, 0] += 1.5 * body * dx / dc
                        shove[i, 1] += 1.5 * body * dy / dc
                    lim = rmax[j] + CONTACT_NEAR
                    for v in range(nv):
                        px = dx + r[i, v] * _COS[v]
                        py = dy + r[i, v] * _SIN[v]
                        d2 = px * px + py * py
                        if d2 > lim * lim:
                            continue
                        d = np.sqrt(d2)
                        t = (np.arctan2(py, px) / _DTH) % nv
                        k = int(t)
                        f = t - k
                        k %= nv
                        a, c = r[j, k], r[j, (k + 1) % nv]
                        rj = a * (1.0 - f) + c * f
                        q = (c - a) / (_DTH * rj)
                        depth = (rj - d) / np.sqrt(1.0 + q * q)
                        if depth > press[i, v]:
                            press[i, v] = depth


# ------------------------------------------------------------ #
# Crawling
# ------------------------------------------------------------ #
@njit(cache=True, nogil=True)
def crawl(lo, hi, dt, centers, velocities, r, lamel, sheet, cil, light, light_target, press,
          shove, modes, adh, nuc, state, traits, normals, uniforms, wells, cell_well, half,
          corner, released):
    """Advance cells ``lo:hi`` by ``dt`` (see the module docstring).

    ``adh[i, k] = (x, y, grip, state, age)`` in world coordinates.  ``released[i]``
    returns (x, y, 1) when a stretched rear adhesion let go, which leaves a fibre.
    """
    nv = r.shape[1]
    drdt = np.empty(nv)
    hold = np.empty(nv)
    k_lam = 1.0 - np.exp(-dt / LAMEL_TAU)
    k_sheet = 1.0 - np.exp(-dt / SHEET_TAU)
    k_cil_on = 1.0 - np.exp(-dt / CIL_ON)
    k_cil_off = 1.0 - np.exp(-dt / CIL_OFF)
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
        base = tr[BASE_R]
        size = np.sqrt(tr[AREA0] / np.pi)
        drive = st[DRIVE] * st[DRIVE]     # crawling responds steeply and stops soon after light-off
        cx, cy = centers[i, 0], centers[i, 1]
        released[i, 2] = 0.0

        # 1. slow state: spread area, motility, rounding up and respreading
        st[AREA_OU] = ou_a * st[AREA_OU] + np.sqrt(1.0 - ou_a * ou_a) * normals[i, 0]
        st[MOT] = ou_m * st[MOT] + np.sqrt(1.0 - ou_m * ou_m) * normals[i, 1]
        rate = ROUND_RATE if st[ROUND_TARGET] > 0.5 else RESPREAD_RATE
        if uniforms[i, 0] < 1.0 - np.exp(-rate * dt):
            st[ROUND_TARGET] = 1.0 - st[ROUND_TARGET]
        # two-stage relaxation would need another state; a rate limited by the
        # distance to both ends gives the same smooth start and end
        s0 = st[SPREAD]
        st[SPREAD] = s0 + (st[ROUND_TARGET] - s0) * (0.06 + abs(1.0 - st[ROUND_TARGET] - s0)) * dt / ROUND_TAU * 2.0
        spread = _ease(st[SPREAD])

        # 2. polarity: turns gradually towards light and away from contacts, and
        #    weakens while it points the wrong way (collapse first, then a new front)
        for v in range(nv):
            touching = _ease((press[i, v] - 0.5 * LAP * sheet[i, v]) / CONTACT_NEAR + 1.0)
            k = k_cil_on if touching > cil[i, v] else k_cil_off
            cil[i, v] += (touching - cil[i, v]) * k
            light_target[i, v] -= light_target[i, v] * k_light
            light[i, v] += (light_target[i, v] - light[i, v]) * k_cue
        st[CUE_TX] -= st[CUE_TX] * k_light
        st[CUE_TY] -= st[CUE_TY] * k_light
        st[CUE_X] += (st[CUE_TX] - st[CUE_X]) * k_cue
        st[CUE_Y] += (st[CUE_TY] - st[CUE_Y]) * k_cue
        cue = np.sqrt(st[CUE_X] ** 2 + st[CUE_Y] ** 2)
        ax = ay = 0.0
        for v in range(nv):
            ax -= cil[i, v] * _COS[v]
            ay -= cil[i, v] * _SIN[v]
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
            turn += TURN_CONTACT * away * max(-1.0, min(1.0, d)) * (1.0 - 0.7 * cue)
            want *= 1.0 - 0.7 * away * _ease(-0.8 * np.cos(d))
        pol += turn * dt + POL_DIFF * (1.0 - 0.7 * cue) * sq * normals[i, 2]
        st[POL] = pol
        st[POL_STR] += (want * spread - st[POL_STR]) * (k_pol * (1.0 + 2.0 * cue))
        pstr = st[POL_STR]
        cp, sp = np.cos(pol), np.sin(pol)
        # long axis: nematic relaxation towards polarity
        ka = (1.0 - np.exp(-dt / AXIS_TAU)) * pstr
        st[AXIS] += 0.5 * np.sin(2.0 * (pol - st[AXIS])) * ka
        caxis, saxis = np.cos(st[AXIS]), np.sin(st[AXIS])

        # 3. protrusion rhythm: damped oscillators, one per angular mode
        for m in range(N_MODE):
            w = _TWO_PI / MODE_PERIOD[m] * (1.0 + 0.6 * drive) * dt * (1.0 if m % 2 else -1.0)
            cw, sw = np.cos(w), np.sin(w)
            a, b = modes[i, m, 0], modes[i, m, 1]
            modes[i, m, 0] = (a * cw - b * sw) * m_decay + m_kick * normals[i, 3 + 2 * m]
            modes[i, m, 1] = (a * sw + b * cw) * m_decay + m_kick * normals[i, 4 + 2 * m]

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
        target = tr[AREA0] * (1.0 + 0.25 * drive) * (1.0 + AREA_SD * st[AREA_OU]) * (ROUND_AREA + (1.0 - ROUND_AREA) * spread)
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
                a[2] += (1.0 - a[2]) * (1.0 - np.exp(-dt / ADH_MATURE))
            else:
                a[2] -= a[2] * (1.0 - np.exp(-dt / ADH_FADE))
                if a[2] < 0.01:
                    a[3] = 0.0
                    continue
            dx, dy = a[0] - cx, a[1] - cy
            rho = np.sqrt(dx * dx + dy * dy)
            phi = np.arctan2(dy, dx)
            if a[3] == GRIP:
                back = -(dx * cp + dy * sp) / max(rho, 1e-6)
                stretch = max(0.0, rho / size - STRETCH0)
                off = ADH_OFF / tr[GRIP_LIFE]
                off += ADH_OFF_STRETCH * stretch * stretch / tr[GRIP_LIFE]
                if back > 0.0:
                    off += back * (ADH_OFF_REAR + ADH_OFF_DRIVE * drive)
                if rho < 0.45 * base:          # overrun by the body
                    off += 1.0
                off += 0.8 * (1.0 - spread)
                if uniforms[i, 3 + k] < 1.0 - np.exp(-off * dt):
                    a[3] = LETTING_GO
                    if back > 0.3 and rho > 1.05 * base and a[2] > 0.5:
                        released[i, 0], released[i, 1], released[i, 2] = a[0], a[1], 1.0
            # only an edge that lies at the adhesion is held by it
            edge = edge_radius(r[i], phi)
            near = 1.0 - _ease((edge - rho - ADH_INSET) / 2.0)
            if near <= 0.0:
                continue
            width = ADH_REACH / max(rho, 2.0)
            n_side = int(3.0 * width / _DTH) + 1
            k0 = int(np.floor(phi / _DTH + 0.5))
            for q in range(-n_side, n_side + 1):
                off_a = _wrap((k0 + q) * _DTH - phi) / width
                h = a[2] * near * np.exp(-0.5 * off_a * off_a)
                v = (k0 + q) % nv
                if h > hold[v]:
                    hold[v] = h

        # 5. normal velocity of the edge
        push = PROTRUDE * (0.7 + 0.6 * tr[VIGOUR]) + PROTRUDE_DRIVE * drive
        vx = gx / 0.6                   # reference point relaxes to the centroid
        vy = gy / 0.6
        fan = 0.0
        for v in range(nv):
            c = _COS[v] * cp + _SIN[v] * sp
            osc = 0.0
            for m in range(N_MODE):
                osc += MODE_AMP[m] * (modes[i, m, 0] * _MODE_COS[m, v] + modes[i, m, 1] * _MODE_SIN[m, v])
            front = 0.5 + 0.5 * c
            act = (FRONT_GAIN * pstr * front * front + RHYTHM * (1.0 - 0.75 * drive) * osc
                   + LIGHT_GAIN * light[i, v] * (0.35 + 0.65 * front)
                   - TENSION * (1.0 - front) * max(0.0, r[i, v] / size - STRETCH1) - 1.1 * cil[i, v])
            lam = _ease((act - THRESHOLD) / 0.5 + 0.5) * spread
            lamel[i, v] += (lam - lamel[i, v]) * k_lam
            fan += lamel[i, v]
        # the pool of actin and membrane is limited: many fronts are all weaker
        push *= min(1.0, 0.42 * nv / max(fan, 1e-6))
        nx, ny = nuc[i, 0] - cx, nuc[i, 1] - cy
        for v in range(nv):
            rv = r[i, v]
            rp, rm = r[i, (v + 1) % nv], r[i, v - 1]
            sheet[i, v] += (lamel[i, v] - sheet[i, v]) * k_sheet
            c2 = (_COS[v] * caxis + _SIN[v] * saxis) ** 2
            along = _COS[v] * caxis + _SIN[v] * saxis
            inward = max(pull, SLACK * pull) + CORTEX * (1.0 + 0.6 * drive) + AXIAL * (1.0 - 2.0 * c2) * tr[ELONG]
            if along < 0.0:
                inward -= 2.0 * TAPER * tr[ELONG] * along * np.sqrt(1.0 - c2) * spread
            # elastic recoil of a stretched, quiet tail
            inward += RECOIL * max(0.0, rv / size - STRETCH1) * (1.0 - lamel[i, v]) * spread
            if inward > 0.0:              # tension is balanced at the rear, not in a protruding sheet
                inward *= 1.0 - (0.45 + 0.4 * drive) * lamel[i, v]
            free = 1.0 - hold[v]
            vel = push * lamel[i, v]
            vel -= inward * free * free if inward > 0.0 else inward
            if pull < 0.0:                # a slack cell spreads where it protrudes; a quiet edge stays taut
                vel -= (1.0 - SLACK) * pull * (1.0 - spread * (1.0 - lamel[i, v]))
            over = press[i, v] - LAP * sheet[i, v] * spread
            if over > 0.0:
                vel -= min(CONTACT_VMAX, CONTACT_K * over)
            elif vel > 0.0:
                vel *= min(1.0, -over / CONTACT_NEAR)
            # the cortex cannot cut into the nucleus
            room = (nx * _COS[v] + ny * _SIN[v]) + 0.5 * (tr[NUC_A] + tr[NUC_B]) + NUC_MARGIN - rv
            if room > 0.0:
                vel += 3.0 * room
            room += CUSHION
            if room > 0.0:
                vel += CORTEX * room / (0.5 * CUSHION)
            # upwind slope (Godunov): the edge may be steep, it must not ring
            if vel > 0.0:
                g = max(rp - rv, rm - rv, 0.0)
            else:
                g = max(rv - rp, rv - rm, 0.0)
            g /= rv * _DTH
            normal = vel * np.sqrt(1.0 + g * g)
            normal = max(-14.0, min(14.0, normal))
            d1 = (rp - rm) / (2.0 * _DTH)
            m2 = rv * rv + d1 * d1
            smooth = free * min(LINE_TENSION * (1.0 + 45.0 * (1.0 - spread) ** 2 + 5.0 * drive * lamel[i, v]) / m2, 0.4 * _DTH * _DTH / dt)
            curv = smooth * (rp + rm - 2.0 * rv) / (_DTH * _DTH) - smooth * (rv + 2.0 * d1 * d1 / rv)
            drift = -(vx * _COS[v] + vy * _SIN[v]) + (-vx * _SIN[v] + vy * _COS[v]) * d1 / rv
            drdt[v] = normal + curv + drift
        for v in range(nv):
            r[i, v] += drdt[v] * dt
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
            t = (np.arctan2(dy, dx) / _DTH) % nv
            v = int(t)
            f = t - v
            v %= nv
            w = (v + 1) % nv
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
        if near_wall and d + (0.5 * (tr[NUC_A] + tr[NUC_B]) + NUC_MARGIN) > 0.0:
            push_in = d + 0.5 * (tr[NUC_A] + tr[NUC_B]) + NUC_MARGIN
            cx -= push_in * ex
            cy -= push_in * ey
        for v in range(nv):
            rv = min(max(r[i, v], R_MIN * base), R_MAX * base)
            if near_wall:
                for _ in range(3):
                    d, ex, ey = well_sdf(cx + rv * _COS[v] - wx, cy + rv * _SIN[v] - wy, half, corner)
                    if d <= 0.0:
                        break
                    rv -= d / max(0.35, ex * _COS[v] + ey * _SIN[v])
            r[i, v] = max(rv, 0.2 * base)

        velocities[i, 0] = (cx - centers[i, 0]) / dt
        velocities[i, 1] = (cy - centers[i, 1]) / dt
        centers[i, 0], centers[i, 1] = cx, cy

        # 10. the nucleus is dragged along behind the centroid and turns slowly
        kn = 1.0 - np.exp(-dt / NUC_TAU)
        tx = cx + gx - NUC_REAR * base * pstr * cp
        ty = cy + gy - NUC_REAR * base * pstr * sp
        nuc[i, 0] += (tx - nuc[i, 0]) * kn + shove[i, 0] * dt
        nuc[i, 1] += (ty - nuc[i, 1]) * kn + shove[i, 1] * dt
        nx, ny = nuc[i, 0] - cx, nuc[i, 1] - cy
        fx = fy = 0.0
        for v in range(0, nv, 6):
            room = nx * _COS[v] + ny * _SIN[v] + 0.5 * (tr[NUC_A] + tr[NUC_B]) + 0.6 * NUC_MARGIN - r[i, v]
            if room > 0.0:
                fx -= room * _COS[v]
                fy -= room * _SIN[v]
        nuc[i, 0] += fx * min(1.0, 2.0 * dt)
        nuc[i, 1] += fy * min(1.0, 2.0 * dt)
        st[NUC_ANG] += (0.5 * np.sin(2.0 * (st[AXIS] - st[NUC_ANG])) * (1.0 - np.exp(-dt / 14.0))
                        + 0.02 * sq * normals[i, 3 + 2 * N_MODE])


def update_signalling(sig: np.ndarray, dt: float, normals: np.ndarray) -> None:
    """Advance the signalling state of all cells by ``dt`` (in place).

    Pathway activity ramps to 1 within ``ACTIVITY_RISE`` s of a pulse and back to 0
    over ``ACTIVITY_DECAY`` s once pulses stop.  Migration responds faster than the
    reporter (the crawl drive decays with ``MOTILITY_TAU``), so a cell that stops being
    targeted comes to rest instead of overshooting.  The reporter follows the ramp
    sigmoidally: phosphorylation and shuttling start with a short delay and approach
    their end points gently, while start, half-way and end times are those of the
    ramp.  On top comes a per-cell baseline fluctuation (OU process, ~10 s).
    ``normals``: one standard normal draw per cell.
    """
    since = sig[:, SIG_SINCE]
    since += dt
    act = sig[:, SIG_ACTIVITY]
    act[:] = np.where(since <= ACTIVITY_RISE + 1e-9, np.minimum(1.0, act + dt / ACTIVITY_RISE),
                      np.maximum(0.0, act - dt / ACTIVITY_DECAY))
    sig[:, SIG_MOTILITY] = np.exp(-since / MOTILITY_TAU)
    noise = sig[:, SIG_NOISE]
    keep = np.exp(-dt / KTR_NOISE_TAU)
    noise *= keep
    noise += KTR_NOISE_STD * np.sqrt(1.0 - keep * keep) * normals
    shuttled = act * act * (3.0 - 2.0 * act)
    sig[:, SIG_KTR] = np.clip(shuttled + KTR_BASE + noise, 0.0, 1.0)


# ------------------------------------------------------------- #
# Cell view and population
# ------------------------------------------------------------- #
class OptogeneticCell:
    """One cell: views into row ``index`` of a :class:`Population`.

    A stimulated cell activates its signalling pathway (``activity`` rises to 1 within
    ``ACTIVITY_RISE`` s of a pulse and falls back over ``ACTIVITY_DECAY`` s once pulses
    stop; ``ktr`` is the rendered reporter state), ruffles where it is lit, and turns
    and migrates towards the light.
    """

    ACTIVITY_RISE = ACTIVITY_RISE
    ACTIVITY_DECAY = ACTIVITY_DECAY

    def __init__(self, population: "Population", index: int):
        p, i = population, index
        self.index = i
        self.seed = int(p.seeds[i])
        self.base_r = float(p.traits[i, BASE_R])
        self.angles = _ANG
        self.center = p.centers[i]
        self.vel = p.velocities[i]
        self.r = p.radii[i]
        self.is_stimulated = False
        self._sig = p.signals[i]
        self._state = p.state[i]
        self._light = p.light_target[i]

    @property
    def area(self) -> float:
        """Current spread area (um^2)."""
        return float(0.5 * _DTH * np.sum(self.r * self.r))

    # s since the last stimulation pulse
    _since_stim = property(lambda self: float(self._sig[SIG_SINCE]),
                           lambda self, v: self._sig.__setitem__(SIG_SINCE, v))
    # pathway activity in [0, 1] (the pure light response)
    activity = property(lambda self: float(self._sig[SIG_ACTIVITY]),
                        lambda self, v: self._sig.__setitem__(SIG_ACTIVITY, v))
    # rendered reporter state: delayed activity + baseline noise
    ktr = property(lambda self: float(self._sig[SIG_KTR]))
    # migration drive (decays faster than the reporter)
    motility = property(lambda self: float(self._sig[SIG_MOTILITY]))
    # direction of migration (rad)
    polarity = property(lambda self: float(self._state[POL]))

    @property
    def is_rounded(self) -> bool:
        """True while the cell is detached and rounded up."""
        return bool(self._state[SPREAD] < 0.5)

    @property
    def vertices_positions(self) -> np.ndarray:
        """Absolute outline points (um)."""
        return self.center + self.r[:, None] * np.column_stack([_COS, _SIN])

    def stimulate(self, mask: np.ndarray, origin=(0.0, 0.0), scale: float = 1.0) -> None:
        """Apply optogenetic stimulation from a light pattern.

        ``mask`` is the pattern *as projected on the sample*, in camera sensor pixels.
        ``origin`` is the world position of sensor pixel (0, 0) and ``scale`` the number
        of sensor pixels per um.  Light anywhere on the cell activates the pathway;
        light on one side of it also gives a direction.
        """
        self.is_stimulated = False
        if mask is None or not mask.any():
            return
        rel = self.r[:, None] * np.column_stack([_COS, _SIN])
        hits = []
        for depth in (1.0, 0.7, 0.35, 0.0):        # from the edge to the centre
            p = (self.center + depth * rel - origin) * scale
            ok = np.all((p >= -0.5) & (p < np.array(mask.shape[::-1]) - 0.5), axis=1)
            q = np.rint(p[ok]).astype(int)
            hit = np.zeros(N_VERT, dtype=bool)
            hit[ok] = mask[np.clip(q[:, 1], 0, mask.shape[0] - 1),
                           np.clip(q[:, 0], 0, mask.shape[1] - 1)] > 0
            hits.append(hit)
        if not np.any(hits):
            return
        self.is_stimulated = True
        self._since_stim = 0.0                     # pulse received: activity starts rising

        # Mean direction of the lit part of the edge: zero under uniform light (which
        # activates without steering), at most 1/pi with half of the edge lit
        edge = hits[0] if hits[0].any() else hits[1]
        gx, gy = float(_COS[edge].sum()) / N_VERT, float(_SIN[edge].sum()) / N_VERT
        mag = float(np.hypot(gx, gy))
        gain = min(1.0, 3.2 * mag) / mag if mag > 0.04 else 0.0
        self._state[CUE_TX], self._state[CUE_TY] = gain * gx, gain * gy
        self._light[:] = hits[0] | hits[1]


class Population:
    """State arrays of all cells and their time stepping."""

    FIBRE_LIFE = 9.0        # s: retraction fibres thin out and are cleared
    FIBRE_MAX_UM = 45.0     # length at which one has snapped
    WARMUP = 14.0           # s of crawling before t = 0, so that shapes have a history
    _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="erk-crawl")
    _CHUNK = 160            # fewer cells per thread are not worth the dispatch

    def __init__(self, centers, seeds, base_r, base_radius, cell_well, wells, half, corner, seed):
        n = len(centers)
        self.n = n
        self.seeds = np.asarray(seeds)
        self.wells, self.half, self.corner = wells, float(half), float(corner)
        self.cell_well = np.asarray(cell_well)
        self.angles = _ANG
        self.rng = np.random.default_rng(seed + 7100)
        self.sig_rng = np.random.default_rng(seed + 500)
        rng = np.random.default_rng(seed + 7000)

        self.centers = np.array(centers, dtype=np.float64)
        self.velocities = np.zeros((n, 2))
        self.traits = np.zeros((n, N_TRAIT))
        self.state = np.zeros((n, N_STATE))
        self.signals = np.zeros((n, 5))
        self.signals[:, SIG_SINCE] = np.inf
        self.signals[:, SIG_KTR] = KTR_BASE
        for name in ("radii", "lamel", "sheet", "cil", "light", "light_target", "press"):
            setattr(self, name, np.zeros((n, N_VERT)))
        self.shove = np.zeros((n, 2))
        self.released = np.zeros((n, 3))
        self.modes = rng.standard_normal((n, N_MODE, 2))
        self.adh = np.zeros((n, N_ADH, 5))

        t = self.traits
        t[:, BASE_R] = base_r
        t[:, AREA0] = np.pi * np.square(base_r) * np.clip(np.exp(rng.normal(0.18, 0.38, n)), 0.85, 3.2)
        t[:, ELONG] = rng.gamma(2.2, 0.55, n).clip(0.1, 2.6)       # few spindles, many polygons
        t[:, VIGOUR] = rng.uniform(-0.25, 0.45, n)
        t[:, GRIP_LIFE] = np.exp(rng.normal(0.15, 0.55, n))
        nuc_r = 0.38 * (0.45 * np.asarray(base_r) + 0.55 * base_radius)
        aspect = np.sqrt(rng.uniform(1.12, 1.55, n))
        t[:, NUC_A], t[:, NUC_B] = nuc_r * aspect, nuc_r / aspect

        s = self.state
        s[:, POL] = rng.uniform(0.0, _TWO_PI, n)
        s[:, MOT], s[:, AREA_OU] = rng.standard_normal((2, n))
        s[:, AXIS] = s[:, POL] + rng.normal(0.0, 0.3, n)
        s[:, NUC_ANG] = s[:, AXIS] + rng.normal(0.0, 0.4, n)
        s[:, ROUND_TARGET] = s[:, SPREAD] = (rng.random(n) >= 0.025).astype(float)

        ca = np.cos(_ANG[None, :] - s[:, AXIS, None])
        asp = 1.0 + 0.35 * t[:, ELONG, None] * s[:, SPREAD, None]
        size = np.sqrt(t[:, AREA0] / np.pi * np.where(s[:, SPREAD] > 0.5, 1.0, ROUND_AREA))
        self.radii[:] = size[:, None] * np.sqrt(asp) / np.sqrt(ca * ca + asp * asp * (1.0 - ca * ca))
        self.nuc = self.centers.copy()
        self.golgi_dirs = np.column_stack([np.cos(s[:, POL]), np.sin(s[:, POL])])
        self.fibre_xy = np.zeros((0, 2))
        self.fibre_cell = np.zeros(0, dtype=np.int64)
        self.fibre_age = np.zeros(0)

        for _ in range(int(round(self.WARMUP / MAX_DT))):
            self._crawl(MAX_DT)

    def step(self, dt: float) -> None:
        n_sub = max(1, int(np.ceil(dt / MAX_DT - 1e-9)))
        for _ in range(n_sub):
            self._crawl(dt / n_sub)
            update_signalling(self.signals, dt / n_sub, self.sig_rng.standard_normal(self.n))

    def _run(self, kernel, *args) -> None:
        """Run a row-wise kernel, split over threads for large populations."""
        parts = min(4, max(1, self.n // self._CHUNK))
        if parts == 1:
            kernel(0, self.n, *args)
            return
        cuts = np.linspace(0, self.n, parts + 1).astype(int)
        jobs = [self._POOL.submit(kernel, a, b, *args) for a, b in zip(cuts[:-1], cuts[1:])]
        for job in jobs:
            job.result()

    def _crawl(self, dt: float) -> None:
        s = self.state
        s[:, DRIVE] += (self.signals[:, SIG_MOTILITY] - s[:, DRIVE]) * (1.0 - np.exp(-dt / DRIVE_TAU))
        rmax = self.radii.max(axis=1)
        grid = build_grid(self.centers, 2.0 * float(rmax.max()) + CONTACT_NEAR + 1.0)
        base = self.traits[:, BASE_R].copy()
        self._run(sense_contacts, self.centers, self.radii, rmax, base, self.cell_well,
                  self.press, self.shove, *grid)
        normals = self.rng.standard_normal((self.n, 4 + 2 * N_MODE))
        uniforms = self.rng.random((self.n, 4 + N_ADH))
        self._run(crawl, dt, self.centers, self.velocities, self.radii, self.lamel, self.sheet,
                  self.cil, self.light, self.light_target, self.press, self.shove, self.modes,
                  self.adh, self.nuc, s, self.traits, normals, uniforms, self.wells,
                  self.cell_well, self.half, self.corner, self.released)
        u = np.column_stack([np.cos(s[:, POL]), np.sin(s[:, POL])])
        g = self.golgi_dirs
        g += (u - g) * (1.0 - np.exp(-dt / 40.0))
        g /= np.maximum(np.hypot(g[:, 0], g[:, 1]), 1e-9)[:, None]
        self._update_fibres(dt)

    def _update_fibres(self, dt: float) -> None:
        """Retraction fibres: membrane tethers from old rear adhesions to the receding edge."""
        self.fibre_age += dt
        keep = (self.fibre_age < self.FIBRE_LIFE) & (self.fibre_length() < self.FIBRE_MAX_UM)
        new = np.flatnonzero(self.released[:, 2] > 0.0)
        if len(new) or not keep.all():
            self.fibre_xy = np.vstack([self.fibre_xy[keep], self.released[new, :2]])
            self.fibre_cell = np.concatenate([self.fibre_cell[keep], new])
            self.fibre_age = np.concatenate([self.fibre_age[keep], np.zeros(len(new))])

    def fibre_length(self) -> np.ndarray:
        """Distance (um) from each fibre's anchor to the cell edge in its direction."""
        d = self.fibre_xy - self.centers[self.fibre_cell]
        t = (np.arctan2(d[:, 1], d[:, 0]) / _DTH) % N_VERT
        k = t.astype(int) % N_VERT
        f = t - np.floor(t)
        r = self.radii[self.fibre_cell, k] * (1 - f) + self.radii[self.fibre_cell, (k + 1) % N_VERT] * f
        return np.maximum(np.hypot(d[:, 0], d[:, 1]) - r, 0.0)

    def fibre_strength(self) -> np.ndarray:
        """Visibility 0..1; fades with age and with stretch, reaching 0 before removal."""
        a = np.clip(1.0 - self.fibre_age / self.FIBRE_LIFE, 0.0, 1.0)
        s = np.clip(1.0 - self.fibre_length() / self.FIBRE_MAX_UM, 0.0, 1.0)
        return a * a * (3 - 2 * a) * s * s * (3 - 2 * s)
