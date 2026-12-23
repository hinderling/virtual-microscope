"""Neutrophil-like cells (dHL-60) for the chemotaxis chip: arrive, stick, crawl, leave.

A cell on the glass is a closed membrane contour. The membrane moves along its own
normal, and only for a reason that exists in the cell:

* **Actin** pushes the front. A broad lamella follows the front-rear axis, and on top of
  it pseudopods appear, mostly by splitting off the leading one, alternately left and
  right; they live for some seconds, compete and die (Bosgraaf & Van Haastert 2009).
* **Myosin** contracts the rear and takes back exactly the area that the front gained.
  The cell advances because front and rear work; no crawling body is ever translated.
  The middle of the rear lets go last, which draws out the uropod and leaves retraction
  fibres stuck to the glass until they snap.
* **Cortical tension** rounds the outline, **contacts** dent it.

The body behind the thin lamella is made of *beads* of endoplasm of constant volume. They
are kept out of the actin-dense front, pressed by the rear, and carry the granules. Their
sum gives the thickness, so a cell that rounds up becomes higher by itself.

Chemotaxis does not steer the cell. It only biases which of the possible new pseudopods
is made and how long it lives (Andrew & Insall 2007), so the path is a biased and noisy
walk that keeps going after the cell has reached the attractant.

Cells also come and go. A cell that arrives with the medium is a ball: it sinks, rolls
along the glass, is arrested, flattens and starts to crawl. One that crawls out of the
field, or is torn off by strong flow, is replaced later by a new arrival.

The simulation clock runs faster than real time, like a time-lapse: one simulated
second stands for roughly five seconds of a real crawling neutrophil.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from virtual_microscope.backends.microfluidics.chip import CHANNEL_DEPTH_UM
from virtual_microscope.backends.microfluidics.membrane import (
    area_centroid,
    bilinear,
    bilinear_fluid,
    depth_inside,
    node_in_direction,
    respace,
    untangle,
)

N_NODES = 88          # membrane nodes per cell
N_PODS = 6            # pseudopod slots per cell
N_BEADS = 22          # beads of endoplasm per cell
N_GRANULES = 200      # visible granules and vesicles per cell
MAX_LOBES = 5         # lobes of the segmented nucleus
N_FOLDS, FOLD_PTS = 5, 9   # membrane ruffles behind the leading edge
N_FIBRES = 4          # retraction fibres per cell
FIBRE_REACH = 13.0    # µm; a longer one snaps off the glass
N_LITTER = 240        # membrane remnants left on the glass
WALL_GAP = 3.2        # the leaning wall keeps membranes off its foot (world px)
HOLD_SPEED = 1.2      # µm/s; adhesions slow any retreat that is not much faster
SUBSTEP_S = 0.1       # internal time step; larger ``dt`` are split into these

ATTACHED, ADRIFT, AWAY = 0, 1, 2

# Pseudopod columns
_POD_AGE, _POD_LIFE, _POD_SPEED, _POD_WIDTH, _POD_AMP = range(5)
# Ruffle columns, and those of retraction fibres (anchor on the glass) and litter
_FOLD_AGE, _FOLD_LIFE, _FOLD_AMP, _FOLD_VX, _FOLD_VY = range(5)
_FIB_X, _FIB_Y, _FIB_AGE, _FIB_LIFE, _FIB_AMP = range(5)
_LIT_X, _LIT_Y, _LIT_AGE, _LIT_LIFE, _LIT_R = range(5)


class CellState(NamedTuple):
    """All arrays of the population; the first axis is the cell."""

    # outline
    nodes_x: np.ndarray
    nodes_y: np.ndarray
    flutter: np.ndarray       # fine actin noise along the membrane
    contact: np.ndarray       # 0..1 per node: pressed against a neighbour or a wall
    push: np.ndarray          # 0..1 per node: how hard actin pushes there
    riders: np.ndarray        # node positions of pseudopods, then of fibres
    pods: np.ndarray
    # whole cell
    centre: np.ndarray
    velocity: np.ndarray
    body_r: np.ndarray        # radius of the stiff body, neighbours cannot press into it
    equiv_r: np.ndarray       # radius of a disc with the spread area
    round_r: np.ndarray       # radius of the cell in suspension
    theta: np.ndarray
    polarity: np.ndarray
    activity: np.ndarray
    act_target: np.ndarray
    next_pod: np.ndarray
    last_side: np.ndarray
    tail_grip: np.ndarray
    kd: np.ndarray
    gain: np.ndarray
    pace: np.ndarray
    dye: np.ndarray           # fluorescent peptide taken up by the endosomes
    # life with the flow
    status: np.ndarray        # ATTACHED, ADRIFT, AWAY
    grip: np.ndarray          # 0 drifts freely .. 1 held by the glass
    spread: np.ndarray        # 0 ball .. 1 flattened
    arrested: np.ndarray
    height: np.ndarray        # gap between glass and cell (µm)
    strength: np.ndarray      # shear (as speed of the medium) that tears the cell off
    wait: np.ndarray
    bond: np.ndarray          # slow noise of the tethers of a rolling cell
    # interior
    beads: np.ndarray         # x, y, z
    bead_v: np.ndarray
    lobes: np.ndarray         # x, y, z
    lobe_v: np.ndarray
    n_lobes: np.ndarray
    gran_bead: np.ndarray
    gran_off: np.ndarray      # position relative to the carrying bead
    gran_v: np.ndarray
    folds: np.ndarray
    fold_info: np.ndarray
    fibres: np.ndarray
    litter: np.ndarray
    counters: np.ndarray      # contours repaired (should stay rare)


class Surroundings(NamedTuple):
    """Fields a cell feels, sampled on the grid of the flow solver or of the chip."""

    conc: np.ndarray
    u: np.ndarray
    v: np.ndarray
    fluid: np.ndarray
    grid_dx: float
    wall_sdf: np.ndarray
    sdf_origin: float
    sdf_per_px: float
    x_lo: float               # floor upstream of this is not coated, cells do not stick
    x_exit: float
    arm: np.ndarray           # inlet arms: centre y at x=0 (top, bottom), slope, half width
    flow_top: float
    flow_bot: float


@njit(cache=True, nogil=True)
def _pod_envelope(age, life):
    """A pseudopod builds up its actin network, pushes, and fades: 0 -> 1 -> 0."""
    if age <= 0.0 or age >= life:
        return 0.0
    u = age / life
    e = min(1.0, u / 0.28, (1.0 - u) / 0.42)
    return e * e * (3.0 - 2.0 * e)


@njit(cache=True, nogil=True)
def _wall(env, x, y):
    """Distance to the chip wall and the unit vector that points away from it."""
    sx = (x - env.sdf_origin) * env.sdf_per_px
    sy = (y - env.sdf_origin) * env.sdf_per_px
    e = 2.0 * env.sdf_per_px
    wx = bilinear(env.wall_sdf, sx + e, sy) - bilinear(env.wall_sdf, sx - e, sy)
    wy = bilinear(env.wall_sdf, sx, sy + e) - bilinear(env.wall_sdf, sx, sy - e)
    ln = math.sqrt(wx * wx + wy * wy) + 1e-9
    return bilinear(env.wall_sdf, sx, sy), wx / ln, wy / ln


@njit(cache=True, nogil=True)
def _translate(s, i, dx, dy):
    for k in range(s.nodes_x.shape[1]):
        s.nodes_x[i, k] += dx
        s.nodes_y[i, k] += dy
    for k in range(s.beads.shape[1]):
        s.beads[i, k, 0] += dx
        s.beads[i, k, 1] += dy
    for k in range(s.lobes.shape[1]):
        s.lobes[i, k, 0] += dx
        s.lobes[i, k, 1] += dy
    s.centre[i, 0] += dx
    s.centre[i, 1] += dy


@njit(cache=True, nogil=True)
def make_round(s, i, x, y, radius, rng):
    """Give cell ``i`` the shape it has in suspension: a slightly uneven ball."""
    m = s.nodes_x.shape[1]
    p2 = rng.uniform(0.0, 6.28)
    p3 = rng.uniform(0.0, 6.28)
    a2 = rng.uniform(0.01, 0.05)
    a3 = rng.uniform(0.005, 0.03)
    for k in range(m):
        a = 2.0 * math.pi * k / m
        r = radius * (1.0 + a2 * math.cos(2.0 * a + p2) + a3 * math.cos(3.0 * a + p3))
        s.nodes_x[i, k] = x + r * math.cos(a)
        s.nodes_y[i, k] = y + r * math.sin(a)
        s.contact[i, k] = 0.0
        s.push[i, k] = 0.0
    s.centre[i, 0] = x
    s.centre[i, 1] = y
    for q in range(2):
        cloud = s.beads if q == 0 else s.lobes
        reach = 0.62 * radius if q == 0 else 0.35 * radius
        for b in range(cloud.shape[1]):
            while True:
                dx = rng.uniform(-1.0, 1.0)
                dy = rng.uniform(-1.0, 1.0)
                dz = rng.uniform(-1.0, 1.0)
                if dx * dx + dy * dy + dz * dz < 1.0:
                    break
            cloud[i, b, 0] = x + reach * dx
            cloud[i, b, 1] = y + reach * dy
            cloud[i, b, 2] = reach * dz
    s.pods[i] = 0.0
    s.folds[i] = 0.0
    s.fold_info[i] = 0.0
    s.fibres[i] = 0.0


# ── Contacts ──────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _normals(s, h, nrm_x, nrm_y, fx, fy, reach):
    n, m = s.nodes_x.shape
    keep = math.exp(-h / 0.6)
    for i in range(n):
        far = 0.0
        if s.status[i] == AWAY:
            reach[i] = 0.0
            continue
        for k in range(m):
            kp = k + 1 if k + 1 < m else 0
            km = k - 1 if k > 0 else m - 1
            tx = s.nodes_x[i, kp] - s.nodes_x[i, km]
            ty = s.nodes_y[i, kp] - s.nodes_y[i, km]
            ln = math.sqrt(tx * tx + ty * ty) + 1e-9
            nrm_x[i, k] = ty / ln
            nrm_y[i, k] = -tx / ln
            fx[i, k] = 0.0
            fy[i, k] = 0.0
            s.contact[i, k] *= keep
            r2 = (s.nodes_x[i, k] - s.centre[i, 0]) ** 2 + (s.nodes_y[i, k] - s.centre[i, 1]) ** 2
            far = max(far, r2)
        reach[i] = math.sqrt(far)


@njit(cache=True, nogil=True)
def _contacts(s, nrm_x, nrm_y, fx, fy, reach, shove):
    """Membranes press on each other and give way; stiff bodies cannot pass each other."""
    n, m = s.nodes_x.shape
    gap0 = 0.55
    for i in range(n):
        shove[i, 0] = 0.0
        shove[i, 1] = 0.0
        if s.status[i] == AWAY:
            continue
        for j in range(n):
            if i == j or s.status[j] == AWAY:
                continue
            dx = s.centre[j, 0] - s.centre[i, 0]
            dy = s.centre[j, 1] - s.centre[i, 1]
            lim = reach[i] + reach[j] + 1.0
            d2 = dx * dx + dy * dy
            if d2 > lim * lim:
                continue
            # A cell that floats high enough passes over the others
            level = 1.0 - max(0.0, abs(s.height[i] - s.height[j]) - 3.0) / 3.0
            if level <= 0.0:
                continue
            for k in range(m):
                x = s.nodes_x[i, k]
                y = s.nodes_y[i, k]
                if (x - s.centre[j, 0]) ** 2 + (y - s.centre[j, 1]) ** 2 > (reach[j] + 1.0) ** 2:
                    continue
                bd = 1e18
                b = 0
                for q in range(m):
                    e = (s.nodes_x[j, q] - x) ** 2 + (s.nodes_y[j, q] - y) ** 2
                    if e < bd:
                        bd = e
                        b = q
                d = (x - s.nodes_x[j, b]) * nrm_x[j, b] + (y - s.nodes_y[j, b]) * nrm_y[j, b]
                if d < gap0 and bd < 36.0:
                    f = level * min(3.2, 3.0 * (gap0 - d))
                    fx[i, k] += f * nrm_x[j, b]
                    fy[i, k] += f * nrm_y[j, b]
                    shove[i, 0] += 2.0 * f * nrm_x[j, b] / m
                    shove[i, 1] += 2.0 * f * nrm_y[j, b] / m
                    s.contact[i, k] = max(s.contact[i, k], level * min(1.0, 0.45 + 0.4 * (gap0 - d)))
            core = 1.04 * (s.body_r[i] + s.body_r[j])
            d = math.sqrt(d2) + 1e-6
            if d < core:
                f = level * min(3.0, 2.6 * (core - d))
                shove[i, 0] -= f * dx / d
                shove[i, 1] -= f * dy / d
                for k in range(m):
                    fx[i, k] -= f * dx / d
                    fy[i, k] -= f * dy / d


# ── Life with the flow ────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _wait_outside(s, env, i, h, rng):
    """A cell that has left waits upstream until the flow brings it to an inlet."""
    q = env.flow_top + env.flow_bot
    s.wait[i] -= h * min(q / 3.6, 2.5)
    if s.wait[i] > 0.0 or q <= 1e-6:
        return
    top = rng.random() * q < env.flow_top
    x = -13.0
    yc = env.arm[0] + env.arm[2] * x if top else env.arm[1] - env.arm[2] * x
    y = yc + rng.uniform(-0.7, 0.7) * (env.arm[3] - s.round_r[i] - WALL_GAP)
    make_round(s, i, x, y, s.round_r[i], rng)
    s.status[i] = ADRIFT
    s.grip[i] = 0.0
    s.spread[i] = 0.0
    s.arrested[i] = 0.0
    s.height[i] = rng.uniform(3.0, 16.0)
    s.dye[i] = 0.0
    s.activity[i] = 0.2
    s.act_target[i] = rng.uniform(0.75, 1.0)
    s.polarity[i, 0] = 0.0
    s.polarity[i, 1] = 0.0


@njit(cache=True, nogil=True)
def _travel(s, env, i, h, shove, rng):
    """Drift, sinking, rolling and arrest of a cell that is not (yet) held by the glass."""
    x = s.centre[i, 0]
    y = s.centre[i, 1]
    r = s.round_r[i]
    zc = min(0.95, (s.height[i] + r) / CHANNEL_DEPTH_UM)
    prof = 6.0 * zc * (1.0 - zc)
    gx = x / env.grid_dx - 0.5
    gy = y / env.grid_dx - 0.5
    uf = prof * bilinear_fluid(env.u, env.fluid, gx, gy, 0.0)
    vf = prof * bilinear_fluid(env.v, env.fluid, gx, gy, 0.0)
    speed = math.sqrt(uf * uf + vf * vf)

    # Tethers to the coated glass hold a rolling cell back, now more and now less
    near = math.exp(-s.height[i] / 1.1)
    s.bond[i] += -s.bond[i] * h / 0.9 + math.sqrt(2.0 * h / 0.9) * rng.normal(0.0, 1.0)
    held = near * (0.72 + 0.22 * math.tanh(s.bond[i]))
    free = (1.0 - held) * (1.0 - s.grip[i]) ** 2
    s.velocity[i, 0] += (free * uf - s.velocity[i, 0]) * (1.0 - math.exp(-h / 0.25))
    s.velocity[i, 1] += (free * vf - s.velocity[i, 1]) * (1.0 - math.exp(-h / 0.25))
    vx = s.velocity[i, 0]
    vy = s.velocity[i, 1]
    loose = 1.0 - s.grip[i]
    # In fast flow a cell covers many microns per step: go in short steps, slide along walls
    steps = 1 + int(h * math.hypot(vx, vy) / 0.8)
    dx = h * (vx + loose * shove[0]) / steps
    dy = h * (vy + loose * shove[1]) / steps
    x1 = x
    y1 = y
    for _ in range(steps):
        x1 += dx
        y1 += dy
        d, wx, wy = _wall(env, x1, y1)
        gap = r + WALL_GAP + 0.3 - d
        if gap > 0.0 and x1 > 0.0:
            f = min(gap, 0.9)
            x1 += f * wx
            y1 += f * wy
    _translate(s, i, x1 - x, y1 - y)

    # Rolling: the interior turns about the axis across the path
    v = math.sqrt(vx * vx + vy * vy)
    if v > 1e-3:
        ex = vx / v
        ey = vy / v
        ang = h * min(6.0, v / r * (0.25 + 0.75 * near)) * (1.0 - s.spread[i])
        ca = math.cos(ang)
        sa = math.sin(ang)
        for q in range(2):
            cloud = s.beads if q == 0 else s.lobes
            for b in range(cloud.shape[1]):
                a = (cloud[i, b, 0] - s.centre[i, 0]) * ex + (cloud[i, b, 1] - s.centre[i, 1]) * ey
                z = cloud[i, b, 2]
                a2 = a * ca + z * sa
                cloud[i, b, 2] = z * ca - a * sa
                cloud[i, b, 0] += (a2 - a) * ex
                cloud[i, b, 1] += (a2 - a) * ey
        for g in range(s.gran_off.shape[1]):
            a = s.gran_off[i, g, 0] * ex + s.gran_off[i, g, 1] * ey
            z = s.gran_off[i, g, 2]
            a2 = a * ca + z * sa
            s.gran_off[i, g, 2] = z * ca - a * sa
            s.gran_off[i, g, 0] += (a2 - a) * ex
            s.gran_off[i, g, 1] += (a2 - a) * ey

    # Sinking; strong flow lifts a cell that has let go
    lift = 0.9 * max(0.0, speed / 62.0 - 1.0) * (1.0 - s.spread[i])
    # A cell that rolls into another one climbs over it
    climb = min(7.0, 3.5 * math.hypot(shove[0], shove[1])) if s.arrested[i] < 0.5 else 0.0
    s.height[i] = max(0.0, s.height[i] + h * loose * (lift + climb - 1.6))

    coated = x > env.x_lo + 14.0
    if s.arrested[i] < 0.5:
        s.grip[i] *= math.exp(-h / 0.8)
        s.spread[i] *= math.exp(-h / 1.6)
        rate = 0.75 / (1.0 + (speed / 52.0) ** 4)
        if near > 0.7 and coated and s.spread[i] < 0.35 and rng.random() < h * rate:
            s.arrested[i] = 1.0
            s.next_pod[i] = 2.0
    else:
        s.grip[i] += (1.0 - s.grip[i]) * (1.0 - math.exp(-h / 0.7))
        s.spread[i] += (1.0 - s.spread[i]) * (1.0 - math.exp(-h / 9.0)) * s.grip[i]
        if s.grip[i] > 0.985:
            s.status[i] = ATTACHED
            s.grip[i] = 1.0
            s.velocity[i] = 0.0
            s.height[i] = 0.0


@njit(cache=True, nogil=True)
def _hold(s, env, i, h, rng):
    """A cell on the glass flattens; shear beyond its strength tears it off.

    Now and then one lets go for no visible reason, so that there is always some traffic.
    """
    s.spread[i] += (1.0 - s.spread[i]) * (1.0 - math.exp(-h / 7.0))
    gx = s.centre[i, 0] / env.grid_dx - 0.5
    gy = s.centre[i, 1] / env.grid_dx - 0.5
    uf = bilinear_fluid(env.u, env.fluid, gx, gy, 0.0)
    vf = bilinear_fluid(env.v, env.fluid, gx, gy, 0.0)
    over = math.sqrt(uf * uf + vf * vf) / s.strength[i] - 1.0
    rate = 0.10 * min(1.0, 3.0 * max(0.0, over)) + (0.0025 if over > -0.95 else 0.0)
    if s.spread[i] > 0.9 and rng.random() < h * rate:
        s.status[i] = ADRIFT
        s.arrested[i] = 0.0
        s.velocity[i] = 0.0


# ── Crawling ──────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _start_pod(s, i, grad_x, grad_y, drive, wall_x, wall_y, rng):
    """Choose place and strength of a new pseudopod, or give up if no slot is free."""
    slot = -1
    lead = -1
    lead_amp = 0.0
    pods = s.pods[i]
    for k in range(pods.shape[0]):
        if pods[k, _POD_LIFE] <= 0.0:
            if slot < 0:
                slot = k
        elif pods[k, _POD_AMP] > lead_amp:
            lead_amp = pods[k, _POD_AMP]
            lead = k
    if slot < 0:
        return
    px = s.nodes_x[i]
    py = s.nodes_y[i]
    cx = s.centre[i, 0]
    cy = s.centre[i, 1]
    act = s.activity[i]
    if lead >= 0 and rng.random() < 0.55 + 0.27 * drive:
        # Split: beside the leading pseudopod, usually on the other side than last time.
        # A cell that loses the gradient, also by reaching the saturated stream, gets
        # less persistent: more of its pseudopods then arise anew, away from the leader.
        node = int(s.riders[i, lead]) % px.shape[0]
        base = math.atan2(py[node] - cy, px[node] - cx)
        spread = 0.80
    else:
        base = s.theta[i]
        spread = 1.15 + 1.6 * (1.0 - act)

    best_ang = base
    best_side = 1.0
    best_score = -1e18
    for c in range(4):
        side = -1.0 if c % 2 == 0 else 1.0
        ang = base + side * spread * (0.35 + 0.75 * rng.random())
        ux = math.cos(ang)
        uy = math.sin(ang)
        score = (0.35 + 0.28 * drive) * math.cos(ang - s.theta[i])          # persistence
        score += 0.40 if side != s.last_side[i] else 0.0                    # alternation
        score += 4.4 * drive * (ux * grad_x + uy * grad_y)                  # receptor signal
        score += wall_x * ux + wall_y * uy                                  # obstacles
        score += -0.75 * math.log(-math.log(rng.random() * 0.998 + 0.001))  # choice noise
        if score > best_score:
            best_score = score
            best_ang = ang
            best_side = side
    s.last_side[i] = best_side
    ux = math.cos(best_ang)
    uy = math.sin(best_ang)
    align = drive * (ux * grad_x + uy * grad_y)
    s.riders[i, slot] = node_in_direction(px, py, cx, cy, ux, uy)
    pods[slot, _POD_AGE] = 0.0
    pods[slot, _POD_LIFE] = (4.0 + 5.0 * rng.random()) * (1.0 + 0.55 * align)
    pods[slot, _POD_SPEED] = (1.7 + 1.9 * rng.random()) * (0.35 + 0.65 * act)
    # Mostly broad sheets, now and then a narrow finger
    narrow = rng.random() < 0.22
    pods[slot, _POD_WIDTH] = s.equiv_r[i] * (0.14 + 0.08 * rng.random() if narrow
                                             else 0.26 + 0.30 * rng.random())
    pods[slot, _POD_AMP] = 0.0


@njit(cache=True, nogil=True)
def _signal(s, env, i, chemo_gain):
    """Receptor signal: difference in occupancy across the cell (direction, strength)."""
    if chemo_gain <= 0.0:
        return 0.0, 0.0, 0.0
    cx = s.centre[i, 0]
    cy = s.centre[i, 1]
    dx = env.grid_dx
    c0 = bilinear_fluid(env.conc, env.fluid, cx / dx - 0.5, cy / dx - 0.5, 0.0)
    sp = 1.1 * s.equiv_r[i]
    ce = bilinear_fluid(env.conc, env.fluid, (cx + sp) / dx - 0.5, cy / dx - 0.5, c0)
    cw = bilinear_fluid(env.conc, env.fluid, (cx - sp) / dx - 0.5, cy / dx - 0.5, c0)
    cs = bilinear_fluid(env.conc, env.fluid, cx / dx - 0.5, (cy + sp) / dx - 0.5, c0)
    cn = bilinear_fluid(env.conc, env.fluid, cx / dx - 0.5, (cy - sp) / dx - 0.5, c0)
    occ = s.kd[i] / ((s.kd[i] + c0) * (s.kd[i] + c0))
    gx = occ * (ce - cw) / (2.0 * sp)
    gy = occ * (cs - cn) / (2.0 * sp)
    mag = math.sqrt(gx * gx + gy * gy)
    if mag < 1e-9:
        return 0.0, 0.0, 0.0
    return gx / mag, gy / mag, math.tanh(chemo_gain * s.gain[i] * mag / 0.0022)


@njit(cache=True, nogil=True)
def _actin(s, i, h, motility, ds):
    """Where actin pushes the membrane: ``s.push`` (0..1+) and the summed speed ``vn``."""
    m = s.nodes_x.shape[1]
    px = s.nodes_x[i]
    py = s.nodes_y[i]
    cx = s.centre[i, 0]
    cy = s.centre[i, 1]
    push = s.push[i]
    ready = min(1.0, max(0.0, (s.spread[i] - 0.30) / 0.35))
    ux = math.cos(s.theta[i])
    uy = math.sin(s.theta[i])
    pol = min(1.0, 1.35 * math.hypot(s.polarity[i, 0], s.polarity[i, 1]))
    vn = np.zeros(m)
    # The broad lamella that a polarised cell keeps at its front
    for k in range(m):
        dx = px[k] - cx
        dy = py[k] - cy
        c = (dx * ux + dy * uy) / (math.sqrt(dx * dx + dy * dy) + 1e-9)
        f = max(0.0, (c - 0.25) / 0.75)
        push[k] = 0.42 * ready * pol * s.activity[i] * f * f * (3.0 - 2.0 * f)
        vn[k] = 2.0 * push[k]
    ax = 0.0
    ay = 0.0
    strong = 0.0
    n_pod = s.pods.shape[1]
    for q in range(n_pod):
        strong += s.pods[i, q, _POD_AMP]
    for q in range(n_pod):
        pod = s.pods[i, q]
        if pod[_POD_LIFE] <= 0.0:
            continue
        node = int(s.riders[i, q]) % m
        frac = s.riders[i, q] - math.floor(s.riders[i, q])
        # Pseudopods compete for the same actin, and a blocked one gives up
        rate = 1.0 + (0.50 * (strong - pod[_POD_AMP]) if pod[_POD_AGE] > 1.2 else 0.0)
        rate += 1.6 * s.contact[i, node]
        pod[_POD_AGE] += h * motility * rate
        amp = ready * _pod_envelope(pod[_POD_AGE], pod[_POD_LIFE])
        pod[_POD_AMP] = amp
        if pod[_POD_AGE] >= pod[_POD_LIFE]:
            pod[_POD_LIFE] = 0.0
            pod[_POD_AMP] = 0.0
            continue
        sig = max(1.1, pod[_POD_WIDTH]) / ds
        half = min(int(3.0 * sig) + 1, m // 2 - 1)
        for o in range(-half, half + 1):
            k = (node + o) % m
            g = amp * math.exp(-0.5 * ((o - frac) / sig) ** 2)
            push[k] += g
            vn[k] += pod[_POD_SPEED] * g
        dx = px[node] - cx
        dy = py[node] - cy
        ln = math.sqrt(dx * dx + dy * dy) + 1e-9
        ax += amp * dx / ln
        ay += amp * dy / ln
    for k in range(m):
        free = 1.0 - 0.85 * s.contact[i, k]
        push[k] = min(1.2, push[k]) * free
        # overlapping sheets share the actin, they do not add up without limit
        vn[k] = motility * free * vn[k] / (1.0 + 0.16 * vn[k])

    # The front-rear axis follows what the pseudopods have achieved
    k_pol = 1.0 - math.exp(-h * motility / 3.6)
    an = math.sqrt(ax * ax + ay * ay)
    if an > 1.0:
        ax /= an
        ay /= an
    s.polarity[i, 0] += (ax - s.polarity[i, 0]) * k_pol
    s.polarity[i, 1] += (ay - s.polarity[i, 1]) * k_pol
    if math.hypot(s.polarity[i, 0], s.polarity[i, 1]) > 0.06:
        s.theta[i] = math.atan2(s.polarity[i, 1], s.polarity[i, 0])
    return vn


@njit(cache=True, nogil=True)
def _move_membrane(s, env, i, h, motility, vn, nrm_x, nrm_y, fx, fy, press_x, press_y,
                   arc, rng):
    """Protrusion, tension, contraction and contacts move the contour along its normal."""
    m = s.nodes_x.shape[1]
    px = s.nodes_x[i]
    py = s.nodes_y[i]
    cx = s.centre[i, 0]
    cy = s.centre[i, 1]
    act = s.activity[i]
    spread = s.spread[i]
    r_eq = s.equiv_r[i]
    area, _, _ = area_centroid(px, py)
    ux = math.cos(s.theta[i])
    uy = math.sin(s.theta[i])
    pol = min(1.0, 1.35 * math.hypot(s.polarity[i, 0], s.polarity[i, 1]))
    per = 0.0
    for k in range(m):
        kp = k + 1 if k + 1 < m else 0
        per += math.hypot(px[kp] - px[k], py[kp] - py[k])
    ds = per / m
    keep = math.exp(-h / 1.1)
    kick = math.sqrt(1.0 - keep * keep)
    sq_h = math.sqrt(h)
    s.tail_grip[i] += (0.55 - s.tail_grip[i]) * h / 6.0 + 0.16 * sq_h * rng.normal(0.0, 1.0)
    s.tail_grip[i] = min(1.0, max(0.05, s.tail_grip[i]))
    uf = bilinear_fluid(env.u, env.fluid, cx / env.grid_dx - 0.5, cy / env.grid_dx - 0.5, 0.0)
    vf = bilinear_fluid(env.v, env.fluid, cx / env.grid_dx - 0.5, cy / env.grid_dx - 0.5, 0.0)
    tension = (0.55 + 0.75 * (1.0 - act)) * spread + 1.1 * (1.0 - spread)
    tension = min(tension, 0.30 * ds * ds / h)
    ball = (1.0 - spread) ** 2

    pull_w = np.empty(m)
    gained = 0.0
    wsum = 0.0
    for k in range(m):
        s.flutter[i, k] = keep * s.flutter[i, k] + kick * rng.normal(0.0, 1.0)
    for k in range(m):
        kp = k + 1 if k + 1 < m else 0
        km = k - 1 if k > 0 else m - 1
        push = s.push[i, k]
        # noise smoothed over ~5 nodes: the membrane flutters, it does not fizz
        rf = 0.0
        for o in range(-2, 3):
            rf += s.flutter[i, (k + o) % m]
        rf *= 0.447
        nx = nrm_x[k]
        ny = nrm_y[k]
        lapx = px[kp] + px[km] - 2.0 * px[k]
        lapy = py[kp] + py[km] - 2.0 * py[k]
        curv = (lapx * nx + lapy * ny) / (ds * ds)
        v = vn[k] * (1.0 + 0.55 * rf) + tension * curv
        # A process that no longer pushes is drawn in from its tip. Curvature is taken over
        # ±3 nodes here: a strong pull on single nodes would make the contour zigzag.
        a = (k + 3) % m
        b = (k - 3) % m
        bend = ((px[a] + px[b] - 2.0 * px[k]) * nx + (py[a] + py[b] - 2.0 * py[k]) * ny) / (9.0 * ds * ds)
        v += spread * motility * 3.2 * min(0.0, bend + 0.20) * max(0.0, 1.0 - 2.0 * push)
        v += spread * motility * 0.12 * rf
        # Shear of the medium: presses on the upstream face, draws out the lee side
        v += 0.0042 * s.grip[i] * (uf * nx + vf * ny)
        v += (fx[k] + press_x) * nx + (fy[k] + press_y) * ny
        rx = px[k] - cx
        ry = py[k] - cy
        far = math.sqrt(rx * rx + ry * ry)
        # Without hold on the glass the cortex pulls the cell into a ball
        v += 1.3 * ball * (s.round_r[i] - far)
        far /= r_eq
        xi = (rx * ux + ry * uy) / r_eq
        lat = (-rx * uy + ry * ux) / r_eq
        rear = 1.0 / (1.0 + math.exp(4.0 * (xi + 0.10)))
        # The middle of the rear lets go last: it is drawn out into the uropod
        grip = s.tail_grip[i] * pol * math.exp(-0.5 * (lat / 0.36) ** 2)
        w = 0.10 + pol * rear * (1.0 - 0.80 * grip) + 0.5 * (1.0 - pol)
        # flanks far from the axis are pulled in, so that the body stays compact
        w += 1.5 * max(0.0, far - 1.10) + 0.7 * pol * max(0.0, abs(lat) - 0.75)
        w *= max(0.0, 1.0 - 1.3 * push)
        # A stretched tail is reeled in at its tip instead of growing longer
        v -= motility * 2.4 * max(0.0, -xi - 1.05) * max(0.0, -(nx * ux + ny * uy))
        # Opposite membranes of a thin process hold it open, so that it is never pinched
        # off, and two processes that meet do not grow into each other
        thin = 1e18
        cleft = 1e18
        for o in range(8, m - 7):
            b = (k + o) % m
            ex = px[b] - px[k]
            ey = py[b] - py[k]
            e = ex * ex + ey * ey
            if e < 12.0 and nx * nrm_x[b] + ny * nrm_y[b] < 0.1:
                if ex * nx + ey * ny < 0.0:
                    thin = min(thin, e)
                else:
                    cleft = min(cleft, e)
        if thin < 12.0:
            thin = math.sqrt(thin)
            w *= min(1.0, max(0.0, (thin - 1.7) / 1.3))
            if thin < 2.0:
                v = max(v, 3.0 * (1.7 - thin))
        if cleft < 1.44:
            v = min(v, -3.0 * (1.0 - math.sqrt(cleft)))
        pull_w[k] = w
        vn[k] = v
        gained += v * ds
        wsum += w * ds

    # Contraction returns the area the front gained; resting and round cells cover less
    want = math.pi * (spread * r_eq**2 * (0.76 + 0.24 * act) + (1.0 - spread) * s.round_r[i] ** 2)
    excess = gained + (area - want) / 1.3
    pull = excess / max(wsum, 1e-6)
    for k in range(m):
        v = vn[k] - (min(4.0, pull * pull_w[k]) if pull > 0.0 else excess / per)
        v = min(4.5, max(-4.5, v))
        # Membrane that does not protrude sits on adhesions: it stays where it is under a
        # weak pull and peels off under a strong one. This is what makes a cell crawl out of
        # its own outline instead of gliding over the glass as a whole.
        # A long thin tail has few adhesions left and slips.
        far = math.hypot(px[k] - cx, py[k] - cy) / r_eq
        hold = HOLD_SPEED * spread * s.grip[i] * max(0.0, 1.0 - 2.0 * s.push[i, k])
        hold /= 1.0 + (far / 1.45) ** 6
        v *= abs(v) / (abs(v) + hold + 1e-9)
        x = px[k] + h * v * nrm_x[k]
        y = py[k] + h * v * nrm_y[k]
        d, wx, wy = _wall(env, x, y)
        if d < WALL_GAP:
            f = min(WALL_GAP - d, 8.0 * h)
            x += f * wx
            y += f * wy
            s.contact[i, k] = 1.0
        fx[k] = x
        fy[k] = y
    _maybe_fibre(s, i, h, vn, pol, ux, uy, rng)
    respace(fx, fy, px, py, arc, s.riders[i])
    if untangle(px, py):
        s.counters[0] += 1
        for q in range(s.riders.shape[1]):
            node = int(s.riders[i, q]) % m
            _, node = depth_inside(fx[node], fy[node], px, py, nrm_x, nrm_y)
            s.riders[i, q] = node
    _, nx_c, ny_c = area_centroid(px, py)
    return nx_c, ny_c


# ── What the crawling cell leaves behind ──────────────────────────────────────


@njit(cache=True, nogil=True)
def _maybe_fibre(s, i, h, vn, pol, ux, uy, rng):
    """Where the rear is pulled off the glass, a fibre of membrane may stay attached."""
    if s.status[i] != ATTACHED or s.spread[i] < 0.7 or rng.random() > h * 0.6 * pol:
        return
    m = s.nodes_x.shape[1]
    n_pod = s.pods.shape[1]
    slot = -1
    for q in range(s.fibres.shape[1]):
        if s.fibres[i, q, _FIB_LIFE] <= 0.0:
            slot = q
            break
    if slot < 0:
        return
    k = int(rng.random() * m) % m
    x = s.nodes_x[i, k] - s.centre[i, 0]
    y = s.nodes_y[i, k] - s.centre[i, 1]
    if (x * ux + y * uy) > -0.55 * s.equiv_r[i] or s.contact[i, k] > 0.2:
        return
    s.riders[i, n_pod + slot] = k
    f = s.fibres[i, slot]
    f[_FIB_X] = s.nodes_x[i, k]
    f[_FIB_Y] = s.nodes_y[i, k]
    f[_FIB_AGE] = 0.0
    f[_FIB_LIFE] = rng.uniform(4.0, 13.0)
    f[_FIB_AMP] = rng.uniform(0.5, 1.0)


@njit(cache=True, nogil=True)
def _fibres(s, i, h, rng):
    m = s.nodes_x.shape[1]
    n_pod = s.pods.shape[1]
    for q in range(s.fibres.shape[1]):
        f = s.fibres[i, q]
        if f[_FIB_LIFE] <= 0.0:
            continue
        node = int(s.riders[i, n_pod + q]) % m
        dx = s.nodes_x[i, node] - f[_FIB_X]
        dy = s.nodes_y[i, node] - f[_FIB_Y]
        d = math.sqrt(dx * dx + dy * dy) + 1e-9
        old = f[_FIB_AGE] < f[_FIB_LIFE]
        f[_FIB_AGE] += h * (1.0 + max(0.0, d - 7.0) + 6.0 * (1.0 - s.grip[i]))
        if d > FIBRE_REACH:
            f[_FIB_AGE] = max(f[_FIB_AGE], f[_FIB_LIFE])
        if f[_FIB_AGE] < f[_FIB_LIFE]:
            continue
        if old and d > 2.0:
            # It snaps at the glass: a bead of membrane stays, the fibre recoils
            for k in range(s.litter.shape[0]):
                if s.litter[k, _LIT_LIFE] <= 0.0:
                    s.litter[k, _LIT_X] = f[_FIB_X]
                    s.litter[k, _LIT_Y] = f[_FIB_Y]
                    s.litter[k, _LIT_AGE] = 0.0
                    s.litter[k, _LIT_LIFE] = rng.uniform(30.0, 90.0)
                    s.litter[k, _LIT_R] = rng.uniform(0.22, 0.42)
                    break
        # The loose end recoils, and it goes along with a cell that the flow carries away.
        # Left behind on the glass it would draw a long straight line across the channel.
        step = min(d, max(h * (1.5 + 2.5 * d), d - FIBRE_REACH))
        f[_FIB_X] += step * dx / d
        f[_FIB_Y] += step * dy / d
        if d < 0.6:
            f[_FIB_LIFE] = 0.0


@njit(cache=True, nogil=True)
def _folds(s, i, h, motility, nrm_x, nrm_y, rng):
    """Ruffles: the leading edge folds up; the fold stays behind as the front moves on."""
    m = s.nodes_x.shape[1]
    pts = s.folds.shape[2]
    for q in range(s.folds.shape[1]):
        info = s.fold_info[i, q]
        if info[_FOLD_LIFE] <= 0.0:
            continue
        info[_FOLD_AGE] += h * motility
        if info[_FOLD_AGE] >= info[_FOLD_LIFE]:
            info[_FOLD_LIFE] = 0.0
            continue
        for p in range(pts):
            s.folds[i, q, p, 0] += h * info[_FOLD_VX]
            s.folds[i, q, p, 1] += h * info[_FOLD_VY]
    if rng.random() > h * 1.1 * motility:
        return
    k = int(rng.random() * m) % m
    if s.push[i, k] < 0.40 or s.contact[i, k] > 0.3:
        return
    for q in range(s.folds.shape[1]):
        info = s.fold_info[i, q]
        if info[_FOLD_LIFE] > 0.0:
            continue
        half = rng.uniform(2.0, 6.0)
        inset = rng.uniform(0.5, 1.1)
        for p in range(pts):
            u = k + half * (2.0 * p / (pts - 1) - 1.0)
            a = int(math.floor(u)) % m
            b = (a + 1) % m
            t = u - math.floor(u)
            wob = inset * (1.0 + 0.35 * math.sin(1.7 * p + 9.0 * inset))
            s.folds[i, q, p, 0] = ((1 - t) * (s.nodes_x[i, a] - wob * nrm_x[a])
                                   + t * (s.nodes_x[i, b] - wob * nrm_x[b]))
            s.folds[i, q, p, 1] = ((1 - t) * (s.nodes_y[i, a] - wob * nrm_y[a])
                                   + t * (s.nodes_y[i, b] - wob * nrm_y[b]))
        info[_FOLD_AGE] = 0.0
        info[_FOLD_LIFE] = rng.uniform(2.0, 4.5)
        info[_FOLD_AMP] = rng.uniform(0.4, 1.0)
        info[_FOLD_VX] = -0.35 * nrm_x[k]
        info[_FOLD_VY] = -0.35 * nrm_y[k]
        return


# ── Interior ──────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True)
def _interior(s, i, h, motility, vcx, vcy, nrm_x, nrm_y, rng):
    """Endoplasm, nucleus and granules: carried along, pressed by the membrane, churning."""
    px = s.nodes_x[i]
    py = s.nodes_y[i]
    cx = s.centre[i, 0]
    cy = s.centre[i, 1]
    r_eq = s.equiv_r[i]
    flat = s.spread[i]
    ux = math.cos(s.theta[i])
    uy = math.sin(s.theta[i])
    pol = min(1.0, 1.35 * math.hypot(s.polarity[i, 0], s.polarity[i, 1])) * flat
    rest = 0.30 * r_eq * (0.55 + 0.45 * flat)
    keep = math.exp(-h / 0.8)
    kick = math.sqrt(1.0 - keep * keep)
    settle = h * flat / 2.5
    n_b = s.beads.shape[1]
    for b in range(n_b):
        x = s.beads[i, b, 0]
        y = s.beads[i, b, 1]
        z = s.beads[i, b, 2]
        d, k = depth_inside(x, y, px, py, nrm_x, nrm_y)
        # The actin gel of the lamella is dense: nothing larger than a vesicle gets in
        margin = 1.0 + 0.5 * flat + 2.7 * min(1.0, s.push[i, k])
        f = 4.0 * max(0.0, margin - d)
        fx = -f * nrm_x[k]
        fy = -f * nrm_y[k]
        fz = -0.6 * z * flat
        for c in range(n_b):
            if c == b:
                continue
            ex = x - s.beads[i, c, 0]
            ey = y - s.beads[i, c, 1]
            ez = z - s.beads[i, c, 2]
            e = ex * ex + ey * ey + ez * ez
            if e < rest * rest:
                e = math.sqrt(e) + 1e-6
                g = 1.5 * (rest - e) / e
                fx += g * ex
                fy += g * ey
                fz += g * ez * (1.0 - flat)
        fx += 0.10 * (cx - 0.10 * pol * r_eq * ux - x)
        fy += 0.10 * (cy - 0.10 * pol * r_eq * uy - y)
        for c in range(3):
            s.bead_v[i, b, c] = keep * s.bead_v[i, b, c] + kick * rng.normal(0.0, 1.0)
        fx += 0.55 * motility * s.bead_v[i, b, 0]
        fy += 0.55 * motility * s.bead_v[i, b, 1]
        fz += 0.3 * motility * s.bead_v[i, b, 2]
        g = h * min(1.0, 4.0 / (math.sqrt(fx * fx + fy * fy) + 1e-6))
        s.beads[i, b, 0] = x + 0.9 * vcx + g * fx
        s.beads[i, b, 1] = y + 0.9 * vcy + g * fy
        s.beads[i, b, 2] = z + h * fz

    # Nucleus: a chain of lobes that is dragged along behind the front
    nl = int(s.n_lobes[i])
    sep = 0.43 * r_eq * (0.75 + 0.25 * flat)
    l_keep = math.exp(-h / 1.8)
    l_kick = math.sqrt(1.0 - l_keep * l_keep)
    for a in range(nl):
        fx = 0.55 * (cx - 0.24 * pol * r_eq * ux - s.lobes[i, a, 0])
        fy = 0.55 * (cy - 0.24 * pol * r_eq * uy - s.lobes[i, a, 1])
        for b in range(nl):
            if a == b:
                continue
            ex = s.lobes[i, a, 0] - s.lobes[i, b, 0]
            ey = s.lobes[i, a, 1] - s.lobes[i, b, 1]
            d = math.sqrt(ex * ex + ey * ey) + 1e-6
            f = 2.6 * (sep - d) if abs(a - b) == 1 else 1.6 * max(0.0, 1.35 * sep - d)
            f *= 0.4 + 0.6 * flat
            fx += f * ex / d
            fy += f * ey / d
        d, k = depth_inside(s.lobes[i, a, 0], s.lobes[i, a, 1], px, py, nrm_x, nrm_y)
        f = 5.0 * max(0.0, 0.28 * r_eq + 1.2 * min(1.0, s.push[i, k]) - d)
        fx -= f * nrm_x[k]
        fy -= f * nrm_y[k]
        for c in range(2):
            s.lobe_v[i, a, c] = l_keep * s.lobe_v[i, a, c] + l_kick * 0.36 * motility * rng.normal(0.0, 1.0)
        fx += s.lobe_v[i, a, 0]
        fy += s.lobe_v[i, a, 1]
        g = h * min(1.0, 3.5 / (math.sqrt(fx * fx + fy * fy) + 1e-6))
        s.lobes[i, a, 0] += 0.75 * vcx + g * fx
        s.lobes[i, a, 1] += 0.75 * vcy + g * fy
        s.lobes[i, a, 2] -= settle * s.lobes[i, a, 2]

    # Granules dance in the endoplasm (Brownian motion in a crowded, moving fluid)
    g_keep = math.exp(-h / 0.45)
    g_kick = math.sqrt(1.0 - g_keep * g_keep)
    for g in range(s.gran_off.shape[1]):
        for c in range(3):
            s.gran_v[i, g, c] = g_keep * s.gran_v[i, g, c] + g_kick * rng.normal(0.0, 1.0)
            s.gran_off[i, g, c] += h * (1.9 * (0.35 + 0.65 * motility) * s.gran_v[i, g, c]
                                        - s.gran_off[i, g, c] / 1.3)


# ── One step of the whole population ──────────────────────────────────────────


@njit(cache=True, nogil=True)
def _step_cells(s, env, n_sub, h, motility, chemo_gain, rng):
    n, m = s.nodes_x.shape
    nrm_x = np.zeros((n, m))
    nrm_y = np.zeros((n, m))
    fx = np.zeros((n, m))
    fy = np.zeros((n, m))
    reach = np.zeros(n)
    shove = np.zeros((n, 2))
    arc = np.zeros(m + 1)
    press = np.zeros(2)
    for _ in range(n_sub):
        _normals(s, h, nrm_x, nrm_y, fx, fy, reach)
        _contacts(s, nrm_x, nrm_y, fx, fy, reach, shove)
        for i in range(n):
            if s.status[i] == AWAY:
                _wait_outside(s, env, i, h, rng)
                continue
            # The stiff body cannot be pressed flat against the wall
            d_wall, wx, wy = _wall(env, s.centre[i, 0], s.centre[i, 1])
            f = min(3.0, 3.0 * max(0.0, 1.02 * s.body_r[i] - d_wall))
            press[0] = f * wx
            press[1] = f * wy
            if s.status[i] == ADRIFT:
                _travel(s, env, i, h, shove[i], rng)
            else:
                _hold(s, env, i, h, rng)
            if s.centre[i, 0] > env.x_exit:
                s.status[i] = AWAY
                s.wait[i] = 1.0 + rng.exponential(9.0)
                s.fibres[i] = 0.0
                s.centre[i, 0] = -30.0
                s.centre[i, 1] = env.arm[0]
                for k in range(m):
                    s.nodes_x[i, k] += -30.0 - env.x_exit
                continue

            # Rest and activity: cells pause, round up a little, and set off again
            if s.act_target[i] > 0.5:
                if rng.random() < h / 210.0:
                    s.act_target[i] = 0.10
            elif rng.random() < h / 42.0:
                s.act_target[i] = 0.75 + 0.25 * rng.random()
            s.activity[i] += (s.act_target[i] - s.activity[i]) * (1.0 - math.exp(-h * motility / 7.0))

            # Walls and the uncoated inlets discourage new pseudopods
            wall_k = 2.2 * max(0.0, 1.0 - max(0.0, d_wall - s.equiv_r[i]) / 11.0)
            wall_x = wall_k * wx
            wall_y = wall_k * wy
            if s.centre[i, 0] < env.x_lo:
                wall_x += min(5.0, 0.12 * (env.x_lo - s.centre[i, 0]))
            gx, gy, drive = _signal(s, env, i, chemo_gain)
            if s.status[i] == ATTACHED and s.spread[i] > 0.35:
                s.next_pod[i] -= h * motility
                if s.next_pod[i] <= 0.0:
                    _start_pod(s, i, gx, gy, drive, wall_x, wall_y, rng)
                    s.next_pod[i] = ((0.7 + rng.exponential(1.0)) * s.pace[i]
                                     * (1.0 + 4.0 * (1.0 - s.activity[i])))
            per = 0.0
            for k in range(m):
                kp = k + 1 if k + 1 < m else 0
                per += math.hypot(s.nodes_x[i, kp] - s.nodes_x[i, k], s.nodes_y[i, kp] - s.nodes_y[i, k])
            vn = _actin(s, i, h, motility, per / m)
            # A drifting cell is moved as a whole, it is hardly dented
            held = 0.15 + 0.85 * s.grip[i]
            for k in range(m):
                fx[i, k] *= held
                fy[i, k] *= held
            x, y = _move_membrane(s, env, i, h, motility, vn, nrm_x[i], nrm_y[i], fx[i], fy[i],
                                  s.grip[i] * press[0], s.grip[i] * press[1], arc, rng)
            vcx = x - s.centre[i, 0]
            vcy = y - s.centre[i, 1]
            s.centre[i, 0] = x
            s.centre[i, 1] = y
            _interior(s, i, h, motility, vcx, vcy, nrm_x[i], nrm_y[i], rng)
            _folds(s, i, h, motility, nrm_x[i], nrm_y[i], rng)
            _fibres(s, i, h, rng)

            # Receptors carry bound fluorescent peptide into the endosomes
            c0 = bilinear_fluid(env.conc, env.fluid, x / env.grid_dx - 0.5, y / env.grid_dx - 0.5, 0.0)
            s.dye[i] += h * (c0 * (1.0 - s.dye[i]) / 26.0 - s.dye[i] / 150.0)
        for k in range(s.litter.shape[0]):
            if s.litter[k, _LIT_LIFE] > 0.0:
                s.litter[k, _LIT_AGE] += h
                if s.litter[k, _LIT_AGE] >= s.litter[k, _LIT_LIFE]:
                    s.litter[k, _LIT_LIFE] = 0.0


class AmoeboidCells:
    """The cell population. Every imaging channel reads from this one state."""

    def __init__(self, n_cells, rng, geometry, wall_sdf, sdf_origin, sdf_per_px):
        self.n = n = int(n_cells)
        self.geometry = g = geometry
        # Not a copy: the chip updates this map when a trapped bubble moves or shrinks
        self._wall = (np.asarray(wall_sdf, np.float64), float(sdf_origin), float(sdf_per_px))
        # Radius of the stiff cell body, and of a disc with the spread area of the cell.
        # A few cells are clearly larger or smaller than the rest.
        body_r = np.clip(rng.lognormal(math.log(6.6), 0.13, n), 5.0, 8.8)
        equiv_r = body_r * rng.uniform(1.20, 1.34, n)
        theta = rng.uniform(-np.pi, np.pi, n)
        act_target = np.where(rng.random(n) < 0.12, 0.10, rng.uniform(0.75, 1.0, n))
        zeros = lambda *shape: np.zeros((n, *shape))
        self.state = s = CellState(
            nodes_x=zeros(N_NODES), nodes_y=zeros(N_NODES),
            flutter=rng.standard_normal((n, N_NODES)), contact=zeros(N_NODES), push=zeros(N_NODES),
            riders=zeros(N_PODS + N_FIBRES), pods=zeros(N_PODS, 5),
            centre=zeros(2), velocity=zeros(2), body_r=body_r, equiv_r=equiv_r,
            round_r=0.72 * equiv_r, theta=theta,
            polarity=np.stack([np.cos(theta), np.sin(theta)], 1) * 0.5 * act_target[:, None],
            activity=act_target.copy(), act_target=act_target,
            next_pod=rng.uniform(0.0, 2.0, n), last_side=np.where(rng.random(n) < 0.5, -1.0, 1.0),
            tail_grip=rng.uniform(0.2, 0.9, n), kd=rng.uniform(0.04, 0.14, n),
            gain=rng.lognormal(0.0, 0.35, n), pace=rng.uniform(0.75, 1.45, n), dye=np.zeros(n),
            status=np.zeros(n, np.int64), grip=np.ones(n), spread=np.ones(n), arrested=np.ones(n),
            height=np.zeros(n), strength=rng.lognormal(math.log(128.0), 0.30, n).clip(82.0),
            wait=np.zeros(n), bond=rng.standard_normal(n),
            beads=zeros(N_BEADS, 3), bead_v=zeros(N_BEADS, 3),
            lobes=zeros(MAX_LOBES, 3), lobe_v=zeros(MAX_LOBES, 3),
            n_lobes=rng.choice([2, 3, 3, 4, 4, 5], n).astype(np.int64),
            gran_bead=rng.integers(0, N_BEADS, (n, N_GRANULES)),
            gran_off=rng.normal(0.0, 1.0, (n, N_GRANULES, 3)), gran_v=zeros(N_GRANULES, 3),
            folds=zeros(N_FOLDS, FOLD_PTS, 2), fold_info=zeros(N_FOLDS, 5),
            fibres=zeros(N_FIBRES, 5), litter=np.zeros((N_LITTER, 5)),
            counters=np.zeros(1, np.int64),
        )
        # Fixed properties that only the painter needs
        self.nuc_brightness = rng.lognormal(0.0, 0.18, n)
        self.lobe_size = equiv_r[:, None] * rng.lognormal(math.log(0.27), 0.20, (n, MAX_LOBES)).clip(0.17, 0.36)
        self.lobe_shape = np.stack([rng.uniform(1.05, 1.55, (n, MAX_LOBES)),
                                    rng.uniform(-0.9, 0.9, (n, MAX_LOBES))], -1)
        self.granule_size = rng.lognormal(math.log(0.21), 0.44, (n, N_GRANULES)).clip(0.10, 0.62)
        self.granule_phase = (np.where(rng.random((n, N_GRANULES)) < 0.72, 1.0, -0.55)
                              * rng.uniform(0.35, 1.2, (n, N_GRANULES)))
        self.volume = 4.0 / 3.0 * np.pi * s.round_r**3 * rng.uniform(0.80, 0.95, n)
        self.alive = np.ones(n, dtype=np.bool_)

        # Most cells have settled before the experiment starts, a few are still to come
        late = min(n // 6, 6)
        first = self._scatter(rng)
        for i in range(n):
            make_round(s, i, first[i, 0], first[i, 1], 0.95 * equiv_r[i], rng)
            if i < late:
                s.status[i] = AWAY
                s.wait[i] = 15.0 + 1.0 + 5.0 * i + rng.uniform(0.0, 4.0)
                s.centre[i] = (-30.0, g.top_arm_center_y(0.0))
                s.nodes_x[i] -= 30.0 + first[i, 0]

    def _scatter(self, rng):
        """Cells settle at random, but not on top of each other; a few land as pairs."""
        g = self.geometry
        r = self.state.equiv_r
        pos = np.zeros((self.n, 2))
        for i in range(self.n):
            best, best_clear = None, -1e9
            for _ in range(160):
                x = rng.uniform(g.chamber_x_min - 14.0, g.world_size - 6.0)
                y = rng.uniform(g.y_top + 11.0, g.y_bot - 11.0)
                if self._wall_distance(x, y) < r[i] + 3.0:
                    continue
                clear = 1e9
                if i:
                    d = np.hypot(pos[:i, 0] - x, pos[:i, 1] - y)
                    clear = float(np.min(d - 1.02 * (r[:i] + r[i])))
                if clear > best_clear:
                    best, best_clear = (x, y), clear
                if clear >= 0.0:
                    break
            pos[i] = best if best is not None else (g.chamber_x_min + 40.0, g.cy)
        return pos

    def _wall_distance(self, x, y):
        sdf, origin, per_px = self._wall
        return bilinear(sdf, (x - origin) * per_px, (y - origin) * per_px)

    def step(self, dt, rng, *, motility, chemo_gain, conc, u, v, fluid, grid_dx, flow):
        n_sub = max(1, int(math.ceil(dt / SUBSTEP_S - 1e-9)))
        wall, origin, per_px = self._wall
        g = self.geometry
        env = Surroundings(
            conc, u, v, fluid, float(grid_dx), wall, origin, per_px,
            float(g.x_nose + 16.0), float(g.world_size) + 14.0,
            np.array([g.top_arm_center_y(0.0), g.bot_arm_center_y(0.0), g.tan_a, g.h_arm / g.cos_a]),
            float(flow[0]), float(flow[1]),
        )
        _step_cells(self.state, env, n_sub, dt / n_sub, float(motility), float(chemo_gain), rng)

    # ── Read access ───────────────────────────────────────────────────────────

    @property
    def nodes_x(self):
        return self.state.nodes_x

    @property
    def nodes_y(self):
        return self.state.nodes_y

    @property
    def centre(self):
        return self.state.centre

    @property
    def body_radius(self):
        return self.state.body_r

    @property
    def equiv_radius(self):
        return self.state.equiv_r

    @property
    def spread_area(self):
        return np.pi * self.state.equiv_r**2

    @property
    def theta(self):
        return self.state.theta

    @property
    def polarity(self):
        return self.state.polarity

    @property
    def lobes(self):
        return self.state.lobes

    @property
    def attached(self):
        """Cells that sit on the glass, in contrast to floating, rolling or absent ones."""
        return self.state.status == ATTACHED

    @property
    def present(self):
        return self.state.status != AWAY

    @property
    def granules(self):
        """World positions of all granules (cell, granule, xyz)."""
        s = self.state
        return np.take_along_axis(s.beads, s.gran_bead[..., None], axis=1) + s.gran_off

    def areas(self):
        x, y = self.nodes_x, self.nodes_y
        return 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, axis=1))
