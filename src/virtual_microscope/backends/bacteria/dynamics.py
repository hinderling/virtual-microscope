"""Motion kernels for the bacteria backend: swimming and rod-rod contact.

Two rules keep the motion free of jitter:

* Every random influence acts on a *rate* (turning rate, drift velocity) with a
  finite memory, never on a position. Bacteria are overdamped but not white noise:
  what the camera sees between two frames is a smooth path.
* A pair of rods touches at up to four points (each rod end against the other
  rod). A single "closest point" flips from one end to the other when two rods
  lie nearly parallel, which is the normal state of a packed colony, and every
  flip reverses the torque.

Units are world pixels (about 1 µm), seconds and radians.
"""

from __future__ import annotations

import numpy as np
from numba import njit

SWIM_SUBSTEP = 0.05          # s, resolves the start and end of a tumble
PACK_SUBSTEP = 0.10          # s
PACK_SWEEPS = 6              # Gauss-Seidel sweeps per substep
CONTACT_GAP = 0.14           # µm of liquid left between touching cells, half from each

_SPEED_TAU = 0.07            # s, flagellar bundle forming / falling apart
_TUMBLE_SPEED = 0.12         # fraction of the run speed kept during a tumble
_TURN_TAU = 0.6              # s, memory of the turning rate during a run
_WALL_REACH = 8.0            # µm over which a wall turns a swimmer
_WALL_TURN = 9.0             # rad/s at head-on incidence

_COHESION_RANGE = 1.1        # µm
_COHESION_RATE = 0.05        # µm/s, capillary pull on an agarose pad
_MAX_SLIDE = 4.0             # µm/s, substrate friction limits how fast contacts resolve
_MAX_SPIN = 2.5              # rad/s


@njit(cache=True, nogil=True)
def swim(
    x, y, theta, speed, turn, is_running, run_timer, tumble_timer, tumble_rate,
    active, v_run, curl, sdf0, wall_nx, wall_ny, wall_margin,
    normals, unif, h, mean_run, mean_tumble, turn_sd,
):
    """Advance run-and-tumble swimmers by ``len(normals)`` substeps of ``h`` seconds.

    ``speed`` is the fraction of ``v_run`` currently reached and ``turn`` the
    fluctuating turning rate. During a tumble the body turns *through* its new
    angle at ``tumble_rate``; it never appears at the new heading. ``sdf0`` and
    the wall normal are taken at the start of the call and extended linearly,
    which is exact for flat walls. Pass ``sdf0 = -1e9`` where there is no wall.
    """
    k_speed = 1.0 - np.exp(-h / _SPEED_TAU)
    k_stop = 1.0 - np.exp(-h / 0.35)
    keep = np.exp(-h / _TURN_TAU)
    kick = turn_sd * np.sqrt(1.0 - keep * keep)
    n_sub, n = normals.shape
    for i in range(n):
        x0 = x[i]
        y0 = y[i]
        for k in range(n_sub):
            turn[i] = turn[i] * keep + kick * normals[k, i]
            if active[i]:
                if is_running[i]:
                    run_timer[i] -= h
                    speed[i] += (1.0 - speed[i]) * k_speed
                    theta[i] += (turn[i] + curl[i]) * speed[i] * h
                    if run_timer[i] <= 0.0:
                        is_running[i] = False
                        dur = mean_tumble * (1.0 - np.log(max(unif[k, i, 0], 1e-9)))
                        tumble_timer[i] = dur
                        # Sum of four exponentials: mean 68 degrees, as in free swimmers
                        p = 1.0
                        for m in range(1, 5):
                            p *= max(unif[k, i, m], 1e-9)
                        angle = min(-0.297 * np.log(p), 2.9)
                        if unif[k, i, 5] < 0.5:
                            angle = -angle
                        tumble_rate[i] = angle / dur
                else:
                    use = min(h, max(tumble_timer[i], 0.0))
                    theta[i] += tumble_rate[i] * use
                    tumble_timer[i] -= h
                    speed[i] += (_TUMBLE_SPEED - speed[i]) * k_speed
                    if tumble_timer[i] <= 0.0:
                        is_running[i] = True
                        run_timer[i] = -mean_run * np.log(max(unif[k, i, 0], 1e-9))
            else:
                speed[i] -= speed[i] * k_stop
                if speed[i] < 1e-4:
                    speed[i] = 0.0
                    continue
            c = np.cos(theta[i])
            s = np.sin(theta[i])
            gap = sdf0[i] + (x[i] - x0) * wall_nx[i] + (y[i] - y0) * wall_ny[i] + wall_margin
            if gap > -_WALL_REACH:
                # A wall turns the swimmer along itself; it then follows the wall
                vn = c * wall_nx[i] + s * wall_ny[i]
                if vn > 0.0:
                    side = 1.0 if (wall_nx[i] * s - wall_ny[i] * c) >= 0.0 else -1.0
                    near = min(1.0 + gap / _WALL_REACH, 1.0)
                    theta[i] += side * _WALL_TURN * vn * near * h
                    c = np.cos(theta[i])
                    s = np.sin(theta[i])
            x[i] += v_run[i] * speed[i] * c * h
            y[i] += v_run[i] * speed[i] * s * h
            gap = sdf0[i] + (x[i] - x0) * wall_nx[i] + (y[i] - y0) * wall_ny[i] + wall_margin
            if gap > 0.0:
                x[i] -= gap * wall_nx[i]
                y[i] -= gap * wall_ny[i]


@njit(cache=True, nogil=True)
def _end_contact(i, j, sign, x, y, theta, half, radius, skin, inv_len, inv_rot, relax, pull):
    """Resolve the contact of one end of rod ``i`` with the body of rod ``j``."""
    ci = np.cos(theta[i])
    si = np.sin(theta[i])
    cj = np.cos(theta[j])
    sj = np.sin(theta[j])
    ax = sign * half[i] * ci
    ay = sign * half[i] * si
    dx = x[i] + ax - x[j]
    dy = y[i] + ay - y[j]
    t = dx * cj + dy * sj
    t = min(max(t, -half[j]), half[j])
    bx = t * cj
    by = t * sj
    dx -= bx
    dy -= by
    dist = np.sqrt(dx * dx + dy * dy)
    if dist < 1e-6:
        return
    depth = radius[i] + radius[j] + skin[i] + skin[j] - dist
    if depth <= 0.0:
        if depth > -_COHESION_RANGE:
            # Zero at contact and at the end of its range, so it never switches on abruptly
            q = -depth / _COHESION_RANGE
            move = -pull * 4.0 * q * (1.0 - q)
        else:
            return
    else:
        move = relax * depth
    nx = dx / dist
    ny = dy / dist
    ti = ax * ny - ay * nx
    tj = bx * ny - by * nx
    lam = move / (inv_len[i] + inv_len[j] + inv_rot[i] * ti * ti + inv_rot[j] * tj * tj)
    x[i] += inv_len[i] * lam * nx
    y[i] += inv_len[i] * lam * ny
    theta[i] += inv_rot[i] * ti * lam
    x[j] -= inv_len[j] * lam * nx
    y[j] -= inv_len[j] * lam * ny
    theta[j] -= inv_rot[j] * tj * lam


@njit(cache=True, nogil=True)
def _segments_cross(i, j, x, y, theta, half):
    ci = np.cos(theta[i])
    si = np.sin(theta[i])
    cj = np.cos(theta[j])
    sj = np.sin(theta[j])
    det = ci * sj - si * cj
    if abs(det) < 1e-6:
        return False
    dx = x[j] - x[i]
    dy = y[j] - y[i]
    s = (dx * sj - dy * cj) / det
    t = (dx * si - dy * ci) / det
    return abs(s) < half[i] and abs(t) < half[j]


@njit(cache=True, nogil=True)
def pack(
    x, y, theta, length, radius, skin, drift_x, drift_y, drift_t,
    pair_i, pair_j, dt, n_sub, growth_ratio,
):
    """Overdamped packing of growing rods, in place.

    ``length`` is the length at the end of the step and ``growth_ratio`` its
    ratio to the length at the start, so rods lengthen while they push instead of
    growing first and separating afterwards. Mobility follows slender-body drag
    (translation ~ 1/L, rotation ~ 12/L³). ``skin`` is each cell's half of the gap.
    """
    n = x.shape[0]
    h = dt / n_sub
    half = np.empty(n)
    inv_len = np.empty(n)
    inv_rot = np.empty(n)
    x0 = np.empty(n)
    y0 = np.empty(n)
    t0 = np.empty(n)
    max_slide = _MAX_SLIDE * h
    max_spin = _MAX_SPIN * h
    pull = _COHESION_RATE * h / PACK_SWEEPS
    m = pair_i.shape[0]
    for k in range(n_sub):
        f = 1.0 / growth_ratio + (1.0 - 1.0 / growth_ratio) * (k + 1) / n_sub
        for i in range(n):
            li = length[i] * f
            half[i] = max(0.5 * li - radius[i], 0.0)
            inv_len[i] = 1.0 / li
            inv_rot[i] = 12.0 / (li * li * li)
            x0[i] = x[i]
            y0[i] = y[i]
            t0[i] = theta[i]
            x[i] += drift_x[i] * h
            y[i] += drift_y[i] * h
            theta[i] += drift_t[i] * h
        for sweep in range(PACK_SWEEPS):
            for q in range(m):
                # Alternate the direction so that no end of the list is favoured
                p = q if sweep % 2 == 0 else m - 1 - q
                i = pair_i[p]
                j = pair_j[p]
                dx = x[i] - x[j]
                dy = y[i] - y[j]
                reach = half[i] + half[j] + radius[i] + radius[j] + CONTACT_GAP + _COHESION_RANGE
                d2 = dx * dx + dy * dy
                if d2 > reach * reach:
                    continue
                if _segments_cross(i, j, x, y, theta, half):
                    # Only possible when a swimmer has just settled on another cell
                    d = np.sqrt(d2)
                    if d > 1e-6:
                        ux = dx / d
                        uy = dy / d
                    else:
                        ux = -np.sin(theta[j])
                        uy = np.cos(theta[j])
                    move = 0.5 * max_slide / PACK_SWEEPS
                    x[i] += move * ux
                    y[i] += move * uy
                    x[j] -= move * ux
                    y[j] -= move * uy
                    continue
                _end_contact(i, j, 1.0, x, y, theta, half, radius, skin, inv_len, inv_rot, 0.7, pull)
                _end_contact(i, j, -1.0, x, y, theta, half, radius, skin, inv_len, inv_rot, 0.7, pull)
                _end_contact(j, i, 1.0, x, y, theta, half, radius, skin, inv_len, inv_rot, 0.7, pull)
                _end_contact(j, i, -1.0, x, y, theta, half, radius, skin, inv_len, inv_rot, 0.7, pull)
        for i in range(n):
            dx = x[i] - x0[i]
            dy = y[i] - y0[i]
            d = np.sqrt(dx * dx + dy * dy)
            if d > max_slide:
                x[i] = x0[i] + dx * max_slide / d
                y[i] = y0[i] + dy * max_slide / d
            spin = theta[i] - t0[i]
            if abs(spin) > max_spin:
                theta[i] = t0[i] + np.sign(spin) * max_spin
