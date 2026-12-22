"""Crawling amoeboid cells (neutrophil / dHL-60 like) for the chemotaxis chip.

Each cell is a closed membrane contour that lies on the glass. The membrane only
moves along its own normal, for a reason that exists in the cell:

* **Pseudopods** push a short stretch of membrane outwards. They appear mostly by
  splitting off the current one, alternately left and right, live for some seconds,
  compete with each other and die. This ordered splitting gives the persistent
  zig-zag path of real amoeboid cells (Bosgraaf & Van Haastert 2009).
* **Myosin** contracts the rear. The rear takes back exactly the area that the front
  has gained, so the cell advances because front and rear work, and the flanks in
  between stay where they grip the glass. No cell body is ever translated.
* **Cortical tension** rounds the outline, **contacts** dent it.

Chemotaxis does not steer the cell. It only biases which of the possible new
pseudopods is made and how long it lives (Andrew & Insall 2007), so the path is a
biased and noisy walk that keeps going after the cell has reached the attractant.

The simulation clock runs faster than real time, like a time-lapse: one simulated
second stands for roughly five seconds of a real crawling neutrophil.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

N_NODES = 72          # membrane nodes per cell
N_PODS = 4            # pseudopod slots per cell
N_GRANULES = 90       # visible granules and vesicles per cell
MAX_LOBES = 4         # lobes of the segmented nucleus
WALL_GAP = 3.2        # the leaning wall keeps membranes off its foot (world px)
SUBSTEP_S = 0.1       # internal time step; larger ``dt`` are split into these

# Pseudopod columns
_POD_NODE, _POD_AGE, _POD_LIFE, _POD_SPEED, _POD_WIDTH, _POD_AMP = range(6)
_POD_FIELDS = 6


@njit(cache=True, nogil=True)
def _bilinear(field, gx, gy):
    ny, nx = field.shape
    gx = min(max(gx, 0.0), nx - 1.001)
    gy = min(max(gy, 0.0), ny - 1.001)
    i = int(gx)
    j = int(gy)
    fx = gx - i
    fy = gy - j
    return (
        (field[j, i] * (1.0 - fx) + field[j, i + 1] * fx) * (1.0 - fy)
        + (field[j + 1, i] * (1.0 - fx) + field[j + 1, i + 1] * fx) * fy
    )


@njit(cache=True, nogil=True)
def _bilinear_fluid(field, fluid, gx, gy, fallback):
    """Bilinear sample over fluid grid cells only; ``fallback`` inside the PDMS."""
    ny, nx = field.shape
    gx = min(max(gx, 0.0), nx - 1.001)
    gy = min(max(gy, 0.0), ny - 1.001)
    i = int(gx)
    j = int(gy)
    fx = gx - i
    fy = gy - j
    acc = 0.0
    wsum = 0.0
    for dj in range(2):
        for di in range(2):
            if fluid[j + dj, i + di]:
                w = (fx if di else 1.0 - fx) * (fy if dj else 1.0 - fy)
                acc += w * field[j + dj, i + di]
                wsum += w
    if wsum > 1e-6:
        return acc / wsum
    return fallback


@njit(cache=True, nogil=True)
def _area_centroid(px, py):
    a = 0.0
    cx = 0.0
    cy = 0.0
    n = px.shape[0]
    x0 = px[0]
    y0 = py[0]
    for k in range(n):
        m = k + 1 if k + 1 < n else 0
        ax = px[k] - x0
        ay = py[k] - y0
        bx = px[m] - x0
        by = py[m] - y0
        cr = ax * by - bx * ay
        a += cr
        cx += (ax + bx) * cr
        cy += (ay + by) * cr
    a *= 0.5
    if abs(a) < 1e-6:
        return 0.0, x0, y0
    return a, x0 + cx / (6.0 * a), y0 + cy / (6.0 * a)


@njit(cache=True, nogil=True)
def _respace(sx, sy, px, py, arc, pods, i):
    """Write contour ``s`` to ``p`` with evenly spaced nodes (cubic along the arc).

    The outline itself does not change. Pseudopods keep their place on the membrane.
    """
    m = sx.shape[0]
    arc[0] = 0.0
    for k in range(m):
        kp = k + 1 if k + 1 < m else 0
        arc[k + 1] = arc[k] + math.hypot(sx[kp] - sx[k], sy[kp] - sy[k])
    per = arc[m]
    seg = 0
    for k in range(m):
        want = per * k / m
        while seg < m - 1 and arc[seg + 1] < want:
            seg += 1
        t = (want - arc[seg]) / max(arc[seg + 1] - arc[seg], 1e-9)
        a = (seg - 1) % m
        c = (seg + 1) % m
        d = (seg + 2) % m
        w0 = t * (-0.5 + t * (1.0 - 0.5 * t))
        w1 = 1.0 + t * t * (-2.5 + 1.5 * t)
        w2 = t * (0.5 + t * (2.0 - 1.5 * t))
        w3 = t * t * (-0.5 + 0.5 * t)
        px[k] = w0 * sx[a] + w1 * sx[seg] + w2 * sx[c] + w3 * sx[d]
        py[k] = w0 * sy[a] + w1 * sy[seg] + w2 * sy[c] + w3 * sy[d]
    for s in range(pods.shape[1]):
        if pods[i, s, _POD_LIFE] > 0.0:
            u = pods[i, s, _POD_NODE] % m
            k = int(u)
            pods[i, s, _POD_NODE] = ((arc[k] + (u - k) * (arc[k + 1] - arc[k])) / per * m) % m


@njit(cache=True, nogil=True)
def _untangle(px, py):
    """Last resort: cut a loop off a contour that has crossed itself.

    The smaller loop is dropped, like the membrane fragments that migrating cells leave
    behind. Returns True if the contour was changed.
    """
    m = px.shape[0]
    turn = 0.0
    for k in range(m):
        a = (k + 1) % m
        b = (k + 2) % m
        ux = px[a] - px[k]
        uy = py[a] - py[k]
        vx = px[b] - px[a]
        vy = py[b] - py[a]
        turn += math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
    if abs(turn - 2.0 * math.pi) < 0.5:
        return False
    for i in range(m):
        i1 = (i + 1) % m
        for j in range(i + 2, m):
            j1 = (j + 1) % m
            if j1 == i:
                continue
            rx = px[i1] - px[i]
            ry = py[i1] - py[i]
            qx = px[j1] - px[j]
            qy = py[j1] - py[j]
            den = rx * qy - ry * qx
            if abs(den) < 1e-12:
                continue
            t = ((px[j] - px[i]) * qy - (py[j] - py[i]) * qx) / den
            u = ((px[j] - px[i]) * ry - (py[j] - py[i]) * rx) / den
            if t < 0.0 or t > 1.0 or u < 0.0 or u > 1.0:
                continue
            # Loop A holds nodes i+1..j, loop B the others: keep the one with more area
            area = 0.0
            for k in range(i + 1, j):
                area += (px[k] - px[i]) * (py[k + 1] - py[i]) - (px[k + 1] - px[i]) * (py[k] - py[i])
            total = 0.0
            for k in range(m):
                a = (k + 1) % m
                total += (px[k] - px[i]) * (py[a] - py[i]) - (px[a] - px[i]) * (py[k] - py[i])
            cx = px[i] + t * rx
            cy = py[i] + t * ry
            keep_a = area > total - area
            n = j - i if keep_a else m - (j - i)
            first = i + 1 if keep_a else j + 1
            lx = np.empty(n + 1)
            ly = np.empty(n + 1)
            lx[0] = cx
            ly[0] = cy
            for k in range(n):
                lx[k + 1] = px[(first + k) % m]
                ly[k + 1] = py[(first + k) % m]
            arc = np.zeros(n + 2)
            for k in range(n + 1):
                a = (k + 1) % (n + 1)
                arc[k + 1] = arc[k] + math.hypot(lx[a] - lx[k], ly[a] - ly[k])
            seg = 0
            for k in range(m):
                want = arc[n + 1] * k / m
                while seg < n and arc[seg + 1] < want:
                    seg += 1
                f = (want - arc[seg]) / max(arc[seg + 1] - arc[seg], 1e-9)
                a = (seg + 1) % (n + 1)
                px[k] = lx[seg] + f * (lx[a] - lx[seg])
                py[k] = ly[seg] + f * (ly[a] - ly[seg])
            return True
    return False


@njit(cache=True, nogil=True)
def _pod_envelope(age, life):
    """A pseudopod builds up its actin network, pushes, and fades: 0 -> 1 -> 0."""
    if age <= 0.0 or age >= life:
        return 0.0
    u = age / life
    up = min(1.0, u / 0.28)
    down = min(1.0, (1.0 - u) / 0.42)
    e = min(up, down)
    return e * e * (3.0 - 2.0 * e)


@njit(cache=True, nogil=True)
def _node_in_direction(px, py, cx, cy, dx, dy):
    best = 0
    bv = -1e18
    for k in range(px.shape[0]):
        v = (px[k] - cx) * dx + (py[k] - cy) * dy
        if v > bv:
            bv = v
            best = k
    return best


@njit(cache=True, nogil=True)
def _depth_inside(x, y, px, py, nx, ny):
    """Depth of a point below the membrane (negative outside) and the nearest node."""
    best = 1e18
    b = 0
    for k in range(px.shape[0]):
        e = (px[k] - x) ** 2 + (py[k] - y) ** 2
        if e < best:
            best = e
            b = k
    return (px[b] - x) * nx[b] + (py[b] - y) * ny[b], b


@njit(cache=True, nogil=True)
def _start_pod(
    i, pods, last_side, theta, pol_act, grad_x, grad_y, drive, wall_x, wall_y,
    px, py, cx, cy, radius, rng,
):
    """Choose place and strength of a new pseudopod, or give up if no slot is free."""
    slot = -1
    lead = -1
    lead_amp = 0.0
    for k in range(pods.shape[1]):
        if pods[i, k, _POD_LIFE] <= 0.0:
            if slot < 0:
                slot = k
        elif pods[i, k, _POD_AMP] > lead_amp:
            lead_amp = pods[i, k, _POD_AMP]
            lead = k
    if slot < 0:
        return

    if lead >= 0 and rng.random() < 0.55 + 0.27 * drive:
        # A cell that loses the gradient, also by reaching the saturated stream, gets less
        # persistent: more of its pseudopods then arise anew, away from the leading one.
        # Split: beside the leading pseudopod, usually on the other side than last time
        node = int(pods[i, lead, _POD_NODE]) % px.shape[0]
        base = math.atan2(py[node] - cy, px[node] - cx)
        spread = 0.80
    else:
        base = theta
        spread = 1.25 + 1.6 * (1.0 - pol_act)

    best_ang = base
    best_side = 1.0
    best_score = -1e18
    for c in range(4):
        side = -1.0 if c % 2 == 0 else 1.0
        ang = base + side * spread * (0.35 + 0.75 * rng.random())
        ux = math.cos(ang)
        uy = math.sin(ang)
        score = (0.12 + 0.28 * drive) * math.cos(ang - theta)                       # persistence
        score += 0.40 if side != last_side[i] else 0.0             # alternation
        score += 4.4 * drive * (ux * grad_x + uy * grad_y)         # receptor signal
        score += wall_x * ux + wall_y * uy                         # obstacles
        score += -0.75 * math.log(-math.log(rng.random() * 0.998 + 0.001))  # choice noise
        if score > best_score:
            best_score = score
            best_ang = ang
            best_side = side
    last_side[i] = best_side
    ux = math.cos(best_ang)
    uy = math.sin(best_ang)
    align = drive * (ux * grad_x + uy * grad_y)
    pods[i, slot, _POD_NODE] = _node_in_direction(px, py, cx, cy, ux, uy)
    pods[i, slot, _POD_AGE] = 0.0
    pods[i, slot, _POD_LIFE] = (3.6 + 4.6 * rng.random()) * (1.0 + 0.55 * align)
    pods[i, slot, _POD_SPEED] = (2.5 + 2.0 * rng.random()) * (0.35 + 0.65 * pol_act)
    pods[i, slot, _POD_WIDTH] = radius * (0.16 + 0.28 * rng.random())
    pods[i, slot, _POD_AMP] = 0.0


@njit(cache=True, nogil=True)
def _step_cells(
    n_sub, h, motility, chemo_gain, has_flow,
    nodes_x, nodes_y, ruffle, contact, pods, next_pod, last_side,
    centre, body_r, equiv_r, theta, polarity, activity, act_target, spread_area,
    kd, gain, pace, tail_grip,
    lobes, lobe_v, n_lobes, granules, gran_v,
    conc, vel_u, vel_v, fluid, grid_dx,
    wall_sdf, sdf_origin, sdf_per_px, x_lo, x_hi, n_cut, rng,
):
    """Advance all cells by ``n_sub`` sub-steps of ``h`` seconds."""
    n, m = nodes_x.shape
    n_pod = pods.shape[1]
    nrm_x = np.zeros((n, m))
    nrm_y = np.zeros((n, m))
    vn = np.zeros(m)
    push_w = np.zeros(m)
    pull_w = np.zeros(m)
    dvx = np.zeros((n, m))
    dvy = np.zeros((n, m))
    reach = np.zeros(n)
    arc = np.zeros(m + 1)
    tip_x = np.zeros(n_pod)
    tip_y = np.zeros(n_pod)
    sq_h = math.sqrt(h)
    t_ruf = 1.3
    ruf_keep = math.exp(-h / t_ruf)
    ruf_kick = math.sqrt(1.0 - ruf_keep * ruf_keep)

    for _ in range(n_sub):
        # ── Outward normals and reach of every cell ──
        for i in range(n):
            far = 0.0
            for k in range(m):
                kp = k + 1 if k + 1 < m else 0
                km = k - 1 if k > 0 else m - 1
                tx = nodes_x[i, kp] - nodes_x[i, km]
                ty = nodes_y[i, kp] - nodes_y[i, km]
                ln = math.sqrt(tx * tx + ty * ty) + 1e-9
                nrm_x[i, k] = ty / ln
                nrm_y[i, k] = -tx / ln
                dvx[i, k] = 0.0
                dvy[i, k] = 0.0
                contact[i, k] *= math.exp(-h / 0.6)
                r2 = (nodes_x[i, k] - centre[i, 0]) ** 2 + (nodes_y[i, k] - centre[i, 1]) ** 2
                if r2 > far:
                    far = r2
            reach[i] = math.sqrt(far)

        # ── Cell-cell contacts: membranes press on each other and give way ──
        gap0 = 0.55
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dx = centre[j, 0] - centre[i, 0]
                dy = centre[j, 1] - centre[i, 1]
                lim = reach[i] + reach[j] + 1.0
                d2 = dx * dx + dy * dy
                if d2 > lim * lim:
                    continue
                for k in range(m):
                    x = nodes_x[i, k]
                    y = nodes_y[i, k]
                    if (x - centre[j, 0]) ** 2 + (y - centre[j, 1]) ** 2 > (reach[j] + 1.0) ** 2:
                        continue
                    bd = 1e18
                    b = 0
                    for q in range(m):
                        e = (nodes_x[j, q] - x) ** 2 + (nodes_y[j, q] - y) ** 2
                        if e < bd:
                            bd = e
                            b = q
                    s = (x - nodes_x[j, b]) * nrm_x[j, b] + (y - nodes_y[j, b]) * nrm_y[j, b]
                    if s < gap0 and bd < 36.0:
                        f = min(3.2, 3.0 * (gap0 - s))
                        dvx[i, k] += f * nrm_x[j, b]
                        dvy[i, k] += f * nrm_y[j, b]
                        contact[i, k] = max(contact[i, k], min(1.0, 0.45 + 0.4 * (gap0 - s)))
                # Nuclei and packed cytoplasm: the stiff bodies cannot pass each other
                core = 1.04 * (body_r[i] + body_r[j])
                d = math.sqrt(d2) + 1e-6
                if d < core:
                    f = min(3.0, 2.6 * (core - d))
                    for k in range(m):
                        dvx[i, k] -= f * dx / d
                        dvy[i, k] -= f * dy / d

        for i in range(n):
            px = nodes_x[i]
            py = nodes_y[i]
            area, cx, cy = _area_centroid(px, py)
            r_eq = equiv_r[i]
            act = activity[i]

            # ── Rest and activity: cells pause, round up a little, and set off again ──
            if act_target[i] > 0.5:
                if rng.random() < h / 210.0:
                    act_target[i] = 0.10
            elif rng.random() < h / 42.0:
                act_target[i] = 0.75 + 0.25 * rng.random()
            act += (act_target[i] - act) * (1.0 - math.exp(-h * motility / 7.0))
            activity[i] = act

            # ── Receptor signal: difference in occupancy across the cell ──
            gx = 0.0
            gy = 0.0
            drive = 0.0
            if chemo_gain > 0.0:
                c0 = _bilinear_fluid(conc, fluid, cx / grid_dx - 0.5, cy / grid_dx - 0.5, 0.0)
                sp = 1.1 * r_eq
                ce = _bilinear_fluid(conc, fluid, (cx + sp) / grid_dx - 0.5, cy / grid_dx - 0.5, c0)
                cw = _bilinear_fluid(conc, fluid, (cx - sp) / grid_dx - 0.5, cy / grid_dx - 0.5, c0)
                cs = _bilinear_fluid(conc, fluid, cx / grid_dx - 0.5, (cy + sp) / grid_dx - 0.5, c0)
                cn = _bilinear_fluid(conc, fluid, cx / grid_dx - 0.5, (cy - sp) / grid_dx - 0.5, c0)
                occ = kd[i] / ((kd[i] + c0) * (kd[i] + c0))
                gx = occ * (ce - cw) / (2.0 * sp)
                gy = occ * (cs - cn) / (2.0 * sp)
                mag = math.sqrt(gx * gx + gy * gy)
                drive = math.tanh(chemo_gain * gain[i] * mag / 0.0022)
                if mag > 1e-9:
                    gx /= mag
                    gy /= mag

            # ── Walls and the ends of the observed chamber discourage new pseudopods ──
            sx = (cx - sdf_origin) * sdf_per_px
            sy = (cy - sdf_origin) * sdf_per_px
            d_wall = _bilinear(wall_sdf, sx, sy)
            e = 2.0 * sdf_per_px
            wx = _bilinear(wall_sdf, sx + e, sy) - _bilinear(wall_sdf, sx - e, sy)
            wy = _bilinear(wall_sdf, sx, sy + e) - _bilinear(wall_sdf, sx, sy - e)
            ln = math.sqrt(wx * wx + wy * wy) + 1e-9
            wall_k = 2.2 * max(0.0, 1.0 - max(0.0, d_wall - r_eq) / 11.0)
            wall_x = wall_k * wx / ln
            wall_y = wall_k * wy / ln
            if cx < x_lo:
                wall_x += min(5.0, 0.12 * (x_lo - cx))
            elif cx > x_hi:
                wall_x -= min(5.0, 0.20 * (cx - x_hi))

            # The stiff body cannot be pressed flat against the wall
            press = min(3.0, 3.0 * max(0.0, 1.02 * body_r[i] - d_wall))
            press_x = press * wx / ln
            press_y = press * wy / ln

            # ── Birth of pseudopods ──
            next_pod[i] -= h * motility
            if next_pod[i] <= 0.0:
                _start_pod(
                    i, pods, last_side, theta[i], act, gx, gy, drive, wall_x, wall_y,
                    px, py, cx, cy, r_eq, rng,
                )
                next_pod[i] = (0.9 + rng.exponential(1.3)) * pace[i] * (1.0 + 4.0 * (1.0 - act))

            # ── Local arc length and pseudopod push ──
            per = 0.0
            for k in range(m):
                kp = k + 1 if k + 1 < m else 0
                per += math.hypot(px[kp] - px[k], py[kp] - py[k])
                push_w[k] = 0.0
                vn[k] = 0.0
            ds = per / m

            ax = 0.0
            ay = 0.0
            strong = 0.0
            for s in range(n_pod):
                strong += pods[i, s, _POD_AMP]
            for s in range(n_pod):
                life = pods[i, s, _POD_LIFE]
                if life <= 0.0:
                    pods[i, s, _POD_AMP] = 0.0
                    continue
                node = int(pods[i, s, _POD_NODE]) % m
                frac = pods[i, s, _POD_NODE] - math.floor(pods[i, s, _POD_NODE])
                # Pseudopods compete for the same actin, and a blocked one gives up
                rivals = strong - pods[i, s, _POD_AMP]
                rate = 1.0 + (0.55 * rivals if pods[i, s, _POD_AGE] > 1.2 else 0.0)
                rate += 1.6 * contact[i, node]
                pods[i, s, _POD_AGE] += h * motility * rate
                amp = _pod_envelope(pods[i, s, _POD_AGE], life)
                pods[i, s, _POD_AMP] = amp
                if pods[i, s, _POD_AGE] >= life:
                    pods[i, s, _POD_LIFE] = 0.0
                    pods[i, s, _POD_AMP] = 0.0
                    continue
                sig = max(1.2, pods[i, s, _POD_WIDTH]) / ds
                half = int(3.2 * sig) + 1
                half = min(half, m // 2 - 1)
                for o in range(-half, half + 1):
                    k = (node + o) % m
                    g = amp * math.exp(-0.5 * ((o - frac) / sig) ** 2)
                    push_w[k] += g * (1.0 - 0.85 * contact[i, k])
                    vn[k] += motility * pods[i, s, _POD_SPEED] * g * (1.0 - 0.85 * contact[i, k])
                dx = px[node] - cx
                dy = py[node] - cy
                ln = math.sqrt(dx * dx + dy * dy) + 1e-9
                ax += amp * dx / ln
                ay += amp * dy / ln

            # ── Front-rear axis follows what the pseudopods have achieved ──
            qx = polarity[i, 0]
            qy = polarity[i, 1]
            k_pol = 1.0 - math.exp(-h * motility / 3.2)
            an = math.sqrt(ax * ax + ay * ay)
            if an > 1.0:
                ax /= an
                ay /= an
            qx += (ax - qx) * k_pol
            qy += (ay - qy) * k_pol
            polarity[i, 0] = qx
            polarity[i, 1] = qy
            q = math.sqrt(qx * qx + qy * qy)
            if q > 0.06:
                theta[i] = math.atan2(qy, qx)
            ux = math.cos(theta[i])
            uy = math.sin(theta[i])
            pol = min(1.0, q * 1.35)

            # ── Membrane speed along the normal ──
            tension = 0.65 + 0.75 * (1.0 - act)
            tail_grip[i] += (0.55 - tail_grip[i]) * h / 6.0 + 0.16 * sq_h * rng.normal(0.0, 1.0)
            tail_grip[i] = min(1.0, max(0.05, tail_grip[i]))
            uf = 0.0
            vf = 0.0
            if has_flow:
                uf = _bilinear_fluid(vel_u, fluid, cx / grid_dx - 0.5, cy / grid_dx - 0.5, 0.0)
                vf = _bilinear_fluid(vel_v, fluid, cx / grid_dx - 0.5, cy / grid_dx - 0.5, 0.0)
            gained = 0.0
            wsum = 0.0
            for k in range(m):
                kp = k + 1 if k + 1 < m else 0
                km = k - 1 if k > 0 else m - 1
                ruffle[i, k] = ruf_keep * ruffle[i, k] + ruf_kick * rng.normal(0.0, 1.0)
                # smooth white noise over ~5 nodes for a membrane that flutters, not fizzes
                rf = 0.0
                for o in range(-3, 4):
                    rf += ruffle[i, (k + o) % m]
                rf *= 0.378
                nx = nrm_x[i, k]
                ny = nrm_y[i, k]
                lapx = px[kp] + px[km] - 2.0 * px[k]
                lapy = py[kp] + py[km] - 2.0 * py[k]
                curv = (lapx * nx + lapy * ny) / (ds * ds)
                v = vn[k] + tension * curv
                # A process that no longer pushes is drawn in from its tip
                v += motility * 3.2 * min(0.0, curv + 0.22) * max(0.0, 1.0 - 2.0 * push_w[k])
                v += motility * (0.10 + 0.45 * min(1.0, push_w[k])) * rf
                # Shear of the medium: presses on the upstream face, draws out the lee side
                v += 0.0042 * (uf * nx + vf * ny)
                v += (dvx[i, k] + press_x) * nx + (dvy[i, k] + press_y) * ny
                xi = ((px[k] - cx) * ux + (py[k] - cy) * uy) / r_eq
                lat = (-(px[k] - cx) * uy + (py[k] - cy) * ux) / r_eq
                rear = 1.0 / (1.0 + math.exp(4.0 * (xi + 0.15)))
                # The middle of the rear lets go last: it is drawn out into the uropod
                grip = tail_grip[i] * pol * math.exp(-0.5 * (lat / 0.42) ** 2)
                far = math.sqrt((px[k] - cx) ** 2 + (py[k] - cy) ** 2) / r_eq
                w = 0.10 + pol * rear * (1.0 - 0.85 * grip) + 0.5 * (1.0 - pol)
                w += 1.3 * max(0.0, far - 1.15)
                w *= max(0.0, 1.0 - 1.3 * push_w[k])
                # A stretched tail is reeled in at its tip instead of growing longer
                v -= motility * 2.4 * max(0.0, -xi - 1.05) * max(0.0, -(nx * ux + ny * uy))
                # Opposite membranes of a thin process hold it open, so that it is never
                # pinched off, and two processes that meet do not grow into each other
                thin = 1e18
                cleft = 1e18
                for o in range(7, m - 6):
                    b = (k + o) % m
                    ex = px[b] - px[k]
                    ey = py[b] - py[k]
                    e = ex * ex + ey * ey
                    if e < 12.0 and nx * nrm_x[i, b] + ny * nrm_y[i, b] < 0.1:
                        if ex * nx + ey * ny < 0.0:
                            thin = min(thin, e)
                        else:
                            cleft = min(cleft, e)
                if thin < 12.0:
                    thin = math.sqrt(thin)
                    w *= min(1.0, max(0.0, (thin - 2.1) / 1.3))
                    if thin < 2.4:
                        v = max(v, 3.0 * (2.1 - thin))
                if cleft < 1.44:
                    v = min(v, -3.0 * (1.0 - math.sqrt(cleft)))
                pull_w[k] = w
                vn[k] = v
                gained += v * ds
                wsum += w * ds

            # Contraction returns the area the front gained; resting cells spread less
            spread = spread_area[i] * (0.76 + 0.24 * act)
            pull = (gained + (area - spread) / 2.2) / max(wsum, 1e-6)
            for k in range(m):
                w = pull_w[k] if pull > 0.0 else 1.0
                p = pull if pull > 0.0 else (gained + (area - spread) / 2.2) / per
                vn[k] -= min(4.0, p * w)

            # ── Move the membrane, keep it off the wall, keep nodes evenly spaced ──
            for k in range(m):
                v = min(4.5, max(-4.5, vn[k]))
                nx = nrm_x[i, k]
                ny = nrm_y[i, k]
                x = px[k] + h * v * nx
                y = py[k] + h * v * ny
                sx = (x - sdf_origin) * sdf_per_px
                sy = (y - sdf_origin) * sdf_per_px
                d = _bilinear(wall_sdf, sx, sy)
                if d < WALL_GAP:
                    e = sdf_per_px
                    wx = _bilinear(wall_sdf, sx + e, sy) - _bilinear(wall_sdf, sx - e, sy)
                    wy = _bilinear(wall_sdf, sx, sy + e) - _bilinear(wall_sdf, sx, sy - e)
                    ln = math.sqrt(wx * wx + wy * wy) + 1e-9
                    f = min(WALL_GAP - d, 8.0 * h)
                    x += f * wx / ln
                    y += f * wy / ln
                    contact[i, k] = 1.0
                dvx[i, k] = x
                dvy[i, k] = y
            _respace(dvx[i], dvy[i], px, py, arc, pods, i)

            for s in range(n_pod):
                node = int(pods[i, s, _POD_NODE]) % m
                tip_x[s] = px[node]
                tip_y[s] = py[node]
            if _untangle(px, py):
                n_cut[0] += 1
                for s in range(n_pod):
                    _, node = _depth_inside(tip_x[s], tip_y[s], px, py, nrm_x[i], nrm_y[i])
                    pods[i, s, _POD_NODE] = node
            _, nx_c, ny_c = _area_centroid(px, py)
            vcx = nx_c - cx
            vcy = ny_c - cy
            centre[i, 0] = nx_c
            centre[i, 1] = ny_c

            # ── Nucleus: a chain of lobes that is dragged along behind the front ──
            nl = int(n_lobes[i])
            sep = 0.47 * r_eq
            k_keep = math.exp(-h / 1.8)
            for a in range(nl):
                along = -0.20 * pol * r_eq
                fx = 0.55 * (nx_c + along * ux - lobes[i, a, 0])
                fy = 0.55 * (ny_c + along * uy - lobes[i, a, 1])
                for b in range(nl):
                    if a == b:
                        continue
                    dx = lobes[i, a, 0] - lobes[i, b, 0]
                    dy = lobes[i, a, 1] - lobes[i, b, 1]
                    d = math.sqrt(dx * dx + dy * dy) + 1e-6
                    if abs(a - b) == 1:
                        f = 2.6 * (sep - d)
                    else:
                        f = 1.8 * max(0.0, 1.45 * sep - d)
                    fx += f * dx / d
                    fy += f * dy / d
                s, b = _depth_inside(lobes[i, a, 0], lobes[i, a, 1], px, py, nrm_x[i], nrm_y[i])
                f = 5.0 * max(0.0, 0.31 * r_eq - s)
                fx -= f * nrm_x[i, b]
                fy -= f * nrm_y[i, b]
                for c in range(2):
                    lobe_v[i, a, c] = k_keep * lobe_v[i, a, c] + math.sqrt(1.0 - k_keep ** 2) * (
                        0.34 * motility * rng.normal(0.0, 1.0))
                fx += lobe_v[i, a, 0]
                fy += lobe_v[i, a, 1]
                f = h * min(1.0, 3.5 / (math.sqrt(fx * fx + fy * fy) + 1e-6))
                lobes[i, a, 0] += 0.75 * vcx + f * fx
                lobes[i, a, 1] += 0.75 * vcy + f * fy

            # ── Granules: Brownian, carried by the streaming endoplasm, kept out of the
            #    clear hyaline rim and of the nucleus ──
            g_keep = math.exp(-h / 0.7)
            g_kick = math.sqrt(1.0 - g_keep * g_keep)
            for g in range(granules.shape[1]):
                s, b = _depth_inside(granules[i, g, 0], granules[i, g, 1], px, py, nrm_x[i], nrm_y[i])
                f = 6.0 * max(0.0, 1.5 - s)
                fx = -f * nrm_x[i, b]
                fy = -f * nrm_y[i, b]
                for a in range(nl):
                    dx = granules[i, g, 0] - lobes[i, a, 0]
                    dy = granules[i, g, 1] - lobes[i, a, 1]
                    d = math.sqrt(dx * dx + dy * dy) + 1e-6
                    lim = 0.27 * r_eq
                    if d < lim:
                        fx += 4.0 * (lim - d) * dx / d
                        fy += 4.0 * (lim - d) * dy / d
                for c in range(3):
                    gran_v[i, g, c] = g_keep * gran_v[i, g, c] + g_kick * rng.normal(0.0, 1.0)
                xi = ((granules[i, g, 0] - nx_c) * ux + (granules[i, g, 1] - ny_c) * uy) / r_eq
                stream = 1.0 + 0.4 * xi
                fx += 0.035 * (nx_c - granules[i, g, 0])
                fy += 0.035 * (ny_c - granules[i, g, 1])
                fx += 0.85 * motility * gran_v[i, g, 0]
                fy += 0.85 * motility * gran_v[i, g, 1]
                f = h * min(1.0, 4.5 / (math.sqrt(fx * fx + fy * fy) + 1e-6))
                granules[i, g, 0] += stream * vcx + f * fx
                granules[i, g, 1] += stream * vcy + f * fy
                granules[i, g, 2] += h * (0.6 * gran_v[i, g, 2] - 0.35 * granules[i, g, 2])


@njit(cache=True, nogil=True)
def _push_profile(pods, px, py):
    m = px.shape[0]
    out = np.zeros(m)
    per = 0.0
    for k in range(m):
        a = (k + 1) % m
        per += math.hypot(px[a] - px[k], py[a] - py[k])
    for s in range(pods.shape[0]):
        if pods[s, _POD_AMP] <= 0.0:
            continue
        sig = max(1.2, pods[s, _POD_WIDTH]) * m / per
        for k in range(m):
            off = (k - pods[s, _POD_NODE] + 0.5 * m) % m - 0.5 * m
            out[k] = min(1.0, out[k] + pods[s, _POD_AMP] * math.exp(-0.5 * (off / sig) ** 2))
    return out


class AmoeboidCells:
    """State of all crawling cells. Every imaging channel reads from this one state."""

    def __init__(self, n_cells, rng, geometry, wall_sdf, sdf_origin, sdf_per_px):
        self.n = int(n_cells)
        self.geometry = geometry
        self._wall = (wall_sdf.astype(np.float64), float(sdf_origin), float(sdf_per_px))
        n = self.n
        # Radius of the stiff cell body, and of a disc with the spread area of the cell.
        # A few cells are clearly larger or smaller than the rest.
        self.body_radius = np.clip(rng.lognormal(math.log(7.0), 0.13, n), 5.3, 9.3)
        self.equiv_radius = self.body_radius * rng.uniform(1.17, 1.27, n)
        self.spread_area = np.pi * self.equiv_radius**2
        self.volume_height = rng.uniform(4.6, 6.4, n) * (self.equiv_radius / 8.5)
        self.kd = rng.uniform(0.04, 0.14, n)
        self.gain = rng.lognormal(0.0, 0.35, n)
        self.pace = rng.uniform(0.75, 1.45, n)
        self.act_target = np.where(rng.random(n) < 0.15, 0.10, rng.uniform(0.75, 1.0, n))
        self.activity = self.act_target.copy()
        self.theta = rng.uniform(-np.pi, np.pi, n)
        self.polarity = np.stack([np.cos(self.theta), np.sin(self.theta)], 1) * (
            0.5 * self.activity[:, None])
        self.last_side = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        self.next_pod = rng.uniform(0.0, 2.0, n)
        self.tail_grip = rng.uniform(0.2, 0.9, n)
        self.pods = np.zeros((n, N_PODS, _POD_FIELDS))
        self.contact = np.zeros((n, N_NODES))
        self.ruffle = rng.standard_normal((n, N_NODES))
        self.nuc_brightness = rng.lognormal(0.0, 0.16, n)
        self.n_lobes = rng.choice([2, 3, 3, 3, 4], n).astype(np.int64)
        self.lobe_size = rng.uniform(0.22, 0.35, (n, MAX_LOBES)) * self.equiv_radius[:, None]
        self.granule_size = rng.lognormal(math.log(0.27), 0.38, (n, N_GRANULES)).clip(0.14, 0.62)
        self.granule_phase = np.where(
            rng.random((n, N_GRANULES)) < 0.75, 1.0, -0.6) * rng.uniform(0.4, 1.2, (n, N_GRANULES))
        self.n_cut = np.zeros(1, dtype=np.int64)   # contours repaired (should stay rare)
        self.alive = np.ones(n, dtype=np.bool_)

        self.centre = self._scatter(rng)
        ang = np.linspace(0.0, 2.0 * np.pi, N_NODES, endpoint=False)
        r = self.equiv_radius[:, None] * 0.93
        self.nodes_x = self.centre[:, :1] + r * np.cos(ang)
        self.nodes_y = self.centre[:, 1:] + r * np.sin(ang)
        self.lobes = self.centre[:, None, :] + rng.normal(0.0, 1.2, (n, MAX_LOBES, 2))
        self.lobe_v = np.zeros((n, MAX_LOBES, 2))
        rad = np.sqrt(rng.random((n, N_GRANULES))) * 0.75 * self.equiv_radius[:, None]
        a = rng.uniform(0.0, 2.0 * np.pi, (n, N_GRANULES))
        self.granules = np.stack([
            self.centre[:, :1] + rad * np.cos(a),
            self.centre[:, 1:] + rad * np.sin(a),
            rng.normal(0.0, 0.6, (n, N_GRANULES)),
        ], -1)
        self.granule_v = np.zeros((n, N_GRANULES, 3))

    def _scatter(self, rng):
        """Cells settle at random, but not on top of each other; a few land as pairs."""
        g = self.geometry
        pos = np.zeros((self.n, 2))
        for i in range(self.n):
            best, best_clear = None, -1e9
            for _ in range(160):
                x = rng.uniform(g.chamber_x_min - 14.0, g.world_size - 6.0)
                y = rng.uniform(g.y_top + 11.0, g.y_bot - 11.0)
                if g.sdf_scalar(x, y) < self.equiv_radius[i] + 2.5:
                    continue
                clear = 1e9
                if i:
                    d = np.hypot(pos[:i, 0] - x, pos[:i, 1] - y)
                    clear = float(np.min(d - 1.02 * (self.equiv_radius[:i] + self.equiv_radius[i])))
                if clear > best_clear:
                    best, best_clear = (x, y), clear
                if clear >= 0.0:
                    break
            pos[i] = best if best is not None else (g.chamber_x_min + 40.0, g.cy)
        return pos

    def step(self, dt, rng, *, motility, chemo_gain, conc, u, v, fluid, grid_dx, has_flow):
        n_sub = max(1, int(math.ceil(dt / SUBSTEP_S - 1e-9)))
        wall, origin, per_px = self._wall
        g = self.geometry
        _step_cells(
            n_sub, dt / n_sub, motility, chemo_gain, has_flow,
            self.nodes_x, self.nodes_y, self.ruffle, self.contact, self.pods,
            self.next_pod, self.last_side, self.centre, self.body_radius,
            self.equiv_radius, self.theta, self.polarity, self.activity,
            self.act_target, self.spread_area, self.kd, self.gain, self.pace,
            self.tail_grip, self.lobes, self.lobe_v, self.n_lobes, self.granules,
            self.granule_v, conc, u, v, fluid, grid_dx, wall, origin, per_px,
            g.x_nose + 16.0, float(g.world_size) - 4.0, self.n_cut, rng,
        )

    def areas(self):
        x, y = self.nodes_x, self.nodes_y
        return 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, axis=1))

    def heights(self):
        """Peak height: the volume is conserved, so a cell that spreads gets thinner."""
        return self.volume_height * self.spread_area / np.maximum(self.areas(), 1.0)

    def push_profile(self, i):
        """0..1 per membrane node: how hard the actin network pushes there."""
        return _push_profile(self.pods[i], self.nodes_x[i], self.nodes_y[i])
