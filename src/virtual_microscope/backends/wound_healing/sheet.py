"""Mechanics of an epithelial sheet with a living free edge.

The sheet is described by two coupled objects:

* **Cell bodies** are soft particles ``(x, y, r)`` held together by cadherin-like
  adhesion.  They crawl only as far as something grips the substrate: a cell with a
  lamellipodium is pulled towards it, its followers are dragged along through their
  junctions and gradually polarise in the direction in which their neighbours move.
* **The covered area** is a level set ``phi`` on a grid fixed to the substrate: the
  signed distance to the free edge (> 0 below cells, < 0 on bare plastic).  Every edge
  cell pushes this front outwards up to the reach of its lamellipodium.  The local
  activity fluctuates, so the edge protrudes and retracts; line tension (an actin
  cable) smooths it and closes small holes like a purse string.  The front does not
  move because a body moves, it stays where it adheres.

Two fronts that meet simply merge.  The junction between them then matures slowly
(``mature``), and the thin zone thickens at a limited rate, so nothing jumps.

The tissue continues ``pad`` px beyond the imaged world.  Cells flow in from there as
the sheet advances; that reservoir is refilled only where no camera can see it.

Lengths are world pixels (1 um), times are simulation steps.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import (
    CONTACT,
    N_DIR,
    N_GRAN,
    N_NUCL,
    _diffuse,
    _neighbour_pairs,
    cell_extents,
)

GRID = 2.0            # node spacing of the level set
FAR = 60.0            # cap of the signed distance
R_REF = 21.5          # cell radius to which the lengths below refer

# Cell mechanics (rates per step)
STIFF = 0.13          # relaxation of overlap between neighbours
COHESION = 0.75       # strength of cadherin contacts relative to repulsion
CRAWL = 1.05          # speed of a fully polarised edge cell at the default migration speed ...
EDGE_PULL, LEADER_PULL = 0.55, 2.8      # ... of ordinary edge cells and of leaders
TRAIN_PULL = 1.9     # crawling of the cells that follow a leader in single file
FOLLOW = 0.62         # crawling of followers relative to edge cells
ADHESION_TAU = 4.0    # steps in which traction builds up or is let go as focal adhesions turn over
TOP_SPEED = 2.4       # px/step a body approaches however hard it is pulled (force-velocity relation)
POL_TAU = 7.0         # steps in which a follower aligns with its neighbours' motion
CENTRING = 0.035      # pull of the body towards the middle of its territory (per step)
ROAM_SD, ROAM_TAU = 0.05, 30.0   # weak persistent motility of every cell

# Free edge
LAM_EDGE = 9.0        # reach of an ordinary lamellipodium beyond the cell body ...
LAM_LEADER = 32.0     # ... and that of a leader cell
LAM_TAU = 9.0
BLEND = 8.0           # overlap of neighbouring lamellipodia
EDGE_GAIN = 0.25      # approach of the edge to its momentary reach
V_PROTRUDE, V_RETRACT = 1.7, 1.2
ACTIVITY = 1.9        # protrusion-retraction fluctuations relative to the reach
CABLE = 1.8           # line tension
CABLE_CONCAVE = 10.0   # purse string: stronger where the edge is concave
RING_CELLS = 22.0     # wounds smaller than this many cells are closed by a joint contractile ring ...
RING_LAM, RING_PULL, RING_CABLE = 6.0, 0.55, 0.6      # ... which adds to reach, crawling and line tension
FILO_RATE = 0.035     # filopodia started per step by a spread edge cell
FILO_GROW, FILO_LIFE = 3.0, 13.0   # steps to extend; steps until it has shrunk back
BAY_GRIP = 22.0       # px; bays between two cells are held by both and do not retract

# Response to wounding
TORN, TEAR = 6.0, 4.0   # smoothing and unevenness of a torn edge
SHOCK_TAU = 7.0       # recoil and lag before spreading starts
RECOIL = 0.34         # contraction of a wounded edge cell / radius
SPREAD_TAU = 13.0     # flattening of edge cells
SPREAD_AREA = 0.13    # gain in radius of a spread edge cell ...
LEADER_AREA = 0.27    # ... and the extra gain of a leader
LEADER_GAP = 165.0    # minimum distance between leader cells of the same front
LEADER_ROOM = 30.0    # bare substrate ahead that a leader needs; small holes close as purse strings
LEADER_RATE = 0.10
LEADER_TAU = 6.0
LOOSE = 0.85          # loss of cohesion of a leader with the cells beside it
TRAIN = (2, 4)        # cells that a leader takes along
THIN_TAU = 40.0       # cells that were stretched regain their height
FOLD_TAU = 16.0       # folded stretches of a torn edge unfold
JUNCTION_TAU, JUNCTION_LOSS = 20.0, 5.0   # growth / disassembly of E-cadherin contacts

# Cell cycle: one timer runs through rounding, metaphase, separation and respreading
DIVISION_RATE = 1.0 / 1700.0      # of cells that have room; crowding (overlap / radius) stops it
ROOMY, CRAMPED = 0.10, 0.55
GROW_IN = 12.0        # steps in which a cell added to the reservoir reaches its full size
REGROW = 4.0          # cells that were stretched divide more often
M_ROUND, M_SPLIT, M_APART, M_FLAT = 13.0, 23.0, 36.0, 62.0
ROUND_R = 0.60        # radius of a mitotic cell relative to the spread cell
GROWTH_DUR = 90.0
EXTRUDE_RATE, EXTRUDE_DUR = 1.0 / 900.0, 55.0   # removal of squeezed cells from a crowded layer
CROWDED = 1.0         # relative overlap above which cells are extruded

# Fluctuations: (standard deviation, correlation time)
SHAPE_SD = np.repeat([0.105, 0.050, 0.028, 0.018], 2)   # outline harmonics 2..5
SHAPE_TAU = np.repeat([75.0, 50.0, 35.0, 25.0], 2)
NUC_SD = np.repeat([0.045, 0.030, 0.016, 0.009], 2)
SPIN_SD, SPIN_TAU = 0.006, 25.0
DRIFT_SD, DRIFT_TAU = 0.05, 60.0


def smooth(x):
    """C2-continuous step from 0 to 1."""
    u = np.clip(x, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


class DriftingNoise:
    """Periodic unit-variance noise maps that renew themselves continuously in place."""

    PERIOD = 512

    def __init__(self, sigmas, tau: float, seed: int):
        self.tau = float(tau)
        self.rng = np.random.default_rng(int(seed) * 6007 + 91)
        n = self.PERIOD
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        shape_rng = np.random.default_rng(20260711)
        self.base = []
        for sig in sigmas:
            f = np.fft.fft2(shape_rng.standard_normal((n, n))) * np.exp(-2.0 * (np.pi * sig) ** 2 * k2)
            t = np.real(np.fft.ifft2(f))
            self.base.append(((t - t.mean()) / t.std()).astype(np.float32))
        self.now = [np.roll(b, tuple(self.rng.integers(0, n, 2)), (0, 1)) for b in self.base]

    def step(self, dt: float) -> None:
        a = math.exp(-dt / self.tau)
        for i, base in enumerate(self.base):
            dy, dx = self.rng.integers(0, self.PERIOD, 2)
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            self.now[i] = cv2.addWeighted(
                self.now[i], a, np.roll(base, (int(dy), int(dx)), (0, 1)), sign * math.sqrt(1.0 - a * a), 0.0)

    def sample(self, k: int, x, y) -> np.ndarray:
        """Map ``k`` at the given positions."""
        n = self.PERIOD
        return self.now[k][np.floor(y).astype(int) % n, np.floor(x).astype(int) % n]

    def view(self, ox: float, oy: float, scale: float, h: int, w: int) -> list[np.ndarray]:
        """The maps resampled on an ``h x w`` viewport; they are fixed to the substrate."""
        n = self.PERIOD
        i0, j0 = math.floor(ox) - 1, math.floor(oy) - 1
        cols, rows = (np.arange(a, a + int(math.ceil(b / scale)) + 4) % n for a, b in ((i0, w), (j0, h)))
        m = np.array([[1.0 / scale, 0.0, ox - i0 + 0.5 / scale - 0.5], [0.0, 1.0 / scale, oy - j0 + 0.5 / scale - 0.5]])
        return [cv2.warpAffine(t[rows][:, cols], m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE) for t in self.now]


# ── Kernels ──────────────────────────────────────────────────────────────────

@njit(cache=True)
def _bin(x, y, x0, y0, size, nbx, nby):
    head = np.full(nbx * nby, -1, np.int64)
    link = np.empty(x.shape[0], np.int64)
    for a in range(x.shape[0]):
        i = min(max(int((x[a] - x0) / size), 0), nbx - 1)
        j = min(max(int((y[a] - y0) / size), 0), nby - 1)
        link[a] = head[j * nbx + i]
        head[j * nbx + i] = a
    return head, link


@njit(cache=True)
def grip(phi, box, x0, y0, h, x, y, r, width):
    """Traction vector and free-edge length of every cell.

    Each covered node near the edge belongs to the cell whose border is closest.  Only
    area beyond the cell body pulls: that is the lamellipodium.
    """
    n = x.shape[0]
    tx = np.zeros(n)
    ty = np.zeros(n)
    arc = np.zeros(n)
    size = 1.6 * r.max() + 34.0
    nbx = int((phi.shape[1] * h) / size) + 1
    nby = int((phi.shape[0] * h) / size) + 1
    head, link = _bin(x, y, x0, y0, size, nbx, nby)
    for j in range(box[2], box[3]):
        yy = y0 + j * h
        bj = min(int((yy - y0) / size), nby - 1)
        for i in range(box[0], box[1]):
            p = phi[j, i]
            if p <= 0.0 or p >= width:
                continue
            xx = x0 + i * h
            bi = min(int((xx - x0) / size), nbx - 1)
            best = 1e9
            who = -1
            dist = 0.0
            for jj in range(max(bj - 1, 0), min(bj + 2, nby)):
                for ii in range(max(bi - 1, 0), min(bi + 2, nbx)):
                    a = head[jj * nbx + ii]
                    while a >= 0:
                        d = math.sqrt((xx - x[a]) ** 2 + (yy - y[a]) ** 2)
                        if d - r[a] < best:
                            best = d - r[a]
                            who = a
                            dist = d
                        a = link[a]
            if who < 0:
                continue
            if p < 2.0 * h:
                arc[who] += 0.5 * h
            if best > -0.06 * r[who]:
                q = h * h / (dist + 1e-6)
                tx[who] += q * (xx - x[who])
                ty[who] += q * (yy - y[who])
    return tx, ty, arc


@njit(cache=True)
def crawl(x, y, r, vx, vy, polx, poly, actx, acty, follow, sister, apart, ahead, loose, top, dt, n_sub, crowd):
    """Overdamped motion of the cell bodies, in place.

    ``actx, acty`` is the traction of each cell on the substrate.  A body gives way to
    the total force ever less as it nears the speed ``top`` (0: no limit).  Followers crawl along
    their polarity, which relaxes towards the mean velocity of the neighbours: a cell that
    is tugged at by the cell in front starts to walk after it.  ``loose`` cells have weak
    junctions except with the cell ``ahead`` of them in a finger.
    """
    n = x.shape[0]
    ia = np.empty(24 * n + 16, np.int64)
    ib = np.empty(24 * n + 16, np.int64)
    npair = _neighbour_pairs(x, y, r, np.arange(n), ia, ib)
    fx = np.empty(n)
    fy = np.empty(n)
    ax = np.empty(n)
    ay = np.empty(n)
    cnt = np.empty(n)
    sdt = dt / n_sub
    turn = 1.0 - math.exp(-sdt / POL_TAU)
    mix = 1.0 - math.exp(-sdt / 1.5)
    for _ in range(n_sub):
        fx[:] = 0.0
        fy[:] = 0.0
        ax[:] = 0.0
        ay[:] = 0.0
        cnt[:] = 0.0
        crowd[:] = 0.0
        for k in range(npair):
            a = ia[k]
            b = ib[k]
            dx = x[b] - x[a]
            dy = y[b] - y[a]
            d = math.sqrt(dx * dx + dy * dy) + 1e-6
            rest = CONTACT * (r[a] + r[b])
            if sister[a] == b:
                rest *= apart[a]
            if d < rest:
                f = rest - d
                crowd[a] += f
                crowd[b] += f
            else:
                s = (d - rest) / (0.6 * rest + 1e-6)
                if s >= 1.0:
                    continue
                f = -COHESION * (d - rest) * (1.0 - s)
                if ahead[a] != b and ahead[b] != a:
                    f *= 1.0 - max(loose[a], loose[b])
            fx[a] -= dx / d * f
            fy[a] -= dy / d * f
            fx[b] += dx / d * f
            fy[b] += dy / d * f
            ax[a] += vx[b]
            ay[a] += vy[b]
            ax[b] += vx[a]
            ay[b] += vy[a]
            cnt[a] += 1.0
            cnt[b] += 1.0
        for a in range(n):
            if follow > 1e-6 and cnt[a] > 0.0:
                gx = ax[a] / (cnt[a] * follow)
                gy = ay[a] / (cnt[a] * follow)
                g = math.sqrt(gx * gx + gy * gy)
                if g > 1.0:
                    gx /= g
                    gy /= g
            else:
                gx = 0.0
                gy = 0.0
            polx[a] += turn * (gx - polx[a])
            poly[a] += turn * (gy - poly[a])
            ux = STIFF * fx[a] + actx[a] + FOLLOW * follow * polx[a]
            uy = STIFF * fy[a] + acty[a] + FOLLOW * follow * poly[a]
            if top > 0.0:
                g = (ux * ux + uy * uy) / (top * top)
                g = 1.0 / math.sqrt(math.sqrt(1.0 + g * g))
                ux *= g
                uy *= g
            vx[a] += mix * (ux - vx[a])
            vy[a] += mix * (uy - vy[a])
            x[a] += sdt * ux
            y[a] += sdt * uy


@njit(cache=True)
def push_front(phi, box, x0, y0, h, x, y, reach, lam, vp, noise, activity, tension, dt, n_sub):
    """Move the free edge by protrusion, retraction and line tension, in place."""
    n = x.shape[0]
    size = reach.max() + 22.0
    nbx = int((phi.shape[1] * h) / size) + 1
    nby = int((phi.shape[0] * h) / size) + 1
    head, link = _bin(x, y, x0, y0, size, nbx, nby)
    band = 3.2 * h
    i0, i1, j0, j1 = max(box[0], 1), min(box[1], phi.shape[1] - 1), max(box[2], 1), min(box[3], phi.shape[0] - 1)
    per = noise.shape[0]
    sdt = dt / n_sub
    # Only nodes that the edge can reach within ``dt`` take part
    active = np.empty(((j1 - j0) * (i1 - i0), 2), np.int64)
    m = 0
    for j in range(j0, j1):
        for i in range(i0, i1):
            if abs(phi[j, i]) <= band + 2.0 * dt + 2.0:
                active[m, 0] = j
                active[m, 1] = i
                m += 1
    vel = np.zeros(m, np.float32)
    new = np.empty(m, np.float32)
    # Protrusive drive: evaluated once, it varies slowly compared with the edge motion
    for q in range(m):
        j, i = active[q]
        yy = y0 + j * h
        bj = min(int((yy - y0) / size), nby - 1)
        xx = x0 + i * h
        bi = min(int((xx - x0) / size), nbx - 1)
        acc = 0.0
        la = 0.0
        va = 0.0
        for jj in range(max(bj - 1, 0), min(bj + 2, nby)):
            for ii in range(max(bi - 1, 0), min(bi + 2, nbx)):
                a = head[jj * nbx + ii]
                while a >= 0:
                    c = reach[a] - math.sqrt((xx - x[a]) ** 2 + (yy - y[a]) ** 2)
                    if c > -30.0:
                        e = math.exp(c / BLEND)
                        acc += e
                        la += e * lam[a]
                        va += e * vp[a]
                    a = link[a]
        if acc < 1e-4:
            vel[q] = -V_RETRACT
            continue
        u = noise[int(math.floor(yy)) % per, int(math.floor(xx)) % per]
        psi = BLEND * math.log(acc) + activity * la / acc * u
        vel[q] = min(max(EDGE_GAIN * psi, -V_RETRACT), va / acc)
    for _ in range(n_sub):
        for q in range(m):
            j, i = active[q]
            c = phi[j, i]
            new[q] = c
            if abs(c) > band:
                continue
            l, rr, u, d = phi[j, i - 1], phi[j, i + 1], phi[j - 1, i], phi[j + 1, i]
            f = vel[q]
            gx = 0.5 * (rr - l)
            gy = 0.5 * (d - u)
            g2 = gx * gx + gy * gy
            k = 0.0                 # curvature of the edge, > 0 where it is concave
            if g2 > 1e-3:
                gxy = 0.25 * (phi[j + 1, i + 1] - phi[j + 1, i - 1] - phi[j - 1, i + 1] + phi[j - 1, i - 1])
                k = ((rr - 2.0 * c + l) * gy * gy - 2.0 * gx * gy * gxy + (d - 2.0 * c + u) * gx * gx) / (g2 * h * h)
                k = min(max(k, -0.4), 0.4)
            if f < 0.0 and k > 0.0:
                f *= max(0.0, 1.0 - BAY_GRIP * k)
            xm, xp, ym, yp = c - l, rr - c, c - u, d - c
            if f > 0.0:
                g = max(min(xm, 0.0) ** 2, max(xp, 0.0) ** 2) + max(min(ym, 0.0) ** 2, max(yp, 0.0) ** 2)
            else:
                g = max(max(xm, 0.0) ** 2, min(xp, 0.0) ** 2) + max(max(ym, 0.0) ** 2, min(yp, 0.0) ** 2)
            out = c + sdt * f * math.sqrt(g) / h
            out += sdt * tension * (CABLE_CONCAVE if k > 0.0 else CABLE) * k
            new[q] = out
        for q in range(m):
            phi[active[q, 0], active[q, 1]] = new[q]


@njit(cache=True)
def redistance(phi, box, h):
    """Restore the signed distance inside ``box`` by fast sweeping; the edge itself stays put."""
    i0, i1, j0, j1 = box[0], box[1], box[2], box[3]
    nx, ny = i1 - i0, j1 - j0
    d = np.full((ny, nx), 1e6)
    fixed = np.zeros((ny, nx), np.bool_)
    for j in range(ny):
        for i in range(nx):
            c = phi[j0 + j, i0 + i]
            ex = 1e6
            ey = 1e6
            for q in range(4):
                di = (1, -1, 0, 0)[q]
                dj = (0, 0, 1, -1)[q]
                a, b = i0 + i + di, j0 + j + dj
                if a < 0 or b < 0 or a >= phi.shape[1] or b >= phi.shape[0]:
                    continue
                o = phi[b, a]
                if (o > 0.0) != (c > 0.0):
                    t = h * abs(c) / (abs(c) + abs(o) + 1e-9)
                    if di != 0:
                        ex = min(ex, t)
                    else:
                        ey = min(ey, t)
            if ex < 1e5 or ey < 1e5:
                ex = max(ex, 1e-6)
                ey = max(ey, 1e-6)
                d[j, i] = 1.0 / math.sqrt(1.0 / (ex * ex) + 1.0 / (ey * ey))
                fixed[j, i] = True
    change = 0.0
    for s in range(8):
        if s % 4 == 0:
            if s and change < 0.05:
                break
            change = 0.0
        for jj in range(ny):
            j = jj if s % 4 < 2 else ny - 1 - jj
            for ii in range(nx):
                i = ii if s % 2 == 0 else nx - 1 - ii
                if fixed[j, i]:
                    continue
                a = min(d[j, i - 1] if i > 0 else 1e6, d[j, i + 1] if i < nx - 1 else 1e6)
                b = min(d[j - 1, i] if j > 0 else 1e6, d[j + 1, i] if j < ny - 1 else 1e6)
                m = min(a, b)
                if m >= FAR:
                    continue
                if abs(a - b) >= h:
                    t = m + h
                else:
                    t = 0.5 * (a + b + math.sqrt(2.0 * h * h - (a - b) ** 2))
                if t < d[j, i]:
                    change = max(change, min(d[j, i], FAR) - t)
                    d[j, i] = t
    for j in range(ny):
        for i in range(nx):
            v = min(d[j, i], FAR)
            phi[j0 + j, i0 + i] = v if phi[j0 + j, i0 + i] > 0.0 else -v


@njit(cache=True)
def ripen(phi, mature, up, down):
    """Junctions grow where cells are in contact (well behind the edge) and dissolve at the edge."""
    for j in range(phi.shape[0]):
        for i in range(phi.shape[1]):
            p = phi[j, i]
            m = mature[j, i]
            if p <= 0.0:
                mature[j, i] = 0.0
            elif p < 19.0 or m < 1.0:
                goal = min(max((p - 5.0) / 14.0, 0.0), 1.0)
                mature[j, i] = m + (goal - m) * (up if goal > m else down)


@njit(cache=True)
def _territory(x0, y0, h, ny, nx, x, y, r, dead):
    """Signed distance of every node to the border between dead and surviving cells."""
    out = np.empty((ny, nx), np.float32)
    for j in range(ny):
        for i in range(nx):
            a = 1e6
            b = 1e6
            for k in range(x.shape[0]):
                d = math.sqrt((x0 + i * h - x[k]) ** 2 + (y0 + j * h - y[k]) ** 2) - r[k]
                if dead[k]:
                    a = min(a, d)
                else:
                    b = min(b, d)
            out[j, i] = min(max(0.5 * (a - b), -FAR), FAR)
    return out


@njit(cache=True)
def clip_to_front(ext, px, py, phi, x0, y0, h):
    """Shorten outline radii ``ext[cell, direction]`` that run past the free edge."""
    for m in range(ext.shape[0]):
        for k in range(ext.shape[1]):
            th = 2.0 * math.pi * k / ext.shape[1]
            c, s = math.cos(th), math.sin(th)
            t = 0.0
            while t < ext[m, k]:
                i = min(max(int((px[m] + t * c - x0) / h + 0.5), 0), phi.shape[1] - 1)
                j = min(max(int((py[m] + t * s - y0) / h + 0.5), 0), phi.shape[0] - 1)
                p = phi[j, i]
                if p <= 0.0:
                    ext[m, k] = max(t + p, 3.0)
                    break
                t += max(p, 1.0)


def centroid(ext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid of shapes given by their radius in evenly spaced directions."""
    th = 2.0 * math.pi * np.arange(ext.shape[1]) / ext.shape[1]
    area = 1.5 * np.sum(ext ** 2, axis=1)
    return np.sum(ext ** 3 * np.cos(th), axis=1) / area, np.sum(ext ** 3 * np.sin(th), axis=1) / area


# ── Sheet ────────────────────────────────────────────────────────────────────

class Sheet:
    """All living cells, the free edge and the cosmetic state attached to them."""

    _SCALARS = ("x", "y", "vx", "vy", "r0", "r", "polx", "poly", "roamx", "roamy", "lam", "leader",
                "spread", "thin", "fold", "shock", "edge", "train", "headx", "heady", "mit", "leave", "axis", "age", "crowd", "rot", "since",
                "gripx", "gripy", "fresh")

    def __init__(self, width: int, height: int, n_cells: int, seed: int):
        self.width, self.height = float(width), float(height)
        self.rng = np.random.default_rng(int(seed) * 7919 + 1201)
        self.noise = np.random.default_rng(int(seed) * 104729 + 29)
        self.r_mean = math.sqrt(width * height / (math.pi * max(n_cells, 1)))
        self.size = float(np.clip(self.r_mean / R_REF, 0.6, 1.5))     # scales the lengths above
        self.pad = max(80.0, 3.3 * self.r_mean)
        side = (self.width + 2.0 * self.pad) * (self.height + 2.0 * self.pad)
        n = int(round(n_cells * side / (self.width * self.height)))
        self.cap = 0
        self.alive = np.zeros(0, bool)
        self._grow(int(1.6 * n) + 64)

        pts = np.empty((n, 2))
        lo = -self.pad
        hi = np.array([self.width + self.pad, self.height + self.pad])
        for k in range(n):                          # even but irregular packing
            c = self.rng.uniform(lo, hi, (12, 2))
            if k:
                d = ((c[:, None] - pts[None, :k]) ** 2).sum(-1).min(1)
                pts[k] = c[int(np.argmax(d))]
            else:
                pts[k] = c[0]
        self.alive[:n] = True
        self.x[:n], self.y[:n] = pts.T
        # Sizes vary from cell to cell and between loose and dense patches
        self.packing = DriftingNoise((9.0, 42.0), 90.0, seed + 77)      # visibility of borders, density
        patch = self.packing.sample(1, self.x[:n], self.y[:n])
        self.r0[:n] = self.r_mean * np.clip(np.exp(self.rng.normal(0.0, 0.15, n) - 0.10 * patch), 0.68, 1.45)
        self.age[:n] = GROWTH_DUR
        self.roamx[:n], self.roamy[:n] = self.rng.standard_normal((2, n))
        for i in range(n):
            self._appearance(i)
        self._update_radii()
        ids = np.flatnonzero(self.alive)
        zero = np.zeros(n)
        x, y = self.x[ids], self.y[ids]
        none = np.full(n, -1)
        for _ in range(25):
            crawl(x, y, self.r[ids], zero.copy(), zero.copy(), zero.copy(), zero.copy(), zero, zero, 0.0,
                  none, zero, none, zero, 0.0, 10.0, 10, zero.copy())
        # Rescale slightly so that exactly ``n_cells`` lie inside the imaged world
        cx, cy = 0.5 * self.width, 0.5 * self.height
        far = np.sort(np.maximum(np.abs(x - cx) / cx, np.abs(y - cy) / cy))
        m = int(np.clip(n_cells, 1, n - 1))
        s = 2.0 / (far[m - 1] + far[m])
        self.x[ids], self.y[ids] = cx + s * (x - cx), cy + s * (y - cy)
        self.r0[ids] *= s
        self._update_radii()

        self.gnx = int(math.ceil((self.width + 2.0 * self.pad) / GRID)) + 1
        self.gny = int(math.ceil((self.height + 2.0 * self.pad) / GRID)) + 1
        self.phi = np.full((self.gny, self.gnx), FAR, np.float32)
        self.mature = np.ones((self.gny, self.gnx), np.float32)
        self.activity = DriftingNoise((6.5, 5.0, 8.0), 9.0, seed)    # protrusion, ruffle phase, wavy borders
        self.ruffle_phase = 0.0
        self.open = False          # bare plastic anywhere on the grid
        self.healing = False       # junctions still maturing
        self.version = 0
        self.division_rate = DIVISION_RATE
        self.death_rate = 0.0
        self.filopodia = np.zeros((0, 7))      # foot x, y; direction x, y; length; age; strength
        self.roam = 1.0
        self.ring = 0.0            # share of closure by a contractile ring around a small wound
        self.born: list[tuple[int, int]] = []      # (mother, daughter) since last collected

    # ── Storage and appearance ──

    def _grow(self, cap: int) -> None:
        def _pad(a):
            out = np.zeros((cap, *a.shape[1:]), a.dtype)
            out[: len(a)] = a
            return out
        if self.cap == 0:
            for name in self._SCALARS:
                setattr(self, name, np.zeros(0))
            self.sister = np.zeros(0, np.int64)
            self.ahead = np.zeros(0, np.int64)       # next cell towards the tip of a finger
            self.nuc_axes = np.zeros((0, 2))
            self.nuc_off = np.zeros((0, 2))
            self.nucleoli = np.zeros((0, N_NUCL, 6))
            self.granules = np.zeros((0, N_GRAN, 7))
            self.tex_off = np.zeros((0, 2))
            for name, shape in (("shape", (8,)), ("gran_walk", (N_GRAN, 5)), ("nucl_walk", (N_NUCL, 3)),
                                ("nuc_drift", (2,)), ("nuc_spin", ()), ("nuc_form", (8,)), ("nuc_wave", (8,))):
                setattr(self, name, np.zeros((0, *shape), np.float32))
            self._arrays = [k for k, v in vars(self).items() if isinstance(v, np.ndarray)]
        old = self.cap
        for name in self._arrays:
            setattr(self, name, _pad(getattr(self, name)))
        for name in ("shape", "gran_walk", "nucl_walk", "nuc_drift", "nuc_spin", "nuc_form", "nuc_wave"):
            a = getattr(self, name)
            a[old:] = self.noise.standard_normal(a[old:].shape, dtype=np.float32)
        np.clip(self.nuc_form, -1.7, 1.7, out=self.nuc_form)
        self.sister[old:] = self.ahead[old:] = -1
        self.mit[old:] = self.leave[old:] = -1.0
        self.since[old:] = 1e3
        self.cap = cap

    def _appearance(self, i: int) -> None:
        """Nucleus, nucleoli, granules and height of one cell, all relative to its size."""
        rng = self.noise
        self.rot[i] = rng.uniform(0.0, math.pi)
        rx = rng.uniform(0.39, 0.50)
        self.nuc_axes[i] = rx, rx * rng.uniform(0.66, 0.92)
        self.nuc_off[i] = rng.uniform(-0.08, 0.08, 2)
        self.nucleoli[i] = 0.0
        spots: list[tuple[float, float]] = []
        for k in range(int(rng.choice([1, 2, 2, 3, 3, 4]))):
            for _ in range(20):
                fx, fy = rng.uniform(-0.55, 0.55, 2)
                if fx * fx + fy * fy < 0.34 and all(math.hypot(fx - a, fy - b) > 0.46 for a, b in spots):
                    spots.append((fx, fy))
                    self.nucleoli[i, k] = (fx, fy, rng.uniform(0.036, 0.072), rng.uniform(-0.9, 0.9),
                                           rng.uniform(0.62, 1.0), rng.uniform(0.0, math.pi))
                    break
        g, m = self.granules[i], N_GRAN
        rod = rng.random(m) < 0.4
        busy = rng.uniform(0.35, 1.1)                       # some cells are much more granular
        cap = rng.uniform(0.0, 2.0 * math.pi)               # organelles gather on one side of the nucleus
        g[:, 0] = np.where(rng.random(m) < 0.5, rng.normal(cap, 0.9, m), rng.uniform(0.0, 2.0 * math.pi, m))
        g[:, 1] = 0.36 + 0.46 * rng.beta(1.2, 2.8, m)       # fraction of the outline radius
        dot = rng.uniform(0.28, 0.66, m)
        g[:, 2] = np.where(rod, rng.uniform(0.9, 2.1, m), dot)
        g[:, 3] = np.where(rod, rng.uniform(0.25, 0.40, m), dot)
        g[:, 4] = busy * rng.uniform(0.3, 1.0, m)
        g[:, 5] = rng.uniform(-1.0, 1.0, m)
        g[:, 6] = g[:, 0] + rng.normal(0.0, 1.3, m)
        self.tex_off[i] = rng.uniform(0.0, 1.0, 2)

    def _allocate(self) -> int:
        free = np.flatnonzero(~self.alive)
        if len(free) == 0:
            self._grow(int(1.4 * self.cap) + 32)
            free = np.flatnonzero(~self.alive)
        i = int(free[0])
        for name in self._SCALARS:
            getattr(self, name)[i] = 0.0
        self.mit[i], self.leave[i], self.sister[i], self.since[i] = -1.0, -1.0, -1, 1e3
        self.ahead[i] = -1
        self.roamx[i], self.roamy[i] = self.rng.standard_normal(2)
        self.alive[i] = True
        self._appearance(i)
        return i

    def kill(self, ids) -> None:
        self.alive[ids] = False
        lost = np.isin(self.sister, ids)
        self.sister[lost] = -1
        self.ahead[np.isin(self.ahead, ids)] = -1

    # ── Derived quantities ──

    def rounding(self, ids=slice(None)) -> np.ndarray:
        """Mitotic rounding: 0 flat .. 1 spherical."""
        t = self.mit[ids]
        up = smooth(t / M_ROUND)
        return np.where(t < 0.0, 0.0, up * (1.0 - smooth((t - M_APART) / (M_FLAT - M_APART))))

    def apart(self, ids=slice(None)) -> np.ndarray:
        """Separation of two sister cells: 0 one body .. 1 ordinary neighbours."""
        return smooth(self.since[ids] / (M_APART - M_SPLIT))

    def _update_radii(self) -> None:
        a = self.alive
        size = 0.72 + 0.28 * smooth(self.age[a] / GROWTH_DUR)
        flat = self.r0[a] * size * (1.0 + SPREAD_AREA * self.spread[a] + LEADER_AREA * self.leader[a])
        m = self.rounding(a)
        # A dividing body splits into two of ~0.8 x its radius
        ball = ROUND_R * self.r0[a] * np.where(self.sister[a] >= 0, 1.0 - 0.21 * self.apart(a), 1.0)
        gone = np.maximum(smooth(self.leave[a] / EXTRUDE_DUR), smooth(self.fresh[a]))
        self.r[a] = ((1.0 - m) * flat + m * ball) * (1.0 - 0.9 * gone)

    def bare_area(self) -> float:
        """Area (px^2) of bare substrate inside the imaged world."""
        if not self.open:
            return 0.0
        j, i = self._world_slices()
        return float(np.clip(0.5 - self.phi[j, i] / GRID, 0.0, 1.0).sum()) * GRID * GRID

    def _world_slices(self):
        k = int(round(self.pad / GRID))
        return slice(k, k + int(self.height / GRID)), slice(k, k + int(self.width / GRID))

    def _box(self, margin: float) -> np.ndarray:
        """Index range (i0, i1, j0, j1) of all nodes closer than ``margin`` to the free edge."""
        near = self.phi < margin
        cols, rows = np.flatnonzero(near.any(0)), np.flatnonzero(near.any(1))
        if len(cols) == 0:
            return np.zeros(4, np.int64)
        return np.array([cols[0], cols[-1] + 1, rows[0], rows[-1] + 1], np.int64)

    def outlines(self, ids: np.ndarray) -> np.ndarray:
        """Distance from each cell centre to its border in ``N_DIR`` directions."""
        live = np.flatnonzero(self.alive)
        where = np.searchsorted(live, ids)
        x, y, r = self.x[live], self.y[live], self.r[live]
        m = self.rounding(live)
        out = np.empty((len(ids), N_DIR))
        cell_extents(where, x, y, r, r, r + 45.0 * self.size, np.zeros(len(live)), m, out)
        out = np.where(m[where, None] > 0.0, np.minimum(out, r[where, None] / np.maximum(m[where, None], 0.4)), out)
        if self.open:
            clip_to_front(out, self.x[ids], self.y[ids], self.phi, -self.pad, -self.pad, GRID)
        return out

    def territory_offset(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vector from each cell centre to the centroid of the area the cell covers."""
        return centroid(self.outlines(ids))

    # ── Wounding ──

    def wound(self, dead: np.ndarray, cut: np.ndarray | None) -> None:
        """Remove the cells ``dead`` (mask over slots) and everything below ``cut``.

        ``cut`` is a boolean world map of destroyed area, or ``None`` if cells were torn
        out whole, as by a pipette tip.
        """
        live = np.flatnonzero(self.alive)
        phi = self.phi
        if dead[live].any():
            hit = np.flatnonzero(dead & self.alive)
            m = FAR + 2.0 * self.r_mean
            i0, i1 = np.clip(((self.x[hit].min() - m + self.pad) / GRID, (self.x[hit].max() + m + self.pad) / GRID), 0, self.gnx).astype(int)
            j0, j1 = np.clip(((self.y[hit].min() - m + self.pad) / GRID, (self.y[hit].max() + m + self.pad) / GRID), 0, self.gny).astype(int)
            near = live[(np.abs(self.x[live] - 0.5 * (self.x[hit].min() + self.x[hit].max())) < 0.5 * np.ptp(self.x[hit]) + 2.0 * m)
                        & (np.abs(self.y[live] - 0.5 * (self.y[hit].min() + self.y[hit].max())) < 0.5 * np.ptp(self.y[hit]) + 2.0 * m)]
            part = phi[j0:j1, i0:i1]
            np.minimum(part, _territory(i0 * GRID - self.pad, j0 * GRID - self.pad, GRID, j1 - j0, i1 - i0,
                                        self.x[near], self.y[near], self.r[near], dead[near]), out=part)
        if cut is not None:
            # A cut that reaches the rim of the world continues beyond it
            k = int(math.ceil(self.pad))
            wide = np.pad(cut, k, mode="edge").astype(np.uint8)
            sd = cv2.distanceTransform(1 - wide, cv2.DIST_L2, 5) - cv2.distanceTransform(wide, cv2.DIST_L2, 5)
            xs = np.clip(np.arange(self.gnx) * GRID - self.pad + k, 0, wide.shape[1] - 1).astype(int)
            ys = np.clip(np.arange(self.gny) * GRID - self.pad + k, 0, wide.shape[0] - 1).astype(int)
            np.minimum(phi, sd[np.ix_(ys, xs)].astype(np.float32), out=phi)
        self.kill(np.flatnonzero(dead & self.alive))
        self.open = self.healing = True
        # Torn membranes round off at once and leave an uneven margin
        # In places the sheet rips along a clean line, elsewhere cell by cell
        tear = self.activity.view(-self.pad, -self.pad, 1.0 / GRID, self.gny, self.gnx)[2]
        rip = self.packing.view(-self.pad, -self.pad, 1.0 / GRID, self.gny, self.gnx)[1]
        clean = np.clip(0.5 + 0.9 * rip, 0.0, 1.0)
        phi[:] = (1.0 - clean) * cv2.GaussianBlur(phi, (0, 0), 0.6 * TORN / GRID) + clean * cv2.GaussianBlur(phi, (0, 0), 2.2 * TORN / GRID)
        phi += np.float32(TEAR) * tear * np.exp(-np.abs(phi) * np.float32(1.0 / 12.0))
        redistance(phi, np.array([0, self.gnx, 0, self.gny], np.int64), GRID)
        live = np.flatnonzero(self.alive)
        i = np.clip(np.rint((self.x[live] + self.pad) / GRID).astype(int), 0, self.gnx - 1)
        j = np.clip(np.rint((self.y[live] + self.pad) / GRID).astype(int), 0, self.gny - 1)
        near = phi[j, i] < 1.5 * self.r[live]
        hit = live[near]
        self.shock[hit] = np.maximum(self.shock[hit], self.rng.uniform(0.75, 1.3, len(hit)))
        if cut is None:         # a pipette tip also folds over some stretches of the sheet
            y = self.y[hit] + 97.0 * (self.x[hit] > np.median(self.x[live]))
            over = 1.5 * (self.packing.sample(1, 1.7 * y, 0.0 * y + 31.0) - 0.25) * self.rng.uniform(0.7, 1.2, len(hit))
            self.fold[hit] = np.clip(over, 0.0, 1.6)
        self.version += 1

    # ── Dynamics ──

    def step(self, dt: float, speed: float = 1.0, field=(0.0, 0.0), coarse: float = 1.0) -> None:
        """Advance everything by ``dt``.

        ``speed`` scales motility (1 = default migration speed without drugs), ``field`` is
        an additional drift from galvanotaxis.  ``coarse`` is the largest internal time step;
        long unobserved periods can use more than 1 once the sheet has closed.
        """
        while dt > 1e-9:
            part = min(dt, coarse if not self.healing else min(coarse, 3.0))
            self._advance(part, max(float(speed), 0.0), field)
            dt -= part
        self.version += 1

    def _advance(self, dt: float, speed: float, field) -> None:
        self._fluctuate(dt)
        self.activity.step(dt)
        self.packing.step(dt)
        self.fold *= math.exp(-dt / FOLD_TAU)
        self.ruffle_phase += dt * min(1.6, 0.35 + 0.65 * speed)
        self._cycle(dt)
        # Leaders recover first
        self.shock *= np.exp(-dt / SHOCK_TAU * (0.4 + 0.6 * min(speed, 2.0)) * (1.0 + 1.5 * self.leader))

        live = np.flatnonzero(self.alive)
        x, y = self.x[live], self.y[live]
        n = len(live)
        width = LAM_LEADER * self.size + 8.0
        if self.open:
            box = self._box(width)
            tx, ty, arc = grip(self.phi, box, -self.pad, -self.pad, GRID, x, y, self.r[live], width)
        else:
            tx, ty, arc = np.zeros(n), np.zeros(n), np.zeros(n)
        bare = float(np.count_nonzero(self.phi < 0.0)) * GRID * GRID if self.open else 0.0
        self.ring = 1.0 - float(smooth(bare / (RING_CELLS * math.pi * self.r_mean ** 2)))
        self._polarise(live, tx, ty, arc, dt, speed)
        self._update_radii()
        r = self.r[live]

        # A lamellipodium pulls once it covers a fair part of the cell's own area
        pull = np.hypot(tx, ty) / (0.33 * math.pi * r * r)
        lead = self.leader[live]
        drive = CRAWL * speed * ((EDGE_PULL + RING_PULL * self.ring) * (1.0 - lead) + LEADER_PULL * lead) * np.tanh(pull) / np.maximum(np.hypot(tx, ty), 1e-9)
        calm = (1.0 - self.rounding(live)) * (1.0 - np.minimum(self.shock[live], 1.0))
        roam = ROAM_SD * self.roam * min(speed, 1.5)
        ax = calm * (drive * tx + roam * self.roamx[live] + field[0])
        ay = calm * (drive * ty + roam * self.roamy[live] + field[1])

        # Once a lamellipodium has met its neighbour, the body moves on into the covered area
        late = np.flatnonzero((self.spread[live] > 0.05) & (self.mit[live] < 0.0)) if self.healing else []
        if len(late):
            cx, cy = self.territory_offset(live[late])
            k = CENTRING * min(speed, 1.5) * calm[late] * (1.0 - self.edge[live[late]])
            ax[late] += k * cx
            ay[late] += k * cy

        # Cells of a finger crawl after the one in front
        tail = np.flatnonzero((self.ahead[live] >= 0) & (self.train[live] > 1e-3))
        if len(tail):
            i, j = live[tail], self.ahead[live[tail]]
            dx, dy = self.x[j] - self.x[i], self.y[j] - self.y[i]
            d = np.hypot(dx, dy) + 1e-6
            k = TRAIN_PULL * CRAWL * speed * self.train[i] * calm[tail] * np.clip(d / (self.r[i] + self.r[j]) - 0.35, 0.0, 1.0) / d
            ax[tail] += k * dx
            ay[tail] += k * dy

        # Traction is held by focal adhesions: it neither appears nor vanishes at once, also
        # when the fronts meet and there is nothing left to pull on
        turnover = 1.0 - math.exp(-dt / ADHESION_TAU)
        for held, a in ((self.gripx, ax), (self.gripy, ay)):
            held[live] += turnover * (a - held[live])
            a[:] = held[live]

        where = np.full(self.cap + 1, -1)
        where[live] = np.arange(n)
        vx, vy, px, py, crowd = (getattr(self, k)[live] for k in ("vx", "vy", "polx", "poly", "crowd"))
        crawl(x, y, r, vx, vy, px, py, ax, ay, CRAWL * speed, where[self.sister[live]], self.apart(live),
              where[self.ahead[live]], LOOSE * np.maximum(self.leader[live], 0.6 * self.train[live]), TOP_SPEED * max(speed, 1.0), dt, max(1, math.ceil(dt / 0.34)), crowd)
        for k, v in (("x", x), ("y", y), ("vx", vx), ("vy", vy), ("polx", px), ("poly", py), ("crowd", crowd / r)):
            getattr(self, k)[live] = v

        if self.open:
            self._move_edge(live, dt, speed)
        self._feel(live, tx, ty, dt, speed)
        if self.healing:
            self._mature_junctions(dt)
        for _ in range(max(1, min(int(3.0 * dt), 12))):
            if not self._refill():
                break

    def _polarise(self, live, tx, ty, arc, dt: float, speed: float) -> None:
        """Edge cells flatten and extend lamellipodia; some of them become leaders."""
        dt *= 0.4 + 0.6 * min(speed, 2.0)       # drugs and motility also set how fast cells respond

        def _relax(a, goal, tau):
            a[live] += (goal - a[live]) * (1.0 - np.exp(-dt / tau))
        _relax(self.edge, np.clip(arc / (0.55 * self.r0[live] + 1e-6), 0.0, 1.0), 4.0)
        edge = self.edge[live]
        ready = 1.0 - smooth(self.shock[live] / 0.7)
        # Heading: where the lamellipodium pulls, remembered for a while
        size = np.maximum(np.hypot(tx, ty), 1e-9)
        for a, t in ((self.headx, tx), (self.heady, ty)):
            _relax(a, np.where(edge > 0.2, t / size, a[live]), 10.0)

        goal = np.where(edge > 0.35, np.where(self.leader[live] > 0.0, 1.0, 0.0), 0.0)
        if self.open:
            chosen = live[goal > 0.0]
            cand = live[(edge > 0.7) & (goal == 0.0) & (self.shock[live] < 0.85) & (self.mit[live] < 0.0)
                        & (self.r0[live] > 0.95 * self.r_mean)]
            for i in self.rng.permutation(cand):
                if self.rng.random() >= LEADER_RATE * dt:
                    continue
                same = chosen[self.headx[chosen] * self.headx[i] + self.heady[chosen] * self.heady[i] > 0.0]
                if len(same) and np.hypot(self.x[same] - self.x[i], self.y[same] - self.y[i]).min() < LEADER_GAP * self.size:
                    continue
                if not (self._room_ahead(i) and self._protrudes(i, live[edge > 0.5])):
                    continue
                self.leader[i] = 1e-3
                self._recruit(i, live)
                chosen = np.append(chosen, i)
            goal[np.isin(live, chosen)] = 1.0
        _relax(self.leader, goal, LEADER_TAU)
        self.leader[live[(goal == 0.0) & (self.leader[live] < 1e-2)]] = 0.0

        # A train lasts as long as its leader, then it dissolves from the tip backwards
        tail = live[self.ahead[live] >= 0]
        front = self.ahead[tail]
        led = (self.leader[front] > 0.0) | (self.ahead[front] >= 0)
        self.train[live] += -self.train[live] * (1.0 - math.exp(-dt / LEADER_TAU))
        self.train[tail] += led * (1.0 - math.exp(-dt / LEADER_TAU))
        self.ahead[tail[~led & (self.train[tail] < 0.02)]] = -1

        lead = self.leader[live]
        flat = 1.0 - self.rounding(live)
        _relax(self.spread, edge * ready * flat, SPREAD_TAU)
        gain = self.spread[live] > self.thin[live]
        self.thin[live] = np.where(gain, self.spread[live], self.thin[live])
        _relax(self.thin, self.spread[live], THIN_TAU)
        reach = self.size * (LAM_EDGE + RING_LAM * self.ring + (LAM_LEADER - LAM_EDGE) * lead)
        _relax(self.lam, edge * ready * flat * reach, LAM_TAU * (1.0 - 0.45 * lead))

    def _room_ahead(self, i: int) -> bool:
        """Whether a wide stretch of bare substrate lies in front of edge cell ``i``."""
        h = math.hypot(self.headx[i], self.heady[i]) + 1e-9
        d = self.r[i] + (LAM_EDGE + LEADER_ROOM) * self.size
        k = int(np.clip((self.x[i] + d * self.headx[i] / h + self.pad) / GRID, 0, self.gnx - 1))
        j = int(np.clip((self.y[i] + d * self.heady[i] / h + self.pad) / GRID, 0, self.gny - 1))
        return bool(self.phi[j, k] < -0.4 * LEADER_ROOM * self.size)

    def _protrudes(self, i: int, rim: np.ndarray) -> bool:
        """Whether edge cell ``i`` is not behind the cells of the same front around it."""
        dx, dy = self.x[rim] - self.x[i], self.y[rim] - self.y[i]
        ahead = dx * self.headx[i] + dy * self.heady[i]
        near = (np.hypot(dx, dy) < 5.0 * self.r_mean) & (self.headx[rim] * self.headx[i] + self.heady[rim] * self.heady[i] > 0.0)
        return bool(ahead[near].mean() < 0.15 * self.r_mean)

    def _recruit(self, i: int, live) -> None:
        """Line up the cells behind the new leader ``i`` that will follow it as a finger."""
        norm = math.hypot(self.headx[i], self.heady[i]) + 1e-9
        hx, hy = self.headx[i] / norm, self.heady[i] / norm
        for _ in range(int(self.rng.integers(TRAIN[0], TRAIN[1] + 1))):
            dx, dy = self.x[i] - self.x[live], self.y[i] - self.y[live]
            d = np.hypot(dx, dy) + 1e-6
            behind = (dx * hx + dy * hy) / d
            score = np.where((behind > 0.55) & (self.ahead[live] < 0) & (self.leader[live] == 0.0), d * (2.0 - behind), np.inf)
            k = int(np.argmin(score))
            if score[k] > 5.0 * self.r_mean:
                return
            self.ahead[live[k]] = i
            i = int(live[k])

    def _move_edge(self, live, dt: float, speed: float) -> None:
        before = self.phi.copy()
        box = self._box(14.0)
        shock = np.minimum(self.shock[live], 1.0)
        # The actin cable assembles while the edge recovers; until then the wound gapes
        rim = self.edge[live] > 0.3
        cable = 1.0 - 0.9 * float(shock[rim].mean()) if rim.any() else 1.0
        reach = self.r[live] * (1.02 - RECOIL * shock) + self.lam[live]
        # Retraction of a wounded edge is contractile and fast; protrusion scales with motility
        vp = V_PROTRUDE * speed * (0.35 + 0.65 * (1.0 - shock))
        push_front(self.phi, box, -self.pad, -self.pad, GRID, self.x[live], self.y[live], reach, self.lam[live], vp,
                   self.activity.now[0], ACTIVITY, cable * (1.0 + RING_CABLE * self.ring) * min(1.0, 0.25 + 0.75 * speed), dt,
                   max(1, math.ceil(dt * max((1.0 + RING_CABLE) * CABLE_CONCAVE / (0.24 * GRID * GRID), 1.3 * V_PROTRUDE * speed / 0.9))))
        # The outermost nodes have no neighbours of their own: they follow the next ones
        for a in (self.phi, self.phi.T):
            a[0], a[-1] = a[1], a[-2]
        np.minimum(self.phi, FAR, out=self.phi)
        if self.phi[box[2]:box[3], box[0]:box[1]].min() >= 0.0:
            self.open = False
            self.phi[self.phi < FAR] = np.maximum(self.phi[self.phi < FAR], 0.0)
        wide = np.array([max(box[0] - 30, 0), min(box[1] + 30, self.gnx), max(box[2] - 30, 0), min(box[3] + 30, self.gny)])
        redistance(self.phi, wide, GRID)
        # Where two fronts have merged, the thin zone thickens at a limited rate
        rate = max(1.8, 1.5 * V_PROTRUDE * speed)
        np.minimum(self.phi, np.maximum(before + rate * dt, -FAR), out=self.phi)
        if not self.open and self.phi.min() < 0.0:
            np.maximum(self.phi, 0.01, out=self.phi)

    def _feel(self, live, tx, ty, dt: float, speed: float) -> None:
        """Filopodia: thin spikes that shoot out of the lamellipodium, stick, and shrink back."""
        f = self.filopodia
        if len(f):
            f[:, 5] += dt
            self.filopodia = f = f[f[:, 5] < FILO_LIFE]
        if not self.open:
            return
        eager = self.spread[live] * (0.6 + self.leader[live]) * (np.hypot(tx, ty) > 0.0)
        new = []
        for k in np.flatnonzero(self.noise.random(len(live)) < FILO_RATE * dt * speed * eager):
            a = math.atan2(ty[k], tx[k]) + self.noise.normal(0.0, 0.55)
            c, s = math.cos(a), math.sin(a)
            x, y = self.x[live[k]], self.y[live[k]]
            for _ in range(40):                 # walk outwards to the edge
                i, j = int((x + self.pad) / GRID + 0.5), int((y + self.pad) / GRID + 0.5)
                if not (0 <= i < self.gnx and 0 <= j < self.gny):
                    break
                p = float(self.phi[j, i])
                if p < 2.5:
                    a += self.noise.normal(0.0, 0.25)
                    new.append((x, y, math.cos(a), math.sin(a), self.size * self.noise.uniform(6.0, 15.0), 0.0,
                                self.noise.uniform(0.5, 1.0)))
                    break
                x, y = x + max(p - 1.5, 1.0) * c, y + max(p - 1.5, 1.0) * s
        if new:
            self.filopodia = np.vstack([f, new])

    def filopodia_rods(self) -> np.ndarray:
        """Rows ``x0, y0, x1, y1, strength`` of the momentary filopodia."""
        f = self.filopodia
        t = f[:, 5]
        out = smooth(t / FILO_GROW) * (1.0 - smooth((t - 0.5 * FILO_LIFE) / (0.5 * FILO_LIFE)))
        return np.column_stack([f[:, 0], f[:, 1], f[:, 0] + f[:, 2] * f[:, 4] * out, f[:, 1] + f[:, 3] * f[:, 4] * out,
                                f[:, 6] * np.minimum(1.0, 3.0 * out)])

    def _mature_junctions(self, dt: float) -> None:
        """E-cadherin accumulates where cells stay in contact and is lost at the free edge."""
        if not self.open and self.phi.min() < FAR - 1.0:
            np.minimum(self.phi + 1.8 * dt, FAR, out=self.phi)
        ripen(self.phi, self.mature, 1.0 - math.exp(-dt / JUNCTION_TAU), 1.0 - math.exp(-dt / JUNCTION_LOSS))
        if not self.open and self.mature.min() > 0.995 and self.phi.min() >= FAR - 1.0:
            self.mature[:] = 1.0
            self.healing = False

    def _fluctuate(self, dt: float) -> None:
        """Confined random walks of outlines, nuclei and organelles; persistent motility."""
        rng = self.noise
        _diffuse(self.shape, SHAPE_TAU, dt, rng)
        _diffuse(self.gran_walk, (2.5, 2.5, 110.0, 110.0, 70.0), dt, rng)
        _diffuse(self.nucl_walk, (45.0, 45.0, 80.0), dt, rng)
        _diffuse(self.nuc_drift, DRIFT_TAU, dt, rng)
        _diffuse(self.nuc_wave, 0.7 * SHAPE_TAU, dt, rng)
        _diffuse(self.nuc_spin, SPIN_TAU, dt, rng)
        self.rot += SPIN_SD * self.nuc_spin * dt
        a = math.exp(-dt / ROAM_TAU)
        for v in (self.roamx, self.roamy):
            v *= a
            v += math.sqrt(1.0 - a * a) * self.rng.standard_normal(self.cap)

    def _cycle(self, dt: float) -> None:
        """Rare divisions of cells that are not crowded, by rounding and splitting."""
        a = self.alive
        self.since[a] += dt
        self.fresh[a] = np.maximum(self.fresh[a] - dt / GROW_IN, 0.0)
        self.age[a & (self.mit < 0.0)] += dt
        busy = a & (self.mit >= 0.0)
        split = busy & (self.mit < M_SPLIT) & (self.mit + dt >= M_SPLIT)
        self.mit[busy] += dt
        done = busy & (self.mit >= M_FLAT)
        self.mit[done] = -1.0
        for i in np.flatnonzero(split):
            self._split(int(i))
        # Squeezed cells are extruded: they let go, shrink and lift off
        going = a & (self.leave >= 0.0)
        self.leave[going] += dt
        self.kill(np.flatnonzero(going & (self.leave >= EXTRUDE_DUR)))
        tight = a & (self.leave < 0.0) & (self.mit < 0.0) & (self.edge < 0.05)
        excess = np.clip((self.crowd - CROWDED) / CROWDED, 0.0, 3.0)
        self.leave[tight & (self.rng.random(self.cap) < dt * (EXTRUDE_RATE * excess + self.death_rate))] = 0.0
        ok = a & (self.leave < 0.0) & (self.mit < 0.0) & (self.age >= GROWTH_DUR) & (self.leader == 0.0) & (self.shock < 0.2)
        room = np.clip((CRAMPED - self.crowd) / (CRAMPED - ROOMY), 0.0, 1.0)
        go = ok & (self.rng.random(self.cap) < self.division_rate * dt * room * (1.0 + REGROW * self.thin))
        self.mit[go] = 0.0
        self.axis[go] = self.rng.uniform(0.0, math.pi, int(go.sum()))
        # The spindle aligns the condensing nucleus with the future division plane
        m = a & (self.mit >= 0.0) & (self.mit < M_SPLIT)
        turn = (self.axis[m] + 0.5 * math.pi - self.rot[m] + 0.5 * math.pi) % math.pi - 0.5 * math.pi
        self.rot[m] += turn * (1.0 - math.exp(-dt / 4.0))

    def _split(self, i: int) -> None:
        """Replace a metaphase cell by two sisters that still occupy the same place."""
        j = self._allocate()
        for name in self._SCALARS:
            getattr(self, name)[j] = getattr(self, name)[i]
        self.shape[j] = self.shape[i]
        self.nuc_form[j], self.nuc_axes[j], self.nuc_off[j] = self.nuc_form[i], self.nuc_axes[i], self.nuc_off[i]
        self.nuc_drift[j], self.nuc_wave[j] = self.nuc_drift[i], self.nuc_wave[i]
        self.tex_off[j] = self.tex_off[i]
        c, s = math.cos(self.axis[i]), math.sin(self.axis[i])
        for k, sgn in ((i, -0.05), (j, 0.05)):
            self.x[k] += sgn * c
            self.y[k] += sgn * s
            self.age[k] = self.since[k] = 0.0
        self.r0[j] = self.r_mean * float(np.clip(math.exp(self.rng.normal(0.0, 0.1)), 0.78, 1.25))
        self.r0[j] = 0.5 * (self.r0[j] + self.r0[i])
        self.sister[i], self.sister[j] = j, i
        self.born.append((i, j))

    def _refill(self) -> bool:
        """Keep the reservoir outside the field of view confluent; True if a cell was added."""
        out = self.alive & (
            (self.x < -self.pad - 6.0) | (self.x > self.width + self.pad + 6.0)
            | (self.y < -self.pad - 6.0) | (self.y > self.height + self.pad + 6.0))
        if out.any():
            self.kill(np.flatnonzero(out))
        far = self.pad - 0.9 * self.r_mean
        p = self.rng.uniform((-self.pad, -self.pad), (self.width + self.pad, self.height + self.pad), (60, 2))
        beyond = np.maximum(np.maximum(-p[:, 0], p[:, 0] - self.width), np.maximum(-p[:, 1], p[:, 1] - self.height))
        p = p[beyond > far]
        if len(p) == 0:
            return False
        live = np.flatnonzero(self.alive)
        d = np.hypot(p[:, :1] - self.x[live], p[:, 1:] - self.y[live]).min(1)
        i = np.clip(((p[:, 0] + self.pad) / GRID).astype(int), 0, self.gnx - 1)
        j = np.clip(((p[:, 1] + self.pad) / GRID).astype(int), 0, self.gny - 1)
        d[self.phi[j, i] < 0.8 * self.r_mean] = 0.0
        k = int(np.argmax(d))
        if d[k] < 1.40 * self.r_mean:
            return False
        c = self._allocate()
        self.x[c], self.y[c] = p[k]
        self.r[c] = 0.07 * self.r0[c]
        self.fresh[c] = 1.0                     # makes room for itself little by little
        self.r0[c] = self.r_mean * float(np.clip(math.exp(self.rng.normal(0.0, 0.11)), 0.78, 1.25))
        return True
