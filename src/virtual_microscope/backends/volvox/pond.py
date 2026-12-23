"""The living part of the Volvox backend: a drop of pond water with a few spheroids in it.

**Swimming.**  A spheroid swims along its anterior-posterior axis and spins about the same
axis (clockwise when it swims towards you).  Heading and pitch wander smoothly.  Light turns
the axis towards the source, because the flagella on the lit side pause.

**Contacts.**  Spheroids are soft bags of jelly: they flatten against each other, slow down,
get dragged along by each other's spin (the "waltz") and slide off.  Motion is overdamped, so
nothing bounces.  Each spheroid stirs the water like a squirmer: a potential dipole plus the swirl
of its spin.  Debris, bacteria and other spheroids are carried by that flow.

**Life cycle.**  ``age`` runs from 0 (hatching) to 1 (own daughters hatch); time is strongly
compressed.  Gonidia grow, cleave, turn inside out, swell to juveniles, start to spin inside the
mother and leave one by one through holes in her wall.  The mother has done her duty: her
somatic cells bleach, she sinks and falls apart.

**Population.**  The drop is much deeper than the focal slab.  When it gets crowded some
juveniles dive out of view, when it is empty others come up, so numbers stay steady without
anything ever popping in or out.  Horizontally the pond is periodic (wider than any field
of view): there is always another spheroid when the stage moves on.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.volvox.lattice import Template, make_template

PERIOD = 920.0         # um, repeat length of the pond
LIGHT_TURN = 0.55      # rad/s, turning rate towards strong light
HALF_DEPTH = 95.0      # um, half thickness of the swimming layer
LAYER = -28.0          # um, middle of that layer: at focus 0 the camera looks onto the upper cells
GEL = 3.2              # um of clear matrix outside the somatic cells
CYCLE = 260.0          # s from hatching to the release of the own daughters at 25 C
CAPACITY = 14          # spheroids the pond supports
ABYSS = -340.0         # um, depth at which a diving spheroid has long faded from view

# Milestones of an embryo on the age axis of its mother
T_CLEAVE, T_INVERT, T_EXPAND, T_SPIN, T_HATCH = 0.34, 0.50, 0.56, 0.78, 1.0
R_REF = 75.0           # um, mother size that the embryo sizes below refer to
R_GONIDIUM, R_EMBRYO, R_JUVENILE = 1.7, 8.4, 21.5
YOUNG = 0.29           # size of a hatchling relative to its final radius
N_HARM = 12
N_TEMPLATES = 5        # different cell lattices shared by all spheroids


def smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def rotation(w: np.ndarray) -> np.ndarray:
    """Rotation matrix of the rotation vector ``w``."""
    a = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if a < 1e-12:
        return np.eye(3)
    x, y, z = w / a
    c, s = math.cos(a), math.sin(a)
    t = 1.0 - c
    return np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])


def to_world(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Turn body coordinates (one vector or n x 3) by ``frame``.

    Not written with ``@``: on arrays this small Apple's BLAS can read past the end of the input.
    """
    return np.einsum("ij,...j->...i", frame, points)


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of two 3 x 3 matrices (see ``to_world`` for why it is not ``a @ b``)."""
    return np.einsum("ij,jk->ik", a, b)


def orthonormal(frame: np.ndarray) -> np.ndarray:
    """Remove the drift from right angles that many small turns add up to."""
    x, y, z = frame.T
    x = x / np.linalg.norm(x)
    y = y - np.sum(x * y) * x
    y /= np.linalg.norm(y)
    z = z - np.sum(x * z) * x - np.sum(y * z) * y
    return np.column_stack([x, y, z / np.linalg.norm(z)])


def frame_from_axis(axis: np.ndarray, roll: float = 0.0) -> np.ndarray:
    """Body frame (columns = body x, y, z in world coordinates) whose z points along ``axis``."""
    a = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, a)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    c, s = math.cos(roll), math.sin(roll)
    return np.column_stack([c * u + s * v, -s * u + c * v, a])


class Brood:
    """The gonidia / embryos / juveniles inside one mother (struct of arrays, body frame)."""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n = n
        # scattered over the posterior two thirds of the mother
        d = np.zeros((n, 3))
        for i in range(n):
            best, gap = None, -1.0
            for _ in range(14):
                z = rng.uniform(-0.93, 0.30)
                a = rng.uniform(0, 2 * np.pi)
                c = np.array([math.sqrt(1 - z * z) * math.cos(a), math.sqrt(1 - z * z) * math.sin(a), z])
                g = min((np.linalg.norm(c - d[k]) for k in range(i)), default=1.0) * rng.uniform(0.75, 1.0)
                if g > gap:
                    best, gap = c, g
            d[i] = best
        self.dir = d
        self.pos = d * 0.8                                   # units of the mother radius until grown
        self.placed = False
        self.lag = -np.sort(rng.uniform(0.0, 0.055, n))[rng.permutation(n)] if n else np.zeros(0)
        self.frame = np.stack([frame_from_axis(rng.normal(size=3), rng.uniform(0, 6.28)) for _ in range(n)]) \
            if n else np.zeros((0, 3, 3))
        self.spin_axis = rng.normal(size=(n, 3)) * [1, 1, 0.4]
        self.spin_axis /= np.linalg.norm(self.spin_axis, axis=1, keepdims=True) + 1e-9
        self.scale = np.clip(rng.normal(1.0, 0.09, n), 0.8, 1.2)
        self.seed = rng.integers(0, 1 << 31, n)
        self.child: list[Spheroid | None] = [None] * n       # exists from the first cleavage on
        self.inside = np.ones(n, bool)


class Spheroid:
    """One Volvox spheroid with its somatic cells, brood and wall damage."""

    def __init__(self, uid: int, n_cells: int, n_gonidia: int, r_max: float, age: float,
                 rng: np.random.Generator):
        self.uid = uid
        self.template: Template = make_template(n_cells, int(rng.integers(N_TEMPLATES)))
        n = len(self.template.cells)
        self.r_max = float(r_max)
        self.age = float(age)
        self.pace = float(np.clip(rng.normal(1.0, 0.07), 0.85, 1.15))
        self.pos = np.zeros(3)
        self.frame = np.eye(3)
        self.turn = np.zeros(2)                    # smooth random yaw / pitch rates
        self.pitch = 0.0                           # preferred inclination of the axis
        self.vigour = float(np.clip(rng.normal(1.0, 0.12), 0.7, 1.3))
        self.phase = float(rng.uniform(0, 2 * np.pi))    # of the slight corkscrew

        # individuality of the cells; a few have died and left a gap
        self.cell_size = np.clip(rng.normal(1.0, 0.085, n), 0.72, 1.3).astype(np.float32)
        tone = np.clip(rng.normal(1.0, 0.16, n), 0.5, 1.5)
        tone[rng.random(n) < 0.012] = 0.12
        self.cell_tone = tone.astype(np.float32)
        self.cell_depth = rng.normal(0.0, 0.8, n).astype(np.float32)           # um, uneven layer
        self.cell_axis = (rng.normal(0.0, 0.13, (n, 3))).astype(np.float32)    # sloppy alignment
        self.cell_drift = rng.normal(0.0, 1.0, (n, 3)).astype(np.float32)      # where debris goes at lysis

        amp = np.r_[np.full(5, 0.013), np.full(7, 0.0050)]
        self.harm_rest = rng.normal(0.0, 1.0, N_HARM) * amp
        self.harm_rest[2] += 0.030                 # slightly longer than wide
        self.harm = self.harm_rest.copy()
        self.harm_amp = amp

        self.brood = Brood(n_gonidia, rng)
        self.holes = np.zeros((0, 5))              # body direction (3), opening radius um, largest opening
        self.vitality = 1.0                        # 1 = green, 0 = bleached
        self.lysis = 0.0                           # 0 = intact, 1 = dissolved
        self.diving = False
        self.surfacing = False
        self.mother: Spheroid | None = None        # set while it squeezes out of its mother
        self.exit_dir = np.zeros(3)                # body frame of the mother
        self.hole_index = -1
        self.contacts = np.zeros((0, 4))           # world normal (3), depth of the dent
        self.tracked = False

    # -- appearance as a function of age ------------------------------------------------

    @property
    def axis(self) -> np.ndarray:
        return self.frame[:, 2]

    @property
    def radius(self) -> float:
        grown = YOUNG + (1.0 - YOUNG) * smooth(self.age / 0.9)
        return self.r_max * grown * (1.0 - 0.10 * (1.0 - self.vitality))

    def cell_scale(self, radius: float | None = None) -> float:
        """Somatic cell size relative to the full-grown cell (cells of juveniles touch)."""
        grown = 0.42 + 0.40 * smooth(self.age / 0.6)
        return min(grown, 0.19 * (self.radius if radius is None else radius) * self.template.spacing)

    @property
    def freedom(self) -> float:
        """0 inside the mother, 1 once the young spheroid has unfolded its own glassy coat."""
        return smooth(self.age / 0.045)

    @property
    def roughness(self) -> float:
        """Tightly packed juveniles are bumpier; the outline evens out as they swell."""
        return 1.6 - 0.6 * self.freedom

    @property
    def outline_harm(self) -> np.ndarray:
        """Harmonics of the outline, shared by the picture and the ground-truth labels."""
        return self.harm * self.roughness

    @property
    def visibility(self) -> float:
        """Contrast left by lysis and by depth (murky water)."""
        depth = smooth((self.pos[2] - ABYSS) / (0.45 * -ABYSS))
        return depth * (1.0 - smooth(self.lysis))

    @property
    def stage(self) -> str:
        if self.vitality < 0.98:
            return "senescent"
        if self.brood.n and not self.brood.inside.all():
            return "hatching"
        for limit, name in ((T_CLEAVE, "growing"), (T_INVERT, "cleaving"), (T_EXPAND, "inverting")):
            if self.age < limit:
                return name
        return "juveniles"

    def embryo_radius(self) -> np.ndarray:
        """Radii (um) of the gonidia / embryos / juveniles."""
        b = self.age + self.brood.lag
        k = self.r_max / R_REF
        out = np.empty(self.brood.n)
        for i, x in enumerate(b):
            if x < T_CLEAVE:
                r = R_GONIDIUM + (R_EMBRYO - R_GONIDIUM) * smooth(x / T_CLEAVE)
            else:
                r = R_EMBRYO + (R_JUVENILE - R_EMBRYO) * smooth((x - T_EXPAND) / (0.985 - T_EXPAND))
            out[i] = r * k * self.brood.scale[i]
        return out


@njit(cache=True, nogil=True)
def _brood_relax(pos, r, inside, want, R, h):
    """Daughters hang under the wall and shoulder each other aside inside the mother."""
    n = len(pos)
    for i in range(n):
        if not inside[i]:
            continue
        f = np.zeros(3)
        d = np.sqrt((pos[i] ** 2).sum()) + 1e-9
        shell = R - r[i] - 4.0
        for k in range(3):
            f[k] += 0.5 * (want[i, k] * shell - pos[i, k])          # tethered to where it grew
            if d > shell:
                f[k] -= 3.0 * (d - shell) * pos[i, k] / d
        for j in range(n):
            if j == i or not inside[j]:
                continue
            e = pos[i] - pos[j]
            s = np.sqrt((e ** 2).sum()) + 1e-9
            o = r[i] + r[j] + 0.6 - s
            if o > 0:
                for k in range(3):
                    f[k] += 2.0 * o * e[k] / s
        for k in range(3):
            pos[i, k] += h * f[k]


@njit(cache=True, nogil=True)
def _wrap(d, period):
    return d - period * np.round(d / period) if period > 0 else d


@njit(cache=True, nogil=True)
def _flow(x, y, z, pos, axis, R, U, spin, period, skip, out):
    """Water velocity stirred up by all spheroids (dipole of the swimmer + swirl of its spin)."""
    out[0] = out[1] = out[2] = 0.0
    for j in range(len(R)):
        if j == skip:
            continue
        dx, dy, dz = _wrap(x - pos[j, 0], period), _wrap(y - pos[j, 1], period), z - pos[j, 2]
        d2 = dx * dx + dy * dy + dz * dz
        if d2 > 16.0 * R[j] ** 2:
            continue
        d = np.sqrt(d2) + 1e-6
        q = R[j] / max(d, R[j])
        q3 = q * q * q
        fade = max(0.0, 1.0 - d / (4.0 * R[j]))
        q3 *= fade
        nx, ny, nz = dx / d, dy / d, dz / d
        ax, ay, az = axis[j, 0], axis[j, 1], axis[j, 2]
        un = U[j] * (ax * nx + ay * ny + az * nz)
        g = 0.5 * q3
        out[0] += g * (3 * un * nx - U[j] * ax)
        out[1] += g * (3 * un * ny - U[j] * ay)
        out[2] += g * (3 * un * nz - U[j] * az)
        s = 0.55 * spin[j] * q3
        out[0] += s * (ay * dz - az * dy)
        out[1] += s * (az * dx - ax * dz)
        out[2] += s * (ax * dy - ay * dx)


@njit(cache=True, nogil=True)
def swim(h, noise, pos, frame, turn, pitch, phase, R, speed, spin, light, light_gain, lit, firm, mother,
         exit_dir, free_z, well, period, dent, wander):
    """Advance all spheroids by ``len(noise)`` substeps of length ``h`` (overdamped).

    ``light`` is a unit vector towards the light per spheroid, ``firm`` (0..1) how solid it already is
    (hatchlings still squeeze past each other), ``mother[i]`` the index of the mother
    that spheroid i is still squeezing out of (-1 otherwise), ``well`` = (cx, cy, half_x, half_y,
    corner radius) or empty, ``dent[i, j]`` receives the overlap of touching spheroids.
    """
    m = len(R)
    vel, om = np.zeros((m, 3)), np.zeros((m, 3))
    flow = np.zeros(3)
    axis = np.zeros((m, 3))
    decay = np.exp(-h / 3.0)
    kick = np.sqrt(1.0 - decay * decay)
    for step in range(len(noise)):
        for i in range(m):
            for k in range(3):
                axis[i, k] = frame[i, k, 2]
        for i in range(m):
            ax, ay, az = axis[i]
            U = speed[i]
            # smooth random wander of heading and pitch, and a slight corkscrew
            for k in range(2):
                turn[i, k] = turn[i, k] * decay + kick * wander * noise[step, i, k]
            phase[i] += h * spin[i]
            yaw = turn[i, 0] + 0.05 * spin[i] * np.sin(phase[i])
            tip = 0.6 * turn[i, 1] + 0.05 * spin[i] * np.cos(phase[i]) + 0.35 * (pitch[i] - az)
            hyp = np.sqrt(ax * ax + ay * ay) + 1e-6
            om[i, 0] = tip * ay / hyp
            om[i, 1] = -tip * ax / hyp
            om[i, 2] = yaw
            # phototaxis: turn the axis towards the light, a x l
            g = light_gain[i]
            om[i, 0] += g * (ay * light[i, 2] - az * light[i, 1])
            om[i, 1] += g * (az * light[i, 0] - ax * light[i, 2])
            om[i, 2] += g * (ax * light[i, 1] - ay * light[i, 0])
            _flow(pos[i, 0], pos[i, 1], pos[i, 2], pos, axis, R, speed, spin, period, i, flow)
            u = U * (1.0 - 0.55 * lit[i])
            for k in range(3):
                vel[i, k] = u * axis[i, k] + 0.6 * flow[k]
            if not free_z[i]:                      # soft floor and ceiling of the swimming layer
                room = max(4.0, HALF_DEPTH - R[i])
                off = pos[i, 2] - LAYER
                over = abs(off) - room
                if over > 0:
                    vel[i, 2] -= 0.9 * over * np.sign(off)
            dent[i, i] = 0.0
        # contacts
        for i in range(m):
            for j in range(i + 1, m):
                linked = mother[i] == j or mother[j] == i
                dx = _wrap(pos[j, 0] - pos[i, 0], period)
                dy = _wrap(pos[j, 1] - pos[i, 1], period)
                dz = pos[j, 2] - pos[i, 2]
                d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                o = R[i] + R[j] + 2 * GEL - d
                dent[i, j] = dent[j, i] = 0.0
                if o <= 0 or linked or firm[i] * firm[j] <= 0:
                    continue
                o *= firm[i] * firm[j]
                dent[i, j] = dent[j, i] = o
                n0, n1, n2 = dx / d, dy / d, dz / d
                f = 1.1 * o + 0.03 * o * o
                bi = R[j] / (R[i] + R[j])          # the smaller one gives way
                grip = o / (o + 4.0)
                for a, b, sgn, share in ((i, j, -1.0, bi), (j, i, 1.0, 1.0 - bi)):
                    vel[a, 0] += sgn * f * n0 * 2 * share
                    vel[a, 1] += sgn * f * n1 * 2 * share
                    vel[a, 2] += sgn * f * n2 * 2 * share
                    # rolling on the partner's spinning surface: pairs orbit each other
                    w = 0.45 * grip * spin[b] * R[b] * 2 * share
                    ex, ey, ez = axis[b]
                    # surface velocity of b at the contact point, normal pointing from b to a
                    q0, q1, q2 = sgn * n0, sgn * n1, sgn * n2
                    vel[a, 0] += w * (ey * q2 - ez * q1)
                    vel[a, 1] += w * (ez * q0 - ex * q2)
                    vel[a, 2] += 0.4 * w * (ex * q1 - ey * q0)
                    # pressing head-on is unstable: the axis turns away from the obstacle
                    ax, ay, az = axis[a]
                    head = -(ax * q0 + ay * q1 + az * q2)
                    if head > 0:
                        s = 0.55 * grip * head
                        om[a, 0] += s * (ay * q2 - az * q1)
                        om[a, 1] += s * (az * q0 - ax * q2)
                        om[a, 2] += s * (ax * q1 - ay * q0) + 0.12 * grip * head * (1.0 if noise[0, a, 4] > 0 else -1.0)
        if len(well):
            for i in range(m):
                dx, dy = pos[i, 0] - well[0], pos[i, 1] - well[1]
                c = well[4]
                qx, qy = abs(dx) - (well[2] - c), abs(dy) - (well[3] - c)
                ox, oy = max(qx, 0.0), max(qy, 0.0)
                out = np.sqrt(ox * ox + oy * oy)
                sd = out + min(max(qx, qy), 0.0) - c + R[i] + GEL
                if sd > -6.0:
                    if out > 1e-9:
                        wx, wy = np.sign(dx) * ox / out, np.sign(dy) * oy / out
                    else:
                        wx, wy = (np.sign(dx), 0.0) if qx > qy else (0.0, np.sign(dy))
                    f = 1.6 * max(sd + 3.0, 0.0)
                    vel[i, 0] -= f * wx
                    vel[i, 1] -= f * wy
                    ax, ay = axis[i, 0], axis[i, 1]
                    head = ax * wx + ay * wy
                    if head > -0.2:                # swims along the wall and turns back in
                        s = ax * -wy - ay * -wx
                        om[i, 2] += 0.6 * min(1.0, (sd + 6.0) / 6.0) * (s if abs(s) > 0.15 else (0.15 if s >= 0 else -0.15))
        for i in range(m):
            p = mother[i]
            if p >= 0:
                # carried along by the mother while it squeezes through her wall
                dx = _wrap(pos[i, 0] - pos[p, 0], period)
                dy = _wrap(pos[i, 1] - pos[p, 1], period)
                dz = pos[i, 2] - pos[p, 2]
                d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
                w = min(1.0, max(0.0, (R[p] + R[i] + 2.0 - d) / (1.6 * R[i])))
                w = w * w * (3 - 2 * w)
                e = np.zeros(3)
                for k in range(3):
                    e[k] = frame[p, k, 0] * exit_dir[i, 0] + frame[p, k, 1] * exit_dir[i, 1] + frame[p, k, 2] * exit_dir[i, 2]
                sx, sy, sz = spin[p] * axis[p, 0], spin[p] * axis[p, 1], spin[p] * axis[p, 2]
                cx, cy, cz = sy * dz - sz * dy, sz * dx - sx * dz, sx * dy - sy * dx
                push = 5.0
                vel[i, 0] = (1 - w) * vel[i, 0] + w * (vel[p, 0] + cx) + push * w * e[0]
                vel[i, 1] = (1 - w) * vel[i, 1] + w * (vel[p, 1] + cy) + push * w * e[1]
                vel[i, 2] = (1 - w) * vel[i, 2] + w * (vel[p, 2] + cz) + push * w * e[2]
                g = 0.8
                om[i, 0] += g * (axis[i, 1] * e[2] - axis[i, 2] * e[1])
                om[i, 1] += g * (axis[i, 2] * e[0] - axis[i, 0] * e[2])
                om[i, 2] += g * (axis[i, 0] * e[1] - axis[i, 1] * e[0])
        for i in range(m):
            for k in range(3):
                pos[i, k] += h * vel[i, k]
                om[i, k] += spin[i] * axis[i, k]
            # rotate the frame (Rodrigues) and keep it orthonormal
            w0, w1, w2 = h * om[i, 0], h * om[i, 1], h * om[i, 2]
            a = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2) + 1e-12
            x, y, z = w0 / a, w1 / a, w2 / a
            c, s = np.cos(a), np.sin(a)
            for col in range(3):
                v0, v1, v2 = frame[i, 0, col], frame[i, 1, col], frame[i, 2, col]
                dot = (x * v0 + y * v1 + z * v2) * (1 - c)
                frame[i, 0, col] = v0 * c + (y * v2 - z * v1) * s + x * dot
                frame[i, 1, col] = v1 * c + (z * v0 - x * v2) * s + y * dot
                frame[i, 2, col] = v2 * c + (x * v1 - y * v0) * s + z * dot


@njit(cache=True, nogil=True)
def drift(h, noise, xyz, vel, kind, reach, swim_speed, pos, axis, R, U, spin, period, box, half_depth):
    """Carry debris (kind 0), bacteria (1) and unicellular algae (2) with the flow."""
    flow = np.zeros(3)
    n = len(xyz)
    keep = np.exp(-h / 1.6)
    kick = np.sqrt(1 - keep * keep)
    for i in range(n):
        _flow(xyz[i, 0], xyz[i, 1], xyz[i, 2], pos, axis, R, U, spin, period, -1, flow)
        if kind[i] == 0:
            for k in range(3):                     # Brownian: tiny, slightly persistent
                vel[i, k] = vel[i, k] * keep + kick * 0.55 * noise[i, k]
        else:
            # self-propelled: a wandering run that keeps its direction for a few seconds
            for k in range(3):
                vel[i, k] = vel[i, k] * np.exp(-h / 5.0) + np.sqrt(1 - np.exp(-2 * h / 5.0)) * swim_speed[i] * 0.6 * noise[i, k] * (0.35 if k == 2 else 1.0)
        for k in range(3):
            xyz[i, k] += h * (flow[k] + vel[i, k])
        for j in range(len(R)):                    # nothing enters a spheroid
            dx, dy, dz = _wrap(xyz[i, 0] - pos[j, 0], period), _wrap(xyz[i, 1] - pos[j, 1], period), xyz[i, 2] - pos[j, 2]
            d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
            lim = R[j] + GEL + reach[i]
            if d < lim:
                g = min(1.0, 6.0 * h) * (lim - d) / d
                xyz[i, 0] += g * dx
                xyz[i, 1] += g * dy
                xyz[i, 2] += g * dz
        off = xyz[i, 2] - LAYER
        if abs(off) > half_depth:
            xyz[i, 2] -= min(1.0, 2.0 * h) * (abs(off) - half_depth) * np.sign(off)
        if period <= 0:
            for k in range(2):
                o = abs(xyz[i, k] - box[k]) - box[2]
                if o > 0:
                    xyz[i, k] -= min(1.0, 2.0 * h) * o * np.sign(xyz[i, k] - box[k])


class Pond:
    """All spheroids and all the dirt of one sample."""

    def __init__(self, n_somatic: int, n_gonidia: int, radius: float, swim_speed: float,
                 rotation_speed: float, center: tuple[float, float], seed: int):
        self.rng = np.random.default_rng(seed)
        self.n_somatic, self.n_gonidia = int(n_somatic), int(n_gonidia)
        self.radius = float(radius)
        self.swim_speed, self.rotation_speed = float(swim_speed), float(rotation_speed)
        self.center = np.array(center, float)
        self.period = PERIOD
        self.well: np.ndarray = np.zeros(0)
        self.capacity = CAPACITY
        self.activity = 1.0                        # smoothed temperature factor of the flagella
        self.light_points = np.zeros((0, 3))       # x, y, weight of lit places
        self.light_cell = 1.0                      # um^2 represented by one of these points
        self.light_target = 0.0                    # 1 while a light pattern is projected
        self.light_level = 0.0                     # the eyespots adapt to it within a second
        self.beat = 0.0                            # apparent phase of the flagellar stroke
        self.next_uid = 0
        self.spheroids: list[Spheroid] = []
        self._populate()
        self._scatter_debris()

    # -- set-up -------------------------------------------------------------------------

    def _new(self, r_max: float, age: float, n_gonidia: int | None = None) -> Spheroid:
        rng = self.rng
        n = self.n_gonidia if n_gonidia is None else n_gonidia
        s = Spheroid(self.next_uid, self.n_somatic, n, r_max, age, rng)
        self.next_uid += 1
        a = rng.uniform(0, 2 * np.pi)
        s.pitch = float(rng.uniform(-0.15, 0.25)) if rng.random() < 0.75 else 0.85   # some hover upright
        z = min(0.97, s.pitch)
        s.frame = frame_from_axis(np.array([math.cos(a) * math.sqrt(1 - z * z), math.sin(a) * math.sqrt(1 - z * z), z]),
                                  rng.uniform(0, 6.28))
        self._settle_brood(s)
        self._conceive(s)
        return s

    @staticmethod
    def _settle_brood(s: Spheroid) -> None:
        b = s.brood
        if not b.n:
            return
        r = s.embryo_radius()
        if not b.placed:
            b.pos = b.dir * (s.radius - r - 4.0)[:, None]
            b.placed = True
            for _ in range(60):
                _brood_relax(b.pos, r, b.inside, b.dir, s.radius, 0.1)

    def _vary_gonidia(self, rng: np.random.Generator | None = None) -> int:
        return max(1, self.n_gonidia + int((rng or self.rng).integers(-2, 3))) if self.n_gonidia else 0

    def _conceive(self, mother: Spheroid) -> None:
        """Give every embryo that starts to cleave the cells it will have as a juvenile."""
        b = mother.brood
        for i in range(b.n):
            if b.child[i] is None and b.inside[i] and mother.age + b.lag[i] >= T_CLEAVE - 0.01:
                rng = np.random.default_rng(int(b.seed[i]))
                r_max = R_JUVENILE * mother.r_max / R_REF * b.scale[i] / YOUNG
                b.child[i] = Spheroid(-1, self.n_somatic, self._vary_gonidia(rng), r_max, 0.0, rng)
                self._settle_brood(b.child[i])

    def _populate(self) -> None:
        """One spheroid in the middle, a mother about to hatch and an embryo in cleavage nearby."""
        rng = self.rng
        age0 = 0.80
        grown = YOUNG + (1 - YOUNG) * smooth(age0 / 0.9)
        main = self._new(self.radius / grown, age0, self.n_gonidia)
        main.pos[:] = [*self.center, LAYER - 3.0]
        main.pace = 1.0
        main.pitch = 0.1
        main.frame = frame_from_axis(to_world(rotation(np.array([0, 0, rng.uniform(-0.5, 0.5)])).T, np.array([1.0, 0.45, 0.1])),
                                     rng.uniform(0, 6.28))
        main.tracked = True
        if main.brood.n:                           # a juvenile near the focus lies close to the middle
            p = main.pos + to_world(main.frame, main.brood.pos)
            i = int(np.argmin(np.abs(p[:, 2]) + 0.2 * np.hypot(*(p[:, :2] - self.center).T)))
            d = p[i, :2] - self.center
            main.pos[:2] -= d * (1.0 - min(1.0, 14.0 / (np.hypot(*d) + 1e-6))) * 0.8
        self.spheroids = [main]
        ages = [0.925, 0.355, 0.07, 0.62]
        ages += list((np.arange(self.capacity - 5) + rng.uniform(0.2, 0.8, self.capacity - 5)) / (self.capacity - 5))
        a0 = rng.uniform(0, 2 * np.pi)
        for k, age in enumerate(ages):
            s = self._new(self.radius / grown * float(np.clip(rng.normal(0.97, 0.09), 0.75, 1.15)), age, self._vary_gonidia())
            for attempt in range(400):
                if k < 3 and attempt < 120:       # these three are in the first field of view
                    a = a0 + k * 2.1 + rng.uniform(-0.5, 0.5)
                    d = main.radius + s.radius + rng.uniform(14, 70)
                    s.pos[:2] = self.center + [d * math.cos(a), d * math.sin(a)]
                else:
                    s.pos[:2] = self.center + rng.uniform(-0.5, 0.5, 2) * PERIOD
                s.pos[2] = LAYER + rng.uniform(-1, 1) * max(6.0, 0.7 * (HALF_DEPTH - s.radius))
                if self._clear(s, 10.0):
                    self.spheroids.append(s)
                    break

    def enclose(self, boundary) -> None:
        """Put the pond into a well: walls instead of a periodic pond.

        Wells wider than the pond keep the animals in the middle, where the lamp shines.
        """
        half = 0.5 * PERIOD
        hx, hy = min(float(boundary.half_x), half), min(float(boundary.half_y), half)
        corner = min(hx, hy) if boundary.circular else min(float(boundary.corner_radius), hx, hy)
        self.period = 0.0
        self.center = np.array([boundary.center_x, boundary.center_y])
        self.well = np.array([*self.center, hx, hy, corner])
        old, self.spheroids = self.spheroids, []
        room = np.pi * hx * hy / PERIOD ** 2
        self.capacity = max(1, int(round(CAPACITY * min(1.0, 1.25 * room))))
        for s in sorted(old, key=lambda s: not s.tracked):
            reach = min(hx, hy) - s.radius - GEL - 8.0
            if len(self.spheroids) >= self.capacity or reach < 0.0:
                continue
            for _ in range(200):
                if self._clear(s, 6.0) and np.hypot(*(s.pos[:2] - self.center)) < reach:
                    self.spheroids.append(s)
                    break
                a, d = self.rng.uniform(0, 2 * np.pi), reach * math.sqrt(self.rng.random())
                s.pos[:2] = self.center + [d * math.cos(a), d * math.sin(a)]
        if not self.spheroids:                     # a tiny well still holds one spheroid
            s = min(old, key=lambda s: not s.tracked)
            s.pos[:2] = self.center
            self.spheroids = [s]
        self.dirt_xyz[:, :2] = self.center + (self.dirt_xyz[:, :2] - self.center) * min(1.0, hx / half)

    def _clear(self, s: Spheroid, gap: float) -> bool:
        for o in self.spheroids:
            if o is s:
                continue
            d = s.pos - o.pos
            d[:2] = [_wrap(float(d[0]), self.period), _wrap(float(d[1]), self.period)]
            if np.linalg.norm(d[:2]) < s.radius + o.radius + 2 * GEL + gap:
                return False
        return True

    def _scatter_debris(self) -> None:
        rng = self.rng
        n_grain, n_bact, n_alga, n_floc = 420, 110, 14, 26
        n = n_grain + n_bact + n_alga + n_floc
        self.dirt_xyz = np.column_stack([rng.uniform(-0.5, 0.5, (n, 2)) * PERIOD + self.center,
                                         LAYER + rng.uniform(-1, 1, n) * (HALF_DEPTH + 25)])
        self.dirt_vel = np.zeros((n, 3))
        self.dirt_kind = np.r_[np.zeros(n_grain, int), np.ones(n_bact, int), np.full(n_alga, 2), np.full(n_floc, 3)]
        self.dirt_size = np.r_[np.clip(rng.lognormal(-1.15, 0.50, n_grain), 0.14, 1.0),
                               rng.uniform(0.16, 0.22, n_bact), rng.uniform(1.0, 1.45, n_alga), np.ones(n_floc)]
        self.dirt_tone = np.r_[rng.uniform(0.35, 1.3, n_grain) * np.where(rng.random(n_grain) < 0.25, -0.5, 1.0),
                               rng.uniform(0.5, 0.9, n_bact), rng.uniform(0.7, 1.1, n_alga), rng.uniform(0.5, 1.1, n_floc)]
        self.dirt_speed = np.r_[np.zeros(n_grain), rng.uniform(5, 11, n_bact), rng.uniform(9, 14, n_alga), np.zeros(n_floc)]
        self.dirt_turn = rng.normal(0, 0.05, (n, 3))
        self.dirt_angle = rng.uniform(0, 6.28, n)
        self.dirt_reach = np.full(n, 1.5)          # um, how close its middle gets to a spheroid
        moving = self.dirt_speed > 0
        self.dirt_vel[moving] = rng.normal(size=(moving.sum(), 3)) * self.dirt_speed[moving, None] * [0.6, 0.6, 0.2]
        self.dirt_axis = self.dirt_vel + [1e-6, 0.0, 0.0]            # long axis of the swimmers
        self.dirt_axis /= np.linalg.norm(self.dirt_axis, axis=1, keepdims=True)
        # flocs: loose random clusters of mucus, dead cells and grains; some are cyanobacterial threads
        self.flocs = []
        for i in range(n_floc):
            if i % 4 == 3:
                m = int(rng.integers(16, 46))
                bend = np.cumsum(np.cumsum(rng.normal(0, 0.012, m)) + rng.normal(0, 0.015))
                p = np.cumsum(np.column_stack([np.cos(bend), np.sin(bend), 0.15 * np.sin(bend)]) * 2.2, 0)
                rad = np.full(m, 1.18) * rng.uniform(0.93, 1.07, m)
                rad[int(rng.integers(3, m - 3))] = 1.6       # a heterocyst
                tone, green = rng.uniform(1.1, 1.5, m), np.full(m, 0.55)
            else:
                m = int(rng.integers(20, 130))
                p = [np.zeros(3)]
                for _ in range(m - 1):
                    p.append(p[int(rng.integers(max(0, len(p) - 22), len(p)))] + rng.normal(0, 1.6, 3))
                p = np.array(p) * [1.25, 0.9, 0.7]
                rad = np.clip(rng.lognormal(-0.75, 0.55, m), 0.18, 1.7)
                tone = rng.uniform(0.4, 1.7, m) * np.where(rng.random(m) < 0.2, -0.6, 1.0)
                green = np.where(rng.random(m) < 0.10, 0.8, 0.03)
            self.flocs.append((p - p.mean(0), rad, tone, green))
            self.dirt_reach[n - n_floc + i] = 0.7 * np.linalg.norm(p - p.mean(0), axis=1).max()

    # -- time ---------------------------------------------------------------------------

    def step(self, dt: float, activity: float, growth: float, max_h: float = 0.1) -> None:
        """Advance everything by ``dt`` seconds; the substep keeps the result independent of dt."""
        left = float(dt)
        while left > 1e-9:
            chunk = min(left, 2.0 * max_h)
            self.activity += (activity - self.activity) * (1.0 - math.exp(-chunk / 1.5))
            self.light_level += (self.light_target - self.light_level) * (1.0 - math.exp(-chunk / 0.8))
            # 30 beats/s sampled by a video camera look like a slow, regular stroke
            self.beat = (self.beat + 5.0 * chunk * self.activity) % (200.0 * math.pi)
            self._live(chunk, growth)
            self._move(chunk, max(1, int(math.ceil(chunk / max_h - 1e-6))))
            left -= chunk

    def _live(self, h: float, growth: float) -> None:
        rng = self.rng
        born = []
        here = [s for s in self.spheroids if not s.diving and s.vitality > 0.98]
        crowded = len(here) - self.capacity
        # projected area of the spheroids relative to that of a well-mixed population
        filled = sum(s.r_max ** 2 if s.surfacing else s.radius ** 2 for s in here) / (self.capacity * 0.55 * self.radius ** 2)
        for s in self.spheroids:
            waiting = bool(s.brood.inside.any())
            if s.vitality > 0.98 and (s.age < 1.0 or waiting):
                s.age += h * growth * s.pace / CYCLE
            # the shape breathes a little and gets crumpled in a dying spheroid
            limp = 1.0 + 5.0 * (1.0 - s.vitality)
            s.harm += (s.harm_rest * limp - s.harm) * h / 6.0 + rng.normal(0, 1, N_HARM) * s.harm_amp * 0.35 * math.sqrt(2 * h / 9.0)
            b = s.brood
            if b.n:
                self._conceive(s)
                r = s.embryo_radius()
                _brood_relax(b.pos, r, b.inside, b.dir, s.radius, h)
                phase = s.age + b.lag
                for i in np.flatnonzero(b.inside):
                    w = 0.02 + 0.55 * smooth((phase[i] - T_SPIN) / 0.12) * self.activity
                    b.frame[i] = compose(rotation(b.spin_axis[i] * w * h), b.frame[i])
                    if phase[i] >= T_HATCH and s.lysis <= 0:
                        born.append((s, i))
            if s.holes.size:                       # holes close again, but never completely
                s.holes[:, 3] += (0.45 * s.holes[:, 4] - s.holes[:, 3]) * h / 14.0
            done = b.n > 0 and not b.inside.any() and not any(c.mother is s for c in self.spheroids)
            if done or (b.n == 0 and s.age >= 1.0) or s.vitality < 0.999:
                s.vitality = max(0.0, s.vitality - h / 26.0)
                if s.vitality < 0.55:
                    s.lysis = min(1.0, s.lysis + h / 34.0)
        for mother, i in born:
            self.spheroids.append(self._hatch(mother, i))
        gone = [s for s in self.spheroids if s.lysis >= 1.0 or (s.diving and s.pos[2] <= ABYSS)]
        if gone:
            self.spheroids = [s for s in self.spheroids if s not in gone]
            for s in gone:
                if s.tracked and self.spheroids:   # follow the nearest one that lives on
                    alive = [o for o in self.spheroids if not o.diving and o.vitality > 0.98] or self.spheroids
                    min(alive, key=lambda o: self._distance(o, s)).tracked = True
        if crowded > 0:
            young = [s for s in self.spheroids if 0.012 < s.age < 0.3 and s.mother is None and not s.diving and not s.tracked]
            if young and rng.random() < 1.0 - math.exp(-h * 0.25 * crowded):
                s = young[int(rng.integers(len(young)))]
                s.diving, s.pitch = True, -0.93
        if filled < 0.85 and rng.random() < 1.0 - math.exp(-h * 0.6 * (0.85 - filled)):
            # after a wave of births the pond is full of hatchlings: older ones come up from below
            s = self._new(self.radius * float(rng.uniform(1.0, 1.2)), float(rng.uniform(0.35, 0.9)), self._vary_gonidia())
            s.pos[:] = [*(self.center + rng.uniform(-0.5, 0.5, 2) * (PERIOD if self.period else 300.0)), ABYSS + 1.0]
            s.pitch, s.surfacing = 0.9, True
            s.frame = frame_from_axis(np.array([0.3, 0.1, 0.9]), 0.0)
            self.spheroids.append(s)
        for s in self.spheroids:
            if s.surfacing and s.pos[2] > LAYER - 5:
                s.surfacing, s.pitch = False, 0.1

    def _distance(self, a: Spheroid, b: Spheroid) -> float:
        return math.hypot(_wrap(float(a.pos[0] - b.pos[0]), self.period), _wrap(float(a.pos[1] - b.pos[1]), self.period))

    def _hatch(self, mother: Spheroid, i: int) -> Spheroid:
        """Turn juvenile ``i`` into a free spheroid that starts to squeeze out through the wall."""
        b = mother.brood
        b.inside[i] = False
        child = b.child[i]
        b.child[i] = None
        child.uid = self.next_uid
        self.next_uid += 1
        child.pos = mother.pos + to_world(mother.frame, b.pos[i])
        child.frame = compose(mother.frame, b.frame[i])
        child.pitch = float(self.rng.uniform(-0.3, 0.3))
        child.mother = mother
        child.exit_dir = b.pos[i] / (np.linalg.norm(b.pos[i]) + 1e-9)
        mother.holes = np.vstack([mother.holes, [*child.exit_dir, 0.0, 0.0]])
        child.hole_index = len(mother.holes) - 1
        return child

    def _light_on(self, s: Spheroid) -> tuple[np.ndarray, float, float]:
        """(direction to the light, pull, how strongly the spheroid itself is lit)."""
        p = self.light_points
        if self.light_level < 1e-3 or not len(p):
            return np.zeros(3), 0.0, 0.0
        dx, dy = p[:, 0] - s.pos[0], p[:, 1] - s.pos[1]
        if self.period:
            dx -= self.period * np.round(dx / self.period)
            dy -= self.period * np.round(dy / self.period)
        d2 = dx * dx + dy * dy
        w = p[:, 2] * np.sqrt(d2) / (d2 + 60.0 ** 2) ** 1.5
        d = np.sqrt(d2) + 1e-9
        gx, gy, total = float((w * dx / d).sum()), float((w * dy / d).sum()), float(w.sum()) + 1e-12
        n = math.hypot(gx, gy)
        sigma2 = (0.6 * s.radius + 8.0) ** 2
        lit = min(1.0, float((p[:, 2] * np.exp(-0.5 * d2 / sigma2)).sum()) * self.light_cell / (2 * math.pi * sigma2))
        # light from all sides does not steer
        pull = self.light_level * min(1.0, 1.4 * n / total)
        return np.array([gx, gy, 0.0]) / (n + 1e-12), pull, lit * self.light_level

    def _move(self, dt: float, n_sub: int) -> None:
        sp = self.spheroids
        m = len(sp)
        if not m:
            return
        index = {id(s): i for i, s in enumerate(sp)}
        pos = np.array([s.pos for s in sp])
        frame = np.array([s.frame for s in sp])
        turn = np.array([s.turn for s in sp])
        phase = np.array([s.phase for s in sp])
        R = np.array([s.radius for s in sp])
        alive = np.array([max(0.0, 2.0 * s.vitality - 1.0) for s in sp]) * self.activity
        vig = np.array([s.vigour for s in sp])
        rel = R / R_REF
        speed = self.swim_speed * alive * vig * (0.55 + 0.45 * np.minimum(rel, 1.4)) * np.array([1.6 if s.diving or s.surfacing else 1.0 for s in sp])
        spin = self.rotation_speed * alive * vig * np.minimum(rel, 2.0) ** -0.8
        light = np.zeros((m, 3))
        gain, lit = np.zeros(m), np.zeros(m)
        for i, s in enumerate(sp):
            light[i], gain[i], lit[i] = self._light_on(s)
        speed *= 1.0 + 0.6 * gain                  # they hurry once they have found the direction
        gain *= LIGHT_TURN * alive * np.array([0.0 if s.diving or s.surfacing else 1.0 for s in sp])
        pitch = np.array([s.pitch for s in sp]) * (1.0 - 0.8 * np.minimum(1.0, gain))
        firm = np.array([smooth(s.age / 0.03) for s in sp])
        mother = np.array([index.get(id(s.mother), -1) if s.mother is not None else -1 for s in sp])
        exit_dir = np.array([s.exit_dir for s in sp])
        free_z = np.array([s.diving or s.surfacing or s.vitality < 0.98 for s in sp])
        dent = np.zeros((m, m))
        h = dt / n_sub
        axis = frame[:, :, 2].copy()
        swim(h, self.rng.standard_normal((n_sub, m, 5)), pos, frame, turn, pitch, phase, R, speed, spin,
             light, gain, lit, firm, mother, exit_dir, free_z, self.well, self.period, dent, 0.13)
        for i, s in enumerate(sp):
            if s.vitality < 0.98:
                pos[i, 2] -= dt * 2.2 * (1.0 - s.vitality)            # a dead spheroid sinks
            s.pos, s.frame, s.turn, s.phase = pos[i], orthonormal(frame[i]), turn[i], float(phase[i])
        for i, s in enumerate(sp):
            rows = []
            for j in np.flatnonzero(dent[i] > 0):
                n = pos[j] - pos[i]
                n[:2] = [_wrap(float(n[0]), self.period), _wrap(float(n[1]), self.period)]
                d = np.linalg.norm(n)
                o = max(0.0, R[i] + R[j] + 2 * GEL - d) * firm[i] * firm[j]
                rows.append([*(n / d), o * R[i] / (R[i] + R[j])])
            s.contacts = np.array(rows).reshape(-1, 4)
            if s.mother is not None:
                self._widen_hole(s)
        speed_kind = self.dirt_speed * self.activity
        kind = np.where(self.dirt_kind == 3, 0, self.dirt_kind)
        drift(dt, self.rng.standard_normal((len(kind), 3)), self.dirt_xyz, self.dirt_vel, kind, self.dirt_reach, speed_kind, pos,
              axis, R, speed, spin, self.period, np.array([*self.center, 0.5 * PERIOD]), HALF_DEPTH + 25.0)
        self.dirt_angle += dt * self.dirt_turn[:, 0]
        # a swimmer's body turns into its direction of travel with some inertia, it never shivers
        pull = self.dirt_vel / (0.6 * np.maximum(self.dirt_speed, 1.0))[:, None]
        axis = self.dirt_axis + (1.0 - math.exp(-dt / 0.6)) * pull
        self.dirt_axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)

    def _widen_hole(self, child: Spheroid) -> None:
        mother = child.mother
        d = child.pos - mother.pos
        dist = float(np.linalg.norm(d))
        rc, rm = child.radius, mother.radius
        cut = rc * rc - (rm - dist) ** 2
        hole = mother.holes[child.hole_index]
        if cut > 0:
            need = math.sqrt(cut) + 1.5 * min(1.0, cut / 20.0)
            hole[3] = max(hole[3], need)
            hole[4] = max(hole[4], hole[3])
        if dist > rm + rc + 2 * GEL + 1.0:
            child.mother = None
