"""Excitation, calcium and contraction of the culture, cell by cell.

Every cell is one excitable unit; the gap-junction graph of the tissue couples them:

  action potential   Aliev-Panfilov kinetics (threshold, plateau, refractory period).
                     Waves, collisions, block at passive patches and capture by faster
                     pacemakers all emerge from it.
  calcium            released from a finite store: fast rise, slow decay.  A premature
                     beat finds a half-filled store and comes out weak, the beat after
                     a pause comes out strong.
  force              follows calcium with cooperative activation, builds up faster than
                     it relaxes.
  displacement       elastic equilibrium of the whole sheet on its substrate under the
                     active stress of all cells, solved exactly in Fourier space.

Time is in seconds; results do not depend on how a time span is cut into steps.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy import fft as sfft

from .tissue import ATLAS_PX, CM

# Columns of the state matrix
U, V, STORE, CA, ACT, FORCE, LAG = range(7)
# Columns of the parameter matrix
P_KIND, P_LOAD, P_DECAY, P_RELEASE, P_GAIN = range(5)
# Entries of the clock vector: phases, current periods and counters of the impulse sources
PM_PHASE, PM_JIT, EC_PHASE, EC_LEFT, EC_QUIET, LT_PHASE, N_PM, N_EC, N_LT, K_JIT, T_PULSE_PM, T_PULSE_EC, \
    T_PULSE_LT, PM_PREV, EC_PREV = range(15)
N_CLOCK = 15

TAU = 80.0            # action-potential time units per second
H_MAX = 0.001         # longest internal substep (s); every usual frame time is a
                      # whole multiple of it, so the step size cannot shift the beat
PULSE = 0.018         # duration of the depolarising current at an impulse source (s)


@njit(nogil=True, cache=True)
def advance(state, par, ptr, nbr, g, pm, ec, light, clock, jitter, span,
            coupling, pm_rate, ec_rate, light_rate, ectopic, ec_gain, speed_up):
    """Advance all cells by ``span`` seconds.

    ``pm`` / ``ec``: indices of the pacemaker / ectopic cells, ``light``: lit fraction per cell.
    ``ec_gain`` couples calcium to force, ``speed_up`` accelerates calcium removal and relaxation.
    """
    n = state.shape[0]
    n_sub = max(1, int(math.ceil(span / H_MAX - 1e-9)))
    h = span / n_sub
    dtau = h * TAU
    du = np.empty(n)
    n_jit = jitter.shape[0]
    any_light = False
    for i in range(n):
        if light[i] > 0.0:
            any_light = True
    for _ in range(n_sub):
        # ── Impulse sources ──
        # The clock of a source restarts whenever its cell is activated — by itself or
        # by a wave that arrives first.  So the fastest source captures the rest, and a
        # premature beat delays the next spontaneous one (overdrive suppression).
        for src in range(2):
            cells = pm if src == 0 else ec
            ph = PM_PHASE if src == 0 else EC_PHASE
            prev = PM_PREV if src == 0 else EC_PREV
            pulse = T_PULSE_PM if src == 0 else T_PULSE_EC
            if clock[pulse] > 0.0:
                clock[pulse] -= h
            u_src = state[cells[0], U] if cells.shape[0] else 0.0
            # Only a wave that arrives well after the last beat restarts the clock; the
            # source's own upstroke, a few ms behind its own stimulus, must not.
            if clock[prev] < 0.6 <= u_src and clock[ph] > 0.15:
                clock[ph] = 0.0
            clock[prev] = u_src
        clock[PM_PHASE] += h * pm_rate * (1.0 + 0.07 * clock[PM_JIT])
        if clock[PM_PHASE] >= 1.0:
            clock[PM_PHASE] -= 1.0
            clock[T_PULSE_PM] = PULSE
            clock[N_PM] += 1.0
            k = int(clock[K_JIT])
            clock[PM_JIT] = 0.6 * clock[PM_JIT] + 0.8 * jitter[k % n_jit]
            clock[K_JIT] = k + 1
        if ectopic:
            # Triggered activity comes in runs separated by quiet stretches
            if clock[EC_LEFT] <= 0.0:
                clock[EC_QUIET] -= h
                if clock[EC_QUIET] <= 0.0:
                    k = int(clock[K_JIT])
                    clock[EC_LEFT] = float(3 + int(abs(jitter[k % n_jit]) * 3.2))
                    clock[EC_QUIET] = 7.0 + 4.5 * abs(jitter[(k + 1) % n_jit])
                    clock[K_JIT] = k + 2
                    clock[EC_PHASE] = 0.9
            else:
                clock[EC_PHASE] += h * ec_rate
                if clock[EC_PHASE] >= 1.0:
                    clock[EC_PHASE] -= 1.0
                    clock[EC_LEFT] -= 1.0
                    clock[T_PULSE_EC] = PULSE
                    clock[N_EC] += 1.0
        if any_light:
            clock[LT_PHASE] += h * light_rate
            if clock[LT_PHASE] >= 1.0:
                clock[LT_PHASE] -= 1.0
                clock[T_PULSE_LT] = PULSE
                clock[N_LT] += 1.0
        else:
            clock[LT_PHASE] = 1.0          # the first light fires at once
        if clock[T_PULSE_LT] > 0.0:
            clock[T_PULSE_LT] -= h

        # ── Membrane ──
        for i in range(n):
            u, v = state[i, U], state[i, V]
            flow = 0.0
            for k in range(ptr[i], ptr[i + 1]):
                flow += g[k] * (state[nbr[k], U] - u)
            flow *= coupling / par[i, P_LOAD]
            if par[i, P_KIND] == CM:
                du[i] = flow - 8.0 * u * (u - 0.12) * (u - 1.0) - u * v
                eps = 0.006 + 0.11 * v / (u + 0.30)
                state[i, V] = v + dtau * eps * (-v - 8.0 * u * (u - 1.12))
            else:
                du[i] = flow - 0.5 * u       # passive: a load, not a source
        if clock[T_PULSE_PM] > 0.0:
            for k in range(pm.shape[0]):
                du[pm[k]] += 1.2 * (1.0 - state[pm[k], U])
        if clock[T_PULSE_EC] > 0.0:
            for k in range(ec.shape[0]):
                du[ec[k]] += 1.2 * (1.0 - state[ec[k], U])
        if clock[T_PULSE_LT] > 0.0:
            for i in range(n):
                if light[i] > 0.0 and par[i, P_KIND] == CM:
                    du[i] += 1.6 * light[i] * (1.0 - state[i, U])

        # ── Calcium and force ──
        for i in range(n):
            u = state[i, U] + dtau * du[i]
            state[i, U] = 0.0 if u < 0.0 else (1.2 if u > 1.2 else u)
            if par[i, P_KIND] != CM:
                continue
            gate = u * u / (u * u + 0.20)
            store, ca = state[i, STORE], state[i, CA]
            flux = par[i, P_RELEASE] * gate * gate * store
            state[i, STORE] = store + h * (2.6 * speed_up * (1.0 - store) * (1.0 - 0.8 * gate) - flux)
            state[i, CA] = ca + h * (1.55 * par[i, P_GAIN] * flux - ca * speed_up / par[i, P_DECAY])
            c2 = ca * ca
            goal = ec_gain * c2 / (c2 + 0.12)
            act = state[i, ACT]
            state[i, ACT] = act + h * (goal - act) * (15.0 if goal > act else 10.0 * speed_up)
            state[i, FORCE] += h * 22.0 * (state[i, ACT] - state[i, FORCE])
            state[i, LAG] += h * 9.0 * (state[i, FORCE] - state[i, LAG])


def neighbour_lists(i, j, g, n):
    """Symmetric compressed neighbour lists of the contact graph."""
    a, b = np.concatenate([i, j]), np.concatenate([j, i])
    w = np.concatenate([g, g])
    o = np.argsort(a, kind="stable")
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, a + 1, 1)
    return np.cumsum(ptr), b[o].astype(np.int64), w[o].astype(np.float64)


class ElasticSheet:
    """Displacement of the layer for given cell forces.

    Isotropic linear elasticity on a torus with springs to the substrate:
    ``mu lap(u) + (lam + mu) grad(div u) - k u + div(S) = 0`` with the active stress
    ``S = force * weight * (f x f)`` along each cell's fibril axis ``f``.
    """

    M = 128                 # grid nodes per edge
    PULL = 46.0             # um over which a contraction drags the surroundings along
    STRESS = 0.34           # active stress / stiffness of a cell of unit strength

    def __init__(self, tissue: dict):
        world, cells = tissue["world"], tissue["cells"]
        m, k = self.M, 2 * self.M
        self.world = world
        stride = tissue["label"].shape[0] // k
        off = stride // 2
        lab = tissue["label"][off::stride, off::stride][:k, :k]
        depth = tissue["depth"][off::stride, off::stride][:k, :k]
        self._lab = lab
        d = np.clip((depth - 0.4) / 2.8, 0.0, 1.0)      # fibrils end before the cell border
        w = np.concatenate([[0.0], cells["strength"]])[lab] * d
        th = np.concatenate([[0.0], cells["theta"]])[lab]
        c, s = np.cos(th), np.sin(th)
        self._w = np.stack([w * c * c, w * s * s, w * c * s]).astype(np.float32) * self.STRESS
        self._axis = np.stack([self._half(w * c * c), self._half(w * s * s), self._half(w * c * s)])
        self._zone = float(self._half(w).mean())
        q = 2.0 * np.pi * np.fft.fftfreq(m, d=world / m)
        self._kx = q[None, : m // 2 + 1].copy()
        self._kx[0, -1] = 0.0                            # the Nyquist mode has no direction
        self._ky = q[:, None].copy()
        self._ky[m // 2, 0] = 0.0
        k2 = self._kx ** 2 + self._ky ** 2
        self._shear = 1.0 / (k2 + self.PULL ** -2)
        self._comp = 1.5 / (2.5 * k2 + self.PULL ** -2)

    @staticmethod
    def _half(a):
        return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])

    def solve(self, force: np.ndarray):
        """Displacement ``ux, uy`` (um) and its divergence on the grid."""
        f = np.concatenate([[0.0], force]).astype(np.float32)[self._lab]
        sxx, syy, sxy = (sfft.rfft2(self._half(f * w)) for w in self._w)
        kx, ky = self._kx, self._ky
        bx, by = 1j * (kx * sxx + ky * sxy), 1j * (kx * sxy + ky * syy)
        kb = (kx * bx + ky * by) * self._comp
        hx, hy = (bx - kx * kb) * self._shear, (by - ky * kb) * self._shear
        shape = (self.M, self.M)
        out = [sfft.irfft2(a, s=shape).astype(np.float32) for a in (hx, hy, 1j * (kx * hx + ky * hy))]
        self._hat = (hx, hy)
        return out

    def fibre_strain(self) -> float:
        """Mean strain along the fibrils for the last solution (< 0: shortened)."""
        hx, hy = self._hat
        kx, ky = self._kx, self._ky
        shape = (self.M, self.M)
        exx, eyy, exy = (sfft.irfft2(a, s=shape) for a in (1j * kx * hx, 1j * ky * hy, 1j * (ky * hx + kx * hy)))
        a = self._axis
        return float((a[0] * exx + a[1] * eyy + a[2] * exy).mean() / max(self._zone, 1e-9))
