"""Kernels that move the culture forward in fixed ticks.

All dynamics run on internal clocks (``H_FAST`` for membrane and calcium, ``H_SLOW`` for
everything that moves).  ``NeuronSim.step(dt)`` executes as many ticks as fit into ``dt`` and
keeps the remainder, so ten steps of 0.1 s and one step of 1 s give the same culture.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

H_FAST = 0.02            # s
H_SLOW = 0.05            # s
HISTORY = 64             # ticks of spike history (dendritic delays, synaptic delays)

# Indices into the state of the rest of the dish, see ``membrane``
POP_AGE, POP_AMP, POP_REST, POP_KICK = 0, 1, 2, 3


@njit(cache=True)
def membrane(rng, n_ticks, head, t0, v, w, ge, gi, refr, depot, up_t, up_a, noise, pop, part, lag,
             syn_e, syn_i, spikes, weight, delay, inhibitory, ca, g, light, last_spike,
             freq, ttx, gaba, boost, tf, enabled, synapses, log_t, log_i, log_new, n_log):
    """Adaptive integrate-and-fire neurons embedded in a large, unseen network.

    The culture outside the field is one excitable population: it recovers for some seconds
    after each burst and then ignites at random, which gives the irregular network bursts of
    a real dish.  Visible neurons take part to varying degrees, also fire on their own, and
    talk to each other through depressing synapses.
    """
    n = v.shape[0]
    h = H_FAST
    for tick in range(n_ticks):
        k = (head + tick) % HISTORY
        t = t0 + (tick + 1) * h
        alive = (1.0 - ttx) if enabled else 0.0
        # The rest of the dish
        pop[POP_REST] += (1.0 - pop[POP_REST]) * h * tf / (6.0 - 2.4 * gaba)
        if pop[POP_AGE] < 0.0:
            ready = max(0.0, (pop[POP_REST] - 0.62) / 0.38)
            p = (0.40 + 0.5 * gaba + 0.25 * boost) * ready * ready * h * tf * alive * alive
            p += 0.012 * pop[POP_KICK] * ready * (1.0 + 2.0 * gaba)
            if freq > 0.0 and rng.random() < p * min(1.0, freq / 0.05):
                pop[POP_AGE] = 0.0
                pop[POP_AMP] = (0.80 + 0.45 * rng.random()) * pop[POP_REST] * (1.0 + 0.7 * gaba) * alive
                pop[POP_REST] *= 0.18
                for i in range(n):
                    q = 0.95 + 0.42 * rng.standard_normal()
                    part[i] = min(1.7, max(0.05 + 0.9 * gaba, q))
                    lag[i] = 0.16 * rng.random()
        else:
            pop[POP_AGE] += h
            if pop[POP_AGE] > 0.6 + 5.0 * 0.32 * (1.0 + 0.9 * gaba):
                pop[POP_AGE] = -1.0
        pop[POP_KICK] = 0.0
        for i in range(n):
            ge[i] = ge[i] * (1.0 - h / 0.09) + syn_e[i, k]
            gi[i] = gi[i] * (1.0 - h / 0.16) + syn_i[i, k]
            syn_e[i, k] = syn_i[i, k] = 0.0
            spikes[i, k] = 0.0
            drive = 0.0
            if pop[POP_AGE] >= 0.0:
                a = pop[POP_AGE] - lag[i]
                if a > 0.0:
                    env = (1.0 - math.exp(-a / 0.07)) * math.exp(-a / (0.32 * (1.0 + 0.9 * gaba)))
                    drive += 2.9 * pop[POP_AMP] * part[i] * env
            # Private up-states: a few spikes without the rest of the network
            up_t[i] -= h
            if up_t[i] <= 0.0 and rng.random() < freq * (1.0 + 0.8 * inhibitory[i]) * (1.0 + 0.6 * boost) * h * tf * alive:
                up_t[i] = 0.06 + 0.16 * rng.random()
                up_a[i] = 1.5 + 0.7 * rng.random()
            if up_t[i] > 0.0:
                drive += up_a[i]
            noise[i] += -noise[i] * h / 0.05 + 0.28 * math.sqrt(2.0 * h / 0.05) * rng.standard_normal()
            drive += 0.55 * noise[i] * alive + 2.1 * light[i]
            v[i] += h / 0.036 * (-v[i] + drive + ge[i] - gi[i] * (v[i] + 0.35) - w[i])
            v[i] = min(1.6 + 8.0 * ttx, max(-0.6, v[i]))
            w[i] -= h / 0.55 * w[i]
            depot[i] += (1.0 - depot[i]) * h / 1.1
            refr[i] -= h
            if v[i] > 1.0 + 7.0 * ttx and refr[i] <= 0.0 and enabled and ttx < 0.72:
                v[i] = -0.15
                refr[i] = 1.4 * h
                w[i] += 0.12 if inhibitory[i] else 0.20
                spikes[i, k] = 0.55 if inhibitory[i] else 1.0
                pop[POP_KICK] += 1.0
                if synapses:
                    for j in range(n):
                        q = weight[i, j] * depot[i]
                        if q > 0.0:
                            syn_e[j, (k + delay[i, j]) % HISTORY] += q * (1.0 + 0.4 * boost)
                        elif q < 0.0:
                            syn_i[j, (k + delay[i, j]) % HISTORY] -= q * (1.0 - gaba)
                    depot[i] *= 0.74
                if n_log[0] < log_t.shape[0]:
                    log_t[n_log[0]] = t
                    log_i[n_log[0]] = i
                    log_new[n_log[0]] = (t - last_spike[i]) > 0.7
                    n_log[0] += 1
                last_spike[i] = t
            ca[i], g[i] = _indicator(ca[i], g[i], 0.34 * spikes[i, k], tf)
    return head + n_ticks


@njit(cache=True, inline="always")
def _indicator(ca, g, influx, tf, rise=7.0, tau=0.20):
    """Free calcium and GCaMP: cooperative binding, quick to rise, slow to let go."""
    ca += influx - ca * H_FAST * tf / tau
    c2 = ca * ca
    f = c2 / (c2 + 0.55)
    g += (f - g) * H_FAST * (rise if f > g else 1.25 * tf)
    return ca, g


@njit(cache=True)
def dendritic_calcium(rng, n_ticks, head, spikes, c0, c1, dend, cell, wait, atten, ca, g,
                      sp_node, sp_ca, sp_g, mini_rate, tf):
    """Back-propagating action potentials, and single synapses firing on their own.

    Miniature events do not need action potentials: they survive TTX and light up one spine
    and a few micrometres of its parent dendrite.
    """
    ns = sp_node.shape[0]
    h = H_FAST
    for tick in range(n_ticks):
        k = head + tick
        if ns and rng.random() < mini_rate * h:
            j = rng.integers(0, ns)
            q = 1.5 + 1.5 * rng.random()
            sp_ca[j] += q
            ca[sp_node[j]] += 0.6 * q
        for q in range(dend.shape[0]):
            c = dend[q]
            left = ca[c0[c]]
            for i in range(c0[c], c1[c]):
                here = ca[i]
                right = ca[i + 1] if i + 1 < c1[c] else here
                x = here + 0.14 * (left + right - 2.0 * here)
                left = here
                j = cell[i]
                influx = 0.36 * spikes[j, (k - wait[i]) % HISTORY] * atten[i] if j >= 0 else 0.0
                ca[i], g[i] = _indicator(x, g[i], influx, tf)
        for j in range(ns):
            if sp_ca[j] > 1e-4 or sp_g[j] > 1e-4:
                # NMDA receptors stay open for a while, so a spine fills over a few frames
                sp_ca[j], sp_g[j] = _indicator(sp_ca[j], sp_g[j], 0.0, tf, 2.6, 0.45)


# ── Mechanics ────────────────────────────────────────────────────────────────


@njit(cache=True, fastmath=True)
def substrate_shift(x, y, amp, kx, ky, ph, ux, uy):
    """Slow, smooth creeping of the glial carpet that everything is attached to."""
    for i in range(x.shape[0]):
        a = b = 0.0
        for m in range(kx.shape[0]):
            p = kx[m] * x[i] + ky[m] * y[i] + ph[m]
            a += amp[0, m] * math.sin(p)
            b += amp[1, m] * math.cos(p)
        ux[i], uy[i] = a, b


@njit(cache=True, fastmath=True)
def carpet_modes(x, y, kx, ky, ph):
    """Mode shapes of ``substrate_shift`` at fixed points (nodes x modes), to be weighted later."""
    s, c = np.empty((x.shape[0], kx.shape[0])), np.empty((x.shape[0], kx.shape[0]))
    for i in range(x.shape[0]):
        for m in range(kx.shape[0]):
            p = kx[m] * x[i] + ky[m] * y[i] + ph[m]
            s[i, m], c[i, m] = math.sin(p), math.cos(p)
    return s, c


@njit(cache=True, fastmath=True)
def carry(x, y, s, c, amp, bx, by):
    """Attachment points moved along with the carpet."""
    for i in range(x.shape[0]):
        a = b = 0.0
        for m in range(s.shape[1]):
            a += amp[0, m] * s[i, m]
            b += amp[1, m] * c[i, m]
        bx[i], by[i] = x[i] + a, y[i] + b


@njit(cache=True, fastmath=True)
def relax_neurites(dx, dy, x, y, stiff, c0, c1, kind, parent, sway, nx, ny, sway_ph, t, bodies, n_sub, h):
    """Overdamped elastic strands: adhesion, tension, a little flow, and contact.

    ``dx, dy`` displacement from the attached rest position, ``x, y`` that rest position
    (already moved with the carpet).  Bodies (crawling cells, growth cones) push strands out
    of their way; tension spreads the deflection along the strand and pulls it back later.
    ``sway_ph`` holds sine and cosine of the two phases of the thermal sway of every node.
    """
    for _ in range(n_sub):
        for c in range(c0.shape[0]):
            a, b = c0[c], c1[c]
            tension = 7.0 if kind[c] == 0 else 9.0
            p = parent[c]
            if p >= 0:
                dx[a], dy[a] = dx[p], dy[p]
            elif p == -1:
                dx[a] = dy[a] = 0.0
            w1, w2 = (0.35 + 0.05 * (c % 7)) * t, (0.21 + 0.03 * (c % 11)) * t
            s1, k1, s2, k2 = math.sin(w1), math.cos(w1), math.sin(w2), math.cos(w2)
            lx, ly = dx[a], dy[a]
            for i in range(a if p == -2 else a + 1, b):
                hx, hy = dx[i], dy[i]
                rx, ry = (dx[i + 1], dy[i + 1]) if i + 1 < b else (hx, hy)
                f = sway[i] * (s1 * sway_ph[i, 1] + k1 * sway_ph[i, 0] + s2 * sway_ph[i, 3] + k2 * sway_ph[i, 2])
                gx = tension * (lx + rx - 2.0 * hx) - stiff[i] * hx + f * nx[i]
                gy = tension * (ly + ry - 2.0 * hy) - stiff[i] * hy + f * ny[i]
                for q in range(bodies.shape[0]):
                    ex, ey = x[i] + hx - bodies[q, 0], y[i] + hy - bodies[q, 1]
                    r = bodies[q, 2]
                    d2 = ex * ex + ey * ey
                    if d2 < r * r:
                        d = math.sqrt(d2) + 1e-6
                        push = bodies[q, 3] * (r - d) / d * min(1.0, d / (0.35 * r))
                        gx += push * ex
                        gy += push * ey
                # Drag grows with speed: a strand that slips off a body does not snap back
                q = h / (1.0 + math.sqrt(gx * gx + gy * gy) / 7.0)
                lx, ly = hx, hy
                dx[i], dy[i] = hx + q * gx, hy + q * gy


# ── Motor-driven transport ───────────────────────────────────────────────────


@njit(cache=True)
def transport(rng, n_ticks, tf, length, track, s, v, way, pause, speed, travel, n_pause, n_turn, bouton_near, node0, ds):
    """Vesicle packets on kinesin and dynein: run, pause (often at boutons), turn round."""
    h = H_SLOW * tf
    ease = 1.0 - math.exp(-h / 0.30)
    for _ in range(n_ticks):
        for k in range(s.shape[0]):
            L = length[track[k]]
            if pause[k] > 0.0:
                pause[k] -= h
                aim = 0.0
                if pause[k] <= 0.0 and rng.random() < 0.24:
                    way[k] = -way[k]
                    n_turn[k] += 1
            else:
                aim = way[k] * speed[k]
                i = node0[track[k]] + int(s[k] / ds[track[k]])
                if rng.random() < (0.42 if bouton_near[i] else 0.08) * h:
                    pause[k] = 0.5 + 1.8 * rng.random()
                    n_pause[k] += 1
                # Turn before the end of the track instead of bouncing off it
                ahead = s[k] if way[k] < 0 else L - s[k]
                if ahead < 3.0:
                    way[k] = -way[k]
                    n_turn[k] += 1
                    pause[k] = 0.4 + 0.9 * rng.random()
            v[k] += (aim - v[k]) * ease
            step = v[k] * h
            step = min(L - 0.05 - s[k], max(0.05 - s[k], step))
            s[k] += step
            travel[k] += step


@njit(cache=True, fastmath=True)
def along(c0, c1, arc, X, Y, track, s, px, py, tx, ty):
    """Position and unit tangent at distance ``s`` along chain ``track``."""
    for k in range(s.shape[0]):
        a, b = c0[track[k]], c1[track[k]]
        d = arc[a + 1] - arc[a]
        i = min(b - 2, a + int(max(0.0, s[k]) / d))
        f = min(1.0, max(0.0, (s[k] - arc[i]) / d))
        ex, ey = X[i + 1] - X[i], Y[i + 1] - Y[i]
        px[k], py[k] = X[i] + f * ex, Y[i] + f * ey
        n = math.sqrt(ex * ex + ey * ey) + 1e-9
        tx[k], ty[k] = ex / n, ey / n


@njit(cache=True, fastmath=True)
def normals(X, Y, c0, c1, nx, ny):
    """Unit normals of all nodes."""
    for c in range(c0.shape[0]):
        a, b = c0[c], c1[c]
        for i in range(a, b):
            j, k = max(a, i - 1), min(b - 1, i + 1)
            ex, ey = X[k] - X[j], Y[k] - Y[j]
            n = math.sqrt(ex * ex + ey * ey) + 1e-9
            nx[i], ny[i] = -ey / n, ex / n


class SmoothNoise:
    """Twice low-passed white noise: random, correlated over ``tau``, free of jitter."""

    def __init__(self, rng: np.random.Generator, shape, tau: float, sigma=1.0):
        self.rng, self.tau = rng, tau
        self.a = rng.standard_normal(shape)
        self.x = 0.7 * self.a + 0.5 * rng.standard_normal(shape)
        self.sigma = sigma

    def step(self, h: float) -> None:
        e = math.exp(-h / (0.5 * self.tau))
        self.a = self.a * e + math.sqrt(1.0 - e * e) * self.rng.standard_normal(self.a.shape)
        self.x += (self.a - self.x) * (1.0 - e)

    @property
    def value(self) -> np.ndarray:
        return 1.41 * self.sigma * self.x
