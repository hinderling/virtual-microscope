"""What floats above the sheet: extruded cells, their fragments and general dirt in the medium.

An extruded cell starts as a passenger on the sheet (:meth:`Debris.shed`), rounds up, falls to
pieces and is carried away by the slow convection of the medium.  Things above the focal
plane get wider, softer and fainter, so most of the debris is a vague smudge and only what
has just come off, or is about to settle, is sharp.
"""

from __future__ import annotations

import math

import numpy as np

LUMPS = 12                 # pieces per item
PER_AREA = 13 / 512.0 ** 2     # items per um^2 of culture
CEILING = 95.0             # height (um) at which an item is lost in the background
BLUR = 0.20                # growth of the blur radius per um above the focal plane (um / um)
SETTLE = 7.0               # typical height at which old debris hovers (um)

CORPSE, SCRAP, SPECK = 0, 1, 2


class Debris:
    """A fixed number of drifting items plus the corpses the sheet releases."""

    def __init__(self, width: float, height: float, seed: int, cell_radius: float):
        self.w, self.h = float(width), float(height)
        self.rng = np.random.default_rng([int(seed), 21])
        self.turn = np.random.default_rng([int(seed), 22])      # tumbling
        self.r_cell = float(cell_radius)
        self.n_rest = max(3, int(round(PER_AREA * width * height)))
        cap = self.cap = 3 * self.n_rest + 24
        self.kind = np.zeros(cap, np.int64)
        self.amp = np.zeros(cap)                   # presence, 0 = free slot
        self.aim = np.zeros(cap)                   # presence it is heading for
        self.show = np.ones(cap)                   # how far a corpse has come out of the sheet
        self.x, self.y, self.z = np.zeros(cap), np.zeros(cap), np.zeros(cap)
        self.vx, self.vy, self.vz = np.zeros(cap), np.zeros(cap), np.zeros(cap)
        self.rot, self.spin = np.zeros(cap), np.zeros(cap)
        self.tip, self.roll = np.zeros(cap), np.zeros(cap)      # angle and speed of the turn out of the image plane
        self.above = np.zeros((cap, LUMPS))        # height of the pieces within an item (um)
        self.size = np.ones(cap)
        self.age = np.zeros(cap)
        self.rider = np.full(cap, -1)              # slot of the sheet cell it still belongs to
        self.lump = np.zeros((cap, LUMPS, 5))      # dx, dy, radius (um), optical path (rad), DNA
        self.wobble = np.zeros((cap, LUMPS, 2))
        self.flow = np.zeros(2)                    # convection (um/s)
        self.wash = 0.0                            # perfusion (um/s at the height of the debris)
        for _ in range(self.n_rest):
            i = self._arrive()
            self.z[i] = abs(self.rng.normal(SETTLE, 14.0)) + 3.0
            self.amp[i] = 1.0

    # ── Items ──

    def _free(self) -> int:
        free = np.flatnonzero((self.amp <= 0.0) & (self.aim <= 0.0) & (self.rider < 0))
        if len(free):
            return int(free[0])
        return int(np.argmin(np.where(self.rider >= 0, 9.0, self.amp)))

    def _arrive(self) -> int:
        """An old piece of debris drifts into the neighbourhood from the medium above."""
        rng, i = self.rng, self._free()
        kind = int(rng.choice(3, p=(0.22, 0.34, 0.44)))
        self._reset(i, kind)
        self.x[i], self.y[i] = rng.uniform(0, self.w), rng.uniform(0, self.h)
        self.z[i] = rng.uniform(0.5, 0.8) * CEILING
        self.aim[i] = 1.0
        return i

    def _reset(self, i: int, kind: int) -> None:
        rng = self.rng
        self.kind[i] = kind
        self.amp[i], self.aim[i], self.age[i] = 0.0, 0.0, 0.0
        self.rider[i] = -1
        self.vx[i] = self.vy[i] = self.vz[i] = 0.0
        self.rot[i], self.spin[i] = rng.uniform(0, 2 * math.pi), rng.normal(0.0, 0.03)
        self.size[i] = self.show[i] = 1.0
        self.wobble[i] = rng.normal(0.0, 1.0, (LUMPS, 2))
        p = self.lump[i]
        p[:] = 0.0
        if kind == CORPSE:
            body = rng.uniform(0.27, 0.36) * self.r_cell
            p[0] = 0.0, 0.0, body, rng.uniform(1.6, 2.3), 0.0
            m = int(rng.integers(3, 7))                      # apoptotic bodies around it
            t = rng.uniform(0, 6.28) + rng.normal(0.0, 1.5, m)
            r = body * rng.uniform(0.22, 0.52, m)
            d = body + r * rng.uniform(-0.6, 0.5, m)
            p[1:m + 1] = np.column_stack([d * np.cos(t), d * np.sin(t), r, rng.uniform(0.9, 1.8, m), np.zeros(m)])
            f = int(rng.integers(2, 5))                      # the nucleus falls to pieces
            t = rng.uniform(0, 6.28, f)
            d = body * rng.uniform(0.15, 0.55, f)
            p[m + 1:m + 1 + f] = np.column_stack([d * np.cos(t), d * np.sin(t), body * rng.uniform(0.20, 0.42, f),
                                                  rng.uniform(0.2, 0.5, f), rng.uniform(0.8, 1.6, f)])
        elif kind == SCRAP:
            m = int(rng.integers(3, 9))
            r = rng.uniform(0.7, 2.6, m)
            q = np.cumsum(rng.normal(0.0, 1.9, (m, 2)), 0)
            p[:m] = np.column_stack([q - q.mean(0), r, rng.uniform(0.35, 1.3, m), (rng.random(m) < 0.15) * rng.uniform(0.2, 0.6, m)])
        else:
            m = int(rng.integers(1, 4))
            r = rng.uniform(0.5, 1.4, m)
            p[:m] = np.column_stack([rng.normal(0.0, 1.2, (m, 2)), r, rng.uniform(0.6, 1.5, m), np.zeros(m)])

        extent = np.hypot(p[:, 0], p[:, 1]).max() + 0.5
        self.above[i] = np.where(p[:, 2] > 0, self.turn.uniform(-0.8, 0.8, LUMPS) * extent, 0.0)
        self.tip[i] = 0.0
        self.roll[i] = self.turn.choice([-1.0, 1.0]) * self.turn.uniform(0.03, 0.10)

    def shed(self, slot: int, x: float, y: float) -> None:
        """The sheet begins to squeeze out the cell in ``slot``."""
        i = self._free()
        self._reset(i, CORPSE)
        self.x[i], self.y[i], self.z[i] = x, y, 1.0
        self.rider[i] = slot
        self.show[i] = 0.0

    # ── Dynamics ──

    def step(self, dt: float, tissue=None) -> None:
        rng = self.rng
        a = math.exp(-dt / 60.0)
        self.flow = a * self.flow + math.sqrt(1.0 - a * a) * rng.normal(0.0, 0.30, 2)
        loose = self.rider < 0
        self.size[loose] += (1.0 - self.size[loose]) * (1.0 - math.exp(-dt / 6.0))
        self.show[loose] += (1.0 - self.show[loose]) * (1.0 - math.exp(-dt / 6.0))
        on = (self.amp > 0.0) | (self.aim > 0.0) | (self.rider >= 0)
        self.age[on] += dt
        ride = self.rider >= 0
        for i in np.flatnonzero(ride):
            k = self.rider[i]
            t = tissue.ext[k] if tissue is not None and tissue.alive[k] else -1.0
            if t < 0.0:                                      # the sheet has closed below it
                self.rider[i] = -1
                self.aim[i] = 1.0
                self.vz[i] = 0.10
                continue
            u = min(max((t - 9.0) / 18.0, 0.0), 1.0)
            self.amp[i] = max(self.amp[i], u * u * (3.0 - 2.0 * u))
            self.show[i] = float(tissue.outside(np.array([k]))[0])
            x, y = tissue.position(np.array([k]))[0]
            self.x[i], self.y[i] = x, y
            self.z[i] = 1.0 + 5.0 * u
            # The dying cell condenses: at first it fills the hole it is squeezed out of
            fit = 0.80 * math.sqrt(max(float(tissue.area(np.array([k]))[0]), 0.0) / math.pi) / self.lump[i, 0, 2]
            fit = min(max(fit, 1.0), 1.8)
            self.size[i] = fit if self.amp[i] < 0.02 else self.size[i] + (fit - self.size[i]) * (1.0 - math.exp(-dt / 3.0))
        free = on & (self.rider < 0)
        if free.any():
            n = int(free.sum())
            lift = np.clip((self.z[free] - 3.0) / 25.0, 0.0, 1.0) ** 0.7
            a = math.exp(-dt / 5.0)
            b = math.sqrt(1.0 - a * a)
            jig = np.where(self.kind[free] == SPECK, 0.30, 0.10)
            hover = np.where(self.kind[free] == CORPSE, 1.4, 1.0) * SETTLE
            old = np.clip(self.age[free] / 260.0 - 0.6, 0.0, 1.0)      # finally everything is carried off
            for v, u in ((self.vx, self.flow[0] + self.wash), (self.vy, self.flow[1] + 0.12 * self.wash)):
                v[free] = a * v[free] + (1.0 - a) * u * lift + b * jig * rng.normal(0.0, 1.0, n)
            up = 0.02 * (hover - self.z[free]) + 0.35 * old + 0.05 * abs(self.wash)
            self.vz[free] = a * self.vz[free] + (1.0 - a) * up + b * 0.10 * rng.normal(0.0, 1.0, n)
            self.x[free] = (self.x[free] + self.vx[free] * dt) % self.w
            self.y[free] = (self.y[free] + self.vy[free] * dt) % self.h
            self.z[free] = np.maximum(self.z[free] + self.vz[free] * dt, 2.0)
            self.aim[free & (self.z > 0.85 * CEILING)] = 0.0
            self.amp[free] += (self.aim[free] - self.amp[free]) * (1.0 - math.exp(-dt / 12.0))
            self.amp[free & (self.aim <= 0.0) & (self.amp < 0.004)] = 0.0
        self.rot += self.spin * dt
        self.tip[loose] += self.roll[loose] * dt * np.clip((self.z[loose] - 2.0) / 5.0, 0.0, 1.0)
        a = math.exp(-dt / 8.0)
        self.wobble = a * self.wobble + math.sqrt(1.0 - a * a) * rng.normal(0.0, 1.0, self.wobble.shape)
        rest = int(((self.rider < 0) & (self.aim > 0.0)).sum())
        if rest < self.n_rest and rng.random() < 1.0 - math.exp(-dt / 6.0):
            self._arrive()

    # ── Drawing ──

    def pieces(self, ox: float, oy: float, s: float, w: int, h: int, focus: float):
        """Position, blurred radius, softness, optical path, DNA and blur of all pieces in a view (pixels)."""
        i = np.flatnonzero(self.amp > 0.003)
        if len(i) == 0:
            return None
        c, sn = np.cos(self.rot[i])[:, None], np.sin(self.rot[i])[:, None]
        p = self.lump[i]
        dx, dy = p[:, :, 0] + 0.25 * self.wobble[i, :, 0], p[:, :, 1] + 0.25 * self.wobble[i, :, 1]
        grow = self.size[i][:, None]
        # Dead cells come apart slowly, and everything that floats tumbles
        apart = np.where(self.kind[i] == CORPSE, 1.0 + 0.45 * (1.0 - np.exp(-self.age[i] / 60.0)), 1.0)[:, None]
        ct, st = np.cos(self.tip[i])[:, None], np.sin(self.tip[i])[:, None]
        dx, up = ct * dx + st * self.above[i], ct * self.above[i] - st * dx
        up = up * (1.0 - np.exp(-self.age[i] / 30.0))[:, None]
        dx, dy = dx * grow * apart, dy * grow * apart
        x = self.x[i][:, None] + c * dx - sn * dy
        y = self.y[i][:, None] + sn * dx + c * dy
        up = np.sqrt((self.z[i][:, None] + up - 2.0 - focus) ** 2 + 0.25)
        wide = BLUR * up
        r = p[:, :, 2] * grow
        big = np.sqrt(r * r + 2.2 * wide * wide)
        fade = np.clip(1.25 - self.z[i] / CEILING, 0.0, 1.0)[:, None] * self.amp[i][:, None]
        thin = (r / np.maximum(big, 1e-6)) ** 1.5 * fade
        out = []
        margin = 30.0
        for mx in (-1, 0, 1):
            for my in (-1, 0, 1):
                px, py = (x + mx * self.w - ox) * s, (y + my * self.h - oy) * s
                ok = (r > 0) & (px > -margin * s) & (px < w + margin * s) & (py > -margin * s) & (py < h + margin * s)
                if ok.any():
                    out.append(np.column_stack([px[ok], py[ok], big[ok] * s, wide[ok] / np.maximum(r[ok], 0.3),
                                                (p[:, :, 3] * thin * self.show[i][:, None])[ok], (p[:, :, 4] * thin)[ok], wide[ok] * s]))
        return np.vstack(out).astype(np.float32) if out else None
