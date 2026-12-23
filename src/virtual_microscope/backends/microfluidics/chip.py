"""The PDMS chip as an optical object: walls, casting flaws, dust and residues.

A soft-lithography chip is mostly clean and has a few very specific flaws. Which
ones, and where, is drawn once per chip from the seed. Everything is stored in chip
(world) coordinates with a height above the glass, so a flaw stays at its place in
every channel and at every magnification, and blurs or shows diffraction rings
according to its distance from the focal plane.

Heights: 0 µm is the glass and the floor of the channel, ``CHANNEL_DEPTH_UM`` its
roof. Dust sits on the bonded surface (0), inside the elastomer, or on its top side.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.image_utils import fast_blur

CHANNEL_DEPTH_UM = 28.0
MAP_PAD = 64            # chip maps extend this far beyond the world (world px)
MAP_PER_PX = 2.0        # samples per world px of the chip maps

# Blur radius (µm) gained per µm of defocus; grows with the aperture of the objective
CONE = {10: 0.055, 20: 0.095, 40: 0.17, 100: 0.34}


def smooth_noise(rng, shape, corr):
    """Gaussian noise with correlation length ``corr`` (samples), unit variance."""
    h, w = shape
    f = max(1.0, corr / 1.6)
    small = rng.standard_normal((int(h / f) + 4, int(w / f) + 4)).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 0.8)
    big = cv2.resize(small, (int(small.shape[1] * f) + 1, int(small.shape[0] * f) + 1),
                     interpolation=cv2.INTER_CUBIC)[:h, :w]
    return (big - big.mean()) / max(float(big.std()), 1e-6)


@njit(cache=True, nogil=True)
def _wall_profile(d, taper, gain, dz, depth, cone, pix, contrast, taper_dark, wedge):
    """Phase-contrast brightness change across the side wall of the channel.

    ``d`` is the distance from the foot of the wall (positive in the medium). The wall
    leans outwards by ``taper``: its foot and its upper edge are two separate lines, and
    each is sharp only when the focus is at its own height.
    """
    h, w = d.shape
    s0 = math.sqrt((0.55 * pix + 0.35) ** 2 + (cone * dz) ** 2)
    s1 = math.sqrt((0.55 * pix + 0.35) ** 2 + (cone * (dz - depth)) ** 2)
    # Becke line: it moves into the denser PDMS when the focus is raised
    becke = 1.7 + 0.5 * pix - 0.055 * dz
    a0 = 0.62 / (1.0 + 0.5 * (s0 - 0.6))
    a1 = 0.46 / (1.0 + 0.5 * (s1 - 0.6))
    for j in range(h):
        for i in range(w):
            x = d[j, i]
            if x < -42.0 or x > 42.0:
                contrast[j, i] = 0.0
                wedge[j, i] = 1.0 if x > 0.0 else 0.0
                continue
            t = taper[j, i]
            g = gain[j, i]
            u0 = x / s0
            u1 = (x - t) / s1
            foot = math.exp(-0.5 * u0 * u0)
            roof = math.exp(-0.5 * u1 * u1)
            v = -a0 * g * foot - a1 * (1.35 - 0.5 * g) * roof
            # the leaning face sends the light out of the objective
            mid = 1.0 / (1.0 + math.exp(-(x + 0.1) / 0.45)) / (1.0 + math.exp((x - t) / 0.45))
            v -= 0.24 * mid
            # bright fringes on both sides, unequal and following focus
            sb = 0.75 + 0.35 * pix + 0.4 * cone * abs(dz)
            v += 0.42 * g * math.exp(-0.5 * ((x + becke) / sb) ** 2) / (0.6 + 0.4 * sb)
            v += 0.34 * (1.5 - 0.6 * g) * math.exp(-0.5 * ((x - t - 2.0) / (sb + 0.25)) ** 2)
            # higher diffraction orders, quickly lost in the finite coherence
            r = -x if x < 0.0 else x - t
            if r > 0.0:
                amp = 0.105 if x < 0.0 else 0.075
                v += amp * g * math.cos(2.05 * r ** 0.86 - 2.6) * math.exp(-r / (4.6 + 2.0 * pix))
                # wide phase halo of a very thick step
                v += (0.085 if x > 0.0 else -0.045) * math.exp(-r / 10.0)
            contrast[j, i] = v
            taper_dark[j, i] = math.exp(-0.5 * ((x - 0.5 * t) / (0.5 * t + 0.6)) ** 2)
            # local depth of the channel, for the dye
            z = x / max(t, 0.2)
            wedge[j, i] = 0.0 if z <= 0.0 else (1.0 if z >= 1.0 else z)


@njit(cache=True, nogil=True)
def _stamp_particle(img, cx, cy, a, ring, spread, amp, squash, ang, lump):
    """One dust grain: a dark body with bright rim, or diffraction rings when defocused."""
    h, w = img.shape
    rad = 3.4 * spread + 2.5 * a + 2.0
    ca = math.cos(ang)
    sa = math.sin(ang)
    for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
        for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
            dx = i - cx
            dy = j - cy
            x = (dx * ca + dy * sa) * squash
            y = -dx * sa + dy * ca
            r = math.sqrt(x * x + y * y)
            if lump > 0.0:
                th = math.atan2(y, x)
                r *= 1.0 + lump * (0.6 * math.sin(2.0 * th + 7.0 * ang) + 0.4 * math.sin(3.0 * th + 3.0 * ang))
            env = math.exp(-0.5 * (r / spread) ** 2)
            if ring > 0.0:
                v = math.cos(r * r / ring) * env * math.exp(-0.09 * r * r / ring)
            else:
                v = env - 0.55 * math.exp(-0.5 * ((r - 1.9 * spread) / (0.55 * spread)) ** 2)
            img[j, i] -= amp * v


@njit(cache=True, nogil=True)
def _stamp_bubble(img, cx, cy, a, blur, amp):
    """Air in the elastomer: total reflection at the rim, a bright focus in the centre."""
    h, w = img.shape
    rad = a + 5.0 * blur + 4.0
    for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
        for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
            r = math.sqrt((i - cx) ** 2 + (j - cy) ** 2)
            edge = 1.0 / (1.0 + math.exp((r - a) / (0.45 * blur)))
            v = -edge * (0.55 + 0.45 * (r / a) ** 2)
            v += 1.15 * math.exp(-0.5 * (r / (0.34 * a + 0.5 * blur)) ** 2)
            v += 0.45 * math.exp(-0.5 * ((r - a - 1.4 * blur) / (0.9 * blur)) ** 2)
            v -= 0.15 * math.exp(-0.5 * ((r - a - 3.4 * blur) / (0.9 * blur)) ** 2)
            img[j, i] += amp * v


@njit(cache=True, nogil=True)
def _stamp_air(img, air, d_wall, cx, cy, r, scale, blur):
    """A large bubble in the channel, clinging to the wall.

    Air in water is a strong diverging lens: only the light through its centre reaches the
    objective, all the rest of the bubble is black. In the middle it shows a tiny image of
    the phase annulus of the condenser.
    """
    h, w = img.shape
    rad = (r + 16.0) * scale
    s = 0.35 * blur + 0.25
    for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
        for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
            dx = (i - cx) / scale
            dy = (j - cy) / scale
            # the wall presses it a little out of round
            a = math.atan2(dy, dx)
            rho = math.sqrt(dx * dx + dy * dy) * (1.0 + 0.012 * math.cos(2.0 * a) + 0.008 * math.sin(3.0 * a))
            d = r - rho
            wet = 1.0 / (1.0 + math.exp(-(d_wall[j, i] - 1.0) / 0.5))
            inside = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, d / s))))
            q = rho / r
            light = 0.05 + 0.10 * q * q + 0.80 * math.exp(-((q / 0.40) ** 4))
            light += 0.55 * math.exp(-0.5 * ((q - 0.21) / (0.045 + 0.02 * blur)) ** 2)
            light += 0.16 * math.exp(-0.5 * ((d - 1.6) / (0.5 + 0.3 * blur)) ** 2)
            v = inside * (light - 1.0 - img[j, i])
            if d < 0.0:
                v += 0.42 * math.exp(-0.5 * ((d + 1.0 + 0.6 * blur) / (0.6 + 0.5 * blur)) ** 2)
                v += 0.10 * math.cos(2.1 * (-d) ** 0.85 - 1.2) * math.exp(d / 5.0) + 0.05 * math.exp(d / 9.0)
            img[j, i] += wet * v
            air[j, i] = wet * inside


class PDMSChip:
    """One individual chip: rough walls plus its own few flaws."""

    def __init__(self, geometry, seed):
        self.geom = geometry
        self.size = int(geometry.world_size)
        self.map_step = 1.0 / MAP_PER_PX
        rng = np.random.default_rng(seed)
        self._make_walls(rng)
        self._make_bulk(rng)
        self._place_flaws(rng)
        self._add_wear(np.random.default_rng([int(seed), 77]))

    # ── Construction ──────────────────────────────────────────────────────────

    def _make_walls(self, rng):
        n = int((self.size + 2 * MAP_PAD) * MAP_PER_PX)
        c = ((np.arange(n) + 0.5) / MAP_PER_PX - MAP_PAD).astype(np.float32)
        self.map_origin = float(c[0])
        x, y = np.meshgrid(c, c)
        g = self.geom
        sdf = g.sdf_array(x, y, bubble=False)
        shape = (n, n)
        p = MAP_PER_PX
        # Resist edge roughness: waves of some 10 µm, finer notches of 2-3 µm
        rough = 0.30 * smooth_noise(rng, shape, 26 * p) + 0.075 * smooth_noise(rng, shape, 3.0 * p)
        # A printed film mask draws oblique lines as small stairs. They are only
        # visible where the resist was developed hard, so the amplitude varies.
        side = np.abs(y - g.cy)
        along = x * g.cos_a - side * g.sin_a
        pitch = 5.3
        saw = np.abs(((along / pitch + 0.8 * smooth_noise(rng, shape, 30 * p)) % 1.0) - 0.5) * 4.0 - 1.0
        oblique = np.clip((g.x_merge - 6.0 - x) / 18.0, 0.0, 1.0)
        rough += 0.17 * saw * oblique * np.clip(0.35 + 0.6 * smooth_noise(rng, shape, 40 * p), 0.0, 1.3)
        # One nick and one bump that was printed with the master
        for sgn in (-1.0, 1.0):
            wx = rng.uniform(g.x_merge + 40.0, self.size - 30.0)
            wy = g.y_top if rng.random() < 0.5 else g.y_bot
            sx, sy = rng.uniform(2.0, 6.5), rng.uniform(2.2, 3.6)
            rough += sgn * rng.uniform(0.9, 1.7) * np.exp(
                -0.5 * (((x - wx) / sx) ** 2 + ((y - wy) / sy) ** 2))
        self.sdf = (sdf + rough * np.exp(-0.5 * (sdf / 9.0) ** 2)).astype(np.float32)
        # Free medium: what cells and particles can enter, outside walls and trapped air
        self.free = self.sdf
        if g.bubble is not None:
            bx, by, br = g.bubble
            self.free = np.minimum(self.sdf, np.hypot(x - bx, y - by) - br + 1.8)
        self.taper = np.clip(2.5 + 0.8 * smooth_noise(rng, shape, 55 * p)
                             + 0.16 * smooth_noise(rng, shape, 7 * p), 0.9, 4.2).astype(np.float32)
        self.edge_gain = np.clip(0.92 + 0.24 * smooth_noise(rng, shape, 33 * p)
                                 + 0.10 * smooth_noise(rng, shape, 6 * p), 0.35, 1.45).astype(np.float32)

    def _coords(self):
        n = self.sdf.shape[0]
        c = ((np.arange(n) + 0.5) / MAP_PER_PX - MAP_PAD).astype(np.float32)
        return np.meshgrid(c, c)

    def _make_bulk(self, rng):
        """Slow shading of the block, flow marks of the poured polymer, unbonded edge."""
        shape = self.sdf.shape
        p = MAP_PER_PX
        x, y = self._coords()
        solid = np.clip(-self.sdf / 3.0, 0.0, 1.0)

        bulk = 0.014 * smooth_noise(rng, shape, 95 * p)
        # Striations: where base and curing agent were not fully mixed, streaks with a
        # slightly different index bend the light. They run in one direction and fade.
        ang = rng.uniform(-0.5, 0.5) + (math.pi / 2 if rng.random() < 0.35 else 0.0)
        warp = 9.0 * smooth_noise(rng, shape, 110 * p) + 2.0 * smooth_noise(rng, shape, 38 * p)
        t = -x * math.sin(ang) + y * math.cos(ang) + warp
        s = x * math.cos(ang) + y * math.sin(ang)
        line = np.interp(t.ravel(), np.arange(-900.0, 900.0, 0.8),
                         smooth_noise(rng, (1, 2250), 7.0)[0]).reshape(shape)
        where_t, where_s = rng.uniform(40.0, 150.0), rng.uniform(150.0, 380.0)
        patch = np.exp(-0.5 * (((t - where_t) / 42.0) ** 2 + ((s - where_s) / 130.0) ** 2))
        bulk += 0.038 * line * patch
        bulk = bulk * solid

        # Unbonded edge: beside the outer corner of the junction the block has lifted off
        # the glass by a fraction of a micron. Its border is a thin line, and the air
        # wedge shows a few weak interference fringes parallel to it.
        g = self.geom
        top = rng.random() < 0.5
        cx = g.x_merge + rng.uniform(8.0, 70.0)
        cy = (g.y_top - 9.0) if top else (g.y_bot + 9.0)
        ex, ey = rng.uniform(30.0, 46.0), rng.uniform(13.0, 21.0)
        tilt = rng.uniform(-0.2, 0.2)
        u = (x - cx) * math.cos(tilt) + (y - cy) * math.sin(tilt)
        v = -(x - cx) * math.sin(tilt) + (y - cy) * math.cos(tilt)
        lift = 1.0 - (u / ex) ** 2 - (v / ey) ** 2 + 0.23 * smooth_noise(rng, shape, 26 * p)
        lift *= 0.5 * ey
        inside = np.clip(lift / 0.5 + 0.5, 0.0, 1.0)
        fringe = np.cos(1.9 * np.sqrt(np.maximum(lift, 0.0)) * 2.4) * np.exp(-np.maximum(lift, 0.0) / 7.0)
        lifted = 0.055 * inside * fringe + 0.045 * inside
        lifted -= 0.22 * np.exp(-0.5 * (lift / 0.55) ** 2)
        lifted += 0.10 * np.exp(-0.5 * ((lift + 1.5) / 0.8) ** 2)
        bulk += lifted * np.clip((-self.sdf - 2.0) / 3.0, 0.0, 1.0)

        # Protein from the medium: a hardly visible film, thicker in the slow corners
        film = smooth_noise(rng, shape, 5.0 * p) + 1.1 * smooth_noise(rng, shape, 1.6 * p)
        cover = np.clip(smooth_noise(rng, shape, 46 * p) - 0.35, 0.0, 1.5)
        cover += 1.3 * np.exp(-np.maximum(self.sdf, 0.0) / 7.0)
        lumen = np.clip(self.sdf / 2.0, 0.0, 1.0)
        bulk += 0.011 * film * cover * lumen
        self.bulk = bulk.astype(np.float32)
        self.film = (np.clip(cover, 0.0, 2.0) * lumen).astype(np.float32)

    def _solid_point(self, rng, lo=-1e9, hi=-10.0):
        g = self.geom
        for _ in range(400):
            x = rng.uniform(6.0, self.size - 6.0)
            y = rng.uniform(6.0, self.size - 6.0)
            if lo < g.sdf_scalar(x, y) < hi:
                return x, y
        return self.size * 0.6, 40.0

    def _place_flaws(self, rng):
        """Dust, fibre, bubbles, scratch and debris. ``z`` in µm above the glass."""
        g = self.geom
        self.grains = []        # x, y, radius, z, contrast, squash, angle, lump, glow
        self.fibres = []        # points, z, width, contrast, glow
        self.bubbles = []       # x, y, radius, z

        def grain(x, y, r, z, amp, glow=0.0, squash=1.0, lump=0.0):
            self.grains.append((x, y, r, z, amp, squash, rng.uniform(0, 2 * np.pi), lump, glow))

        # Dust in the bond plane: small, sharp, irregular. Usually a loose group and a few
        # single grains, not an even sprinkling.
        gx, gy = self._solid_point(rng)
        for _ in range(int(rng.integers(5, 10))):
            grain(gx + rng.normal(0, 15), gy + rng.normal(0, 11), rng.uniform(0.45, 1.15),
                  rng.uniform(-1, 3), rng.uniform(0.18, 0.5), rng.uniform(0.0, 0.5),
                  rng.uniform(1.0, 1.7), rng.uniform(0.0, 0.3))
        for _ in range(int(rng.integers(3, 6))):
            x, y = self._solid_point(rng)
            grain(x, y, rng.uniform(0.5, 1.7), rng.uniform(-2, 5), rng.uniform(0.2, 0.55),
                  rng.uniform(0.0, 1.0), rng.uniform(1.0, 2.0), rng.uniform(0.1, 0.45))
        # Dust inside and on top of the slab: far from focus, soft discs with rings
        for _ in range(int(rng.integers(5, 9))):
            x, y = self._solid_point(rng, hi=30.0)
            grain(x, y, rng.uniform(1.0, 2.4), rng.uniform(60, 210), rng.uniform(0.6, 1.3),
                  rng.uniform(0.0, 0.5), rng.uniform(1.0, 1.2))
        x, y = self._solid_point(rng, hi=30.0)
        grain(x, y, rng.uniform(3.0, 4.5), rng.uniform(260, 420), rng.uniform(1.0, 1.6), 0.3)

        # Cell fragments and aggregates that the flow has pressed onto the nose
        for _ in range(int(rng.integers(5, 9))):
            a = rng.normal(0.0, 0.55)
            r = rng.uniform(1.0, 3.6)
            grain(g.x_nose + r * math.cos(a) + 0.4, g.cy + 6.5 * math.sin(a) + rng.normal(0, 1.0),
                  rng.uniform(0.5, 1.5), rng.uniform(0, 9), rng.uniform(0.18, 0.5),
                  rng.uniform(0.2, 0.9), rng.uniform(1.0, 1.6), rng.uniform(0.1, 0.45))
        # and in two or three places along the walls
        for _ in range(int(rng.integers(2, 4))):
            wx = rng.uniform(g.x_merge - 10.0, self.size - 15.0)
            top = rng.random() < 0.5
            for _ in range(int(rng.integers(1, 5))):
                x = wx + rng.normal(0, 4.0)
                y = (g.y_top + 3.4) if top else (g.y_bot - 3.4)
                grain(x, y + rng.normal(0, 0.9), rng.uniform(0.5, 1.4), rng.uniform(0, 6),
                      rng.uniform(0.15, 0.45), rng.uniform(0.1, 0.7), rng.uniform(1.0, 1.6), 0.3)
        # Specks stuck to the channel floor: platelets, bits of cells, salt. They lie in
        # loose groups where the medium has stood for a while.
        for _ in range(int(rng.integers(7, 11))):
            x0, y0 = rng.uniform(0.0, self.size), rng.uniform(g.y_top - 60.0, g.y_bot + 60.0)
            sx, sy = rng.uniform(6.0, 45.0), rng.uniform(4.0, 22.0)
            for _ in range(int(rng.integers(1, 9))):
                x, y = x0 + rng.normal(0, sx), y0 + rng.normal(0, sy)
                if g.sdf_scalar(x, y) > 3.5:
                    grain(x, y, float(np.clip(rng.lognormal(-0.85, 0.42), 0.2, 1.3)), rng.uniform(-0.5, 1.5),
                          rng.uniform(0.10, 0.42), rng.uniform(0, 0.4), rng.uniform(1.0, 1.8),
                          rng.uniform(0.0, 0.45))

        # One lint fibre, from a wipe or a lab coat; cellulose glows under UV
        x, y = self._solid_point(rng, hi=-32.0)
        self.fibres.append((self._curl(rng, x, y, rng.uniform(55.0, 95.0), 0.075),
                            rng.uniform(8.0, 34.0), rng.uniform(1.0, 1.5), 0.42, 1.0))
        # A thin strand of debris caught by the nose, trailing downstream
        self.fibres.append((self._curl(rng, g.x_nose + 1.0, g.cy + rng.uniform(-3, 3),
                                       rng.uniform(10.0, 19.0), 0.10, heading=rng.normal(0, 0.3)),
                            4.0, 0.45, 0.20, 0.25))
        # A scratch on the upper face of the slab or on the glass
        x, y = self._solid_point(rng, hi=-20.0)
        head = rng.uniform(0, np.pi)
        pts = self._curl(rng, x, y, rng.uniform(70.0, 150.0), 0.006, heading=head)
        self.scratch = (pts, rng.uniform(12.0, 30.0), smooth_noise(rng, (1, len(pts)), 6.0)[0])

        # Dye that has fallen out of solution: bright specks on the floor and in crevices
        self.specks = []
        for _ in range(int(rng.integers(12, 20))):
            x = rng.uniform(0.0, self.size)
            y = rng.uniform(g.y_top - 40.0, self.size - 60.0)
            d = g.sdf_scalar(x, y)
            if d > 2.0 or (d > -2.5 and rng.random() < 0.5):
                self.specks.append((x, y, float(np.clip(rng.lognormal(-0.7, 0.5), 0.25, 1.5)),
                                    rng.uniform(0.15, 1.0) * (0.4 if y < g.cy else 1.0)))

        # Microbubbles from incomplete degassing sit together
        x, y = self._solid_point(rng, hi=-26.0)
        for k in range(int(rng.integers(2, 5))):
            self.bubbles.append((x + rng.normal(0, 9.0) * (k > 0), y + rng.normal(0, 9.0) * (k > 0),
                                 rng.uniform(3.4, 5.6) if k == 0 else rng.uniform(1.2, 2.6),
                                 rng.uniform(8.0, 24.0)))

    def _add_wear(self, rng):
        """Traces of casting and handling: grain, pits, a dried drop, tweezer marks.

        These are what fills the view at 20x-40x, where a stretch of PDMS without a
        major flaw would otherwise be an empty grey area. All of it is uneven.
        """
        shape = self.sdf.shape
        p = MAP_PER_PX
        x, y = self._coords()
        solid = np.clip((-self.sdf - 1.5) / 3.0, 0.0, 1.0)

        # The mould is not optically flat: a fine grain, stronger in some areas
        patch = np.clip(0.45 + 0.55 * smooth_noise(rng, shape, 48 * p), 0.1, 1.8)
        grain = 0.75 * smooth_noise(rng, shape, 2.6 * p) + 0.65 * smooth_noise(rng, shape, 6.5 * p)
        self.bulk += (0.024 * grain * patch * solid).astype(np.float32)

        # A drop has dried on the underside of the glass: a broken ring of residue, with
        # fainter rings inside where the edge was pinned for a while. It passes below
        # walls and channel alike and is a little out of focus.
        cx, cy = self._solid_point(rng, hi=-20.0)
        size = rng.uniform(38.0, 62.0)
        ang = np.arctan2(y - cy, x - cx)
        wobble = 1.0 + 0.10 * np.sin(2 * ang + rng.uniform(0, 6.28)) + 0.05 * np.sin(
            3 * ang + rng.uniform(0, 6.28)) + 0.05 * smooth_noise(rng, shape, 30 * p)
        depth = size - np.hypot(x - cx, (y - cy) * rng.uniform(0.95, 1.3)) / wobble
        broken = np.clip(0.55 + 0.55 * smooth_noise(rng, shape, 17 * p), 0.0, 1.5)
        stain = np.zeros(shape, np.float32)
        for at, width, amp in ((0.0, 1.3, 0.15), (rng.uniform(5, 9), 1.0, 0.065),
                               (rng.uniform(12, 20), 1.6, 0.05)):
            stain -= amp * np.exp(-0.5 * ((depth - at) / width) ** 2)
        stain += 0.06 * np.exp(-0.5 * ((depth + 3.2) / 1.5) ** 2)
        crumbs = np.clip(smooth_noise(rng, shape, 1.5 * p) - 1.1, 0.0, 2.0)
        stain -= 0.10 * crumbs * np.exp(-0.5 * ((depth - 4.0) / 6.0) ** 2)
        self.bulk += (stain * broken).astype(np.float32)

        def add(px, py, r, z, amp, glow, squash, lump):
            self.grains.append((px, py, r, z, amp, squash, rng.uniform(0, 2 * np.pi), lump, glow))

        # Pits and specks left by the wafer: many, tiny, gathered in a few areas
        for _ in range(4):
            gx, gy = self._solid_point(rng)
            sx, sy = rng.uniform(18.0, 60.0), rng.uniform(14.0, 40.0)
            for _ in range(int(rng.integers(9, 22))):
                px, py = gx + rng.normal(0, sx), gy + rng.normal(0, sy)
                if self.geom.sdf_scalar(px, py) < -4.0:
                    add(px, py, rng.uniform(0.35, 0.8), rng.uniform(-1, 4),
                        rng.uniform(0.15, 0.45), rng.uniform(0.0, 0.15), rng.uniform(1.0, 1.5), 0.2)
        # More dust on the two outer faces: always blurred, at any useful focus
        for _ in range(int(rng.integers(5, 10))):
            px, py = self._solid_point(rng, hi=60.0)
            z = rng.uniform(-190, -150) if rng.random() < 0.4 else rng.uniform(80, 330)
            add(px, py, rng.uniform(0.8, 2.6), z, rng.uniform(0.4, 1.1), 0.2, 1.1, 0.0)

        # Tweezers slipped here: two or three short parallel marks
        gx, gy = self._solid_point(rng, hi=-24.0)
        head = rng.uniform(0, np.pi)
        for k in range(int(rng.integers(2, 4))):
            off = 4.5 * k + rng.uniform(-1, 1)
            self.fibres.append((
                self._curl(rng, gx - off * math.sin(head) + rng.normal(0, 5), gy + off * math.cos(head),
                           rng.uniform(12.0, 34.0), 0.004, heading=head + rng.normal(0, 0.05)),
                rng.uniform(18.0, 40.0), 0.4, 0.22, 0.0))

    @staticmethod
    def _curl(rng, x, y, length, wander, heading=None):
        n = max(8, int(length / 1.2))
        a = rng.uniform(0, 2 * np.pi) if heading is None else heading
        turn = np.cumsum(rng.normal(0.0, wander, n)) * 0.16
        ang = a + np.cumsum(turn)
        return np.stack([x + np.cumsum(np.cos(ang)) * 1.2, y + np.cumsum(np.sin(ang)) * 1.2], 1)

    # ── Views ─────────────────────────────────────────────────────────────────

    def sample(self, field, x0, y0, fov, out_h, out_w, interp=cv2.INTER_LINEAR):
        """Resample a chip map to the camera field of view."""
        k = MAP_PER_PX * fov / out_w
        ox = (x0 + 0.5 * fov / out_w - self.map_origin) * MAP_PER_PX
        oy = (y0 + 0.5 * fov / out_h - self.map_origin) * MAP_PER_PX
        m = np.array([[k, 0.0, ox], [0.0, k, oy]], dtype=np.float64)
        return cv2.warpAffine(field, m, (out_w, out_h), flags=interp | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def _polyline(self, pts, x0, y0, scale, shape, thick):
        layer = np.zeros(shape, dtype=np.uint8)
        p = np.rint((pts - (x0, y0)) * scale * 16.0 - 8.0).astype(np.int32)
        cv2.polylines(layer, [p], False, 255, max(1, int(round(thick))), cv2.LINE_AA, 4)
        return layer.astype(np.float32) / 255.0

    def _visible(self, pts, x0, y0, fov, pad=20.0):
        return bool(np.any((pts[:, 0] > x0 - pad) & (pts[:, 0] < x0 + fov + pad)
                           & (pts[:, 1] > y0 - pad) & (pts[:, 1] < y0 + fov + pad)))

    def view(self, x0, y0, fov, out_h, out_w, focus, objective):
        """Optical maps of the chip in the field of view with the focus at ``focus`` µm.

        Returns a dict: ``contrast`` relative phase-contrast brightness of all chip
        structures, ``lumen`` 0..1 share of channel, ``depth`` 0..1 local channel depth,
        ``wall`` 0..1 the leaning wall, ``film``, ``glow`` (autofluorescence) and
        ``specks`` (precipitated dye).
        """
        scale = out_w / fov
        shape = (out_h, out_w)
        cone = CONE.get(int(objective), 0.055)
        d = self.sample(self.sdf, x0, y0, fov, out_h, out_w, cv2.INTER_CUBIC)
        taper = self.sample(self.taper, x0, y0, fov, out_h, out_w)
        gain = self.sample(self.edge_gain, x0, y0, fov, out_h, out_w)
        contrast = np.empty(shape, np.float32)
        wall = np.zeros(shape, np.float32)
        depth = np.empty(shape, np.float32)
        _wall_profile(d, taper, gain, focus, CHANNEL_DEPTH_UM, cone, 1.0 / scale,
                      contrast, wall, depth)
        contrast += self.sample(self.bulk, x0, y0, fov, out_h, out_w)
        glow = np.zeros(shape, np.float32)

        for x, y, r, z, amp, squash, ang, lump, shine in self.grains:
            off = abs(z - focus)
            w = math.hypot(r, cone * off)
            px, py = (x - x0) * scale - 0.5, (y - y0) * scale - 0.5
            m = (4.0 * w + 6.0) * scale
            if not (-m < px < out_w + m and -m < py < out_h + m):
                continue
            # Defocus spreads the same light over a larger disc with interference rings
            weak = amp * (r / w) ** 1.15
            ring = 0.0
            if cone * off > 1.1 * r:
                ring = max(1.0, 0.16 * off * scale * scale * 0.62)
            _stamp_particle(contrast, px, py, r * scale, ring, w * scale, weak, squash, ang, lump)
            if shine > 0.0:
                _stamp_particle(glow, px, py, r * scale, 0.0, max(w, 0.6) * scale,
                                -shine * (r / w) ** 1.6, squash, ang, lump)
        np.maximum(glow, 0.0, out=glow)

        for pts, z, width, amp, shine in self.fibres:
            if not self._visible(pts, x0, y0, fov):
                continue
            core = self._polyline(pts, x0, y0, scale, shape, width * scale)
            s = math.hypot(0.45, cone * abs(z - focus)) * scale
            sharp = fast_blur(core, s)
            wide = fast_blur(core, 2.3 * s + 0.8 * scale)
            contrast += amp * (1.5 * wide - 1.55 * sharp)
            glow += 0.8 * shine * sharp
        pts, z, fade = self.scratch
        if self._visible(pts, x0, y0, fov):
            layer = np.zeros(shape, np.uint8)
            p = np.rint((pts - (x0, y0)) * scale * 16.0 - 8.0).astype(np.int32)
            for k in range(len(p) - 1):
                level = int(np.clip(120 + 95 * fade[k], 0, 255) * min(1.0, k / 12, (len(p) - 2 - k) / 25))
                cv2.line(layer, tuple(p[k].tolist()), tuple(p[k + 1].tolist()), level,
                         max(1, int(round(0.5 * scale))), cv2.LINE_AA, 4)
            line = layer.astype(np.float32) / 255.0
            s = math.hypot(0.4, cone * abs(z - focus)) * scale
            sharp = fast_blur(line, s)
            contrast += 0.60 * fast_blur(line, 2.0 * s + 0.5) - 0.75 * sharp
        for x, y, r, z in self.bubbles:
            px, py = (x - x0) * scale - 0.5, (y - y0) * scale - 0.5
            m = (r + 14.0) * scale
            if -m < px < out_w + m and -m < py < out_h + m:
                blur = math.hypot(0.45, 0.6 * cone * abs(z - focus)) * scale
                _stamp_bubble(contrast, px, py, r * scale, blur, 0.62)

        if self.geom.bubble is not None:
            x, y, r = self.geom.bubble
            px, py = (x - x0) * scale - 0.5, (y - y0) * scale - 0.5
            air = np.zeros(shape, np.float32)
            blur = math.hypot(0.5 / scale, 0.25 * cone * abs(0.5 * CHANNEL_DEPTH_UM - focus))
            _stamp_air(contrast, air, d, px, py, r, scale, blur)
            depth *= 1.0 - 0.97 * air

        specks = np.zeros(shape, np.float32)
        for x, y, r, amp in self.specks:
            px, py = (x - x0) * scale - 0.5, (y - y0) * scale - 0.5
            m = (4.0 * r + 6.0) * scale
            if -m < px < out_w + m and -m < py < out_h + m:
                w = math.hypot(r, cone * abs(focus) + 0.25)
                _stamp_particle(specks, px, py, r * scale, 0.0, max(w * scale, 0.6),
                                -amp * (r / w) ** 1.6, 1.0, 0.0, 0.0)
        np.maximum(specks, 0.0, out=specks)

        lumen = np.clip(0.5 + (d - 0.5 * taper) * min(scale, 2.0) * 0.6, 0.0, 1.0)
        return {
            "contrast": contrast,
            "lumen": lumen.astype(np.float32),
            "depth": depth,
            "wall": wall,
            "film": self.sample(self.film, x0, y0, fov, out_h, out_w),
            "glow": glow,
            "specks": specks,
        }
