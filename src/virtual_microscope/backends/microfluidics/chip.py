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

from virtual_microscope.backends.microfluidics.bubble import air_depth, air_depth_map
from virtual_microscope.backends.microfluidics.flaws import REACH, smooth_noise, spread_flaws
from virtual_microscope.backends.microfluidics.membrane import bilinear
from virtual_microscope.pipeline.image_utils import fast_blur

CHANNEL_DEPTH_UM = 28.0
MAP_PAD = 64            # chip maps extend this far beyond the world (world px)
MAP_PER_PX = 2.0        # samples per world px of the chip maps
MASK_PIXEL_UM = 3.1     # dot size of the printed film mask
AIR_FOOT_UM = 1.8       # cells may press this far against a trapped bubble

# Blur radius (µm) gained per µm of defocus; grows with the aperture of the objective
CONE = {10: 0.055, 20: 0.095, 40: 0.17, 100: 0.34}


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
def _stamp_air(img, depth, d_wall, b, x0, y0, scale, blur):
    """Draw a large bubble in the channel into the contrast map, and take its dye away.

    Air in water is a strong diverging lens: only the light through its middle reaches the
    objective, the rest of the bubble is a thick black rim. In the bright spot it shows a
    small image of the phase annulus of the condenser. The surface is uneven and leans, so
    the spot does not sit in the centre, and a second, weak reflection lies opposite.
    """
    h, w = img.shape
    r = b[6]
    cx = (b[0] - x0) * scale - 0.5
    cy = (b[1] - y0) * scale - 0.5
    rad = (1.25 * r + 14.0) * scale
    s = 0.35 * blur + 0.22
    gx = b[13]
    gy = b[14]
    for j in range(max(0, int(cy - rad)), min(h, int(cy + rad) + 2)):
        for i in range(max(0, int(cx - rad)), min(w, int(cx + rad) + 2)):
            x = x0 + (i + 0.5) / scale
            y = y0 + (j + 0.5) / scale
            d = air_depth(x, y, b)
            wet = 1.0 / (1.0 + math.exp(-(d_wall[j, i] - 1.0) / 0.5))
            inside = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, d / s))))
            u = (x - b[0]) / r
            v = (y - b[1]) / r
            q = 1.0 - d / r
            g = math.sqrt((1.12 * (u - gx)) ** 2 + (v - gy) ** 2)
            light = 0.04 + 0.07 * q * q + 0.85 * math.exp(-((g / 0.34) ** 4))
            light += 0.55 * math.exp(-0.5 * ((g - 0.17) / (0.040 + 0.02 * blur)) ** 2)
            o = math.sqrt((u + 2.6 * gx) ** 2 + (v + 2.6 * gy) ** 2)
            light += 0.20 * math.exp(-0.5 * (o / 0.13) ** 2)
            light += 0.17 * math.exp(-0.5 * ((d - 1.5) / (0.45 + 0.3 * blur)) ** 2)
            t = inside * (light - 1.0 - img[j, i])
            if d < 0.0:
                t += 0.42 * math.exp(-0.5 * ((d + 1.0 + 0.6 * blur) / (0.6 + 0.5 * blur)) ** 2)
                t += 0.10 * math.cos(2.1 * (-d) ** 0.85 - 1.2) * math.exp(d / 5.0) + 0.05 * math.exp(d / 9.0)
            img[j, i] += wet * t
            depth[j, i] *= 1.0 - 0.97 * wet * inside


class PDMSChip:
    """One individual chip: printed and cast walls, and its own flaws.

    ``near`` holds flat flaws in the bond plane, ``deep`` slow shading inside the slab.
    Both are relative changes of brightness in phase contrast. ``soak`` is the share of
    dye that gets into the elastomer, ``roof`` the uneven height of the channel.
    """

    per_px = MAP_PER_PX

    def __init__(self, geometry, seed):
        self.geom = geometry
        self.size = int(geometry.world_size)
        self.map_step = 1.0 / MAP_PER_PX
        self.grains = []        # x, y, radius, z, contrast, squash, angle, lump, glow
        self.fibres = []        # points, z, width, contrast, glow
        self.bubbles = []       # x, y, radius, z: air inside the elastomer
        n = int((self.size + 2 * MAP_PAD) * MAP_PER_PX)
        c = ((np.arange(n) + 0.5) / MAP_PER_PX - MAP_PAD).astype(np.float32)
        self.map_origin = float(c[0])
        self._x, self._y = np.meshgrid(c, c)
        rng = np.random.default_rng(seed)
        self._make_walls(rng)
        self._make_bulk(rng)
        self.flaws = spread_flaws(self, np.random.default_rng([int(seed), 77]))
        self._scatter_dust(rng)
        self._make_deposits(np.random.default_rng([int(seed), 78]))
        del self._x, self._y
        # Free medium: what cells and particles can enter, outside walls and trapped air.
        # A membrane bridges steps smaller than about two microns, so they are evened out.
        # Cells and particles keep a reference to the map, so it is only changed in place.
        even = cv2.GaussianBlur(self.sdf, (0, 0), 2.0 * MAP_PER_PX)
        self._free_walls = np.minimum(even, self.sdf + 0.6).astype(np.float64)
        self.free = self._free_walls.copy()
        self._airy = []
        self.follow_bubbles()

    # ── Construction ──────────────────────────────────────────────────────────

    def _noise(self, rng, corr_um):
        return smooth_noise(rng, self._x.shape, corr_um * MAP_PER_PX)

    def _make_walls(self, rng):
        """From the drawing to the wall: film mask, exposure, development, casting."""
        g = self.geom
        x, y = self._x, self._y
        ideal = g.sdf_array(x, y, bubble=False)

        # The mask is a film with coarse dots, laid on slightly askew. Oblique lines turn
        # into small stairs, long straight ones get a jog of one dot now and then.
        askew = rng.uniform(0.010, 0.024) * (1.0 if rng.random() < 0.5 else -1.0)
        c, s = math.cos(askew), math.sin(askew)
        u, v = (x - g.cy) * c + (y - g.cy) * s, (y - g.cy) * c - (x - g.cy) * s
        u = (np.floor(u / MASK_PIXEL_UM) + 0.5) * MASK_PIXEL_UM
        v = (np.floor(v / MASK_PIXEL_UM) + 0.5) * MASK_PIXEL_UM
        # Drawn unrotated in the frame of the film: the channel itself is hardly turned
        printed = g.sdf_array(g.cy + u - 0.75 * s * v, g.cy + v + 0.75 * s * u, bubble=False) > 0.0
        # Diffraction under the mask and development round the steps
        light = cv2.GaussianBlur(printed.astype(np.float32), (0, 0), 0.75 * MAP_PER_PX)
        light = (light > 0.5 + 0.10 * self._noise(rng, 30.0)).astype(np.uint8)
        resist = cv2.distanceTransform(light, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - light, cv2.DIST_L2, 5)
        resist = cv2.GaussianBlur(resist, (0, 0), 0.9) / MAP_PER_PX

        # Edge roughness of resist and mould: long waves, notches, fine grain; some
        # stretches are smooth, others ragged
        rough = 0.34 * self._noise(rng, 22.0) + 0.26 * self._noise(rng, 7.0) + 0.13 * self._noise(rng, 2.6)
        rough = rough * np.clip(0.85 + 0.65 * self._noise(rng, 65.0), 0.2, 2.3)
        near = np.exp(-0.5 * (ideal / 9.0) ** 2)
        sdf = ideal + near * (resist - ideal + rough)

        # Nicks and bumps of the master, copied by every cast
        for _ in range(int(rng.integers(5, 10))):
            wx, wy = self._wall_point(rng)
            size, deep = rng.uniform(1.6, 5.5), rng.uniform(1.2, 4.2) * rng.choice([-1.0, 1.0])
            spot = np.hypot(x - wx, y - wy) / size
            sdf += deep * np.exp(-0.5 * spot**2) * np.clip(1.0 + 0.5 * self._noise(rng, 3.0), 0.2, 1.8)

        # One corner of the junction was torn when the cast was peeled off the wafer
        top = rng.random() < 0.5
        self.corner = (g.x_merge - rng.uniform(0.0, 10.0), g.y_top - 2.0 if top else g.y_bot + 2.0)
        r = rng.uniform(9.0, 14.0)
        torn = r * (1.0 + 0.16 * self._noise(rng, 7.0) + 0.06 * self._noise(rng, 2.5))
        torn = torn - np.hypot((x - self.corner[0]) / 1.35, y - self.corner[1])
        self.sdf = np.maximum(sdf, torn).astype(np.float32)

        # Leaning walls: how far foot and upper edge are apart. The exposure light came in
        # slightly oblique, so opposite walls lean differently.
        gy, gx = np.gradient(cv2.GaussianBlur(ideal, (0, 0), 3.0))
        a = rng.uniform(0, 2 * np.pi)
        self.taper = np.clip(3.0 + 1.5 * (gx * math.cos(a) + gy * math.sin(a)) * MAP_PER_PX
                             + 0.8 * self._noise(rng, 50.0) + 0.42 * self._noise(rng, 9.0)
                             + 0.24 * self._noise(rng, 3.0), 0.9, 6.0).astype(np.float32)
        self.edge_gain = np.clip(0.92 + 0.26 * self._noise(rng, 30.0) + 0.20 * self._noise(rng, 6.0)
                                 + 0.10 * self._noise(rng, 2.4), 0.25, 1.6).astype(np.float32)

    def _wall_point(self, rng):
        g = self.geom
        for _ in range(300):
            x, y = rng.uniform(8.0, self.size - 8.0, 2)
            d, nx, ny = g.wall_and_normal(x, y)
            if abs(d) < 25.0:
                return x - d * nx, y - d * ny
        return g.x_merge + 60.0, g.y_top

    def _make_bulk(self, rng):
        """Slow shading of the block and the grain of the mould."""
        solid = np.clip(-self.sdf / 3.0, 0.0, 1.0)
        a = rng.uniform(0, 2 * np.pi)
        tilt = ((self._x - 256.0) * math.cos(a) + (self._y - 256.0) * math.sin(a)) / 256.0
        # The slab is not equally thick, and it is strained where it was pulled off
        shade = 0.045 * self._noise(rng, 130.0) + 0.05 * tilt + 0.016 * self._noise(rng, 34.0)
        strain = 0.045 * np.exp(np.minimum(self.sdf, 0.0) / 22.0) * self._noise(rng, 45.0)
        self.deep = ((shade + strain) * (0.25 + 0.75 * solid)).astype(np.float32)
        patch = np.clip(0.45 + 0.55 * self._noise(rng, 48.0), 0.1, 1.8)
        grain = 0.75 * self._noise(rng, 2.6) + 0.65 * self._noise(rng, 6.5)
        self.near = (0.028 * grain * patch * solid).astype(np.float32)
        # Dye that soaks into the elastomer: a few microns deep, more where it is porous
        depth = 7.0 * np.clip(1.0 + 0.45 * self._noise(rng, 28.0), 0.3, 2.2)
        self.soak = np.where(self.sdf < 0.0, np.exp(np.minimum(self.sdf, 0.0) / depth), 0.0)
        self.soak = (self.soak * np.clip(0.85 + 0.3 * self._noise(rng, 5.0), 0.2, 1.7)).astype(np.float32)
        # The roof sags a little between the walls and is not flat
        sag = 0.05 * np.clip(self.sdf / (0.5 * self.geom.channel_width), 0.0, 1.0)
        self.roof = np.clip(1.0 - sag + 0.030 * self._noise(rng, 70.0) + 0.012 * self._noise(rng, 18.0),
                            0.8, 1.1).astype(np.float32)

    def _make_deposits(self, rng):
        """What the medium left in the channel: protein film, and a crust of cell remains.

        The crust grows where the medium hardly moves: at the foot of the walls, in places
        only, in the torn corner, and around the stagnation point on the nose.
        """
        g = self.geom
        x, y, d = self._x, self._y, self.sdf
        lumen = np.clip(d / 1.5, 0.0, 1.0)
        still = 1.15 * np.exp(-0.5 * (((x - self.corner[0]) / 13.0) ** 2 + ((y - self.corner[1]) / 9.0) ** 2))
        other = 2.0 * g.cy - self.corner[1]
        still += 0.6 * np.exp(-0.5 * (((x - g.x_merge + 3.0) / 12.0) ** 2 + ((y - other) / 5.0) ** 2))
        still += 0.8 * np.exp(-0.5 * (((x - g.x_nose - 1.0) / 5.0) ** 2 + ((y - g.cy) / 8.0) ** 2))
        places = np.clip(self._noise(rng, 26.0) - 0.15, 0.0, 1.6)
        rim = places * np.exp(-np.maximum(d, 0.0) / (1.6 + 1.7 * places))
        lumps = 0.62 * self._noise(rng, 2.3) + 0.55 * self._noise(rng, 1.1) + 0.25
        crust = np.clip(lumps, 0.0, 2.2) * np.clip(1.1 * rim + still, 0.0, 1.5) * lumen
        crust = cv2.GaussianBlur(crust.astype(np.float32), (0, 0), 0.7)
        around = cv2.GaussianBlur(crust, (0, 0), 3.2)
        # Protein from the medium: a hardly visible film, thicker beside the walls
        cover = np.clip(self._noise(rng, 46.0) - 0.35, 0.0, 1.5) + 1.3 * np.exp(-np.maximum(d, 0.0) / 7.0)
        film = self._noise(rng, 5.0) + 1.1 * self._noise(rng, 1.6)
        self.near += (0.011 * film * cover * lumen + 0.30 * around - 0.38 * crust).astype(np.float32)
        self.film = (np.clip(cover, 0.0, 2.0) * lumen + 2.4 * crust).astype(np.float32)

    def _solid_point(self, rng, lo=-1e9, hi=-10.0):
        g = self.geom
        for _ in range(400):
            x, y = rng.uniform(6.0, self.size - 6.0), rng.uniform(-REACH, self.size + REACH)
            if lo < g.wall_scalar(x, y) < hi:
                return x, y
        return self.size * 0.6, 40.0

    def add_grain(self, rng, x, y, r, z, amp, glow=0.0, squash=1.0, lump=0.0):
        """Dust: ``z`` in µm above the glass, ``amp`` its contrast in focus."""
        self.grains.append((x, y, r, z, amp, squash, rng.uniform(0, 2 * np.pi), lump, glow))

    def add_bubble(self, x, y, r, z):
        """Air in the elastomer; a bubble that would cut the channel wall is left out."""
        if self.geom.wall_scalar(float(x), float(y)) < -(r + 3.0):
            self.bubbles.append((float(x), float(y), float(r), float(z)))

    def _scatter_dust(self, rng):
        """Grains that lie around everywhere, besides the flaws with a place of their own."""
        g = self.geom
        # Dust in the bond plane: small, sharp, irregular. A loose group and single grains.
        gx, gy = self._solid_point(rng)
        for k in range(int(rng.integers(9, 16))):
            x, y = (gx + rng.normal(0, 15), gy + rng.normal(0, 11)) if k < 7 else self._solid_point(rng)
            if g.wall_scalar(x, y) < -3.0:
                self.add_grain(rng, x, y, rng.uniform(0.45, 1.5), rng.uniform(-2, 4), rng.uniform(0.2, 0.55),
                               rng.uniform(0.0, 0.7), rng.uniform(1.0, 1.9), rng.uniform(0.0, 0.4))
        # Dust inside the slab and on both outer faces: soft discs with rings
        for _ in range(int(rng.integers(14, 22))):
            x, y = self._solid_point(rng, hi=60.0)
            z = rng.uniform(-190, -150) if rng.random() < 0.3 else rng.uniform(60, 330)
            self.add_grain(rng, x, y, rng.uniform(0.9, 2.8), z, rng.uniform(0.5, 1.3), rng.uniform(0, 0.4), 1.1)
        x, y = self._solid_point(rng, hi=30.0)
        self.add_grain(rng, x, y, rng.uniform(3.0, 4.5), rng.uniform(260, 420), rng.uniform(1.0, 1.6), 0.3)

        # Cell fragments and aggregates that the flow has pressed onto the nose
        for _ in range(int(rng.integers(5, 9))):
            a, r = rng.normal(0.0, 0.55), rng.uniform(1.0, 3.6)
            self.add_grain(rng, g.x_nose + r * math.cos(a) + 0.4, g.cy + 6.5 * math.sin(a) + rng.normal(0, 1.0),
                           rng.uniform(0.5, 1.5), rng.uniform(0, 9), rng.uniform(0.18, 0.5),
                           rng.uniform(0.2, 0.9), rng.uniform(1.0, 1.6), rng.uniform(0.1, 0.45))
        # and in the torn corner and several places along the walls
        for k in range(int(rng.integers(5, 9))):
            wx, wy = self.corner if k == 0 else self._wall_point(rng)
            for _ in range(int(rng.integers(2, 6))):
                x, y = wx + rng.normal(0, 4.5), wy + rng.normal(0, 4.5)
                d, nx, ny = g.wall_and_normal(x, y)
                off = rng.uniform(1.5, 4.0) - d
                self.add_grain(rng, x + off * nx, y + off * ny, rng.uniform(0.5, 1.6), rng.uniform(0, 7),
                               rng.uniform(0.18, 0.5), rng.uniform(0.1, 0.7), rng.uniform(1.0, 1.6), 0.35)
        # Specks stuck to the channel floor: platelets, bits of cells, salt. They lie in
        # loose groups where the medium has stood for a while.
        for _ in range(int(rng.integers(7, 11))):
            x0, y0 = rng.uniform(0.0, self.size), rng.uniform(g.y_top - 60.0, g.y_bot + 60.0)
            sx, sy = rng.uniform(6.0, 45.0), rng.uniform(4.0, 22.0)
            for _ in range(int(rng.integers(1, 9))):
                x, y = x0 + rng.normal(0, sx), y0 + rng.normal(0, sy)
                if g.wall_scalar(x, y) > 3.5:
                    self.add_grain(rng, x, y, float(np.clip(rng.lognormal(-0.85, 0.42), 0.2, 1.3)),
                                   rng.uniform(-0.5, 1.5), rng.uniform(0.10, 0.42), rng.uniform(0, 0.4),
                                   rng.uniform(1.0, 1.8), rng.uniform(0.0, 0.45))
        # A thin strand of debris caught by the nose, trailing downstream
        self.fibres.append((self.curl(rng, g.x_nose + 1.0, g.cy + rng.uniform(-3, 3), rng.uniform(10.0, 19.0),
                                      0.10, heading=rng.normal(0, 0.3)), 4.0, 0.45, 0.20, 0.25))
        # Dye that has fallen out of solution: bright specks on the floor and in crevices
        self.specks = []
        for _ in range(int(rng.integers(14, 24))):
            x, y = rng.uniform(0.0, self.size), rng.uniform(g.y_top - 40.0, self.size - 60.0)
            d = g.wall_scalar(x, y)
            if d > 2.0 or (d > -2.5 and rng.random() < 0.5):
                self.specks.append((x, y, float(np.clip(rng.lognormal(-0.7, 0.5), 0.25, 1.5)),
                                    rng.uniform(0.15, 1.0) * (0.4 if y < g.cy else 1.0)))

    # ── Trapped air ───────────────────────────────────────────────────────────

    def follow_bubbles(self) -> None:
        """Bring the free space up to date with the present outlines of the trapped air."""
        shapes = [b.shape for b in self.geom.bubbles]
        for b in self._airy + shapes:
            at = self._around(b)
            self.free[at] = self._free_walls[at]
        for b in shapes:
            at = self._around(b)
            c = self.map_origin + np.arange(self.sdf.shape[0]) / MAP_PER_PX
            x, y = np.meshgrid(c[at[1]], c[at[0]])
            self.free[at] = np.minimum(self.free[at], AIR_FOOT_UM - air_depth_map(x, y, b))
        self._airy = shapes

    def _around(self, b):
        half = 1.3 * b[6] + 18.0
        i, j = ((int((v - half - self.map_origin) * MAP_PER_PX), int((v + half - self.map_origin) * MAP_PER_PX))
                for v in (b[0], b[1]))
        return np.s_[max(0, j[0]):j[1], max(0, i[0]):i[1]]

    @staticmethod
    def curl(rng, x, y, length, wander, heading=None):
        n = max(8, int(length / 1.2))
        a = rng.uniform(0, 2 * np.pi) if heading is None else heading
        turn = np.cumsum(rng.normal(0.0, wander, n)) * 0.16
        ang = a + np.cumsum(turn)
        return np.stack([x + np.cumsum(np.cos(ang)) * 1.2, y + np.cumsum(np.sin(ang)) * 1.2], 1)

    # ── Views ─────────────────────────────────────────────────────────────────

    def clearance(self, x, y) -> float:
        """Distance (µm) of a point from the real wall or trapped air; negative inside them."""
        return bilinear(self.free, (x - self.map_origin) * MAP_PER_PX, (y - self.map_origin) * MAP_PER_PX)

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
        ``wall`` 0..1 the leaning wall, ``film``, ``soak`` (dye taken up by the PDMS),
        ``glow`` (autofluorescence) and ``specks`` (precipitated dye). Trapped air can
        move, so :meth:`with_air` adds it afterwards.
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
        contrast += self.sample(self.deep, x0, y0, fov, out_h, out_w)
        # Traces in the bond plane blur when the focus leaves the glass
        near = self.sample(self.near, x0, y0, fov, out_h, out_w)
        blur = cone * abs(focus) * scale
        contrast += fast_blur(near, blur) if blur > 0.4 else near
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
        for x, y, r, z in self.bubbles:
            px, py = (x - x0) * scale - 0.5, (y - y0) * scale - 0.5
            m = (r + 14.0) * scale
            if -m < px < out_w + m and -m < py < out_h + m:
                blur = math.hypot(0.45, 0.6 * cone * abs(z - focus)) * scale
                _stamp_bubble(contrast, px, py, r * scale, blur, 0.75 * (r * scale / math.hypot(r * scale, blur)) ** 1.5)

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
            "depth": depth * self.sample(self.roof, x0, y0, fov, out_h, out_w),
            "wall": wall,
            "soak": self.sample(self.soak, x0, y0, fov, out_h, out_w),
            "sdf": d,
            "film": self.sample(self.film, x0, y0, fov, out_h, out_w),
            "glow": glow,
            "specks": specks,
        }

    def with_air(self, view, shapes, x0, y0, fov, focus, objective):
        """The view plus trapped bubbles in the channel with the given shape vectors."""
        scale = view["depth"].shape[1] / fov
        blur = math.hypot(0.5 / scale, 0.25 * CONE.get(int(objective), 0.055)
                          * abs(0.5 * CHANNEL_DEPTH_UM - focus))
        view = dict(view, contrast=view["contrast"].copy(), depth=view["depth"].copy())
        for b in shapes:
            _stamp_air(view["contrast"], view["depth"], view["sdf"], b, x0, y0, scale, blur)
        return view
