"""Colony counter: bacterial colonies growing on an agar plate, seen by a macro camera.

What you look at: a 90 mm Petri dish without its lid, photographed from above in
ordinary room light (two ceiling lamps, a window).  One image pixel is about
0.2 mm.  The plate is alive: a colony is a front that creeps over the agar until
it runs out of food or meets a neighbour (``growth.py``); the picture follows
from when each spot was overgrown (``render.py``); dish, agar, felt pen and dirt
come from ``dish.py``.

Plate types
  - ``spread``: single colonies after spreading a dilution or a transformation
  - ``streak``: four-quadrant streak, from confluent growth to single colonies
  - ``lawn``:   confluent lawn for disc diffusion (Kirby-Bauer)

Channels
  - mode 0 ``plate-image``:  colour photograph in white light
  - mode 1 ``blue-channel``: the same view through a blue filter.  Yellow agar
    goes dark, cream colonies stay bright, indigo colonies are darker than agar.
  - mode 2 ``gfp-channel``:  blue excitation, GFP emission filter

Time: ``step(dt)`` advances the incubation.  With the default ``growth_rate`` one
time unit (one second in the live view) is about a quarter of an hour, so an
afternoon at 37 C passes in a minute.  Growth then slows down as the plate is
used up.  ``dynamic=False`` gives a finished plate after ``REF_H`` hours.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.colony_counter import growth, render
from virtual_microscope.backends.colony_counter.dish import SIZE, Dish
from virtual_microscope.backends.colony_counter.growth import REF_H, SS, T_END, GrownPlate, smooth_noise
from virtual_microscope.pipeline.image_utils import fast_blur

OPEN_H = 16.0            # h of incubation when a live plate is opened
VISIBLE_PX2 = 0.9        # smallest colony one can see: opacity summed over its area (px^2)
HOURS_PER_UNIT = 2.4     # h of incubation per time unit, times growth_rate

_CREAM = np.array([236.0, 224.0, 190.0])
_CREAM_XGAL = np.array([243.0, 238.0, 219.0])
# Blue glass in front of a colour camera: camera colour = filter x scene colour.
_BLUE_GLASS = np.outer([0.40, 0.64, 1.0], [0.05, 0.22, 0.73]) + np.diag([0.09, 0.07, 0.05])
_BLUE_GLASS = _BLUE_GLASS.astype(np.float32)


@njit(cache=True, nogil=True)
def _readout(img, lens, noise, oy, ox, flip, scale, offset, read, shot, out):
    """Exposure, sensor noise and 8-bit conversion."""
    h, w = lens.shape
    for r in range(h):
        for c in range(w):
            cc = w - 1 - c if flip else c
            for k in range(3):
                v = img[r, c, k] * lens[r, c] * scale + offset
                v = max(v, 0.0)
                v += noise[oy + r, ox + cc, k] * (read + shot * np.sqrt(v))
                out[r, c, k] = np.uint8(min(max(v + 0.5, 0.0), 255.0))


class ColonySim:
    """A bacterial colony plate for top-down RGB imaging.

    Parameters
    ----------
    n_colonies : int
        Colony-forming units on the plate.
    plate_diameter : int
        Diameter of the agar disc in pixels (default 460 of 512).
    colony_size_range : tuple
        Smallest and largest usual colony radius (px) after ``REF_H`` hours.
    plate_type : str
        "spread", "streak" or "lawn".
    distribution : str
        "random", "clustered" or "regular" (spread plates).
    staining : str or None
        None (plain LB), "xgal" / "blue-white" (lacZ screening) or "gfp".
    blue_fraction : float
        Fraction of colonies that are blue on X-gal.
    zone_discs : list or None
        Dicts {x, y, radius, antibiotic, disc_radius}; radius is the radius of
        the zone of inhibition after ``REF_H`` hours, in px.
    satellite_fraction : float
        Fraction of colonies that protect a ring of satellites (cells without
        the plasmid, so they are white and not fluorescent).
    dynamic : bool
        True: the plate keeps growing with ``step``. False: a finished plate.
    growth_rate : float
        Speed of the incubation clock (0.1 = default).
    max_colony_radius : float
        Radius (px) a lonely colony approaches after days.
    seed : int
        Random seed; same seed, same plate.
    """

    instrument_class: str = "colony_counter"
    supports_transmitted: bool = False
    continuous: bool = True
    wellplate_supported: bool = False
    sample_capabilities: dict = {
        "instrument_class": "colony_counter",
        "supports_transmitted": False,
        "supports_epi": False,
    }

    def __init__(
        self,
        n_colonies: int = 200,
        plate_diameter: int = 460,
        colony_size_range: tuple = (3, 15),
        plate_type: str = "spread",
        distribution: str = "random",
        staining: Optional[str] = None,
        blue_fraction: float = 0.3,
        zone_discs: Optional[list] = None,
        satellite_fraction: float = 0.03,
        dynamic: bool = True,
        growth_rate: float = 0.1,
        max_colony_radius: float = 20.0,
        seed: int = 42,
    ):
        self.seed = seed
        self.plate_diameter = plate_diameter
        self.plate_radius = plate_diameter // 2
        self.colony_size_range = colony_size_range
        self.plate_type = plate_type
        self.distribution = distribution
        self.staining = staining
        self._is_xgal = staining in ("xgal", "blue-white")
        self.blue_fraction = blue_fraction
        self.satellite_fraction = satellite_fraction
        self.dynamic = dynamic
        self.continuous = bool(dynamic)
        self.growth_rate = growth_rate
        self.max_colony_radius = max_colony_radius
        self.zone_discs = [dict(d) for d in zone_discs or []]
        for d in self.zone_discs:            # a 6 mm paper disc, unless the zone is too small for it
            d.setdefault("disc_radius", float(np.clip(0.45 * d["radius"], 5.0, 14.0)))

        self.width = self.height = SIZE
        self.viewport_width = self.viewport_height = SIZE
        self.cx = self.cy = SIZE // 2

        self.mode = 0                        # 0 plate image, 1 blue filter, 2 GFP
        self.rgb_mode = True
        self.pixel_dtype = np.uint8
        self.camera_offset = [0, 0]
        self.objective_state = 0
        self.focal_plane = 0.0
        self.state_devices: dict = {}

        self._clock = 0.0                    # time units since the plate was opened
        self._rng = np.random.default_rng(seed * 6151 + 29)
        self._streaks: list[np.ndarray] = []
        self._zone_map = self._diffuse_antibiotic()
        self._seed_plate(int(n_colonies))
        self.n_colonies = len(self.x)
        self._grow_plate()
        self._dish = Dish(seed, self.plate_radius, self._is_xgal, self._streaks, self.zone_discs,
                          spread=plate_type == "spread")
        self._prepare_optics()

    # ── the sample ───────────────────────────────────────────────────────────

    def _diffuse_antibiotic(self):
        """Relative growth rate (0..1) of sensitive cells around the discs, per pixel."""
        if not self.zone_discs:
            return None
        rng = np.random.default_rng(self.seed + 555)
        c = np.arange(SIZE, dtype=np.float32) + 0.5
        X, Y = np.meshgrid(c, c)
        dose = np.zeros((SIZE, SIZE), np.float32)
        for d in self.zone_discs:
            dx, dy = X - d["x"], Y - d["y"]
            a = np.arctan2(dy, dx)
            wob = 1 + sum(rng.normal(0, 0.012) * np.cos(k * a + rng.uniform(0, 6.283)) for k in (1, 2, 3, 4))
            dose += np.exp(-(np.hypot(dx, dy) - d["radius"] * wob) / max(3.0, 0.26 * d["radius"]))
        return 1.0 / (1.0 + np.minimum(dose, 50.0) ** 6)

    def _forbidden(self, x, y):
        return any(np.hypot(x + self.cx - d["x"], y + self.cy - d["y"]) < d["radius"] for d in self.zone_discs)

    def _seed_plate(self, n):
        """Cells, their lag, vigour and genotype (positions relative to the plate centre)."""
        rng, R = self._rng, float(self.plate_radius)
        quad = None
        if self.plate_type == "streak":
            self._streaks = growth.streak_path(rng, R)
            x, y, quad = growth.streak_seeds(rng, self._streaks, R, n, self._forbidden)
        elif self.plate_type == "lawn":
            x, y = self._resistant_mutants(rng)
        else:
            x, y = growth.seed_positions(rng, n, R, self.distribution, self._forbidden)
        n = len(x)
        lo, hi = map(float, self.colony_size_range)
        # radius a colony would reach on its own after REF_H
        size = np.clip(lo + 0.22 * (hi - lo) * rng.lognormal(0.0, 0.40, n), lo, hi)
        lag = 8.3 + rng.gamma(2.2, 0.55, n)
        late = rng.random(n) < 0.06                         # damaged cells wake up late: pinpricks
        lag[late] += rng.uniform(2.5, 6.5, late.sum())
        small = rng.random(n) < 0.04                        # small-colony variants
        size[small] *= 0.55
        flat = rng.random(n) < (0.007 if n < 1000 else 0.0)  # flat, lobed spreaders
        blue = (rng.random(n) < self.blue_fraction) & self._is_xgal
        gfp = (rng.random(n) < 0.5) & (self.staining == "gfp")
        sat = np.zeros(n, bool)

        # Satellites: resistant colonies clear the antibiotic around them, and
        # cells without the plasmid come up in their shade a few hours later.
        extra = []
        for i in np.nonzero((rng.random(n) < self.satellite_fraction) & (size > lo) & ~late)[0]:
            for _ in range(rng.integers(3, 9)):
                a, d = rng.uniform(0, 2 * np.pi), 1.15 * size[i] + 2.0 + min(24.0, rng.exponential(6.5))
                px, py = x[i] + d * np.cos(a), y[i] + d * np.sin(a)
                if np.hypot(px, py) > R - 5 or self._forbidden(px, py):
                    continue
                qx = np.concatenate([x, [e[0] for e in extra]])
                qy = np.concatenate([y, [e[1] for e in extra]])
                if np.min(np.hypot(qx - px, qy - py)) > 2.6:
                    extra.append((px, py, rng.uniform(13.0, 21.0), 0.28 * size[i] * rng.uniform(0.5, 1.3)))
        if extra:
            e = np.array(extra)
            k = len(e)
            x, y = np.append(x, e[:, 0]), np.append(y, e[:, 1])
            lag, size = np.append(lag, e[:, 2]), np.append(size, np.maximum(e[:, 3], 1.5))
            no = np.zeros(k, bool)
            blue, gfp, flat = np.append(blue, no), np.append(gfp, no), np.append(flat, no)
            sat = np.append(sat, ~no)
        # Now and then the lid was off for too long: a mould spore, visible after a day and a half.
        mould = np.zeros(len(x), bool)
        if self.plate_type != "lawn" and rng.random() < 0.35:
            for _ in range(100):
                a, r = rng.uniform(0, 2 * np.pi), (R - 25) * np.sqrt(rng.random())
                px, py = r * np.cos(a), r * np.sin(a)
                if len(x) == 0 or np.min(np.hypot(x - px, y - py)) > 13.0:
                    x, y = np.append(x, px), np.append(y, py)
                    lag, size = np.append(lag, rng.uniform(25.0, 31.0)), np.append(size, 9.0)
                    blue, gfp = np.append(blue, False), np.append(gfp, False)
                    flat, sat, mould = np.append(flat, False), np.append(sat, False), np.append(mould, True)
                    if quad is not None:
                        quad = np.append(quad, 4)
                    break
        self._mould = mould
        self.x, self.y, self._lag, self._size = x, y, lag, size
        self._blue, self._gfp, self._flat, self._sat = blue, gfp, flat, sat
        self._confluent = np.zeros(len(x), bool)
        if quad is not None and len(x):
            # where the loop left cells shoulder to shoulder there is nothing to count
            for i in range(len(x)):
                d = np.sort(np.hypot(x - x[i], y - y[i]))
                self._confluent[i] = len(d) > 3 and d[3] < 9.0

    def _resistant_mutants(self, rng):
        """On a lawn only colonies inside the clear zones can be told apart."""
        xs, ys = [], []
        for d in self.zone_discs:
            want = rng.integers(3, 9)
            for _ in range(200):
                if want == 0:
                    break
                a, r = rng.uniform(0, 2 * np.pi), d["radius"] * np.sqrt(rng.uniform(0.35, 0.86))
                px, py = d["x"] - self.cx + r * np.cos(a), d["y"] - self.cy + r * np.sin(a)
                if np.hypot(px, py) < self.plate_radius - 6 and r > d["disc_radius"] + 5 \
                        and growth._spacing_ok(px, py, xs, ys, 6.0):
                    xs.append(px)
                    ys.append(py)
                    want -= 1
        return np.array(xs, float), np.array(ys, float)

    def _grow_plate(self):
        rng, n = self._rng, len(self.x)
        size = self._size
        cap = np.maximum(0.8 * self.max_colony_radius, 1.1 * float(self.colony_size_range[1])) * np.clip(
            (size / max(1e-6, np.median(size))) ** 0.6, 0.35, 1.4) if n else np.zeros(0)
        cap = np.maximum(cap, 1.15 * size)
        # speed that brings an undisturbed colony to ``size`` after REF_H
        awake = np.maximum(REF_H - np.minimum(self._lag, 13.0), 3.0)
        speed = -cap * np.log(1.0 - size / cap) / awake * 1.12
        speed[self._flat] *= 1.9
        cap[self._flat] *= 1.5
        speed[self._mould], cap[self._mould] = 1.15, 34.0      # hyphae explore, hungry or not
        # margins: entire in most colonies, lobed in the spreaders
        rays = 64 if n <= 700 else 32
        ang = np.arange(rays) * 2 * np.pi / rays
        rough = np.ones((n, rays))
        for k in range(1, 14):
            amp = np.where(self._flat, 0.17 / k ** 0.75, 0.050 / k ** 0.9) * rng.normal(0, 1, n)
            rough += amp[:, None] * np.cos(k * ang[None] + rng.uniform(0, 2 * np.pi, (n, 1)))
        rough = np.clip(rough, 0.25, 1.9)
        stiff = np.where(self._flat, 0.02, 0.10)
        uptake = np.full(n, 0.026)
        heights = 2.9 * np.clip(size / 6.0, 0.35, 1.35) ** 0.8 * rng.normal(1.0, 0.07, n)
        heights[self._flat] *= 0.50
        inhibit = np.ones((SIZE // 4, SIZE // 4))
        if self._zone_map is not None and self.plate_type != "lawn":
            inhibit = cv2.resize(self._zone_map, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        self.plate = GrownPlate(self.x, self.y, self._lag, speed, cap, uptake, rough, stiff, heights,
                                self.plate_radius, inhibit, SIZE)

    # ── the look of each colony ──────────────────────────────────────────────

    def _prepare_optics(self):
        rng, n = np.random.default_rng(self.seed * 31 + 7), len(self.x)
        m = max(n, 1)
        cream = _CREAM_XGAL if self._is_xgal else _CREAM
        tone = rng.normal(0, 1, (m, 2))
        self._body = cream * (1 + 0.016 * tone[:, :1]) + tone[:, 1:] * np.array([1.0, -0.6, -4.5])
        flat = self._flat if n else np.zeros(1, bool)
        self._haze = np.where(flat, 0.95, 1.05) * rng.normal(1.0, 0.08, m)
        self._gloss = np.where(flat, 0.30, 1.0) * rng.uniform(0.55, 1.05, m)
        self._dye = np.where(self._blue if n else flat, rng.lognormal(0.0, 0.20, m), 0.0)
        self._fuzz = np.zeros(m)
        self._fuzz[:n][self._mould] = 0.42
        self._gloss[:n][self._mould] = 0.0
        self._haze[:n][self._mould] = 0.55
        self._body[:n][self._mould] = (226.0, 229.0, 224.0)
        own = self.plate.owner
        self._dye_map = growth._blur_known(np.where(own >= 0, self._dye[own], 0).astype(np.float32), own >= 0,
                                           1.0 * SS).astype(np.float32)      # indigo creeps a little into neighbours
        # non-GFP cells still glow a little (flavins); GFP levels differ between clones
        self._glow = np.where(self._gfp if n else flat, rng.lognormal(-0.22, 0.24, m), 0.0).clip(0, 1.25)
        shape = self.plate.arrival.shape
        self._grain = (smooth_noise(rng, shape, 150, 0.8) + smooth_noise(rng, shape, 60, 0.6)).astype(np.float32)
        for i in np.nonzero(self._mould)[0]:                 # cottony, with fibres pointing outwards
            r, c = np.nonzero(own == i)
            dx, dy = (c + 0.5) / SS - self.cx - self.x[i], (r + 0.5) / SS - self.cy - self.y[i]
            fibre = cv2.GaussianBlur(rng.normal(0, 1, (220, 90)).astype(np.float32), (0, 0), sigmaX=2.2, sigmaY=0.8)
            u = np.float32(np.hypot(dx, dy) * 1.6 + 4)[:, None]
            v = np.float32((np.arctan2(dy, dx) / (2 * np.pi) + 0.5) * 211 + 4)[:, None]
            self._grain[r, c] = 0.7 * self._grain[r, c] + 0.8 * cv2.remap(
                fibre / fibre.std(), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[:, 0]
        self._first, self._last = render.spans(self.plate.arrival, T_END)
        self._z = np.zeros(shape, np.float32)
        self._thick = np.zeros((SIZE, SIZE), np.float32)
        self._light = self._dish.light[::SS, ::SS].copy()
        x = (np.arange(SIZE) + 0.5 - self.cx) / SIZE
        self._excite = (1.0 + 0.24 * (x[None] * self._dish.key[0] + x[:, None] * self._dish.key[1])
                        - 0.55 * (x[None] ** 2 + x[:, None] ** 2)).astype(np.float32)
        r = np.hypot(*np.meshgrid(x, x)) * SIZE
        self._on_agar = np.clip(self.plate_radius + 1.0 - r, 0, 1).astype(np.float32)
        if self.plate_type == "lawn":
            self._make_lawn(rng)
        self._heights_at: float | None = None
        self._clean: dict[int, tuple[float, np.ndarray]] = {}
        # Demosaicing leaves noise that is slightly correlated and mostly luminance.
        pool = rng.normal(0, 1, (SIZE + 211, SIZE + 211, 3)).astype(np.float32)
        pool = cv2.GaussianBlur(pool, (0, 0), 0.55)
        pool = 0.62 * pool + 0.60 * pool.mean(axis=2, keepdims=True) * np.sqrt(3)
        self._noise = pool / pool.std()
        self._sensor_rng = np.random.default_rng(self.seed + 104729)

    def _make_lawn(self, rng):
        """Swabbed in three directions, 60 degrees apart, then around the edge."""
        c = np.arange(SIZE, dtype=np.float32) + 0.5 - self.cx
        X, Y = np.meshgrid(c, c)
        load = np.ones((SIZE, SIZE), np.float32)
        a0 = rng.uniform(0, np.pi)
        for k in range(3):
            a = a0 + k * np.pi / 3 + rng.normal(0, 0.05)
            across = X * np.cos(a) + Y * np.sin(a) + smooth_noise(rng, X.shape, 3, 5.0)
            along = -X * np.sin(a) + Y * np.cos(a)
            line = cv2.GaussianBlur(rng.normal(0, 1, (900, 40)).astype(np.float32), (0, 0), sigmaX=2.4, sigmaY=3.6)
            line /= line.std()
            load += 0.030 * cv2.remap(line, (along / 26.0 + 20.0).astype(np.float32),
                                       (across + 450.0).astype(np.float32), cv2.INTER_LINEAR)
        load += smooth_noise(rng, X.shape, 170, 0.045) + smooth_noise(rng, X.shape, 6, 0.04)
        r = np.hypot(X, Y)
        load *= 1.0 + 0.16 * np.exp(-((r - self.plate_radius + 6) / 4.0) ** 2)
        self._lawn_load = np.clip(load, 0.2, 1.8) * np.clip(self.plate_radius - 1.0 - r, 0, 1)
        zone = self._zone_map if self._zone_map is not None else np.ones((SIZE, SIZE), np.float32)
        # single survivors make the edge of a zone grainy
        speck = np.clip(1.0 + smooth_noise(rng, X.shape, 200, 0.10), 0.6, 1.4)
        self._lawn_rate = (0.62 * np.clip(zone * speck, 0, 1)).astype(np.float32)
        self._lawn = np.zeros((SIZE, SIZE), np.float32)
        self._lawn_load = self._lawn_load.astype(np.float32)

    # ── time ─────────────────────────────────────────────────────────────────

    @property
    def incubation_h(self) -> float:
        """Hours at 37 C so far.  Runs at full speed first, then the plate ages ever slower."""
        if not self.dynamic:
            return REF_H
        left = T_END - 6.0 - OPEN_H
        return OPEN_H + left * (1.0 - np.exp(-HOURS_PER_UNIT * self.growth_rate * self._clock / left))

    def step(self, dt: float = 1.0):
        """Advance the incubation clock (exact for any ``dt``)."""
        if self.dynamic:
            self._clock += max(0.0, float(dt))

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics - same as step."""
        self.step(dt)

    def get_growth_data(self):
        """Colony radii (px) now and when the plate was opened, and growth in px/h."""
        t = self.incubation_h
        now, start = self.plate.radii(t), self.plate.radii(OPEN_H if self.dynamic else REF_H)
        rate = self.plate.radii(t + 0.5) - self.plate.radii(max(0.0, t - 0.5))
        return {
            "time_step": self._clock,
            "incubation_h": round(float(t), 2),
            "radii": [round(float(v), 2) for v in now],
            "initial_radii": [round(float(v), 2) for v in start],
            "growth_rates": [round(float(v), 4) for v in rate],
        }

    # ── the picture ──────────────────────────────────────────────────────────

    def _update_heights(self, t):
        if self._heights_at != t:
            render.heights(t, float(self.plate.travel(t)), self.plate.arrival, self.plate.travelled, self.plate.height, self._grain,
                           self._first, self._last, self._z, self._thick)
            if self.plate_type == "lawn":
                render.lawn_cover(t, 6.0, self._lawn_rate, self._lawn_load, self._lawn)
            self._heights_at = t

    def _render_white(self, t):
        d, p = self._dish, self.plate
        base = d.white + d.drops * float(np.exp(-max(0.0, t - OPEN_H) / 22.0))
        if self.plate_type == "lawn":
            a = 1.0 - np.exp(-2.1 * self._lawn[..., None])
            base += a * ((_CREAM * 0.955) * self._light[..., None] * (0.90 + 0.10 * self._lawn[..., None]) - base)
        if self._is_xgal:                      # some dye escapes and stains the agar around blue colonies
            ripe = float(1.0 - np.exp(-(max(0.0, t - 14.0) / 22.0) ** 1.5))
            stain = fast_blur(self._dye_map[::SS, ::SS] * np.minimum(self._thick, 1.5), 3.0 + 3.0 * ripe) * ripe * self._on_agar
            base *= np.exp(-stain[..., None] * np.array([0.60, 0.17, 0.04], np.float32))
        shadow = render.cast_shadow(self._thick, d.key)
        base *= (1.0 + (shadow - 1.0) * self._on_agar)[..., None]
        base = base.astype(np.float32)
        out = base.copy()
        dye = float(1.0 - np.exp(-(max(0.0, t - 10.0) / 8.0) ** 2))
        render.shade_white(t, p.arrival, p.owner, self._z, self._grain, self._first, self._last, base,
                           self._light, out, self._body, self._haze, self._gloss, self._fuzz, self._dye_map, dye, d.key[0], d.key[1], 0.055)
        return cv2.GaussianBlur(out, (0, 0), 0.50)

    def _render_gfp(self, t):
        p = self.plate
        base = self._dish.blue
        out = base.copy()
        if self.plate_type == "lawn":
            out += (1.0 - np.exp(-1.2 * self._lawn))[..., None] * self._excite[..., None] * np.float32([7, 14, 6])
        render.shade_gfp(t, p.arrival, p.owner, self._z, self._grain, self._first, self._last, base,
                         self._excite, out, self._glow, self._haze)
        light = out - base
        # emission is scattered in the agar and in the lens
        out += (fast_blur(light, 3.2) * 0.10 + fast_blur(light, 14.0) * 0.10) * np.float32([0.7, 1.0, 0.7])
        return cv2.GaussianBlur(out, (0, 0), 0.65)

    def _scene(self, mode):
        """Noise-free picture of the current state; cached until time moves on."""
        t = self.incubation_h
        kept = self._clean.get(mode)
        if kept is not None and kept[0] == t:
            return kept[1]
        self._update_heights(t)
        if mode == 2:
            img = self._render_gfp(t)
        elif mode == 1:
            img = cv2.transform(self._scene(0), _BLUE_GLASS)
        else:
            img = self._render_white(t)
        self._clean[mode] = (t, img)
        return img

    def set_focal_plane(self, z: float):
        """Set lens focus offset (0.0 = sharp focus)."""
        self.focal_plane = float(z)

    def _update_mode(self):
        channel = self.state_devices.get("Channel")
        if channel is None:
            return
        label = channel.get("label", channel.get("Label", "transmitted"))
        for key, mode in (("transmitted", 0), ("blue", 1), ("GFP", 2)):
            if key in label:
                self.mode = mode
                return

    def snap_frame(self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs) -> np.ndarray:
        """Take one 512x512x3 uint8 photograph of the plate as it is now."""
        self._update_mode()
        mode = self.mode if self.mode in (0, 1, 2) else 0
        img = self._scene(mode)
        blur = abs(float(self.focal_plane)) * 0.45
        if blur > 0.08:
            img = fast_blur(img, blur)
        scale = max(0.0, float(exposure) / 50.0) * max(0.0, float(intensity))
        oy, ox = self._sensor_rng.integers(0, 211, 2)
        out = np.empty((SIZE, SIZE, 3), np.uint8)
        read, shot = (1.2, 0.17) if mode == 2 else (0.7, 0.075)      # GFP needs a high gain
        _readout(img, self._dish.lens, self._noise, oy, ox, bool(self._sensor_rng.integers(2)),
                 scale, 0.8, read if scale > 0 else 0.6, shot, out)
        return out

    # ── ground truth ─────────────────────────────────────────────────────────

    def _visible(self, t):
        """Colonies one can see and tell apart in the picture right now."""
        n = len(self.x)
        if n == 0:
            return np.zeros(0, bool)
        self._update_heights(t)
        there = self._z > 0.0
        own = self.plate.owner[there]
        opaque = np.bincount(own, weights=1.0 - np.exp(-self._haze[own] * self._z[there]), minlength=n) / SS ** 2
        return (opaque >= VISIBLE_PX2) & ~self._confluent & ~self._mould

    def _morphology(self, t):
        """Textbook terms from the actual outline: pinprick, round, uneven or spreading."""
        uneven, r = self.plate.unevenness(t), self.plate.radii(t)
        return np.where(self._flat, "spreading", np.where(r < 2.5, "punctiform",
                                                          np.where(uneven > 0.10, "irregular", "circular")))

    def get_ground_truth(self):
        """What a perfect observer would write down for the plate as it is now."""
        t = self.incubation_h
        see = np.nonzero(self._visible(t))[0]
        radius, shape = self.plate.radii(t), self._morphology(t)
        n, n_blue = len(see), int(self._blue[see].sum())
        kinds, counts = np.unique(shape[see], return_counts=True)
        return {
            "n_colonies": n,
            "n_blue": n_blue,
            "n_white": n - n_blue,
            "n_gfp": int(self._gfp[see].sum()),
            "n_satellites": int(self._sat[see].sum()),
            "n_contaminants": int((self._mould & (radius > 1.0)).sum()),
            "blue_fraction": round(n_blue / n, 3) if n else 0,
            "morphology_counts": {str(k): int(c) for k, c in zip(kinds, counts)},
            "mean_colony_radius": round(float(radius[see].mean()), 1) if n else 0.0,
            "size_std": round(float(radius[see].std()), 1) if n else 0.0,
            "plate_type": self.plate_type,
            "distribution": self.distribution,
            "staining": self.staining,
            "incubation_h": round(float(t), 1),
            "zones_of_inhibition": [
                {"x": d["x"], "y": d["y"], "zone_diameter": d["radius"] * 2,
                 "antibiotic": d.get("antibiotic", "unknown")}
                for d in self.zone_discs
            ],
            "colony_positions": [
                {"x": round(float(self.x[i] + self.cx), 1), "y": round(float(self.y[i] + self.cy), 1),
                 "radius": round(float(radius[i]), 1), "is_blue": bool(self._blue[i]),
                 "has_gfp": bool(self._gfp[i]), "morphology": str(shape[i])}
                for i in see
            ],
        }
