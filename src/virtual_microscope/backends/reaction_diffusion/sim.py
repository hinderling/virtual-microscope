"""Min-protein waves on a supported lipid bilayer, driven by Gray-Scott reaction-diffusion.

The classic way to *see* a reaction-diffusion system: purified MinD and MinE on an artificial membrane,
filmed in TIRF. MinD (``U``, GFP) paints the membrane, a band of MinE (``V``, mScarlet) sweeps through and
strips it, and the bare membrane fills again. Bands curl into spirals, annihilate where they collide, stop
at holes in the bilayer and bend around them; other feed/kill rates freeze into spots, stripes, labyrinths.

``kinetics`` holds the chemistry, ``membrane`` the bilayer with its blemishes, ``optics`` the image
formation. One state (``U``, ``V`` and the membrane) drives every channel and the ground truth.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.reaction_diffusion import optics
from virtual_microscope.backends.reaction_diffusion.kinetics import (
    ghost_cells,
    gray_scott,
    periodic_noise,
    rate_maps,
)
from virtual_microscope.backends.reaction_diffusion.membrane import Membrane, grain_tile
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, hot_pixels
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline, sted_psf_sigma_mult
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

_CHUNK = 0.1          # s: light, temperature and pacemakers are refreshed this often
_WAVE_THRESHOLD = 0.10  # V above this counts as "inside a MinE band / spot"


class ReactionDiffusionSim(SimBase):
    """Gray-Scott reaction-diffusion of two membrane proteins, seen through a TIRF microscope.

        dU/dt = Du lap(U) - U V^2 + F (1 - U)
        dV/dt = Dv lap(V) + U V^2 - (F + K) V

    Channels (labels of the .cfg ``Channel`` group):

    - mode 0 ``both-species`` (white light, no filter): interference reflection, no label needed. The more
      protein sits on the membrane, the darker. Bare glass is brightest; vesicles show interference rings.
    - mode 1 ``activator-U``: MinD-GFP in TIRF.
    - mode 2 ``inhibitor-V``: MinE-mScarlet in TIRF.

    The SLM raises the feed rate and releases a little MinE (``excite``), or raises the kill rate
    (``inhibit``) where the light falls. Temperature speeds up the chemistry but not diffusion, so warm
    waves are faster and more tightly spaced.
    """

    continuous = True
    _default_temperature = 20.0
    instrument_class: str = "compound_microscope"
    supports_transmitted: bool = False
    wellplate_tiling: str | None = "toroidal"

    # (F, K) after Pearson 1993 and the xmorphia atlas. The travelling patterns use nearly equal
    # diffusion, as for two proteins on the same membrane: with Du = 2 Dv their fronts break into beads.
    PRESETS = {
        "waves":     {"F": 0.0105, "K": 0.0410, "Du": 0.24, "Dv": 0.19},
        "spirals":   {"F": 0.0135, "K": 0.0438, "Du": 0.24, "Dv": 0.18},
        "spots":     {"F": 0.0300, "K": 0.0620, "Du": 0.24, "Dv": 0.12},
        "stripes":   {"F": 0.0400, "K": 0.0600, "Du": 0.24, "Dv": 0.12},
        "mitosis":   {"F": 0.0367, "K": 0.0645, "Du": 0.24, "Dv": 0.12},
        "coral":     {"F": 0.0580, "K": 0.0630, "Du": 0.24, "Dv": 0.12},
        "labyrinth": {"F": 0.0290, "K": 0.0570, "Du": 0.24, "Dv": 0.12},
    }
    # How the sample is found: phase singularities of this size (px) for waves, or this many nuclei,
    # and how long (model time) it has been running already. Some membrane is still untouched.
    _HISTORY = {
        "waves": ("train", 60, 700), "spirals": ("phase", 30, 1300),
        "spots": ("nuclei", 16, 5000), "stripes": ("nuclei", 14, 4200), "mitosis": ("nuclei", 22, 5000),
        "coral": ("nuclei", 14, 5000), "labyrinth": ("nuclei", 12, 3200),
    }

    # Model time per second. Spots and stripes develop slowly, so their film runs faster.
    _PACE = {"waves": 36, "spirals": 36, "spots": 100, "stripes": 100, "mitosis": 120, "coral": 100,
             "labyrinth": 100}
    # Slow drift of the local kill rate, as strong as each pattern takes without losing its character.
    _DRIFT = {"waves": 0.012, "spirals": 0.012, "spots": 0.024, "stripes": 0.012, "mitosis": 0.028,
              "coral": 0.015, "labyrinth": 0.012}

    # PSF (camera px), peak signal, buffer background, share of the signal in the wide glow, grain
    _PSF = {10: 0.85, 20: 0.95, 40: 1.25, 100: 2.0}
    _GRAIN = {10: 0.030, 20: 0.045, 40: 0.060, 100: 0.070}
    _LEVEL = {0: (172.0, 0.0, 0.0), 1: (158.0, 16.0, 0.10), 2: (172.0, 10.0, 0.09)}
    _NOISE = {0: (1.5, 0.22), 1: (2.0, 0.50), 2: (2.0, 0.52)}   # read noise, shot-noise factor

    def __init__(
        self,
        grid_size: int = 640,
        viewport_width: int = 512,
        viewport_height: int = 512,
        preset: str = "waves",
        F: float = None,
        K: float = None,
        Du: float = None,
        Dv: float = None,
        dt: float = 1.0,
        steps_per_snap: int | None = None,
        seed: int = 42,
        fixed_dt: float = 0.0,
        noise_amplitude: float | None = None,
    ):
        """``steps_per_snap * dt`` is the model time that passes per simulated second (default: a pace at
        which the preset is fun to watch).

        ``noise_amplitude`` is the relative size of the slow drift of the local kill rate, which keeps
        the pattern alive (spirals meander, spots divide and vanish) instead of freezing it.
        """
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )
        self._preset = preset if preset in self.PRESETS else "waves"
        params = self.PRESETS[self._preset]
        self.F = float(params["F"] if F is None else F)
        self.K = float(params["K"] if K is None else K)
        self.Du = float(params["Du"] if Du is None else Du)
        self.Dv = float(params["Dv"] if Dv is None else Dv)
        self.dt = float(dt)
        self.steps_per_snap = int(self._PACE[self._preset] if steps_per_snap is None else steps_per_snap)
        self.noise_amplitude = float(self._DRIFT[self._preset] if noise_amplitude is None else noise_amplitude)
        self._seed = int(seed)

        self.sample_capabilities = {
            "instrument_class": "compound_microscope",
            "supports_transmitted": False,
        }
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 162.0
        self._sample_fluorophores = [
            SampleFluorophore("activator_u", 1, "TagGFP2"),
            SampleFluorophore("inhibitor_v", 2, "mScarlet3"),
        ]
        # Only carries photobleaching and objective metadata for the SimBase hooks.
        self._pipeline = {m: OpticalPipeline(rng_seed=self._seed + 200 + m) for m in (0, 1, 2)}

        self._stim_strength = 0.025     # feed rate added by light (excite)
        self._inhibit_strength = 0.02   # kill rate added by light (inhibit)
        self._release = 0.03            # MinE released by light per unit of model time (excite)
        self._slm_mode = 0
        self._stim_mask = None
        self._prepare_sample()

    # -- sample preparation -------------------------------------------------------------------------

    def _prepare_sample(self) -> None:
        shape = (self.height, self.width)
        rng = np.random.default_rng(self._seed)
        self._cam_rng = np.random.default_rng(self._seed + 31337)
        self.membrane = Membrane(self.width, self.height, self._seed)
        self._ghosts = ghost_cells(self.membrane.solid)

        # Uneven lipids: fronts run faster here than there, so nothing stays a perfect ring.
        self._feed0 = (self.F * (1.0 + 0.07 * periodic_noise(shape, 40, rng))).astype(np.float32)
        self._kill0 = (self.K * (1.0 + 0.007 * periodic_noise(shape, 26, rng)
                                 + 0.007 * periodic_noise(shape, 7, rng))).astype(np.float32)
        self._wobble = periodic_noise(shape, 24, rng), periodic_noise(shape, 24, rng)
        self._f_map = np.empty(shape, np.float32)
        self._fk_map = np.empty(shape, np.float32)
        self._light = np.zeros(shape, np.float32)   # light dose felt by the proteins, follows the mask
        self._dark = True
        self._temp = None
        self._time = 0.0                            # model time
        self._clock = 0.0                           # seconds, for thermal motion
        self._static = None

        u, v = self._first_pattern(rng)
        pad = (1, 1, 1, 1, cv2.BORDER_WRAP)
        self._u = np.ascontiguousarray(cv2.copyMakeBorder(u, *pad))
        self._v = np.ascontiguousarray(cv2.copyMakeBorder(v, *pad))
        self._ub, self._vb = self._u.copy(), self._v.copy()
        self._place_pacemakers(rng)
        self._integrate(self._HISTORY[self._preset][2], 1.0)
        self._time = 0.0

    def _first_pattern(self, rng):
        """Protein was added a while ago: waves with a few broken ends, or scattered nuclei."""
        shape = (self.height, self.width)
        kind, size, _ = self._HISTORY[self._preset]
        if kind != "nuclei":
            # The angle of a smooth random vector field winds around its zeros: ready-made spiral cores.
            a, b = periodic_noise(shape, size, rng), periodic_noise(shape, size, rng)
            phase = np.arctan2(b, a) / (2 * np.pi)
            if kind == "train":   # plus a wave train marching one way (whole periods keep it seamless)
                ang = rng.uniform(0, 2 * np.pi)
                nx, ny = (int(round(4.6 * f)) for f in (np.cos(ang), np.sin(ang)))
                phase = (phase + nx * (np.arange(self.width) / self.width)[None]
                         + ny * (np.arange(self.height) / self.height)[:, None])
            phase = phase % 1.0
            band = phase < 0.12
            u = np.where(band, 0.4, np.clip((phase - 0.12) / 0.6 + 0.1, 0, 1)).astype(np.float32)
            v = np.where(band, 0.3, 0.0).astype(np.float32)
            carpet = periodic_noise(shape, 45, rng) > 0.8
            u[carpet], v[carpet] = 1.0, 0.0
        else:
            u, v = np.ones(shape, np.float32), np.zeros(shape, np.float32)
            n = max(2, int(round(size * self.width * self.height / 512.0 ** 2)))
            for _ in range(n):
                g = self._bump(rng.uniform(0, self.width), rng.uniform(0, self.height), rng.uniform(4, 9))
                u, v = np.minimum(u, 1.0 - 0.6 * g), np.maximum(v, 0.42 * g)
        return cv2.GaussianBlur(u, (0, 0), 2.0), cv2.GaussianBlur(v, (0, 0), 2.0)

    def _bump(self, cx: float, cy: float, sigma: float) -> np.ndarray:
        x = (np.arange(self.width) + 0.5 - cx + self.width / 2) % self.width - self.width / 2
        y = (np.arange(self.height) + 0.5 - cy + self.height / 2) % self.height - self.height / 2
        return np.exp(-(y[:, None] ** 2 + x[None] ** 2) / (2 * sigma ** 2)).astype(np.float32)

    def _place_pacemakers(self, rng) -> None:
        """Clumps of MinE stuck to the membrane now and then start a new ring (or seed new spots)."""
        n = max(1, int(round(5 * self.width * self.height / 512.0 ** 2)))
        self._pacers = []
        for _ in range(n):
            g = self._bump(rng.uniform(0, self.width), rng.uniform(0, self.height), rng.uniform(2.1, 2.4))
            g *= self.membrane.solid
            y, x = np.nonzero(g > 0.02)
            period = rng.uniform(17, 34)
            self._pacers.append(((y + 1) * (self.width + 2) + x + 1, g[y, x], period, rng.uniform(0, period)))

    # -- state access -------------------------------------------------------------------------------

    @property
    def U(self) -> np.ndarray:
        """Free MinD on the membrane, one value per world pixel (live view)."""
        return self._u[1:-1, 1:-1]

    @U.setter
    def U(self, value) -> None:
        self._u[1:-1, 1:-1] = value

    @property
    def V(self) -> np.ndarray:
        """MinE (in complex with MinD) on the membrane (live view)."""
        return self._v[1:-1, 1:-1]

    @V.setter
    def V(self, value) -> None:
        self._v[1:-1, 1:-1] = value

    # -- dynamics -----------------------------------------------------------------------------------

    def _temp_rate_factor(self) -> float:
        """Speed of the chemistry relative to 20 C; below about 9 C the lipid gels and all but stops it."""
        temp = self._get_temperature() if self._temp is None else self._temp
        return float(1.6 ** ((temp - 20.0) / 10.0) / (1.0 + np.exp((9.0 - temp) / 1.5)))

    def _integrate(self, model_time: float, rate: float) -> None:
        """Advance the PDE. ``rate`` speeds up reactions only, which also tightens the pattern."""
        diffusion_time = model_time / max(rate, 1e-6)
        n = max(1, int(np.ceil(max(model_time, max(self.Du, self.Dv) * diffusion_time / 0.25) - 1e-6)))
        drift = self._clock * 2 * np.pi
        rate_maps(self._feed0, self._kill0, *self._wobble,
                  self.noise_amplitude * np.cos(drift / 47.0), self.noise_amplitude * np.sin(drift / 61.0),
                  self._light, self._stim_strength if self._slm_mode == 0 else 0.0,
                  self._inhibit_strength if self._slm_mode else 0.0, self._f_map, self._fk_map)
        gray_scott(self._u, self._v, self._ub, self._vb, n,
                   self.Du * diffusion_time / n, self.Dv * diffusion_time / n, model_time / n,
                   self._f_map, self._fk_map, *self._ghosts)
        self._time += model_time

    def _advance(self, dt: float, chunks: int, model_rate: float) -> None:
        """Move on by ``dt`` seconds in equal chunks; inputs are eased so nothing switches abruptly."""
        h = dt / chunks
        target = self._get_temperature()
        for _ in range(chunks):
            self._temp = target if self._temp is None else (
                target + (self._temp - target) * np.exp(-h / 4.0))      # the chamber takes its time
            rate = self._temp_rate_factor()
            model_time = h * model_rate * rate
            if self._stim_mask is not None or not self._dark:
                keep = np.float32(np.exp(-h / 0.7))
                self._light *= keep
                if self._stim_mask is not None:
                    self._light += (1.0 - keep) * self._stim_mask
                self._dark = float(self._light.max()) < 1e-3
                if self._slm_mode == 0:
                    # MinE needs MinD to hold on to: once the patch is stripped, little more can bind.
                    self.V += min(model_time, 5.0) * self._release * self._light * self.membrane.solid * self.U
            flat = self._v.reshape(-1)
            for cells, weight, period, phase in self._pacers:
                t = (self._clock + phase) % period
                if t < 2.5:   # swells from a point, then the membrane around it tips over
                    flat[cells] += np.float32(min(h, 0.2) * 2.0 * np.sin(np.pi * t / 2.5) ** 2) * weight
            self._integrate(model_time, rate)
            self._clock += h
        self.membrane.step(min(dt, 5.0))

    def step(self, dt: float = 1.0) -> None:
        """Advance by ``dt`` seconds. Small and large steps follow the same course."""
        dt = float(dt)
        if dt > 0.0:
            self._advance(dt, int(np.ceil(dt / _CHUNK - 1e-6)) or 1, self.steps_per_snap * self.dt)

    def step_autonomous(self, dt: float = 1.0) -> None:
        """Advance with the current SLM mode (called by the realtime engine)."""
        self._read_slm_mode()
        self.step(dt)

    def fast_forward(self, dt: float) -> None:
        """Catch up after a long unobserved gap with a bounded amount of work."""
        dt = float(dt)
        if dt <= 0.0:
            return
        shown = min(dt, 10.0)
        self.step(shown)
        rate = self.steps_per_snap * self.dt * self._temp_rate_factor()
        self._time += (dt - shown) * rate

    # -- light --------------------------------------------------------------------------------------

    def _read_slm_mode(self) -> None:
        dev = self.state_devices.get("SLM-Mode")
        if dev:
            self._slm_mode = 1 if dev.get("label", dev.get("Label", "excite")) == "inhibit" else 0

    def _handle_mask(self, mask) -> None:
        """Project an SLM pattern onto the membrane (camera frame, or already in world coordinates)."""
        self._read_slm_mode()
        mask = np.asarray(mask)
        if not mask.any():
            self._stim_mask = None
            return
        if mask.shape == (self.height, self.width) != (self.viewport_height, self.viewport_width):
            self._stim_mask = np.clip(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5), 0.0, 1.0)
            return
        x0, y0, scale = self._window()
        fw = min(int(round(self.viewport_width / scale)), self.width)
        fh = min(int(round(self.viewport_height / scale)), self.height)
        spot = cv2.resize(mask.astype(np.float32), (fw, fh), interpolation=cv2.INTER_AREA)
        spot = np.clip(cv2.GaussianBlur(spot, (0, 0), 1.5), 0.0, 1.0)
        world = np.zeros((self.height, self.width), np.float32)
        world[np.ix_((np.arange(fh) + int(round(y0))) % self.height,
                     (np.arange(fw) + int(round(x0))) % self.width)] = spot
        self._stim_mask = world

    # -- views of the world -------------------------------------------------------------------------

    def _window(self) -> tuple[float, float, float]:
        """World position of the view's top-left corner and camera px per world px."""
        fov = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        cx = float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width / 2.0
        cy = float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height / 2.0
        scale = self.viewport_width / fov
        return cx - fov / 2.0, cy - self.viewport_height / scale / 2.0, scale

    @staticmethod
    def _view(field: np.ndarray, win, w: int, h: int) -> np.ndarray:
        """Resample a periodic world map into the view (bicubic, sub-pixel stage positions)."""
        x0, y0, s = win
        ix, iy = int(np.floor(x0)), int(np.floor(y0))
        if s == 1.0 and x0 == ix and y0 == iy:
            return field.take(np.arange(iy, iy + h), 0, mode="wrap").take(
                np.arange(ix, ix + w), 1, mode="wrap")
        m = 3
        cut = field.take(np.arange(iy - m, iy + int(np.ceil(h / s)) + m + 2), 0, mode="wrap").take(
            np.arange(ix - m, ix + int(np.ceil(w / s)) + m + 2), 1, mode="wrap")
        shift = np.array([[1 / s, 0, x0 - ix + m + 0.5 / s - 0.5], [0, 1 / s, y0 - iy + m + 0.5 / s - 0.5]])
        return cv2.warpAffine(cut, shift, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _tile(win, w: int, h: int, objective: int, dx: int, dy: int) -> np.ndarray:
        """Window into the shared grain, anchored to the sample so that it moves with the stage."""
        tile = grain_tile(objective)
        ix, iy = (int(np.floor(win[0] * win[2])) + dx) % 512, (int(np.floor(win[1] * win[2])) + dy) % 512
        if w <= 512 and h <= 512:
            return tile[iy:iy + h, ix:ix + w]
        return tile.take(np.arange(iy, iy + h), 0, mode="wrap").take(np.arange(ix, ix + w), 1, mode="wrap")

    def _bilayer(self, win, w: int, h: int, objective: int):
        """Cover, second-layer islands, amount of membrane, protein on bare glass; cached while the stage rests."""
        key = (win, w, h, objective)
        if self._static is None or self._static[0] != key:
            s, mem = win[2], self.membrane
            grain = self._tile(win, w, h, objective, self._seed * 37, self._seed * 91)
            soft = 1.5 * self._PSF[objective]
            edge = self._view(mem.edge, win, w, h) * s
            cover = np.clip(0.5 + edge / (2 * soft), 0, 1)
            cover = cover * cover * (3 - 2 * cover)
            isle = np.clip(0.5 + self._view(mem.island, win, w, h) * s / (2 * soft), 0, 1)
            amount = self._view(mem.mottle, win, w, h) * (1 + 0.24 * isle) + 0.022 * grain
            # Protein that sticks to bare glass: dim and blotchy.
            bare = (1 - cover) * (0.14 + 0.025 * grain + 0.10 * (self._view(mem.mottle, win, w, h) - 1) * 6)
            self._static = key, cover, isle, (cover * amount).astype(np.float32), bare.astype(np.float32)
        return self._static[1:]

    # -- image formation ----------------------------------------------------------------------------

    def _scene(self, mode: int, win, w: int, h: int, objective: int) -> np.ndarray:
        """Noise-free light reaching the camera from the sample, before illumination and defocus."""
        mem, s, psf = self.membrane, win[2], self._PSF[objective]
        px, py = self.width * s, self.height * s
        protein = np.empty((self.height, self.width), np.float32)
        optics.protein_maps(self._u, self._v, mode, self._HISTORY[self._preset][0] != "nuclei", protein)
        signal = self._view(protein, win, w, h)
        cover, isle, amount, bare = self._bilayer(win, w, h, objective)

        def to_view(x, y):
            return ((x - win[0]) * s - 0.5) % px, ((y - win[1]) * s - 0.5) % py

        sx, sy = to_view(mem.speck_x + mem.speck_reach * mem.wiggle[0],
                         mem.speck_y + mem.speck_reach * mem.wiggle[1])
        fx, fy = to_view(*mem.fly)
        extra = bare.copy() if mode else np.zeros((h, w), np.float32)
        # Three slides of grain, each swapped for a fresh one while invisible: the texture boils.
        phase = self._clock / 1.6 + np.arange(3) / 3.0
        turn = np.floor(phase).astype(int)
        weight = self._GRAIN[objective] * np.sqrt(2 / 3) * np.sin(np.pi * (phase - turn))
        slides = [self._tile(win, w, h, objective, int(turn[k] * 7919 + k * 173), int(turn[k] * 6101 + k * 331))
                  for k in range(3)]
        out = np.empty((h, w), np.float32)

        if mode == 0:
            r_um = mem.speck_r
            size = np.maximum(3.2 * psf, (1.0 + 2.6 * r_um) * s)
            optics.rings(extra, sx, sy, size, 5.0 / size ** 2, mem.speck_phase,
                         0.07 + 0.16 * np.minimum(mem.speck_gain, 1.3) * mem.speck_tint[0], psf, px, py)
            size = mem.fly_r * s * 1.5
            near = np.clip(1.25 - mem.fly_z, 0, 1)
            optics.rings(extra, fx, fy, size, 26.0 / size ** 2, 9.0 * mem.fly_z,
                         0.55 * mem.fly_amp * near, psf, px, py)
            shade = cover * (0.05 + 0.07 * isle) + 0.54 * signal * amount
            level = self._LEVEL[0][0]
            optics.compose((level * (1.0 - shade)).astype(np.float32), np.ones((h, w), np.float32),
                           level * extra, *slides, *(0.35 * weight), out)
            return np.maximum(out, 0.0)

        level, buffer, glow = self._LEVEL[mode]
        here = optics.sample(protein, mem.speck_x, mem.speck_y)
        sigma = np.hypot(psf, mem.speck_r * s)
        amp = np.minimum(1.5, 0.5 * s / sigma) * mem.speck_tint[mode - 1] * (
            mem.speck_gain * (0.08 + here) + mem.speck_glow)
        optics.spots(extra, sx, sy, sigma, amp, px, py)
        cx, cy = to_view(*mem.clu)
        amp = (0.9 * s / psf) ** 0.7 * mem.clu_amp * np.sin(np.pi * mem.clu_age) ** 2 * optics.sample(protein, *mem.clu)
        optics.spots(extra, cx, cy, np.full(len(cx), psf * 1.05), amp * (1.0 if mode == 1 else 0.7), px, py)
        optics.spots(extra, fx, fy, (0.6 * mem.fly_r * (0.7 + 1.6 * mem.fly_z)) * s,
                     mem.fly_amp * np.clip(1.15 - mem.fly_z, 0, 1) * (0.55 if mode == 1 else 0.4), px, py)
        optics.compose(signal, amount, extra, *slides, *weight, out)
        haze = fast_blur(out, 14.0 * s ** 0.5)
        return np.maximum(level * ((1.0 - glow) * out + glow * haze) + buffer, 0.0)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Clean photon field in the view for one fluorophore (used by the modular rig's mixer)."""
        return self._scene(mode_id, self._window(), self.viewport_width, self.viewport_height,
                           self._optical_objective())

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Clean image of the whole world, one pixel per world pixel."""
        img = self._scene(mode, (0.0, 0.0, 1.0), self.width, self.height, 10)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _optical_objective(self) -> int:
        return self.current_objectiv if self.current_objectiv in self._PSF else 10

    def _render_transmitted_fields(self) -> OpticalPathField:
        """In plain transmitted light a protein monolayer is invisible: an empty coverslip."""
        zeros = np.zeros((self.viewport_height, self.viewport_width), dtype=np.float32)
        return OpticalPathField(opd=zeros, absorb=zeros, scatter=zeros,
                                scale=float(self.current_objectiv) / 10.0)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs) -> np.ndarray:
        """Take one camera frame (uint8). Taking a picture never changes the sample."""
        self._update_mode()
        self._update_objectif()
        if mask is None:
            self._stim_mask = None
        else:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular = self._try_modular_snap(exposure, intensity)
        if modular is not None:
            return modular

        w, h = self.viewport_width, self.viewport_height
        if self.mode in self._extra_channels:
            img = self._extra_channels[self.mode]["image"]
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            img = self._view(img.astype(np.float32), self._window(), w, h)
        else:
            img = self._render_raw_fluo_channel(self.mode)
        img = self._apply_off_axis_lateral_shift(img)
        img = self._apply_sample_rotation(img)
        if self.mode != 0:   # these hooks clip floats to [0, 1]
            if any(abs(v) >= 1e-6 for v in self._active_lightsheet_offsets()):
                img = self._apply_lightsheet_envelope(img / 255.0) * 255.0
            grating = self.state_devices.get("SIMPattern")
            if grating and abs(float(grating.get("k_lp_per_px", 0.0))) >= 1e-9:
                img = self._apply_sim_pattern(img / 255.0) * 255.0
        return self._expose(img, exposure, intensity)

    def _expose(self, img: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Bleaching, defocus, illumination and the sCMOS camera."""
        mode, h, w = self.mode, *img.shape[:2]
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") or {}
            if (fw.get("label") or fw.get("Label") or "") not in modality["channels_allowed"]:
                return np.zeros((h, w), dtype=np.uint8)
        exposure = min(float(exposure), float(modality.get("exposure_ceiling_ms", float("inf"))))

        pipe = self._pipeline.get(mode)
        if pipe is not None and pipe.photobleach_rate > 0 and mode > 0:
            fluor = self._active_fluorophore()
            rate = (pipe.photobleach_rate * modality.get("bleach_rate_mult", 1.0)
                    * (float(fluor.bleach_kx) if fluor is not None else 1.0))
            if pipe._bleach_map is None or pipe._bleach_map.shape != img.shape:
                pipe._bleach_map = np.zeros(img.shape, dtype=np.float64)
            pipe._bleach_map += img / 255.0 * exposure * rate
            pipe._total_exposure += exposure
            img = img * np.exp(-pipe._bleach_map).astype(np.float32)

        blur = float(modality.get("psf_sigma_mult", 1.0))
        sted = self._active_sted_saturation()
        if sted > 0.0:
            blur *= sted_psf_sigma_mult(sted)
        if blur > 1.0:
            img = fast_blur(img, self._PSF[self._optical_objective()] * np.sqrt(blur * blur - 1.0))
        dz = abs(float(self.focal_plane) - float(self.tissue_z)) - 0.5 * float(self._dof)
        if dz > 0.0:
            img = optics.defocus(img, min(2.0 * dz * self._blur_scale_table.get(self.current_objectiv, 0.5), 60.0))

        light = max(0.0, exposure / 50.0 * float(intensity))
        img = img * (np.float32(light) * optics.illumination(h, w, min(mode, 2)))
        idx, amp = hot_pixels((h, w), seed=20260924 + h * 31 + w, intensity=(6.0, 26.0), fraction=6e-5)
        img.reshape(-1)[idx] += amp * np.float32(max(0.0, exposure) / 50.0)
        img += np.float32(2.4)
        read, shot = self._NOISE[min(mode, 2)]
        noise = self._cam_rng.standard_normal(img.shape, dtype=np.float32)
        img += noise * np.sqrt(np.float32(read * read) + np.float32(shot * shot) * np.maximum(img, 0.0))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Linear exposure scaling (for callers that use the SimBase hook directly)."""
        scale = max(0.0, float(exposure) / 50.0 * float(intensity))
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def reset(self, seed: int | None = None) -> None:
        """Start over with a fresh sample (same seed unless a new one is given)."""
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(self._seed)
        self._stim_mask = None
        self._prepare_sample()
        if self._spectral_mixer is not None:
            self._spectral_mixer.invalidate()
        self._snap_count = 0

    # -- ground truth -------------------------------------------------------------------------------

    def get_wave_mask(self) -> np.ndarray:
        """Boolean camera-space mask of MinE bands/spots: what a threshold on ``inhibitor-V`` should find."""
        win = self._window()
        v = self._view(self.V, win, self.viewport_width, self.viewport_height)
        cover = self._bilayer(win, self.viewport_width, self.viewport_height, self._optical_objective())[0]
        return (v > _WAVE_THRESHOLD) & (cover > 0.5)

    def get_wave_speed(self, n_steps: int = 40) -> float:
        """Front speed (px per unit of model time): newly covered area per front length."""
        saved = [a.copy() for a in (self._u, self._v)]
        clock = self._time
        before = (self.V > _WAVE_THRESHOLD) & self.membrane.solid
        self._integrate(float(n_steps), 1.0)
        after = (self.V > _WAVE_THRESHOLD) & self.membrane.solid
        self._u[:], self._v[:] = saved
        self._time = clock
        # A band has a front and a back of equal length.
        outline = int(before.sum()) - int(cv2.erode(before.astype(np.uint8), np.ones((3, 3), np.uint8)).sum())
        return float((after & ~before).sum() / max(0.5 * outline, 1.0) / n_steps)

    def get_pattern_stats(self) -> dict:
        """Statistics of the current pattern on the membrane (holes excluded)."""
        on = self.membrane.solid
        u, v = self.U[on], self.V[on]
        n_active = int((v > _WAVE_THRESHOLD).sum())
        return {
            "coverage_v": round(n_active / max(1, int(on.sum())), 3),
            "mean_v": round(float(v.mean()), 4),
            "max_v": round(float(v.max()), 4),
            "mean_u": round(float(u.mean()), 4),
            "n_active_pixels": n_active,
            "membrane_fraction": round(float(on.mean()), 3),
            "grid_size": self.width,
            "F": self.F,
            "K": self.K,
            "time": self._time,
        }

    def get_ground_truth(self) -> dict:
        """Return full ground truth for grading."""
        stats = self.get_pattern_stats()
        stats["slm_mode"] = "inhibit" if self._slm_mode == 1 else "excite"
        return stats
