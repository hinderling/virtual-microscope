"""ZebrafishSim: a living zebrafish larva (about 4 days old) on a compound microscope.

Side view, head to the left, embedded in soft agarose. What moves, moves because one
shared state says so in every channel:

* the two-chamber heart beats (atrium first) and nudges the tissue around it,
* blood cells circulate through heart, gill arches, aorta, segmental vessels and veins,
* the unsedated animal gulps, turns its eyes, flutters its fin and flicks its tail,
* food-free gut contracts in slow waves, pigment cells slowly spread and contract.

Channels
  0  brightfield (RGB)       refraction and pigments of the whole animal
  1  flk1-GFP                endothelium of all blood vessels
  2  myl7-mCherry            heart muscle

World: 1024 x 512 units of 5 um; at 10x one field (512 units) shows half of the larva.

Modules: ``anatomy`` paints the resting animal into an atlas, ``heart`` and
``circulation`` hold the moving parts, ``optics`` turns everything into an image.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.zebrafish import optics as op
from virtual_microscope.backends.zebrafish.anatomy import (
    EYE, SWIM_BLADDER, Z_FAR, Z_MID, Z_NEAR,
)
from virtual_microscope.backends.zebrafish.atlas import INK_TOP, get_atlas
from virtual_microscope.backends.zebrafish.circulation import FLOW_WAVE, Circulation, splat_cells
from virtual_microscope.backends.zebrafish.heart import CENTRE, NTH, Z_HEART, Heart, atrial_squeeze, paint_heart, ventricular_squeeze
from virtual_microscope.backends.zebrafish.textures import tiles
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

_TOPS = np.array(INK_TOP, np.float32) / 255.0
_DRUG_HEART = (1.0, 0.50, 0.20, 0.05)      # heart rate left at each tricaine step
_TAU_TEMP = 3.0                            # s, bath temperature reaching the animal
_TAU_DRUG = 4.0                            # s, tricaine washing in and out
_SUBSTEP = 0.025                           # s, longest internal time step


class _FastPipeline(OpticalPipeline):
    """Fluorescence camera chain with noise taken from a pre-drawn tile (a tenth of the cost)."""

    def _apply_noise(self, img, exposure_ms=50.0):
        t = op.noise_tile()
        h, w = img.shape[:2]
        oy, ox = self.rng.integers(0, 1024 - np.array([h, w]) + 1) if max(h, w) <= 1024 else (0, 0)
        if h > 1024 or w > 1024:
            z = self.rng.standard_normal((h, w), dtype=np.float32)
        else:
            z = t[oy:oy + h, ox:ox + w]
        f = img.astype(np.float32)
        gain = 1.0 / (self.noise_cfg["photon_scale"] * max(exposure_ms / 50.0, 0.1))
        f += z * np.sqrt(np.maximum(f, 0.0) * np.float32(gain) + np.float32(self.noise_cfg["read_std"] ** 2))
        return np.clip(f, 0.0, 255.0)


class ZebrafishSim(SimBase):
    """Zebrafish larva with beating heart, circulating blood and natural small movements."""

    continuous = True
    wellplate_step_dt: float = 0.05
    world_pixel_size_um: float = 5.0

    def __init__(self, n_rbc=900, cardiac_freq=2.5,
                 world_width=1024, world_height=512, seed=42,
                 viewport_width=512, viewport_height=512,
                 internal_scale=2):
        super().__init__(
            width=world_width, height=world_height,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mCherry(587/610)", "ORANGE"): 2,
            },
        )
        self._seed = seed
        self.rgb_mode = True
        # Open on head, heart and trunk so that heartbeat and blood flow are in view at once
        if world_width >= 1024 and viewport_width == 512:
            self.camera_offset = np.array([75.0, 0.0])
        self._dof_table = {10: 6.0, 20: 3.0, 40: 1.5, 100: 0.6}

        # Physiology. ``_phase`` counts heartbeats; it is integrated, so rate changes never make it jump.
        self._base_cardiac_freq = float(cardiac_freq)
        self._q10 = 2.0
        self._temperature = self._temp_target = 28.0
        self._anesthesia_factor = self._drug_target = 1.0
        self._phase = 0.0
        self._pericardial_edema = self._edema_now = 0.0

        rng = np.random.default_rng([int(seed), 91])
        self._move_rng = np.random.default_rng([int(seed), 92])
        self._heart = Heart(rng)
        self._atlas = get_atlas(int(seed))
        self._blood = Circulation(self._atlas.vessels, n_rbc, rng)
        self._n_rbc = self._blood.n
        self._n_isv = self._atlas.n_isv
        self._isv_growth = np.ones(self._n_isv)
        self._isv_now = np.ones(self._n_isv)
        self._medium = op.Medium(int(seed), world_width, world_height)
        self._medium_cache = (None, None)
        self._bf_rng = np.random.default_rng(seed + 7707)

        # Voluntary movements are scheduled ahead in simulation time, independent of the step size
        self._twitch = (-10.0, 1.0, 1.0)                 # start, amplitude, sign
        self._next_twitch = float(rng.uniform(7.0, 12.0))
        self._gaze = (-10.0, 0.0, 0.0)                   # start, from, to (rad)
        self._next_gaze = float(rng.uniform(3.0, 6.0))
        self._fin_beat = (-10.0, 0.0, 1)                 # start, amplitude, number of strokes
        self._next_fin = float(rng.uniform(2.0, 5.0))
        self._gut_phase = float(rng.uniform(0, 6.28))
        self._gulp_phase = 0.0
        self._wander = rng.uniform(0, 6.28, 10)

        self._pipeline = {
            1: _FastPipeline(psf_sigma=0.62, noise={"photon_scale": 6.0, "read_std": 1.7}, rng_seed=seed + 701),
            2: _FastPipeline(psf_sigma=0.62, noise={"photon_scale": 6.0, "read_std": 1.7}, rng_seed=seed + 702),
        }
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 154.0
        self._sample_fluorophores = [
            SampleFluorophore("vasculature", 1, "eGFP"),
            SampleFluorophore("heart", 2, "mCherry"),
        ]
        # Let the cells spread through the network before the first picture
        for _ in range(500):
            self._advance_blood(0.05, 0.05 * self._cardiac_freq)

    # ── Physiology ───────────────────────────────────────────────────────

    @property
    def _cardiac_freq(self) -> float:
        """Current heart rate in Hz from the bath temperature and the drug in the tissue."""
        q10 = self._q10 ** ((self._temperature - 28.0) / 10.0)
        return self._base_cardiac_freq * q10 * self._anesthesia_factor

    @property
    def _strength(self) -> float:
        """Contractility: deep anaesthesia weakens the beat as well as slowing it."""
        return 0.72 + 0.28 * min(1.0, self._anesthesia_factor / 0.5)

    @property
    def _mobility(self) -> float:
        """Voluntary movement; the first thing tricaine takes away."""
        a = np.clip((self._anesthesia_factor - 0.45) / 0.5, 0.0, 1.0)
        return float(a * a * (3 - 2 * a))

    @property
    def _rbc_param(self) -> np.ndarray:
        """Fraction of its current vessel that each blood cell has travelled."""
        return self._blood.s / self._blood.length[self._blood.vessel]

    def _heart_state(self) -> dict:
        return self._heart.state(self._phase, self._strength, self._edema_now)

    def _ventricle_state(self):
        """(equivalent radius in world units, wall thickening relative to rest) of the ventricle."""
        st = self._heart_state()
        return _mean_radius(st["rv"]), float((st["rv"] - st["rv_in"]).mean() / (self._heart.rv0 * (1 - self._heart.wall_v)).mean())

    def _atrium_state(self):
        st = self._heart_state()
        return _mean_radius(st["ra"]), float((st["ra"] - st["ra_in"]).mean() / (self._heart.ra0 * (1 - self._heart.wall_a)).mean())

    def _read_temperature(self):
        """Bath temperature set on the controller; the animal follows within seconds."""
        dev = self.state_devices.get("Temperature")
        if dev:
            try:
                self._temp_target = float(dev.get("label", "28"))
            except (ValueError, TypeError):
                self._temp_target = 28.0

    def _read_anesthesia(self):
        """Tricaine concentration set on the perfusion."""
        dev = self.state_devices.get("Anesthesia")
        if dev:
            try:
                k = int(dev.get("state", 0))
            except (ValueError, TypeError):
                k = 0
            self._drug_target = _DRUG_HEART[min(max(k, 0), len(_DRUG_HEART) - 1)]

    def _auto_step_tick(self):
        self._read_temperature()
        self._read_anesthesia()
        super()._auto_step_tick()

    # ── Dynamics ─────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0):
        """Advance the animal by ``dt`` seconds."""
        self._read_temperature()
        self._read_anesthesia()
        dt = float(dt)
        n = max(1, int(np.ceil(dt / _SUBSTEP - 1e-9)))
        for _ in range(n):
            self._advance(dt / n)
        self._accumulate_z_drift(dt)

    def step_autonomous(self, dt: float = 1.0):
        self.step(dt)

    def fast_forward(self, lag: float) -> None:
        """Skip a long unobserved interval: exact clocks, blood only for the last seconds."""
        skip = max(0.0, float(lag) - 2.0)
        if skip > 0.0:
            self._read_temperature()
            self._read_anesthesia()
            n = min(400, int(np.ceil(skip / 0.25)))
            for _ in range(n):
                self._advance(skip / n, blood=False)
            self._accumulate_z_drift(skip)
        self.step(float(lag) - skip)

    def _advance(self, dt: float, blood: bool = True):
        self._temperature += (self._temp_target - self._temperature) * (1.0 - np.exp(-dt / _TAU_TEMP))
        self._anesthesia_factor += (self._drug_target - self._anesthesia_factor) * (1.0 - np.exp(-dt / _TAU_DRUG))
        self._edema_now += (self._pericardial_edema - self._edema_now) * (1.0 - np.exp(-dt / 2.5))
        self._isv_now += np.clip(self._isv_growth - self._isv_now, -0.22 * dt, 0.22 * dt)
        self._time += dt
        warm = self._q10 ** ((self._temperature - 28.0) / 10.0)
        self._gut_phase += 0.85 * warm * (0.35 + 0.65 * self._anesthesia_factor) * dt
        self._gulp_phase += 0.95 * warm * dt
        while self._time >= self._next_twitch:
            r = self._move_rng
            self._twitch = (self._next_twitch, r.uniform(0.6, 1.0) * self._mobility, r.choice([-1.0, 1.0]))
            self._next_twitch += 2.5 + r.exponential(17.0)
        while self._time >= self._next_fin:
            r = self._move_rng
            self._fin_beat = (self._next_fin, r.uniform(0.5, 1.0) * self._mobility, int(r.integers(2, 6)))
            self._next_fin += 3.5 + r.exponential(6.5)
        while self._time >= self._next_gaze:
            r = self._move_rng
            self._gaze = (self._next_gaze, self._gaze_angle(self._next_gaze), r.uniform(-0.17, 0.17) * self._mobility)
            self._next_gaze += 2.0 + r.exponential(6.0)
        beats = self._cardiac_freq * dt * self._rubato()
        if blood:
            self._advance_blood(dt, beats)
        else:
            self._phase += beats

    def _rubato(self) -> float:
        """Beat-to-beat variability: no living heart is a metronome."""
        t, w = self._time, self._wander
        return 1.0 + 0.020 * np.sin(0.63 * t + w[2]) + 0.016 * np.sin(1.71 * t + w[5]) + 0.012 * np.sin(4.3 * t + w[0])

    def _advance_blood(self, dt: float, beats: float):
        p0 = self._phase
        self._phase += beats
        path = self._heart.lumen_path(self._heart_state())
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))]
        s = np.linspace(0.0, d[-1], 40)
        fine = np.column_stack([np.interp(s, d, path[:, k]) for k in range(3)])
        drive = self._cardiac_freq / 2.5 * self._strength
        self._blood.step(dt, p0, self._phase, drive, self._isv_now, fine)

    def _gaze_angle(self, t: float) -> float:
        t0, a, b = self._gaze
        u = np.clip((t - t0) / 0.35, 0.0, 1.0)
        return a + (b - a) * u * u * u * (u * (6 * u - 15) + 10)

    def _fin_pose(self) -> tuple[float, float]:
        """(direction, fold) of the pectoral fin: folded back at rest, sculling in short bouts."""
        t0, amp, strokes = self._fin_beat
        u, w = (self._time - t0) / 0.46, self._wander
        beat = 0.0
        if 0.0 < u < strokes:
            env = min(1.0, u, strokes - u)
            beat = amp * env * env * (3 - 2 * env) * (0.5 - 0.5 * np.cos(2 * np.pi * u))
        rest = 0.26 + 0.07 * np.sin(0.37 * self._time + w[8])
        return -0.17 + 0.03 * np.sin(0.29 * self._time + w[9]) - 0.30 * beat, rest + 0.88 * beat

    def _deformation(self) -> np.ndarray:
        """Parameters of the displacement field at the present moment."""
        p = np.zeros(op.N_DEF)
        t, m, w = self._time, self._mobility, self._wander
        # The whole heart loses volume when either chamber empties
        p[op.D_BEAT] = self._strength * (0.75 - 1.05 * float(ventricular_squeeze(self._phase)) - 0.55 * float(atrial_squeeze(self._phase)))
        p[op.D_GUT] = 1.15 + 0.25 * np.sin(0.21 * t + w[0])
        p[op.D_GUT_PH] = self._gut_phase
        t0, amp, sign = self._twitch
        u = t - t0
        if 0.0 < u < 2.4:
            env = np.sin(np.pi * min(u / 0.5, 1.0) / 2.0) ** 2 * np.exp(-u / 0.55) * (1.0 - (u / 2.4) ** 2) ** 2
            swing = amp * env * np.sin(2 * np.pi * u / 0.72)
            p[op.D_TAIL] = 15.0 * sign * swing
            p[op.D_TAIL2] = 6.5 * sign * amp * env * np.sin(2 * np.pi * u / 0.72 - 1.3)
            p[op.D_SHORT] = 16.0 * swing * swing
            p[op.D_DX] += 2.0 * swing
        # Gulping comes and goes in bouts
        bout = np.clip(0.55 + 0.9 * np.sin(0.23 * t + w[1]) * np.sin(0.071 * t + w[2]), 0.0, 1.0)
        p[op.D_JAW] = 1.9 * m * bout * (0.5 - 0.5 * np.cos(2 * np.pi * self._gulp_phase))
        p[op.D_EYE] = self._gaze_angle(t)
        p[op.D_EDEMA] = self._edema_now
        # The gel creeps a little
        p[op.D_DX] += 0.16 * np.sin(0.11 * t + w[3]) + 0.09 * np.sin(0.31 * t + w[4])
        p[op.D_DY] += 0.14 * np.sin(0.09 * t + w[5]) + 0.08 * np.sin(0.27 * t + w[6])
        return p

    # ── View geometry ────────────────────────────────────────────────────

    def _view(self):
        b = self._viewport_bounds()
        a = self._active_rotation_angle_rad()
        return b.x0, b.y0, float(b.scale), float(np.cos(a)), float(np.sin(a)), self.viewport_height, self.viewport_width

    def _focus(self) -> float:
        return float(self.focal_plane - self.tissue_z)

    def _blur_px(self, z: float, na: float, scale: float) -> float:
        """Gaussian width of the blur disc for tissue ``z`` um above the midplane."""
        return 0.42 * abs(z - self._focus()) / self.world_pixel_size_um * na * scale

    def _level(self, scale: float) -> int:
        return 2 if scale < 1.5 else (1 if scale < 3.0 else 0)

    def _heart_box(self, view, reach: float):
        """View pixels that can contain the heart."""
        x0, y0, s, ca, sa, h, w = view
        dx, dy = (CENTRE[0] - x0) * s - w / 2, (CENTRE[1] - y0) * s - h / 2
        cx, cy = ca * dx + sa * dy + w / 2, -sa * dx + ca * dy + h / 2
        r = reach * s
        a0, a1 = int(np.clip(cx - r, 0, w)), int(np.clip(cx + r, 0, w))
        b0, b1 = int(np.clip(cy - r, 0, h)), int(np.clip(cy + r, 0, h))
        return a0, b0, a1, b1

    def _paint_heart(self, view, rx, ry, light: bool, phi, haze, blood, myo, endo, box=None):
        a0, b0, a1, b1 = box or self._heart_box(view, 62.0)
        if a1 <= a0 or b1 <= b0:
            return
        st, hh, t = self._heart_state(), self._heart, tiles()
        paint_heart(rx, ry, a0, b0, a1, b1, phi, haze, blood, myo, endo, light, *CENTRE,
                    st["rv"], st["rv_in"], st["ra"], st["ra_in"], hh.rv0, hh.ra0, *map(float, st["vc"]), *map(float, st["ac"]),
                    float(st["twist"]), *map(float, hh.b0), float(st["bulb"]), st["sac"], st["links"],
                    t["mid"], t["fine"], t["edge"], t["cell"], t["cloud"])

    def _splat_blood(self, view, p, phi_n, phi_m, blood_n, blood_m, dphi, dens):
        x0, y0, s, ca, sa, _, _ = view
        b = self._blood
        pos = np.empty_like(b.pos)
        op.displace_points(b.pos, p, pos)
        smear = min(float(getattr(self, "_current_exposure", 50.0)), 60.0) * 1e-3 * 0.8
        splat_cells(pos, b.vel, b.size, b.tumble, x0, y0, s, ca, sa, smear, phi_n, phi_m, blood_n, blood_m, dphi, dens)

    # ── Transmitted light ────────────────────────────────────────────────

    def _light_layers(self, view):
        """Optical path and absorption of the animal in the current view, blurred by depth."""
        x0, y0, s, ca, sa, h, w = view
        p, t, lv = self._deformation(), tiles(), self._level(s)
        f = lambda *k: np.empty((h, w, *k), np.float32)
        rx, ry = f(), f()
        op.rest_maps(x0, y0, s, ca, sa, p, rx, ry)
        pn, pm, pf, near, mid, far, scat = f(), f(), f(), f(3), f(4), f(), f()
        thr = 0.40 + 0.045 * np.sin(0.05 * self._time + self._wander[7])
        churn = 2.2 * np.sin(0.83 * self._time) + 1.4 * np.sin(1.31 * self._time + 1.0) + 0.9 * self._time
        op.sample_light(self._atlas.phi[lv], self._atlas.ink[lv], _TOPS, lv, rx, ry, s, thr, churn,
                        pn, pm, pf, near, mid, far, scat, t["fine"])
        self._paint_heart(view, rx, ry, True, pm, mid[..., 0], mid[..., 3], pm, pm)
        op.paint_pectoral_fin(rx, ry, *self._fin_pose(), pn, mid[..., 0], t["fibre"], t["cloud"], t["near"])
        self._splat_blood(view, p, pn, pm, near[..., 2], mid[..., 3], 0.40, 0.44)
        na = {10: 0.12, 20: 0.17, 40: 0.24, 100: 0.34}.get(int(self.current_objectiv), 0.2)
        psf = 0.35 + 0.11 * s
        bn, bm, bf = (float(np.hypot(psf, self._blur_px(z, na, s))) for z in (Z_NEAR, Z_MID, Z_FAR))
        g = lambda a, sig: a if sig < 0.4 else fast_blur(a, sig)
        return g(pn, bn), g(pm, bm), g(pf, bf), g(near, bn), g(mid, bm), g(far, bf), g(scat, bm), na

    def _render_brightfield(self) -> np.ndarray:
        view = self._view()
        x0, y0, s, ca, sa, h, w = view
        pn, pm, pf, near, mid, far, scat, na = self._light_layers(view)
        key = (x0, y0, s, ca, sa, h, w, round(self._focus(), 2))
        if self._medium_cache[0] != key:
            gel = self._medium.view(x0, y0, s, ca, sa, h, w, self._focus(), na)
            self._medium_cache = (key, gel * self._medium.lamp(h, w, int(self.current_objectiv)))
        out = np.empty((h, w, 3), np.float32)
        lens = 0.010 * min(1.0, 2.0 / s)
        z = self._focus()
        op.shade(pn, pm, pf, near, mid, far, scat, *(lens * (zz - z + 7.0) for zz in (Z_NEAR, Z_MID, Z_FAR)), s, self._medium_cache[1], out)
        return out

    def _render_transmitted_fields(self) -> OpticalPathField:
        """The same layers handed to a modular rig (phase, DIC, darkfield, brightfield)."""
        view = self._view()
        pn, pm, pf, near, mid, far, scat, _ = self._light_layers(view)
        od = near[..., 0] + far
        rgb = np.stack([0.40 * mid[..., 0] + 0.70 * mid[..., 1] + 0.17 * mid[..., 3] + 0.84 * od,
                        0.50 * mid[..., 0] + 0.92 * mid[..., 1] + 0.50 * mid[..., 3] + od,
                        0.68 * mid[..., 0] + 1.38 * mid[..., 1] + 0.68 * mid[..., 3] + 0.34 * mid[..., 2] + 1.18 * od], axis=-1)
        return OpticalPathField(
            opd=(pn + pm + pf) * np.float32(0.30), absorb=rgb[..., 1] * np.float32(1.2), scatter=scat * np.float32(0.25) + near[..., 1] * np.float32(0.6),
            rgb_absorb=rgb.astype(np.float32), scale=view[2])

    # ── Fluorescence ─────────────────────────────────────────────────────

    def _render_gfp(self) -> np.ndarray:
        """Endothelium: sharp where a vessel is in focus, a soft glow where it is not."""
        view = self._view()
        x0, y0, s, ca, sa, h, w = view
        p, lv = self._deformation(), self._level(s)
        f = lambda: np.empty((h, w), np.float32)
        rx, ry, gn, gm, gf, auto = f(), f(), f(), f(), f(), f()
        op.rest_maps(x0, y0, s, ca, sa, p, rx, ry)
        op.sample_gfp(self._atlas.gfp[lv], lv, rx, ry, self._isv_now, gn, gm, gf, auto)
        z = lambda: np.zeros((h, w), np.float32)
        endo, myo, cells_n, cells_m, phi = z(), z(), z(), z(), z()
        self._paint_heart(view, rx, ry, False, phi, phi, phi, myo, endo)
        self._splat_blood(view, p, phi, phi, cells_n, cells_m, 0.0, 1.0)
        # Unlabelled blood cells hide part of the glowing wall behind them
        gn *= 1.0 - 0.34 * np.minimum(cells_n, 1.0)
        gm *= 1.0 - 0.34 * np.minimum(cells_m, 1.0)
        na = {10: 0.16, 20: 0.26, 40: 0.40, 100: 0.55}.get(int(self.current_objectiv), 0.3)
        psf = 0.25 + 0.10 * s
        # tissue on top of a vessel scatters its light, whatever the focus: ``soft`` world units
        b = lambda a, zz, soft: fast_blur(a, float(np.sqrt(psf**2 + self._blur_px(zz, na, s) ** 2 + (soft * s) ** 2)))
        sig = b(gn, 26.0, 0.0) + b(gm, Z_MID, 0.34) + b(gf, -26.0, 1.0) + b(endo, Z_HEART, 0.0) * np.float32(0.75)
        # Widefield: light from other depths and scattered light surround the vessels with haze
        halo, veil = fast_blur(sig, 2.6 * s), fast_blur(sig, 11.0 * s)
        tissue = fast_blur(auto, float(np.hypot(0.8 * s, self._blur_px(Z_MID, na, s))))
        return sig * np.float32(205.0) + halo * np.float32(70.0) + veil * np.float32(125.0) + tissue * np.float32(46.0) + np.float32(5.0)

    def _render_mcherry(self) -> np.ndarray:
        """Heart muscle on a nearly black background."""
        view = self._view()
        x0, y0, s, ca, sa, h, w = view
        p, lv = self._deformation(), self._level(s)
        f = lambda: np.empty((h, w), np.float32)
        z = lambda: np.zeros((h, w), np.float32)
        rx, ry, gn, gm, gf, auto = f(), f(), f(), f(), f(), f()
        op.rest_maps(x0, y0, s, ca, sa, p, rx, ry)
        op.sample_gfp(self._atlas.gfp[lv], lv, rx, ry, self._isv_now, gn, gm, gf, auto)
        myo, endo, phi = z(), z(), z()
        self._paint_heart(view, rx, ry, False, phi, phi, phi, myo, endo)
        na = {10: 0.16, 20: 0.26, 40: 0.40, 100: 0.55}.get(int(self.current_objectiv), 0.3)
        sig = fast_blur(myo, float(np.hypot(0.25 + 0.10 * s, self._blur_px(Z_HEART, na, s) * 0.6)))
        veil = fast_blur(myo, 6.0 * s)
        return sig * np.float32(245.0) + veil * np.float32(50.0) + fast_blur(auto, 1.2 * s) * np.float32(9.0) + np.float32(4.5)

    # ── SimBase hooks: rendering already happens in view space ───────────

    def _render_for_mode(self, mode):
        if mode == 1:
            return self._render_gfp()
        if mode == 2:
            return self._render_mcherry()
        return self._render_brightfield()

    def _crop_fov(self, full):
        return full

    def _apply_defocus(self, img):
        return img          # each layer was blurred for its own depth

    def _apply_sample_rotation(self, img):
        return img          # the view itself is rotated, so no smeared corners

    def _apply_exposure(self, viewport, exposure, intensity):
        return viewport * np.float32(min(intensity * 0.02 * exposure, 2.0))

    def _finalize_output(self, viewport):
        """RGB frame; brightfield gets its camera noise here, after exposure."""
        if viewport.ndim == 3:
            oy, ox = self._bf_rng.integers(0, 1024, 2)
            return op.add_camera_noise(viewport.astype(np.float32, copy=False), op.noise_tile(), int(ox), int(oy), 0.018, 0.55, 0.42)
        g = np.clip(viewport, 0, 255).astype(np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        img = self._render_gfp() if mode_id == 1 else self._render_mcherry()
        return np.maximum(img - np.float32(5.0), np.float32(0.0))

    def _spectral_state_key(self) -> tuple:
        return (round(self._time, 6), round(self._phase, 6), round(self._focus(), 4), tuple(np.round(self.camera_offset, 3)),
                int(self.current_objectiv), round(self._active_rotation_angle_rad(), 5), round(float(self._isv_now.sum()), 4), round(self._edema_now, 4))

    def _effective_modular_defocus_um(self) -> float:
        return 0.0          # depth is resolved per layer in the rendering above

    # ── Phenotypes ───────────────────────────────────────────────────────

    def set_isv_defects(self, n_absent=0, n_truncated=0, truncation_range=(0.2, 0.6), seed=None):
        """Angiogenesis defects: segmental vessels retract over a few seconds (absent or stunted)."""
        rng = np.random.default_rng(seed or self._seed + 9999)
        self._isv_growth[:] = 1.0
        idx = rng.permutation(self._n_isv)
        n_a = min(n_absent, self._n_isv)
        n_t = min(n_truncated, self._n_isv - n_a)
        self._isv_growth[idx[:n_a]] = 0.0
        self._isv_growth[idx[n_a:n_a + n_t]] = rng.uniform(*truncation_range, n_t)

    def get_isv_state(self):
        """Per-vessel growth fractions (target phenotype) and defect counts."""
        g = self._isv_growth
        normal, absent = int(np.sum(g >= 0.99)), int(np.sum(g < 0.01))
        return {
            "n_isv": self._n_isv,
            "n_normal": normal,
            "n_absent": absent,
            "n_truncated": self._n_isv - normal - absent,
            "growth_fractions": g.tolist(),
        }

    def set_pericardial_edema(self, severity=1.0):
        """Toxicity phenotype: the sac around the heart fills with fluid within seconds."""
        self._pericardial_edema = float(severity)

    def get_pericardial_edema(self):
        return self._pericardial_edema

    # ── Ground truth ─────────────────────────────────────────────────────

    def get_heart_outlines(self) -> dict[str, np.ndarray]:
        """Outer contours of ventricle and atrium in world units, exactly as drawn."""
        st, p = self._heart_state(), self._deformation()
        th = np.linspace(0, 2 * np.pi, NTH, endpoint=False)
        out = {}
        for name, r, c, tw in (("ventricle", st["rv"], st["vc"], st["twist"]), ("atrium", st["ra"], st["ac"], 0.0)):
            pts = np.column_stack([c[0] + r * np.cos(th + tw), c[1] + r * np.sin(th + tw), np.zeros(NTH)])
            q = np.empty_like(pts)
            op.displace_points(pts, p, q)
            out[name] = q[:, :2]
        return out

    def get_blood_cells(self) -> np.ndarray:
        """(n, 3) positions of all circulating cells: x, y in world units, z in um."""
        q = np.empty_like(self._blood.pos)
        op.displace_points(self._blood.pos, self._deformation(), q)
        return q

    def _in_focus(self, z: float, extent: float) -> bool:
        return abs(self._focus() - z) <= extent / 2 + 6.0 * self._dof

    def get_ground_truth(self):
        phi = 2 * np.pi * (self._phase % 1.0)
        visible = [n for n, z, e in (
            ("yolk", 0.0, 90.0), ("notochord", 0.0, 30.0), ("dorsal_aorta", 4.0, 12.0), ("pcv", 0.0, 14.0), ("heart", Z_HEART, 60.0),
            ("isv_base", 26.0, 6.0), ("dlav", 14.0, 6.0), ("eye", Z_NEAR, 60.0), ("swim_bladder", 0.0, 40.0)) if self._in_focus(z, e)]
        b = self._blood
        aorta = next(i for i, v in enumerate(b.vessels) if v.name == "aorta")
        c = (self._phase % 1.0) * len(FLOW_WAVE)
        surge = float(np.interp(c, np.arange(len(FLOW_WAVE)), FLOW_WAVE))
        drive = self._cardiac_freq / 2.5 * self._strength
        speed = b.speed[aorta] * (1 - b.pulse[aorta] + b.pulse[aorta] * surge) * drive
        return {
            "focal_z_um": round(self._focus(), 1),
            "cardiac_freq_hz": round(float(self._cardiac_freq), 2),
            "cardiac_bpm": round(float(self._cardiac_freq * 60), 0),
            "cardiac_phase_rad": round(float(phi), 2),
            "ventricle_radius_px": round(self._ventricle_state()[0], 1),
            "atrium_radius_px": round(self._atrium_state()[0], 1),
            "temperature_c": round(float(self._temperature), 1),
            "anesthesia_factor": round(float(self._anesthesia_factor), 2),
            "pericardial_edema": round(float(self._pericardial_edema), 1),
            "n_rbc": self._n_rbc,
            "n_visible_rbc": int(np.sum(np.abs(b.pos[:, 2] - self._focus()) <= 6.0 * self._dof)),
            "da_speed_um_s": round(float(speed * self.world_pixel_size_um), 1),
            "visible_structures": visible,
            "n_isv": self._n_isv,
            "n_isv_normal": int(np.sum(self._isv_growth >= 0.99)),
            "n_isv_absent": int(np.sum(self._isv_growth < 0.01)),
            "time_s": round(float(self._time), 2),
        }

    def get_heart_rate(self):
        """Present heart rate in beats per minute."""
        return round(float(self._cardiac_freq * 60), 1)

    def get_z_anatomy(self):
        return {
            "yolk_z": 0.0,
            "pcv_z": 0.0,
            "notochord_z": Z_MID,
            "da_z": 4.0,
            "isv_z_range": (-26.0, 26.0),
            "dlav_z": 14.0,
            "heart_z": Z_HEART,
            "eye_z": Z_NEAR,
            "swim_bladder_z": 0.0,
            "swim_bladder_x": SWIM_BLADDER[0],
            "swim_bladder_y": SWIM_BLADDER[1],
            "swim_bladder_r": SWIM_BLADDER[3],
            "eye_x": EYE[0],
            "eye_y": EYE[1],
        }


def _mean_radius(r: np.ndarray) -> float:
    """Radius of the circle with the same area as the polar curve ``r``."""
    return float(np.sqrt(np.mean(r * r)))
