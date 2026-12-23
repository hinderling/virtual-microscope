"""CelegansSim - a corner of a C. elegans plate under the microscope.

Adults, larvae and eggs of all ages live on an agar pad with a bacterial lawn.
Worm 0 is the animal the camera starts on; it roams, so it has to be followed
with the stage.  The others roam, feed, back up, make omega turns, bump into
each other, lay eggs; eggs cleave, elongate, twitch and hatch.

Module map
    body.py       mechanics: undulation, drag, contacts
    colony.py     behaviour, reproduction, population
    embryo.py     development inside the egg
    substrate.py  lawn, tracks, dirt
    anatomy.py    what a worm looks like in body coordinates
    render.py     DIC and fluorescence images

Scale: a whole adult fits into the 10x field, so animals are drawn at about a
quarter of their real length (default 250 px for a ~1 mm adult); proportions
between adults, larvae and eggs are right.

Channels: 0 Nomarski DIC, 1 myo-2::GFP (pharyngeal muscle, plus gut
autofluorescence), 2 myo-3::mCherry (body-wall muscle).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.celegans import body as B
from virtual_microscope.backends.celegans import colony as C
from virtual_microscope.backends.celegans.colony import Colony
from virtual_microscope.backends.celegans.render import BG_MEAN, Renderer, View
from virtual_microscope.backends.celegans.substrate import Substrate
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore

# What a paralytic does at full effect.  ``speed``/``amplitude``/``frequency``
# scale crawling, ``length`` the body (hypercontraction), ``tone`` how much of its
# bends the body keeps, ``pump`` the pharynx, ``lay`` the urge to lay eggs.
DRUGS = {
    # cholinergic agonist: muscles lock in contraction within seconds, eggs are expelled
    "levamisole": dict(speed=0.0, amplitude=0.15, frequency=0.0, length=0.83, tone=0.50,
                       twitch=1.0, pump=0.25, lay=6.0, onset=0.20, washout=0.08),
    # acetylcholinesterase inhibitor: the same, but creeping up slowly
    "aldicarb": dict(speed=0.05, amplitude=0.10, frequency=0.05, length=0.86, tone=0.62,
                     twitch=0.7, pump=0.35, lay=2.5, onset=0.05, washout=0.03),
    # opens chloride channels: limp, straight, no pumping, hardly washes out
    "ivermectin": dict(speed=0.0, amplitude=0.0, frequency=0.0, length=1.0, tone=0.30,
                       twitch=0.0, pump=0.0, lay=0.3, onset=0.10, washout=0.02),
}

_EGG_ID = 100001            # ids of eggs start here, worms count from 1


class CelegansSim(SimBase):
    """A small population of C. elegans on an agar pad (see module docstring)."""

    continuous = True
    _default_temperature = 20.0
    wellplate_viewport_direct: bool = True
    wellplate_max_world_um: int = 4096
    wellplate_step_dt: float = 0.1

    def __init__(
        self,
        world_size: int = 2048,
        viewport_width: int = 512,
        viewport_height: int = 512,
        worm_length: float = 250.0,
        worm_width: float = 18.0,
        n_segments: int = 64,
        speed: float = 40.0,
        wave_frequency: float = 0.6,
        wave_amplitude: float = 35.0,
        wavelength: float = 160.0,
        seed: int = 42,
        fixed_dt: float = 0.0,
        n_adults: int | None = None,
        n_larvae: int | None = None,
        n_eggs: int | None = None,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,       # GFP-pharynx
                ("mCherry(587/610)", "ORANGE"): 2,     # mCherry-body
            },
        )
        self._seed = seed
        self.worm_length = float(worm_length)
        self.worm_width = float(worm_width)
        self.n_segments = max(16, int(n_segments))
        self.speed = float(speed)
        self.wave_frequency = float(wave_frequency)
        self.wave_amplitude = float(wave_amplitude)
        self.wavelength = float(wavelength)
        self._base_speed = self.speed
        self._base_wave_amplitude = self.wave_amplitude
        self._base_wave_frequency = self.wave_frequency

        # keep the density of the default plate on smaller ones, but do not fill large wells
        area = min(1.0, (float(world_size) / 2048.0) ** 2)
        self._numbers = tuple(
            max(lo, round(full * area)) if n is None else max(lo0, int(n))
            for n, full, lo, lo0 in ((n_adults, 6, 1, 1), (n_larvae, 9, 2, 0), (n_eggs, 26, 6, 0)))
        self.lawn_radius = 0.30 * min(float(world_size), 2048.0)

        # Kept for photobleaching / adaptive optics / STED / modality profiles
        self._pipeline = {
            m: OpticalPipeline(psf_sigma=0.4, noise={"photon_scale": ph, "read_std": 1.2},
                               vignette=0.0, rng_seed=seed + 100 + m)
            for m, ph in ((0, 24.0), (1, 10.0), (2, 10.0))
        }
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = BG_MEAN
        self._sample_fluorophores = [
            SampleFluorophore("gfp", 1, "eGFP"),
            SampleFluorophore("mcherry", 2, "mCherry"),
        ]
        self._well_boundary = None
        self._renderer = Renderer(seed)
        self._start()

    def _start(self) -> None:
        """(Re)create the plate from the seed."""
        self._time = 0.0
        self._drug_active = False
        self._drug_name: str | None = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._last_perfusion_label = None
        self._fixed_sample = False
        self.speed = self._base_speed
        self.wave_amplitude = self._base_wave_amplitude
        self.wave_frequency = self._base_wave_frequency
        self._substrate = Substrate(self.width, self.height, self._seed, self.lawn_radius)
        self._build_colony()

    def _build_colony(self) -> None:
        self._colony = Colony(self, np.random.default_rng(self._seed + 5), *self._numbers,
                              well=self._well_boundary)
        col = self._colony
        for m in col.active:                               # animals already lie in their groove
            pace = 1.0 / 47 / max(0.05, self.speed / self.worm_length)
            px, py = col.past_path(m, 1.5 + (m * 7) % 5)
            self._substrate.press_past(px, py, float(col.RN[m].max()), self._groove(m), pace)
            self._substrate.press(col.X[m], col.Y[m], col.RN[m], self._groove(m), whole=True)
        self._sync_lead()

    def _groove(self, m: int) -> float:
        """Heavier animals press deeper; burrowing ones leave the surface."""
        r = self._colony.W[m, B.RAD] / 9.0
        return min(1.0, 0.25 + 0.75 * r) * (1.0 - float(self._colony.depth[m]))

    def _sync_lead(self) -> None:
        col = self._colony
        self._head_pos = np.array([col.X[0, 0], col.Y[0, 0]])
        self._bias_pos = self._head_pos.copy()
        self._last_head_pos = self._head_pos.copy()
        self._heading = col.heading(0)

    @property
    def _body_points(self) -> np.ndarray:
        """Midline of worm 0, nose first, ``n_segments`` points at equal distances."""
        t = np.linspace(0, B.N_NODES - 1, self.n_segments)
        i = np.arange(B.N_NODES)
        return np.column_stack([np.interp(t, i, self._colony.X[0]), np.interp(t, i, self._colony.Y[0])])

    # ── environment ──────────────────────────────────────────────────────

    def _temp_speed_factor(self) -> float:
        """Crawling is fastest around 20-25 C, stops in the cold, fails in the heat."""
        temp = self._get_temperature()
        if temp <= 20.0:
            return self._temp_q10_factor(
                q10=1.5, t_ref=20.0, cold_cutoff=8.0, cold_floor=0.05, heat_cutoff=None, temp=temp)
        if temp <= 25.0:
            return 1.0 - 0.03 * (temp - 20.0)
        return max(0.05, 0.85 * (0.5 ** ((temp - 25.0) / 5.0)))

    def development_rate(self) -> float:
        """Embryos and larvae grow about twice as fast at 25 C as at 16 C."""
        t = self._get_temperature()
        return float(np.clip(2.1 ** ((min(t, 26.0) - 20.0) / 9.0), 0.0, 1.7)) * float(np.clip((36.0 - t) / 8.0, 0.0, 1.0))

    def _electrode_target_angle(self) -> float | None:
        """Direction of the cathode when an Electrode device is active (electrotaxis)."""
        elec = self.state_devices.get("Electrode")
        if not elec:
            return None
        label = elec.get("label") or elec.get("Label") or "Off"
        return {"+X": 0.0, "-X": np.pi, "+Y": 0.5 * np.pi, "-Y": -0.5 * np.pi}.get(label)

    def _sync_perfusion_device(self) -> None:
        perf = self.state_devices.get("Perfusion")
        if not perf:
            return
        label = perf.get("label") or perf.get("Label") or ""
        if label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label
        self._fixed_sample = label == "Fix"
        if label == "Drug":
            self.apply_drug("levamisole")
        elif label == "Drug_B":
            self.apply_drug("aldicarb")
        elif label == "Wash":
            self.remove_drug()

    def apply_drug(self, name: str):
        """Add 'levamisole' (fast spastic), 'aldicarb' (slow spastic) or
        'ivermectin' (limp paralysis) to the plate."""
        name = name.lower()
        if name not in DRUGS:
            raise ValueError(f"Unknown drug: {name}. Available: {list(DRUGS)}")
        if name != self._drug_name:
            self._drug_effect = 0.0
        self._drug_active = True
        self._drug_name = name
        self._drug_washing_out = False

    def remove_drug(self):
        """Wash out; the animals recover gradually."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def _drug(self, key: str, neutral: float = 1.0) -> float:
        """Present value of one drug effect (blended in by the effect level)."""
        if self._drug_name is None:
            return neutral
        return neutral + (DRUGS[self._drug_name][key] - neutral) * self._drug_effect

    def _update_drug_effect(self, dt: float) -> None:
        if self._drug_name is None:
            return
        d = DRUGS[self._drug_name]
        if self._drug_washing_out:
            self._drug_effect = max(0.0, self._drug_effect - d["washout"] * dt)
            if self._drug_effect == 0.0:
                self._drug_washing_out = False
                self._drug_name = None
        elif self._drug_active:
            self._drug_effect = min(1.0, self._drug_effect + d["onset"] * dt)
        self.speed = self._base_speed * self._drug("speed")
        self.wave_amplitude = self._base_wave_amplitude * self._drug("amplitude")
        self.wave_frequency = self._base_wave_frequency * self._drug("frequency")

    def body_shortening(self) -> float:
        return self._drug("length")

    def body_tone(self) -> float:
        return self._drug("tone")

    def body_twitch(self) -> float:
        """Spasms while a paralytic takes hold; heat makes movements erratic too."""
        e = self._drug_effect
        heat = float(np.clip((self._get_temperature() - 30.0) / 6.0, 0.0, 1.0))
        return (4.0 * e * (1.0 - e) + 0.12 * e) * (self._drug("twitch", 0.0) / max(e, 1e-6) if e > 0 else 0.0) \
            + 0.5 * heat

    def _pump_drive(self) -> float:
        return self._drug("pump") * float(np.clip(self._temp_speed_factor(), 0.1, 1.0))

    def egg_laying_drive(self) -> float:
        return max(0.05, self._drug("lay"))

    # ── time ─────────────────────────────────────────────────────────────

    def step(self, dt: float | None = None):
        """Advance the plate by ``dt`` seconds."""
        if dt is None:
            dt = self.fixed_dt if self.fixed_dt > 0 else 1.0
        dt = float(dt)
        if dt <= 0.0:
            return
        self._sync_perfusion_device()
        self._accumulate_z_drift(dt)
        self._time += dt
        if self._fixed_sample:
            return
        if float(np.hypot(*(self._head_pos - self._last_head_pos))) > 1e-3:
            # worm 0 was put somewhere else from outside
            self._colony.teleport(0, float(self._head_pos[0]), float(self._head_pos[1]), float(self._heading))
        self._colony.step(dt)
        self._sync_lead()

    def step_autonomous(self, dt: float | None = None):
        self.step(dt)

    def _after_tick(self, h: float) -> None:
        """Called by the colony after every movement tick (<= 0.1 s)."""
        self._update_drug_effect(h)
        sub, col = self._substrate, self._colony
        sub.relax(h)
        for m in col.active:
            sub.press(col.X[m], col.Y[m], col.RN[m], self._groove(m))

    def set_well_boundary(self, boundary) -> None:
        """Put the plate into a well: start again with the wall in place."""
        self._well_boundary = boundary
        if boundary is not None:
            self._substrate = Substrate(self.width, self.height, self._seed, self.lawn_radius)
            self._build_colony()

    # ── images ───────────────────────────────────────────────────────────

    def _view(self) -> View:
        vb = self._viewport_bounds()
        obj = self.current_objectiv
        return View(vb.x0, vb.y0, vb.scale, self.viewport_width, self.viewport_height, obj,
                    self.focal_plane - self.tissue_z, self._dof, self._blur_scale_table.get(obj, 0.5))

    def _render_viewport(self, mode: int, view: View | None = None) -> np.ndarray:
        """Noise-free float image of the current field, focus already applied."""
        if mode in self._extra_channels:
            return self._crop_fov(self._extra_channels[mode]["image"]).astype(np.float32)
        view = self._view() if view is None else view
        if mode in (1, 2):
            return self._renderer.render_fluo(self._colony, self._substrate, view, mode)
        return self._renderer.render_dic(self._colony, self._substrate, view)

    def _render_transmitted_fields(self):
        """Optical path field for the rig's condenser (it applies the focus itself)."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        view = self._view()
        layers, absb, cover = self._renderer.optical_layers(self._colony, self._substrate, view)
        agar = layers["agar"] * (1.0 - 0.82 * np.clip(cover, 0.0, 1.0))
        opd = agar + layers["mid"] + 0.6 * layers["top"] + cv2.GaussianBlur(layers["deep"], (0, 0), 2.0)
        fine = layers["mid"] - cv2.GaussianBlur(layers["mid"], (0, 0), 1.6 * view.scale ** 0.5)
        return OpticalPathField(opd=1.25 * opd, absorb=0.8 * absb, scatter=np.abs(fine) * 2.6 + 0.05 * absb,
                                scale=view.scale)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._render_viewport(mode_id)

    def _modular_spectral_postprocess(self, img, exposure, intensity):
        # focus blur is already in the layers; only the spatial hooks are left
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return img

    def _needs_full_optical_pipeline(self) -> bool:
        """True when bleaching, aberrations, STED or a modality profile is in use."""
        pipe = self._pipeline.get(self.mode)
        if pipe is None:
            return False
        if self.mode > 0 and (pipe.photobleach_rate > 0.0 or getattr(pipe, "chromatic_cfg", None)):
            return True
        if any(abs(c) > 1e-9 for c in self._active_zernike_coeffs()):
            return True
        return (self._active_sted_saturation() > 0.0
                or self._active_modality_profile() is not self._DEFAULT_MODALITY_PROFILE)

    def _apply_exposure(self, viewport, exposure, intensity):
        """Linear in exposure and lamp power; 50 ms at full power is the reference."""
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        return np.clip(viewport.astype(np.float32) * np.float32(scale), 0.0, 255.0).astype(np.uint8)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs) -> np.ndarray:
        """Take a picture (uint8 grayscale)."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular = self._try_modular_snap(exposure, intensity)
        if modular is not None:
            return modular

        img = self._render_viewport(self.mode)
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        if self._needs_full_optical_pipeline():
            u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
            u8 = self._apply_pipeline(u8, exposure)
            return self._finalize_output(self._apply_exposure(u8, exposure, intensity))
        gain = max(0.0, float(exposure) / 50.0 * float(intensity))
        return self._finalize_output(self._renderer.camera(img, self.mode, gain))

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Whole world at 1 px per unit (for callers that crop it themselves)."""
        if mode in self._extra_channels:
            return self._extra_channels[mode]["image"]
        view = View(0.0, 0.0, 1.0, self.width, self.height, 10, 0.0, 6.0, 0.3)
        img = np.clip(self._render_viewport(mode, view), 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    def _get_pad_bg(self) -> int:
        return int(BG_MEAN) if self.mode == 0 else 0

    def reset(self, seed: int | None = None):
        """Start again, optionally with another seed."""
        super().reset(seed)
        if seed is not None:
            self._seed = seed
            self._renderer = Renderer(seed)
        else:
            self._renderer.reset_camera()
        self._snap_count = 0
        self._start()

    # ── ground truth ─────────────────────────────────────────────────────

    def get_head_position(self) -> tuple:
        """Nose of worm 0 in world coordinates."""
        return (float(self._head_pos[0]), float(self._head_pos[1]))

    def get_body_center(self) -> tuple:
        """Centre of the body of worm 0."""
        p = self._body_points
        return (float(p[:, 0].mean()), float(p[:, 1].mean()))

    def get_heading(self) -> float:
        """Direction of travel of worm 0 in degrees."""
        return float(np.degrees(self._heading) % 360)

    def get_body_length(self) -> float:
        """Length of worm 0 along its midline."""
        c = self._colony
        return float(np.hypot(np.diff(c.X[0]), np.diff(c.Y[0])).sum())

    def get_label_image(self) -> np.ndarray:
        """Integer mask of the current field: ``id`` of the worms and eggs in the ground truth."""
        view = self._view()
        lab = np.zeros((view.h, view.w), np.int32)
        col, R = self._colony, self._renderer
        for e, cx, cy in R._eggs(col, view):
            E = col.eggs[e]
            if E[C.EFREE] > 0 and E[C.EFADE] == 0:
                cv2.ellipse(lab, ((cx, cy), (2 * E[C.EA] * view.scale, 2 * E[C.EB] * view.scale),
                                  math.degrees(E[C.EANG])), int(_EGG_ID + e), -1)
        keys = {float(col.W[m, B.SEED]): int(col.uid[m]) for m in col.active}
        for rib, r0, plump, _P, _k, key, depth, _op in R._bodies(col, view):
            if depth < 0.5:
                n = R._map(rib, r0, plump, 0.0, view)
                lab.ravel()[R._buf[0][:n]] = keys[key]
        return lab

    def get_ground_truth(self) -> dict:
        """State of worm 0, and of every other animal and egg on the plate."""
        hx, hy = self.get_head_position()
        cx, cy = self.get_body_center()
        col = self._colony
        E = col.eggs
        gt = {
            "head_position": [hx, hy],
            "body_center": [cx, cy],
            "heading_deg": self.get_heading(),
            "body_length": self.get_body_length(),
            "time": self._time,
            "n_segments": self.n_segments,
            "speed": round(self.speed, 2),
            "wave_amplitude": round(self.wave_amplitude, 2),
            "wave_frequency": round(self.wave_frequency, 3),
            "worms": [
                {
                    "id": int(col.uid[m]),
                    "stage": col.stage_name(m),
                    "behaviour": "burrowing" if col.brain[m]["burrow"] else col.brain[m]["state"],
                    "head_position": [float(col.X[m, 0]), float(col.Y[m, 0])],
                    "body_center": [float(col.X[m].mean()), float(col.Y[m].mean())],
                    "body_length": float(col.W[m, B.LEN] * col.W[m, B.SHORT]),
                    "eggs_in_uterus": len(col.uterus(m)),
                }
                for m in col.active
            ],
            "eggs": [
                {
                    "id": int(_EGG_ID + e),
                    "position": [float(E[e, C.EX]), float(E[e, C.EY])],
                    "age": round(float(E[e, C.EAGE]), 3),
                    "hatched": bool(E[e, C.EFADE] > 0),
                }
                for e in np.flatnonzero((E[:, C.ELIVE] > 0) & (E[:, C.EFREE] > 0))
            ],
        }
        if self._drug_active or self._drug_washing_out:
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
            }
        return gt
