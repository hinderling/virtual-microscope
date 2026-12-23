"""VolvoxSim: a drop of pond water with living Volvox spheroids under the microscope.

The biology lives in :mod:`pond` (swimming, contacts, life cycle, debris), the geometry of a
spheroid in :mod:`lattice`, the microscope optics in :mod:`optics` and :mod:`render`.  This
module connects them to the shared simulation interface: channels, objectives, stage, focus,
light patterns, temperature, well plates and ground truth.

Channels:
  - mode 0 (brightfield): transmitted light with the condenser stopped down
  - mode 1 (chlorophyll): widefield autofluorescence of the chloroplasts
  - mode 2 (pherophorin): PhII:YFP, the walls of the matrix compartments

Units: 1 world pixel = 1 um, 1 time unit = 1 s.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.volvox.optics import OBJECTIVES
from virtual_microscope.backends.volvox.pond import GEL, Pond, rotation
from virtual_microscope.backends.volvox.render import N_SIL, View, VolvoxRenderer, silhouette
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

LIGHT_GRID = 32                # the projected pattern is sensed on a coarse grid


class VolvoxSim(SimBase):
    """Volvox carteri spheroids swimming, growing and hatching in a drop of water."""

    continuous = True
    free_pan = True
    wellplate_viewport_direct = True
    wellplate_step_dt: float = 0.1
    _default_temperature = 25.0

    def __init__(
        self,
        n_somatic: int = 900,
        n_gonidia: int = 6,
        colony_radius: float = 70.0,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        swim_speed: float = 8.0,
        rotation_speed: float = 0.30,
        fixed_dt: float = 1.0,
        internal_scale: int = 1,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=fixed_dt,
            auto_step=False,
            snaps_per_step=1,
            mode_map={
                ("miRFP670(642/670)", "RED"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )
        self.seed = int(seed)
        self.n_somatic = int(n_somatic)
        self.n_gonidia = int(n_gonidia)
        self.swim_speed = float(swim_speed)
        self.rotation_speed = float(rotation_speed)
        self.rotation_angle = 0.0
        self.pond = Pond(self.n_somatic, self.n_gonidia, float(colony_radius), self.swim_speed, self.rotation_speed,
                         (world_size / 2.0, world_size / 2.0), self.seed)
        self._well_boundary = None

        self._light_mask: np.ndarray | None = None      # last projected pattern, viewport pixels
        self._light_view: tuple | None = None

        self._renderer = VolvoxRenderer(seed=self.seed)
        self._noise_rng = np.random.default_rng(self.seed + 8888)
        self._optics_cache: dict = {}
        self._current_intensity = 1.0
        # only used when photobleaching is switched on
        self._pipeline = {m: OpticalPipeline(psf_sigma=0.0, vignette=0.0, rng_seed=self.seed + 1000 + m) for m in (0, 1, 2)}

        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 158.0
        self._sample_fluorophores = [
            SampleFluorophore("chlorophyll", 1, "Chlorophyll"),
            SampleFluorophore("ecm", 2, "mScarlet3"),
        ]

    # -- The tracked spheroid (starts in the middle of the field) ------------------------

    @property
    def tracked(self):
        """The spheroid reported as "the colony"; passes on to a living one when it dies."""
        for s in self.pond.spheroids:
            if s.tracked:
                return s
        return self.pond.spheroids[0]

    @property
    def colony_pos(self) -> np.ndarray:
        return self.tracked.pos

    @property
    def colony_radius(self) -> float:
        return self.tracked.radius

    @property
    def swim_dir(self) -> np.ndarray:
        return self.tracked.axis

    # -- Time ---------------------------------------------------------------------------

    def _temp_speed_factor(self) -> float:
        """Flagella and growth slow down in the cold and fail above ~35 C."""
        temp = self._get_temperature()
        if temp <= 25.0:
            return self._temp_q10_factor(q10=1.9, t_ref=25.0, cold_cutoff=8.0, heat_cutoff=None, temp=temp)
        if temp <= 32.0:
            return 1.0 + 0.03 * (temp - 25.0)
        return max(0.02, 1.21 - 0.16 * (temp - 32.0))

    def step(self, dt: float = 1.0) -> None:
        """Advance swimming, contacts and the life cycle by ``dt`` seconds."""
        dt = float(dt)
        if dt <= 0.0:
            return
        self._accumulate_z_drift(dt)
        self._advance(dt)

    def fast_forward(self, lag: float) -> None:
        """Catch up an unobserved well: long gaps are simulated coarsely, at most 150 s of them."""
        self._advance(min(float(lag), 150.0), max_h=0.25)
        self._time += max(0.0, float(lag) - 150.0)

    def _advance(self, dt: float, max_h: float = 0.1) -> None:
        activity = self._temp_speed_factor()
        self.pond.step(dt, activity, min(activity, 1.3), max_h)
        self.rotation_angle = (self.rotation_angle + self.rotation_speed * self.pond.activity * dt) % (2 * math.pi)
        self._time += dt

    def set_well_boundary(self, boundary) -> None:
        """Confine the pond to a well: walls instead of the periodic pond."""
        self._well_boundary = boundary
        if boundary is None:
            return
        self.pond.enclose(boundary)

    def reset(self, seed: int | None = None) -> None:
        self.__init__(n_somatic=self.n_somatic, n_gonidia=self.n_gonidia, colony_radius=self.pond.radius,
                      world_size=self.width, viewport_width=self.viewport_width, viewport_height=self.viewport_height,
                      seed=self.seed if seed is None else seed, swim_speed=self.swim_speed,
                      rotation_speed=self.rotation_speed, fixed_dt=self.fixed_dt)

    # -- Light patterns -----------------------------------------------------------------

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Light pattern projected through the objective: Volvox swims towards it.

        The device layer calls this with the pattern in world coordinates when it is set, and with
        the camera-shaped pattern on every snap; the latter is what counts.
        """
        bridge = getattr(self, "_rig_bridge", None)
        if bridge is not None and getattr(bridge, "_current_slm_mask", None) is not None:
            mask = bridge._current_slm_mask
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask.max(axis=2)
        if not mask.any():
            self.pond.light_target, self._light_mask = 0.0, None
            return
        view = (*self._camera_center(), self._scale())
        if mask is self._light_mask and view == self._light_view:
            return
        self._light_mask, self._light_view = mask, view
        level = mask.astype(np.float32)
        level /= max(1.0, float(level.max()))
        g = cv2.resize(level, (LIGHT_GRID, LIGHT_GRID), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(g > 0.01)
        cx, cy, scale = view
        step = self.viewport_width / scale / LIGHT_GRID
        self.pond.light_points = np.column_stack([cx + (xs + 0.5 - LIGHT_GRID / 2) * step,
                                                  cy + (ys + 0.5 - LIGHT_GRID / 2) * step, g[ys, xs]])
        self.pond.light_cell = step * step
        self.pond.light_target = 1.0

    # -- Camera geometry ----------------------------------------------------------------

    def _scale(self) -> float:
        return self.viewport_width / float(self._FOV_MAP.get(self.current_objectiv, 512))

    def _camera_center(self) -> tuple[float, float]:
        return (float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width * 0.5,
                float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height * 0.5)

    def _view(self) -> View:
        angle = self._active_rotation_angle_rad()
        stage = rotation(np.array([0.0, angle, 0.0])) if abs(angle) > 1e-6 else None
        objective = self.current_objectiv if self.current_objectiv in OBJECTIVES else 10
        return View(*self._camera_center(), self._scale(), self.viewport_height, self.viewport_width,
                    objective, self.focal_plane - self.tissue_z, stage)

    # -- Rendering ----------------------------------------------------------------------

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Photon image (float32, viewport size) before exposure and camera noise."""
        view = self._view()
        light, dust = self._illumination(view)
        if mode == 0:
            log = self._renderer.transmitted(self, view)
            # stray light keeps even an embryo from being black
            img = 203.0 * light * dust * (0.955 * np.exp(log) + 0.045)
            if self._light_mask is not None:
                img *= 1.0 + 0.05 * self.pond.light_level * self._pattern_glow()
            return img
        return self._fluorescence(mode, view) * (0.35 + 0.65 * light)

    def _fluorescence(self, mode: int, view: View) -> np.ndarray:
        if mode == 2:
            raw = self._renderer.pherophorin(self, view)
            gain, haze = 215.0, 5.0
        else:
            raw = self._renderer.chlorophyll(self, view)
            gain, haze = {10: 125.0, 20: 175.0, 40: 170.0}.get(view.objective, 215.0), 3.0
        # light scattered in the thick sample and in the optics: a broad veil around bright things
        h, w = raw.shape
        small = cv2.resize(raw, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        veil = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6.0), (w, h), interpolation=cv2.INTER_LINEAR)
        img = gain * (raw + 0.10 * veil) + haze
        return 244.0 * (1.0 - np.exp(-img / 244.0))      # gentle shoulder instead of blown-out patches

    def _illumination(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """Uneven lamp light and the dust on the optics; both belong to the microscope, not to the sample."""
        key = (view.h, view.w, view.objective)
        if key not in self._optics_cache:
            rng = np.random.default_rng(self.seed + 515 + view.objective)
            y, x = np.mgrid[: view.h, : view.w].astype(np.float32)
            x, y = x / view.w - 0.5, y / view.h - 0.5
            a, b = rng.uniform(-0.05, 0.05, 2)
            light = 1.0 - 0.32 * ((x - a) ** 2 + (y - b) ** 2) + 0.05 * (a * x + b * y) / 0.05 * 0.7
            blotch = cv2.resize(rng.normal(0, 1, (5, 5)).astype(np.float32), (view.w, view.h), interpolation=cv2.INTER_CUBIC)
            light *= 1.0 + 0.008 * blotch
            dust = np.zeros((view.h, view.w), np.float32)
            for _ in range(int(rng.integers(3, 6))):
                # specks on the camera window and lenses, far out of focus: pale discs with rings
                cx, cy, r = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0.008, 0.032)
                d = np.hypot((x - cx) * (1 + rng.uniform(-0.12, 0.12)), y - cy) / r
                rim = np.exp(-0.5 * ((d - 0.92) / 0.13) ** 2) - 0.6 * np.exp(-0.5 * ((d - 1.25) / 0.14) ** 2)
                dust -= rng.uniform(0.006, 0.026) * (rim + 0.45 / (1 + np.exp(np.minimum((d - 0.85) * 14, 40))))
            for _ in range(int(rng.integers(3, 7))):
                cx, cy = rng.uniform(-0.5, 0.5, 2)
                d2 = ((x - cx) ** 2 + (y - cy) ** 2) * view.w ** 2
                dust -= rng.uniform(0.03, 0.09) * np.exp(-d2 / rng.uniform(3.0, 14.0))
            self._optics_cache[key] = (light, 1.0 + dust)
        return self._optics_cache[key]

    def _pattern_glow(self) -> np.ndarray:
        m = self._light_mask.astype(np.float32)
        m = cv2.resize(m / max(1.0, float(m.max())), (64, 64), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(m, (0, 0), 1.2), (self.viewport_width, self.viewport_height), interpolation=cv2.INTER_LINEAR)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full                                     # rendered at viewport size

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        return img                                      # every cell carries its own defocus

    def _apply_sample_rotation(self, img: np.ndarray) -> np.ndarray:
        return img                                      # RotationStage turns the spheroids in 3D

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        pipe = self._pipeline[self.mode]
        if self.mode > 0 and (self._photobleach_rate > 0.0 or pipe.photobleach_rate > 0.0 or self._modality_active()):
            u8 = np.clip(viewport, 0.0, 255.0).astype(np.uint8)
            return super()._apply_pipeline(u8, exposure).astype(np.float32)
        return viewport

    def _modality_active(self) -> bool:
        return any(d in self.state_devices for d in ("Modality", "DeformableMirror", "STEDDepletion"))

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        self._current_intensity = float(intensity)
        return viewport * np.float32(max(0.0, exposure / 50.0 * intensity))

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """sCMOS camera: offset, photon noise, read noise and a slight fixed pattern."""
        f = np.asarray(viewport, np.float32)
        key = ("camera", f.shape)
        if key not in self._optics_cache:
            rng = np.random.default_rng(self.seed + 99)
            gain = 1.0 + rng.normal(0, 0.004, f.shape) + rng.normal(0, 0.0015, (1, f.shape[1]))
            offset = 3.2 + rng.normal(0, 0.25, f.shape) + rng.normal(0, 0.18, (1, f.shape[1]))
            hot = rng.choice(f.size, int(1.2e-4 * f.size), replace=False)
            offset.ravel()[hot] += rng.uniform(4, 16, hot.size)
            self._optics_cache[key] = (gain.astype(np.float32), offset.astype(np.float32))
        gain, offset = self._optics_cache[key]
        read, shot = (1.1, 0.020) if self.mode == 0 else (1.3, 0.10)
        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        out = f * gain + offset + noise * np.sqrt(read * read + shot * np.maximum(f, 0.0))
        return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)

    # -- Modular rig ---------------------------------------------------------------------

    def _render_transmitted_fields(self):
        view = self._view()
        opd, absorb, scatter = self._renderer.paths(self, view)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=view.scale)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._fluorescence(mode_id, self._view()).astype(np.float32)

    def _spectral_state_key(self) -> tuple:
        return (round(self._time, 6), round(float(self.focal_plane - self.tissue_z), 4),
                round(float(self._active_rotation_angle_rad()), 5), tuple(np.round(self.camera_offset, 3)),
                int(self.current_objectiv))

    def _effective_modular_defocus_um(self) -> float:
        return 0.0                                      # defocus is part of the rendered fields

    # -- Ground truth --------------------------------------------------------------------

    def get_colonies(self) -> list[dict]:
        """Every spheroid of the pond near its position closest to the camera (world px, um)."""
        cx, cy = self._camera_center()
        p = self.pond.period
        out = []
        for s in self.pond.spheroids:
            x, y = float(s.pos[0]), float(s.pos[1])
            if p:
                x, y = x - p * round((x - cx) / p), y - p * round((y - cy) / p)
            half = 0.5 * self.viewport_width / self._scale() + s.radius
            out.append({
                "id": s.uid, "x": round(x, 1), "y": round(y, 1), "z": round(float(s.pos[2]), 1),
                "radius": round(s.radius, 1), "stage": s.stage, "age": round(s.age, 3),
                "n_juveniles": int(s.brood.inside.sum()), "n_somatic": len(s.template.cells),
                "swim_direction": [round(float(v), 3) for v in s.axis],
                "in_view": bool(abs(x - cx) < half and abs(y - cy) < half and s.visibility > 0.05),
                "tracked": bool(s.tracked),
            })
        return out

    def get_label_image(self) -> np.ndarray:
        """Instance labels (id + 1, 0 = background) of the spheroids in the current field of view."""
        view = self._view()
        labels = np.zeros((view.h, view.w), np.int32)
        sil = np.zeros(N_SIL)
        a = np.arange(N_SIL) * 2 * np.pi / N_SIL
        ring = np.column_stack([np.cos(a), np.sin(a)])
        for s in sorted(self.pond.spheroids, key=lambda s: s.pos[2]):
            if s.visibility < 0.3:
                continue
            for x, y in view.images(s.pos, s.radius + 5.0, self.pond.period):
                dents = s.contacts.copy()
                if len(dents):
                    dents[:, :3] = view.rotate(dents[:, :3].T).T
                silhouette(s.radius, s.outline_harm, view.rotate(s.frame), dents, 0.8 + (GEL - 0.8) * s.freedom, sil)
                pts = (ring * sil[:, None] + [x - view.cx, y - view.cy]) * view.scale + [view.w / 2, view.h / 2]
                cv2.fillPoly(labels, [np.round(pts * 16).astype(np.int32)], s.uid + 1, shift=4)
        return labels

    def get_ground_truth(self) -> dict:
        """State of the tracked spheroid plus a list of all spheroids (``colonies``)."""
        s = self.tracked
        return {
            "colony_x": round(float(s.pos[0]), 1),
            "colony_y": round(float(s.pos[1]), 1),
            "colony_z": round(float(s.pos[2]), 1),
            "colony_radius": round(s.radius, 1),
            "colony_id": s.uid,
            "stage": s.stage,
            "n_somatic": len(s.template.cells),
            "n_gonidia": int(s.brood.inside.sum()),
            "rotation_angle": round(float(self.rotation_angle), 3),
            "swim_direction": [round(float(s.axis[0]), 3), round(float(s.axis[1]), 3)],
            "time": round(float(self._time), 1),
            "colonies": self.get_colonies(),
        }
