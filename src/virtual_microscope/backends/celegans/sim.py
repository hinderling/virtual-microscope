"""
CelegansSim — C. elegans crawling organism backend.

Simulates an adult C. elegans hermaphrodite crawling with smooth serpenoid
sinusoidal locomotion through a large NGM agar world (default 2048x2048).

Channels:
  - mode 0 (DIC):          Nomarski Differential Interference Contrast
                           (translucent 3D bas-relief, bilobed pharynx +
                           grinder, granular intestine, uterine embryos)
  - mode 1 (GFP-pharynx):  myo-2::GFP pharyngeal musculature + subtle
                           autofluorescent lipofuscin gut granules
  - mode 2 (mCherry-body): myo-3::mCherry dorsal/ventral longitudinal
                           diamond-cell body-wall muscle strips

Usage via SimulationBridge:
    sim = CelegansSim(world_size=2048, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.celegans.render import (
    CelegansRenderer,
    fast_blur,
    radius_profile_norm,
)


class CelegansSim(SimBase):
    """C. elegans (nematode) simulation compatible with SimulationBridge.

    Renders a single adult C. elegans on a large NGM agar plate (default
    2048x2048). The worm crawls with smooth constant-arc-length sinusoidal
    body waves; the agent tracks it by moving the XY stage.

    Channels:
      - mode 0: DIC — Nomarski differential interference contrast
      - mode 1: GFP-pharynx — myo-2::GFP pharyngeal muscle + faint gut granules
      - mode 2: mCherry-body — myo-3::mCherry body-wall muscle quadrants
    """

    continuous = True
    _default_temperature = 20.0
    wellplate_viewport_direct: bool = True
    wellplate_max_world_um: int = 4096
    wellplate_step_dt: float = 0.1

    def _apply_exposure(self, viewport, exposure, intensity):
        """Linear exposure and intensity scaling: scale = (exposure/50)*intensity.

        At default exposure=50.0, intensity=1.0 -> scale=1.0.
        At intensity=0.0 -> completely dark frame.
        """
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if scale <= 0.0:
            return np.zeros_like(viewport)
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return np.clip(
            viewport.astype(np.float32) * np.float32(scale), 0.0, 255.0
        ).astype(np.uint8)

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

        self._noise_rng = np.random.default_rng(seed + 9999)
        self._seed = seed

        # Worm body parameters
        self.worm_length = float(worm_length)
        self.worm_width = float(worm_width)
        self.n_segments = max(16, int(n_segments))
        self.speed = float(speed)
        self.wave_frequency = float(wave_frequency)
        self.wave_amplitude = float(wave_amplitude)
        self.wavelength = float(wavelength)

        # Optical pipelines per channel (kept for photobleaching / AO / STED / Modality)
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.55, noise={"photon_scale": 24.0, "read_std": 1.3},
                vignette=0.06, rng_seed=seed + 100),
            1: OpticalPipeline(
                psf_sigma=0.75, noise={"photon_scale": 10.0, "read_std": 1.2},
                vignette=0.07, rng_seed=seed + 101),
            2: OpticalPipeline(
                psf_sigma=0.75, noise={"photon_scale": 10.0, "read_std": 1.2},
                vignette=0.07, rng_seed=seed + 102),
        }

        # Fast viewport-space photorealistic renderer
        self._renderer = CelegansRenderer(seed=seed)

        # Modular rig optics declarations (DIC default + FPbase eGFP/mCherry fluorophores)
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = float(self._renderer.BG_MEAN)
        self._sample_fluorophores = [
            SampleFluorophore("gfp", 1, "eGFP"),
            SampleFluorophore("mcherry", 2, "mCherry"),
        ]

        # Worm state: position and heading
        self._head_pos = np.array([
            world_size / 2.0,
            world_size / 2.0,
        ], dtype=np.float64)
        self._bias_pos = self._head_pos.copy()
        self._heading = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self._phase = 0.0

        # Smooth turn dynamics (foraging bias drift)
        self._turn_rate = 0.0
        self._turn_timer = 0.0
        self._next_turn_time = float(self.rng.uniform(4.0, 10.0))

        # Reversal / omega-turn state machine (smooth wave reversal, zero jumping)
        self._reversing = False
        self._reversal_remaining = 0.0
        self._next_reversal_time = float(self.rng.uniform(20.0, 60.0))
        self._omega_turn_remaining = 0.0
        self._omega_turn_rate = 0.0

        # Precompute segment width profile (diameter in world px)
        self._width_profile = self._compute_width_profile()

        # Compute initial smooth body centerline + initial trailing sinusoidal crawl track
        self._body_points = self._compute_body()
        self._trail_points: list[np.ndarray] = self._seed_initial_trail()

        # Drug response state
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0  # 0=none, 1=full effect
        self._drug_washing_out = False
        self._last_perfusion_label = None
        self._fixed_sample = False

        # Store original locomotion parameters for recovery
        self._base_speed = self.speed
        self._base_wave_amplitude = self.wave_amplitude
        self._base_wave_frequency = self.wave_frequency

        # Drug profiles: each defines how locomotion parameters change
        self._drug_profiles = {
            "levamisole": {
                "speed_mult": 0.0,       # complete paralysis
                "amplitude_mult": 0.15,  # hypercontraction -> rigid posture
                "frequency_mult": 0.0,   # wave stops
                "onset_rate": 0.20,      # fast onset (cholinergic agonist)
                "washout_rate": 0.08,
            },
            "aldicarb": {
                "speed_mult": 0.05,      # near-complete paralysis
                "amplitude_mult": 0.10,  # very reduced movement
                "frequency_mult": 0.05,
                "onset_rate": 0.05,      # slow onset (AChE inhibitor)
                "washout_rate": 0.03,
            },
            "ivermectin": {
                "speed_mult": 0.0,       # flaccid paralysis
                "amplitude_mult": 0.0,   # no body bends
                "frequency_mult": 0.0,
                "onset_rate": 0.10,      # moderate onset
                "washout_rate": 0.02,    # very slow washout (irreversible-ish)
            },
        }

        # Optical pipeline (optional legacy attribute)
        self.pipeline = None
        self.live_pipeline = False

    def _compute_width_profile(self) -> np.ndarray:
        """Worm width (diameter in world px) along body from nose (0) to tail (1)."""
        u = np.linspace(0.0, 1.0, self.n_segments, dtype=np.float32)
        return (radius_profile_norm(u) * self.worm_width).astype(np.float64)

    def _compute_body(self) -> np.ndarray:
        """Compute smooth constant-arc-length serpenoid centerline (n_segments, 2).

        Integrates tangent angle along arc length from head (index 0) to tail
        (index n_segments - 1) so segment length is strictly preserved and bends
        stay organic and kink-free at all wave amplitudes and phases.
        """
        n = self.n_segments
        ds = self.worm_length / max(1, n - 1)
        s = np.arange(n - 1, dtype=np.float64) * ds
        u_mid = (s + 0.5 * ds) / max(self.worm_length, 1e-6)

        # Tangent deflection amplitude (rad) scales smoothly with wave_amplitude.
        # Default wave_amplitude=35, wavelength=160 -> ~0.72 rad (~41 deg),
        # matching a graceful adult C. elegans sinusoidal S-curve.
        k_amp = min(1.15, (max(0.0, self.wave_amplitude) / max(self.wavelength, 1.0)) * 3.3)

        # Gentle axial amplitude envelope: subtle anterior foraging, graceful mid/tail wave
        env = 0.82 + 0.24 * np.sin(np.pi * np.clip(u_mid, 0.0, 1.0))

        base_angle = self._heading + np.pi  # body extends behind head
        theta = base_angle + k_amp * env * np.sin(
            2.0 * np.pi * (s + 0.5 * ds) / max(self.wavelength, 1.0) - self._phase
        )

        points = np.empty((n, 2), dtype=np.float64)
        points[0] = self._head_pos
        points[1:, 0] = self._head_pos[0] + np.cumsum(ds * np.cos(theta))
        points[1:, 1] = self._head_pos[1] + np.cumsum(ds * np.sin(theta))
        return points

    def _seed_initial_trail(self) -> list[np.ndarray]:
        """Seed a short natural sinusoidal crawl track behind the initial worm pose."""
        tail = self._body_points[-1]
        prev = self._body_points[-2]
        back_ang = float(np.arctan2(tail[1] - prev[1], tail[0] - prev[0]))
        k_amp = min(1.05, (max(0.0, self.wave_amplitude) / max(self.wavelength, 1.0)) * 3.0)
        ds = 6.0
        n_pts = 32
        pts = [tail.copy()]
        cur = tail.copy()
        for k in range(1, n_pts):
            arc = self.worm_length + k * ds
            ang = back_ang + k_amp * 0.75 * np.sin(
                2.0 * np.pi * arc / max(self.wavelength, 1.0) - self._phase
            )
            cur = cur + np.array([ds * np.cos(ang), ds * np.sin(ang)], dtype=np.float64)
            pts.append(cur.copy())
        pts.reverse()
        return pts

    def _temp_speed_factor(self) -> float:
        """Temperature-dependent locomotion speed factor.

        C. elegans is ectothermic, optimal at ~20°C.
        Q10 ~ 1.5 for locomotion below optimum.
        Cold arrest below 8°C, heat stress above 25°C, near-lethal above 37°C.
        """
        temp = self._get_temperature()
        if temp <= 20.0:
            return self._temp_q10_factor(
                q10=1.5, t_ref=20.0, cold_cutoff=8.0, cold_floor=0.05,
                heat_cutoff=None, temp=temp,
            )
        if temp <= 25.0:
            return 1.0 - 0.03 * (temp - 20.0)  # 25°C -> 0.85
        return max(0.05, 0.85 * (0.5 ** ((temp - 25.0) / 5.0)))

    def _sync_perfusion_device(self) -> None:
        """Respond to Perfusion device state changes (paralytics / washout / fix)."""
        perf = self.state_devices.get("Perfusion") if hasattr(self, "state_devices") else None
        if not perf:
            return
        label = perf.get("label") or perf.get("Label") or ""
        if label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label

        if label == "Drug":
            self._fixed_sample = False
            self.apply_drug("levamisole")
        elif label == "Drug_B":
            self._fixed_sample = False
            self.apply_drug("aldicarb")
        elif label == "Wash":
            self._fixed_sample = False
            self.remove_drug()
        elif label == "Fix":
            self._fixed_sample = True
        elif label in ("Off", "Slow", "Medium", "Fast", "Probe"):
            self._fixed_sample = False

    def _electrode_target_angle(self) -> float | None:
        """Return cathode direction (rad) if Electrode device is active (electrotaxis)."""
        elec = self.state_devices.get("Electrode") if hasattr(self, "state_devices") else None
        if not elec:
            return None
        label = elec.get("label") or elec.get("Label") or "Off"
        mapping = {
            "+X": 0.0,
            "-X": np.pi,
            "+Y": 0.5 * np.pi,
            "-Y": -0.5 * np.pi,
        }
        return mapping.get(label)

    def step(self, dt: float | None = None):
        """Advance the worm smoothly by one time step (seconds)."""
        if dt is None:
            dt = self.fixed_dt if self.fixed_dt > 0 else 1.0
        dt = float(dt)
        if dt <= 0.0:
            return

        # Sync Perfusion device (paralytic delivery / washout / fixative)
        self._sync_perfusion_device()

        # Z-drift accumulation
        self._accumulate_z_drift(dt)

        self._time += dt

        if self._fixed_sample:
            return

        # Update drug effects smoothly scaled by dt
        self._update_drug_effect(dt)

        # Temperature scaling for locomotion
        temp_factor = self._temp_speed_factor()

        # Gradual foraging heading drift (dt-invariant decay)
        self._turn_timer += dt
        if self._turn_timer >= self._next_turn_time:
            self._turn_rate = float(self.rng.uniform(-0.16, 0.16))
            self._next_turn_time = float(self.rng.uniform(6.0, 14.0))
            self._turn_timer = 0.0

        # Smooth reversal / omega-turn state machine (no instantaneous 180° jump!)
        if self._reversing:
            self._reversal_remaining -= dt
            if self._reversal_remaining <= 0.0:
                self._reversing = False
                self._next_reversal_time = self._time + float(self.rng.uniform(22.0, 60.0))
                # Initiate a smooth omega reorientation turn over ~1.5 s
                self._omega_turn_remaining = float(self.rng.uniform(1.0, 2.0))
                sign = 1.0 if self.rng.random() < 0.5 else -1.0
                self._omega_turn_rate = sign * float(self.rng.uniform(0.6, 1.1))
        elif self._time >= self._next_reversal_time and self.speed > 1.0:
            self._reversing = True
            self._reversal_remaining = float(self.rng.uniform(1.2, 2.8))

        # Heading integration (foraging drift + smooth omega turn + electrotaxis)
        active_turn = self._turn_rate
        if self._omega_turn_remaining > 0.0:
            active_turn += self._omega_turn_rate
            self._omega_turn_remaining = max(0.0, self._omega_turn_remaining - dt)

        elec_angle = self._electrode_target_angle()
        if elec_angle is not None and self.speed > 1.0:
            ang_err = (elec_angle - self._heading + np.pi) % (2.0 * np.pi) - np.pi
            active_turn += np.clip(ang_err, -0.8, 0.8) * 0.65

        # Scale angular velocity gently by locomotion activity so paralyzed worms stay still
        motility_scale = min(1.0, (self.speed / max(self._base_speed, 1e-6)) * temp_factor)
        self._heading += active_turn * dt * motility_scale
        self._turn_rate *= 0.94 ** dt

        # Wave phase propagation: forward wave vs backward wave during reversal
        dir_sign = -1.0 if self._reversing else 1.0
        self._phase += dir_sign * 2.0 * np.pi * self.wave_frequency * dt * temp_factor

        # Smooth translational crawling + continuous head lateral foraging sway
        effective_speed = self.speed * temp_factor * (0.75 if self._reversing else 1.0)
        fwd_x = np.cos(self._heading)
        fwd_y = np.sin(self._heading)
        perp_x = -fwd_y
        perp_y = fwd_x

        self._bias_pos[0] += dir_sign * effective_speed * fwd_x * dt
        self._bias_pos[1] += dir_sign * effective_speed * fwd_y * dt

        sway = 0.14 * self.wave_amplitude * np.sin(-self._phase)
        self._head_pos[0] = self._bias_pos[0] + perp_x * sway
        self._head_pos[1] = self._bias_pos[1] + perp_y * sway

        # Smooth U-turn steering near world / physical well boundary (no abrupt bounce)
        wb = getattr(self, "_well_boundary", None)
        soft = max(60.0, min(140.0, self.width * 0.12))
        if wb is not None:
            margin = max(12.0, self.worm_width)
            sdf_h, nx_h, ny_h = wb.sdf_and_normal(self._head_pos[0], self._head_pos[1])
            d_wall = float(-sdf_h)
            if d_wall < soft:
                inward_ang = float(np.arctan2(-ny_h, -nx_h))
                ang_diff = (inward_ang - self._heading + np.pi) % (2.0 * np.pi) - np.pi
                urgency = float(np.clip(1.0 - d_wall / soft, 0.0, 1.0))
                self._heading += ang_diff * min(1.0, 0.45 * urgency * dt)
            # Hard SDF safety confinement strictly inside well wall
            hx, hy, hit, nx_c, ny_c = wb.confine_points(
                self._head_pos[0], self._head_pos[1], margin=margin
            )
            if hit:
                self._head_pos[0] = float(hx)
                self._head_pos[1] = float(hy)
                bx, by, _, _, _ = wb.confine_points(
                    self._bias_pos[0], self._bias_pos[1], margin=margin
                )
                self._bias_pos[0] = float(bx)
                self._bias_pos[1] = float(by)
                # Reflect outward heading component smoothly inward
                vx_h = float(np.cos(self._heading)) * dir_sign
                vy_h = float(np.sin(self._heading)) * dir_sign
                vn = vx_h * float(nx_c) + vy_h * float(ny_c)
                if vn > 0.0:
                    vx_h -= 2.0 * vn * float(nx_c)
                    vy_h -= 2.0 * vn * float(ny_c)
                    self._heading = float(np.arctan2(vy_h * dir_sign, vx_h * dir_sign))
        else:
            cx, cy = self.width * 0.5, self.height * 0.5
            dx_edge = min(self._head_pos[0], self.width - self._head_pos[0])
            dy_edge = min(self._head_pos[1], self.height - self._head_pos[1])
            if dx_edge < soft or dy_edge < soft:
                to_centre = np.arctan2(cy - self._head_pos[1], cx - self._head_pos[0])
                ang_diff = (to_centre - self._heading + np.pi) % (2.0 * np.pi) - np.pi
                urgency = 1.0 - min(dx_edge, dy_edge) / soft
                self._heading += ang_diff * min(1.0, 0.35 * urgency * dt)

        # Hard safety clamp inside world buffer
        self._head_pos[0] = float(np.clip(self._head_pos[0], 5.0, self.width - 5.0))
        self._head_pos[1] = float(np.clip(self._head_pos[1], 5.0, self.height - 5.0))
        self._bias_pos[0] = float(np.clip(self._bias_pos[0], 5.0, self.width - 5.0))
        self._bias_pos[1] = float(np.clip(self._bias_pos[1], 5.0, self.height - 5.0))

        # Recompute smooth centerline & append sinusoidal crawl trail point
        self._body_points = self._compute_body()
        tail_pt = self._body_points[-1].copy()
        if not self._trail_points or float(np.linalg.norm(tail_pt - self._trail_points[-1])) >= 4.0:
            self._trail_points.append(tail_pt)
            if len(self._trail_points) > 120:
                self._trail_points.pop(0)

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine initial worm pose."""
        self._well_boundary = boundary
        if boundary is None:
            return
        margin = max(12.0, self.worm_width)
        hx, hy, _, _, _ = boundary.confine_points(
            self._head_pos[0], self._head_pos[1], margin=margin
        )
        bx, by, _, _, _ = boundary.confine_points(
            self._bias_pos[0], self._bias_pos[1], margin=margin
        )
        self._head_pos[0], self._head_pos[1] = float(hx), float(hy)
        self._bias_pos[0], self._bias_pos[1] = float(bx), float(by)
        self._body_points = self._compute_body()
        self._trail_points = self._seed_initial_trail()

    def step_autonomous(self, dt: float | None = None):
        """Background dynamics — same as step."""
        self.step(dt)

    def apply_drug(self, name: str):
        """Apply a drug that modulates locomotion.

        Available drugs:
          - 'levamisole': cholinergic agonist -> hypercontraction then paralysis (fast)
          - 'aldicarb': AChE inhibitor -> progressive paralysis (slow)
          - 'ivermectin': glutamate-gated Cl channel -> flaccid paralysis (irreversible)
        """
        name = name.lower()
        if name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {name}. Available: {list(self._drug_profiles)}")
        self._drug_active = True
        self._drug_name = name
        self._drug_effect = 0.0
        self._drug_washing_out = False

    def remove_drug(self):
        """Remove drug — begins washout phase."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def _update_drug_effect(self, dt: float = 1.0):
        """Update drug effect level smoothly scaled by dt and apply to locomotion."""
        if not self._drug_active and not self._drug_washing_out:
            return

        profile = self._drug_profiles.get(self._drug_name, {})

        if self._drug_washing_out:
            rate = profile.get("washout_rate", 0.05) * dt
            self._drug_effect = max(0.0, self._drug_effect - rate)
            if self._drug_effect <= 0.01:
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self._drug_name = None
        else:
            rate = profile.get("onset_rate", 0.10) * dt
            self._drug_effect = min(1.0, self._drug_effect + rate)

        eff = self._drug_effect
        speed_mult = 1.0 + (profile.get("speed_mult", 1.0) - 1.0) * eff
        amp_mult = 1.0 + (profile.get("amplitude_mult", 1.0) - 1.0) * eff
        freq_mult = 1.0 + (profile.get("frequency_mult", 1.0) - 1.0) * eff

        self.speed = self._base_speed * max(0.0, speed_mult)
        self.wave_amplitude = self._base_wave_amplitude * max(0.0, amp_mult)
        self.wave_frequency = self._base_wave_frequency * max(0.0, freq_mult)

    # ── Viewport-Space Fast Rendering & Optical Pipeline ──

    def _needs_full_optical_pipeline(self) -> bool:
        """Check whether stateful/advanced OpticalPipeline features are active."""
        pipe = self._pipeline.get(self.mode)
        if pipe is None:
            return False
        if pipe.photobleach_rate > 0.0 and self.mode > 0:
            return True
        if getattr(pipe, "chromatic_cfg", None) and self.mode > 0:
            return True
        if any(abs(c) > 1e-9 for c in self._active_zernike_coeffs()):
            return True
        if self._active_sted_saturation() > 0.0:
            return True
        mod = self._active_modality_profile()
        if mod is not self._DEFAULT_MODALITY_PROFILE:
            return True
        return False

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        x0, y0, scale, _fov = self._renderer._compute_viewport_transform(
            width=self.width,
            height=self.height,
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
            camera_offset=self.camera_offset,
            drift=self._drift_accumulator,
            objective=self.current_objectiv,
            fov_map=self._FOV_MAP,
        )
        trail_arr = (
            np.asarray(self._trail_points, dtype=np.float32)
            if self._trail_points
            else None
        )
        return self._renderer.render_transmitted_fields(
            self._body_points,
            self.worm_width,
            x0,
            y0,
            scale,
            self.viewport_width,
            self.viewport_height,
            trail_points=trail_arr,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS read noise."""
        return self._render_viewport(mode_id).astype(np.float32, copy=False)

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Render the current viewport directly at native sensor resolution."""
        if mode in self._extra_channels:
            return self._crop_fov(self._extra_channels[mode]["image"])

        x0, y0, scale, _fov = self._renderer._compute_viewport_transform(
            width=self.width,
            height=self.height,
            viewport_width=self.viewport_width,
            viewport_height=self.viewport_height,
            camera_offset=self.camera_offset,
            drift=self._drift_accumulator,
            objective=self.current_objectiv,
            fov_map=self._FOV_MAP,
        )

        if mode == 1:
            return self._renderer.render_gfp(
                self._body_points, self.worm_width,
                x0, y0, scale, self.viewport_width, self.viewport_height,
            )
        if mode == 2:
            return self._renderer.render_mcherry(
                self._body_points, self.worm_width,
                x0, y0, scale, self.viewport_width, self.viewport_height,
            )
        trail_arr = np.asarray(self._trail_points, dtype=np.float32) if self._trail_points else None
        return self._renderer.render_dic(
            self._body_points, self.worm_width,
            x0, y0, scale, self.viewport_width, self.viewport_height,
            trail_points=trail_arr,
        )

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply physically motivated Z-focus defocus blur with fast pyramid blur."""
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof / 2.0
        if dz <= half_dof:
            return img
        defocus_um = dz - half_dof
        blur_scale = self._blur_scale_table.get(self.current_objectiv, 0.5)
        sigma = min(defocus_um * blur_scale, 30.0)
        if sigma < 0.3:
            return img

        is_u8 = img.dtype == np.uint8
        f = img.astype(np.float32, copy=False)
        blurred = fast_blur(f, sigma)

        if self.mode == 0:
            # DIC phase relief washes smoothly toward neutral agar gray with defocus
            contrast = max(0.18, 1.0 / (1.0 + 0.16 * (defocus_um / max(0.5, self._dof))))
            blurred = self._renderer.BG_MEAN + (blurred - self._renderer.BG_MEAN) * contrast

        if is_u8:
            return np.clip(blurred, 0.0, 255.0).astype(np.uint8)
        return blurred

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0,
                   **kwargs) -> np.ndarray:
        """Capture a rendered 512x512 uint8 grayscale sensor frame."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1

        self._current_exposure = exposure

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        # Fast native viewport-space render (float32 512x512)
        viewport = self._render_viewport(self.mode)

        # Optical Z-defocus and SimBase spatial/illumination hooks
        viewport = self._apply_defocus(viewport)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)
        viewport = self._apply_lightsheet_envelope(viewport)
        viewport = self._apply_sim_pattern(viewport)

        # Apply camera optics + linear exposure/intensity scaling
        if self._needs_full_optical_pipeline():
            vp_u8 = np.clip(viewport, 0.0, 255.0).astype(np.uint8)
            vp_u8 = self._apply_pipeline(vp_u8, exposure)
            vp_u8 = self._apply_exposure(vp_u8, exposure, intensity)
            return self._finalize_output(vp_u8)

        pipe = self._pipeline.get(self.mode)
        psf_sigma = pipe.psf_sigma if pipe is not None else 0.65
        vignette = pipe.vignette_strength if pipe is not None else 0.06
        out = self._renderer.apply_fast_optics(
            viewport,
            mode=self.mode,
            exposure=exposure,
            intensity=intensity,
            psf_sigma=psf_sigma,
            vignette=vignette,
        )
        return self._finalize_output(out)

    # ── Legacy full-world fallback hooks (for callers invoking _render_* directly) ──

    def _render_bf_full(self) -> np.ndarray:
        gray = np.clip(
            self._renderer.render_dic(
                self._body_points, self.worm_width,
                0.0, 0.0, 1.0, self.width, self.height,
            ),
            0.0, 255.0,
        ).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _render_nuc_full(self) -> np.ndarray:
        gray = np.clip(
            self._renderer.render_gfp(
                self._body_points, self.worm_width,
                0.0, 0.0, 1.0, self.width, self.height,
            ),
            0.0, 255.0,
        ).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _render_mem_full(self) -> np.ndarray:
        gray = np.clip(
            self._renderer.render_mcherry(
                self._body_points, self.worm_width,
                0.0, 0.0, 1.0, self.width, self.height,
            ),
            0.0, 255.0,
        ).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        if mode == 0:
            return self._render_bf_full()
        if mode == 1:
            return self._render_nuc_full()
        if mode == 2:
            return self._render_mem_full()
        if mode in self._extra_channels:
            return self._extra_channels[mode]["image"]
        return self._render_bf_full()

    def _get_pad_bg(self) -> int:
        return int(self._renderer.BG_MEAN) if self.mode == 0 else 0

    def reset(self, seed: int | None = None):
        """Reset worm to initial state. Optionally with a new seed."""
        super().reset(seed)
        if seed is not None:
            self._seed = seed
            self._renderer = CelegansRenderer(seed=seed)
        else:
            self._renderer.reset_rng()

        self._head_pos[:] = [self.width / 2.0, self.height / 2.0]
        self._bias_pos = self._head_pos.copy()
        self._heading = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self._phase = 0.0
        self._time = 0.0
        self._turn_rate = 0.0
        self._turn_timer = 0.0
        self._next_turn_time = float(self.rng.uniform(4.0, 10.0))
        self._reversing = False
        self._reversal_remaining = 0.0
        self._next_reversal_time = float(self.rng.uniform(20.0, 60.0))
        self._omega_turn_remaining = 0.0
        self._omega_turn_rate = 0.0
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._fixed_sample = False
        self._last_perfusion_label = None
        self.speed = self._base_speed
        self.wave_amplitude = self._base_wave_amplitude
        self.wave_frequency = self._base_wave_frequency
        self._snap_count = 0
        self._body_points = self._compute_body()
        self._trail_points = self._seed_initial_trail()

    # ── Ground truth for grading ──

    def get_head_position(self) -> tuple:
        """Return worm head position in world coordinates."""
        return (float(self._head_pos[0]), float(self._head_pos[1]))

    def get_body_center(self) -> tuple:
        """Return center of mass of worm body."""
        cx = float(np.mean(self._body_points[:, 0]))
        cy = float(np.mean(self._body_points[:, 1]))
        return (cx, cy)

    def get_heading(self) -> float:
        """Return current heading in degrees."""
        return float(np.degrees(self._heading) % 360)

    def get_body_length(self) -> float:
        """Return actual body length (arc length along centerline)."""
        diffs = np.diff(self._body_points, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def get_ground_truth(self) -> dict:
        """Return full ground truth for grading."""
        hx, hy = self.get_head_position()
        cx, cy = self.get_body_center()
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
        }

        if self._drug_active or self._drug_washing_out:
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
            }

        return gt
