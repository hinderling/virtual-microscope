"""SpermSim — CASA phase-contrast & DAPI simulator of motile mammalian sperm.

Simulates 20–40 motile spermatozoa in a wet-mount counting chamber
(512×512 world). Each spermatozoon has:
  - a pyriform/pear-shaped head (~6×3 world-px) with distinct translucent
    acrosomal cap, darker chromatin-dense post-acrosomal base, 3D
    longitudinal roll/tumbling, and a DAPI-stainable posterior nucleus
    exhibiting acrosomal exclusion;
  - a ~30 world-px flagellum with a thicker mitochondrial midpiece
    tapering smoothly into a fine principal piece and delicate end piece,
    driven by an organic traveling wave (~6 Hz);
  - forward propulsion along the heading axis (~30–60 µm/s scaled) with
    curvilinear bias and head wobble.

Workflow class: CASA — Computer-Assisted Sperm Analysis. Per the
WHO 2021 manual, the canonical motility metrics are:
  - VSL  straight-line velocity  (start→end displacement / total time)
  - VAP  average path velocity   (smoothed-path arc length / total time)
  - VCL  curvilinear velocity    (raw step-to-step path / total time)
  - LIN  linearity                (= VSL / VCL)
  - WOB  wobble                   (= VAP / VCL)

Channels:
  - mode 0 (brightfield / phase-contrast): refractile heads with phase
    halos, tapered flagella, background fluid texture, and sparse
    non-motile round cells / micro-debris
  - mode 1 (DAPI): posterior oval chromatin nuclei with per-cell
    heterogeneity and realistic fluorescence PSF + shot/read noise

Reference: WHO Laboratory Manual for the Examination and Processing
of Human Semen, 6th ed (2021); Mortimer 1997 Hum Reprod Update CASA
review.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.sperm.render import SpermRenderer


class SpermSim(SimBase):
    """Free-swimming mammalian sperm cells with phase-contrast & DAPI optics."""

    continuous = True
    wellplate_world_scaling = (4096, "n_sperm", 30, 360)
    wellplate_step_dt: float = 0.05

    def __init__(
        self,
        n_sperm: int = 30,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        head_length_px: float = 8.4,         # world px (plump pyriform ~5 um head)
        head_width_px: float = 4.9,
        tail_length_px: float = 46.0,
        beat_frequency_hz: float = 6.0,      # flagellar beat
        wave_wavelength_px: float = 28.0,    # spatial wavelength of tail wave
        wave_amplitude_px: float = 5.4,
        forward_speed_range_px: tuple = (3.0, 6.0),  # px / step (~30-60 µm/s scaled)
        head_wobble_rad: float = 0.14,        # heading jitter per step
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("Open", "WHITE"): 0,                  # phase-contrast BF
                ("SCFP2(434/474)", "UV"): 1,           # DAPI nucleus
            },
        )

        self.n_sperm = n_sperm
        self._step_count = 0
        self._head_length = head_length_px
        self._head_width = head_width_px
        self._tail_length = tail_length_px
        self._beat_freq = beat_frequency_hz
        self._wave_lam = wave_wavelength_px
        self._wave_amp = wave_amplitude_px
        self._head_wobble = head_wobble_rad

        margin = 30
        self._head_x = self.rng.uniform(margin, world_size - margin, n_sperm)
        self._head_y = self.rng.uniform(margin, world_size - margin, n_sperm)
        self._heading = self.rng.uniform(0, 2 * np.pi, n_sperm)
        self._speed = self.rng.uniform(*forward_speed_range_px, n_sperm)
        self._beat_phase = self.rng.uniform(0, 2 * np.pi, n_sperm)
        # Per-sperm heading-bias frequency for slight curvilinear paths
        # (curvature radius ~50-200 world-px) — keeps VCL > VSL.
        self._curve_omega = self.rng.uniform(-0.05, 0.05, n_sperm)

        # Dedicated appearance & background-artifact RNG so motility RNG stays intact
        app_rng = np.random.default_rng(seed + 101)
        self._noise_rng = np.random.default_rng(seed + 202)
        self._debris_rng = np.random.default_rng(seed + 303)

        # Mild biological heterogeneity across sperm
        self._head_len_scale = app_rng.uniform(0.92, 1.09, n_sperm)
        self._head_wid_scale = app_rng.uniform(0.91, 1.10, n_sperm)
        self._tail_len_scale = app_rng.uniform(0.88, 1.14, n_sperm)
        # Faster cells tend to beat slightly faster
        sp_norm = (self._speed - np.mean(self._speed)) / (np.std(self._speed) + 1e-6)
        self._beat_freq_scale = np.clip(
            1.0 + 0.10 * sp_norm + app_rng.normal(0.0, 0.06, n_sperm),
            0.80, 1.25,
        )
        # 3D longitudinal roll phase (causes realistic periodic head flashing)
        self._roll_phase = app_rng.uniform(0.0, 2.0 * np.pi, n_sperm)
        self._roll_omega = app_rng.uniform(0.22, 0.42, n_sperm) * app_rng.choice(
            [-1.0, 1.0], size=n_sperm
        )
        # Per-cell DAPI chromatin staining heterogeneity
        self._dapi_expr = np.clip(
            np.exp(app_rng.normal(0.0, 0.16, n_sperm)), 0.72, 1.32
        )
        # Subtle focal-plane depth variation inside the counting chamber:
        # ~82% sharp in-focus, ~18% slightly out-of-focus
        self._z_layer = (app_rng.random(n_sperm) < 0.18).astype(np.float32)

        # Non-motile wet-mount semen artifacts anchored to chamber floor
        # (phase-contrast only): sparse subtle seminal debris + 1-2 faint out-of-focus specks
        n_rc = max(1, int(round(2 * (world_size / 512.0) ** 2)))
        self._round_cells = np.column_stack([
            app_rng.uniform(24.0, world_size - 24.0, n_rc),
            app_rng.uniform(24.0, world_size - 24.0, n_rc),
            app_rng.uniform(1.8, 3.2, n_rc),
            app_rng.uniform(0.38, 0.62, n_rc),
        ])
        n_deb = max(24, int(round(58 * (world_size / 512.0) ** 2)))
        self._debris = np.column_stack([
            app_rng.uniform(10.0, world_size - 10.0, n_deb),
            app_rng.uniform(10.0, world_size - 10.0, n_deb),
            app_rng.uniform(0.28, 0.95, n_deb),
            app_rng.uniform(0.32, 0.88, n_deb),
            (app_rng.random(n_deb) < 0.48).astype(np.float64),
        ])

        self._renderer = SpermRenderer(seed=seed)

        # Modular rig optics declarations (Phase default + FPbase DAPI)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = float(self._renderer.PHASE_BG)
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=2.20),
        ]

        # Optical pipelines handle PSF (+ optional AO/STED/bleach hooks).
        # Fast camera shot+read noise is applied in _finalize_output.
        self._pipeline[0] = OpticalPipeline(
            psf_sigma=0.55,
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=0.85,
            rng_seed=seed + 1,
        )

    def step(self, dt: float = 1.0):
        """Advance sperm positions, headings, roll, and tail-wave phases."""
        # Head wobble: independent random heading jitter
        self._heading += self.rng.normal(0, self._head_wobble, self.n_sperm) * dt
        # Slight curvilinear bias per cell
        self._heading += self._curve_omega * dt
        # Forward propulsion
        self._head_x += np.cos(self._heading) * self._speed * dt
        self._head_y += np.sin(self._heading) * self._speed * dt
        # Reflect at world / physical well boundaries
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            nx_s, ny_s, nh_s, _ = wb.reflect_headings(
                self._head_x, self._head_y, self._heading, margin=10.0
            )
            self._head_x = np.clip(nx_s, 5.0, self.width - 5.0)
            self._head_y = np.clip(ny_s, 5.0, self.height - 5.0)
            self._heading = nh_s
        else:
            self._head_x = np.clip(self._head_x, 5, self.width - 5)
            self._head_y = np.clip(self._head_y, 5, self.height - 5)
            edge_hit_x = (self._head_x <= 6) | (self._head_x >= self.width - 6)
            edge_hit_y = (self._head_y <= 6) | (self._head_y >= self.height - 6)
            self._heading[edge_hit_x] = np.pi - self._heading[edge_hit_x]
            self._heading[edge_hit_y] = -self._heading[edge_hit_y]

        # Beat phase & 3D longitudinal roll advance
        self._beat_phase = (
            self._beat_phase
            + 2.0 * np.pi * self._beat_freq * self._beat_freq_scale * dt * 0.1
        ) % (2.0 * np.pi)
        self._roll_phase = (
            self._roll_phase + 2.0 * np.pi * self._roll_omega * dt * 0.1
        ) % (2.0 * np.pi)

        self._step_count += 1
        self._time += dt

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine initial sperm."""
        self._well_boundary = boundary
        if boundary is None:
            return
        sdf, _, _ = boundary.sdf_and_normal(self._head_x, self._head_y)
        outside = sdf > -12.0
        if np.any(outside):
            rx, ry = boundary.sample_inside(
                self.rng, int(np.count_nonzero(outside)),
                margin=12.0, width=self.width, height=self.height,
            )
            self._head_x[outside] = rx
            self._head_y[outside] = ry
        # Also keep wet-mount round cells & debris inside the well
        for arr in (self._round_cells, self._debris):
            if len(arr) > 0:
                s_a, _, _ = boundary.sdf_and_normal(arr[:, 0], arr[:, 1])
                o_a = s_a > -8.0
                if np.any(o_a):
                    rx, ry = boundary.sample_inside(
                        self._debris_rng, int(np.count_nonzero(o_a)),
                        margin=8.0, width=self.width, height=self.height,
                    )
                    arr[o_a, 0] = rx
                    arr[o_a, 1] = ry

    # ── Viewport-space rendering ──

    def _viewport_params(self) -> tuple[tuple[float, float], float, tuple[int, int]]:
        """World origin, px-per-world-px scale, and output (H, W) for active FOV."""
        out_w, out_h = self.viewport_width, self.viewport_height
        fov_world = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        cx_world = float(int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2)
        cy_world = float(int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2)
        half = fov_world * 0.5
        x0 = max(0.0, min(cx_world - half, float(self.width) - fov_world))
        y0 = max(0.0, min(cy_world - half, float(self.height) - fov_world))
        scale = out_w / fov_world
        return (x0, y0), scale, (out_h, out_w)

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        origin, scale, shape = self._viewport_params()
        return self._renderer.render_transmitted_fields(self, origin, scale, shape)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS read noise."""
        origin, scale, shape = self._viewport_params()
        raw = self._renderer.render_dapi(self, origin, scale, shape).astype(np.float32)
        return np.maximum(raw - np.float32(self._renderer.DAPI_BG), np.float32(0.0))

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render directly into viewport pixels for the requested channel mode.

        mode 0: phase-contrast CASA wet-mount (heads + halos + tapered tails + debris)
        mode 1: DAPI epifluorescence (posterior oval chromatin nuclei)
        """
        origin, scale, shape = self._viewport_params()
        if mode == 0:
            return self._renderer.render_phase_contrast(self, origin, scale, shape)
        return self._renderer.render_dapi(self, origin, scale, shape)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Pass viewport-sized renders through without redundant crop/resize."""
        if full.shape[0] == self.viewport_height and full.shape[1] == self.viewport_width:
            return full
        return super()._crop_fov(full)

    def _get_pad_bg(self) -> int:
        return int(self._renderer.PHASE_BG) if self.mode == 0 else int(self._renderer.DAPI_BG)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Apply realistic fast sCMOS shot + read noise & camera offset."""
        gray = viewport if viewport.ndim == 2 else cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        f = gray.astype(np.float32)
        exp_ratio = float(getattr(self, "_current_exposure", 50.0)) / 50.0

        if self.mode == 0:
            read_std = 1.65
            photon_k = 0.16 / np.sqrt(max(exp_ratio, 0.15))
        else:
            read_std = 1.70
            photon_k = 0.34 / np.sqrt(max(exp_ratio, 0.15))
            idx, amp = self._renderer.get_hot_pixels(f.shape)
            f.reshape(-1)[idx] += amp * max(exp_ratio, 0.1)
            f += 2.6  # subtle sCMOS dark pedestal (never flat 0)

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        if self.mode != 0:
            over = np.maximum(f - 240.0, 0.0)
            f = np.minimum(f, 240.0) + 15.0 * (1.0 - np.exp(-over / 22.0))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def get_motility_state(self) -> dict:
        """Per-sperm head positions + heading — for GT in CASA scenarios."""
        return {
            "head_positions": np.stack([self._head_x, self._head_y], axis=-1).tolist(),
            "headings_rad": self._heading.tolist(),
            "speeds_px_per_step": self._speed.tolist(),
            "n_sperm": self.n_sperm,
            "t_sim": float(self._time),
        }
