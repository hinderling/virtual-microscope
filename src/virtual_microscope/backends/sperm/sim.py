"""SpermSim — free-swimming sperm cells with flagellar tail.

Simulates 20–40 motile sperm cells in a 512×512 world.  Each sperm has:
  - an oval head (~3×6 world-px) carrying a DAPI-stainable nucleus;
  - a ~30 world-px flagellar tail attached to the head's posterior
    pole, animated with a traveling sine wave (beat frequency ~4–8 Hz);
  - a forward velocity along the head's heading axis (~30–60 µm/s in
    the literature; here simplified to per-step world-px velocity).

Workflow class: CASA — Computer-Assisted Sperm Analysis.  Per the
WHO 2021 manual, the canonical motility metrics are:
  - VSL  straight-line velocity  (start→end displacement / total time)
  - VAP  average path velocity   (smoothed-path arc length / total time)
  - VCL  curvilinear velocity    (raw step-to-step path / total time)
  - LIN  linearity                (= VSL / VCL)
  - WOB  wobble                   (= VAP / VCL)

Channels:
  - mode 0 (brightfield): head + tail visible against a uniform background
  - mode 1 (DAPI):        head only (chromatin nuclear stain)

This is a v1 STUB — basic free-swim with head wobble + traveling
flagellar wave.  Extensions (hyperactivation, head wobble amplitude
modulation, agglutination, Membrane channel for acrosome reaction)
will land in v2+.

Reference: WHO Laboratory Manual for the Examination and Processing
of Human Semen, 6th ed (2021); Mortimer 1997 Hum Reprod Update CASA
review.
"""

from __future__ import annotations

import numpy as np
import cv2

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class SpermSim(SimBase):
    """Free-swimming sperm cells with head + flagellar tail."""

    continuous = True

    def __init__(
        self,
        n_sperm: int = 30,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        head_length_px: float = 6.0,         # world px
        head_width_px: float = 3.0,
        tail_length_px: float = 30.0,
        beat_frequency_hz: float = 6.0,      # flagellar beat
        wave_wavelength_px: float = 18.0,    # spatial wavelength of tail wave
        wave_amplitude_px: float = 4.0,
        forward_speed_range_px: tuple = (3.0, 6.0),  # px / step (~30-60 µm/s scaled)
        head_wobble_rad: float = 0.15,        # heading jitter per step
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("Electra1(402/454)", "CYAN"): 0,      # brightfield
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

        self._pipeline[0] = OpticalPipeline(
            psf_sigma=1.0,
            noise={"poisson_scale": 1500.0, "gaussian_std": 1.2},
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=1.2,
            noise={"poisson_scale": 800.0, "gaussian_std": 1.5},
            rng_seed=seed + 1,
        )

    def step(self, dt: float = 1.0):
        """Advance sperm positions, headings, and tail-wave phases."""
        # Head wobble: independent random heading jitter
        self._heading += self.rng.normal(0, self._head_wobble, self.n_sperm) * dt
        # Slight curvilinear bias per cell
        self._heading += self._curve_omega * dt
        # Forward propulsion
        self._head_x += np.cos(self._heading) * self._speed * dt
        self._head_y += np.sin(self._heading) * self._speed * dt
        # Wrap or reflect at world edges (reflect to keep cells on-screen)
        self._head_x = np.clip(self._head_x, 5, self.width - 5)
        self._head_y = np.clip(self._head_y, 5, self.height - 5)
        # Reflect heading on edge contact
        edge_hit_x = (self._head_x <= 6) | (self._head_x >= self.width - 6)
        edge_hit_y = (self._head_y <= 6) | (self._head_y >= self.height - 6)
        self._heading[edge_hit_x] = np.pi - self._heading[edge_hit_x]
        self._heading[edge_hit_y] = -self._heading[edge_hit_y]

        # Beat phase advance (continuous-time-ish: beat_freq * dt cycles)
        self._beat_phase = (self._beat_phase + 2 * np.pi * self._beat_freq * dt * 0.1) % (2 * np.pi)
        self._step_count += 1
        self._time += dt

    # ── Rendering ──

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Return an internal-resolution image for the requested mode.

        mode 0: brightfield (head + tail)
        mode 1: DAPI (head only, nuclear stain)
        """
        s = self.internal_scale
        H, W = self.height * s, self.width * s

        if mode == 0:
            img = np.full((H, W), 230, dtype=np.float32)  # bright BF background
            self._draw_heads(img, scale=s, intensity=80, dark_on_light=True)
            self._draw_tails(img, scale=s, intensity=140, dark_on_light=True)
        else:
            # DAPI nucleus only
            img = np.full((H, W), 8, dtype=np.float32)
            self._draw_heads(img, scale=s, intensity=210, dark_on_light=False)
        return img

    def _draw_heads(self, img: np.ndarray, scale: int, intensity: int,
                    dark_on_light: bool):
        """Oval heads, oriented along heading axis."""
        for i in range(self.n_sperm):
            cx, cy = self._head_x[i] * scale, self._head_y[i] * scale
            angle_deg = float(np.degrees(self._heading[i]))
            ax = max(2, int(self._head_length * scale / 2))
            ay = max(1, int(self._head_width * scale / 2))
            colour = float(intensity)
            cv2.ellipse(img, (int(cx), int(cy)), (ax, ay),
                        angle_deg, 0, 360, colour, -1)

    def _draw_tails(self, img: np.ndarray, scale: int, intensity: int,
                    dark_on_light: bool):
        """Sinusoidal tail polyline starting at head's posterior pole."""
        n_pts = 16
        s_grid = np.linspace(0, self._tail_length, n_pts)
        for i in range(self.n_sperm):
            heading = self._heading[i]
            # Tail base = head posterior (opposite to heading)
            base_x = self._head_x[i] - np.cos(heading) * (self._head_length / 2)
            base_y = self._head_y[i] - np.sin(heading) * (self._head_length / 2)
            # Local axis: tx, ty along tail (= -heading direction);
            # px, py perpendicular for the wave displacement.
            tx, ty = -np.cos(heading), -np.sin(heading)
            px, py = -ty, tx
            phase = self._beat_phase[i]
            # Traveling wave: amp(s) * sin(2π s / λ - phase) * envelope(s)
            envelope = (s_grid / self._tail_length) * 1.0   # tip wider
            disp = self._wave_amp * np.sin(
                2 * np.pi * s_grid / self._wave_lam - phase
            ) * envelope
            xs = (base_x + tx * s_grid + px * disp) * scale
            ys = (base_y + ty * s_grid + py * disp) * scale
            pts = np.stack([xs, ys], axis=-1).astype(np.int32)
            cv2.polylines(img, [pts], isClosed=False, color=float(intensity),
                          thickness=max(1, scale // 2))

    def get_motility_state(self) -> dict:
        """Per-sperm head positions + heading — for GT in CASA scenarios."""
        return {
            "head_positions": np.stack([self._head_x, self._head_y], axis=-1).tolist(),
            "headings_rad": self._heading.tolist(),
            "speeds_px_per_step": self._speed.tolist(),
            "n_sperm": self.n_sperm,
            "t_sim": float(self._time),
        }
