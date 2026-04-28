"""PollenTubeSim — apical tip-growth backend.

Simulates ~8-15 germinating pollen tubes growing from grains at the
left edge of a 512x512 world.  Each tube extends along its heading at
an *oscillatory* growth rate (period ~25 sim-steps, modelling the
~30-60 s growth oscillations reported by Pierson 1996, Holdaway-Clarke
1997, Cárdenas 2008 in lily / tobacco / Arabidopsis pollen).

A *tip-focused Ca2+ gradient* is the canonical readout — cytoplasmic
[Ca2+] at the apical dome leads or lags the growth-rate oscillation by
~90° depending on species.  Here the calcium amplitude oscillates with
the same period as growth and is offset by +pi/2 (tip Ca peak slightly
PRECEDES the growth-rate peak), matching the Holdaway-Clarke 1997
phase shift.

Channels:
  - mode 0 (brightfield): tubes visible as pale shafts against bright bg
  - mode 1 (calcium):     dark bg + bright Gaussian tip + faint shaft

Drug response via Perfusion device:
  - state 4 ("Drug")   = latrunculin-B  (cytoskeleton inhibitor)
                         -> growth rate -> 0.05x base, oscillation persists
                         (Vidali 2001: actin disruption arrests growth)
  - state 5 ("Drug_B") = BAPTA-AM       (Ca2+ chelator)
                         -> oscillation amplitude -> 0; tip [Ca2+] flat low
                         (Pierson 1994: tip Ca gradient required for growth)
  - other states       = wash (drugs cleared)

Workflow class: tip-growth quantification — measure
  - extension rate (px/step) from tip-to-tip displacement
  - oscillation period (autocorrelation of dL/dt or tip-Ca)
  - tip Ca2+ peak intensity vs shaft baseline
  - drug response (% growth-rate reduction)

References:
  Pierson et al. 1996 Plant Cell 8:1437.
  Holdaway-Clarke et al. 1997 Plant Cell 9:1999.
  Cardenas et al. 2008 Plant Physiol 146:1611.
  Vidali et al. 2001 Mol Biol Cell 12:2534.
"""

from __future__ import annotations

import numpy as np
import cv2

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class PollenTubeSim(SimBase):
    """Apical tip-growth pollen tubes with oscillatory rate + tip Ca2+."""

    # Frame-driven (NOT wall-clock-driven) to keep tip growth bound to
    # snap count, not real time elapsed. With ``continuous=False`` the
    # realtime engine doesn't auto-start, and ``auto_step=True``
    # advances one sim-step per snap_frame. This makes the timelapse
    # GT (80 sim-steps for 80 frames) line up with the agent's MDA
    # regardless of how long they probe / edit / queue-wait between
    # serve and connect (reported by agent in ch660 — pre-MDA wall-
    # clock probes were accelerating tubes off-FOV under wall-clock-
    # driven mode).
    continuous = False

    def __init__(
        self,
        n_tubes: int = 10,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        base_growth_rate_px: float = 1.4,        # mean tip extension per step (world px)
        growth_rate_jitter: float = 0.25,        # per-tube growth-rate spread
        oscillation_period_steps: float = 25.0,  # sim-step period of growth/Ca cycle
        oscillation_amplitude: float = 0.55,     # +/- fraction of base rate
        tube_width_px: float = 3.0,              # tube outer diameter (world px)
        ca_decay_length_px: float = 12.0,        # tip-gradient e-folding distance
        ca_baseline: float = 0.18,               # baseline shaft Ca (fraction of peak)
        ca_phase_lead: float = np.pi / 2,        # tip-Ca leads growth by ~90 deg
        heading_jitter_rad: float = 0.04,        # tip wander per step
        heading_curvature: float = 0.01,         # mild per-tube curvature bias
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("Electra1(402/454)", "CYAN"): 0,         # brightfield
                ("TagGFP2(483/506)", "BLUE"): 1,          # calcium (GCaMP-like)
            },
        )

        self.n_tubes = n_tubes
        self._step_count = 0
        self._tube_width = tube_width_px
        self._period = oscillation_period_steps
        self._osc_amp = oscillation_amplitude
        self._ca_decay = ca_decay_length_px
        self._ca_base = ca_baseline
        self._ca_phase_lead = ca_phase_lead
        self._heading_jitter = heading_jitter_rad
        self._heading_curve_amp = heading_curvature

        # ── Per-tube state ─────────────────────────────────────────
        # Grain (origin) anchored along left edge; heading roughly +x.
        margin = 30
        ys = np.linspace(margin, world_size - margin, n_tubes)
        ys = ys + self.rng.uniform(-15, 15, n_tubes)
        self._grain_x = np.full(n_tubes, 18.0)
        self._grain_y = np.clip(ys, margin, world_size - margin)
        # Initial tip = grain + small forward stub so it's visible right away
        self._tip_x = self._grain_x + self.rng.uniform(8, 16, n_tubes)
        self._tip_y = self._grain_y.copy()
        self._heading = self.rng.uniform(-0.35, 0.35, n_tubes)  # mostly +x
        self._curve_omega = self.rng.uniform(-1, 1, n_tubes) * heading_curvature
        # Per-tube growth-rate baseline
        self._base_rate = self.rng.normal(
            base_growth_rate_px, growth_rate_jitter, n_tubes
        ).clip(0.4, base_growth_rate_px * 2.0)
        # Random per-tube oscillation phase
        self._osc_phase = self.rng.uniform(0, 2 * np.pi, n_tubes)
        # Tube length in world-px (for reporting)
        self._length = np.linalg.norm(
            np.stack([self._tip_x - self._grain_x, self._tip_y - self._grain_y]),
            axis=0,
        )
        # Centreline path: list-per-tube of (x, y) points for rendering shaft.
        # Start with grain + initial tip so v1 has a visible stub.
        self._paths: list[list[tuple[float, float]]] = [
            [(float(self._grain_x[i]), float(self._grain_y[i])),
             (float(self._tip_x[i]), float(self._tip_y[i]))]
            for i in range(n_tubes)
        ]
        # Per-tube last instantaneous growth rate (for reporting)
        self._last_rate = np.zeros(n_tubes)
        # Stalled mask (tip hit a wall)
        self._stalled = np.zeros(n_tubes, dtype=bool)

        # ── Drug state ─────────────────────────────────────────────
        self._drug_label = "Off"
        self._growth_scale = 1.0   # mult applied to base rate (latB shrinks)
        self._osc_scale = 1.0      # mult applied to oscillation amp (BAPTA -> 0)
        self._ca_amp_scale = 1.0   # mult applied to peak Ca intensity (BAPTA dim)

        # ── Optical pipelines ──────────────────────────────────────
        self._pipeline[0] = OpticalPipeline(
            psf_sigma=1.0,
            noise={"poisson_scale": 1500.0, "gaussian_std": 1.0},
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=1.1,
            noise={"poisson_scale": 600.0, "gaussian_std": 1.5},
            rng_seed=seed + 1,
        )

    # ──────────────────────────────────────────────────────────
    # Drug coupling (Perfusion device)
    # ──────────────────────────────────────────────────────────

    def _sync_perfusion_drug(self):
        """Read Perfusion state -> set growth/oscillation scaling."""
        if "Perfusion" not in self.state_devices:
            return
        label = str(self.state_devices["Perfusion"].get("label", "Off"))
        self._drug_label = label
        if label == "Drug":  # latrunculin-B
            self._growth_scale = 0.05
            self._osc_scale = 1.0
            self._ca_amp_scale = 1.0
        elif label == "Drug_B":  # BAPTA-AM
            self._growth_scale = 1.0
            self._osc_scale = 0.0
            self._ca_amp_scale = 0.35
        else:  # wash / off / flow-only
            self._growth_scale = 1.0
            self._osc_scale = 1.0
            self._ca_amp_scale = 1.0

    # ──────────────────────────────────────────────────────────
    # Dynamics
    # ──────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0):
        """Advance tubes by dt sim-steps."""
        self._sync_perfusion_drug()

        # Phase advances one cycle / period steps
        self._osc_phase = (self._osc_phase + 2 * np.pi * dt / self._period) % (2 * np.pi)

        # Heading: small random walk + per-tube mild curvature
        self._heading += self.rng.normal(0, self._heading_jitter, self.n_tubes) * dt
        self._heading += self._curve_omega * dt

        # Instantaneous growth rate (px/step):
        #   r(t) = base * growth_scale * (1 + osc_scale * amp * sin(phase))
        osc = self._osc_scale * self._osc_amp * np.sin(self._osc_phase)
        rate = self._base_rate * self._growth_scale * (1.0 + osc) * dt
        rate = np.where(self._stalled, 0.0, rate)
        rate = np.clip(rate, 0.0, None)  # tubes don't retract

        # Advance tips
        dx = np.cos(self._heading) * rate
        dy = np.sin(self._heading) * rate
        new_tip_x = self._tip_x + dx
        new_tip_y = self._tip_y + dy

        # Stall on world edge — but RESPAWN when stalled, so a long
        # wall-clock idle (e.g. queue-wait between serve and agent
        # connect) doesn't permanently strand all tubes at the FOV
        # corners.  When a tube hits an edge, it gets a fresh start
        # at its grain (a new pollen tube emerging from the same
        # gametophyte).  Heading + oscillation phase re-randomised
        # so we don't immediately re-strike the same edge.
        margin = 6
        hit = (
            (new_tip_x <= margin) | (new_tip_x >= self.width - margin)
            | (new_tip_y <= margin) | (new_tip_y >= self.height - margin)
        )
        if hit.any():
            for i in np.where(hit)[0]:
                new_tip_x[i] = self._grain_x[i] + self.rng.uniform(8, 16)
                new_tip_y[i] = self._grain_y[i]
                self._heading[i] = self.rng.uniform(-0.35, 0.35)
                self._osc_phase[i] = self.rng.uniform(0, 2 * np.pi)
                self._paths[i] = [
                    (float(self._grain_x[i]), float(self._grain_y[i])),
                    (float(new_tip_x[i]), float(new_tip_y[i])),
                ]
        new_tip_x = np.clip(new_tip_x, margin, self.width - margin)
        new_tip_y = np.clip(new_tip_y, margin, self.height - margin)
        # Stalled mask is now transient — clear after respawn so the
        # tube grows again immediately next step.
        self._stalled = np.zeros(self.n_tubes, dtype=bool)

        # Append to per-tube paths every step (cheap; tubes < 500 points)
        for i in range(self.n_tubes):
            if rate[i] > 1e-3:
                self._paths[i].append((float(new_tip_x[i]), float(new_tip_y[i])))

        self._tip_x = new_tip_x
        self._tip_y = new_tip_y
        self._length = np.linalg.norm(
            np.stack([self._tip_x - self._grain_x, self._tip_y - self._grain_y]),
            axis=0,
        )
        self._last_rate = rate / max(dt, 1e-9)

        self._step_count += 1
        self._time += dt

    # ──────────────────────────────────────────────────────────
    # Rendering
    # ──────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        s = self.internal_scale
        H, W = self.height * s, self.width * s
        thick = max(1, int(self._tube_width * s * 0.5) * 2 - 1)  # odd
        ca_amp_pulse = (
            0.5
            + 0.5 * self._osc_scale
            * np.sin(self._osc_phase + self._ca_phase_lead)
        ) * self._ca_amp_scale  # in [0, 1]

        if mode == 0:
            # Brightfield: pale tubes on bright bg, dark grain dots.
            img = np.full((H, W), 230, dtype=np.float32)
            self._draw_shafts(img, scale=s, thickness=thick,
                              line_intensity=185, edge_intensity=155)
            self._draw_grains(img, scale=s, intensity=120)
            self._draw_tip_caps(img, scale=s, intensity=170,
                                thickness=thick)
            return img

        # Calcium channel: dark bg + faint shafts + bright tip Gaussians.
        img = np.full((H, W), 4, dtype=np.float32)
        # Faint shaft: scaled by baseline + small phase modulation
        for i in range(self.n_tubes):
            shaft_intensity = 18 + 30 * self._ca_base * self._ca_amp_scale
            self._draw_one_shaft(
                img, i, scale=s, thickness=thick,
                line_intensity=float(shaft_intensity),
                edge_intensity=float(shaft_intensity * 0.5),
            )
        # Tip Gaussians
        for i in range(self.n_tubes):
            self._draw_tip_gradient(
                img, i, scale=s,
                peak=180.0 * float(ca_amp_pulse[i]) + 28.0,
            )
        return img

    def _draw_shafts(self, img, *, scale, thickness, line_intensity,
                     edge_intensity):
        for i in range(self.n_tubes):
            self._draw_one_shaft(
                img, i, scale=scale, thickness=thickness,
                line_intensity=float(line_intensity),
                edge_intensity=float(edge_intensity),
            )

    def _draw_one_shaft(self, img, i, *, scale, thickness, line_intensity,
                        edge_intensity):
        path = self._paths[i]
        if len(path) < 2:
            return
        pts = np.array([(x * scale, y * scale) for (x, y) in path],
                       dtype=np.int32)
        # Outer (thicker) stroke = wall edge, inner (thinner) = lumen colour
        outer = max(thickness + 2, thickness)
        cv2.polylines(img, [pts], False, edge_intensity, outer, cv2.LINE_AA)
        cv2.polylines(img, [pts], False, line_intensity, thickness, cv2.LINE_AA)

    def _draw_grains(self, img, *, scale, intensity):
        r = max(2, int(4 * scale))
        for i in range(self.n_tubes):
            cx = int(self._grain_x[i] * scale)
            cy = int(self._grain_y[i] * scale)
            cv2.circle(img, (cx, cy), r, float(intensity), -1, cv2.LINE_AA)

    def _draw_tip_caps(self, img, *, scale, intensity, thickness):
        # Round dome cap at the tip — a tiny circle slightly brighter than shaft.
        r = max(2, int(self._tube_width * scale * 0.45))
        for i in range(self.n_tubes):
            cx = int(self._tip_x[i] * scale)
            cy = int(self._tip_y[i] * scale)
            cv2.circle(img, (cx, cy), r, float(intensity), -1, cv2.LINE_AA)

    def _draw_tip_gradient(self, img, i, *, scale, peak):
        """Gaussian Ca2+ blob centred on tip, decay = ca_decay_length_px."""
        sigma_internal = self._ca_decay * scale * 0.6
        # Render footprint: 3-sigma box
        r = int(3 * sigma_internal)
        cx = int(self._tip_x[i] * scale)
        cy = int(self._tip_y[i] * scale)
        x0 = max(0, cx - r)
        x1 = min(img.shape[1], cx + r + 1)
        y0 = max(0, cy - r)
        y1 = min(img.shape[0], cy + r + 1)
        if x1 <= x0 or y1 <= y0:
            return
        ys, xs = np.mgrid[y0:y1, x0:x1]
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        blob = peak * np.exp(-d2 / (2.0 * sigma_internal ** 2))
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], blob)

    # ──────────────────────────────────────────────────────────
    # Ground-truth API
    # ──────────────────────────────────────────────────────────

    def get_tube_state(self) -> dict:
        """Per-tube state — for GT in pollen-tube scenarios."""
        return {
            "tip_positions": np.stack(
                [self._tip_x, self._tip_y], axis=-1
            ).tolist(),
            "grain_positions": np.stack(
                [self._grain_x, self._grain_y], axis=-1
            ).tolist(),
            "lengths_px": self._length.tolist(),
            "headings_rad": self._heading.tolist(),
            "base_growth_rates_px": self._base_rate.tolist(),
            "instantaneous_growth_rates_px": self._last_rate.tolist(),
            "oscillation_phases_rad": self._osc_phase.tolist(),
            "oscillation_period_steps": float(self._period),
            "oscillation_amplitude": float(self._osc_amp),
            "growth_scale": float(self._growth_scale),
            "osc_scale": float(self._osc_scale),
            "drug_label": self._drug_label,
            "stalled_mask": self._stalled.tolist(),
            "n_tubes": int(self.n_tubes),
            "t_sim": float(self._time),
        }
