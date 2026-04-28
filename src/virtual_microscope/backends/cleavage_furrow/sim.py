"""CleavageFurrowSim — actomyosin contractile-ring cytokinesis backend.

Simulates ~12 dividing cells in a 512x512 world.  Each cell is at
*anaphase + 1 frame* on initialisation: an equatorial contractile ring
of actin/myosin II has just nucleated and begins to constrict, driving
the cleavage furrow inward.  Ring radius shrinks at a per-cell rate
(~0.3 px/step at default temperature, modelling ~2-4 um/min ingression
per Mabuchi 1994 sea-urchin live; Carvalho 2009 C. elegans embryo).

Channels:
  - mode 0 (brightfield):    pale mother cells on bright bg, with two
                              dark equatorial notches at the furrow
  - mode 1 (myosin-mRFP):    dark bg + bright ring at the equator;
                              ring intensity peaks mid-ingression then
                              fades at scission (Schroeder 1968)

Active control:
  - Perfusion=Drug   (state 4) = blebbistatin (myosin II inhibitor)
                                  -> ingression_rate -> 0 (Straight 2003)
  - Perfusion=Drug_B (state 5) = Y-27632       (ROCK inhibitor)
                                  -> ingression_rate scaled to 0.5x
                                  (slowed but not abolished; Kosako 2000)
  - Perfusion=Wash             -> recovery (rate restored)
  - Temperature                -> Q10 = 2.3 on rate, ref 23 deg C
                                  (mesophilic actomyosin)

Workflow class: ring-closure kinetics — measure
  - ingression rate (px/step) from per-cell ring-radius timeseries
  - time-to-scission (steps) per cell
  - drug response (% rate reduction under Drug or Drug_B)

References:
  Mabuchi 1994 J Cell Sci 107:1853 (sea urchin live).
  Carvalho et al. 2009 Cell 137:926 (C. elegans P0 furrow).
  Straight et al. 2003 Science 299:1743 (blebbistatin).
  Kosako et al. 2000 Oncogene 19:6059 (Y-27632 / ROCK).
  Schroeder 1968 J Cell Biol 38:79 (myosin band peak intensity).
  Wu & Pollard 2005 Science 310:310 (ring-closure kinetics).
"""

from __future__ import annotations

import numpy as np
import cv2

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class CleavageFurrowSim(SimBase):
    """Dividing cells with actomyosin contractile ring + ingressing furrow."""

    # Frame-driven (NOT wall-clock-driven) — same fix pattern as
    # pollen_tube (51b277a) and yeast (a3e72c4). Agent reported ch655
    # cleavage_furrow frozen with all cells already completed
    # cytokinesis: at 10 ticks/sec with 0.3 px/step ingression, rings
    # shrink to scission in ~6 wall-clock seconds. Long queue-wait
    # between serve and connect leaves the agent looking at a static
    # post-cytokinesis world (myosin rings == 0 because
    # _has_completed; BF dumbbells fully separated).
    # ``continuous=False`` keeps engine off; ``auto_step=True``
    # advances one sim-step per snap.
    continuous = False
    _default_temperature = 20.0

    def __init__(
        self,
        n_cells: int = 12,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        cell_radius_range_px: tuple = (20.0, 28.0),
        base_ingression_rate_px: float = 0.30,
        ingression_rate_jitter: float = 0.08,
        ring_initial_fraction: float = 0.95,    # ring_radius = 0.95 * R_equator at start
        scission_fraction: float = 0.10,        # ring < 10% R_equator -> complete
        myosin_peak_fraction: float = 0.50,     # ring at ~50% R_equator -> brightest
        asymmetry_jitter_px: float = 1.5,       # ring-center offset from cell center
        q10: float = 2.3,
        ref_temperature_c: float = 20.0,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("Electra1(402/454)", "CYAN"): 0,         # brightfield
                ("mScarlet3(569/582)", "ORANGE"): 1,      # myosin-mRFP
            },
        )

        self.n_cells = n_cells
        self._step_count = 0
        self._scission_frac = scission_fraction
        self._myosin_peak_frac = myosin_peak_fraction
        self._q10 = q10
        self._ref_T = ref_temperature_c

        # ── Place mother cells without overlap (Poisson-disk-ish) ──
        margin = 32
        radii = self.rng.uniform(*cell_radius_range_px, n_cells)
        centres = []
        attempts = 0
        max_attempts = 5000
        while len(centres) < n_cells and attempts < max_attempts:
            cx = self.rng.uniform(margin, world_size - margin)
            cy = self.rng.uniform(margin, world_size - margin)
            r = radii[len(centres)]
            ok = True
            for (px, py, pr) in centres:
                if (cx - px) ** 2 + (cy - py) ** 2 < (r + pr + 6) ** 2:
                    ok = False
                    break
            if ok:
                centres.append((cx, cy, r))
            attempts += 1
        if len(centres) < n_cells:
            # Fallback: keep what we have, drop extras to avoid overlap.
            self.n_cells = n_cells = len(centres)
        self._mother_cx = np.array([c[0] for c in centres])
        self._mother_cy = np.array([c[1] for c in centres])
        self._R_equator = np.array([c[2] for c in centres])

        # ── Per-cell division axis (random orientation) ──
        self._division_axis = self.rng.uniform(0, np.pi, n_cells)
        # Ring-center offset along axis (mild asymmetry)
        self._asymmetry = self.rng.uniform(
            -asymmetry_jitter_px, asymmetry_jitter_px, n_cells
        )

        # ── Per-cell ingression rate ──
        self._baseline_rate = self.rng.normal(
            base_ingression_rate_px, ingression_rate_jitter, n_cells
        ).clip(0.05, base_ingression_rate_px * 2.0)
        self._effective_rate = self._baseline_rate.copy()

        # ── Ring state ──
        self._ring_radius = self._R_equator * ring_initial_fraction
        self._has_completed = np.zeros(n_cells, dtype=bool)

        # ── Drug state ──
        self._drug_label = "Off"
        self._drug_scale = 1.0   # mult applied to baseline_rate

        # ── Optical pipelines ──
        self._pipeline[0] = OpticalPipeline(
            psf_sigma=1.0,
            noise={"poisson_scale": 1500.0, "gaussian_std": 1.0},
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=1.2,
            noise={"poisson_scale": 700.0, "gaussian_std": 1.4},
            rng_seed=seed + 1,
        )

    # ──────────────────────────────────────────────────────────
    # Active control
    # ──────────────────────────────────────────────────────────

    def _sync_perfusion_drug(self):
        """Read Perfusion state -> set rate scaling."""
        if "Perfusion" not in self.state_devices:
            return
        label = str(self.state_devices["Perfusion"].get("label", "Off"))
        self._drug_label = label
        if label == "Drug":         # blebbistatin
            self._drug_scale = 0.0
        elif label == "Drug_B":     # Y-27632
            self._drug_scale = 0.5
        else:                       # Off, Slow, Medium, Fast, Wash, Probe, Fix
            self._drug_scale = 1.0

    def _temperature_factor(self) -> float:
        """Q10 scaling on ring closure rate."""
        T = self._get_temperature()
        return float(self._q10 ** ((T - self._ref_T) / 10.0))

    # ──────────────────────────────────────────────────────────
    # Dynamics
    # ──────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0):
        self._sync_perfusion_drug()
        T_factor = self._temperature_factor()
        self._effective_rate = (
            self._baseline_rate * self._drug_scale * T_factor
        )
        # Cells that haven't completed contract their ring
        active = ~self._has_completed
        # Ring radius decreases by effective rate per step (no retraction)
        delta = self._effective_rate * dt
        self._ring_radius = np.where(
            active,
            np.maximum(self._ring_radius - delta, 0.0),
            self._ring_radius,
        )
        # Mark completion when ring < scission_fraction * R_equator
        self._has_completed |= (
            self._ring_radius < self._scission_frac * self._R_equator
        )

        self._step_count += 1
        self._time += dt

    # ──────────────────────────────────────────────────────────
    # Rendering
    # ──────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        s = self.internal_scale
        H, W = self.height * s, self.width * s

        if mode == 0:
            return self._render_bf(H, W, s)
        return self._render_myosin(H, W, s)

    def _render_bf(self, H, W, s):
        img = np.full((H, W), 230, dtype=np.float32)
        # Mother cell silhouettes with equatorial pinch carved by ring.
        for i in range(self.n_cells):
            self._draw_pinched_cell_bf(img, i, scale=s)
        return img

    def _draw_pinched_cell_bf(self, img, i, *, scale):
        """Filled cell silhouette with a bowtie pinch at the ring.

        Geometry:
          - cell drawn as filled circle (radius R) at mother centre.
          - two background-coloured "bites" on opposite sides at the
            equator, depth = (R - ring_radius); centre placed OUTSIDE
            the cell so that the visible carve is only on the cell rim.
            As the ring closes, the bites get larger and the cell
            becomes a bowtie / dumbbell.
        """
        theta = self._division_axis[i]
        ax_x, ax_y = np.cos(theta), np.sin(theta)
        eq_x, eq_y = -np.sin(theta), np.cos(theta)  # perpendicular = equator
        cx = self._mother_cx[i]
        cy = self._mother_cy[i]
        R = self._R_equator[i]
        rr = self._ring_radius[i]
        # Cell body
        cv2.circle(img, (int(cx * scale), int(cy * scale)),
                   max(2, int(R * scale)), 145.0, -1, cv2.LINE_AA)
        # Darker rim (inside-circle) for definition
        cv2.circle(img, (int(cx * scale), int(cy * scale)),
                   max(2, int(R * scale)), 110.0, max(1, scale), cv2.LINE_AA)
        # Equatorial bites — radius of bite = (R - rr); centre placed
        # so its near edge is at distance (rr) from cell centre along
        # the equator direction.  i.e. bite_centre_dist = rr + bite_R.
        bite_R = R - rr
        if bite_R < 1.0:
            return
        bite_dist = rr + bite_R
        for sign in (+1, -1):
            bx = cx + sign * eq_x * bite_dist
            by = cy + sign * eq_y * bite_dist
            # Background-coloured fill: erases the rim of the cell on that side
            cv2.circle(img, (int(bx * scale), int(by * scale)),
                       int(bite_R * scale), 230.0, -1, cv2.LINE_AA)

    def _render_myosin(self, H, W, s):
        img = np.full((H, W), 4, dtype=np.float32)
        for i in range(self.n_cells):
            self._draw_myosin_ring(img, i, scale=s)
        return img

    def _draw_myosin_ring(self, img, i, *, scale):
        """Bright edge-on band at the equator.

        Division axis is assumed in-plane (matching the BF dumbbell
        pinch).  The ring projects as a LINE perpendicular to the
        division axis, of length 2 * ring_radius and thickness ~ 10%
        of R_equator (band width).  Intensity peaks at
        ``myosin_peak_fraction`` of R_equator (mid-ingression).
        Disappears post-scission.
        """
        if self._has_completed[i]:
            return
        theta = self._division_axis[i]
        ax_x, ax_y = np.cos(theta), np.sin(theta)
        eq_x, eq_y = -np.sin(theta), np.cos(theta)
        ring_cx = self._mother_cx[i] + self._asymmetry[i] * ax_x
        ring_cy = self._mother_cy[i] + self._asymmetry[i] * ax_y
        rr = self._ring_radius[i]
        R = self._R_equator[i]
        if rr < 1.0:
            return
        # Triangular intensity envelope, peak at myosin_peak_frac
        frac = rr / max(R, 1e-6)
        peak_frac = self._myosin_peak_frac
        if frac >= 1.0:
            envelope = 0.0
        elif frac > peak_frac:
            envelope = (1.0 - frac) / (1.0 - peak_frac)
        else:
            envelope = frac / peak_frac
        envelope = max(0.0, min(1.0, envelope))
        peak = 50.0 + 175.0 * envelope    # 50 baseline -> 225 peak
        # Endpoints of the equatorial band
        p1 = (
            int((ring_cx + eq_x * rr) * scale),
            int((ring_cy + eq_y * rr) * scale),
        )
        p2 = (
            int((ring_cx - eq_x * rr) * scale),
            int((ring_cy - eq_y * rr) * scale),
        )
        thickness = max(2, int(R * scale * 0.13))
        cv2.line(img, p1, p2, peak, thickness, cv2.LINE_AA)

    # ──────────────────────────────────────────────────────────
    # Ground-truth API
    # ──────────────────────────────────────────────────────────

    def get_ring_state(self) -> dict:
        """Per-cell ring state — for GT in cytokinesis scenarios."""
        return {
            "mother_positions": np.stack(
                [self._mother_cx, self._mother_cy], axis=-1
            ).tolist(),
            "R_equator_px": self._R_equator.tolist(),
            "ring_radius_px": self._ring_radius.tolist(),
            "ring_fraction": (
                self._ring_radius / np.maximum(self._R_equator, 1e-6)
            ).tolist(),
            "division_axis_rad": self._division_axis.tolist(),
            "asymmetry_px": self._asymmetry.tolist(),
            "baseline_rate_px_per_step": self._baseline_rate.tolist(),
            "effective_rate_px_per_step": self._effective_rate.tolist(),
            "drug_label": self._drug_label,
            "drug_scale": float(self._drug_scale),
            "temperature_c": float(self._get_temperature()),
            "temperature_factor": float(self._temperature_factor()),
            "has_completed": self._has_completed.tolist(),
            "n_cells": int(self.n_cells),
            "n_completed": int(self._has_completed.sum()),
            "t_sim": float(self._time),
        }
