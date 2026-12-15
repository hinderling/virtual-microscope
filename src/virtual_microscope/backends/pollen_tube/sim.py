"""PollenTubeSim — apical tip-growth backend.

Simulates ~8-15 germinating pollen tubes growing from organically scattered
pollen grains near the left side of a 512x512 world.  Each tube extends along
its heading at an *oscillatory* growth rate (period ~25 sim-steps, modelling
the ~30-60 s growth oscillations reported by Pierson 1996, Holdaway-Clarke
1997, Cárdenas 2008 in lily / tobacco / Arabidopsis pollen).

A *tip-focused Ca2+ gradient* is the canonical readout — cytoplasmic
[Ca2+] at the apical dome leads or lags the growth-rate oscillation by
~90° depending on species.  Here the calcium amplitude oscillates with
the same period as growth and is offset by +pi/2 (tip Ca peak slightly
PRECEDES the growth-rate peak), matching the Holdaway-Clarke 1997
phase shift.

Channels:
  - mode 0 (brightfield): phase-contrast / brightfield transmitted light with
                          sculpted exine grains, translucent refractive tube
                          walls, apical clear-zone, granular cytoplasmic
                          vesicles/amyloplasts, callose plugs, phase halos,
                          uneven illumination, and agar debris
  - mode 1 (calcium):     YC3.6 / GCaMP widefield fluorescence with bright
                          tip-focused apical dome gradient decaying smoothly
                          into granular shank fluorescence, out-of-focus glow,
                          faint grain exine autofluorescence, and sCMOS noise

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
from virtual_microscope.backends.pollen_tube.render import PollenTubeRenderer


class PollenTubeSim(SimBase):
    """Apical tip-growth pollen tubes with oscillatory rate + tip Ca2+."""

    # Frame-driven (NOT wall-clock-driven) to keep tip growth bound to
    # snap count, not real time elapsed. With ``continuous=False`` the
    # realtime engine doesn't auto-start, and ``auto_step=True``
    # advances one sim-step per snap_frame.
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
        tube_width_px: float = 7.5,              # tube outer diameter (world px)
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

        # ── Per-grain morphology ───────────────────────────────────
        self._grain_rx = self.rng.uniform(13.5, 17.2, n_tubes)
        self._grain_ry = self._grain_rx * self.rng.uniform(0.69, 0.83, n_tubes)
        self._grain_angle = self.rng.uniform(-0.85, 0.85, n_tubes)

        # Precompute 48-pt sculpted exine silhouette per grain (world px)
        phi = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        self._grain_contour_x = np.empty((n_tubes, 48), dtype=np.float32)
        self._grain_contour_y = np.empty((n_tubes, 48), dtype=np.float32)
        for i in range(n_tubes):
            p1 = self.rng.uniform(0.0, 2.0 * np.pi)
            p2 = self.rng.uniform(0.0, 2.0 * np.pi)
            n_lobes = int(self.rng.integers(14, 21))
            mod = (
                1.0
                + 0.042 * np.sin(n_lobes * phi + p1)
                + 0.028 * np.cos(5.0 * phi + p2)
            )
            lx = self._grain_rx[i] * mod * np.cos(phi)
            ly = self._grain_ry[i] * mod * np.sin(phi)
            ca, sa = np.cos(self._grain_angle[i]), np.sin(self._grain_angle[i])
            self._grain_contour_x[i] = (ca * lx - sa * ly).astype(np.float32)
            self._grain_contour_y[i] = (sa * lx + ca * ly).astype(np.float32)

        # Per-tube outer diameter, wall undulation phase, reporter expression
        self._tube_widths = tube_width_px * self.rng.uniform(0.90, 1.12, n_tubes)
        self._wall_phase = self.rng.uniform(0.0, 2.0 * np.pi, n_tubes)
        self._expr = np.clip(
            np.exp(self.rng.normal(0.0, 0.14, n_tubes)), 0.78, 1.28
        )

        # ── Per-tube spatial placement (organic left-zone scatter) ─
        margin_y = 34.0
        x_lo = 26.0
        x_hi = min(118.0, world_size * 0.24)
        ys_base = np.linspace(margin_y, world_size - margin_y, n_tubes)
        y_span = (world_size - 2.0 * margin_y) / max(n_tubes, 1)
        min_sep = min(38.0, 0.85 * y_span)

        grain_x = np.empty(n_tubes, dtype=np.float64)
        grain_y = np.empty(n_tubes, dtype=np.float64)
        for i in range(n_tubes):
            best_x = float(self.rng.uniform(x_lo, x_hi))
            best_y = float(np.clip(
                ys_base[i] + self.rng.uniform(-0.42 * y_span, 0.42 * y_span),
                margin_y, world_size - margin_y,
            ))
            for _ in range(25):
                cand_x = float(self.rng.uniform(x_lo, x_hi))
                cand_y = float(np.clip(
                    ys_base[i] + self.rng.uniform(-0.45 * y_span, 0.45 * y_span),
                    margin_y, world_size - margin_y,
                ))
                if i == 0:
                    best_x, best_y = cand_x, cand_y
                    break
                dists = np.hypot(grain_x[:i] - cand_x, grain_y[:i] - cand_y)
                if float(dists.min()) >= min_sep:
                    best_x, best_y = cand_x, cand_y
                    break
            grain_x[i] = best_x
            grain_y[i] = best_y

        self._grain_x = grain_x
        self._grain_y = grain_y

        # Initial heading mostly +x with organic fan-out
        self._heading = self.rng.uniform(-0.34, 0.34, n_tubes)
        self._curve_omega = self.rng.uniform(-1.0, 1.0, n_tubes) * heading_curvature

        # Per-tube growth-rate baseline & oscillation phase
        self._base_rate = self.rng.normal(
            base_growth_rate_px, growth_rate_jitter, n_tubes
        ).clip(0.4, base_growth_rate_px * 2.0)
        self._osc_phase = self.rng.uniform(0.0, 2.0 * np.pi, n_tubes)

        # Build initial emerging stubs from each grain
        self._tip_x = np.empty(n_tubes, dtype=np.float64)
        self._tip_y = np.empty(n_tubes, dtype=np.float64)
        self._paths: list[list[tuple[float, float]]] = []
        self._path_s: list[list[float]] = []
        self._arc_len = np.zeros(n_tubes, dtype=np.float64)
        self._callose_plugs: list[list[float]] = [[] for _ in range(n_tubes)]
        self._next_plug_s = self.rng.uniform(68.0, 96.0, n_tubes)

        for i in range(n_tubes):
            self._init_stub(i)

        self._length = np.linalg.norm(
            np.stack([self._tip_x - self._grain_x, self._tip_y - self._grain_y]),
            axis=0,
        )
        self._last_rate = np.zeros(n_tubes)
        self._stalled = np.zeros(n_tubes, dtype=bool)

        # ── Drug state ─────────────────────────────────────────────
        self._drug_label = "Off"
        self._growth_scale = 1.0   # mult applied to base rate (latB shrinks)
        self._osc_scale = 1.0      # mult applied to oscillation amp (BAPTA -> 0)
        self._ca_amp_scale = 1.0   # mult applied to peak Ca intensity (BAPTA dim)

        # ── Viewport-space renderer & fast optics ──────────────────
        self._renderer = PollenTubeRenderer(world_size, world_size, seed=seed)
        self._noise_rng = np.random.default_rng(seed + 4099)

        # Keep real OpticalPipeline instances for PSF, vignetting, and full
        # SimBase compatibility (photobleaching, AO, STED, chromatic, etc.).
        # Shot+read sensor noise is applied with a fast vectorized Gaussian
        # approximation in _finalize_output (~0.7 ms vs ~15 ms for rng.poisson).
        self._pipeline[0] = OpticalPipeline(
            psf_sigma=0.65,
            vignette=0.11,
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=0.85,
            vignette=0.09,
            rng_seed=seed + 1,
        )

    def _init_stub(self, i: int) -> None:
        """Initialize or respawn a short emerging pollen tube stub for grain ``i``."""
        stub_len = float(self._grain_rx[i] + self.rng.uniform(12.0, 24.0))
        ang = float(self._heading[i])
        n_seg = max(6, int(round(stub_len / 2.2)))
        gx, gy = float(self._grain_x[i]), float(self._grain_y[i])
        dx = np.cos(ang) * (stub_len / n_seg)
        dy = np.sin(ang) * (stub_len / n_seg)
        ds = float(np.hypot(dx, dy))

        pts = [(gx + k * dx, gy + k * dy) for k in range(n_seg + 1)]
        s_list = [k * ds for k in range(n_seg + 1)]
        if i < len(self._paths):
            self._paths[i] = pts
            self._path_s[i] = s_list
        else:
            self._paths.append(pts)
            self._path_s.append(s_list)
        self._tip_x[i] = pts[-1][0]
        self._tip_y[i] = pts[-1][1]
        self._arc_len[i] = s_list[-1]
        self._callose_plugs[i] = []
        self._next_plug_s[i] = float(self.rng.uniform(68.0, 96.0))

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

        # Respawn tube when its tip reaches the world edge
        margin = 8.0
        hit = (
            (new_tip_x <= margin) | (new_tip_x >= self.width - margin)
            | (new_tip_y <= margin) | (new_tip_y >= self.height - margin)
        )
        if hit.any():
            for i in np.where(hit)[0]:
                self._heading[i] = float(self.rng.uniform(-0.34, 0.34))
                self._osc_phase[i] = float(self.rng.uniform(0.0, 2.0 * np.pi))
                self._init_stub(int(i))
                new_tip_x[i] = self._tip_x[i]
                new_tip_y[i] = self._tip_y[i]

        new_tip_x = np.clip(new_tip_x, margin, self.width - margin)
        new_tip_y = np.clip(new_tip_y, margin, self.height - margin)
        self._stalled = np.zeros(self.n_tubes, dtype=bool)

        # Append to per-tube paths & spawn mature callose plugs behind tip
        for i in range(self.n_tubes):
            if hit[i]:
                continue
            if rate[i] > 1e-3:
                px_prev, py_prev = self._paths[i][-1]
                nx, ny = float(new_tip_x[i]), float(new_tip_y[i])
                ds = float(np.hypot(nx - px_prev, ny - py_prev))
                if ds > 1e-4:
                    self._arc_len[i] += ds
                    self._paths[i].append((nx, ny))
                    self._path_s[i].append(float(self._arc_len[i]))
                    # Form periodic callose plugs well behind the growing apex
                    if self._arc_len[i] >= self._next_plug_s[i] + 55.0:
                        self._callose_plugs[i].append(float(self._next_plug_s[i]))
                        self._next_plug_s[i] += float(self.rng.uniform(75.0, 108.0))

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
    # Viewport-space rendering (fast, scale-independent)
    # ──────────────────────────────────────────────────────────

    def _viewport_params(self) -> tuple[tuple[float, float], float, tuple[int, int]]:
        """Compute ``((origin_x, origin_y), scale, (out_h, out_w))`` matching SimBase."""
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        cx_world = float(int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2)
        cy_world = float(int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2)
        half = fov_world * 0.5
        x0 = max(0.0, min(cx_world - half, float(self.width) - fov_world))
        y0 = max(0.0, min(cy_world - half, float(self.height) - fov_world))
        scale = out_w / fov_world
        return (x0, y0), scale, (out_h, out_w)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        origin, scale, shape = self._viewport_params()
        if mode == 0:
            return self._renderer.render_brightfield(self, origin, scale, shape)
        return self._renderer.render_calcium(self, origin, scale, shape)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Pass viewport-sized renders through without redundant crop/resize."""
        if full.shape[0] == self.viewport_height and full.shape[1] == self.viewport_width:
            return full
        return super()._crop_fov(full)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Apply realistic fast sCMOS read+shot noise & hot pixels."""
        gray = viewport if viewport.ndim == 2 else cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        f = gray.astype(np.float32)
        exp_ratio = float(getattr(self, "_current_exposure", 50.0)) / 50.0

        if self.mode == 0:
            read_std = 1.25
            photon_k = 0.14
        else:
            read_std = 1.65
            photon_k = 0.36
            # Subtle camera hot pixels (dark current grows with exposure)
            idx, amp = self._renderer.get_hot_pixels(f.shape)
            f.reshape(-1)[idx] += amp * max(exp_ratio, 0.1)
            f += 2.0  # sCMOS black-level offset

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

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
