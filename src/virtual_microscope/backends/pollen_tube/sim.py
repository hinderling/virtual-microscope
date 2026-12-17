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
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.pollen_tube.render import PollenTubeRenderer


class PollenTubeSim(SimBase):
    """Apical tip-growth pollen tubes with oscillatory rate + tip Ca2+."""

    # Frame-driven (NOT wall-clock-driven) to keep tip growth bound to
    # snap count, not real time elapsed. With ``continuous=False`` the
    # realtime engine doesn't auto-start, and ``auto_step=True``
    # advances one sim-step per snap_frame.
    continuous = False
    wellplate_world_scaling = (2048, "n_tubes", 10, 80)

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
                ("Open", "WHITE"): 0,                     # brightfield
                ("TagGFP2(483/506)", "BLUE"): 1,          # calcium (GCaMP-like)
            },
        )

        self.n_tubes = n_tubes
        self.rgb_mode = True
        self._step_count = 0
        self._tube_width = tube_width_px
        self._period = oscillation_period_steps
        self._osc_amp = oscillation_amplitude
        self._ca_decay = ca_decay_length_px
        self._ca_base = ca_baseline
        self._ca_phase_lead = ca_phase_lead
        self._heading_jitter = heading_jitter_rad
        self._heading_curve_amp = heading_curvature

        # ── Per-grain morphology (authentic hydrated prolate/ovoid pollen) ─
        self._grain_rx = self.rng.uniform(16.0, 21.8, n_tubes)
        self._grain_ry = self._grain_rx * self.rng.uniform(0.68, 0.84, n_tubes)
        self._grain_angle = self.rng.uniform(-np.pi, np.pi, n_tubes)
        # Subtle per-grain amber-gold hue/value variation & echinate spine style
        self._grain_tone = self.rng.uniform(0.88, 1.14, n_tubes).astype(np.float32)
        self._grain_has_colpus = self.rng.random(n_tubes) < 0.72
        self._grain_spiky = self.rng.random(n_tubes) < 0.65

        # Precompute 64-pt sculpted exine silhouette per grain (world px)
        phi = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        self._grain_contour_x = np.empty((n_tubes, 64), dtype=np.float32)
        self._grain_contour_y = np.empty((n_tubes, 64), dtype=np.float32)
        for i in range(n_tubes):
            p1 = self.rng.uniform(0.0, 2.0 * np.pi)
            p2 = self.rng.uniform(0.0, 2.0 * np.pi)
            n_lobes = int(self.rng.integers(18, 28))
            amp_lobe = 0.032 if self._grain_spiky[i] else 0.018
            mod = (
                1.0
                + amp_lobe * np.sin(n_lobes * phi + p1)
                + 0.018 * np.cos(3.0 * phi + p2)
            )
            lx = self._grain_rx[i] * mod * np.cos(phi)
            ly = self._grain_ry[i] * mod * np.sin(phi)
            ca, sa = np.cos(self._grain_angle[i]), np.sin(self._grain_angle[i])
            self._grain_contour_x[i] = (ca * lx - sa * ly).astype(np.float32)
            self._grain_contour_y[i] = (sa * lx + ca * ly).astype(np.float32)

        # Per-tube outer diameter, wall undulation phase, meander, reporter expression
        self._tube_widths = tube_width_px * self.rng.uniform(0.94, 1.16, n_tubes)
        self._wall_phase = self.rng.uniform(0.0, 2.0 * np.pi, n_tubes)
        self._meander_freq = self.rng.uniform(0.08, 0.16, n_tubes)
        self._meander_amp = self.rng.uniform(0.014, 0.032, n_tubes)
        self._expr = np.clip(
            np.exp(self.rng.normal(0.0, 0.14, n_tubes)), 0.78, 1.28
        )

        # ── Per-tube organic spatial placement across the agar field ──────
        margin_xy = 38.0
        grain_x = np.empty(n_tubes, dtype=np.float64)
        grain_y = np.empty(n_tubes, dtype=np.float64)
        min_sep = 54.0 if world_size <= 512 else 46.0
        if n_tubes > 14 and world_size <= 512:
            min_sep = max(32.0, 54.0 * np.sqrt(12.0 / n_tubes))
        for i in range(n_tubes):
            best_x = float(self.rng.uniform(margin_xy, world_size - margin_xy))
            best_y = float(self.rng.uniform(margin_xy, world_size - margin_xy))
            best_min_d = -1.0
            for _ in range(36):
                cand_x = float(self.rng.uniform(margin_xy, world_size - margin_xy))
                cand_y = float(self.rng.uniform(margin_xy, world_size - margin_xy))
                if i == 0:
                    best_x, best_y = cand_x, cand_y
                    break
                dmin = float(np.hypot(grain_x[:i] - cand_x, grain_y[:i] - cand_y).min())
                if dmin >= min_sep:
                    best_x, best_y = cand_x, cand_y
                    break
                if dmin > best_min_d:
                    best_min_d = dmin
                    best_x, best_y = cand_x, cand_y
            grain_x[i] = best_x
            grain_y[i] = best_y
        self._grain_x = grain_x
        self._grain_y = grain_y

        # Natural varied germination headings pointing broadly toward open agar interior
        cx_w, cy_w = world_size * 0.5, world_size * 0.5
        to_center = np.arctan2(cy_w - grain_y, cx_w - grain_x)
        # Grains near edges point loosely inward; central grains point isotropically
        r_norm = np.hypot(grain_x - cx_w, grain_y - cy_w) / max(cx_w, 1.0)
        spread = np.where(r_norm > 0.45, 0.95, np.pi)
        self._heading = to_center + self.rng.uniform(-1.0, 1.0, n_tubes) * spread
        # Align grain long axis naturally relative to germination angle (colpus/aperture)
        self._grain_angle = self._heading + self.rng.uniform(-0.75, 0.75, n_tubes)
        for i in range(n_tubes):
            p1 = self.rng.uniform(0.0, 2.0 * np.pi)
            p2 = self.rng.uniform(0.0, 2.0 * np.pi)
            n_lobes = int(self.rng.integers(18, 28))
            amp_lobe = 0.032 if self._grain_spiky[i] else 0.018
            mod = 1.0 + amp_lobe * np.sin(n_lobes * phi + p1) + 0.018 * np.cos(3.0 * phi + p2)
            lx = self._grain_rx[i] * mod * np.cos(phi)
            ly = self._grain_ry[i] * mod * np.sin(phi)
            ca, sa = np.cos(self._grain_angle[i]), np.sin(self._grain_angle[i])
            self._grain_contour_x[i] = (ca * lx - sa * ly).astype(np.float32)
            self._grain_contour_y[i] = (sa * lx + ca * ly).astype(np.float32)

        self._curve_omega = self.rng.uniform(-1.0, 1.0, n_tubes) * heading_curvature

        # ── Ungerminated dormant pollen grains scattered naturally on agar ─
        n_ungerm = max(4, int(round(6.0 * (world_size / 512.0) ** 2)))
        n_ungerm = min(n_ungerm, 28)
        ux = np.empty(n_ungerm, dtype=np.float64)
        uy = np.empty(n_ungerm, dtype=np.float64)
        for j in range(n_ungerm):
            bx = float(self.rng.uniform(32.0, world_size - 32.0))
            by = float(self.rng.uniform(32.0, world_size - 32.0))
            for _ in range(25):
                cx = float(self.rng.uniform(32.0, world_size - 32.0))
                cy = float(self.rng.uniform(32.0, world_size - 32.0))
                d_germ = float(np.hypot(grain_x - cx, grain_y - cy).min()) if n_tubes > 0 else 999.0
                d_prev = float(np.hypot(ux[:j] - cx, uy[:j] - cy).min()) if j > 0 else 999.0
                if min(d_germ, d_prev) >= 38.0:
                    bx, by = cx, cy
                    break
            ux[j], uy[j] = bx, by
        self._ungerm_x = ux
        self._ungerm_y = uy
        self._ungerm_rx = self.rng.uniform(13.0, 18.5, n_ungerm)
        self._ungerm_ry = self._ungerm_rx * self.rng.uniform(0.68, 0.88, n_ungerm)
        self._ungerm_angle = self.rng.uniform(-np.pi, np.pi, n_ungerm)
        self._ungerm_tone = self.rng.uniform(0.84, 1.12, n_ungerm).astype(np.float32)
        self._ungerm_has_colpus = self.rng.random(n_ungerm) < 0.78
        self._ungerm_spiky = self.rng.random(n_ungerm) < 0.78
        self._ungerm_cx = np.empty((n_ungerm, 64), dtype=np.float32)
        self._ungerm_cy = np.empty((n_ungerm, 64), dtype=np.float32)
        for j in range(n_ungerm):
            p1 = self.rng.uniform(0.0, 2.0 * np.pi)
            n_lobes = int(self.rng.integers(20, 30))
            amp_lobe = 0.036 if self._ungerm_spiky[j] else 0.016
            mod = 1.0 + amp_lobe * np.sin(n_lobes * phi + p1)
            lx = self._ungerm_rx[j] * mod * np.cos(phi)
            ly = self._ungerm_ry[j] * mod * np.sin(phi)
            ca, sa = np.cos(self._ungerm_angle[j]), np.sin(self._ungerm_angle[j])
            self._ungerm_cx[j] = (ca * lx - sa * ly).astype(np.float32)
            self._ungerm_cy[j] = (sa * lx + ca * ly).astype(np.float32)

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
        # Smooth physiological elongation ceiling & bounded polyline memory
        self._max_points = max(500, int(round(1.0 * world_size)))
        base_max_len = max(520.0, 1.15 * float(world_size))
        self._max_arc_len = base_max_len * self.rng.uniform(0.86, 1.16, n_tubes)
        self._growth_activity = np.ones(n_tubes, dtype=np.float64)
        self._turn_sign = np.where(self._curve_omega >= 0.0, 1.0, -1.0)

        # ── Drug state ─────────────────────────────────────────────
        self._drug_label = "Off"
        self._growth_scale = 1.0   # mult applied to base rate (latB shrinks)
        self._osc_scale = 1.0      # mult applied to oscillation amp (BAPTA -> 0)
        self._ca_amp_scale = 1.0   # mult applied to peak Ca intensity (BAPTA dim)

        # ── Viewport-space renderer & fast optics ──────────────────
        self._renderer = PollenTubeRenderer(world_size, world_size, seed=seed)
        self._noise_rng = np.random.default_rng(seed + 4099)

        # Modular rig optics declarations (RGB Brightfield default + FPbase GCaMP6f)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 164.0
        self._sample_fluorophores = [
            SampleFluorophore("calcium", 1, "GCaMP6f", relative_brightness=1.35),
        ]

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

    @staticmethod
    def _smoothstep01(x: np.ndarray | float):
        u = np.clip(x, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    @staticmethod
    def _arrest_taper(x: np.ndarray | float):
        """C1 deceleration taper that reaches exact 0 in finite time (no asymptotic creep)."""
        u = np.clip(x, 0.0, 1.0)
        return np.power(np.sin(0.5 * np.pi * u), 0.8)

    def _steer_along_wall(
        self,
        i: int,
        nx_out: float,
        ny_out: float,
        prox: float,
        dt: float,
    ) -> None:
        """Thigmotropic deflection: gently steer tip heading along a barrier tangent."""
        h = float(self._heading[i])
        hx, hy = float(np.cos(h)), float(np.sin(h))
        dot_out = hx * nx_out + hy * ny_out
        if dot_out <= -0.25 and prox < 0.85:
            return
        tx, ty = -ny_out, nx_out
        dot_tan = hx * tx + hy * ty
        if abs(dot_tan) > 0.18:
            sgn = 1.0 if dot_tan >= 0.0 else -1.0
            self._turn_sign[i] = sgn
        else:
            sgn = float(self._turn_sign[i])
        # Target slightly inward of wall tangent so the tip glides smoothly parallel to wall
        inward = 0.12 + 0.36 * prox
        tgt_x = sgn * tx - inward * nx_out
        tgt_y = sgn * ty - inward * ny_out
        tgt_ang = float(np.arctan2(tgt_y, tgt_x))
        d_ang = (tgt_ang - h + np.pi) % (2.0 * np.pi) - np.pi
        max_turn = (0.09 + 0.40 * prox) * min(max(dt, 0.1), 2.5)
        self._heading[i] = h + float(np.clip(d_ang, -max_turn, max_turn))

    def step(self, dt: float = 1.0):
        """Advance tubes by dt sim-steps with continuous boundary & arrest dynamics."""
        self._sync_perfusion_drug()

        # Phase advances one cycle / period steps
        self._osc_phase = (self._osc_phase + 2 * np.pi * dt / self._period) % (2 * np.pi)

        wb = getattr(self, "_well_boundary", None)
        wall_margin = 10.0
        steer_zone = 48.0
        offscreen_pad = 56.0

        # Smooth physiological elongation taper (max arc length & bounded vertex budget)
        len_act = self._arrest_taper((self._max_arc_len - self._arc_len) / 65.0)
        pts_rem = np.array(
            [max(0, self._max_points - len(p)) for p in self._paths],
            dtype=np.float64,
        )
        pts_act = self._arrest_taper(pts_rem / 25.0)
        activity = len_act * pts_act

        if wb is None:
            # Open agar field: tubes grow naturally out past the viewport border and
            # smoothly arrest only once completely off-screen (32..56 px past frame edge).
            over_x = np.maximum(
                0.0,
                np.maximum(-self._tip_x, self._tip_x - float(self.width)),
            )
            over_y = np.maximum(
                0.0,
                np.maximum(-self._tip_y, self._tip_y - float(self.height)),
            )
            over = np.hypot(over_x, over_y)
            off_act = self._arrest_taper((offscreen_pad - over) / 24.0)
            activity = activity * off_act

        self._growth_activity = activity
        self._stalled = activity < 1e-3

        # Heading: organic gentle sinusoidal undulation + small random walk + mild curvature
        meander = self._meander_amp * np.sin(
            self._meander_freq * self._arc_len + self._wall_phase
        )
        self._heading += (
            self.rng.normal(0, self._heading_jitter, self.n_tubes)
            + self._curve_omega
            + meander
        ) * activity * dt

        # Thigmotropic wall-guided steering when confined to a physical well boundary
        if wb is not None:
            sdf_cur, nx_wb, ny_wb = wb.sdf_and_normal(self._tip_x, self._tip_y)
            near_wb = (sdf_cur > -steer_zone) & (activity > 1e-3)
            if np.any(near_wb):
                for i in np.where(near_wb)[0]:
                    prox = float(
                        self._smoothstep01(
                            (sdf_cur[i] + steer_zone) / (steer_zone - wall_margin)
                        )
                    )
                    self._steer_along_wall(
                        int(i), float(nx_wb[i]), float(ny_wb[i]), prox, dt
                    )

            # Also gently deflect along the sim world box if tighter than the physical well
            for i in range(self.n_tubes):
                if activity[i] <= 1e-3:
                    continue
                bx_n = 0.0
                by_n = 0.0
                max_p = 0.0
                dl = self._tip_x[i] - wall_margin
                dr = (self.width - wall_margin) - self._tip_x[i]
                dt_edge = self._tip_y[i] - wall_margin
                db_edge = (self.height - wall_margin) - self._tip_y[i]
                span = steer_zone - wall_margin
                if dl < span:
                    p = float(self._smoothstep01((span - dl) / span))
                    bx_n -= p
                    max_p = max(max_p, p)
                if dr < span:
                    p = float(self._smoothstep01((span - dr) / span))
                    bx_n += p
                    max_p = max(max_p, p)
                if dt_edge < span:
                    p = float(self._smoothstep01((span - dt_edge) / span))
                    by_n -= p
                    max_p = max(max_p, p)
                if db_edge < span:
                    p = float(self._smoothstep01((span - db_edge) / span))
                    by_n += p
                    max_p = max(max_p, p)
                nlen = float(np.hypot(bx_n, by_n))
                if nlen > 1e-5:
                    self._steer_along_wall(i, bx_n / nlen, by_n / nlen, max_p, dt)

        # Instantaneous growth rate (px/step):
        #   r(t) = base * growth_scale * (1 + osc_scale * amp * sin(phase)) * activity
        osc = self._osc_scale * self._osc_amp * np.sin(self._osc_phase)
        rate = self._base_rate * self._growth_scale * (1.0 + osc) * activity * dt
        rate = np.where(self._stalled, 0.0, rate)
        rate = np.clip(rate, 0.0, None)  # tubes don't retract

        # Advance tips smoothly (NEVER delete/respawn tubes!)
        dx = np.cos(self._heading) * rate
        dy = np.sin(self._heading) * rate
        new_tip_x = self._tip_x + dx
        new_tip_y = self._tip_y + dy

        if wb is not None:
            # Strict physical well-wall & world-box confinement without teleporting
            new_tip_x = np.clip(new_tip_x, wall_margin, self.width - wall_margin)
            new_tip_y = np.clip(new_tip_y, wall_margin, self.height - wall_margin)
            tx_c, ty_c, hit_wb, nx_c, ny_c = wb.confine_points(
                new_tip_x, new_tip_y, margin=wall_margin
            )
            new_tip_x, new_tip_y = tx_c, ty_c
            if np.any(hit_wb):
                # Align heading along wall tangent so tip glides cleanly on next step
                for i in np.where(hit_wb)[0]:
                    self._steer_along_wall(
                        int(i), float(nx_c[i]), float(ny_c[i]), 1.0, max(dt, 1.0)
                    )
        else:
            # Open agar dish: soft outer safety clamp far outside viewport
            new_tip_x = np.clip(new_tip_x, -offscreen_pad, self.width + offscreen_pad)
            new_tip_y = np.clip(new_tip_y, -offscreen_pad, self.height + offscreen_pad)

        # Append to per-tube paths & spawn mature callose plugs behind tip
        for i in range(self.n_tubes):
            if rate[i] > 1e-4:
                px_prev, py_prev = self._paths[i][-1]
                nx, ny = float(new_tip_x[i]), float(new_tip_y[i])
                ds = float(np.hypot(nx - px_prev, ny - py_prev))
                if ds > 1e-4:
                    self._arc_len[i] += ds
                    if (
                        len(self._paths[i]) >= 2
                        and (self._arc_len[i] - self._path_s[i][-2]) < 1.0
                    ):
                        # Update tip in-place for tiny sub-pixel micro-steps
                        self._paths[i][-1] = (nx, ny)
                        self._path_s[i][-1] = float(self._arc_len[i])
                    elif len(self._paths[i]) < self._max_points:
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

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine grains & tips."""
        self._well_boundary = boundary
        if boundary is None:
            return
        sdf_g, _, _ = boundary.sdf_and_normal(self._grain_x, self._grain_y)
        outside = sdf_g > -28.0
        if np.any(outside):
            idx_out = np.where(outside)[0]
            rx, ry = boundary.sample_inside(
                self.rng, len(idx_out),
                margin=28.0, width=self.width, height=self.height,
            )
            self._grain_x[idx_out] = rx
            self._grain_y[idx_out] = ry
            for i in idx_out:
                to_c = float(np.arctan2(
                    self.height * 0.5 - self._grain_y[i],
                    self.width * 0.5 - self._grain_x[i],
                ))
                self._heading[i] = to_c + float(self.rng.uniform(-1.0, 1.0))
                self._init_stub(int(i))
        sdf_t, _, _ = boundary.sdf_and_normal(self._tip_x, self._tip_y)
        bad_tip = sdf_t > -10.0
        if np.any(bad_tip):
            for i in np.where(bad_tip)[0]:
                to_c = float(np.arctan2(
                    self.height * 0.5 - self._grain_y[i],
                    self.width * 0.5 - self._grain_x[i],
                ))
                self._heading[i] = to_c
                self._init_stub(int(i))
        # Also confine ungerminated grains inside the physical well boundary
        if len(self._ungerm_x) > 0:
            sdf_u, _, _ = boundary.sdf_and_normal(self._ungerm_x, self._ungerm_y)
            u_out = sdf_u > -24.0
            if np.any(u_out):
                idx_u = np.where(u_out)[0]
                ux, uy = boundary.sample_inside(
                    self.rng, len(idx_u),
                    margin=24.0, width=self.width, height=self.height,
                )
                self._ungerm_x[idx_u] = ux
                self._ungerm_y[idx_u] = uy
        self._renderer._static_bf_cache = None
        self._renderer._static_ca_cache = None
        self._renderer._static_opt_cache = None
        self._length = np.linalg.norm(
            np.stack([self._tip_x - self._grain_x, self._tip_y - self._grain_y]),
            axis=0,
        )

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

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField with golden-amber rgb_absorb."""
        origin, scale, shape = self._viewport_params()
        return self._renderer.render_transmitted_fields(self, origin, scale, shape)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS read noise."""
        origin, scale, shape = self._viewport_params()
        raw = self._renderer.render_calcium(self, origin, scale, shape).astype(np.float32)
        return np.maximum(raw - np.float32(self._renderer.FLUO_BG), np.float32(0.0))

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
        """Apply realistic fast sCMOS read+shot noise & hot pixels (true-RGB output)."""
        exp_ratio = float(getattr(self, "_current_exposure", 50.0)) / 50.0

        if self.mode == 0:
            if viewport.ndim == 2:
                rgb = np.stack([viewport, viewport, viewport], axis=-1).astype(np.float32)
            else:
                rgb = viewport.astype(np.float32)
            h, w = rgb.shape[:2]
            luma = rgb[:, :, 1]
            sigma = 1.45 + 0.14 * np.sqrt(np.maximum(luma, 0.0))
            # Correlated luminance sensor grain + subtle color channel read noise
            n_lum = self._noise_rng.standard_normal((h, w), dtype=np.float32) * sigma
            n_chr = self._noise_rng.standard_normal((h, w, 3), dtype=np.float32) * 0.65
            rgb += n_lum[:, :, None] + n_chr
            return np.clip(rgb, 0.0, 255.0).astype(np.uint8)

        # Fluorescence mode: single-channel sCMOS shot+read noise + dark floor -> (H, W, 3)
        gray = viewport[:, :, 0] if viewport.ndim == 3 else viewport
        f = gray.astype(np.float32)
        read_std = 1.75
        photon_k = 0.34
        idx, amp = self._renderer.get_hot_pixels(f.shape)
        f.reshape(-1)[idx] += amp * max(exp_ratio, 0.1)
        f += 3.0  # authentic sCMOS dark pedestal (never flat 0)

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        # Soft highlight roll-off above 240 prevents flat white clipping
        over = np.maximum(f - 240.0, 0.0)
        f = np.minimum(f, 240.0) + 15.0 * (1.0 - np.exp(-over / 22.0))
        g8 = np.clip(f, 0.0, 255.0).astype(np.uint8)
        return np.stack([g8, g8, g8], axis=-1)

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
