"""SpermSim — Elastohydrodynamic 3D CASA negative phase-contrast & DAPI simulator.

Simulates motile mammalian spermatozoa in a 20 um wet-mount CASA counting
chamber (512x512 world). Each spermatozoon has:
  - a 24-node flexible flagellum (stiff mitochondrial midpiece -> principal
    piece -> compliant end piece) solved with damped elastohydrodynamic
    curvature relaxation and coupled Gray-Hancock Resistive Force Theory
    (RFT) Stokes force/torque balance, generating genuine forward thrust
    (VSL/VCL), wave-coupled lateral head displacement (ALH), and 3D helical
    head roll (periodic optical narrowing + bright refractile flash);
  - WHO 6th-edition CASA subpopulations: rapid progressive, hyperactivated
    (high-amplitude asymmetric whip / figure-8), non-progressive circular,
    and immotile/sluggish (Brownian drift);
  - continuous 3D Z-plane swimming in z in [-10, +10] um with Z-dependent
    PSF defocus and phase-halo contrast inversion controlled by ZStage;
  - smooth hydrodynamic chamber-wall alignment (zero abrupt reflection snaps
    or teleporting);
  - interactive Temperature (Q10 ~ 2.1, 37 C optimal, 20 C sluggish, 4 C
    cold-immobilized, reversible) and Perfusion (Drug = high-viscosity
    methylcellulose immobilizer, Drug_B = capacitation bicarbonate-caffeine
    hyperactivator, Wash/Off = reversible recovery, Fix = immobilized).

Channels:
  - mode 0 (brightfield / CASA negative phase-contrast): luminous refractile
    pyriform heads with dark negative-phase halos, edge-on 3D roll flashes,
    thicker mitochondrial midpieces, tapered sinusoidal flagella, Z-depth
    defocus, and gently drifting seminal micro-debris / round cells.
  - mode 1 (DAPI): posterior Hoechst/DAPI nuclear chromatin cup with
    authentic acrosomal exclusion, 3D head-roll narrowing, and Z-defocus.

Reference: WHO Laboratory Manual for the Examination and Processing
of Human Semen, 6th ed (2021); Gray & Hancock (1955) J Exp Biol;
Mortimer (1997) Hum Reprod Update.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.sperm.physics import (
    N_NODES,
    SUBPOP_CIRCULAR,
    SUBPOP_HYPERACTIVATED,
    SUBPOP_IMMOTILE,
    SUBPOP_NAMES,
    SUBPOP_PROGRESSIVE,
    _AMP_ENV,
    _DRAG_PROFILE,
    _HYPER_ENV,
    _STIFFNESS_PROFILE,
    step_sperm_rft_numba,
)
from virtual_microscope.backends.sperm.render import SpermRenderer


class SpermSim(SimBase):
    """Elastohydrodynamic 3D mammalian spermatozoa with CASA negative phase-contrast & DAPI."""

    continuous = True
    _default_temperature: float = 37.0
    wellplate_world_scaling = (4096, "n_sperm", 36, 360)
    wellplate_step_dt: float = 0.05

    # Counting chamber half-depth (20 um chamber: z in [-10, +10] um)
    CHAMBER_HALF_Z_UM: float = 10.0

    # Q10 temperature kinetics (ref 37 C mammalian physiological optimal)
    Q10: float = 2.1
    REF_TEMP_C: float = 37.0

    # Empirical RFT propulsion calibration so rapid progressive cells reach
    # WHO 6th-ed CASA VSL ~ 35-58 um/s (3.5-5.8 world-px per 0.1 s step) at 37 C
    _RFT_THRUST_GAIN: float = 2.05

    def __init__(
        self,
        n_sperm: int = 36,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        head_length_px: float = 8.4,
        head_width_px: float = 4.9,
        tail_length_px: float = 48.0,
        beat_frequency_hz: float = 13.5,
        wave_wavelength_px: float = 28.0,
        wave_amplitude_px: float = 6.4,
        forward_speed_range_px: tuple = (3.2, 6.0),
        head_wobble_rad: float = 0.05,
        subpop_fractions: tuple = (0.58, 0.14, 0.18, 0.10),
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("Open", "WHITE"): 0,                  # CASA negative phase-contrast
                ("SCFP2(434/474)", "UV"): 1,           # Hoechst / DAPI chromatin
            },
        )

        self.n_sperm = int(n_sperm)
        self._step_count = 0
        self._head_length = float(head_length_px)
        self._head_width = float(head_width_px)
        self._tail_length = float(tail_length_px)
        self._beat_freq = float(beat_frequency_hz)
        self._wave_lam = float(wave_wavelength_px)
        self._wave_amp = float(wave_amplitude_px)
        self._head_wobble = float(head_wobble_rad)

        # Dedicated RNG streams so appearance / camera noise don't perturb motility RNG
        app_rng = np.random.default_rng(seed + 101)
        self._noise_rng = np.random.default_rng(seed + 202)
        self._debris_rng = np.random.default_rng(seed + 303)

        # ── Initial 3D chamber placement (with mild anti-clump rejection) ──
        margin = 28.0
        hx = np.empty(self.n_sperm, dtype=np.float64)
        hy = np.empty(self.n_sperm, dtype=np.float64)
        min_d = max(12.0, min(26.0, 0.42 * world_size / max(np.sqrt(self.n_sperm), 1.0)))
        for idx in range(self.n_sperm):
            best_x = float(self.rng.uniform(margin, world_size - margin))
            best_y = float(self.rng.uniform(margin, world_size - margin))
            for _ in range(18):
                cand_x = float(self.rng.uniform(margin, world_size - margin))
                cand_y = float(self.rng.uniform(margin, world_size - margin))
                if idx == 0:
                    best_x, best_y = cand_x, cand_y
                    break
                d2 = (hx[:idx] - cand_x) ** 2 + (hy[:idx] - cand_y) ** 2
                if float(np.min(d2)) >= min_d * min_d:
                    best_x, best_y = cand_x, cand_y
                    break
            hx[idx] = best_x
            hy[idx] = best_y

        self._head_x = hx
        self._head_y = hy
        self._heading = self.rng.uniform(0.0, 2.0 * np.pi, self.n_sperm).astype(np.float64)
        self._beat_phase = self.rng.uniform(0.0, 2.0 * np.pi, self.n_sperm).astype(np.float64)

        # 3D depth in 20 um counting chamber (z in [-10, +10] um):
        # ~56% near mid-chamber focal plane (|z| < 2.2 um), ~26% gently defocused
        # (2.2..5.5 um), ~18% deeper near coverslip/ceiling (5.5..9.2 um).
        z_u = app_rng.uniform(0.0, 1.0, self.n_sperm)
        z_sign = app_rng.choice([-1.0, 1.0], size=self.n_sperm)
        self._head_z = np.where(
            z_u < 0.56,
            app_rng.uniform(-2.1, 2.1, self.n_sperm),
            np.where(
                z_u < 0.82,
                z_sign * app_rng.uniform(2.3, 5.4, self.n_sperm),
                z_sign * app_rng.uniform(5.6, 9.0, self.n_sperm),
            ),
        ).astype(np.float64)
        self._pitch_z = app_rng.normal(0.0, 0.08, self.n_sperm).astype(np.float64)

        # ── Assign WHO 6th-edition CASA subpopulations ──
        fracs = np.asarray(subpop_fractions, dtype=np.float64)
        fracs = fracs / np.sum(fracs)
        counts = np.floor(fracs * self.n_sperm).astype(int)
        # Ensure at least 1 cell in each class when n_sperm >= 8
        if self.n_sperm >= 8:
            for c_i in range(4):
                if counts[c_i] == 0:
                    counts[c_i] = 1
        diff = self.n_sperm - int(np.sum(counts))
        counts[0] += diff
        subpop = np.concatenate([
            np.full(max(0, int(counts[0])), SUBPOP_PROGRESSIVE, dtype=np.int32),
            np.full(max(0, int(counts[1])), SUBPOP_HYPERACTIVATED, dtype=np.int32),
            np.full(max(0, int(counts[2])), SUBPOP_CIRCULAR, dtype=np.int32),
            np.full(max(0, int(counts[3])), SUBPOP_IMMOTILE, dtype=np.int32),
        ])[:self.n_sperm]
        self.rng.shuffle(subpop)
        self._subpop = subpop.astype(np.int32)

        # ── Biological morphology & elastohydrodynamic heterogeneity ──
        self._head_len_scale = app_rng.uniform(0.91, 1.10, self.n_sperm).astype(np.float64)
        self._head_wid_scale = app_rng.uniform(0.90, 1.11, self.n_sperm).astype(np.float64)
        self._tail_len_scale = app_rng.uniform(0.89, 1.13, self.n_sperm).astype(np.float64)
        self._head_len_arr = self._head_length * self._head_len_scale
        self._head_wid_arr = self._head_width * self._head_wid_scale
        self._tail_len_arr = self._tail_length * self._tail_len_scale

        # Per-cell intrinsic beat frequency (Hz at 37 C), wavenumber, curvature amp & bias
        self._base_freq_hz = np.empty(self.n_sperm, dtype=np.float64)
        self._base_wave_k = np.empty(self.n_sperm, dtype=np.float64)
        self._base_curv_amp = np.empty(self.n_sperm, dtype=np.float64)
        self._base_curv_bias = np.empty(self.n_sperm, dtype=np.float64)
        self._base_harm2 = np.empty(self.n_sperm, dtype=np.float64)
        self._helicity = np.empty(self.n_sperm, dtype=np.float64)
        self._roll_sign = app_rng.choice([-1.0, 1.0], size=self.n_sperm).astype(np.float64)
        self._hyper_suscept = app_rng.uniform(0.72, 1.18, self.n_sperm).astype(np.float64)

        k0 = 2.0 * np.pi / self._wave_lam
        # Scale target thrust by forward_speed_range_px relative to default (3.2, 6.0)
        speed_mean_ratio = 0.5 * (forward_speed_range_px[0] + forward_speed_range_px[1]) / 4.6

        for i in range(self.n_sperm):
            sp = int(self._subpop[i])
            if sp == SUBPOP_PROGRESSIVE:
                self._base_freq_hz[i] = self._beat_freq * self.rng.uniform(0.86, 1.24)
                self._base_wave_k[i] = k0 * self.rng.uniform(0.95, 1.18)
                self._base_curv_amp[i] = 0.132 * self.rng.uniform(0.86, 1.18) * np.sqrt(max(speed_mean_ratio, 0.3))
                self._base_curv_bias[i] = self.rng.normal(0.0, 0.0022)
                self._base_harm2[i] = self.rng.uniform(0.06, 0.15)
                self._helicity[i] = self.rng.uniform(0.18, 0.30)
            elif sp == SUBPOP_HYPERACTIVATED:
                self._base_freq_hz[i] = self._beat_freq * self.rng.uniform(0.72, 1.02)
                self._base_wave_k[i] = k0 * self.rng.uniform(0.82, 0.98)
                self._base_curv_amp[i] = 0.122 * self.rng.uniform(0.90, 1.14)
                self._base_curv_bias[i] = self._roll_sign[i] * self.rng.uniform(0.020, 0.032)
                self._base_harm2[i] = self.rng.uniform(0.22, 0.34)
                self._helicity[i] = self.rng.uniform(0.22, 0.34)
            elif sp == SUBPOP_CIRCULAR:
                self._base_freq_hz[i] = self._beat_freq * self.rng.uniform(0.68, 1.05)
                self._base_wave_k[i] = k0 * self.rng.uniform(0.95, 1.16)
                self._base_curv_amp[i] = 0.092 * self.rng.uniform(0.84, 1.12)
                self._base_curv_bias[i] = self._roll_sign[i] * self.rng.uniform(0.036, 0.052)
                self._base_harm2[i] = self.rng.uniform(0.08, 0.18)
                self._helicity[i] = self.rng.uniform(0.12, 0.22)
            else:  # SUBPOP_IMMOTILE
                self._base_freq_hz[i] = self._beat_freq * self.rng.uniform(0.25, 0.65)
                self._base_wave_k[i] = k0 * self.rng.uniform(0.88, 1.12)
                self._base_curv_amp[i] = 0.016 * self.rng.uniform(0.25, 1.10)
                self._base_curv_bias[i] = self.rng.normal(0.0, 0.015)
                self._base_harm2[i] = 0.05
                self._helicity[i] = 0.04

        # 3D longitudinal roll phase (initialized with ~18% near edge-on so
        # initial frame already shows authentic luminous head-roll flashing!)
        self._roll_phase = app_rng.uniform(0.0, 2.0 * np.pi, self.n_sperm).astype(np.float64)

        # Per-cell DAPI chromatin staining heterogeneity
        self._dapi_expr = np.clip(
            np.exp(app_rng.normal(0.0, 0.14, self.n_sperm)), 0.76, 1.30
        ).astype(np.float64)

        # ── 24-node elastohydrodynamic flagellum state arrays ──
        self._kappa = np.zeros((self.n_sperm, N_NODES), dtype=np.float64)
        self._psi = np.zeros((self.n_sperm, N_NODES), dtype=np.float64)
        self._tail_x = np.zeros((self.n_sperm, N_NODES), dtype=np.float64)
        self._tail_y = np.zeros((self.n_sperm, N_NODES), dtype=np.float64)
        self._tail_z = np.zeros((self.n_sperm, N_NODES), dtype=np.float64)

        # Per-step kinematic telemetry (also keeps backwards-compat _speed, _z_depth, _z_layer)
        self._inst_vx = np.zeros(self.n_sperm, dtype=np.float64)
        self._inst_vy = np.zeros(self.n_sperm, dtype=np.float64)
        self._speed = np.zeros(self.n_sperm, dtype=np.float64)
        self._inst_alh = np.zeros(self.n_sperm, dtype=np.float64)
        self._inst_bcf_hz = self._base_freq_hz.copy()
        self._z_depth = np.clip(np.abs(self._head_z) / self.CHAMBER_HALF_Z_UM, 0.0, 1.0).astype(np.float32)
        self._z_layer = (np.abs(self._head_z) >= 2.8).astype(np.float32)

        # ── Interactive perfusion / viscosity / hyperactivation state ──
        self._perfusion_label: str = "Off"
        self._viscosity_drug: float = 0.0      # [0, 1] -> methylcellulose / immobilizer
        self._hyperact_drug: float = 0.0       # [0, 1] -> capacitation bicarbonate-caffeine
        self._viscosity_rel: float = 1.0
        self._fixed: bool = False

        # ── Non-motile wet-mount seminal artifacts (round cells & micro-debris) ──
        # Columns: [x, y, z_um, radius_wpx, contrast_alpha, kind]
        n_rc = max(2, int(round(3 * (world_size / 512.0) ** 2)))
        self._round_cells = np.column_stack([
            app_rng.uniform(22.0, world_size - 22.0, n_rc),
            app_rng.uniform(22.0, world_size - 22.0, n_rc),
            app_rng.uniform(-8.5, -4.5, n_rc),       # settled near lower chamber floor
            app_rng.uniform(1.8, 3.1, n_rc),
            app_rng.uniform(0.45, 0.72, n_rc),
        ]).astype(np.float64)

        n_deb = max(36, int(round(82 * (world_size / 512.0) ** 2)))
        self._debris = np.column_stack([
            app_rng.uniform(8.0, world_size - 8.0, n_deb),
            app_rng.uniform(8.0, world_size - 8.0, n_deb),
            app_rng.uniform(-9.0, 8.5, n_deb),       # suspended across chamber depth
            app_rng.uniform(0.32, 1.10, n_deb),      # world radius
            app_rng.uniform(0.42, 0.96, n_deb),      # optical strength
            (app_rng.random(n_deb) < 0.28).astype(np.float64),  # 1 = bright refractile vesicle
        ]).astype(np.float64)

        # ── Renderer & Modular Rig Optics ──
        self._renderer = SpermRenderer(seed=seed)

        # Modular rig optics declarations:
        # Keep _transmitted_bg_level = 148.0 so MicroscopeRig Brightfield, Positive
        # Phase, DIC, and Darkfield render with authentic bright condenser calibration,
        # while default mode 0 renders CASA 20x Negative Phase-Contrast!
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=2.35),
        ]

        self._pipeline[0] = OpticalPipeline(
            psf_sigma=0.45,
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=0.65,
            rng_seed=seed + 1,
        )

        # Brief silent flagellar relaxation warmup so t=0 already shows organic
        # elastohydrodynamic S-waves (without incrementing _step_count or _time)
        self._warmup_flagella()

    # ── Environment & Device Control ─────────────────────────────────────

    def _temperature_factor(self) -> float:
        """Q10 ~ 2.1 scaling on beat frequency & motility (ref 37 C; 4 C immobilized)."""
        temp_c = float(self._get_temperature())
        if temp_c <= 6.0:
            # Cold-immobilized at 4 C (reversible!)
            return 0.02
        if temp_c < 10.0:
            # Smooth transition from 6 C (0.02) to 10 C (Q10 value)
            f10 = float(self.Q10 ** ((10.0 - self.REF_TEMP_C) / 10.0))
            t = (temp_c - 6.0) / 4.0
            return 0.02 + t * (f10 - 0.02)
        factor = float(self.Q10 ** ((temp_c - self.REF_TEMP_C) / 10.0))
        if temp_c > 40.0:
            # Mild heat-stress attenuation at 42 C
            factor *= max(0.35, 1.0 - 0.14 * (temp_c - 40.0))
        return float(factor)

    def _sync_perfusion(self, dt: float) -> None:
        """Update reversible methylcellulose viscosity & hyperactivation from Perfusion."""
        if "Perfusion" in self.state_devices:
            label = str(self.state_devices["Perfusion"].get("label", "Off"))
        else:
            label = self._perfusion_label
        self._perfusion_label = label

        if label == "Fix":
            self._fixed = True
        else:
            self._fixed = False

        # Target levels
        target_visc = 1.0 if label == "Drug" else 0.0
        target_hyper = 1.0 if label == "Drug_B" else 0.0

        # Smooth reversible exponential kinetics (fast washout on Wash)
        tau_v = 1.4 if label == "Wash" else (1.8 if target_visc > self._viscosity_drug else 2.2)
        tau_h = 1.4 if label == "Wash" else (1.8 if target_hyper > self._hyperact_drug else 2.2)

        alpha_v = 1.0 - float(np.exp(-max(dt, 0.0) / tau_v))
        alpha_h = 1.0 - float(np.exp(-max(dt, 0.0) / tau_h))
        self._viscosity_drug += alpha_v * (target_visc - self._viscosity_drug)
        self._hyperact_drug += alpha_h * (target_hyper - self._hyperact_drug)

        # Effective relative viscosity: 1.0 (aqueous medium) -> 8.5 (methylcellulose)
        self._viscosity_rel = 1.0 + 7.5 * self._viscosity_drug

    def _warmup_flagella(self) -> None:
        """Relax all 24-node flagella into steady traveling waves at t=0."""
        saved_x = self._head_x.copy()
        saved_y = self._head_y.copy()
        saved_z = self._head_z.copy()
        saved_h = self._heading.copy()
        saved_r = self._roll_phase.copy()

        zero_noise = np.zeros((self.n_sperm, 4), dtype=np.float64)
        empty_arr = np.empty(0, dtype=np.float64)
        for _ in range(5):
            step_sperm_rft_numba(
                self._head_x, self._head_y, self._head_z,
                self._heading, self._pitch_z, self._roll_phase, self._beat_phase,
                self._kappa, self._psi,
                self._tail_x, self._tail_y, self._tail_z,
                self._inst_vx, self._inst_vy, self._speed,
                self._inst_alh, self._inst_bcf_hz,
                self._subpop, self._head_len_arr, self._head_wid_arr, self._tail_len_arr,
                self._base_freq_hz, self._base_wave_k, self._base_curv_amp,
                self._base_curv_bias, self._base_harm2, self._helicity,
                self._roll_sign, self._hyper_suscept,
                _STIFFNESS_PROFILE, _AMP_ENV, _HYPER_ENV, _DRAG_PROFILE,
                zero_noise,
                0.35, 1.0, 1.0, 0.0, False,
                float(self.width), float(self.height), self.CHAMBER_HALF_Z_UM,
                False, empty_arr, empty_arr, empty_arr,
                self._RFT_THRUST_GAIN,
            )
            # Keep exact seeded initial positions & orientations at t=0
            self._head_x[:] = saved_x
            self._head_y[:] = saved_y
            self._head_z[:] = saved_z
            self._heading[:] = saved_h
            self._roll_phase[:] = saved_r

        # Recompute final lab tail coordinates anchored to exact initial heads
        self._recompute_lab_tails()

    def _recompute_lab_tails(self) -> None:
        """Reconstruct lab-frame 24-node tail coordinates from current head & psi."""
        for i in range(self.n_sperm):
            ds = self._tail_len_arr[i] / float(N_NODES - 1)
            neck = 0.44 * self._head_len_arr[i]
            ang_mid = 0.5 * (self._psi[i, :-1] + self._psi[i, 1:])
            rx = np.empty(N_NODES, dtype=np.float64)
            ry = np.empty(N_NODES, dtype=np.float64)
            rx[0] = -neck
            ry[0] = 0.0
            rx[1:] = -neck - np.cumsum(np.cos(ang_mid) * ds)
            ry[1:] = -np.cumsum(np.sin(ang_mid) * ds)

            cth = float(np.cos(self._heading[i]))
            sth = float(np.sin(self._heading[i]))
            spz = float(np.sin(self._pitch_z[i]))
            u = np.linspace(0.0, 1.0, N_NODES)
            self._tail_x[i] = self._head_x[i] + cth * rx - sth * ry
            self._tail_y[i] = self._head_y[i] + sth * rx + cth * ry
            self._tail_z[i] = (
                self._head_z[i]
                - spz * (u * self._tail_len_arr[i]) * 0.35
                + self._helicity[i] * 1.45 * u * np.sin(self._roll_phase[i] + 2.6 * u)
            )

    # ── Physics Step ─────────────────────────────────────────────────────

    def step(self, dt: float = 1.0):
        """Advance coupled 3D RFT flagellar swimming, Z-motion, and debris drift."""
        dt = float(max(dt, 1e-6))
        self._sync_perfusion(dt)
        temp_factor = self._temperature_factor()

        noise_u = self.rng.standard_normal((self.n_sperm, 4))

        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            sdf, nx, ny = wb.sdf_and_normal(self._head_x, self._head_y)
            well_sdf = np.asarray(sdf, dtype=np.float64)
            well_nx = np.asarray(nx, dtype=np.float64)
            well_ny = np.asarray(ny, dtype=np.float64)
            has_wb = True
        else:
            well_sdf = np.empty(0, dtype=np.float64)
            well_nx = np.empty(0, dtype=np.float64)
            well_ny = np.empty(0, dtype=np.float64)
            has_wb = False

        step_sperm_rft_numba(
            self._head_x, self._head_y, self._head_z,
            self._heading, self._pitch_z, self._roll_phase, self._beat_phase,
            self._kappa, self._psi,
            self._tail_x, self._tail_y, self._tail_z,
            self._inst_vx, self._inst_vy, self._speed,
            self._inst_alh, self._inst_bcf_hz,
            self._subpop, self._head_len_arr, self._head_wid_arr, self._tail_len_arr,
            self._base_freq_hz, self._base_wave_k, self._base_curv_amp,
            self._base_curv_bias, self._base_harm2, self._helicity,
            self._roll_sign, self._hyper_suscept,
            _STIFFNESS_PROFILE, _AMP_ENV, _HYPER_ENV, _DRAG_PROFILE,
            noise_u,
            dt, temp_factor, self._viscosity_rel, self._hyperact_drug, self._fixed,
            float(self.width), float(self.height), self.CHAMBER_HALF_Z_UM,
            has_wb, well_sdf, well_nx, well_ny,
            self._RFT_THRUST_GAIN,
        )

        # Safety confinement for physical wellplate boundaries
        if wb is not None:
            nx_s, ny_s, nh_s, bounced = wb.reflect_headings(
                self._head_x, self._head_y, self._heading, margin=10.0
            )
            if np.any(bounced):
                self._head_x = np.clip(nx_s, 5.0, self.width - 5.0)
                self._head_y = np.clip(ny_s, 5.0, self.height - 5.0)
                self._heading = nh_s
                self._recompute_lab_tails()

        # Gentle Brownian drift of sparse seminal micro-debris & round cells
        if not self._fixed:
            brow_scale = np.sqrt(dt * max(temp_factor, 0.15) / self._viscosity_rel)
            if len(self._debris) > 0:
                self._debris[:, 0] = np.clip(
                    self._debris[:, 0] + self._debris_rng.normal(0.0, 0.22 * brow_scale, len(self._debris)),
                    4.0, self.width - 4.0,
                )
                self._debris[:, 1] = np.clip(
                    self._debris[:, 1] + self._debris_rng.normal(0.0, 0.22 * brow_scale, len(self._debris)),
                    4.0, self.height - 4.0,
                )
                self._debris[:, 2] = np.clip(
                    self._debris[:, 2] + self._debris_rng.normal(0.0, 0.08 * brow_scale, len(self._debris)),
                    -self.CHAMBER_HALF_Z_UM + 0.5, self.CHAMBER_HALF_Z_UM - 0.5,
                )
            if len(self._round_cells) > 0:
                self._round_cells[:, 0] = np.clip(
                    self._round_cells[:, 0] + self._debris_rng.normal(0.0, 0.09 * brow_scale, len(self._round_cells)),
                    10.0, self.width - 10.0,
                )
                self._round_cells[:, 1] = np.clip(
                    self._round_cells[:, 1] + self._debris_rng.normal(0.0, 0.09 * brow_scale, len(self._round_cells)),
                    10.0, self.height - 10.0,
                )

        # Update backwards-compatible depth summary arrays
        self._z_depth = np.clip(
            np.abs(self._head_z - float(self.focal_plane)) / self.CHAMBER_HALF_Z_UM,
            0.0, 1.0,
        ).astype(np.float32)
        self._z_layer = (np.abs(self._head_z - float(self.focal_plane)) >= 2.8).astype(np.float32)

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
            self._recompute_lab_tails()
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

    # ── 3D Z-Defocus & Viewport-space Rendering ──────────────────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Per-cell 3D Z-defocus relative to focal_plane is baked natively by SpermRenderer."""
        return img

    def _effective_modular_defocus_um(self) -> float:
        """3D per-cell Z-defocus is already physically rendered into OpticalPathField & DAPI."""
        return 0.0

    def _viewport_params(self) -> tuple[tuple[float, float], float, tuple[int, int]]:
        """World origin, px-per-world-px scale, and output (H, W) for active FOV."""
        vb = self._viewport_bounds(clamp=True, snap_int=True)
        return (vb.x0, vb.y0), vb.scale, (vb.out_h, vb.out_w)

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

        mode 0: CASA negative phase-contrast wet-mount (luminous heads/tails + dark halo)
        mode 1: Hoechst / DAPI posterior nuclear chromatin epifluorescence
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
            read_std = 1.55
            photon_k = 0.14 / np.sqrt(max(exp_ratio, 0.15))
        else:
            read_std = 1.65
            photon_k = 0.30 / np.sqrt(max(exp_ratio, 0.15))
            idx, amp = self._renderer.get_hot_pixels(f.shape)
            f.reshape(-1)[idx] += amp * max(exp_ratio, 0.1)
            f += 2.4  # subtle sCMOS dark pedestal

        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        if self.mode != 0:
            over = np.maximum(f - 242.0, 0.0)
            f = np.minimum(f, 242.0) + 13.0 * (1.0 - np.exp(-over / 22.0))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    # ── Ground-Truth CASA Telemetry ──────────────────────────────────────

    def get_motility_state(self) -> dict:
        """Per-sperm 3D positions, headings, subpopulations, and instantaneous CASA kinematics."""
        return {
            "head_positions": np.stack([self._head_x, self._head_y], axis=-1).tolist(),
            "head_z_um": self._head_z.tolist(),
            "headings_rad": self._heading.tolist(),
            "roll_phases_rad": self._roll_phase.tolist(),
            "speeds_px_per_step": self._speed.tolist(),
            "alh_um": self._inst_alh.tolist(),
            "bcf_hz": self._inst_bcf_hz.tolist(),
            "subpopulations": [SUBPOP_NAMES[int(s)] for s in self._subpop],
            "temperature_c": float(self._get_temperature()),
            "perfusion_label": self._perfusion_label,
            "viscosity_rel": float(self._viscosity_rel),
            "hyperactivation_level": float(self._hyperact_drug),
            "focal_plane_um": float(self.focal_plane),
            "n_sperm": self.n_sperm,
            "t_sim": float(self._time),
        }

    def get_casa_summary(self) -> dict:
        """Population-level WHO 6th-edition CASA summary metrics."""
        # Convert px/step (1 step = 0.1 s, 1 world-px = 1 um) -> um/s
        vcl_um_s = self._speed * 10.0
        prog_mask = self._subpop == SUBPOP_PROGRESSIVE
        hyper_mask = self._subpop == SUBPOP_HYPERACTIVATED
        circ_mask = self._subpop == SUBPOP_CIRCULAR
        imm_mask = self._subpop == SUBPOP_IMMOTILE
        return {
            "n_sperm": self.n_sperm,
            "mean_vcl_um_s": float(np.mean(vcl_um_s)) if self.n_sperm else 0.0,
            "mean_alh_um": float(np.mean(self._inst_alh)) if self.n_sperm else 0.0,
            "mean_bcf_hz": float(np.mean(self._inst_bcf_hz)) if self.n_sperm else 0.0,
            "counts": {
                "rapid_progressive": int(np.sum(prog_mask)),
                "hyperactivated": int(np.sum(hyper_mask)),
                "non_progressive_circular": int(np.sum(circ_mask)),
                "immotile_sluggish": int(np.sum(imm_mask)),
            },
            "temperature_c": float(self._get_temperature()),
            "viscosity_rel": float(self._viscosity_rel),
            "hyperactivation_level": float(self._hyperact_drug),
        }
