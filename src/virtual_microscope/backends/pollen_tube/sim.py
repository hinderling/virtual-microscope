"""PollenTubeSim: a live in vitro germination culture under a compound microscope.

The biology lives in :mod:`growth` (kernels) and :mod:`culture` (population), the optics in
:mod:`render`.  This class connects them to the microscope: devices, drugs, exposure,
well plates and ground truth.

Channels
  - ``brightfield`` (mode 0): transmitted light with oblique/DIC relief, RGB
  - ``calcium``     (mode 1): GCaMP-like indicator, bright at growing tips

Drugs (``Perfusion`` device); every effect sets in and washes out gradually
  - ``Drug``   latrunculin B: growth fades, pulses vanish, large organelles invade the clear
    zone, the tip swells and the calcium gradient collapses, while streaming goes on
    (Vidali et al. 2001; Cardenas et al. 2008).  After a wash the tube grows on
    from the swollen tip, which stays behind as a bulge.
  - ``Drug_B`` BAPTA-AM: the calcium gradient and the pulses disappear, growth creeps.
  - ``Fast``   hypo-osmotic flush: tips swell and burst.

The calcium of a tip follows its growth rate with a lag of about 0.1 period
(Messerli et al. 2000; Cardenas et al. 2008), which a student can measure.
"""

from __future__ import annotations

import numpy as np

from virtual_microscope.backends.pollen_tube import growth as g
from virtual_microscope.backends.pollen_tube.culture import PollenCulture
from virtual_microscope.backends.pollen_tube.render import AMBER, PollenRenderer
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# growth, oscillation, calcium amplitude, burst rate, clear zone, swelling, streaming, time to act (steps)
_CONTROL = (1.0, 1.0, 1.0, 0.004, 1.0, 0.0, 1.0, 9.0)
_DRUGS = {
    "Drug": (0.05, 0.25, 0.30, 0.0, 0.08, 1.0, 0.60, 9.0),
    "Drug_B": (0.22, 0.0, 0.35, 0.0, 0.80, 0.25, 0.85, 7.0),
    "Fast": (1.15, 1.0, 1.08, 0.032, 0.90, 0.45, 1.0, 7.0),
}
_GFP_GAIN = 680.0       # grey levels per unit of indicator light at unit exposure


class PollenTubeSim(SimBase):
    """Pollen tubes that grow at the tip, pulse, stream, collide, burst and are replaced."""

    continuous = True
    wellplate_world_scaling = (2048, "n_tubes", 10, 80)

    STATE_DORMANT, STATE_GROWING, STATE_SENESCING = g.DORMANT, g.GROWING, g.SENESCING
    _STATE_NAMES = ("dormant", "growing", "senescing")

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
        oscillation_period_steps: float = 25.0,  # mean period of the growth pulses
        oscillation_amplitude: float = 0.55,     # +/- fraction of base rate
        tube_width_px: float = 7.5,              # tube outer diameter (world px)
        ca_decay_length_px: float = 12.0,        # tip-gradient e-folding distance
        ca_baseline: float = 0.18,               # resting calcium of the shank (fraction of peak)
        ca_phase_lead: float = -0.65,            # phase of tip calcium relative to growth (negative = lag)
        heading_jitter_rad: float = 0.04,        # how much tubes meander
        heading_curvature: float = 0.01,         # spread of the persistent curvature bias
        continuous: bool = True,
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
        self.continuous = bool(continuous)
        self.n_tubes = int(n_tubes)
        self.rgb_mode = True
        self._step_count = 0
        self._period = oscillation_period_steps
        self._osc_amp = oscillation_amplitude
        self._ca_decay = ca_decay_length_px
        self._ca_base = ca_baseline
        self._max_points = max(380, int(min(world_size, 1100) * 0.6))

        self._culture = PollenCulture(
            self.n_tubes, world_size, self.rng,
            base_rate=base_growth_rate_px, rate_jitter=growth_rate_jitter,
            period=oscillation_period_steps, osc_amp=oscillation_amplitude,
            tube_width=tube_width_px, ca_lead=ca_phase_lead,
            wander=heading_jitter_rad, bias=heading_curvature, max_points=self._max_points,
        )
        self._drug_label = "Off"
        self._drug_target = np.array(_CONTROL)
        self._culture.drug[:] = self._drug_target[:7]

        self._renderer = PollenRenderer(seed)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 164.0
        self._sample_fluorophores = [
            SampleFluorophore("calcium", 1, "GCaMP6f", relative_brightness=1.35),
        ]
        # PSF, vignetting and noise are part of the renderer; the pipelines carry what the rest of
        # the microscope adds on top (adaptive optics, STED, photobleaching).
        self._pipeline[0] = OpticalPipeline(rng_seed=seed)
        self._pipeline[1] = OpticalPipeline(psf_sigma=0.4, rng_seed=seed + 1)

    # ── drugs ───────────────────────────────────────────────────────────────

    def _sync_perfusion_drug(self) -> None:
        """Read the Perfusion device; the culture relaxes towards the new targets."""
        if "Perfusion" not in self.state_devices:
            return
        self._drug_label = str(self.state_devices["Perfusion"].get("label", "Off"))
        self._drug_target = np.array(_DRUGS.get(self._drug_label, _CONTROL))

    @property
    def _growth_scale(self) -> float:
        return float(self._drug_target[0])

    @property
    def _osc_scale(self) -> float:
        return float(self._drug_target[1])

    @property
    def _ca_amp_scale(self) -> float:
        return float(self._drug_target[2])

    @property
    def _osmotic_burst_rate(self) -> float:
        return float(self._drug_target[3])

    # ── time ────────────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0) -> None:
        """Advance the culture by ``dt`` sim-steps."""
        self._sync_perfusion_drug()
        c, tau = self._culture, self._drug_target[7]
        left = float(dt)
        coarse = bool(getattr(self, "_in_catchup", False))
        while left > 1e-12:                             # drugs diffuse in and out
            h = min(left, 1.0)
            c.drug += (self._drug_target[:7] - c.drug) * (1.0 - np.exp(-h / tau))
            c.advance(h, coarse=coarse)
            left -= h
        self._step_count += 1
        self._time += dt

    def set_well_boundary(self, boundary) -> None:
        """Confine the culture to a well: grains are sown inside, tips slide along the wall."""
        self._well_boundary = boundary
        if boundary is not None:
            self._culture.set_boundary(boundary)

    # ── imaging ─────────────────────────────────────────────────────────────

    def _view(self):
        vb = self._viewport_bounds(clamp=True, snap_int=False)
        mag = self.current_objectiv
        gain = self._blur_scale_table.get(mag, 0.5)
        return (vb.x0, vb.y0, vb.scale, vb.out_h, vb.out_w, gain, 0.5 * self._dof_table.get(mag, 6.0))

    def _focus(self) -> float:
        return float(self.focal_plane - self.tissue_z)

    def _render(self, mode: int, focus: float) -> np.ndarray:
        view, mag = self._view(), self.current_objectiv
        if mode == 0:
            return self._renderer.transmitted(self._culture, view, focus, self._time, mag, self._transmitted_bg_level)
        return self._renderer.calcium(self._culture, view, focus, self._time, mag, self._ca_decay, self._ca_base, _GFP_GAIN)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        return self._render(0 if mode == 0 else 1, self._focus())

    def _render_transmitted_fields(self):
        """Optical path for a rig with a condenser turret, which applies its own defocus."""
        view = self._view()
        phi, amb = self._renderer.fields(self._culture, 0, view, 0.0, self._time, 1.0, 0.0)
        path, pigment = self._renderer._collapse(phi, 0.0), self._renderer._collapse(amb, 0.0)
        rgb = pigment[..., None] * AMBER
        return OpticalPathField(opd=1.8 * path, absorb=0.4 * pigment, scatter=0.5 * np.maximum(pigment, 0.0),
                                rgb_absorb=rgb, scale=view[2])

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._render(1, 0.0)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full                                     # frames are rendered in viewport space

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        return img                                      # every object is blurred by its own depth

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """As the base class, but without rounding to 8 bit before the sensor noise."""
        if self.mode == 0:
            scale = min(intensity * 0.02 * exposure, 2.0)
        else:
            scale = intensity * 0.01 * exposure * self._brightness_scale_for_active_fluorophore()
        return viewport.astype(np.float32, copy=False) * np.float32(scale)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        return self._renderer.camera(viewport, float(getattr(self, "_current_exposure", 50.0)))

    # ── ground truth ────────────────────────────────────────────────────────

    @property
    def _tip_x(self) -> np.ndarray:
        return self._culture.tips()[:, 0]

    @property
    def _tip_y(self) -> np.ndarray:
        return self._culture.tips()[:, 1]

    @property
    def _paths(self) -> list[np.ndarray]:
        """Centre line of every tube as an ``(n, 2)`` array, oldest wall first."""
        return [self._culture.path(i) for i in range(self.n_tubes)]

    def get_tube_state(self) -> dict:
        """Per-tube ground truth."""
        c, n = self._culture, self.n_tubes
        S, state = c.S[:n], c.state[:n]
        tips, grains = c.tips(), c.grains()
        up = state == g.GROWING
        rate = np.where(up, S[:, g.RATE], 0.0)
        return {
            "tip_positions": tips.tolist(),
            "grain_positions": grains[:n].tolist(),
            "lengths_px": np.hypot(*(tips - grains[:n]).T).tolist(),
            "arc_lengths_px": np.where(c.cnt > 1, S[:, g.LEN] + S[:, g.RT], 0.0).tolist(),
            "tip_radii_px": S[:, g.RT].tolist(),
            "tip_calcium": np.where(up, S[:, g.CA], 0.0).tolist(),
            "headings_rad": S[:, g.HEAD].tolist(),
            "base_growth_rates_px": S[:, g.BASE].tolist(),
            "instantaneous_growth_rates_px": rate.tolist(),
            "oscillation_phases_rad": (S[:, g.THETA] % (2.0 * np.pi)).tolist(),
            "oscillation_period_steps": float(self._period),
            "oscillation_periods_steps": S[:, g.PERIOD].tolist(),
            "oscillation_amplitude": float(self._osc_amp),
            "growth_scale": self._growth_scale,
            "osc_scale": self._osc_scale,
            "drug_label": self._drug_label,
            "stalled_mask": (rate < 1e-3).tolist(),
            "tube_states": [self._STATE_NAMES[int(k)] for k in state],
            "callose_plugs_px": [c.plugs[i, :c.nplug[i], 0].tolist() for i in range(n)],
            "bystander_positions": grains[n:].tolist(),
            "n_growing": int(up.sum()),
            "n_dormant": int((state == g.DORMANT).sum()),
            "n_senescing": int((state == g.SENESCING).sum()),
            "total_germinations": int(c.germinations),
            "total_turnovers": int(c.turnovers),
            "total_bursts": int(c.bursts),
            "n_tubes": n,
            "t_sim": float(self._time),
        }

    def get_ground_truth(self) -> dict:
        return self.get_tube_state()
