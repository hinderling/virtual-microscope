"""CardioSim — a beating culture of iPSC-derived cardiomyocytes.

The dish holds a confluent but untidy layer: cardiomyocytes of every size and shape,
islands of flat stromal cells that conduct badly and only get pulled along, a few holes,
dead cells and fragments stuck on top.  It is made of three modules:

* ``tissue``      rest-state anatomy (cells, nuclei, organelles, plaques, dirt)
* ``physiology``  action potential, calcium and force per cell; the elastic sheet
* ``render``      optics and compositing

One mechanical and electrical state drives every channel:

* mode 0 phase contrast (brightfield, DIC and darkfield on a modular rig)
* mode 1 GCaMP6f: calcium transients, plus local calcium waves in a few leaky cells
* mode 2 connexin-43-mScarlet3: gap-junction plaques

``dt`` is in seconds and beating rates are true hertz: at ``normal_freq=1`` the culture
beats once per second of simulated time.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import (
    OpticalPathField,
    TransmittedOpticsEngine,
)

from . import physiology as phys
from . import render
from .tissue import CM, build_tissue

# Objective: PSF sigma (um), visibility of sarcomeres and of fine texture, defocus blur
# (um per um out of focus), radius of the phase halo (um)
_OPTICS = {
    10: (0.62, 0.00, 0.60, 0.10, 6.6),
    20: (0.34, 0.50, 0.95, 0.22, 4.4),
    40: (0.21, 1.00, 1.00, 0.40, 3.0),
    100: (0.12, 1.00, 1.00, 0.80, 2.0),
}

_PAD_UM = 14.0        # rest-state margin around a frame: more than the largest displacement
_SLACK_PX = 24        # extra margin, so that small stage moves reuse the painted view

_DRUGS = {            # beating rate, conduction, calcium amplitude, force, relaxation, leaky stores
    "isoproterenol": dict(freq_mult=1.50, Du_mult=1.10, amplitude_mult=1.15, ec_coupling=1.25, relax=1.35, leak=2.5),
    "blebbistatin": dict(freq_mult=1.00, Du_mult=1.00, amplitude_mult=1.00, ec_coupling=0.03, relax=1.0, leak=1.0),
    "verapamil": dict(freq_mult=0.68, Du_mult=0.70, amplitude_mult=0.62, ec_coupling=0.60, relax=1.0, leak=0.3),
    "lidocaine": dict(freq_mult=1.00, Du_mult=0.50, amplitude_mult=1.00, ec_coupling=0.95, relax=1.0, leak=1.0),
    "caffeine": dict(freq_mult=1.35, Du_mult=0.90, amplitude_mult=1.12, ec_coupling=1.10, relax=0.85, leak=5.0),
}


class _CameraPipeline(OpticalPipeline):
    """OpticalPipeline with single-precision shot + read noise (fast enough for live view)."""

    def _apply_noise(self, img: np.ndarray, exposure_ms: float = 50.0) -> np.ndarray:
        photons = self.noise_cfg.get("photon_scale", 0) * max(exposure_ms / 50.0, 0.1)
        read = float(self.noise_cfg.get("read_std", 0))
        if photons <= 0 and read <= 0:
            return img
        f = img.astype(np.float32)
        var = np.maximum(f, 0.0) * np.float32(1.0 / photons if photons > 0 else 0.0) + np.float32(read * read)
        z = self.rng.standard_normal(f.shape[:2], dtype=np.float32)
        z *= np.sqrt(var if var.ndim == 2 else var[:, :, 0])
        f += z if f.ndim == 2 else z[:, :, None]
        return np.clip(f, 0.0, 255.0).astype(np.uint8)


class _Condenser(TransmittedOpticsEngine):
    """Transmitted light of this microscope: physical phase contrast, imperfect Koehler
    illumination and dirt in the light path (fixed to the frame, not to the dish)."""

    halo_um = 2.6

    def __init__(self, seed: int = 0, **kw):
        super().__init__(seed=seed, **kw)
        rng = np.random.default_rng([seed, 5])
        # Dirt on the condenser and on the camera window: it belongs to the microscope,
        # so it keeps its place in the frame while the stage moves underneath.
        self._dust = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.006, 0.022), rng.uniform(0.02, 0.06))
                      for _ in range(9)]
        self._specks = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.004, 0.009), rng.uniform(0.08, 0.18))
                        for _ in range(5)]
        self._tilt = rng.normal(0.0, 0.035, 2)
        self._lamp: dict[tuple[int, int], np.ndarray] = {}

    def lamp(self, h: int, w: int) -> np.ndarray:
        """Relative illumination over the frame."""
        if (h, w) not in self._lamp:
            y, x = np.mgrid[:h, :w].astype(np.float32)
            y, x = y / h, x / w
            f = 1.0 + self._tilt[0] * (x - 0.5) * 2 + self._tilt[1] * (y - 0.5) * 2
            for cx, cy, r, a in self._dust:            # far out of focus: soft rings
                q = np.hypot(x - cx, y - cy) / r
                f *= 1.0 - a * np.exp(-((q - 0.75) / 0.42) ** 2) + 0.35 * a * np.exp(-(q / 0.4) ** 2)
            for cx, cy, r, a in self._specks:          # close to the sensor: small and dark
                f *= 1.0 - a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / r ** 2)
            self._lamp[(h, w)] = f.astype(np.float32)
        return self._lamp[(h, w)]

    def _render_core(self, opd_f, abs_f, scat_f, rgb_abs_f, *, modality, scale, defocus_um,
                     dic_angle_deg, bg_level):
        if modality == "phase":
            loss = 0.55 * abs_f if scat_f is None else np.minimum(0.55 * abs_f + 0.10 * scat_f, 0.8)
            img = render.phase_contrast(opd_f, loss, self.halo_um * scale, level=0.80 * bg_level)
            # The camera response rolls off above the working range
            over = np.maximum(img - 185.0, 0.0)
            img = np.minimum(img, 185.0) + 62.0 * (1.0 - np.exp(-over / 62.0))
        else:
            img = super()._render_core(opd_f, abs_f, scat_f, rgb_abs_f, modality=modality, scale=scale,
                                       defocus_um=defocus_um, dic_angle_deg=dic_angle_deg, bg_level=bg_level)
        lamp = self.lamp(*img.shape[:2])
        return img * (lamp if img.ndim == 2 else lamp[..., None])


class _RestView:
    """The relaxed layer around one frame, painted on the sensor's pixel lattice."""

    def __init__(self, sim: "CardioSim", mag: int, px: float, j0: int, i0: int, size: int):
        self.px, self.j0, self.i0, self.size = px, j0, i0, size
        self.x0, self.y0 = j0 * px, i0 * px
        t, shape = sim._tissue, (size, size)
        psf, band, fine, _, _ = _OPTICS[mag]
        self.lab = np.empty(shape, np.int32)
        dep, nuc = np.empty(shape, np.float32), np.empty(shape, np.float32)
        render.locate(0, size, self.x0, self.y0, px, t["label"], t["depth"], t["nuc"],
                      self.lab, dep, nuc)
        opd, dye = np.empty(shape, np.float32), np.empty(shape, np.float32)
        self.axial = np.empty(shape, np.float32)
        render.paint_layer(0, size, self.x0, self.y0, px, t["world"], band, fine, self.lab, dep, nuc,
                           sim._cell_table, *render.noise_tiles(), opd, dye, self.axial)
        s = max(0.5, psf / px)
        self.opd = cv2.GaussianBlur(opd, (0, 0), s)
        self.dye = dye
        # Unbound connexin and autofluorescence: a faint outline of every myocyte
        self.haze = cv2.GaussianBlur(dye * (0.55 + 0.75 * np.exp(-(dep / 0.55) ** 2)), (0, 0), max(0.6, 1.2 * s))
        self._focus_key = None
        self._soft = self.opd

    def focused(self, blur_px: float) -> np.ndarray:
        """Optical path as seen ``blur_px`` out of focus."""
        if blur_px < 0.35:
            return self.opd
        if self._focus_key != round(blur_px, 2):
            self._focus_key = round(blur_px, 2)
            self._soft = fast_blur(self.opd, blur_px)
        return self._soft


class CardioSim(SimBase):
    """Beating monolayer of human iPSC-derived cardiomyocytes."""

    continuous = True
    # The world is a torus, so wells and stage panning tile without seams or mirror planes
    wellplate_tiling: str | None = "toroidal"
    wellplate_step_dt: float = 0.05
    free_pan = True

    def __init__(
        self,
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 300,
        seed: int = 42,
        fixed_dt: float = 0.0,
        normal_freq: float = 1.0,
        arrhythmia_freq: float = 1.8,
        arrhythmia_fraction: float = 0.12,
        coupling_strength: float = 2.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,      # GCaMP6f
                ("mScarlet3(569/592)", "GREEN"): 2,   # connexin-43
            },
        )
        self._seed = int(seed)
        self.normal_freq = float(normal_freq)
        self.arrhythmia_freq = float(arrhythmia_freq)
        self.arrhythmia_fraction = float(arrhythmia_fraction)
        self.coupling_strength = float(coupling_strength)
        self._direct = True

        # ── Anatomy ──
        self._tissue = t = build_tissue(int(n_cells), float(grid_size), self._seed)
        cells = t["cells"]
        self.n_cells = n = cells["n_cells"]
        self.centers = np.column_stack([cells["cx"], cells["cy"]])
        self.cell_radius = np.sqrt(cells["area"] / np.pi)
        self._is_myocyte = cells["kind"] == CM
        rng = np.random.default_rng([self._seed, 7302])
        self._cell_table = np.column_stack([
            cells["kind"], cells["cx"], cells["cy"], np.cos(cells["theta"]), np.sin(cells["theta"]),
            cells["thickness"], cells["fibrils"], cells["sarcomere"], cells["expression"],
            rng.uniform(0.0, 40.0, n)]).astype(np.float64)
        self._make_wander(rng)

        # ── Physiology ──
        self._sheet = phys.ElasticSheet(t)
        self._ptr, self._nbr, self._g = phys.neighbour_lists(*t["contacts"], n)
        size = np.clip(np.sqrt(cells["area"] / cells["area"].mean()), 0.6, 1.8)
        self._par = np.column_stack([
            cells["kind"], size, 0.25 * np.exp(rng.normal(0.0, 0.18, n)),
            13.0 * np.exp(rng.normal(0.0, 0.15, n)), np.exp(rng.normal(0.0, 0.12, n))]).astype(np.float64)
        self._choose_impulse_sources(rng)
        self._jitter = np.clip(rng.standard_normal(4096), -2.5, 2.5)
        # Cells whose calcium stores leak: they show local waves between beats, always
        # starting from the same weak spot
        self._leaky = rng.choice(np.flatnonzero(self._is_myocyte),
                                 max(1, int(0.13 * self._is_myocyte.sum())), replace=False)
        self._leak_site = rng.uniform(-0.8, 0.8, len(self._leaky)) * self.cell_radius[self._leaky]
        self._leak_draws = rng.exponential(1.0, (len(self._leaky), 256))
        self._leak_sizes = rng.uniform(0.0, 1.0, (len(self._leaky), 256))
        self._leak_rate = 0.22 * np.exp(rng.normal(0.0, 0.5, len(self._leaky)))

        # ── Pharmacology ──
        self._drug_profiles = _DRUGS
        self._drug_onset_rate, self._drug_washout_rate = 0.06, 0.05
        self._base_Du = 1.0
        self._base_pacemaker_period = 1.0 / max(0.05, self.normal_freq)
        self._base_ectopic_period = 1.0 / max(0.05, self.arrhythmia_freq)
        self._version = 0
        self._reset_state()

        # ── Optics ──
        self._views: OrderedDict[tuple, _RestView] = OrderedDict()
        self._solution_key: tuple | None = None
        self._maps_cache: tuple | None = None
        self._ones = np.ones(max(len(s[0]) for s in self._all_sprites()), np.float32)
        self._transmitted_engine = _Condenser(seed=self._seed + 900)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 146.0
        self._sample_fluorophores = [
            SampleFluorophore("gcamp", 1, "GCaMP6f"),
            SampleFluorophore("cx43", 2, "mScarlet3"),
        ]
        noise = {0: (16.0, 1.4), 1: (7.0, 1.7), 2: (8.0, 1.5)}
        self._pipeline = {
            m: _CameraPipeline(psf_sigma=0.0, noise={"photon_scale": p, "read_std": r},
                               vignette=0.10, rng_seed=self._seed + 300 + m)
            for m, (p, r) in noise.items()
        }

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _all_sprites(self):
        o = self._tissue["organelles"]
        return [o["mito"], o["stroma"], o["fat"], o["nucleoli"], self._tissue["plaques"],
                self._tissue["vesicles"], self._tissue["dirt"]]

    def _make_wander(self, rng):
        """Phases and angular frequencies of the confined random walk of every small object."""
        def table(m):
            w = np.empty((m, 8), np.float32)
            w[:, :4] = rng.uniform(0.0, 2.0 * np.pi, (m, 4))
            w[:, [4, 6]] = rng.uniform(1.6, 5.0, (m, 2))
            w[:, [5, 7]] = rng.uniform(0.12, 0.6, (m, 2))
            return w

        self._wander = {}
        names = ("mito", "stroma", "fat", "nucleoli", "plaques", "vesicles", "dirt")
        for name, s in zip(names, self._all_sprites()):
            if name in ("nucleoli", "dirt"):         # parts of one body move together
                self._wander[name] = table(int(s[1].max()) + 1)[s[1]]
            else:
                self._wander[name] = table(len(s[0]))

    def _nearest_myocytes(self, x, y, k):
        cm = np.flatnonzero(self._is_myocyte)
        w = self.width
        d = np.hypot((self.centers[cm, 0] - x + w / 2) % w - w / 2,
                     (self.centers[cm, 1] - y + w / 2) % w - w / 2)
        return cm[np.argsort(d)[:k]]

    def _choose_impulse_sources(self, rng):
        """Primary pacemaker and (optional) ectopic focus, a good half field apart."""
        w = self.width
        x, y = rng.uniform(0.16, 0.34, 2) * w
        if rng.random() < 0.5:
            x = w - x
        ex, ey = (x + rng.uniform(0.42, 0.58) * w) % w, (y + rng.uniform(0.42, 0.58) * w) % w
        self._pacemaker_cells = self._nearest_myocytes(x, y, 5)
        n_arr = int(round(self.n_cells * self.arrhythmia_fraction)) if self.arrhythmia_fraction > 0 else 0
        self._ectopic_active = n_arr > 0
        zone = self._nearest_myocytes(ex, ey, max(1, n_arr))
        self._is_arrhythmic = np.zeros(self.n_cells, dtype=bool)
        if self._ectopic_active:
            self._is_arrhythmic[zone] = True
        self._ectopic_cells = zone[: max(1, min(len(zone), 5))]
        self._pacemaker_position = (float(x), float(y))
        self._ectopic_position = (float(ex), float(ey))

    def _reset_state(self):
        n = self.n_cells
        self._state = np.zeros((n, 7), np.float64)
        self._state[:, phys.STORE] = 1.0
        self._clock = np.zeros(phys.N_CLOCK, np.float64)
        self._clock[phys.PM_PHASE] = 0.8
        self._clock[phys.EC_QUIET] = 4.5
        self._clock[phys.LT_PHASE] = 1.0
        self._light = np.zeros(n, np.float64)
        self._leak_next = 0.25 + self._leak_draws[:, 0]
        self._leak_count = np.ones(len(self._leaky), np.int64)
        self._leak_hazard = np.zeros(len(self._leaky))
        self._waves: list[tuple[int, float, float, float]] = []   # cell, site, start time, size
        self._time = 0.0
        self._snap_count = 0
        self._warmth = None                 # the medium follows the stage-top heater slowly
        self._vitality = 1.0                # goes to 0 while the fixative acts
        self._perfusion_fixed = False
        self._last_perfusion_label = None
        self._drug_active, self._drug_name = False, None
        self._drug_effect, self._drug_washing_out = 0.0, False
        self._set_drug_multipliers()
        self._version += 1
        self._solution_key = None
        self._maps_cache = None

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def _temp_rate_factor(self) -> float:
        """Rate multiplier at the set temperature (Q10 = 2 around 37 °C)."""
        return self._temp_q10_factor(
            q10=2.0, t_ref=37.0, cold_cutoff=15.0, cold_floor=0.05,
            heat_cutoff=42.0, heat_slope=0.3, heat_floor=0.1,
        )

    def _relax_to(self, dt):
        """Warm-up / cool-down of the medium and penetration of the fixative.

        Returns the biological time that passes during ``dt``.
        """
        goal = math.log(self._temp_rate_factor())
        if self._warmth is None:
            self._warmth = goal
        start = self._warmth
        self._warmth = goal + (self._warmth - goal) * math.exp(-dt / 2.5)
        rate = math.exp(0.5 * (start + self._warmth))
        if self._perfusion_fixed:
            alive = self._vitality
            self._vitality = max(0.0, alive - dt / 1.2)
            rate *= 0.5 * (alive + self._vitality)
        else:
            self._vitality = min(1.0, self._vitality + dt / 1.2)
        return dt * rate

    def step(self, dt: float = 1.0):
        """Advance the culture by ``dt`` seconds."""
        self._sync_perfusion_device()
        dt = max(0.0, float(dt))
        self._accumulate_z_drift(dt)
        left = dt
        while True:                         # slow controls are updated at least every 50 ms
            h = min(left, 0.05)
            self._update_drug_effect(h)
            self._advance_cells(self._relax_to(h))
            left -= h
            if left <= 1e-9:
                break

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics (the stage-top incubator keeps running between snaps)."""
        self.step(dt)

    _FRAME_DT = 0.04        # s of culture time per snap when nothing else drives the clock

    def _auto_step_tick(self):
        """Without the live engine, snapping in a loop plays the beat at ~25 frames per beat."""
        if self.auto_step and self._snap_count > 0 and self._snap_count % self.snaps_per_step == 0:
            self.step(float(self.fixed_dt) if self.fixed_dt else self._FRAME_DT)

    def _advance_cells(self, span: float):
        phys.advance(
            self._state, self._par, self._ptr, self._nbr, self._g,
            self._pacemaker_cells, self._ectopic_cells, self._light, self._clock, self._jitter,
            float(span), 0.13 * self.coupling_strength * self.Du,
            1.0 / self._pacemaker_period, 1.0 / self._ectopic_period, 1.7,
            bool(self._ectopic_active), float(self._ec_coupling), float(self._relax_mult),
        )
        if span <= 0.0:
            return
        self._time += span
        self._leak(span)
        self._version += 1

    def _leak(self, span: float):
        """Start local calcium waves; exact event times, independent of the step size."""
        rate = self._leak_rate * self._leak_mult
        self._leak_hazard += rate * span
        for k in np.flatnonzero(self._leak_hazard >= self._leak_next):
            late = (self._leak_hazard[k] - self._leak_next[k]) / rate[k]
            q = self._leak_count[k] % self._leak_draws.shape[1]
            self._waves.append((int(self._leaky[k]), float(self._leak_site[k]), self._time - late,
                                float(self._leak_sizes[k, q])))
            self._leak_hazard[k] -= self._leak_next[k]
            self._leak_next[k] = 0.25 + self._leak_draws[k, q]
            self._leak_count[k] += 1
        self._waves = [w for w in self._waves if self._time - w[2] < 2.2]

    # ------------------------------------------------------------------
    # Pharmacology
    # ------------------------------------------------------------------

    def _sync_perfusion_device(self):
        """Couple the Perfusion state device to drugs, wash-out and fixation."""
        perf = self.state_devices.get("Perfusion")
        if not perf:
            return
        label = perf.get("label", perf.get("Label", ""))
        if label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label
        self._perfusion_fixed = label == "Fix"
        if label == "Drug":
            if self._drug_name != "isoproterenol" or self._drug_washing_out:
                self.apply_drug("isoproterenol", onset_rate=0.12)
        elif label == "Drug_B":
            if self._drug_name != "blebbistatin" or self._drug_washing_out:
                self.apply_drug("blebbistatin", onset_rate=0.12)
        elif label in ("Wash", "Off") and self._drug_active:
            self.remove_drug(washout_rate=0.10 if label == "Wash" else 0.07)

    def apply_drug(self, drug_name: str, onset_rate: float = 0.06):
        """Wash in a drug; ``onset_rate`` is the fraction of the full effect per second."""
        key = drug_name.lower().replace("-", "_").replace(" ", "_")
        if key not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {drug_name}. Available: {list(self._drug_profiles.keys())}")
        # A drug that is still washing out keeps the level it has; another one starts from zero
        self._drug_effect = self._drug_effect if key == self._drug_name else 0.0
        self._drug_active, self._drug_name = True, key
        self._drug_onset_rate = float(onset_rate)
        self._drug_washing_out = False

    def remove_drug(self, washout_rate: float = 0.05):
        """Begin wash-out back to baseline."""
        if self._drug_active:
            self._drug_washing_out = True
            self._drug_washout_rate = float(washout_rate)

    def _update_drug_effect(self, dt: float = 1.0):
        if not self._drug_active:
            return
        if self._drug_washing_out:
            self._drug_effect = max(0.0, self._drug_effect - self._drug_washout_rate * dt)
            if self._drug_effect <= 0.001:
                self._drug_active, self._drug_name = False, None
                self._drug_effect, self._drug_washing_out = 0.0, False
        else:
            self._drug_effect = min(1.0, self._drug_effect + self._drug_onset_rate * dt)
        self._set_drug_multipliers()

    def _set_drug_multipliers(self):
        p = self._drug_profiles[self._drug_name] if self._drug_active else {}
        e = self._drug_effect

        def mult(key):
            return 1.0 + e * (p.get(key, 1.0) - 1.0)

        self._pacemaker_period = self._base_pacemaker_period / mult("freq_mult")
        self._ectopic_period = self._base_ectopic_period / mult("freq_mult")
        self.Du = self._base_Du * mult("Du_mult")
        self._drug_amplitude_mult = mult("amplitude_mult")
        self._ec_coupling = mult("ec_coupling")
        self._relax_mult = mult("relax")
        self._leak_mult = mult("leak")

    # ------------------------------------------------------------------
    # Optical pacing
    # ------------------------------------------------------------------

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Light on channelrhodopsin: every well-lit myocyte becomes a pacemaker."""
        if mask is None or not np.any(mask):
            self._light[:] = 0.0
            return
        vb = self._viewport_bounds(clamp=False)
        lab = self._sheet._lab                      # cell map on a coarse grid
        m = lab.shape[0]
        c = (np.arange(m) + 0.5) * self.width / m
        mh, mw = mask.shape[:2]
        jx = np.floor(((c - vb.x0) % self.width) / vb.fov_world * mw).astype(int)
        iy = np.floor(((c - vb.y0) % self.height) / vb.fov_world * mh).astype(int)
        lit = np.zeros(lab.shape, bool)
        mask = np.asarray(mask, bool)
        ok_y, ok_x = iy < mh, jx < mw
        lit[np.ix_(ok_y, ok_x)] = mask[np.ix_(iy[ok_y], jx[ok_x])]
        if not lit.any():                           # spot smaller than one grid cell
            ys, xs = np.nonzero(mask)
            x = (vb.x0 + (xs.mean() + 0.5) / mw * vb.fov_world) % self.width
            y = (vb.y0 + (ys.mean() + 0.5) / mh * vb.fov_world) % self.height
            lit[int(y / self.height * m) % m, int(x / self.width * m) % m] = True
        total = np.bincount(lab.ravel(), minlength=self.n_cells + 1)[1:]
        hit = np.bincount(lab[lit], minlength=self.n_cells + 1)[1:]
        frac = hit / np.maximum(total, 1)
        self._light = np.where((frac > 0.12) | ((hit == hit.max()) & (hit > 0)),
                               np.clip(1.6 * frac, 0.4, 1.0), 0.0)
        self._light[~self._is_myocyte] = 0.0

    # ------------------------------------------------------------------
    # View preparation
    # ------------------------------------------------------------------

    def _frame(self):
        """Objective, frame origin (um), pixel size (um) and signed defocus (um)."""
        vb = self._viewport_bounds(clamp=False)
        mag = self.current_objectiv if self.current_objectiv in _OPTICS else 10
        return mag, vb.x0, vb.y0, 1.0 / vb.scale, float(self.focal_plane - self.tissue_z)

    def _rest_view(self, mag, x0, y0, px) -> _RestView:
        """Painted relaxed layer covering the frame plus the largest displacement."""
        need = int(math.ceil(_PAD_UM / px)) + 1
        out = max(self.viewport_width, self.viewport_height)
        j, i = math.floor(x0 / px), math.floor(y0 / px)
        for key in reversed(self._views):
            v = self._views[key]
            if key[0] == mag and v.px == px and v.j0 <= j - need and v.i0 <= i - need \
                    and v.j0 + v.size >= j + out + need + 1 and v.i0 + v.size >= i + out + need + 1:
                self._views.move_to_end(key)
                return v
        pad = need + _SLACK_PX
        v = _RestView(self, mag, px, j - pad, i - pad, out + 2 * pad + 1)
        self._views[(mag, j, i)] = v
        while len(self._views) > 4:
            self._views.popitem(last=False)
        return v

    def _solve_sheet(self):
        """Displacement of the layer and of the loosely attached dirt for the current state."""
        if self._solution_key != self._version:
            self._lag_u = self._sheet.solve(self._state[:, phys.LAG])
            self._u = self._sheet.solve(self._state[:, phys.FORCE])
            self._solution_key = self._version
        return self._u, self._lag_u

    def _displacement_maps(self, x0, y0, px, view):
        """``cv2.remap`` maps from frame pixels into ``view``, and the local thickening."""
        key = (self._version, x0, y0, px, view.j0, view.i0)
        if self._maps_cache is None or self._maps_cache[0] != key:
            (ux, uy, div), _ = self._solve_sheet()
            step, h, w = 8, self.viewport_height, self.viewport_width
            nh, nw = h // step + 2, w // step + 2
            mx, my, md = (np.empty((nh, nw), np.float32) for _ in range(3))
            render.coarse_maps(x0, y0, px, step, float(self.width), ux, uy, div, mx, my, md)
            maps = render.refine_maps(mx, my, md, step, h, w, x0 / px - view.j0, y0 / px - view.i0, 1.0 / px)
            self._maps_cache = (key, maps)
        return self._maps_cache[1]

    def _splat(self, name, sprites, out, x0, y0, px, mag, dz, *, amount=1.0, jiggle=1.0,
               loose=False, blur=1.0):
        psf, _, _, dof, _ = _OPTICS[mag]
        u, lag = self._solve_sheet()
        ux, uy = (lag if loose else u)[:2]
        gain = self._ones[: len(sprites)] if amount == 1.0 else np.full(len(sprites), amount, np.float32)
        render.splat(sprites, self._wander[name], gain, float(self._time), x0, y0, px, float(self.width),
                     ux, uy, psf, dz, dof * blur, jiggle, render._EXP, out)

    # ------------------------------------------------------------------
    # Channels
    # ------------------------------------------------------------------

    def _optical_path(self):
        """Optical path (rad) over the frame; organelles and dirt included."""
        mag, x0, y0, px, dz = self._frame()
        view = self._rest_view(mag, x0, y0, px)
        mx, my, thick = self._displacement_maps(x0, y0, px, view)
        rest = view.focused(_OPTICS[mag][3] * abs(dz) / px)
        opd = cv2.remap(rest, mx, my, cv2.INTER_LINEAR)
        opd *= thick                     # volume is conserved: what shortens gets thicker
        o = self._tissue["organelles"]
        self._splat("mito", o["mito"][0], opd, x0, y0, px, mag, dz)
        self._splat("stroma", o["stroma"][0], opd, x0, y0, px, mag, dz, jiggle=1.5)
        self._splat("fat", o["fat"][0], opd, x0, y0, px, mag, dz)
        self._splat("nucleoli", o["nucleoli"][0], opd, x0, y0, px, mag, dz, jiggle=0.7)
        self._splat("dirt", self._tissue["dirt"][0], opd, x0, y0, px, mag, dz,
                    loose=True, jiggle=0.8, blur=0.5)
        # Optical path of a cell relative to the medium: a few tenths of a radian.
        # Far below that the phase plate shows nothing; far above, thick objects
        # swing back to bright (the familiar reversal inside dead cells).
        opd *= np.float32(0.38)
        return opd, mag, px

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Optical path, absorption and scatter of the frame for the shared condenser optics."""
        opd, mag, px = self._optical_path()
        self._transmitted_engine.halo_um = _OPTICS[mag][4]
        np.maximum(opd, 0.0, out=opd)
        # Dense bodies (dead cells, debris) swallow and scatter light, but only so much
        dense = np.clip(opd - 0.45, 0.0, 0.6)
        return OpticalPathField(opd=opd, absorb=0.15 * dense, scatter=1.0 * dense, scale=1.0 / px)

    def _effective_modular_defocus_um(self) -> float:
        # Defocus is already part of the fields; a small remainder keeps brightfield contrast,
        # which vanishes for unstained cells in perfect focus.
        return float(np.clip(0.8 + 0.5 * (self.focal_plane - self.tissue_z), -2.5, 2.5))

    def _modular_spectral_postprocess(self, img, exposure, intensity):
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return img

    def _render_bf(self) -> np.ndarray:
        f = self._render_transmitted_fields()
        img = self._transmitted_engine._render_core(
            f.opd, f.absorb, f.scatter, None, modality="phase", scale=f.scale, defocus_um=0.0,
            dic_angle_deg=45.0, bg_level=self._transmitted_bg_level)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _cell_brightness(self) -> np.ndarray:
        """GCaMP signal per cell relative to its dye load: resting level plus transient."""
        ca = np.clip(self._state[:, phys.CA] * self._drug_amplitude_mult, 0.0, 1.6)
        bright = 0.15 + 1.0 * ca ** 1.25 / (0.32 + ca ** 1.25)
        return np.where(self._is_myocyte, bright, 0.33)

    def _gcamp_photons(self) -> np.ndarray:
        """Mode 1 before the camera."""
        mag, x0, y0, px, dz = self._frame()
        view = self._rest_view(mag, x0, y0, px)
        mx, my, thick = self._displacement_maps(x0, y0, px, view)
        lut = np.concatenate([[0.0], self._cell_brightness()]).astype(np.float32)
        glow = np.empty(view.lab.shape, np.float32)
        render.spread_value(view.lab, lut, glow)
        # Calcium diffuses through the junctions, so the step from cell to cell is
        # smooth over a few micrometres instead of a stained-glass edge
        cv2.GaussianBlur(glow, (0, 0), max(0.6, 1.8 / px), dst=glow)
        glow *= view.dye
        if self._waves:
            w = np.array([(c + 1, a, self._time - t0, size, self._state[c, phys.CA])
                          for c, a, t0, size in self._waves if self._time >= t0],
                         np.float64).reshape(-1, 5)
            idx = w[:, 0].astype(int) - 1
            reach = 2.2 * self.cell_radius[idx] + 12.0
            render.local_waves(view.lab, view.dye, view.axial, w, self.centers[idx, 0],
                               self.centers[idx, 1], reach, view.x0, view.y0, px,
                               float(self.width), glow)
        psf, _, _, dof, _ = _OPTICS[mag]
        # Mitochondria and lipid droplets keep the dye out of their volume
        self._splat("mito", self._tissue["organelles"]["mito"][0], glow, view.x0, view.y0, px, mag, dz,
                    amount=-0.085, jiggle=0.0)
        self._splat("fat", self._tissue["organelles"]["fat"][0], glow, view.x0, view.y0, px, mag, dz,
                    amount=-0.5, jiggle=0.0)
        np.maximum(glow, 0.0, out=glow)
        sig = cv2.remap(glow, mx, my, cv2.INTER_LINEAR)
        sig *= thick
        sig = fast_blur(sig, math.hypot(max(0.6, 1.15 * psf / px), dof * abs(dz) / px))
        self._splat("dirt", self._tissue["dirt"][0], sig, x0, y0, px, mag, dz, amount=0.16,
                    loose=True, jiggle=0.8, blur=0.8)
        # Widefield: light from above and below the focal plane washes over the frame
        sig = 0.84 * sig + 0.20 * fast_blur(sig, 9.0 / px)
        return 205.0 * sig / (1.0 + 0.30 * sig)

    def _cx43_photons(self) -> np.ndarray:
        """Mode 2 before the camera."""
        mag, x0, y0, px, dz = self._frame()
        view = self._rest_view(mag, x0, y0, px)
        mx, my, _ = self._displacement_maps(x0, y0, px, view)
        sig = 0.075 * cv2.remap(view.haze, mx, my, cv2.INTER_LINEAR)
        t = self._tissue
        self._splat("plaques", t["plaques"][0], sig, x0, y0, px, mag, dz, jiggle=0.25)
        self._splat("vesicles", t["vesicles"][0], sig, x0, y0, px, mag, dz, jiggle=3.0)
        self._splat("dirt", t["dirt"][0], sig, x0, y0, px, mag, dz, amount=0.05, loose=True,
                    jiggle=0.8, blur=0.8)
        np.maximum(sig, 0.0, out=sig)
        sig += 0.22 * fast_blur(sig, 6.0 / px)
        return 235.0 * sig / (1.0 + 0.35 * sig)

    _FLOOR = 4.2            # camera offset

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Photon field without offset and noise (spectral mixing on a modular rig)."""
        if mode_id == 1:
            return self._gcamp_photons()
        if mode_id == 2:
            return self._cx43_photons()
        return super()._render_raw_fluo_channel(mode_id)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (int(self._version),)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        self._direct = mode not in self._extra_channels
        if not self._direct:
            return self._extra_channels[mode]["image"]
        if mode in (1, 2):
            photons = self._gcamp_photons() if mode == 1 else self._cx43_photons()
            return np.clip(photons + self._FLOOR, 0.0, 255.0).astype(np.uint8)
        return self._render_bf()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full if self._direct else super()._crop_fov(full)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Defocus of the specimen is already part of every rendered channel."""
        return img if self._direct else super()._apply_defocus(img)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Linear exposure: ``exposure / 50 ms * intensity``."""
        scale = max(0.0, float(exposure) / 50.0 * float(intensity))
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def reset(self, seed: int = None):
        """Back to a resting culture; the dish itself (cells, dirt) stays the same."""
        super().reset(seed)
        self._reset_state()

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------

    @property
    def theta(self) -> np.ndarray:
        """Beat phase proxy per cell (rad)."""
        return self._cell_intensities * 2.0 * math.pi

    @property
    def omega(self) -> np.ndarray:
        """Angular beating frequency of the source each cell belongs to (rad/s)."""
        w = np.full(self.n_cells, 2.0 * math.pi * self.get_pacemaker_freq())
        w[self._is_arrhythmic] = 2.0 * math.pi * self.get_ectopic_freq()
        return w

    @property
    def _cell_intensities(self) -> np.ndarray:
        """Cytosolic calcium per cell, 0 (rest) to ~1 (peak); ~0 in stromal cells."""
        return np.clip(self._state[:, phys.CA] * self._drug_amplitude_mult, 0.0, 1.2)

    def _group(self, group: str) -> np.ndarray:
        if group == "normal":
            return self._is_myocyte & ~self._is_arrhythmic
        if group == "arrhythmic":
            return self._is_arrhythmic
        return self._is_myocyte

    def get_label_image(self) -> np.ndarray:
        """Cell labels (0 = cell-free, 1..n) of the current frame, contraction included."""
        mag, x0, y0, px, _ = self._frame()
        view = self._rest_view(mag, x0, y0, px)
        mx, my, _ = self._displacement_maps(x0, y0, px, view)
        return cv2.remap(view.lab.astype(np.float32), mx, my, cv2.INTER_NEAREST).astype(np.int32)

    def get_cell_types(self) -> np.ndarray:
        """``'cardiomyocyte'`` or ``'stromal'`` per cell (index = label - 1)."""
        return np.where(self._is_myocyte, "cardiomyocyte", "stromal")

    def get_mean_calcium(self, group: str = "all") -> float:
        idx = self._group(group)
        return round(float(self._cell_intensities[idx].mean()), 4) if idx.any() else 0.0

    def get_active_fraction(self, threshold: float = 0.3) -> float:
        """Fraction of the cardiomyocytes that are in a calcium transient."""
        return round(float((self._cell_intensities[self._is_myocyte] > threshold).mean()), 4)

    def get_pacemaker_freq(self) -> float:
        return round(1.0 / max(0.01, self._pacemaker_period), 3)

    def get_ectopic_freq(self) -> float:
        return round(1.0 / max(0.01, self._ectopic_period), 3)

    def get_order_parameter(self) -> float:
        return self.get_group_order("all")

    def get_group_order(self, group: str = "all") -> float:
        idx = self._group(group)
        if not idx.any():
            return 1.0
        return round(float(abs(np.exp(1j * self.theta[idx]).mean())), 4)

    def get_mean_frequency(self, group: str = "all") -> float:
        return self.get_ectopic_freq() if group == "arrhythmic" else self.get_pacemaker_freq()

    def get_displacement_stats(self) -> tuple[float, float]:
        """Mean and maximum displacement of the layer (um)."""
        ux, uy = self._solve_sheet()[0][:2]
        mag = np.hypot(ux, uy)
        return float(mag.mean()), float(mag.max())

    def get_mean_sarcomere_length(self) -> float:
        """Current mean sarcomere length (um) over the contractile part of the layer."""
        self._solve_sheet()
        base = float(self._tissue["cells"]["sarcomere"][self._is_myocyte].mean())
        return round(base * (1.0 + self._sheet.fibre_strain()), 4)

    def get_ground_truth(self) -> dict:
        mean_disp, max_disp = self.get_displacement_stats()
        c = self._clock
        fires = c[phys.N_PM] + c[phys.N_EC] + c[phys.N_LT]
        gt = {
            "n_cells": self.n_cells,
            "n_cardiomyocytes": int(self._is_myocyte.sum()),
            "order_parameter": self.get_order_parameter(),
            "normal_R": self.get_group_order("normal"),
            "arrhythmic_R": self.get_group_order("arrhythmic"),
            "normal_freq": self.get_pacemaker_freq(),
            "arrhythmic_freq": self.get_ectopic_freq(),
            "pacemaker_freq": self.get_pacemaker_freq(),
            "ectopic_freq": self.get_ectopic_freq(),
            "ectopic_active": self._ectopic_active,
            "n_arrhythmic": int(self._is_arrhythmic.sum()),
            "mean_calcium": self.get_mean_calcium(),
            "active_fraction": self.get_active_fraction(),
            "mean_active_tension": round(float(self._state[self._is_myocyte, phys.FORCE].mean()), 4),
            "mean_displacement_um": round(mean_disp, 4),
            "max_displacement_um": round(max_disp, 4),
            "mean_sarcomere_length_um": self.get_mean_sarcomere_length(),
            "ec_coupling": round(float(self._ec_coupling), 3),
            "slm_active": bool(self._light.any()),
            "slm_capture_fraction": round(float(c[phys.N_LT] / fires), 3) if fires else 0.0,
            "pacemaker_position_um": self._pacemaker_position,
            "ectopic_position_um": self._ectopic_position,
            "time": round(self._time, 2),
            "conduction_Du": round(self.Du, 2),
        }
        if self._drug_active:
            gt["drug"] = {
                "name": self._drug_name,
                "effect_level": round(self._drug_effect, 3),
                "washing_out": self._drug_washing_out,
                "effective_pacemaker_freq": self.get_pacemaker_freq(),
                "effective_Du": round(self.Du, 2),
                "effective_ec_coupling": round(float(self._ec_coupling), 3),
            }
        return gt
