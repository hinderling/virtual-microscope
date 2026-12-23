"""DictyosteliumSim — social amoebae aggregating under the microscope.

Starving amoebae relay pulses of cAMP, crawl up the waves, join into streams,
pile up in rotating mounds and leave the field as slugs, while new amoebae wander
in.  :mod:`amoebae` holds the cell mechanics and signalling, :mod:`population`
the group-level behaviour and :mod:`render` the optics; this class connects them
to the microscope (channels, stage, focus, SLM, temperature, reset).

Channels:
  - mode 0: dark-field — cell edges, vesicles and piled-up cells scatter light
  - mode 1: GFP — Lifeact-GFP: actin-rich pseudopods and cortex, dim cytosol
  - mode 2: cAMP reporter — cytosolic sensor that lights up when a wave passes
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from virtual_microscope.backends.dictyostelium import amoebae as am
from virtual_microscope.backends.dictyostelium.population import Population
from virtual_microscope.backends.dictyostelium.render import DictyosteliumRenderer, digitise
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore


class DictyosteliumSim(SimBase):
    """Aggregating field of *Dictyostelium discoideum* amoebae."""

    continuous = True
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.5

    STATE_VEGETATIVE = 0   # wandering alone
    STATE_STREAMING = 1    # polarised, chemotaxing, joining streams
    STATE_AGGREGATED = 2   # part of a mound or slug

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 1700,
        n_pacemakers: int = 3,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        relay_radius: float = 40.0,     # reach of the cAMP relay between cells (µm)
        relay_refractory: float = 8.0,  # recovery after a pulse (sim-s)
        pulse_period: float = 10,       # sim-s between pacemaker pulses
        cell_speed: float = 3.4,        # crawling speed during a wave (µm/sim-s)
        camp_diffusion: float = 300.0,   # µm²/sim-s
        camp_decay: float = 0.75,       # 1/sim-s
        camp_reporter_gain: float = 1.0,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=2,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )
        self._seed = seed
        self.n_cells = int(n_cells)
        self._n_pacemakers = int(n_pacemakers)
        self.auto_step_dt = 1.0
        self._current_intensity = 1.0
        self._camp_reporter_gain = float(camp_reporter_gain)
        self._pulse_periods = self._resolve_pulse_periods(pulse_period, self._n_pacemakers)
        self._population_kw = dict(
            relay_radius=float(relay_radius), refractory=float(relay_refractory),
            diffusion=float(camp_diffusion), decay=float(camp_decay), speed=float(cell_speed),
        )
        self._well_boundary = None

        self._default_transmitted_modality = "darkfield"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("lifeact_gfp", 1, "eGFP", relative_brightness=1.10),
            SampleFluorophore("camp", 2, "mScarlet3", relative_brightness=1.05),
        ]
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.35, rng_seed=seed),
            1: OpticalPipeline(psf_sigma=0.45, rng_seed=seed + 1),
            2: OpticalPipeline(psf_sigma=0.45, rng_seed=seed + 2),
        }
        self._temperature = 22.0
        # The realtime engine steps in its own thread, the Reset device does not
        # wait for it: a new sample must never be mixed with a step of the old one.
        self._sample_lock = threading.RLock()
        self._sample_id = 0
        self._sow(seed)

    # ── Sample preparation ───────────────────────────────────────────────────

    def _sow(self, seed: int) -> None:
        """Fresh lawn of amoebae on a fresh piece of agar."""
        self.rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(seed + 7777)
        self.population = Population(
            world=self.width, n=self.n_cells, n_pacemakers=self._n_pacemakers,
            periods=self._pulse_periods, rng=self.rng, **self._population_kw,
        )
        if self._well_boundary is not None:
            self.population.set_boundary(self._well_boundary)
        self._draw_expression(np.arange(self.n_cells), first=True)
        self._known_tracks = self.population.track.copy()
        # membrane shreds and slime that crawling cells leave on the agar
        self._trail = np.zeros((self.height, self.width), np.float32)
        self._trail_due = 0.0
        self._trail_view = None
        self._slm_mask = None
        self._slm_light = None
        self._rate = self._temp_rate_factor()
        self._step_count = 0
        self._time = 0.0
        self._snap_count = 0
        if hasattr(self, "_renderer"):
            self._renderer.reset(seed)
        else:
            self._renderer = DictyosteliumRenderer(seed, self.width)

    def _draw_expression(self, idx: np.ndarray, first: bool = False) -> None:
        """Transformants never express evenly; some cells have lost the plasmid."""
        r = np.random.default_rng(self._seed + 4242 + (0 if first else int(self.population.track.max())))
        if first:
            self._expr_gfp = np.zeros(self.n_cells)
            self._expr_camp = np.zeros(self.n_cells)
        m = len(idx)
        gfp = np.clip(r.lognormal(0.0, 0.42, m), 0.35, 2.3)
        self._expr_gfp[idx] = np.where(r.random(m) < 0.82, gfp, 0.05 * gfp)
        self._expr_camp[idx] = np.clip(r.lognormal(0.0, 0.30, m), 0.45, 1.9) * self._camp_reporter_gain

    def reset_sample(self, seed: int | None = None) -> None:
        """Reset device: new lawn, new pacemakers, no cAMP."""
        if seed is None:
            self._reset_count = getattr(self, "_reset_count", 0) + 1
            seed = self._seed + self._reset_count * 9973
        with self._sample_lock:
            self._sow(seed)
            self._sample_id += 1

    def set_well_boundary(self, boundary) -> None:
        """Confine the amoebae to a physical well."""
        with self._sample_lock:
            self._well_boundary = boundary
            self.population.set_boundary(boundary)

    # ── Per-cell state in the terms of the public interface ──────────────────

    @property
    def _cell_x(self) -> np.ndarray:
        return self.population.C[:, am.C_CX]

    @property
    def _cell_y(self) -> np.ndarray:
        return self.population.C[:, am.C_CY]

    @property
    def _camp(self) -> np.ndarray:
        """Extracellular cAMP on the simulation grid."""
        return self.population.camp

    @property
    def _pacemaker_indices(self) -> np.ndarray:
        return self.population.pacemakers

    @property
    def _cell_state(self) -> np.ndarray:
        C = self.population.C
        state = np.full(self.n_cells, self.STATE_VEGETATIVE, dtype=np.int32)
        trust = np.hypot(C[:, am.C_GX], C[:, am.C_GY])
        state[(C[:, am.C_DEV] > 0.45) & (trust > 0.15)] = self.STATE_STREAMING
        state[C[:, am.C_AGG] > 0.5] = self.STATE_AGGREGATED
        return state

    # ── Pacemakers ───────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_pulse_periods(value, n: int) -> np.ndarray:
        """Coerce pulse_period (scalar or one value per pacemaker) to an array."""
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
        if arr.size == 1:
            arr = np.full(n, float(arr.item()))
        elif arr.size != n:
            raise ValueError(
                f"pulse_period sequence has length {arr.size}, expected {n} "
                f"(one per pacemaker)"
            )
        if (arr <= 0).any():
            raise ValueError("pulse_period entries must be > 0")
        return arr

    def set_pacemaker_periods(self, periods) -> None:
        """Override per-pacemaker pulse periods at runtime."""
        self._pulse_periods = self._resolve_pulse_periods(periods, self._n_pacemakers)
        self.population.set_periods(self._pulse_periods)

    # ── Dynamics ─────────────────────────────────────────────────────────────

    def _temp_rate_factor(self) -> float:
        return self._temp_q10_factor(
            q10=2.0, t_ref=22.0, cold_cutoff=10.0, cold_floor=0.1,
            heat_cutoff=30.0, heat_slope=0.15, heat_floor=0.1,
            temp=self._temperature,
        )

    def step(self, dt: float = 1.0):
        """Advance by ``dt`` sim-seconds; short and long steps behave alike."""
        sample = self._sample_id
        with self._sample_lock:
            if sample == self._sample_id:   # else: this tick was meant for the old sample
                self._advance(float(self.fixed_dt if self.fixed_dt > 0 else dt))

    def _advance(self, dt: float) -> None:
        self._time += dt
        self._step_count += 1
        if dt <= 0.0:
            return
        self._accumulate_z_drift(dt)
        # the stage incubator needs a moment to warm or cool the sample
        target = self._temp_rate_factor()
        blend = (1.0 - np.exp(-dt / 2.0)) * 2.0 / dt
        mean_rate = target + (self._rate - target) * blend
        self._rate = target + (self._rate - target) * np.exp(-dt / 2.0)

        coarse = bool(getattr(self, "_in_catchup", False))
        self.population.step(dt * mean_rate, self._slm_light, light_gain=0.9,
                             h_max=0.2 if coarse else 0.1)
        self._adopt_newcomers()
        self._leave_trails(dt * mean_rate)

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — the SLM mask stays on between snaps."""
        self.step(dt)

    def _adopt_newcomers(self) -> None:
        new = np.flatnonzero(self.population.track != self._known_tracks)
        if len(new):
            self._draw_expression(new)
            self._known_tracks[new] = self.population.track[new]

    def _leave_trails(self, dt: float) -> None:
        """Cells shed membrane at the rear; slugs leave a collapsed slime sheath."""
        self._trail_due += dt
        if self._trail_due < 0.35:
            return
        dt, self._trail_due = self._trail_due, 0.0
        pop = self.population
        C, rear = pop.C, pop.B[:, am.K - 1]
        alone = (1.0 - C[:, am.C_COAT]) * (C[:, am.C_DEAD] < 0.5)
        lay = np.zeros_like(self._trail)
        self._deposit(lay, rear[:, 0], rear[:, 1], 0.049 * dt * alone)
        for a in pop.aggregates.values():
            if a.phase == "slug":
                self._leave_sheath(lay, a)
        self._trail *= np.exp(-dt / 160.0)
        self._trail += cv2.GaussianBlur(lay, (0, 0), 1.1)

    @staticmethod
    def _deposit(lay, x, y, amount) -> None:
        h, w = lay.shape
        ok = (x > 1) & (y > 1) & (x < w - 2) & (y < h - 2)
        np.add.at(lay, (y[ok].astype(int), x[ok].astype(int)), amount[ok])

    def _leave_sheath(self, lay, a) -> None:
        """The slime tube collapses behind the slug: two wrinkled edges, a thin film between."""
        s = a.path[: a.n_path, 2]
        end = float(s[-1]) - a.length
        if end <= 0.0 or a.size < 0.9:
            return
        start, a.tail = (end if a.tail is None else a.tail), end
        at = 0.5 * np.arange(np.ceil(start / 0.5), np.ceil(end / 0.5))   # every half micrometre once
        if len(at) == 0:
            return
        x, y = np.interp(at, s, a.path[: a.n_path, 0]), np.interp(at, s, a.path[: a.n_path, 1])
        tx = np.interp(at + 3.0, s, a.path[: a.n_path, 0]) - np.interp(at - 3.0, s, a.path[: a.n_path, 0])
        ty = np.interp(at + 3.0, s, a.path[: a.n_path, 1]) - np.interp(at - 3.0, s, a.path[: a.n_path, 1])
        tn = np.hypot(tx, ty) + 1e-9
        wide = 0.50 * a.half_width
        for side in (-1.0, 1.0):
            off = side * wide * (1.0 + 0.10 * np.sin(0.31 * at + side + a.uid) + 0.06 * np.sin(0.83 * at + 2.0 * a.uid))
            fold = 0.6 + 0.4 * np.sin(0.19 * at + 2.1 * side + a.uid)
            self._deposit(lay, x - ty / tn * off, y + tx / tn * off, 12.0 * fold)
        for k in range(-3, 4):
            off = wide * 0.28 * k
            self._deposit(lay, x - ty / tn * off, y + tx / tn * off, 1.0 + 0.7 * np.sin(0.27 * at + 1.7 * k + a.uid))

    def trail_map(self) -> np.ndarray:
        return self._trail

    # ── SLM and temperature ──────────────────────────────────────────────────

    def _handle_mask(self, mask):
        """bPAC: blue light on the SLM pattern makes the lit cells produce cAMP."""
        if np.any(mask):
            self._slm_mask = self._map_slm_to_world(mask)
            self._slm_light = cv2.GaussianBlur(self._slm_mask.astype(np.float32), (0, 0), 1.5)
        else:
            self._slm_mask = None
            self._slm_light = None

    def _read_temperature(self):
        temp_state = self.state_devices.get("Temperature", {})
        label = temp_state.get("label", temp_state.get("Label", "22°C"))
        try:
            self._temperature = float(label.replace("°C", ""))
        except (ValueError, AttributeError):
            pass

    def _auto_step_tick(self):
        """Read temperature, then step with auto_step_dt."""
        self._read_temperature()
        if (self.auto_step and self._snap_count > 0
                and self._snap_count % self.snaps_per_step == 0):
            self.step(self.auto_step_dt if self.fixed_dt <= 0 else self.fixed_dt)

    # ── Rendering ────────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        with self._sample_lock:
            if mode in (1, 2):
                return self._renderer.fluorescence(self, mode)
            return self._renderer.darkfield(self)

    def _render_transmitted_fields(self):
        with self._sample_lock:
            return self._renderer.transmitted(self)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        with self._sample_lock:
            return self._renderer.fluorescence(self, mode_id).astype(np.float32)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """The renderer already works in viewport pixels."""
        if full.shape[0] == self.viewport_height and full.shape[1] == self.viewport_width:
            return full
        return super()._crop_fov(full)

    def _get_pad_bg(self) -> int:
        return int(self._renderer.DF_BG) if self.mode == 0 else 0

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Defocus of the whole field when the focal plane leaves the agar."""
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof / 2.0
        if dz > half_dof:
            sigma = min((dz - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5), 30.0)
            if sigma >= 0.3:
                img = fast_blur(img.astype(np.float32), float(sigma))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _apply_exposure(self, viewport, exposure: float, intensity: float) -> np.ndarray:
        """Linear in exposure and lamp intensity (intensity 0 → dark)."""
        self._current_intensity = float(intensity)
        return viewport.astype(np.float32) * (float(exposure) / 50.0) * float(intensity)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Camera: offset, shot noise, read noise, warm pixels, soft saturation."""
        f = viewport if viewport.ndim == 2 else cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        f = f.astype(np.float32)
        gain = max(float(getattr(self, "_current_exposure", 50.0)) / 50.0, 0.15)
        if self.mode == 0:
            read, shot, offset = 1.3, 0.20, 0.8
        else:
            read, shot, offset = 1.5, 0.32, self._renderer.GFP_BG if self.mode == 1 else self._renderer.CAMP_BG
            if self._current_intensity > 0.0:
                idx, amp = self._renderer.get_hot_pixels(f.shape)
                f.reshape(-1)[idx] += amp * gain
        f += offset
        return digitise(f, self._noise_rng.standard_normal(f.shape, dtype=np.float32), read, shot)

    # ── Ground truth ─────────────────────────────────────────────────────────

    def get_label_image(self) -> np.ndarray:
        """Instance mask of the present field of view (0 = background, i + 1 = cell i).

        Drawn by the same code as the images, so it matches them pixel by pixel;
        meant for scoring a student's segmentation.
        """
        with self._sample_lock:
            self._update_objectif()
            return self._renderer.labels(self)

    def get_ground_truth(self) -> dict:
        state = self._cell_state
        C = self.population.C
        inside = ((C[:, am.C_CX] >= 0) & (C[:, am.C_CY] >= 0)
                  & (C[:, am.C_CX] < self.width) & (C[:, am.C_CY] < self.height))
        groups = list(self.population.aggregates.values())
        mounds = [
            {"x": round(a.x, 1), "y": round(a.y, 1), "n_cells": int(a.n)}
            for a in groups if a.phase == "mound"
        ]
        return {
            "n_cells": self.n_cells,
            "n_in_field": int(inside.sum()),
            "n_vegetative": int(np.sum(state == self.STATE_VEGETATIVE)),
            "n_streaming": int(np.sum(state == self.STATE_STREAMING)),
            "n_aggregated": int(np.sum(state == self.STATE_AGGREGATED)),
            "n_pacemakers": self._n_pacemakers,
            "pacemaker_positions": [
                (float(self._cell_x[i]), float(self._cell_y[i])) for i in self._pacemaker_indices
            ],
            "mound_centers": mounds,
            "n_mounds": len(mounds),
            "n_slugs": sum(a.phase == "slug" for a in groups),
            "camp_max": round(float(np.max(self._camp)), 2),
            "camp_mean": round(float(np.mean(self._camp)), 4),
            "step_count": self._step_count,
            "time": round(self._time, 1),
        }
