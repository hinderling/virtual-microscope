"""FucciSim: a crowded, living FUCCI culture under a compound microscope.

The biology lives in :mod:`~.culture`, the drawing in :mod:`~.render`, dirt and camera in
:mod:`~.litter`.  This module connects them to the microscope: stage, objectives, focus, channels,
drugs, camera and ground truth.

Four fluorophores and phase contrast show the same cells:

=================  ==============================================================
``mCherry-Cdt1``   red, nuclei in G1
``mVenus-Geminin`` green, nuclei in S and G2, the whole cell in mitosis
``H2B-miRFP670``   chromatin of every cell: nuclei, chromosomes, apoptotic bodies
``SYTOX-Blue``     only nuclei of cells whose membrane has become leaky
=================  ==============================================================

The dish is periodic: cells that leave on the right come back on the left, so the stage can be
moved without ever meeting an edge.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.fucci import raster as rs
from virtual_microscope.backends.fucci.culture import G1, G2, M, S, Culture, ramp
from virtual_microscope.backends.fucci.litter import Litter, light_path, noise_pool
from virtual_microscope.backends.fucci.render import View
from virtual_microscope.backends.fucci.texture import Textures
from virtual_microscope.base.sim_base import SimBase
from virtual_microscope.pipeline.fluorophores import fluorophore_for_label
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline, sted_psf_sigma_mult, zernike_to_psf_params
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

F32 = np.float32
GEMININ, CDT1, H2B, SYTOX = 3, 4, 5, 6                    # mode numbers
CHANNELS = {
    GEMININ: ("mVenus-Geminin", "mVenus(515/527)", "CYAN"),
    CDT1: ("mCherry-Cdt1", "mCherry(587/610)", "ORANGE"),
    H2B: ("H2B-miRFP670", "miRFP670(642/670)", "RED"),
    SYTOX: ("SYTOX-Blue", "SCFP2(434/474)", "UV"),
}
# Grey levels at 50 ms and full power; light of the medium and of the cytoplasm
LEVEL = {GEMININ: 150.0, CDT1: 130.0, H2B: 82.0, SYTOX: 90.0}
FLOOR = {GEMININ: 5.0, CDT1: 4.0, H2B: 3.4, SYTOX: 3.6}
CYTOSOL = {GEMININ: 6.5, CDT1: 4.0, H2B: 2.6, SYTOX: 3.6}
# Crumbs in the medium: light of DNA, own light, own light of lint (relative to the reporter)
LITTER = {GEMININ: (0.0, 0.06, 0.05), CDT1: (0.0, 0.04, 0.03), H2B: (0.9, 0.0, 0.0), SYTOX: (0.9, 0.05, 0.16)}
HAZE = {GEMININ: 0.16, CDT1: 0.14, H2B: 0.13, SYTOX: 0.12}
PHASE_NAMES = {G1: "G1", S: "S", G2: "G2", M: "M"}
_FLOW = {"Slow": 0.1, "Medium": 0.15, "Fast": 0.6, "Drug": 0.12, "Drug_B": 0.12, "Wash": 1.0, "wash": 1.0}
DEAD_VOLUME = 5.0                                         # s until a reagent of the fluidics unit arrives


def _per_cell(name: str, doc: str) -> property:
    """Array of the culture, seen by the public index.  Writing to its elements changes the cells."""
    def get(self):
        return getattr(self._cult, name)[: self.n_cells]
    return property(get, doc=doc)


class FucciSim(SimBase):
    """Proliferating and dying cells with FUCCI2, H2B-miRFP670 and SYTOX-Blue."""

    continuous = True
    wellplate_tiling: str = "toroidal"
    wellplate_step_dt: float = 0.5

    alive = _per_cell("alive", "Slots that hold a cell (dying cells included).")
    cell_ids = _per_cell("id", "Permanent identity; daughters get new ones.")
    mother_ids = _per_cell("mother", "Identity of the mother (0: there from the start).")
    nucleus_intensity = _per_cell("red", "Relative Cdt1 level, 0 to 1.")
    _geminin_intensity = _per_cell("green", "Relative Geminin level, 0 to 1.")
    _fucci_phase = _per_cell("phase", "0 G1, 1 S, 2 G2, 3 M.")
    _fucci_timer = _per_cell("timer", "Progress in the current phase (s at full speed).")
    _fucci_mitotic_blend = _per_cell("open", "1 when the nuclear envelope is gone.")

    def __init__(self, n_cells: int = 340, width: int = 512, height: int = 512, viewport_width: int = 512,
                 viewport_height: int = 512, seed: int = 42, internal_scale: int = 4, nucleus_fraction: float = 0.45,
                 g1_duration: float = 30, s_duration: float = 15, g2_duration: float = 10, m_duration: float = 8,
                 division_on_m: bool = True, max_cells: int | None = None):
        super().__init__(width=width, height=height, viewport_width=viewport_width, viewport_height=viewport_height,
                         seed=seed, internal_scale=internal_scale)
        self.seed = self._seed = int(seed)
        self._n_wanted = int(n_cells)
        self.nucleus_fraction = float(nucleus_fraction)
        self.auto_step_dt = 1.0
        self._step_hooks, self._divide_hooks = [self._advance_fucci], [self._fucci_on_divide]
        self._geminin_mode_id, self._cdt1_mode_id, self._h2b_mode_id, self._sytox_mode_id = GEMININ, CDT1, H2B, SYTOX
        self._extra_channels = {m: {"name": name, "filter": flt, "led": led, "image": None}
                                for m, (name, flt, led) in CHANNELS.items()}
        # The pipelines only keep book of bleaching; blur and noise are applied here
        self._pipeline = {m: OpticalPipeline(rng_seed=seed + m) for m in (0, *CHANNELS)}
        self._sample_fluorophores = [
            SampleFluorophore("cdt1", CDT1, "mCherry"),
            SampleFluorophore("geminin", GEMININ, "mVenus"),
            SampleFluorophore("h2b", H2B, "miRFP670"),
            SampleFluorophore("sytox", SYTOX, "SCFP2", relative_brightness=2.2),
        ]
        self._fucci_phase_names = dict(PHASE_NAMES)
        self._view_cache: tuple | None = None
        self.enable_fucci_reporter(g1_duration, s_duration, g2_duration, m_duration, division_on_m, max_cells=max_cells)

    # ── Building and resetting the sample ─────────────────────────────────

    def enable_fucci_reporter(self, g1_duration: float = 8, s_duration: float = 5, g2_duration: float = 4,
                              m_duration: float = 2, division_on_m: bool = True, core=None,
                              max_cells: int | None = None) -> None:
        """Start a fresh dish with the given lengths of the cell-cycle phases (s of simulated time).

        The lengths hold for cells with room to grow; crowded cells take their time in G1, S and G2.
        ``division_on_m=False`` lets cells slip out of mitosis undivided.  ``core`` (optional) gets
        the four channel presets.
        """
        self._fucci_enabled = True
        self._fucci_durations = {G1: g1_duration, S: s_duration, G2: g2_duration, M: m_duration}
        self._max_wanted, self._may_divide = max_cells, bool(division_on_m)
        self._grow()
        if core is not None:
            for name, flt, led in CHANNELS.values():
                core.defineConfig("Channel", name, "LED", "Label", led)
                core.defineConfig("Channel", name, "Filter Wheel", "Label", flt)

    def _grow(self) -> None:
        self._cult = Culture(self.width, self.height, self._n_wanted, self.seed, self._fucci_durations,
                             max_cells=self._max_wanted, divide=self._may_divide,
                             nucleus_share=(self.nucleus_fraction / 0.45) ** 2)
        self._textures = Textures(self.seed)
        self._litter = Litter(self.width, self.height, self.seed)
        self._fucci_max_cells = self._cult.max_cells
        self._time = 0.0
        self._reagent: dict[str, tuple[str, float]] = {}
        self._manual_arrest: tuple[int, float] | None = None
        self._manual_hazard = 0.0
        self._fucci_drug_mode = "none"
        self._fluidics_fixed = False
        self._mixer_reset()

    def _mixer_reset(self) -> None:
        self._view_cache = None
        self._stamp = getattr(self, "_stamp", 0) + 1

    def reset_sample(self, seed_override: int | None = None) -> None:
        """Put a fresh dish on the stage (the same one again unless a seed is given)."""
        if seed_override is not None:
            self.seed = self._seed = int(seed_override)
        self.rng = np.random.default_rng(self.seed)
        self._grow()
        self._snap_count = 0
        self.reset_photobleaching()

    def reset(self, seed: int | None = None) -> None:
        self.reset_sample(seed)

    @property
    def _fucci_division_on_m(self) -> bool:
        return self._cult.divide

    @_fucci_division_on_m.setter
    def _fucci_division_on_m(self, on: bool) -> None:
        self._may_divide = self._cult.divide = bool(on)

    # ── Per-cell quantities ───────────────────────────────────────────────

    @property
    def n_cells(self) -> int:
        """Slots in use; slots of cells that are gone are filled again (see ``alive``)."""
        return self._n_wanted if getattr(self, "_cult", None) is None else self._cult.n_born

    @property
    def centers(self) -> np.ndarray:
        c, n = self._cult, self.n_cells
        out = np.stack([c.x[:n] % c.W, c.y[:n] % c.H], axis=1)
        out[~c.alive[:n]] = np.nan_to_num(np.inf)         # an empty slot is nowhere near anything
        return out

    cell_centroids = centers

    @property
    def nucleus_positions(self) -> np.ndarray:
        """Centres of the nuclei; during mitosis the middle of the chromosomes."""
        c, n = self._cult, self.n_cells
        x, y = c.wx[:n].copy(), c.wy[:n].copy()
        mit = c.phase[:n] == M
        x[mit], y[mit] = c.x[:n][mit], c.y[:n][mit]
        return np.stack([x % c.W, y % c.H], axis=1)

    @property
    def nucleus_radii(self) -> np.ndarray:
        """Radius of a disc with the area of the nucleus (um)."""
        c, n = self._cult, self.n_cells
        return np.sqrt(c.narea[:n] / math.pi) * c.nuc_scale[:n]

    def sister_nuclei(self, k: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Centres ``(2, 2)`` and radii ``(2,)`` (um) of the two future nuclei of a dividing cell.

        ``None`` before anaphase.  The first one stays with index ``k`` after the division.
        """
        c = self._cult
        j = int(c.twin[k])
        if j < 0:
            return None
        pair = [k, j]
        at = np.stack([c.wx[pair] % c.W, c.wy[pair] % c.H], axis=1)
        return at, np.sqrt(c.narea[pair] / math.pi) * c.nuc_scale[pair]

    @property
    def apoptotic(self) -> np.ndarray:
        return self._cult.corpse[: self.n_cells] >= 0

    _apo_active = apoptotic

    @property
    def apoptosis_progress(self) -> np.ndarray:
        """0 healthy, then rising to 1 when the remains leave the sheet."""
        return self._cult.dead[: self.n_cells].copy()

    _apo_progress = apoptosis_progress

    # ── Time ──────────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0) -> None:
        dt = float(dt)
        if dt <= 0.0:
            return
        before = self._cult.n_divisions
        for hook in list(self._step_hooks):
            hook(dt)
        self._time += dt
        self._accumulate_z_drift(dt)
        for _ in range(self._cult.n_divisions - before):
            for hook in self._divide_hooks:
                hook(-1)

    def step_autonomous(self, dt: float = 1.0) -> None:
        # The clock starts with the first picture, so everybody sees the culture from its beginning
        if self._snap_count > 0:
            self.step(dt)

    def fast_forward(self, dt: float) -> None:
        """Catch up a long unobserved period; after some minutes one dish is as good as another."""
        dt = float(dt)
        shown = min(dt, 90.0)
        n = max(1, math.ceil(shown / 0.75))
        for _ in range(n):
            self._advance_fucci(shown / n, 0.75)
        self._time += dt

    def _advance_fucci(self, dt: float, longest: float = 0.25) -> None:
        c = self._cult
        self._environment(dt)
        c.advance(dt, longest)
        life = dt * c.rate * (1.0 - c.fixed)
        self._textures.step(life)
        self._litter.step(dt, c.wash)
        self._view_cache = None

    def _fucci_on_divide(self, parent_idx: int) -> None:
        """Called once per division; the culture has already placed both daughters."""

    def _label(self, device: str) -> str:
        d = self.state_devices.get(device) or {}
        return str(d.get("label") or d.get("Label") or "")

    def _environment(self, dt: float) -> None:
        """Reagents arrive and are washed out gradually; the stage warms and cools slowly."""
        c = self._cult
        here = {}
        for device, delay in (("Perfusion", 0.0), ("Fluidics", DEAD_VOLUME)):
            label = self._label(device)
            old, since = self._reagent.get(device, (label, 1e9))
            since = since + dt if label == old else dt
            self._reagent[device] = (label, since)
            here[device] = label if since > delay or since >= 1e9 else ""
        labels = set(here.values())
        toxic = bool(labels & {"Drug", "drug_A"})
        static = bool(labels & {"Drug_B", "drug_B"}) and not toxic
        wash = max((_FLOW.get(q, 0.0) for q in labels), default=0.0)
        if labels & {"Fix", "fix"} or self._fluidics_fixed:
            self._fluidics_fixed = True                   # there is no way back from fixation
            c.fixed = 1.0 - (1.0 - c.fixed) * math.exp(-dt / 1.5)
        temp = self._get_temperature()
        heat = max(0.0, 1.0 + 0.4 * (temp - 42.0)) if temp >= 42.0 else 0.0
        manual = self._manual_hazard / 0.075

        def follow(old, new, up, down):
            return old + (new - old) * (1.0 - math.exp(-dt / (up if new > old else down)))

        c.poison = follow(c.poison, max(float(toxic), manual), 1.6, 3.0)
        c.cytostatic = follow(c.cytostatic, float(static), 1.6, 3.0)
        c.heat = follow(c.heat, heat, 2.0, 4.0)
        c.wash = follow(c.wash, wash, 1.0, 1.5)
        c.rate = follow(c.rate, self._temp_q10_factor(q10=2.0), 3.0, 3.0)
        if self._manual_arrest is not None:
            phase, left = self._manual_arrest
            self._manual_arrest = (phase, left - dt)
            c.arrest = phase if left <= 0.0 else None
        else:
            c.arrest = None
        self._fucci_drug_mode = ("cytotoxic" if toxic or manual > 0 else "thermal" if heat > 0 else "cytostatic_g1" if static
                                 else "manual_arrest" if self._manual_arrest is not None
                                 else "wash" if labels & {"Wash", "wash"} else "none")

    # ── Drugs that a script can give ──────────────────────────────────────

    def set_drug_arrest(self, arrest_phase: int, arrest_delay: float = 0) -> None:
        """Stop cells at the end of a phase (0 G1, 1 S, 2 G2); 3 holds them in metaphase."""
        self._manual_arrest = (int(arrest_phase), float(arrest_delay))

    def clear_drug_arrest(self) -> None:
        self._manual_arrest = None

    def set_cytotoxic_drug(self, active: bool, hazard_rate: float = 0.055) -> None:
        """Expose the dish to a poison that starts apoptosis at ``hazard_rate`` per cell and second."""
        self._manual_hazard = float(hazard_rate) if active else 0.0

    def induce_apoptosis(self, cell_indices) -> int:
        """Send chosen cells into apoptosis; returns how many followed."""
        count = sum(self._cult.kill(int(i)) for i in cell_indices if 0 <= int(i) < self.n_cells)
        if count:
            self._apply_fucci_intensities()
        return count

    def _apply_fucci_intensities(self) -> None:
        """Recompute everything that follows from phase and timer (after a script has edited them)."""
        self._cult.settle()
        self._mixer_reset()

    def _invalidate_fucci_cache(self) -> None:
        self._mixer_reset()

    def _invalidate_render_cache(self) -> None:
        self._view_cache = None

    # ── Field of view ─────────────────────────────────────────────────────

    def _view_box(self) -> tuple[float, float, float, int, int]:
        w, h = int(self.viewport_width), int(self.viewport_height)
        fov = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        cx = float(self.camera_offset[0] + self._drift_accumulator[0]) + 0.5 * w
        cy = float(self.camera_offset[1] + self._drift_accumulator[1]) + 0.5 * h
        return cx - 0.5 * fov, cy - 0.5 * fov * h / w, w / fov, h, w

    def _look(self) -> View:
        box, focus = self._view_box(), float(self.focal_plane - self.tissue_z)
        key = (box, focus, self._cult.version, self._stamp)
        if self._view_cache is None or self._view_cache[0] != key:
            ox, oy, sc, h, w = box
            self._view_cache = (key, View(self._cult, self._textures, self._litter, ox, oy, sc, h, w, focus))
        return self._view_cache[1]

    # ── Channels ──────────────────────────────────────────────────────────

    def _signal(self, mode: int) -> np.ndarray:
        """Light of one fluorophore in grey levels at 50 ms, before the camera."""
        v, c = self._look(), self._cult
        if mode == CDT1:
            img = v.reporter(c.red * c.amp_red, 0.10, -0.20)
        elif mode == GEMININ:
            img = v.reporter(c.green * c.amp_green, 0.06, 0.34)
        elif mode == H2B:
            img = v.h2b()
        else:
            img = v.sytox()
        v.litter_light(img, *LITTER[mode])
        img *= F32(LEVEL[mode])
        # Widefield: light from above and below the focus lies over everything
        img += F32(HAZE[mode]) * fast_blur(img, 9.0 * v.sc)
        img += F32(CYTOSOL[mode]) * v.cytosol(mode == CDT1)
        return img

    def _render_for_mode(self, mode: int) -> np.ndarray:
        img = self._signal(mode) if mode in CHANNELS else self._look().phase()
        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full                                       # drawn for the field of view already

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        return img                                        # every object is blurred by its own height

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Modality, adaptive optics and bleaching."""
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None and self._label("Filter Wheel") not in modality["channels_allowed"]:
            return np.zeros_like(viewport)
        pipe = self._pipeline[self.mode if self.mode in self._pipeline else 0]
        base = self._look().psf * self._look().sc
        mult = modality.get("psf_sigma_mult", 1.0)
        sted = self._active_sted_saturation()
        if sted > 0.0 and self.mode:
            mult *= sted_psf_sigma_mult(sted)
        zernike = self._active_zernike_coeffs()
        if any(abs(q) > 1e-9 for q in zernike):
            viewport = pipe._apply_psf(viewport, sigma_override=base * mult, psf_params=zernike_to_psf_params(zernike, base * mult))
        elif mult > 1.0:
            viewport = cv2.GaussianBlur(viewport, (0, 0), base * math.sqrt(mult * mult - 1.0))
        if self.mode and pipe.photobleach_rate > 0.0:
            viewport = self._bleach(pipe, viewport, exposure, pipe.photobleach_rate * modality.get("bleach_rate_mult", 1.0))
        return viewport

    @staticmethod
    def _bleach(pipe, img: np.ndarray, exposure: float, rate: float) -> np.ndarray:
        """Every exposure costs signal where light and dye were."""
        if pipe._bleach_map is None or pipe._bleach_map.shape != img.shape:
            pipe._bleach_map = np.zeros(img.shape, np.float64)
        pipe._bleach_map += np.clip(img, 0.0, 255.0) * (exposure * rate / 255.0)
        pipe._total_exposure += exposure
        return img * np.exp(-pipe._bleach_map).astype(F32)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        scale = float(intensity) * float(exposure) / 50.0
        if self.mode == 0:
            return viewport * F32(min(scale, 2.0))
        dye = fluorophore_for_label(CHANNELS[self.mode][1]) if self.mode in CHANNELS else None
        if dye is not None and self._active_fluorophore() is not None:
            # Levels are defined for the four dyes: apply only what differs from them
            scale *= self._brightness_scale_for_active_fluorophore() * self._BRIGHTNESS_BASELINE_EGFP / float(dye.brightness)
        return viewport * F32(scale)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Uneven light and camera.  Noise depends on seed, channel and frame number only."""
        sig = viewport.astype(F32, copy=False)
        h, w = sig.shape
        out = np.empty((h, w), np.uint8)
        if not np.any(sig):
            out[:] = 0
            return out
        pool, fluo = noise_pool(), self.mode != 0
        start = np.random.default_rng([self.seed & 0xFFFFFFFF, int(self.mode), int(self._snap_count)]).integers(pool.size - w, size=h)
        rs.expose(sig, light_path(h, w, fluo), FLOOR.get(self.mode, 0.0) if fluo else 0.0,
                  0.075 if fluo else 0.020, 1.05 if fluo else 1.0, pool, start, out)
        return out

    # ── Modular rig (condenser, spectral mixing) ──────────────────────────

    def on_mount(self, rig) -> None:
        """All reporters are part of the cells; nothing has to be switched on."""

    def _spectral_state_key(self) -> tuple:
        return (*super()._spectral_state_key(), self._cult.version, self._stamp)

    def _effective_modular_defocus_um(self) -> float:
        # Fluorescence is drawn in focus or out of focus already; transmitted light is not
        return 0.0 if getattr(self, "_drawing_fluo", False) else float(self.focal_plane - self.tissue_z)

    def _modular_spectral_postprocess(self, img, exposure, intensity):
        self._drawing_fluo = True
        try:
            return super()._modular_spectral_postprocess(img, exposure, intensity)
        finally:
            self._drawing_fluo = False

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._signal(mode_id)

    def _render_transmitted_fields(self) -> OpticalPathField:
        ox, oy, sc, h, w = self._view_box()
        opd, glow = View(self._cult, self._textures, self._litter, ox, oy, sc, h, w, 0.0).path()
        ball = np.maximum(glow, 0.0)
        return OpticalPathField(opd=opd + F32(0.8) * ball, absorb=F32(0.10) * opd + F32(0.12) * ball,
                                scatter=F32(0.35) * ball + F32(0.08) * opd, scale=sc)

    # ── Ground truth ──────────────────────────────────────────────────────

    def get_fucci_state(self) -> dict:
        """Phase, reporter level and fate of every cell, and the counts of the whole dish."""
        c, n = self._cult, self.n_cells
        present, dying = c.alive[:n], self.apoptotic & c.alive[:n]
        well = present & ~dying
        phase = c.phase[:n]
        names = np.array(["Gone" if not p else "Apoptotic" if d else PHASE_NAMES[int(q)] for p, d, q in zip(present, dying, phase)])
        n_ok, n_here = int(well.sum()), int(present.sum())
        return {
            "phases": phase.copy(), "phase_names": names,
            "phase_counts": {name: int((well & (phase == q)).sum()) for q, name in PHASE_NAMES.items()},
            "timers": c.timer[:n].copy(),
            "cdt1": c.red[:n].copy(), "geminin": c.green[:n].copy(),
            "mean_nuc_intensity": float(c.red[:n][well].mean()) if n_ok else 0.0,
            "mean_mem_intensity": 0.05 if n_ok else 0.0,
            "n_alive": n_ok, "n_present": n_here,
            "n_apoptotic": int(dying.sum()),
            "n_sytox_positive": int((dying & (c.dead[:n] >= 0.30)).sum()),
            "n_mitotic": int((well & (phase == M)).sum()),
            "viability_fraction": n_ok / max(1, n_here),
            "total_divisions": c.n_divisions, "total_apoptoses": c.n_deaths, "total_extrusions": c.n_lost,
            "drug_mode": self._fucci_drug_mode,
        }

    def get_viability_state(self) -> dict:
        """The numbers of a live/dead assay."""
        st = self.get_fucci_state()
        return {q: st[q] for q in ("n_alive", "n_apoptotic", "n_sytox_positive", "n_present", "viability_fraction",
                                   "total_apoptoses", "total_extrusions")}

    def get_ground_truth(self) -> dict:
        """Truth about every living cell: identity, lineage, place, cycle, reporters."""
        c, cells = self._cult, []
        area = self._footprints()
        nuc = self.nucleus_positions
        for k in np.flatnonzero(c.alive[: self.n_cells]):
            dying = c.corpse[k] >= 0
            cells.append({
                "idx": int(k), "id": int(c.id[k]), "mother_id": int(c.mother[k]),
                "centroid_x": round(float(c.x[k] % c.W), 1), "centroid_y": round(float(c.y[k] % c.H), 1),
                "nucleus_x": round(float(nuc[k, 0]), 1), "nucleus_y": round(float(nuc[k, 1]), 1),
                "nucleus_radius": round(float(self.nucleus_radii[k]), 1), "area": round(float(area[k]), 1),
                "phase": "apoptotic" if dying else PHASE_NAMES[int(c.phase[k])],
                "progress": round(float(c.dead[k] if dying else c.progress()[k]), 3),
                "cdt1": round(float(c.red[k]), 3), "geminin": round(float(c.green[k]), 3),
                "cdt1_expression": round(float(c.amp_red[k]), 2), "geminin_expression": round(float(c.amp_green[k]), 2),
                "dna_content": round(float(c.dna[k]), 2),
                "sytox_positive": bool(dying and c.dead[k] >= 0.30),
            })
        st = self.get_fucci_state()
        return {"n_cells": len(cells), "cells": cells, "time": round(float(self._time), 2),
                "mean_area": round(float(np.mean([q["area"] for q in cells])), 1) if cells else 0.0,
                **{q: st[q] for q in ("phase_counts", "n_mitotic", "n_apoptotic", "total_divisions", "total_apoptoses")}}

    def _owners(self, per_um: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """Map of the whole dish: which cell covers a point (-1: none), and how deep inside it lies."""
        h, w = int(self.height * per_um), int(self.width * per_um)
        rows, depth, _, own = View(self._cult, self._textures, self._litter, 0.0, 0.0, per_um, h, w).bodies()
        cell = np.where(own >= 0, rows["cell"][np.maximum(own, 0)], -1)
        return np.where(depth > 0.0, cell, -1), depth

    def _footprints(self) -> np.ndarray:
        own, _ = self._owners()
        return np.bincount(own[own >= 0], minlength=self._cult.cap) * 4.0

    def get_confluency(self, region=None) -> float:
        """Share of the dish covered by cells, optionally within ``(x1, y1, x2, y2)``."""
        own, _ = self._owners()
        x1, y1, x2, y2 = (0, 0, self.width, self.height) if region is None else region
        part = own[int(y1 / 2):int(math.ceil(y2 / 2)), int(x1 / 2):int(math.ceil(x2 / 2))]
        return round(float((part >= 0).mean()), 4) if part.size else 0.0

    def get_neighbor_graph(self) -> dict[int, set[int]]:
        """Which cells touch each other (index -> indices)."""
        own, _ = self._owners()
        out: dict[int, set[int]] = {int(k): set() for k in np.flatnonzero(self._cult.alive[: self.n_cells])}
        for a, b in ((own, np.roll(own, 1, 0)), (own, np.roll(own, 1, 1))):
            hit = (a >= 0) & (b >= 0) & (a != b)
            for i, j in set(zip(a[hit].tolist(), b[hit].tolist())):
                out.setdefault(i, set()).add(j)
                out.setdefault(j, set()).add(i)
        return out

    def get_label_image(self, kind: str = "nuclei") -> np.ndarray:
        """Segmentation truth of the current field of view, pixel by pixel.

        ``kind`` is ``"nuclei"`` or ``"cells"``; values are ``cell_ids``, 0 is background.  Where
        nuclei overlap, the upper one counts.
        """
        c, v = self._cult, self._look()
        if kind == "cells":
            rows, depth, _, own = v.bodies()
            cell = np.where((own >= 0) & (depth > 0.0), rows["cell"][np.maximum(own, 0)], -1)
            return np.where(cell >= 0, c.id[np.maximum(cell, 0)], 0).astype(np.int32)
        return v.nucleus_labels()

    def get_cell_state(self) -> dict:
        """Per-cell readouts for closed-loop control, keyed by index."""
        c = self._cult
        out: dict = {int(k): {"alive": bool(c.alive[k]), "centroid_xy": [float(c.x[k]), float(c.y[k])],
                              "phase": PHASE_NAMES[int(c.phase[k])], "cdt1": float(c.red[k]), "geminin": float(c.green[k]),
                              "apoptosis": float(c.dead[k]), "intracellular_drug_conc": float(c.poison)}
                     for k in range(self.n_cells)}
        out["_meta"] = {"n_cells": self.n_cells, "n_alive": int(c.alive.sum()), "t_sim": float(self._time),
                        "fluidics_label": self._label("Fluidics") or "buffer"}
        return out

    def get_fluidics_state(self) -> dict:
        label, since = self._reagent.get("Fluidics", ("buffer", 0.0))
        return {"label": label or "buffer", "is_fixed": self._fluidics_fixed, "probe_active": label == "probe",
                "time_since_exchange": max(0.0, min(since, self._time) - DEAD_VOLUME)}

    def get_tracking_snapshot(self) -> dict:
        """State of every cell for tracking; ``id`` stays with a cell for life."""
        c = self._cult
        live = np.flatnonzero(c.alive[: self.n_cells])
        nuc = self.nucleus_positions
        return {"frame": int(self._snap_count), "n_alive": len(live), "n_visible": len(live),
                "cells": [{"id": int(c.id[k]), "mother_id": int(c.mother[k]), "x": round(float(nuc[k, 0]), 1),
                           "y": round(float(nuc[k, 1]), 1), "alive": True, "visible": True,
                           "phase": PHASE_NAMES[int(c.phase[k])], "apoptosis_stage": int(np.ceil(3 * c.dead[k]))} for k in live]}
