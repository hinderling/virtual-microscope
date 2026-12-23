"""LivingEpitheliumSim: an MDCK-like monolayer that lives while you watch it.

The biology is in :mod:`~.tissue` (outlines from :mod:`~.mechanics`), floating matter in
:mod:`~.debris`, the drawing in :mod:`~.render`.  This module connects them to the microscope:
stage, objectives, devices, drugs, camera, optional channels and ground truth.

``VoronoiSim`` provides the public interface (markers, extra channels, crosstalk, ...).  Its
per-cell arrays (``cell_centroids``, ``cell_areas``, ``cell_polygons``, ``has_nucleus_marker``, ...)
list the living cells in the order of their ``cell_ids``; they grow and shrink with the sheet.
The sheet is periodic: whoever leaves it on the right comes back in on the left, so the stage
can be moved without ever meeting an edge.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from virtual_microscope.backends.voronoi import kernels as kn
from virtual_microscope.backends.voronoi.debris import Debris
from virtual_microscope.backends.voronoi.render import Textures, View, tone
from virtual_microscope.backends.voronoi.tissue import Epithelium
from virtual_microscope.pipeline.fluorophores import bleed_coefficient, fluorophore_for_label
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult, zernike_to_psf_params
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField
from virtual_microscope.sims.voronoi.tissue_dynamics import _ELECTRODE_VECTORS
from virtual_microscope.sims.voronoi.voronoi import VoronoiSim

MAX_STEP = 1.0             # longest step of the biology (s)
F32 = np.float32

# Grey levels at 50 ms exposure and full intensity
PHASE_LEVEL, PHASE_CONTRAST = 118.0, 1.0
DAPI_LEVEL, ECAD_LEVEL, CYTO_LEVEL = 104.0, 120.0, 150.0
FLUO_FLOOR = {1: 2.2, 2: 3.0}          # stray light and autofluorescence of the medium
HAZE = {1: 0.13, 2: 0.15}              # out-of-focus light in a widefield microscope
NOMINAL = {1: "SCFP2(434/474)", 2: "mScarlet3(569/592)"}

# In-focus point-spread widths (output px)
_PSF = {
    0: {10: 0.62, 20: 0.85, 40: 1.25, 100: 2.0},
    1: {10: 0.72, 20: 0.95, 40: 1.45, 100: 2.4},
    2: {10: 0.70, 20: 0.95, 40: 1.50, 100: 2.5},
}

# Reagents: what each label of the perfusion pump and the fluidics unit delivers
_EGTA = ("Drug", "drug_A")             # calcium chelator: cadherin contacts open
_NOCODAZOLE = ("Drug_B", "drug_B")     # no microtubules: cells stop in mitosis
_FIX = ("Fix", "fix")
_FLOW = {"Slow": 1.2, "Medium": 2.8, "Drug": 2.0, "Drug_B": 2.0, "Fast": 7.0, "Wash": 9.0, "Probe": 1.2, "Fix": 1.2,
         "drug_A": 1.5, "drug_B": 1.5, "wash": 7.0, "probe": 1.2, "fix": 1.2}
DEAD_VOLUME = 5.0          # s until a new reagent arrives through the tubing of the fluidics unit

_MARKS = ("has_nucleus_marker", "has_membrane_marker", "has_cytoplasm_marker", "nucleus_intensity",
          "membrane_intensity", "cytoplasm_intensity", "cell_gray", "_renderable", "_nuc_offset_frac",
          "_nuc_offset_angle", "_nuc_aspect", "_nuc_orient")


def _derived(name: str) -> property:
    """A per-cell array that is computed from the sheet whenever somebody asks for it."""
    return property(lambda self: self._geometry()[name], lambda self, value: None)


class LivingEpitheliumSim(VoronoiSim):
    """Confluent epithelium with crawling, dividing and extruded cells."""

    continuous = True
    wellplate_tiling: str | None = "toroidal"
    wellplate_step_dt: float = 0.5

    centers = _derived("centers")
    cell_centroids = _derived("cell_centroids")
    cell_areas = _derived("cell_areas")
    nucleus_radii = _derived("nucleus_radii")
    cell_polygons = _derived("cell_polygons")
    render_polygons = _derived("render_polygons")

    def __init__(self, *args, **kwargs):
        self._tissue: Epithelium | None = None
        self._geometry_cache: tuple | None = None
        self._view_cache: tuple | None = None
        self._live_modes: dict = {}
        self._direct = False
        super().__init__(*args, **kwargs)
        self._mark = {name: self._to_slots(np.asarray(getattr(self, name))) for name in _MARKS}
        self._relist()                                       # sisters that are there from the start look alike
        # The camera adds its noise in ``_finalize_output``; the pipelines blur, shift and bleach
        for pipe in (self._bf_pipeline, self._nuc_pipeline, self._mem_pipeline):
            pipe.noise_cfg = {}
            pipe.vignette_strength = 0.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.0),
            SampleFluorophore("ecad", 2, "mScarlet3", relative_brightness=1.0),
        ]
        self._reagent: dict[str, tuple[str, float]] = {}
        self._fixed = 0.0

    # ── Building the sample ───────────────────────────────────────────────

    def _generate_centers(self, jitter: float) -> np.ndarray:
        """Called by the parent constructor: grow the sheet."""
        self._jitter = float(jitter)
        self._grow(self.seed)
        return self._tissue.position(self._tissue.live)

    def _grow(self, seed: int) -> None:
        # ``nucleus_fraction`` 0.3 is a typical epithelium (a fifth of the cell seen from above)
        share = 0.2 * float(np.clip(self.nucleus_fraction / 0.3, 0.3, 2.2)) ** 1.3
        self._tissue = t = Epithelium(self.width, self.height, self._n_wanted, seed, self._jitter, share)
        self._textures = Textures(int(seed))
        self._debris = Debris(t.w, t.hgt, seed, math.sqrt(t.a_ref / math.pi))
        self._shed()                                         # cells that are on their way out from the start
        self._debris.step(1e-6, t)
        self._listed = t.live.copy()
        self._sort_listing()

    # The remaining steps of the parent constructor have nothing left to do
    def _init_warp_field(self) -> None: ...
    def _compute_voronoi(self) -> None: ...
    def _compute_cell_properties(self) -> None: ...
    def _compute_ruffled_polygons(self) -> None: ...

    @property
    def n_cells(self) -> int:
        return self._n_wanted if self._tissue is None else len(self._listed)

    @n_cells.setter
    def n_cells(self, value: int) -> None:
        self._n_wanted = int(value)

    def reset(self, seed: int | None = None) -> None:
        """Seed a fresh sheet (a new dish if ``seed`` differs)."""
        super().reset(seed)
        self.seed = self.seed if seed is None else int(seed)
        marks = {name: np.asarray(getattr(self, name)) for name in _MARKS}
        self._grow(self.seed)
        for name, old in marks.items():
            setattr(self, name, np.resize(old, self.n_cells))
            self._mark[name] = self._to_slots(getattr(self, name))
        self._relist()
        self._fixed = 0.0
        self._fluidics_fixed = False
        self._reagent = {}
        self._time = 0.0
        self._snap_count = 0
        self.reset_photobleaching()
        self._invalidate_render_cache()

    # ── Per-cell arrays of the public interface ───────────────────────────

    def _sort_listing(self) -> None:
        self._listed = self._listed[np.argsort(self._tissue.id[self._listed])]

    def _to_slots(self, values: np.ndarray) -> np.ndarray:
        out = np.zeros(self._tissue.cap, values.dtype)
        out[self._listed] = values
        return out

    def _sync_marks(self) -> None:
        """Remember what the user wrote into the public marker arrays."""
        for name in _MARKS:
            self._mark[name][self._listed] = getattr(self, name)

    def _relist(self) -> None:
        """Cells were born or lost: daughters inherit the markers of their mother."""
        t = self._tissue
        self._sync_marks()
        for slot, mother in t.births:
            if slot != mother:
                for a in self._mark.values():
                    a[slot] = a[mother]
        t.births.clear()
        self._listed = t.live.copy()
        self._sort_listing()
        for name in _MARKS:
            setattr(self, name, self._mark[name][self._listed].copy())

    @property
    def cell_ids(self) -> np.ndarray:
        """Permanent identity of every listed cell; daughters get new ones."""
        return self._tissue.id[self._listed].copy()

    @property
    def mother_ids(self) -> np.ndarray:
        """Identity of the mother of every listed cell (0: there from the beginning)."""
        return self._tissue.mother_id[self._listed].copy()

    def _geometry(self) -> dict:
        t = self._tissue
        if self._geometry_cache is None or self._geometry_cache[0] != t.version:
            k = self._listed
            pos = t.position(k)
            self._geometry_cache = (t.version, {
                "centers": pos, "cell_centroids": pos, "cell_areas": np.maximum(t.area(k), 1.0),
                "nucleus_radii": t.nr[k].mean(1)})
        out = self._geometry_cache[1]
        if "cell_polygons" not in out:
            out["cell_polygons"] = out["render_polygons"] = _Lazy(self._outlines)
        return out

    def _outlines(self) -> list[np.ndarray]:
        """Outline of every cell as a polygon in world coordinates."""
        t, polys = self._tissue, []
        pos = t.position(self._listed)
        up = 4
        for i, k in enumerate(self._listed):
            big = cv2.resize(t.phi[k], None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
            found, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not found:
                polys.append(np.zeros((0, 2)))
                continue
            c = max(found, key=len)[:, 0].astype(float)
            if len(c) > 12:                     # the contour follows pixels: smooth it over one node
                c = sum(np.roll(c, j, 0) for j in range(-3, 4)) / 7.0
            node = (c + 0.5) / up - 0.5
            polys.append((node - [t.mx[k], t.my[k]]) * t.h + pos[i])
        return polys

    def get_neighbor_graph(self) -> dict[int, set[int]]:
        """Which cells touch each other (public index -> set of indices)."""
        c = self._tissue.contact[np.ix_(self._listed, self._listed)] > 1.5
        return {i: set(map(int, np.flatnonzero(row))) for i, row in enumerate(c)}

    def get_contact_lengths(self) -> list[tuple[int, int, float]]:
        """Length (um) of the junction between every pair of touching cells."""
        c = np.triu(self._tissue.contact[np.ix_(self._listed, self._listed)])
        return [(int(i), int(j), round(float(c[i, j] * self._tissue.h), 1)) for i, j in zip(*np.nonzero(c > 1.5))]

    def get_confluency(self, region=None) -> float:
        """Share of the dish that is covered with cells, optionally within ``(x1, y1, x2, y2)``."""
        t = self._tissue
        covered = cv2.resize((t.owner >= 0).astype(F32), (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = (0, 0, self.width, self.height) if region is None else map(int, region)
        roi = covered[y1:y2, x1:x2]
        return round(float((roi > 0.5).mean()), 4) if roi.size else 0.0

    def get_ground_truth(self) -> dict:
        """Truth about every cell: shape, identity, lineage, cell cycle."""
        truth = super().get_ground_truth()
        t = self._tissue
        for cell, k in zip(truth["cells"], self._listed):
            p, m = float(t.phase[k]), float(t.mit[k])
            cell.update({
                "id": int(t.id[k]), "mother_id": int(t.mother_id[k]),
                "cell_cycle": round(min(p, 1.0), 3),
                "phase": "M" if m >= 0 else "apoptotic" if t.ext[k] >= 0 else "G1" if p < 0.42 else "S" if p < 0.78 else "G2",
                "dna_content": round(float(t.dna(np.array([k]))[0]), 2),
                "nucleus_x": round(float((t.position(np.array([k]))[0, 0] + t.nuc[k, 0]) % t.w), 1),
                "nucleus_y": round(float((t.position(np.array([k]))[0, 1] + t.nuc[k, 1]) % t.hgt), 1),
            })
        truth.update({
            "n_mitotic": int((t.mit[t.live] >= 0).sum()), "n_extruding": int((t.ext[t.live] >= 0).sum()),
            "n_divisions": t.n_divisions, "n_extrusions": t.n_extrusions, "time": round(float(self._time), 2),
        })
        return truth

    def get_label_image(self, kind: str = "cells") -> np.ndarray:
        """Segmentation truth of the current field of view, pixel by pixel.

        ``kind`` is ``"cells"`` or ``"nuclei"``; values are ``cell_ids``, 0 is background.
        """
        v = self._look()
        labels = np.where(v.id1 >= 0, self._tissue.id[np.maximum(v.id1, 0)], 0)
        on = v.edge > 0.0 if kind == "cells" else (v.body > 0.5) & (v.edge > 0.0)
        return np.where(on, labels, 0).astype(np.int32)

    # ── Dynamics ──────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0) -> None:
        dt = float(dt)
        if dt <= 0.0:
            return
        n = max(1, math.ceil(dt / MAX_STEP - 1e-9))
        for _ in range(n):
            self._advance(dt / n)
        self._time += dt
        self._accumulate_z_drift(dt)

    def step_autonomous(self, dt: float = 1.0) -> None:
        # The clock starts with the first picture, so everybody sees the sample from its beginning
        if self._snap_count > 0:
            self.step(dt)

    def fast_forward(self, dt: float) -> None:
        """Catch up a long unobserved period.  After a few minutes one sheet is as good as another."""
        dt = float(dt)
        n = min(math.ceil(dt), 90)
        for _ in range(n):
            self._advance(min(dt / max(n, 1), MAX_STEP))
        self._time += max(dt, 0.0)

    def _advance(self, dt: float) -> None:
        t = self._tissue
        self._environment(dt)
        t.pace = self._temp_q10_factor(q10=2.6, heat_cutoff=None) * (1.0 - self._fixed)
        if self._fixed < 0.999:
            before = len(t.live)
            t.step(dt)
            self._textures.step(dt * max(t.pace, 0.02))
            self._shed()
            if t.births or len(t.live) != before:
                self._relist()
        self._debris.step(dt, t)
        self._view_cache = None

    def _shed(self) -> None:
        for k in self._tissue.expelled:
            self._debris.shed(k, *self._tissue.position(np.array([k]))[0])
        self._tissue.expelled.clear()

    def _environment(self, dt: float) -> None:
        """Reagents arrive and are washed out gradually, the medium flows, the field pulls."""
        t = self._tissue
        egta = noc = fix = flow = 0.0
        for device, delay in (("Perfusion", 1.5), ("Fluidics", DEAD_VOLUME)):
            label = str(self.state_devices.get(device, {}).get("label", ""))
            old, since = self._reagent.get(device, (label, delay))
            since = since + dt if label == old else 0.0
            self._reagent[device] = (label, since)
            here = since >= delay
            egta = max(egta, float(label in _EGTA and here))
            noc = max(noc, float(label in _NOCODAZOLE and here))
            fix = max(fix, float(label in _FIX and here))
            flow = max(flow, _FLOW.get(label, 0.0))
        if fix or self._fixed > 0.0:            # a fixed cell stays fixed
            self._fixed = 1.0 - (1.0 - self._fixed) * math.exp(-dt / 2.5)
            self._fluidics_fixed = True
        rate = max(self._temp_q10_factor(q10=1.6, heat_cutoff=None), 0.2)
        t.egta += (egta - t.egta) * (1.0 - math.exp(-dt * rate / (22.0 if egta else 30.0)))
        t.nocodazole += (noc - t.nocodazole) * (1.0 - math.exp(-dt * rate / 12.0))
        self._debris.wash += (flow - self._debris.wash) * (1.0 - math.exp(-dt / 3.0))
        vec = _ELECTRODE_VECTORS.get(self.state_devices.get("Electrode", {}).get("label", "Off"), (0.0, 0.0))
        t.field += (0.075 * np.asarray(vec, float) - t.field) * (1.0 - math.exp(-dt / 8.0))
        heat = float(np.clip((self._get_temperature() - 39.0) / 3.0, 0.0, 1.5))
        t.stress += (heat - t.stress) * (1.0 - math.exp(-dt / 15.0))

    # ── Field of view ─────────────────────────────────────────────────────

    def _render_full_tissue(self) -> None:
        """Images are drawn on demand; only the stored picture of a cytoplasm channel is refreshed."""
        self._invalidate_render_cache()
        mode = getattr(self, "_cyto_mode_id", None)
        if mode is not None:
            self._extra_channels[mode]["image"] = self._as_picture(self._mixed(mode))

    def _invalidate_render_cache(self) -> None:
        super()._invalidate_render_cache()
        self._view_cache = None

    def _view_box(self) -> tuple[float, float, float, int, int]:
        """World corner, scale and shape of the field of view."""
        w, h = int(self.viewport_width), int(self.viewport_height)
        fov = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        cx = float(self.camera_offset[0] + self._drift_accumulator[0]) + 0.5 * w
        cy = float(self.camera_offset[1] + self._drift_accumulator[1]) + 0.5 * h
        return (cx - 0.5 * fov) % self._tissue.w, (cy - 0.5 * fov * h / w) % self._tissue.hgt, w / fov, h, w

    def _focus(self) -> float:
        """Signed distance (um) of the focal plane from the middle of the sheet."""
        return float(self.focal_plane - self.tissue_z)

    def _stain(self, has: str, level: str, mean: float) -> np.ndarray:
        """Relative brightness of a marker per slot of the sheet."""
        t = self._tissue
        out = np.ones(t.cap)
        out[self._listed] = getattr(self, has) * getattr(self, level) * self._renderable / mean
        return out

    def _look(self) -> View:
        """Layers of the current field of view, shared by all channels."""
        t = self._tissue
        if t.births:
            self._relist()
        ox, oy, s, h, w = self._view_box()
        # The user may have edited the marker arrays since the last picture
        dna = self._stain("has_nucleus_marker", "nucleus_intensity", 0.85)
        ecad = self._stain("has_membrane_marker", "membrane_intensity", 0.75)
        key = (ox, oy, s, h, w, self._focus(), t.version, dna.tobytes(), ecad.tobytes())
        if self._view_cache is None or self._view_cache[0] != key:
            self._view_cache = (key, View(t, self._textures, self._debris, ox, oy, s, h, w, self._focus(), ecad, dna))
        return self._view_cache[1]

    # ── Channels ──────────────────────────────────────────────────────────

    def _signal(self, mode: int) -> np.ndarray:
        """Light of one fluorophore in grey levels at 50 ms, before any optics."""
        v = self._look()
        if mode == 2 and self.twin_stain_mode:
            mode_as, level = 1, ECAD_LEVEL
        else:
            mode_as, level = mode, {1: DAPI_LEVEL, 2: ECAD_LEVEL}.get(mode, CYTO_LEVEL)
        if mode_as == 1:
            sig = v.dna()
        elif mode_as == 2:
            sig = v.junctions()
        else:
            full = np.zeros(self._tissue.cap)
            full[self._listed] = self.has_cytoplasm_marker * self.cytoplasm_intensity * self._renderable
            sig = v.cytoplasm(full)
        sig = F32(level) * sig
        haze = HAZE.get(mode, 0.12)
        return sig + F32(haze) * fast_blur(sig, 9.0 * v.s)

    def _mixed(self, mode: int) -> np.ndarray:
        """The signal behind the emission filter of a channel, including light of the other dyes."""
        sig = self._signal(mode)
        if getattr(self, "_spectral_bleed_enabled", False):
            labels = {1: self._nuc_filter_label, 2: self._mem_filter_label}
            if self._bleed_three_way and self._cyto_mode_id is not None:
                labels[self._cyto_mode_id] = self._cyto_filter_label
            if mode in labels:
                for other, label in labels.items():
                    leak = 0.0 if other == mode or label == labels[mode] else bleed_coefficient(label, labels[mode])
                    if leak > 1e-6:
                        sig = sig + F32(leak) * self._signal(other)
        elif self.crosstalk and mode in (1, 2):
            leak = self.crosstalk.get("mem_to_nuc" if mode == 1 else "nuc_to_mem", 0.0)
            if leak:
                sig = sig + F32(leak) * self._signal(3 - mode)
        return sig

    def _phase_image(self) -> np.ndarray:
        return tone(self._look().phase(), PHASE_LEVEL, PHASE_CONTRAST)

    def _dic_image(self, shear: float) -> np.ndarray:
        v = self._look()
        opd = cv2.GaussianBlur(v.path()[0], (0, 0), 0.6 + 0.25 * math.sqrt(v.s))
        d = max(1.0, 0.45 * v.s)
        slope = cv2.Sobel(opd, cv2.CV_32F, 1, 0, scale=0.125) * F32(math.cos(shear)) \
            + cv2.Sobel(opd, cv2.CV_32F, 0, 1, scale=0.125) * F32(math.sin(shear))
        return F32(126.0) + F32(105.0) * np.tanh(F32(2.6 * d) * slope)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        if self.stage_drift_rate > 0 or self.stage_drift_noise > 0:
            self._apply_stage_drift()
        live = mode in (0, 1, 2) or mode in self._live_modes
        self._direct = live or mode not in self._extra_channels
        if not self._direct:                    # a picture that the user has supplied
            return self._extra_channels[mode]["image"]
        obj = int(self.current_objectiv)
        if mode in self._live_modes:
            return self._live_modes[mode]()
        if mode not in (1, 2):
            pipe, img = self._bf_pipeline, self._phase_image()
        else:
            pipe, img = (self._nuc_pipeline, self._mem_pipeline)[mode - 1], self._mixed(mode)
        pipe.psf_sigma = _PSF.get(mode, _PSF[0]).get(obj, 0.9)
        wave = {1: self.nuc_wavelength, 2: self.mem_wavelength}.get(mode, 0)
        return self._apply_voronoi_pipeline(pipe, img, wavelength_nm=wave, mode=mode)

    def _apply_voronoi_pipeline(self, pipe, img, wavelength_nm: float = 0, mode: int = 0, scale_ratio=None) -> np.ndarray:
        """Point spread, colour error and bleaching for the float image of the field of view."""
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            wheel = self.state_devices.get("Filter Wheel", {})
            if (wheel.get("label") or wheel.get("Label") or "") not in modality["channels_allowed"]:
                return np.zeros_like(img)
        sted = self._active_sted_saturation()
        narrow = modality.get("psf_sigma_mult", 1.0) * (sted_psf_sigma_mult(sted) if sted > 0.0 and mode > 0 else 1.0)
        base, rate = pipe.psf_sigma, pipe.photobleach_rate
        try:
            pipe.psf_sigma = base * narrow
            if mode > 0 and rate > 0.0:
                img = self._bleach(pipe, img, rate * modality.get("bleach_rate_mult", 1.0))
            zernike = self._active_zernike_coeffs()
            params = zernike_to_psf_params(zernike, pipe.psf_sigma) if any(abs(c) > 1e-9 for c in zernike) else None
            sigma = pipe._chromatic_psf_sigma(wavelength_nm)
            if params is not None or sigma > 0.25:
                img = pipe._apply_psf(img, sigma_override=sigma, psf_params=params)
            if wavelength_nm > 0:               # the lateral shift is a tiny change of magnification
                img = self._magnify(pipe, img, wavelength_nm)
            return img
        finally:
            pipe.psf_sigma, pipe.photobleach_rate = base, rate

    def _bleach(self, pipe, img: np.ndarray, rate: float) -> np.ndarray:
        """Every exposure costs signal where the light and the dye were."""
        exposure = float(getattr(self, "_current_exposure", 50.0))
        if pipe._bleach_map is None or pipe._bleach_map.shape != img.shape:
            pipe._bleach_map = np.zeros(img.shape, np.float64)
        pipe._bleach_map += np.clip(img, 0.0, 255.0) * (exposure * rate / 255.0)
        pipe._total_exposure += exposure
        return img * np.exp(-pipe._bleach_map).astype(F32)

    @staticmethod
    def _magnify(pipe, img: np.ndarray, wavelength_nm: float) -> np.ndarray:
        cfg = pipe.chromatic_cfg
        if not cfg:
            return img
        coeff = pipe._LATERAL_COEFF.get(cfg.get("objective_type", "fluorite"), 0.008)
        z = 1.0 + coeff * (wavelength_nm - cfg.get("reference_wavelength", 550)) / 100.0
        h, w = img.shape
        m = np.float32([[z, 0.0, (1.0 - z) * 0.5 * w], [0.0, z, (1.0 - z) * 0.5 * h]])
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full if self._direct else super()._crop_fov(full)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Blur beyond the depth of field; light is spread, not lost."""
        beyond = abs(self._focus()) - 0.5 * self._dof
        sigma = min(beyond * self._blur_scale_table.get(self.current_objectiv, 0.5), 30.0)
        if sigma < 0.3:
            return img
        return fast_blur(img.astype(F32), sigma) if self._direct else super()._apply_defocus(img)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        if not self._direct:
            return super()._apply_exposure(viewport, exposure, intensity)
        scale = float(intensity) * float(exposure) / 50.0
        if self.mode == 0:
            return viewport * F32(min(scale, 2.0))
        dye = fluorophore_for_label(NOMINAL.get(self.mode, ""))
        if self._active_fluorophore() is not None and dye is not None:
            # Signals are defined for the default dyes: apply what differs from them
            scale *= self._brightness_scale_for_active_fluorophore() * self._BRIGHTNESS_BASELINE_EGFP / float(dye.brightness)
        return viewport * F32(scale)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Illumination and camera.  The noise depends on seed, channel and frame number only."""
        if not self._direct:
            return super()._finalize_output(viewport)
        sig = viewport.astype(F32, copy=False)
        h, w = sig.shape
        if not np.any(sig):
            return np.zeros((h, w), np.uint8)
        out = np.empty((h, w), np.uint8)
        pool = _noise_pool()
        start = np.random.default_rng(
            [int(self.seed) & 0xFFFFFFFF, int(self.mode), int(self._snap_count)]).integers(pool.size - w, size=h)
        fluo = self.mode != 0
        kn.expose(sig, _illumination(h, w, fluo), 1.0, FLUO_FLOOR.get(self.mode, 2.0) if fluo else 0.0,
                  0.075 if fluo else 0.022, 1.15 if fluo else 0.9, pool, start, out)
        return out

    # ── Modular rig (condenser and spectral unmixing) ─────────────────────

    def _spectral_state_key(self) -> tuple:
        return (*super()._spectral_state_key(), self._tissue.version)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        if mode_id not in (1, 2):
            return super()._render_raw_fluo_channel(mode_id)
        return cv2.GaussianBlur(self._signal(mode_id), (0, 0), _PSF[mode_id].get(int(self.current_objectiv), 0.9))

    def _render_transmitted_fields(self) -> OpticalPathField:
        v = self._look()
        opd, loss = v.path()
        return OpticalPathField(opd=F32(0.55) * opd, absorb=F32(0.35) * loss, scatter=F32(0.8) * loss, scale=v.s)

    # ── Optional channels ─────────────────────────────────────────────────

    @staticmethod
    def _as_picture(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(np.clip(img, 0.0, 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def _render_cyto_full(self) -> np.ndarray:
        return self._as_picture(self._signal(3))

    def _render_dic_full(self, shear_angle: float = 0.785) -> np.ndarray:
        return self._as_picture(self._dic_image(shear_angle))

    def enable_dic_channel(self, core=None, shear_angle: float = 0.785) -> int:
        mode = super().enable_dic_channel(core, shear_angle)
        # Transmitted light, but the generic code treats extra channels as fluorescence
        self._live_modes[mode] = lambda: self._dic_image(shear_angle)
        return mode

    def enable_cytoplasm_channel(self, core=None, *args, **kwargs) -> int:
        mode = super().enable_cytoplasm_channel(core, *args, **kwargs)
        self._live_modes[mode] = lambda: cv2.GaussianBlur(self._mixed(mode), (0, 0), 0.9)
        return mode

    def enable_z_stack(self, z_range: float = 6.0, n_layers: int = 7) -> None:
        """Spread the nuclei over ``z_range`` um; each one is in focus at its own height."""
        t = self._tissue
        self.nucleus_z = self.tissue_z + self.rng.uniform(-0.5 * z_range, 0.5 * z_range, self.n_cells)
        self._z_layer_positions = np.linspace(-0.5 * z_range, 0.5 * z_range, n_layers) + self.tissue_z
        self._cell_z_layer = np.argmin(np.abs(self.nucleus_z[:, None] - self._z_layer_positions[None]), axis=1)
        t.depth[self._listed] = (self.nucleus_z - self.tissue_z) / 0.8
        t.version += 1
        self._invalidate_render_cache()


class _Lazy(list):
    """A list that is filled when it is first used."""

    def __init__(self, make):
        super().__init__()
        self._make = make

    def _fill(self):
        if self._make is not None:
            make, self._make = self._make, None
            self.extend(make())

    def __len__(self):
        self._fill()
        return super().__len__()

    def __iter__(self):
        self._fill()
        return super().__iter__()

    def __getitem__(self, i):
        self._fill()
        return super().__getitem__(i)


@lru_cache(maxsize=1)
def _noise_pool() -> np.ndarray:
    return np.random.default_rng(4711).standard_normal(5 * 512 * 512, dtype=np.float32)


@lru_cache(maxsize=8)
def _illumination(h: int, w: int, fluo: bool) -> np.ndarray:
    """What the light path does to an empty field; it stays put when the stage moves."""
    rng = np.random.default_rng(77 if fluo else 78)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5
    if fluo:
        # The lamp is never perfectly centred
        out = np.exp(-0.62 * ((u - 0.07) ** 2 + (v + 0.05) ** 2) / 0.5)
    else:
        out = 1.0 + 0.09 * u - 0.06 * v - 0.30 * ((u - 0.07) ** 2 + (v + 0.10) ** 2)
        # Dust on the camera window and the condenser: small rings and vague shadows
        for _ in range(5):
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.010, 0.022) * w
            d = np.hypot(x - cx, y - cy) / r
            out *= 1.0 - rng.uniform(0.012, 0.030) * (np.exp(-((d - 1.0) / 0.22) ** 2) - 0.55 * np.exp(-((d / 0.55) ** 2)))
        for _ in range(3):
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.05, 0.10) * w
            out *= 1.0 - 0.018 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * r * r))
    # Pixels and columns of the sensor differ slightly
    out *= 1.0 + 0.0035 * rng.standard_normal((h, w)) + 0.0022 * rng.standard_normal((1, w))
    return (out / out[h // 4:-h // 4 or None, w // 4:-w // 4 or None].mean()).astype(np.float32)

