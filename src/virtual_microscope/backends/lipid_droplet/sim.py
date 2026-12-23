"""LipidDropletSim: a living hepatocyte monolayer that stores and burns fat.

The specimen (:mod:`.culture`) and its images (:mod:`.render`) live in their own
modules; this class connects them to the microscope: stage, focus, objective, light,
camera, perfusion and temperature.

Channels
  - mode 0 phase contrast: grey polygonal cells, clear nuclei with dark nucleoli, bright
    bile canaliculi, droplets as brilliant beads with a dark rim
  - mode 1 DAPI: nuclei (about a quarter of the cells have two)
  - mode 2 membrane marker: cell borders and canaliculi
  - mode 3 BODIPY 493/503: neutral lipid

What to try
  - Perfusion ``Drug`` (or Fluidics ``drug_A``) = oleic acid.  Dozens of tiny droplets
    light up around the nucleus within seconds, swell, crowd, and drain into each other
    until the cells are stuffed.
  - Perfusion ``Drug_B`` (or ``drug_B``) = forskolin.  Lipolysis: droplets shrink, the
    dents in the nuclei heal, a haze of new micro-droplets appears.
  - Temperature slows down or speeds up everything enzymes and motors do; 4 °C stops them.
  - Perfusion/Fluidics ``Fix`` stops the sample within a few seconds.

Time is compressed: a minute here corresponds to several hours in the incubator.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.lipid_droplet import culture as cu
from virtual_microscope.backends.lipid_droplet import render as rd
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline, sted_psf_sigma_mult, zernike_to_psf_params
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import (
    OpticalPathField, TransmittedOpticsEngine, normalize_modality,
)

PHASE, DAPI, MEMBRANE, BODIPY = 0, 1, 2, 3

VISIBLE_RADIUS = 1.0        # px; smaller droplets are below what a student can count
DEAD_VOLUME = 5.0           # s until a reagent of the Fluidics device reaches the cells

# Camera: offset, read noise and photon noise (variance per grey level) of both light paths
_OFFSET = 4.0
_READ = {"tx": 1.0, "epi": 1.5}
_SHOT = {"tx": 0.045, "epi": 0.20}


class _FloatPipeline(OpticalPipeline):
    """OpticalPipeline whose bleaching works on float images (blur and noise are drawn elsewhere)."""

    def _apply_photobleach(self, img: np.ndarray, exposure_ms: float) -> np.ndarray:
        if self._bleach_map is None or self._bleach_map.shape != img.shape:
            self._bleach_map = np.zeros(img.shape, dtype=np.float32)
        self._bleach_map = self._bleach_map + img * np.float32(exposure_ms * self.photobleach_rate / 255.0)
        self._total_exposure += exposure_ms
        return self.attenuate(img)

    def attenuate(self, img: np.ndarray) -> np.ndarray:
        if self._bleach_map is None or self._bleach_map.shape != img.shape:
            return img
        return img * np.exp(-self._bleach_map).astype(np.float32)


class _TransmittedEngine(TransmittedOpticsEngine):
    """Condenser optics of the modular rig.

    Droplets are strong lenses, so phase contrast and brightfield use the wave-optical
    bead images of :mod:`.optics`; DIC and darkfield come from the shared engine.
    """

    def __init__(self, sim: "LipidDropletSim", seed: int):
        super().__init__(seed=seed)
        self._sim = sim

    def render(self, field, *, modality="phase", exposure_scale=1.0, illumination_power=1.0, **kw):
        kind = normalize_modality(modality)
        gain = float(exposure_scale) * float(illumination_power)
        if kind not in ("phase", "brightfield") or gain <= 0.0:
            return super().render(field, modality=modality, exposure_scale=exposure_scale,
                                  illumination_power=illumination_power, **kw)
        return self._sim._expose(self._sim._draw_transmitted(kind), gain, "tx").astype(np.float32)


class LipidDropletSim(SimBase):
    """Confluent hepatocytes with lipid droplets in phase contrast and three fluorescence channels."""

    continuous = True
    instrument_class = "compound_microscope"
    supports_transmitted = True
    wellplate_tiling = "toroidal"       # the culture is periodic: the stage never reaches an edge
    _default_temperature = 37.0

    def __init__(
        self,
        n_cells: int = 25,
        width: int = 512,
        height: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=width, height=height, viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            mode_map={
                ("Open", "WHITE"): PHASE,
                ("SCFP2(434/474)", "UV"): DAPI,
                ("mScarlet3(569/592)", "GREEN"): MEMBRANE,
            },
        )
        self.n_cells = int(n_cells)
        self._seed = int(seed)
        self._ld_init_kwargs: dict = {}
        self._ld_enabled = False
        self._ld_mode_id: int | None = None
        self._step_hooks: list = []         # called with the temperature-scaled dt on every step
        self._build()

        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 128.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", DAPI, "DAPI", relative_brightness=1.45),
            SampleFluorophore("membrane", MEMBRANE, "mScarlet3", relative_brightness=1.0),
        ]
        self._pipeline = {m: _FloatPipeline(rng_seed=seed + m) for m in (PHASE, DAPI, MEMBRANE, BODIPY)}
        self._register_modality_profiles({
            "widefield_scout": {"psf_sigma_mult": 1.0, "exposure_ceiling_ms": 200.0, "bleach_rate_mult": 0.3},
            "confocal": {"psf_sigma_mult": 0.7, "exposure_ceiling_ms": 500.0, "bleach_rate_mult": 1.0},
            "sted_burst": {"psf_sigma_mult": 0.25, "exposure_ceiling_ms": 50.0, "bleach_rate_mult": 8.0,
                           "channels_allowed": ["mScarlet3(569/592)"]},
        })

    def _build(self) -> None:
        """(Re)create the sample from the seed."""
        self.culture = cu.Culture(self.n_cells, self.width, self.height, self._seed)
        self.scene = rd.Scene(self.culture, self._seed)
        self._camera_rng = np.random.default_rng(self._seed + 31337)
        shape = (self.viewport_height, self.viewport_width)
        self._pattern = self._camera_rng.normal(0.0, 0.45, shape).astype(np.float32)
        self._vitality = 1.0            # 1 = alive, fades to 0 once fixative arrives
        self._fluidics_fixed = False
        self._fluidics_target_label = "buffer"
        self._fluidics_arrived_at = 0.0
        self._time = 0.0
        self._step_count = 0
        self.frame_count = 0
        self._shape_cache: tuple | None = None

    # ── Lipid droplets ───────────────────────────────────────────────────────

    def enable_lipid_droplets(
        self,
        core=None,
        normal_n_range: tuple = (1, 5),
        steatotic_n_range: tuple = (15, 40),
        steatotic_fraction: float = 0.4,
        radius_range: tuple = (3.0, 8.0),
        intensity_mean: float = 155.0,
        intensity_std: float = 42.0,
        macrovesicular_fraction: float = 0.15,
    ) -> int:
        """Fill the cells with BODIPY-stained droplets; returns the channel's mode id.

        ``*_n_range`` are the numbers of well visible droplets per lean / steatotic cell and
        ``radius_range`` their typical radii (px).  ``intensity_mean`` sets the brightness of
        the stain, ``intensity_std`` how unevenly droplets take it up.  With a running
        ``core`` the channel preset is registered as well.
        """
        c = self.culture
        c.populate(normal_n_range, steatotic_n_range, steatotic_fraction, radius_range, macrovesicular_fraction)
        spread = np.log(np.maximum(c.stain, 1e-6)) * (float(intensity_std) / 42.0)
        c.stain = np.exp(spread) * float(intensity_mean) / 155.0
        self._ld_init_kwargs = {
            "steatotic_fraction": steatotic_fraction, "normal_n_range": normal_n_range,
            "steatotic_n_range": steatotic_n_range, "radius_range": radius_range,
            "macrovesicular_fraction": macrovesicular_fraction,
        }
        self._ld_enabled = True
        self._ld_mode_id = BODIPY
        self._extra_channels[BODIPY] = {
            "name": "bodipy", "filter": "TagGFP2(483/506)", "led": "BLUE",
            "description": "BODIPY 493/503 neutral lipid droplets",
        }
        if not any(f.mode_id == BODIPY for f in self._sample_fluorophores):
            self._sample_fluorophores.append(SampleFluorophore("bodipy", BODIPY, "BODIPY", relative_brightness=1.45))
        if self._advance_culture not in self._step_hooks:
            self._step_hooks.insert(0, self._advance_culture)
        self.scene.version += 1
        if core is not None:
            for device, label in (("LED", "BLUE"), ("Filter Wheel", "TagGFP2(483/506)")):
                core.defineConfig("Channel", "bodipy-channel", device, "Label", label)
        return BODIPY

    def on_mount(self, rig) -> None:
        """Make sure the droplets exist when the bare sample is put on a ``MicroscopeRig``."""
        if not self._ld_enabled:
            self.enable_lipid_droplets(**self._ld_init_kwargs)

    # ── Dynamics ─────────────────────────────────────────────────────────────

    def _temp_rate_factor(self) -> float:
        """Speed of enzymes and motors.

        The incubator of the virtual microscope starts at 20 °C.  With the textbook Q10 of 2
        a fresh culture would look asleep, so the response is flattened: 0.6x at 20 °C, 1.4x
        at 37 °C, and nearly nothing moves in the cold.
        """
        return self._temp_q10_factor(q10=1.6, t_ref=30.0)

    def _device_label(self, name: str) -> tuple[str, str]:
        d = self.state_devices.get(name)
        if not isinstance(d, dict):
            return "", ""
        return str(d.get("label") or d.get("Label") or ""), str(d.get("state", ""))

    def _read_medium(self) -> tuple[float, float]:
        """Drug levels ``(oleic acid, forskolin)`` in the dish; also notices fixative."""
        label, _ = self._device_label("Fluidics")
        label = label or "buffer"
        if label == "fix":
            self._fluidics_fixed = True         # there is no way back from formaldehyde
        elif label != self._fluidics_target_label:
            self._fluidics_target_label = label
            self._fluidics_arrived_at = self._time + DEAD_VOLUME
        if label in ("drug_A", "drug_B"):       # the more specific device wins
            there = float(self._time >= self._fluidics_arrived_at)
            return (there, 0.0) if label == "drug_A" else (0.0, there)
        label, state = self._device_label("Perfusion")
        label = label.lower()
        if state == "8" or label == "fix":
            self._fluidics_fixed = True
        if state == "4" or label in ("drug", "oleic", "oleic_acid", "lipogenic"):
            return 1.0, 0.0
        if state == "5" or label in ("drug_b", "forskolin", "lipolytic"):
            return 0.0, 1.0
        return 0.0, 0.0

    def _advance_culture(self, dt: float) -> None:
        """Step hook: the culture lives for ``dt`` seconds (already scaled by temperature)."""
        oleic, forskolin = self._read_medium()
        self.culture.step(dt, oleic, forskolin)

    def step(self, dt: float = 1.0) -> None:
        """Advance the sample by ``dt`` seconds."""
        dt = float(dt)
        if dt <= 0.0:
            return
        self._read_medium()
        if self._fluidics_fixed:
            # Cross-linking spreads through the cells and everything slows to a halt
            self._vitality *= math.exp(-dt / 1.5)
            if self._vitality < 1e-3:
                self._vitality = 0.0
        alive = dt * self._temp_rate_factor() * self._vitality
        if alive > 0.0:
            for hook in self._step_hooks:
                hook(alive)
        self.scene.step(dt, alive)
        self._accumulate_z_drift(dt)
        if self.stage_drift_rate or self.stage_drift_noise:
            self._drift_accumulator = self._drift_accumulator + self.stage_drift_rate * dt * np.array([1.0, 0.0]) \
                + self.rng.normal(0.0, 1.0, 2) * self.stage_drift_noise * math.sqrt(dt)
        self._time += dt
        self._step_count += 1
        self.frame_count += 1

    def fast_forward(self, dt: float) -> None:
        """Catch up ``dt`` seconds of a well nobody looked at, at a bounded cost.

        Growth and loss of lipid are compressed into at most 40 steps; tremor and drift
        that nobody saw are not replayed.
        """
        dt = float(dt)
        n = min(40, max(1, math.ceil(dt)))
        if dt / n > 1.0 and not self._fluidics_fixed:
            t0 = self._time
            oleic, forskolin = self._read_medium()
            pace = min(dt / n, 8.0) * self._temp_rate_factor()
            for i in range(n):
                self._time = t0 + dt * (i + 1) / n
                if i % 8 == 0:
                    oleic, forskolin = self._read_medium()
                self.culture.step(1.0, oleic, forskolin, metabolism=pace)
            self.scene.step(1.0, 1.0)
            self._step_count += n
            self.frame_count += n
        else:
            for _ in range(n):
                self.step(dt / n)

    def reset(self, seed: int | None = None) -> None:
        """Fresh sample; the same one unless a new ``seed`` is given."""
        if seed is not None:
            self._seed = int(seed)
        super().reset(self._seed)
        self._build()
        self.reset_photobleaching()
        if self._ld_enabled:
            self.enable_lipid_droplets(**self._ld_init_kwargs)

    # ── Imaging ──────────────────────────────────────────────────────────────

    def _view(self) -> tuple[float, float, float, int, int]:
        """Field of view: world position of its corner, px per world px, image size."""
        H, W = int(self.viewport_height), int(self.viewport_width)
        fov = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        scale = W / fov
        x = float(self.camera_offset[0] + self._drift_accumulator[0]) + 0.5 * W - 0.5 * fov
        y = float(self.camera_offset[1] + self._drift_accumulator[1]) + 0.5 * H - 0.5 * H / scale
        return x % self.width, y % self.height, scale, H, W

    def _focus(self) -> float:
        """Height of the focal plane above the coverslip."""
        return rd.FOCUS_HEIGHT + float(self.focal_plane) - float(self.tissue_z)

    def _draw_transmitted(self, kind: str) -> np.ndarray:
        _, _, _, H, W = view = self._view()
        draw = self.scene.phase_contrast if kind == "phase" else self.scene.brightfield
        return draw(view, self._focus(), int(self.current_objectiv)) * self.scene.fit(self.scene.light_tx, H, W)

    def _draw_fluorescence(self, mode: int) -> np.ndarray:
        _, _, _, H, W = view = self._view()
        s = self.scene
        profile = self._active_modality_profile()
        s.psf_mult = float(profile.get("psf_sigma_mult", 1.0)) * sted_psf_sigma_mult(self._active_sted_saturation())
        s.sectioning = 0.0 if s.psf_mult >= 1.0 else 0.85       # pinhole or depletion reject haze
        draw = {DAPI: s.dapi, MEMBRANE: s.membrane, BODIPY: s.bodipy}[mode]
        return draw(view, self._focus(), int(self.current_objectiv)) * s.fit(s.light_epi, H, W)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Noise-free float image of the current field of view."""
        if mode in (DAPI, MEMBRANE) or (mode == BODIPY and self._ld_enabled):
            return self._draw_fluorescence(mode)
        return self._draw_transmitted("phase")

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._pipeline[mode_id].attenuate(self._render_for_mode(mode_id))

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Optical path including the droplets, for the shared DIC and darkfield optics."""
        opd, scatter = self.scene.relief(self._view(), self._focus(), int(self.current_objectiv))
        return OpticalPathField(opd=opd, absorb=0.04 * scatter, scatter=scatter, scale=self._view()[2])

    def _get_transmitted_engine(self) -> TransmittedOpticsEngine:
        if self._transmitted_engine is None:
            self._transmitted_engine = _TransmittedEngine(self, self._seed + 7001)
        return self._transmitted_engine

    def _effective_modular_defocus_um(self) -> float:
        return 0.0          # every object is already blurred according to its own depth

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full         # images are drawn for the field of view

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        return img

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Adaptive optics, channel lock-out of the modality, and bleaching."""
        pipe = self._pipeline[self.mode]
        profile = self._active_modality_profile()
        allowed = profile.get("channels_allowed")
        if allowed is not None and self._device_label("Filter Wheel")[0] not in allowed:
            return np.zeros_like(viewport)
        z = self._active_zernike_coeffs()
        if any(abs(c) > 1e-9 for c in z):
            base = max(0.6, 0.55 * self._view()[2])
            viewport = pipe._apply_psf(viewport, sigma_override=base, psf_params=zernike_to_psf_params(z, base))
        if self.mode == PHASE:
            return viewport
        rate = pipe.photobleach_rate or self._photobleach_rate
        if rate <= 0.0:
            return pipe.attenuate(viewport)
        fluor = self._active_fluorophore()
        saved, pipe.photobleach_rate = pipe.photobleach_rate, (
            rate * profile.get("bleach_rate_mult", 1.0) * (float(fluor.bleach_kx) if fluor is not None else 1.0))
        try:
            return pipe._apply_photobleach(viewport, min(exposure, profile.get("exposure_ceiling_ms", math.inf)))
        finally:
            pipe.photobleach_rate = saved

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Collect photons: linear in exposure and lamp intensity, 50 ms at full power is unity."""
        exposure = min(float(exposure), self._active_modality_profile().get("exposure_ceiling_ms", math.inf))
        gain = max(0.0, exposure / 50.0) * max(0.0, float(intensity))
        return self._expose(viewport, gain, "tx" if self.mode == PHASE else "epi").astype(np.uint8)

    def _expose(self, img: np.ndarray, gain: float, path: str) -> np.ndarray:
        img = np.ascontiguousarray(img, dtype=np.float32)
        noise = self._camera_rng.standard_normal(img.shape, dtype=np.float32)
        out = np.empty_like(img)
        rd.expose(img, float(gain), _OFFSET, _SHOT[path], _READ[path], noise, self.scene.fit(self._pattern, *img.shape), out)
        return out

    # ── Ground truth ─────────────────────────────────────────────────────────

    @property
    def centers(self) -> np.ndarray:
        """Cell centres (x, y) in world px."""
        c = self.culture
        n = self.n_cells
        return np.column_stack([c.ex[:n].mean(1) % self.width, c.ey[:n].mean(1) % self.height])

    cell_centroids = centers

    @property
    def nucleus_radii(self) -> np.ndarray:
        c = self.culture
        return c.nr[c.nfirst[: self.n_cells]]

    @property
    def alive(self) -> np.ndarray:
        return np.ones(self.n_cells, dtype=bool)

    @property
    def cell_areas(self) -> np.ndarray:
        """Area of every cell (px²) as seen in the image."""
        return np.array([s["area"] for s in self._cell_shapes()])

    def label_images(self) -> dict[str, np.ndarray]:
        """Perfect segmentations of the current field of view, to score one's own against.

        ``cells`` holds cell id + 1, ``nuclei`` nucleus number + 1 and ``droplets`` droplet
        number + 1 (the topmost one wins); 0 is background.
        """
        self._update_objectif()
        cells, nuclei, droplets = self.scene.labels(self._view(), int(self.current_objectiv), VISIBLE_RADIUS)
        return {"cells": cells, "nuclei": nuclei, "droplets": droplets}

    def _cell_shapes(self) -> list[dict]:
        """Shape descriptors of all cells, measured on their true outlines."""
        if self._shape_cache is not None and self._shape_cache[0] == self.scene.version:
            return self._shape_cache[1]
        H, W = int(self.height), int(self.width)
        own = self.scene.labels((0.0, 0.0, 1.0, H, W), 10, VISIBLE_RADIUS)[0]
        shapes = []
        for i, (cx, cy) in enumerate(self.centers):
            # Shift the periodic image so that the cell lies in the middle
            sx, sy = W // 2 - int(cx), H // 2 - int(cy)
            mask = np.roll(own == i + 1, (sy, sx), axis=(0, 1)).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                shapes.append(dict(x=cx, y=cy, area=0.0, perimeter=0.0, circularity=0.0, elongation=1.0))
                continue
            c = max(contours, key=cv2.contourArea)
            # Smooth away the pixel staircase, otherwise the perimeter is overestimated
            pts = c[:, 0].astype(np.float64)
            k = np.ones(5) / 5.0
            pts = np.column_stack([np.convolve(np.r_[p[-2:], p, p[:2]], k, "valid") for p in pts.T])
            perimeter = float(np.hypot(*(np.roll(pts, -1, axis=0) - pts).T).sum())
            area = float(mask.sum())
            m = cv2.moments(mask, binaryImage=True)
            a, b, d = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
            root = math.sqrt((a - b) ** 2 + 4 * d * d)
            shapes.append(dict(
                x=(m["m10"] / m["m00"] - sx) % W, y=(m["m01"] / m["m00"] - sy) % H, area=area, perimeter=perimeter,
                circularity=min(1.0, 4 * math.pi * area / max(perimeter, 1e-6) ** 2),
                elongation=math.sqrt((a + b + root) / max(a + b - root, 1e-6))))
        self._shape_cache = (self.scene.version, shapes)
        return shapes

    def get_ground_truth(self) -> dict:
        """Position and shape of every cell."""
        cells = [{
            "idx": i, "centroid_x": round(s["x"], 1), "centroid_y": round(s["y"], 1), "area": round(s["area"], 1),
            "perimeter": round(s["perimeter"], 1), "circularity": round(s["circularity"], 3),
            "elongation": round(s["elongation"], 3), "nucleus_radius": round(float(r), 1),
            "n_nuclei": int(self.culture.nfirst[i + 1] - self.culture.nfirst[i]),
            "has_nucleus_marker": True, "has_membrane_marker": True,
        } for i, (s, r) in enumerate(zip(self._cell_shapes(), self.nucleus_radii))]
        return {
            "n_cells": self.n_cells, "cells": cells,
            "mean_area": round(float(np.mean([c["area"] for c in cells])), 1) if cells else 0.0,
            "n_nucleus_positive": self.n_cells, "n_membrane_positive": self.n_cells,
        }

    def get_lipid_droplet_stats(self) -> dict:
        """Lipid content per cell; counts droplets that can be resolved at 20x or better."""
        if not self._ld_enabled:
            return {"enabled": False}
        c = self.culture
        seen = np.flatnonzero(c.r >= VISIBLE_RADIUS)
        per_cell = []
        for i in range(self.n_cells):
            k = seen[c.cell[seen] == i]
            r = c.r[k]
            per_cell.append({
                "cell_id": i,
                "n_droplets": len(k),
                "is_steatotic": bool(c.fatty[i]),
                "mean_radius_px": round(float(r.mean()) if len(k) else 0.0, 1),
                "lipid_area_px": round(float(np.sum(np.pi * r ** 2)), 1),
                "lipid_volume_px3": round(float(np.sum(4.0 / 3.0 * np.pi * r ** 3)), 1),
                "positions_world": [[round(float(x), 1), round(float(y), 1)]
                                    for x, y in zip(c.x[k] % self.width, c.y[k] % self.height)],
                "radii_px": [round(float(v), 2) for v in r],
            })
        counts = [p["n_droplets"] for p in per_cell]
        n_fat = sum(p["is_steatotic"] for p in per_cell)
        return {
            "enabled": True,
            "n_cells": self.n_cells,
            "n_steatotic": n_fat,
            "n_normal": self.n_cells - n_fat,
            "steatotic_fraction": round(n_fat / max(1, self.n_cells), 3),
            "total_droplets": int(sum(counts)),
            "mean_per_cell": round(float(np.mean(counts)), 1),
            "total_lipid_area_px": round(sum(p["lipid_area_px"] for p in per_cell), 1),
            "fusion_count": int(c.transfers),
            "active_mergers": int(np.count_nonzero(c.mate >= 0)),
            "per_cell": per_cell,
        }

    def get_tracking_snapshot(self) -> dict:
        """Cell positions with stable ids."""
        return {
            "frame": self.frame_count, "n_alive": self.n_cells, "n_visible": self.n_cells,
            "cells": [{"id": i, "x": round(float(x), 1), "y": round(float(y), 1), "alive": True, "visible": True,
                       "apoptosis_stage": 0} for i, (x, y) in enumerate(self.centers)],
        }

    def get_cell_state(self) -> dict:
        """Internal state of every cell, for closed-loop control."""
        c = self.culture
        fat = c.lipid_volume()
        out: dict = {i: {"centroid": (float(x), float(y)), "alive": True, "lipid_volume_fraction": float(fat[i]),
                         "n_nuclei": int(c.nfirst[i + 1] - c.nfirst[i])} for i, (x, y) in enumerate(self.centers)}
        out["_meta"] = {"n_alive": self.n_cells, "time": self._time, "fluidics": self._fluidics_target_label,
                        "is_fixed": self._fluidics_fixed, "oleic_acid": c.lipogenic, "forskolin": c.lipolytic}
        return out

    def get_fluidics_state(self) -> dict:
        return {"label": self._fluidics_target_label, "is_fixed": self._fluidics_fixed, "probe_active": False,
                "time_since_exchange": max(0.0, self._time - self._fluidics_arrived_at)}

    def get_confluency(self) -> float:
        """Fraction of the glass covered by cells."""
        return round(float(self.cell_areas.sum() / (self.width * self.height)), 4)

    def get_neighbor_graph(self) -> dict[int, set[int]]:
        """Cells that share a border."""
        own = self.scene.labels((0.0, 0.0, 1.0, int(self.height), int(self.width)), 10, VISIBLE_RADIUS)[0]
        graph: dict[int, set[int]] = {i: set() for i in range(self.n_cells)}
        for axis in (0, 1):
            a, b = own.ravel(), np.roll(own, -1, axis=axis).ravel()
            m = (a != b) & (a > 0) & (b > 0)
            for i, j in np.unique(np.column_stack([a[m], b[m]]), axis=0) - 1:
                graph[int(i)].add(int(j))
                graph[int(j)].add(int(i))
        return graph
