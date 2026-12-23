"""
HistologySim: an H&E stained section of colon wall to explore with stage, objectives and focus.

The slide is one continuous piece of tissue several millimetres wide: surface epithelium, crypts cut in every
direction, lamina propria with its immune cells, muscularis mucosae, submucosa with vessels, ganglia and fat, muscularis
propria, torn margins and bare glass beyond. ``tissue_type`` only decides where the stage is parked when the slide is
put on the microscope; ``grade`` replaces the normal mucosa there by an adenoma or a carcinoma.

    tissue.py   architecture: a 3-D model of crypts, layers, vessels and glands cut by a slightly tilted plane
    cells.py    which cell sits where, found by dart throwing with mutual exclusion
    raster.py   stain density of a tile in one or three depth layers
    slide.py    tile cache with look-ahead while panning
    optics.py   dyes to colour, focus, dirt, lamp and sensor

Channels: mode 0 "H-and-E" (RGB), mode 1 "hematoxylin" and mode 2 "eosin" (the same section after digital stain
separation). All three come from the same stain densities, and so do the ground-truth masks.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, rgb_to_beer_lambert_absorb
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from . import cells as C
from . import optics as O
from . import raster as R
from . import tissue as T
from .slide import GRADES, Slide

TISSUE_TYPES = {
    "glandular": {"description": "Mucosa: crypts cut in all directions, lamina propria"},
    "epithelium": {"description": "Luminal surface: columnar surface epithelium and crypt mouths"},
    "connective": {"description": "Submucosa: wavy collagen bundles, vessels, ganglia"},
    "adipose": {"description": "Fat lobule in the submucosa"},
    "mixed": {"description": "Crypt bases, muscularis mucosae, submucosa and fat in one view"},
}

_IMMUNE = (C.K_LYMPHO, C.K_PLASMA, C.K_EOS, C.K_MACRO, C.K_NEUTRO)


class HistologySim(SimBase):
    """H&E stained tissue section.

    Parameters
    ----------
    tissue_type : str
        Where the stage is parked: "glandular", "epithelium", "connective", "adipose" or "mixed".
    world_size : int
        Side of the square (um) around the parking position that the ground truth describes. The slide itself goes on
        in all directions until the tissue ends.
    n_nuclei : int
        Cellularity of the connective tissue; 200 is ordinary mucosa, more means a denser infiltrate.
    internal_scale : int
        Finest rendering is ``2 * internal_scale`` pixels per um (4: sharp up to 100x).
    seed : int
        Another seed is another patient: other tissue, other staining batch.
    grade : int
        0 normal, 1 adenoma with low-grade dysplasia, 2 moderately and 3 poorly differentiated adenocarcinoma.
    """

    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False
    free_pan: bool = True

    # blur (camera px per um of defocus) once an object is out of the depth of field
    _FOCUS_SLOPE = {10: 0.42, 20: 0.85, 40: 1.5, 100: 3.4}
    # CPU time (s) that a frame may take including the work done ahead, while the stage moves and while it rests
    FRAME_S = (0.034, 0.020)

    def __init__(
        self,
        tissue_type: str = "glandular",
        world_size: int = 512,
        n_nuclei: int = 200,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        internal_scale: int = 4,
        grade: int = 0,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # hematoxylin
                ("mVenus(515/527)", "CYAN"): 2,        # eosin
            },
        )
        self.tissue_type = tissue_type if tissue_type in TISSUE_TYPES else "glandular"
        self.n_nuclei = n_nuclei
        self._seed = seed
        self.grade = max(0, min(max(GRADES), int(grade)))
        self.rgb_mode = True

        # modular rig: H&E brightfield plus phase / DIC / darkfield of the same tissue
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 182.0
        self._sample_fluorophores = [
            SampleFluorophore("hematoxylin", 1, "SCFP2", relative_brightness=2.4),
            SampleFluorophore("eosin", 2, "mVenus", relative_brightness=1.25),
        ]
        self._tx_fields_cache: tuple | None = None

        # the finite resolution of the lens; everything else is applied to the stain density
        p = OpticalPipeline(psf_sigma=0.45, rng_seed=seed + 17)
        self._pipeline = {0: p, 1: p, 2: p}

        cellularity = float(np.clip((max(1, n_nuclei) / 200.0) ** 0.5, 0.4, 1.6))
        self.slide = Slide(seed, self.grade, cellularity, fat={"adipose": 420.0, "mixed": 230.0}.get(self.tissue_type, 170.0),
                           no_fat=280.0 if self.tissue_type == "connective" else 0.0)
        self._home = self._parking_position()
        self.slide.P[T.P_HX], self.slide.P[T.P_HY] = self._home
        rng = np.random.default_rng(seed + 2024)
        self._stain = O.stain_matrix(rng)
        self._bubble = (float(rng.uniform(150, 420) * rng.choice([-1, 1])), float(rng.uniform(95, 150)))
        self._sensor_rng = np.random.default_rng(seed + 104729)
        self._flat: dict[tuple[int, int], np.ndarray] = {}
        self._noise: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._od_cache: tuple | None = None
        self._pic_cache: dict[int, tuple] = {}
        self._last_place: tuple[int, np.ndarray] | None = None
        self._frame_start = 0.0
        self._motion = (0.0, 0.0)
        self._world: dict | None = None

    # ── where are we on the slide ─────────────────────────────────────────

    def _parking_position(self) -> np.ndarray:
        """Slide coordinates (um) of the centre of the world."""
        s = self.slide
        x = 0.0
        if self.tissue_type == "epithelium":
            # where the crypts are cut most nearly lengthwise the surface is easiest to read
            xs = np.arange(-900.0, 901.0, 20.0)
            x = float(xs[np.argmin([s.tilt(v) for v in xs])])
            y = s.muscle_y(x) - s.P[T.P_T0] / np.cos(s.tilt(x)) + 95.0
        elif self.tissue_type == "connective":
            y = s.muscle_y(0.0) + 285.0
        elif self.tissue_type == "adipose":
            y = s.muscle_y(0.0) + 330.0
        elif self.tissue_type == "mixed":
            y = s.muscle_y(0.0) + 55.0
        else:
            y = 0.0
        return np.array([x, y])

    def _view(self) -> tuple[float, float, float]:
        """Corner of the current field of view on the slide and its width (um)."""
        fov = float(self._FOV_MAP.get(self.current_objectiv, min(512, self.width)))
        off = np.asarray(self.camera_offset, float) + self._drift_accumulator
        cx = off[0] + 0.5 * self.viewport_width - 0.5 * self.width + self._home[0]
        cy = off[1] + 0.5 * self.viewport_height - 0.5 * self.height + self._home[1]
        return cx - 0.5 * fov, cy - 0.5 * fov * self.viewport_height / self.viewport_width, fov

    def _level(self) -> tuple[int, int]:
        """Tile resolution (px/um) and number of depth layers for the current objective."""
        cam = self.viewport_width / self._view()[2]
        want = cam if self.current_objectiv >= 40 else 1.9 * cam
        level = next((k for k in (2, 4, 8) if k >= want - 1e-6), 8)
        return min(level, max(2, 2 * int(self.internal_scale))), 3 if self.current_objectiv >= 40 else 1

    # ── stain density of the view ─────────────────────────────────────────

    def _layers(self) -> tuple[np.ndarray, int]:
        """Depth layers of the view at tile resolution, uint16 ``(nl, h, w, 3)`` with a border of ``pad`` pixels."""
        x0, y0, fov = self._view()
        level, nl = self._level()
        s = fov / self.viewport_width * level                  # tile pixels per camera pixel
        w, h = int(round(self.viewport_width * s)), int(round(self.viewport_height * s))
        if w > self.viewport_width:
            return self.slide.density(x0, y0, w, h, level, nl), 0
        pad = 4
        x, y = np.floor(x0 * level) - pad, np.floor(y0 * level) - pad
        return self.slide.density(x / level, y / level, w + 2 * pad, h + 2 * pad, level, nl), pad

    def _to_camera(self, img: np.ndarray, pad: int) -> np.ndarray:
        """Bring a picture at tile resolution, as :meth:`_layers` cut it out, on to the pixels of the camera."""
        W, H = self.viewport_width, self.viewport_height
        if pad == 0:
            return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        # place it to a fraction of a pixel, so that a slowly driven stage glides instead of stepping
        x0, y0, _ = self._view()
        level, _ = self._level()
        img = O.shifted(img, x0 * level - np.floor(x0 * level), y0 * level - np.floor(y0 * level))
        img = img[pad:-pad, pad:-pad]
        return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)

    def _defocus_onto(self, out: np.ndarray, a: np.ndarray, dz: np.ndarray, scale: float = 1.0) -> None:
        """Add layer ``a`` to ``out``, blurred by its local distance ``dz`` (coarse map, um) from the focal plane.

        scale: pixels of the layer per camera pixel.
        """
        obj = self.current_objectiv
        half = 0.5 * self._dof_table.get(obj, 6.0) * (0.8 if obj >= 40 else 0.55)
        # rounded onset: nothing snaps when the focus knob is turned slowly
        s = self._FOCUS_SLOPE.get(obj, 0.5) * (np.sqrt(dz * dz + half * half) - half) * self.viewport_width / 512.0
        s *= scale
        lo, hi = float(s.min()), float(min(s.max(), 40.0))
        lo = min(lo, hi)
        if hi < 0.25:
            out += a
        elif hi - lo < 0.30:
            out += fast_blur(a, 0.5 * (lo + hi))
        else:
            w = np.clip((s - lo) / (hi - lo), 0, 1).astype(np.float32)
            w = cv2.resize(w, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
            O.add_blend(out, fast_blur(a, lo), fast_blur(a, hi), w)

    def _density_view(self) -> tuple[np.ndarray, np.ndarray]:
        """The view as the lens sees it, focus applied: stain density ``(h, w, 3)`` and colourless dirt ``(h, w)``."""
        focus = float(self.focal_plane - self.tissue_z)
        x0, y0, fov = self._view()
        key = (round(x0, 4), round(y0, 4), self.current_objectiv, round(focus, 4), self.viewport_width, self.viewport_height)
        if self._od_cache is not None and self._od_cache[0] == key:
            return self._od_cache[1:]
        W, H = self.viewport_width, self.viewport_height
        q = fov / W
        raw, pad = self._layers()
        nl = len(raw)
        g = np.linspace(0, 1, 7)
        height = np.array([[O.surface_height(x0 + u * W * q, y0 + v * H * q, self.slide.tex) for u in g] for v in g])
        if nl == 1:
            sharp = self._to_camera(raw[0], pad).astype(np.float32)
            sharp *= np.float32(1.0 / R.OD_SCALE)
            od = np.zeros_like(sharp)
            self._defocus_onto(od, sharp, focus - height)
        else:
            od = np.zeros(raw.shape[1:], np.float32)
            layer = np.empty_like(od)
            scale = (raw.shape[2] - 2 * pad) / W
            for k in range(nl):
                np.multiply(raw[k], np.float32(1.0 / R.OD_SCALE), out=layer, casting="unsafe")
                self._defocus_onto(od, layer, focus - (k - 1) * R.THICK / 3.0 - height, scale)
            od = np.ascontiguousarray(self._to_camera(od, pad))
        spread = self._FOCUS_SLOPE.get(self.current_objectiv, 0.5) * q
        grey = np.zeros((H, W), np.float32)
        O.draw_dirt(od, grey, x0, y0, q, focus, spread, self._seed + 4000, self.slide.tex)
        bx, br = self._bubble
        by = self._bubble_y()
        if abs(x0 + 0.5 * fov - bx) < fov + 1.5 * br and abs(y0 + 0.5 * fov - by) < fov + 1.5 * br:
            O.draw_bubble(grey, x0, y0, q, bx, by, br, focus, self.slide.tex)
        self._od_cache = (key, od, grey)
        obj, here = self.current_objectiv, np.array([x0, y0])
        if self._last_place is not None and self._last_place[0] == obj:
            m = here - self._last_place[1]
            if np.hypot(*m) < 0.5 * fov:
                self._motion = (float(m[0]), float(m[1]))
        self._last_place = (obj, here)
        return od, grey

    def _bubble_y(self) -> float:
        """The bubble floats over bare glass, off the luminal surface of the mucosa."""
        s = self.slide
        x = self._bubble[0]
        return s.muscle_y(x) - s.P[T.P_T0] / np.cos(s.tilt(x)) - 1.25 * self._bubble[1] - 190.0

    # ── picture ───────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Noise-free RGB picture of the view for channel ``mode`` at the default exposure."""
        self._frame_start = time.thread_time()
        od, grey = self._density_view()
        key = self._od_cache[0]
        hit = self._pic_cache.get(mode)
        if hit is not None and hit[0] == key:
            return hit[1].copy()
        H, W = od.shape[:2]
        if (H, W) not in self._flat:
            self._flat[(H, W)] = O.flat_field(H, W, self._seed)
        vec = self._stain.copy()
        if mode == 1:
            vec[1:] = 0.0
        elif mode == 2:
            vec[0] = 0.0
        out = np.empty((H, W, 3), np.uint8)
        O.develop(od, grey, vec, O.HE_I0, self._flat[(H, W)], O._EXP, out)
        self._pic_cache[mode] = (key, out)
        return out.copy()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """The renderer already works on the field of view."""
        return full

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Focus is part of the renderer (every depth layer has its own)."""
        return img

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Linear exposure (50 ms at intensity 1 is a well exposed picture) and sensor noise."""
        h, w = viewport.shape[:2]
        gain = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if (h, w) not in self._noise:
            self._noise[(h, w)] = O.noise_tiles(h, w, np.random.default_rng(self._seed + 9))
        pos, neg = self._noise[(h, w)]
        oy, ox = (int(v) for v in self._sensor_rng.integers(0, (h + 1, w + 1)))
        pos, neg = pos[oy:oy + h, ox:ox + w], neg[oy:oy + h, ox:ox + w]
        if gain <= 1e-6:
            out = cv2.convertScaleAbs(pos, alpha=0.4)
        else:
            out = viewport if abs(gain - 1.0) < 1e-6 else cv2.convertScaleAbs(viewport, alpha=gain)
            if gain >= 0.5:
                out = cv2.subtract(cv2.add(out, pos), neg)
            else:
                s = 0.4 + 0.6 * float(np.sqrt(gain))        # less light, less shot noise
                out = cv2.addWeighted(cv2.addWeighted(out, 1.0, pos, s, 0.0), 1.0, neg, -s, 0.0)
        self._look_ahead()
        return out

    def _look_ahead(self) -> None:
        """Spend what is left of this frame's time on what the stage will show next."""
        x0, y0, fov = self._view()
        level, nl = self._level()
        moving = np.hypot(*self._motion) > 1e-3 * fov
        end = self._frame_start + self.FRAME_S[0 if moving else 1]
        self.slide.prefetch(x0, y0, int(fov * level), int(fov * level * self.viewport_height / self.viewport_width),
                            level, nl, self._motion, 1 if moving else 2, lambda: time.thread_time() > end)
        self._motion = (0.6 * self._motion[0], 0.6 * self._motion[1])

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """True RGB uint8 output."""
        if viewport.ndim == 2:
            return np.stack([viewport] * 3, axis=-1)
        return viewport

    # ── modular rig (phase, DIC, darkfield, fluorescence of the dyes) ─────

    def _sharp_density(self) -> np.ndarray:
        """In-focus density of the view; the rig's own optics add the defocus."""
        raw, pad = self._layers()
        return self._to_camera(raw.sum(0, dtype=np.float32) / np.float32(R.OD_SCALE), pad)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Absorption of the dyes plus refraction and scatter of the tissue itself."""
        key = (self._view(), self.current_objectiv, self.viewport_width, self.viewport_height)
        if self._tx_fields_cache is not None and self._tx_fields_cache[0] == key:
            return self._tx_fields_cache[1]
        od = self._sharp_density()
        od_h, od_e = od[..., 0], od[..., 1] + od[..., 2]
        rgb = np.exp(-np.einsum("hwd,dc->hwc", od, self._stain)) * O.HE_I0
        opd = np.clip(0.38 * od_e + 0.48 * od_h, 0.0, 1.25).astype(np.float32)
        absorb = np.clip(0.12 * od_e + 0.18 * od_h, 0.0, 0.36).astype(np.float32)
        tot = od_e + 1.1 * od_h
        # high-angle scatter comes from sharp refractive steps (chromatin, membranes, red cells), not from bulk stain
        fine = np.abs(tot - cv2.GaussianBlur(tot, (0, 0), 1.8))
        scatter = np.clip(np.maximum(fine - 0.10, 0.0) * 0.8, 0.0, 0.85).astype(np.float32)
        field = OpticalPathField(
            opd=opd, absorb=absorb, scatter=scatter,
            rgb_absorb=rgb_to_beer_lambert_absorb(rgb.astype(np.float32), float(O.HE_I0.max())),
            scale=float(self.current_objectiv) / 10.0)
        self._tx_fields_cache = (key, field)
        return field

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Emission of hematoxylin (mode 1) or eosin (mode 2) on a dark background."""
        if mode_id not in (1, 2):
            return np.zeros((self.viewport_height, self.viewport_width), np.float32)
        od = self._sharp_density()
        v = od[..., 0] * 165.0 if mode_id == 1 else (od[..., 1] + od[..., 2]) * 185.0
        return np.clip(v, 0.0, 245.0).astype(np.float32)

    # ── ground truth ──────────────────────────────────────────────────────

    def _visible_region_world(self) -> tuple[float, float, float, float]:
        """Field of view in world coordinates: x0, y0, width, height."""
        x0, y0, fov = self._view()
        ox, oy = self._home - 0.5 * np.array([self.width, self.height])
        return x0 - ox, y0 - oy, fov, fov * self.viewport_height / self.viewport_width

    def _nuclei_in(self, x0: float, y0: float, w: float, h: float) -> np.ndarray:
        """Nuclei with their centre in a rectangle of the slide; lobes of one nucleus count once."""
        a = self.slide.objects(x0, y0, x0 + w, y0 + h, 1, 0.0)
        return a[(a[:, C.N_FLAG].astype(int) & C.FL_LOBE) == 0]

    def _describe_world(self) -> dict:
        """Everything the ground truth needs about the world square, computed on first use."""
        if self._world is not None:
            return self._world
        x0, y0 = self._home - 0.5 * np.array([self.width, self.height])
        n = int(np.ceil(max(self.width, self.height) / 4.0))
        maps = {k: np.zeros((n, n), np.float32) for k in ("b", "lum", "h", "fat", "tum", "wm")}
        planes = dict(b=T.F_B, lum=T.F_LUM, h=T.F_H, fat=T.F_FAT, tum=T.F_TUM, wm=T.F_WM)
        ves = {}
        for j in range(n):
            for i in range(n):
                x, y = x0 + 4.0 * i + 2.0, y0 + 4.0 * j + 2.0
                cx, cy = int(np.floor(x / T.CHUNK)), int(np.floor(y / T.CHUNK))
                s = self.slide.scene(cx, cy)
                gx = int((x - cx * T.CHUNK + T.MARGIN) / T.GRID)
                gy = int((y - cy * T.CHUNK + T.MARGIN) / T.GRID)
                for k, p in planes.items():
                    maps[k][j, i] = s[0][p, gy, gx]
                if (cx, cy) not in ves:
                    ves[(cx, cy)] = s[4]
        v = np.unique(np.concatenate(list(ves.values())), axis=0)
        v = v[(v[:, 0] >= x0) & (v[:, 0] < x0 + self.width) & (v[:, 1] >= y0) & (v[:, 1] < y0 + self.height)]

        def blobs(m, amin):
            k, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
            return int((st[1:, cv2.CC_STAT_AREA] >= amin).sum())

        lumen = maps["lum"] > 0
        # the gut lumen is the one large empty area above the muscle; crypt lumina are far smaller
        surface = blobs(cv2.dilate((lumen & (maps["h"] > 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, 1250)
        fat = maps["fat"] > 0
        self._world = dict(
            origin=(x0, y0), maps=maps,
            nuclei=self._nuclei_in(x0, y0, self.width, self.height),
            n_glands=blobs((maps["b"] > 0), 20),
            n_vessels=int((v[:, 7] != T.VES_NERVE).sum()),
            n_adipocytes=int(round(fat.sum() * 16.0 / 56.0**2)),
            n_epithelia=surface,
            n_necrosis=blobs(lumen & (maps["tum"] > 0.5), 12),
        )
        return self._world

    def get_ground_truth(self) -> dict:
        """Counts for the world square and for the current field of view."""
        d = self._describe_world()
        nu = d["nuclei"]
        kind, flag = nu[:, C.N_KIND].astype(int), nu[:, C.N_FLAG].astype(int)
        n = len(nu)
        immune = np.isin(kind, _IMMUNE)
        area = np.pi * nu[:, C.N_A] * nu[:, C.N_B]
        mitotic = int(((flag & C.FL_MITOTIC) > 0).sum())
        vx, vy, vw, vh = self._visible_region_world()
        ox, oy = d["origin"]
        out = {
            "tissue_type": self.tissue_type,
            "grade": self.grade,
            "n_nuclei": int(n - immune.sum()),
            "n_nuclei_total": int(n),
            "n_stromal_infiltrate": int(immune.sum()),
            "n_visible": int(len(self._nuclei_in(vx + ox, vy + oy, vw, vh))),
            "n_mitotic": mitotic,
            "mitotic_index": round(mitotic / max(1, n), 4),
            "n_apoptotic": int(((flag & C.FL_APOPTOTIC) > 0).sum()),
            "n_glands": d["n_glands"],
            "n_vessels": d["n_vessels"],
            "n_adipocytes": d["n_adipocytes"],
            "n_epithelia": d["n_epithelia"],
            "mean_nuclear_area_px": round(float(area.mean()), 1) if n else 0.0,
            "nuclear_area_cv": round(float(area.std() / max(area.mean(), 1e-6)), 3) if n > 1 else 0.0,
            "n_necrosis_patches": d["n_necrosis"],
            "n_lymphocytes": int((kind == C.K_LYMPHO).sum()),
            "n_plasma_cells": int((kind == C.K_PLASMA).sum()),
            "n_eosinophils": int((kind == C.K_EOS).sum()),
        }
        if self.tissue_type == "mixed":
            m = d["maps"]
            sub = m["h"] < -m["wm"]
            out["regions"] = []
            for name, mask in (("glandular", m["h"] > m["wm"]), ("connective", sub & (m["fat"] <= 0)), ("adipose", m["fat"] > 0)):
                yy, xx = np.nonzero(mask)
                if len(yy) > 50:
                    out["regions"].append((name, (int(4 * xx.min()), int(4 * yy.min()), int(4 * xx.max() + 4), int(4 * yy.max() + 4))))
        return out

    def get_nuclear_morphometry(self) -> dict:
        """Size and shape statistics of the nuclei in the current field of view."""
        obj = self.current_objectiv
        zoom = self.viewport_width / self._view()[2]
        vx, vy, vw, vh = self._visible_region_world()
        ox, oy = self._describe_world()["origin"]
        nu = self._nuclei_in(vx + ox, vy + oy, vw, vh)
        n = len(nu)
        major, minor = np.maximum(nu[:, C.N_A], nu[:, C.N_B]), np.minimum(nu[:, C.N_A], nu[:, C.N_B])
        area = np.pi * major * minor * zoom**2
        elong = major / np.maximum(minor, 1e-6)
        epi = nu[:, C.N_KIND].astype(int) == C.K_EPI

        def mean(a):
            return float(a.mean()) if len(a) else 0.0

        out = {
            "n_visible": n,
            "objective": obj,
            "zoom": zoom,
            "mean_area_px": mean(area),
            "std_area_px": float(area.std()) if n else 0.0,
            "mean_elongation": mean(elong),
            "fraction_elongated": mean((elong > 1.5).astype(float)),
            "n_mitotic_visible": int(((nu[:, C.N_FLAG].astype(int) & C.FL_MITOTIC) > 0).sum()),
            "n_epithelial": int(epi.sum()),
            "n_stromal": int((~epi).sum()),
        }
        if epi.any():
            out["mean_area_epithelial"] = mean(area[epi])
            out["mean_elong_epithelial"] = mean(elong[epi])
        if (~epi).any():
            out["mean_area_stromal"] = mean(area[~epi])
            out["mean_elong_stromal"] = mean(elong[~epi])
        return out

    def get_nuclei_labels(self) -> np.ndarray:
        """Instance mask of the nuclei in the current field of view: int32 ``(h, w)``, 0 is background."""
        x0, y0, fov = self._view()
        q = fov / self.viewport_width
        out = np.zeros((self.viewport_height, self.viewport_width), np.int32)
        nu = self.slide.objects(x0, y0, x0 + fov, y0 + self.viewport_height * q, 1, 14.0)
        R.label_nuclei(x0, y0, q, nu, len(nu), self.slide.tex, out)
        return out

    def get_gland_mask(self) -> np.ndarray:
        """Glands (epithelium with its lumen) in the current field of view as a bool ``(h, w)`` mask."""
        x0, y0, fov = self._view()
        q = fov / self.viewport_width
        g = np.zeros((self.viewport_height, self.viewport_width), np.uint8)
        T.gland_mask(x0, y0, q, self.slide.P, self.slide.tab, self.slide.tex, g)
        return g.astype(bool)
