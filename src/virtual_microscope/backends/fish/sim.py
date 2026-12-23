"""Fixed adherent cells hybridised for two-colour smFISH, seen in 3-D.

The specimen (:mod:`culture`), its labelled molecules (:mod:`probes`) and the
microscope (:mod:`optics`) are separate. The cells are dead and fixed, so
nothing moves; what a student explores is depth, magnification and colour, and
the chemistry: probes can be washed off and hybridised again.

A clean frame is rendered once per view (stage, focus, objective, channel) and
kept; only photon and camera noise are drawn anew for every exposure.
"""

from __future__ import annotations

from collections import OrderedDict

import cv2
import numpy as np

from virtual_microscope.base.sim_base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, hot_pixels
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline, zernike_to_psf_params
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from . import optics
from .culture import PLANE_Z, SHAPE_PPU, Z_GLASS, Culture
from .probes import GREEN, MRNA, RED, SPECK, Hybridisation

PHASE, DAPI, MEMBRANE, FISH_RED, FISH_GREEN = range(5)

# emission wavelengths (µm)
_WAVELENGTH = {DAPI: 0.46, MEMBRANE: 0.61, FISH_RED: 0.58, FISH_GREEN: 0.52}

# grey values at 50 ms: peak of one mRNA in focus, and 1 µm of cytoplasm
_SPOT_GAIN = {10: 32.0, 20: 78.0, 40: 150.0, 100: 185.0}
_CYTO_GAIN = {10: 7.5, 20: 9.0, 40: 10.5, 100: 10.0}

# best-focus height of the two layers that carry diffuse cytoplasmic light
_Z_LOW, _Z_HIGH = Z_GLASS + 0.5, Z_GLASS + 2.4

# blue light focuses a little deeper than the rest (residual axial colour)
_DAPI_SHIFT = 0.5

# glow of mounting medium and loose dye, shaped by the lamp and nothing else
_MEDIUM = {PHASE: 0.0, DAPI: 1.4, MEMBRANE: 2.2, FISH_RED: 2.4, FISH_GREEN: 3.2}

_OFFSET = 5.0         # camera baseline


class FishSim(SimBase):
    """Two-colour smFISH in a fixed monolayer with exact per-cell ground truth."""

    continuous = True
    instrument_class = "compound_microscope"
    supports_transmitted = True
    world_pixel_size_um = 1.0
    wellplate_tiling: str | None = "toroidal"

    def __init__(self, n_cells: int = 40, width: int = 512, height: int = 512,
                 viewport_width: int = 512, viewport_height: int = 512, seed: int = 42,
                 internal_scale: int = 4, locus_copies: int = 2,
                 amplified_fraction: float = 0.20, deleted_fraction: float = 0.10,
                 amplified_copies_range: tuple[int, int] = (5, 10)):
        super().__init__(width=width, height=height, viewport_width=viewport_width,
                         viewport_height=viewport_height, seed=seed, internal_scale=internal_scale,
                         mode_map={("SCFP2(434/474)", "UV"): DAPI,
                                   ("mScarlet3(569/592)", "GREEN"): MEMBRANE})
        self.seed = int(seed)
        self.n_cells = int(n_cells)
        self._extra_channels = {
            FISH_RED: {"name": "fish", "filter": "mRFP1-Q66T(549/570)", "led": "GREEN"},
            FISH_GREEN: {"name": "fish-green", "filter": "TagGFP2(483/506)", "led": "BLUE"},
        }
        self._fish_mode_id, self._fish_green_mode_id = FISH_RED, FISH_GREEN
        self._sample_fluorophores = [
            SampleFluorophore("dapi", DAPI, "DAPI", relative_brightness=1.45),
            SampleFluorophore("oncogene", FISH_RED, "mRFP1-Q66T", relative_brightness=1.25),
            SampleFluorophore("housekeeping", FISH_GREEN, "TagGFP2", relative_brightness=1.10),
        ]
        self._register_modality_profiles({
            "confocal": {"psf": "confocal"}, "lattice_lightsheet": {"psf": "confocal"},
            "sted_burst": {"psf": "sted"},
        })
        self.stage_drift_angle = 0.0

        self._probe_design = dict(locus_copies=locus_copies, amplified_fraction=amplified_fraction,
                                  deleted_fraction=deleted_fraction,
                                  amplified_copies_range=amplified_copies_range)
        self._new_slide()
        # chemistry: concentration of strip / probe solution over the cells and
        # the fraction of binding sites that carry a probe
        self._strip = self._probe = 0.0
        self.occupancy = 1.0

        self._camera_rng = np.random.default_rng(self.seed + 73019)
        chip = np.random.default_rng(40961)            # the camera, same for every slide
        self._fixed_pattern = (_OFFSET + chip.normal(0, 0.35, (viewport_height, viewport_width))
                               + chip.normal(0, 0.22, (1, viewport_width))).astype(np.float32)
        self._dose = np.zeros((5, self.height // 2, self.width // 2), np.float32)
        self._ao = OpticalPipeline(psf_sigma=1.0)

    # ── specimen ─────────────────────────────────────────────────────────

    def _new_slide(self) -> None:
        """Grow, fix and hybridise the culture that belongs to ``self.seed``."""
        self.culture = Culture(self.n_cells, self.width, self.height, self.internal_scale, self.seed)
        self._layers = self._build_pyramid()
        self.enable_fish_probes(**self._probe_design)

    def _build_pyramid(self) -> dict:
        """World layers at every magnification, finest first."""
        c = self.culture
        self._unit: dict[str, float] = {}
        out: dict[str, list[tuple[float, np.ndarray]]] = {}
        for name in ("cyto_low", "cyto_high", "mem_low", "mem_high", "phi"):
            raw, p = getattr(c, name), float(c.ppu)
            delattr(c, name)
            # 16-bit storage: a well plate keeps many of these worlds in memory
            self._unit[name] = max(float(raw.max()), 1e-6) / 65535.0
            im = np.rint(np.maximum(raw, 0) / self._unit[name]).astype(np.uint16)
            levels = [(p, im)]
            while p > 1:
                im, p = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), p / 2
                levels.append((p, im))
            out[name] = levels
        # nuclear stacks: ten planes at 100x and 40x, merged where depth of field allows
        for cell in c.cells:
            s8 = cell.nucleus.stack.astype(np.float32)
            half = [cv2.resize(p, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for p in s8]
            quarter = [cv2.resize(sum(half[a:b]), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                       for a, b in ((0, 3), (3, 7), (7, 10))]
            tiny = [cv2.resize(sum(quarter), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)]
            cell.planes = {8: (cell.nucleus.stack, PLANE_Z),
                           4: (np.stack(half).astype(np.uint8), PLANE_Z),
                           2: (np.stack(quarter), np.array([PLANE_Z[1], PLANE_Z[4:6].mean(), PLANE_Z[8]])),
                           1: (np.stack(tiny), np.array([PLANE_Z[2]]))}
        return out

    def enable_fish_probes(self, core=None, locus_copies: int = 2, amplified_fraction: float = 0.20,
                           deleted_fraction: float = 0.10, amplified_copies_range=(5, 10), **_) -> int:
        """Hybridise the culture with a new draw of expression levels.

        ``locus_copies`` is the normal gene copy number; ``amplified_fraction`` of
        the cells carry ``amplified_copies_range`` copies of the red gene,
        ``deleted_fraction`` have lost one or all of them. Returns the mode id
        of the red channel.
        """
        self.hybrid = Hybridisation(self.culture, self.seed, locus_copies, amplified_fraction,
                                    deleted_fraction, amplified_copies_range)
        self._frames: OrderedDict = OrderedDict()
        return FISH_RED

    # ── time: only chemistry and drift, the cells are fixed ──────────────

    def _reagent(self) -> str:
        """Which solution is flowing: '' | 'wash' | 'probe'."""
        for dev in ("Fluidics", "Perfusion"):
            label = str((self.state_devices.get(dev) or {}).get("label", "")).lower()
            if label in ("wash", "probe"):
                return label
        return ""

    def step(self, dt: float = 1.0) -> None:
        """Advance the clock. Washing strips probes, probe solution restores them."""
        if dt > 0:
            reagent = self._reagent()
            left = float(dt)
            while left > 1e-9:
                h = min(left, 0.25)
                # exact relaxation of the solution over the cells (exchange ~2 s) ...
                k = 1.0 - np.exp(-h / 2.0)
                self._strip += k * ((reagent == "wash") - self._strip)
                self._probe += k * ((reagent == "probe") - self._probe)
                # ... and first-order loss / binding of probes (~8 s)
                off, on = 0.13 * self._strip, 0.15 * self._probe
                rate = off + on
                if rate > 1e-6:
                    self.occupancy += (on / rate - self.occupancy) * (1.0 - np.exp(-rate * h))
                left -= h
                if rate <= 1e-6 and not reagent:
                    break
            self._drift(dt)
        self._time += dt

    def fast_forward(self, dt: float) -> None:
        """Catch up after a visit to another well: :meth:`step` is exact for any ``dt``."""
        self.step(max(float(dt), 0.0))

    def _drift(self, dt: float) -> None:
        self._accumulate_z_drift(dt)
        if self.stage_drift_rate > 0:
            a = self.stage_drift_angle
            self._drift_accumulator += self.stage_drift_rate * dt * np.array([np.cos(a), np.sin(a)])
        if self.stage_drift_noise > 0:
            self._drift_accumulator += self.rng.normal(0, self.stage_drift_noise * np.sqrt(dt), 2)

    # ── view ─────────────────────────────────────────────────────────────

    def _view(self) -> tuple[float, float, float]:
        """(x0, y0, px per µm) of the camera, snapped to whole camera pixels."""
        b = self._viewport_bounds(clamp=False)
        return round(b.x0 * b.scale) / b.scale, round(b.y0 * b.scale) / b.scale, b.scale

    def _layer(self, name: str) -> np.ndarray:
        """A world layer cropped (and wrapped) to the camera."""
        x0, y0, s = self._view()
        ih, iw = self.viewport_height, self.viewport_width
        p, im = min((lv for lv in self._layers[name] if lv[0] >= s), key=lambda lv: lv[0],
                    default=self._layers[name][0])
        h, w = im.shape
        if p >= s:        # pyramid level matches the camera
            iy = (int(round(y0 * p)) + np.arange(ih)) % h
            ix = (int(round(x0 * p)) + np.arange(iw)) % w
            return im[iy][:, ix].astype(np.float32) * np.float32(self._unit[name])
        f = s / p         # 100x: interpolate the finest level
        fx, fy = np.floor(x0 * p) - 2, np.floor(y0 * p) - 2
        iy = (int(fy) + np.arange(int(ih / f) + 6)) % h
        ix = (int(fx) + np.arange(int(iw / f) + 6)) % w
        m = np.float32([[1 / f, 0, x0 * p - fx], [0, 1 / f, y0 * p - fy]])
        return cv2.warpAffine(im[iy][:, ix].astype(np.float32) * np.float32(self._unit[name]), m, (iw, ih), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)

    def _to_px(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World µm -> camera px, choosing the periodic image nearest to the view."""
        x0, y0, s = self._view()
        cx, cy = x0 + 0.5 * self.viewport_width / s, y0 + 0.5 * self.viewport_height / s
        c = self.culture
        dx, dy = c.wrap(x - cx, y - cy)
        return (dx + cx - x0) * s, (dy + cy - y0) * s

    def _points(self, x, y, z, amp, mode: int) -> np.ndarray:
        psf = optics.psf_table(self.current_objectiv, _WAVELENGTH[mode],
                               self._active_modality_profile().get("psf", "widefield"))
        px, py = self._to_px(np.asarray(x), np.asarray(y))
        dz = np.asarray(z) + self.tissue_z - self.focal_plane
        return optics.splat_points((self.viewport_height, self.viewport_width), px, py, dz,
                                   np.asarray(amp), psf)

    def _section(self, dz: float) -> float:
        """Light kept from a layer ``dz`` µm out of focus (1 in widefield)."""
        if self._active_modality_profile().get("psf", "widefield") == "widefield":
            return 1.0
        return float(np.exp(-0.5 * (dz / 0.9) ** 2))

    def _thin(self, name: str, z: float, base: float = 0.0, depth: float = 0.55) -> np.ndarray:
        """A layer ``depth`` µm thick to either side of ``z``: while focus is inside
        it, some of it is always sharp."""
        dz = z + self.tissue_z - self.focal_plane
        dz = np.sign(dz) * (np.hypot(max(abs(dz) - depth, 0.0), 0.15) - 0.15)
        return self._section(dz) * optics.blur_layer(self._layer(name), self.current_objectiv, dz, base)

    # ── channels (clean photon images, grey values at 50 ms) ─────────────

    def _clean(self, mode: int) -> np.ndarray:
        """Noise-free image of ``mode`` for the current view, cached."""
        key = (mode, self.current_objectiv, self._view(), round(self.focal_plane - self.tissue_z, 3),
               round(self.occupancy, 3), self._active_modality_profile().get("psf"))
        hit = self._frames.get(key)
        if hit is None:
            hit = {PHASE: self._render_phase, DAPI: self._render_dapi, MEMBRANE: self._render_membrane,
                   }.get(mode, self._render_fish)(mode)
            self._frames[key] = hit
            while len(self._frames) > 10:
                self._frames.popitem(last=False)
        self._frames.move_to_end(key)
        return hit

    def _render_fish(self, mode: int) -> np.ndarray:
        obj = self.current_objectiv
        ch = RED if mode == FISH_RED else GREEN
        sp, gr, de = self.hybrid.spots[ch], self.hybrid.granules, self.culture.debris
        gain = _SPOT_GAIN.get(obj, 100.0)
        bound = np.clip(self.occupancy, 0, 1) ** (1.0 / sp.grip)
        # hybridised molecules lose their probes in a wash, stuck specks hardly do
        amp = sp.amp * np.where(sp.kind == SPECK, 0.6 + 0.4 * bound, bound)
        x = np.r_[sp.x, gr[:, 0], de[:, 0]]
        y = np.r_[sp.y, gr[:, 1], de[:, 1]]
        z = np.r_[sp.z, gr[:, 2], de[:, 2]]
        img = gain * self._points(x, y, z, np.r_[amp, gr[:, 3 + ch], de[:, 3 + ch]], mode)
        # loose probe and autofluorescence fill the cytoplasm
        diffuse = self._thin("cyto_low", _Z_LOW) + self._thin("cyto_high", _Z_HIGH)
        level = _CYTO_GAIN.get(obj, 7.0) * ((0.45 + 0.55 * self.occupancy) if ch == RED else (0.65 + 0.45 * self.occupancy))
        img += level * diffuse
        return self._haze(img, 0.05)

    def _render_dapi(self, mode: int) -> np.ndarray:
        x0, y0, s = self._view()
        obj = self.current_objectiv
        h, w = self.viewport_height, self.viewport_width
        img = np.zeros((h, w), np.float32)
        lev = int(s) if int(s) in (1, 2, 4, 8) else 8
        base = float(np.hypot(0.21 * 0.46 / optics.OBJECTIVES.get(obj, (1.0, 0))[0] * s, 0.6))
        cul = self.culture
        cx, cy = x0 + 0.5 * w / s, y0 + 0.5 * h / s
        focus = self.focal_plane + _DAPI_SHIFT - self.tissue_z
        for cell in cul.cells:
            nu = cell.nucleus
            stack, zs = cell.planes[lev]
            n = stack.shape[1]
            dx, dy = cul.wrap(nu.x - cx, nu.y - cy)
            ox = int(round((cx + dx - (nu.x - nu.x0) - x0) * s))
            oy = int(round((cy + dy - (nu.y - nu.y0) - y0) * s))
            sig = [optics.defocus_sigma_px(obj, z - focus) for z in zs]
            pad = int(min(2.6 * max(sig) + 4, 90))
            if ox + n + pad < 0 or oy + n + pad < 0 or ox - pad >= w or oy - pad >= h:
                continue
            tot = np.zeros((n + 2 * pad, n + 2 * pad), np.float32)
            for k, sg in enumerate(sig):
                if not stack[k].any():
                    continue
                q = cv2.copyMakeBorder(stack[k], pad, pad, pad, pad, cv2.BORDER_CONSTANT).astype(np.float32)
                keep = self._section(float(zs[k] - focus))
                tot += keep * fast_blur(q, float(np.hypot(sg, base)))
            ys, xs = max(0, oy - pad), max(0, ox - pad)
            ye, xe = min(h, oy + n + pad), min(w, ox + n + pad)
            img[ys:ye, xs:xe] += tot[ys - oy + pad:ye - oy + pad, xs - ox + pad:xe - ox + pad]
        img *= 0.36
        # a trace of dye in the cytoplasm, and whatever else glows in the blue
        img += 1.6 * (self._thin("cyto_low", _Z_LOW) + self._thin("cyto_high", _Z_HIGH))
        gr, de = self.hybrid.granules, self.culture.debris
        img += 0.8 * _SPOT_GAIN.get(obj, 100.0) * self._points(
            np.r_[gr[:, 0], de[:, 0]], np.r_[gr[:, 1], de[:, 1]], np.r_[gr[:, 2], de[:, 2]],
            np.r_[0.4 * gr[:, 5], de[:, 5]], mode)
        return self._haze(img, 0.07)

    def _render_membrane(self, mode: int) -> np.ndarray:
        obj = self.current_objectiv
        img = 62.0 * self._thin("mem_low", Z_GLASS + 0.6, 0.5) + 60.0 * self._thin("mem_high", _Z_HIGH, 0.5, 1.0)
        gr, de = self.hybrid.granules, self.culture.debris
        img += 0.7 * _SPOT_GAIN.get(obj, 100.0) * self._points(
            np.r_[gr[:, 0], de[:, 0]], np.r_[gr[:, 1], de[:, 1]], np.r_[gr[:, 2], de[:, 2]],
            np.r_[gr[:, 6], de[:, 6]], mode)
        return self._haze(img, 0.08)

    def _render_phase(self, mode: int) -> np.ndarray:
        phi = self._layer("phi")
        dz = self.focal_plane - self.tissue_z
        return 128.0 * optics.phase_contrast(phi, np.zeros_like(phi), self.current_objectiv, dz)

    def _haze(self, img: np.ndarray, share: float) -> np.ndarray:
        """Light scattered in mount and lenses: a faint veil around bright things."""
        return (1 - share) * img + share * fast_blur(img, 26.0)

    # ── camera ───────────────────────────────────────────────────────────

    def _illumination(self, mode: int) -> np.ndarray:
        """Uneven illumination and dirt on the optics; both stay put when the stage moves."""
        cache = self.__dict__.setdefault("_illum", {})
        kind = min(mode, 1)
        if kind not in cache:
            h, w = self.viewport_height, self.viewport_width
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            u, v = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
            rng = np.random.default_rng(9127)          # the microscope, not the sample
            if kind == 1:
                f = 0.70 + 0.32 * np.exp(-((u + 0.13) ** 2 + (v - 0.09) ** 2) / 1.15)
            else:
                f = 1.0 - 0.05 * u + 0.03 * v - 0.05 * (u ** 2 + v ** 2)
                for _ in range(7):       # dust near the camera: soft diffraction rings
                    r = np.hypot(xx - rng.uniform(0, w), yy - rng.uniform(0, h))
                    a = rng.uniform(5, 13)
                    f *= 1 - rng.uniform(0.012, 0.035) * np.exp(-((r - a) / (0.28 * a)) ** 2)
            cache[kind] = f.astype(np.float32)
        return cache[kind]

    def _expose(self, clean: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Photon noise, read noise, fixed pattern, hot pixels and offset of an sCMOS camera."""
        scale = max(0.0, float(exposure) / 50.0 * float(intensity))
        sig = (clean + _MEDIUM[self.mode]) * self._illumination(self.mode) * np.float32(scale)
        shot, read = (0.10, 1.2) if self.mode == PHASE else (0.16, 1.35)
        warm = 1.0 + 0.012 * max(0.0, self._get_temperature() - 20.0)
        noise = self._camera_rng.standard_normal(sig.shape, dtype=np.float32)
        out = sig + self._fixed_pattern + noise * np.sqrt((read * warm) ** 2 + shot * np.maximum(sig, 0))
        idx, amp = hot_pixels(sig.shape, fraction=5e-5, seed=88123, intensity=(8.0, 26.0))
        out.reshape(-1)[idx] += amp * min(float(exposure) / 50.0, 3.0)
        return np.clip(out, 0, 255).astype(np.uint8)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs) -> np.ndarray:
        """Expose one camera frame. Never advances the specimen."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._snap_count += 1
        self._current_exposure = exposure
        modular = self._try_modular_snap(exposure, intensity)
        if modular is not None:
            return modular
        img = self._clean(self.mode)
        if self.mode != PHASE:
            img = self._aberrate(img)
            img = self._fade(img, exposure, intensity)
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return self._expose(img, exposure, intensity)

    def _aberrate(self, img: np.ndarray) -> np.ndarray:
        """Deformable-mirror wavefront on top of the native PSF."""
        z = self._active_zernike_coeffs()
        if not any(abs(c) > 1e-9 for c in z):
            return img
        sigma = 0.9
        return self._ao._apply_psf(img, sigma_override=sigma, psf_params=zernike_to_psf_params(z, sigma))

    def _fade(self, img: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Photobleaching (off unless ``enable_photobleaching``): dose is kept on
        the specimen, so a field stared at under 100x is a dark square at 10x."""
        if self._photobleach_rate <= 0:
            return img
        x0, y0, s = self._view()
        d = self._dose[self.mode]
        n = max(1, int(round(self.viewport_width / s / 2)))
        iy = (int(y0 // 2) + np.arange(n)) % d.shape[0]
        ix = (int(x0 // 2) + np.arange(n)) % d.shape[1]
        ixy = np.ix_(iy, ix)
        left = cv2.resize(np.exp(-d[ixy]), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        fluor = self._active_fluorophore()
        kx = float(fluor.bleach_kx) if fluor is not None else 1.0
        field_light = cv2.resize(self._illumination(self.mode), (n, n), interpolation=cv2.INTER_AREA)
        # a higher magnification squeezes the same lamp onto less specimen
        d[ixy] += self._photobleach_rate * kx * exposure * intensity * field_light * min(s, 4.0)
        return img * left

    def reset_photobleaching(self) -> None:
        self._dose[:] = 0.0

    # ── modular rig ──────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        return self._clean(mode)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._clean(mode_id)

    def _modular_spectral_postprocess(self, img, exposure, intensity):
        """Defocus is already in the 3-D render; only the spatial hooks remain."""
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return img

    def _render_transmitted_fields(self) -> OpticalPathField:
        phi = self._layer("phi")
        return OpticalPathField(opd=0.55 * phi, absorb=0.05 * phi,
                                scatter=0.10 * np.abs(phi - fast_blur(phi, 3.0)), scale=self._view()[2])

    # ── ground truth ─────────────────────────────────────────────────────

    def _per_cell(self, ch: int) -> list[list[dict]]:
        sp = self.hybrid.spots[ch]
        return [[{"x": float(sp.x[k]), "y": float(sp.y[k]), "z": float(sp.z[k]), "intensity": float(sp.amp[k])}
                 for k in sp.of(i, MRNA)] for i in range(self.n_cells)]

    @property
    def _fish_mrna_red(self) -> list[list[dict]]:
        """Single red mRNAs per cell."""
        return self._per_cell(RED)

    @property
    def _fish_mrna_green(self) -> list[list[dict]]:
        """Single green mRNAs per cell."""
        return self._per_cell(GREEN)

    def get_spots(self, channel: str = "fish-channel") -> dict[str, np.ndarray]:
        """Every hybridised molecule of a channel: position (µm), brightness (in
        single mRNAs), owning cell and kind ('mrna', 'site' or 'background')."""
        sp = self.hybrid.spots[GREEN if "green" in channel else RED]
        return {"x": sp.x.copy(), "y": sp.y.copy(), "z": sp.z.copy(), "brightness": sp.amp.copy(),
                "cell_id": sp.cell.copy(),
                "kind": np.array(["mrna", "site", "background"])[sp.kind]}

    def get_label_image(self) -> np.ndarray:
        """Cell masks at 2 px/µm: 0 = glass, ``cell_id + 1`` inside a cell."""
        return self.culture.labels.copy()

    def get_fish_copy_numbers(self) -> dict:
        """Per-cell ground truth: gene copies, active transcription sites, mRNA counts."""
        locus = self.hybrid.locus_copies
        per_cell = []
        for i, (c, k) in enumerate(zip(self.culture.cells, self.hybrid.cells)):
            per_cell.append({
                "cell_id": i, "copy_number": k.copies, "n_spots": k.active[RED],
                "x": round(c.nucleus.x % self.width, 1), "y": round(c.nucleus.y % self.height, 1),
                "is_amplified": k.copies > locus, "is_deleted": k.copies < locus,
                "n_mrna": k.mrna[RED], "n_mrna_green": k.mrna[GREEN],
                "n_sites_green": k.active[GREEN], "is_mitotic": c.mitotic,
            })
        n = max(1, len(per_cell))
        n_amp = sum(p["is_amplified"] for p in per_cell)
        n_del = sum(p["is_deleted"] for p in per_cell)
        copies = [p["copy_number"] for p in per_cell]
        return {
            "enabled": True, "n_cells": len(per_cell), "locus_copies_normal": locus,
            "copy_number_histogram": {k: copies.count(k) for k in sorted(set(copies))},
            "n_normal": len(per_cell) - n_amp - n_del, "n_amplified": n_amp, "n_deleted": n_del,
            "amplified_fraction": round(n_amp / n, 3), "deleted_fraction": round(n_del / n, 3),
            "per_cell": per_cell,
        }

    def get_ground_truth(self) -> dict:
        """Shape of every cell and nucleus."""
        cells = []
        for i, c in enumerate(self.culture.cells):
            con, _ = cv2.findContours((c.sd > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            con = max(con, key=len)
            per = cv2.arcLength(con, True) / SHAPE_PPU
            (_, _), axes, _ = cv2.fitEllipse(con)
            nu = c.nucleus
            cells.append({
                "idx": i, "centroid_x": round(nu.x % self.width, 1), "centroid_y": round(nu.y % self.height, 1),
                "area": round(c.area, 1), "perimeter": round(per, 1),
                "circularity": round(4 * np.pi * c.area / per ** 2, 3),
                "elongation": round(max(axes) / max(min(axes), 1e-6), 2),
                "nucleus_radius": round(float(np.sqrt(nu.a * nu.b)), 1),
                "is_mitotic": c.mitotic, "has_nucleus_marker": True, "has_membrane_marker": True,
            })
        return {"n_cells": self.n_cells, "cells": cells,
                "mean_area": round(float(np.mean([c["area"] for c in cells])), 1),
                "n_nucleus_positive": len(cells), "n_membrane_positive": len(cells)}

    def get_confluency(self, region=None) -> float:
        """Fraction of glass covered by cells, optionally in (x1, y1, x2, y2) µm."""
        lab = self.culture.labels
        if region is not None:
            x1, y1, x2, y2 = (int(v * SHAPE_PPU) for v in region)
            lab = lab[y1:y2, x1:x2]
        return round(float((lab > 0).mean()), 4)

    def get_contact_lengths(self) -> list[tuple[int, int, float]]:
        """``(i, j, µm)`` for every pair of cells that touch, also across the world edge."""
        lab, n = self.culture.labels.astype(np.int64), self.n_cells + 1
        pairs = np.zeros(n * n, np.int64)
        for axis in (0, 1):
            other = np.roll(lab, -1, axis)
            m = (lab != other) & (lab > 0) & (other > 0)
            lo, hi = np.minimum(lab[m], other[m]), np.maximum(lab[m], other[m])
            pairs += np.bincount(lo * n + hi, minlength=n * n)
        # counting pixel edges overestimates a slanted line by 4/pi on average
        return [(int(k // n) - 1, int(k % n) - 1, round(float(pairs[k]) / SHAPE_PPU * np.pi / 4, 1))
                for k in np.flatnonzero(pairs)]

    def get_neighbor_graph(self) -> dict[int, set[int]]:
        """Which cells touch which."""
        graph: dict[int, set[int]] = {i: set() for i in range(self.n_cells)}
        for i, j, _ in self.get_contact_lengths():
            graph[i].add(j)
            graph[j].add(i)
        return graph

    def _position(self, i: int) -> tuple[float, float]:
        nu = self.culture.cells[i].nucleus
        return float(nu.x % self.width), float(nu.y % self.height)

    def get_tracking_snapshot(self) -> dict:
        """Cell positions in the format of the live backends (fixed cells do not move)."""
        cells = []
        for i in range(self.n_cells):
            x, y = self._position(i)
            cells.append({"id": i, "x": round(x, 1), "y": round(y, 1), "alive": False,
                          "visible": True, "apoptosis_stage": 0})
        return {"frame": int(self._snap_count), "n_alive": 0, "n_visible": self.n_cells, "cells": cells}

    def get_cell_state(self) -> dict[int, dict]:
        """Position and expression of every cell."""
        return {i: {"alive": False, "centroid_xy": list(self._position(i)), "expression": float(k.mrna[RED]),
                    "is_mitotic": self.culture.cells[i].mitotic}
                for i, k in enumerate(self.hybrid.cells)}

    def get_fluidics_state(self) -> dict:
        """Reagent over the slide and the fraction of target sites that carry a probe."""
        label = str((self.state_devices.get("Fluidics") or {}).get("label", "buffer"))
        return {"label": label, "is_fixed": True, "probe_active": label == "probe",
                "probe_occupancy": round(float(self.occupancy), 3)}

    def get_stage_drift(self) -> tuple[float, float]:
        """Stage drift so far (µm)."""
        return float(self._drift_accumulator[0]), float(self._drift_accumulator[1])

    def reset_stage_drift(self) -> None:
        self._drift_accumulator[:] = 0.0

    def reset(self, seed: int | None = None) -> None:
        """Back to the freshly hybridised slide; another ``seed`` puts in another slide."""
        super().reset(seed)
        if seed is not None and int(seed) != self.seed:
            self.seed = int(seed)
            self._new_slide()
        self._strip = self._probe = 0.0
        self.occupancy, self._time = 1.0, 0.0
        self._camera_rng = np.random.default_rng(self.seed + 73019)
        self.reset_photobleaching()
