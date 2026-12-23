"""BloodSmearSim: a dried, Wright-Giemsa stained blood smear under a colour camera.

The sample is dead and does not move; the experiment is *exploring*: scan the
slide, find the zone where red cells just touch, hunt white cells for a
differential count, focus up and down to tell stain grains from cell inclusions.

Division of labour:

* ``smear.py``       where every cell lies and how neighbours bent it (soft-body packing);
* ``stain.py``       red cells, platelets, plasma film and dirt as amounts of dye;
* ``leukocytes.py``  white cells: lobed nuclei, chromatin, granules, vacuoles;
* ``optics.py``      focus, colour fringes, lamp, dust on the camera, noise;
* this file          device interface, caching, ground truth.

One dye description per field of view feeds all channels, the ground truth and
the phase / DIC / darkfield optics of the modular rig, so they always agree.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
from numba import njit

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from .leukocytes import SPRITE_SCALE, paint_white_cell
from .optics import Lightpath, halve
from .smear import KIND, KINDS, Smear, fast_atan2, outline_radius
from .stain import make_textures, raster_blobs, raster_dots, raster_film, raster_red, raster_spindles

LOOK_AHEAD = 260.0  # world units around the view in which tiles are made ahead of time

_TEXTURES: dict[int, np.ndarray] = {}


def _textures(seed: int) -> np.ndarray:
    if seed not in _TEXTURES:
        _TEXTURES.clear()
        _TEXTURES[seed] = make_textures(seed)
    return _TEXTURES[seed]


@njit(cache=True, nogil=True)
def _stamp(out, x0, y0, scale, cx, cy, sprite, sprite_scale):
    """Add a white-cell sprite at (cx, cy) with sub-pixel placement."""
    H, W, C = out.shape
    n = sprite.shape[0]
    half = 0.5 * n / sprite_scale
    k = sprite_scale / scale
    for iy in range(max(0, int((cy - half - y0) * scale)), min(H, int((cy + half - y0) * scale) + 1)):
        v = ((iy + 0.5) / scale + y0 - cy + half) * sprite_scale - 0.5
        j = int(np.floor(v))
        if j < 0 or j >= n - 1:
            continue
        b = v - j
        for ix in range(max(0, int((cx - half - x0) * scale)), min(W, int((cx + half - x0) * scale) + 1)):
            u = ((ix + 0.5) / scale + x0 - cx + half) * sprite_scale - 0.5
            i = int(np.floor(u))
            if i < 0 or i >= n - 1:
                continue
            a = u - i
            for c in range(C):
                out[iy, ix, c] += ((sprite[j, i, c] * (1 - a) + sprite[j, i + 1, c] * a) * (1 - b)
                                   + (sprite[j + 1, i, c] * (1 - a) + sprite[j + 1, i + 1, c] * a) * b)


@njit(cache=True, nogil=True)
def _label(out, x0, y0, scale, x, y, R, ids):
    H, W = out.shape
    for c in range(len(x)):
        rmax = 0.0
        for k in range(R.shape[1]):
            rmax = max(rmax, R[c, k])
        for iy in range(max(0, int((y[c] - rmax - y0) * scale)), min(H, int((y[c] + rmax - y0) * scale) + 1)):
            dy = y0 + (iy + 0.5) / scale - y[c]
            for ix in range(max(0, int((x[c] - rmax - x0) * scale)), min(W, int((x[c] + rmax - x0) * scale) + 1)):
                dx = x0 + (ix + 0.5) / scale - x[c]
                if dx * dx + dy * dy <= outline_radius(R, c, fast_atan2(dy, dx)) ** 2:
                    out[iy, ix] = ids[c]


class BloodSmearSim(SimBase):
    """Peripheral blood smear.

    Channels:
      - mode 0: Wright-Giemsa brightfield (RGB)
      - mode 1: "nuclei-aid", DNA dye: white-cell nuclei, Howell-Jolly bodies
      - mode 2: "membrane-aid", membrane dye: outlines of all cells
    """

    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False
    free_pan: bool = True  # the smear goes on beyond the world tile

    # World units across the 512 px camera: a red cell (11.6 units) is ~59 px wide
    # at 100x and ~12 px at 10x.
    _FOV_MAP: dict = {100: 100, 40: 180, 20: 320}

    WBC_TYPES = {
        "neutrophil": {"fraction": 0.60, "size_um": 13.4},
        "lymphocyte": {"fraction": 0.28, "size_um": 9.8},
        "monocyte": {"fraction": 0.06, "size_um": 17.0},
        "eosinophil": {"fraction": 0.04, "size_um": 13.6},
        "basophil": {"fraction": 0.02, "size_um": 12.2},
    }
    RBC_MORPHOLOGIES = list(KINDS)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_rbc: int = 1150,
        n_wbc: int = 15,
        n_platelets: int = 60,
        wbc_differential: dict = None,
        abnormal_rbc: dict = None,
        rouleaux_fraction: float = 0.0,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        featured_wbcs: list | None = None,
    ):
        """``featured_wbcs``: optional ``[(type, x, y), ...]`` to place given white cells
        by hand (they count towards ``n_wbc``); neighbours are packed around them."""
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=2,
            mode_map={
                ("mScarlet3(569/592)", "GREEN"): 1,  # nuclei-aid
                ("miRFP670(642/670)", "RED"): 2,  # membrane-aid
            },
        )
        self._seed = int(seed)
        self._dof_table = {10: 6.0, 20: 4.0, 40: 1.5, 100: 0.5}
        self._blur_scale_table = {10: 0.35, 20: 0.65, 40: 1.2, 100: 2.2}
        self.n_rbc, self.n_wbc, self.n_platelets = int(n_rbc), int(n_wbc), int(n_platelets)
        self._wbc_diff = (dict(wbc_differential) if wbc_differential is not None
                          else {k: v["fraction"] for k, v in self.WBC_TYPES.items()})
        self._abnormal_rbc = dict(abnormal_rbc) if abnormal_rbc else {}
        self._rouleaux_fraction = float(rouleaux_fraction)
        self._featured = list(featured_wbcs or [])

        self.rgb_mode = True
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 182.0
        self._sample_fluorophores = [
            SampleFluorophore("nuclei_aid", 1, "mScarlet3"),
            SampleFluorophore("membrane_aid", 2, "miRFP670"),
        ]
        self._lock = threading.RLock()  # live view and snaps may come from two threads
        self._prepare_slide()

    def _prepare_slide(self):
        self._noise_rng = np.random.default_rng(self._seed + 7777)
        self._smear = Smear(
            self.width, self.n_rbc, self.n_wbc, self.n_platelets,
            {**self.WBC_TYPES, "smudge": {"size_um": 15.0}},
            self._wbc_diff, self._abnormal_rbc, self._rouleaux_fraction, self._seed, self._featured,
        )
        self._tex = _textures(self._seed)
        self._light = Lightpath(self._seed, (self.viewport_height, self.viewport_width))
        self._sprites: dict = {}
        self._dye_cache: dict = {}
        self._picture_cache: dict = {}
        self._tx_fields_cache: tuple | None = None
        self._home = self._smear.tile(0, 0)

    # ── What lies in the field of view ───────────────────────────────────────

    def _viewport_world_bounds(self) -> tuple[float, float, float, float]:
        """(x0, y0, field width in world units, pixels per unit); panning is unlimited."""
        vb = self._viewport_bounds(clamp=False)
        return vb.x0, vb.y0, vb.fov_world, vb.scale

    def get_focus_height(self) -> float:
        """ZStage position (um) at which the cells in the middle of the view are sharp."""
        x0, y0, fov, _ = self._viewport_world_bounds()
        return float(self.tissue_z) + self._smear.height(x0 + 0.5 * fov, y0 + 0.5 * fov)

    def _effective_modular_defocus_um(self) -> float:
        return float(self.focal_plane) - self.get_focus_height()

    def _tile_keys(self, x0, y0, x1, y1, margin=22.0):
        """Tiles that reach into the box, nearest to its middle first."""
        W = self._smear.W
        keys = [(k, j)
                for j in range(int(np.floor((y0 - margin) / W)), int(np.floor((y1 + margin) / W)) + 1)
                for k in range(int(np.floor((x0 - margin) / W)), int(np.floor((x1 + margin) / W)) + 1)]
        cx, cy = 0.5 * (x0 + x1) / W - 0.5, 0.5 * (y0 + y1) / W - 0.5
        return sorted(keys, key=lambda q: (q[0] - cx) ** 2 + (q[1] - cy) ** 2)

    def _sprite(self, w, scale):
        """White-cell sprite with a resolution close to the requested one."""
        key = (w.seed, round(w.x, 2), round(w.y, 2))
        mips = self._sprites.get(key)
        if mips is None:
            if len(self._sprites) > 160:
                self._sprites.clear()
            mips = self._sprites[key] = {1: paint_white_cell(w, self._tex)}
        level = 1
        while SPRITE_SCALE / (2 * level) >= 0.95 * scale:
            level *= 2
        if level not in mips:
            a = mips[1]
            for lv in (2, 4, 8, 16):
                if lv > level:
                    break
                if lv not in mips:
                    if a.shape[0] % 2:
                        a = np.pad(a, ((0, 1), (0, 1), (0, 0)))
                    mips[lv] = halve(a)
                a = mips[lv]
        return mips[level], SPRITE_SCALE / level

    def _film(self, x0, y0, fov):
        """Coarse map of dried plasma: thick end hazy, streaked along the smear.

        The nodes sit at fixed places on the slide, so the film does not shimmer
        while the stage moves. Returns the map, its origin and its spacing."""
        W, step = self._smear.W, fov / 64.0
        gx0, gy0 = np.floor(x0 / step) * step, np.floor(y0 / step) * step
        rows = int(np.ceil(64.0 * self.viewport_height / self.viewport_width)) + 3
        gx, gy = np.meshgrid(gx0 + step * np.arange(67), gy0 + step * np.arange(rows))
        T = self._tex[..., 0]

        def noise(fx, fy, off):
            u = ((gx * fx + off) % 512).astype(np.float32)
            v = ((gy * fy + off * 0.7) % 512).astype(np.float32)
            return cv2.remap(T, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        t = gx / W
        film = 0.55 + 0.9 * np.clip(-t, 0, 1.6)
        film = film * (1 + 0.16 * noise(0.55, 0.55, 40) + 0.22 * noise(0.08, 0.60, 210))
        if x0 + fov > 1.1 * W:  # behind the feather edge only streaks and a drying rim remain
            tile = np.floor(gy[:, :1] / W).astype(int)
            e = np.empty(tile.shape)
            for j in np.unique(tile):
                e[tile == j] = self._smear.edge(gy[:, :1][tile == j], int(j))
            d = gx - e
            film = film * (1 - 0.72 * np.clip(d / 14 + 0.5, 0, 1)) + 0.35 * np.exp(-((d - 5) / 6.0) ** 2)
        return np.maximum(film, 0.02).astype(np.float32), float(gx0), float(gy0), float(step)

    def _dye(self):
        """Dye amounts (H, W, 6) in the field, and the same for dirt lying above the cells."""
        x0, y0, fov, scale = self._viewport_world_bounds()
        key = (round(x0, 4), round(y0, 4), round(fov, 4))
        hit = self._dye_cache.get(key)
        if hit is not None:
            return hit
        W, H = self.viewport_width, self.viewport_height
        s = scale
        out = np.zeros((H, W, 6), np.float32)
        x1, y1 = x0 + W / scale, y0 + H / scale
        T = self._tex
        tiles = [self._smear.tile(*q) for q in self._tile_keys(x0, y0, x1, y1)]

        def seen(x, y, pad):
            return np.flatnonzero((x > x0 - pad) & (x < x1 + pad) & (y > y0 - pad) & (y < y1 + pad))

        for t in tiles:
            red = t.red
            i = seen(red.x, red.y, 14.0)
            sick = red.kind[i] == KIND["sickle"]
            a, b = i[~sick], i[sick]
            raster_red(out, x0, y0, s, red.x[a], red.y[a], red.R[a], red.look[a], red.dye[a], T)
            if len(b):
                raster_spindles(out, x0, y0, s, red.x[b], red.y[b], red.discs[b], red.look[b], red.dye[b], T)
            if len(t.dots):
                raster_dots(out, x0, y0, s, t.dots[seen(t.dots[:, 0], t.dots[:, 1], 2.0)])
        for t in tiles:
            for w in t.white + t.ghosts:
                if x0 - 22 < w.x < x1 + 22 and y0 - 22 < w.y < y1 + 22:
                    sprite, sc = self._sprite(w, s)
                    _stamp(out, x0, y0, s, w.x, w.y, sprite, sc)
        above, height, weight = None, 0.0, 0.0
        for t in tiles:
            p = t.platelets
            i = seen(p.x, p.y, 8.0)
            raster_blobs(out, x0, y0, s, p.x[i], p.y[i], p.R[i], p.body[i], p.grain[i], p.look[i], T)
            d = t.dirt
            i = seen(d.x, d.y, 6.0)
            high = d.look[i, 5] > 0.5
            lo, hi = i[~high], i[high]
            raster_blobs(out, x0, y0, s, d.x[lo], d.y[lo], d.R[lo], d.body[lo], d.grain[lo], d.look[lo], T)
            if len(hi):
                if above is None:
                    above = np.zeros((H, W, 6), np.float32)
                raster_blobs(above, x0, y0, s, d.x[hi], d.y[hi], d.R[hi], d.body[hi], d.grain[hi], d.look[hi], T)
                height += float(d.look[hi, 5].sum())
                weight += len(hi)
        raster_film(out, x0, y0, s, *self._film(x0, y0, fov), np.array([0.040, 0.050, 0.022]), T)
        if len(self._dye_cache) >= 6:
            self._dye_cache.pop(next(iter(self._dye_cache)))
        self._dye_cache[key] = hit = (out, above, height / max(weight, 1.0))
        self._smear.prepare(self._tile_keys(x0, y0, x1, y1, margin=LOOK_AHEAD)[:30])
        return hit

    # ── Pictures ─────────────────────────────────────────────────────────────

    def _picture(self, mode: int) -> np.ndarray:
        """Noise-free picture of the current field and focus, in counts at 50 ms."""
        x0, y0, fov, _ = self._viewport_world_bounds()
        dz = self._effective_modular_defocus_um()
        mag = int(self.current_objectiv)
        key = (mode, round(x0, 4), round(y0, 4), mag, round(dz, 4))
        img = self._picture_cache.get(key)
        if img is None:
            if mode == 0:
                dye, above, height = self._dye()
                img = self._light.brightfield(dye, above, height, mag, dz)
            else:
                img = self._light.glow(self._fluorescence(mode), mag, dz, 5.0)
            if len(self._picture_cache) >= 8:
                self._picture_cache.pop(next(iter(self._picture_cache)))
            self._picture_cache[key] = img
        return img

    def _fluorescence(self, mode: int) -> np.ndarray:
        dye = self._dye()[0]
        if mode == 1:
            # DNA dye; haemoglobin glows very faintly, so red cells are just visible
            return 158.0 * dye[..., 5] + 6.0 * np.minimum(dye[..., 1], 1.0)
        return 205.0 * dye[..., 4]

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Noise-free viewport picture of any registered channel (float32)."""
        with self._lock:
            return self._view(mode)

    def _view(self, mode: int) -> np.ndarray:
        extra = self._extra_channels.get(mode, {}).get("image")
        if extra is not None:
            return self._crop_fov(extra).astype(np.float32)
        return self._picture(mode if mode in (1, 2) else 0)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        return np.clip(self._render_viewport(mode), 0, 255).astype(np.uint8)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """In-focus photon field for the spectral mixer of the modular rig."""
        if mode_id in self._extra_channels:
            return self._render_viewport(mode_id)
        with self._lock:
            return self._fluorescence(mode_id).astype(np.float32)

    def snap_frame(self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs) -> np.ndarray:
        """RGB uint8 frame at the active objective, stage position and focus."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        img = self._render_viewport(self.mode)
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        gain = max(0.0, float(exposure) / 50.0 * float(intensity))
        if gain <= 1e-6:  # shutter closed: read noise on a small offset
            return self._light.camera(np.full(img.shape, 2.0, np.float32), 1.0, self._noise_rng)
        return self._light.camera(np.ascontiguousarray(img, np.float32), gain, self._noise_rng)

    # ── Phase, DIC, darkfield (modular rig) ──────────────────────────────────

    def _render_transmitted_fields(self) -> OpticalPathField:
        x0, y0, fov, scale = self._viewport_world_bounds()
        key = (round(x0, 4), round(y0, 4), round(fov, 4))
        if self._tx_fields_cache is not None and self._tx_fields_cache[0] == key:
            return self._tx_fields_cache[1]
        with self._lock:
            dye, above, _ = self._dye()
        if above is not None:
            dye = dye + above
        # Dried cells under mounting medium: thin, with little index contrast left. They
        # diffract at rims and granules only, so darkfield shows rings, not glowing discs.
        opd = np.clip(dye[..., 3] * 0.85, 0.0, 1.2)
        fine = np.abs(opd - cv2.GaussianBlur(opd, (0, 0), 1.6))
        glass = -np.log(self._light.glass / self._light.glass.max()).astype(np.float32)
        field = OpticalPathField(
            opd=opd,
            absorb=np.clip(dye[..., :3].mean(2) * 0.24, 0.0, 0.40),
            scatter=np.clip(0.8 * fine + 0.12 * dye[..., 5], 0.0, 1.0),
            rgb_absorb=((dye[..., :3] + glass) / 0.85).astype(np.float32),
            scale=float(self.current_objectiv) / 10.0,
        )
        self._tx_fields_cache = (key, field)
        return field

    def reset(self, seed: int = None):
        """New slide for a new seed; without a seed the slide simply stays."""
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(self._seed)
            self._prepare_slide()
        self._tx_fields_cache = None
        if self._spectral_mixer is not None:
            self._spectral_mixer.invalidate()

    # ── Ground truth ─────────────────────────────────────────────────────────

    def get_ground_truth(self) -> dict:
        """Counts and positions for the world tile (what the 10x start view shows).

        The smear goes on beyond it; use :meth:`get_visible_cells` or
        :meth:`get_label_image` for whatever the camera currently looks at."""
        t = self._home
        count = lambda names: {n: names.count(n) for n in dict.fromkeys(names)}
        types = [w.kind for w in t.white]
        gt = {
            "n_rbc": self.n_rbc,
            "n_wbc": self.n_wbc,
            "n_platelets": self.n_platelets,
            "wbc_differential": count(types),
            "wbc_positions": [{"x": w.x, "y": w.y, "type": w.kind} for w in t.white],
            "wbc_types": sorted(set(types)),
            "rbc_morphology": count([KINDS[k] for k in t.red.kind]),
            "rbc_positions": [{"x": float(x), "y": float(y), "type": KINDS[k]}
                              for x, y, k in zip(t.red.x, t.red.y, t.red.kind)],
            "smudge_cells": [{"x": w.x, "y": w.y} for w in t.ghosts],
        }
        if t.stacks:
            gt["n_rouleaux_stacks"] = len(t.stacks)
            gt["n_rbc_in_rouleaux"] = int(sum(s["n_cells"] for s in t.stacks))
            gt["rouleaux_stacks"] = t.stacks
        return gt

    def get_visible_cells(self) -> list[dict]:
        """All cells with their centre in the current field of view, anywhere on the slide.

        ``px``/``py`` are image coordinates, ``label`` is the value in :meth:`get_label_image`."""
        x0, y0, fov, scale = self._viewport_world_bounds()
        out = []
        for cls, kind, x, y, _, label in self._labelled(x0, y0, fov):
            px, py = (x - x0) * scale, (y - y0) * scale
            if 0 <= px < self.viewport_width and 0 <= py < self.viewport_height:
                out.append({"class": cls, "type": kind, "x": x, "y": y, "px": px, "py": py, "label": label})
        return out

    def _labelled(self, x0, y0, fov):
        label = 0
        rows = []
        for t in [self._smear.tile(*q) for q in self._tile_keys(x0, y0, x0 + fov, y0 + fov)]:
            for x, y, R, k in zip(t.red.x, t.red.y, t.red.R, t.red.kind):
                if x0 - 14 < x < x0 + fov + 14 and y0 - 14 < y < y0 + fov + 14:
                    rows.append(("rbc", KINDS[k], float(x), float(y), R))
            for w in t.white:
                if x0 - 22 < w.x < x0 + fov + 22 and y0 - 22 < w.y < y0 + fov + 22:
                    rows.append(("wbc", w.kind, w.x, w.y, w.R))
        for r in rows:
            label += 1
            yield (*r, label)

    def get_label_image(self, cls: str | None = None) -> np.ndarray:
        """int32 label mask of the current view, to grade a segmentation against.

        ``cls`` is "rbc", "wbc" or None for both. Where red cells overlap the later one wins."""
        x0, y0, fov, scale = self._viewport_world_bounds()
        rows = [r for r in self._labelled(x0, y0, fov) if cls in (None, r[0])]
        out = np.zeros((self.viewport_height, self.viewport_width), np.int32)
        if rows:
            _label(out, x0, y0, scale, np.array([r[2] for r in rows]), np.array([r[3] for r in rows]),
                   np.array([r[4] for r in rows], np.float32), np.array([r[5] for r in rows], np.int32))
        return out

    # ── Convenience ──────────────────────────────────────────────────────────

    def add_channel(self, channel_id: int, name: str, filter_label: str, led_label: str, image: np.ndarray = None):
        """Register an extra imaging channel."""
        self._extra_channels[channel_id] = {"name": name, "filter": filter_label, "led": led_label, "image": image}
